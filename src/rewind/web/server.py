"""Web server: multiple chats over REST + Server-Sent Events.

Each open chat holds its engine, its log and its lock. Clients subscribe to a
chat's event stream; on (re)connect they get a snapshot of the current view and
then live events, so a phone that drops its connection just reconnects.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shlex
import shutil
import sys
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError
from starlette.applications import Starlette
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
from starlette.types import Scope

from rewind import copilot
from rewind.agents import (
    ENDED,
    AgentEngineEvent,
    AgentEntry,
    AgentIngested,
    AgentStarted,
    AgentStatus,
    PoolEvent,
    SubAgent,
)
from rewind.config import ModelProfile, Settings, Thinking
from rewind.engine import (
    Engine,
    EngineConfig,
    EngineEvent,
    Learned,
    ProviderFactory,
    Queued,
    Reflection,
    Review,
    Streaming,
    ToolFinished,
    ToolStarted,
)
from rewind.history import Timeline
from rewind.learning import Mode
from rewind.messages import ImagePart, UserMessage, joined_text, new_id
from rewind.plugins import load_plugins, reload_tools
from rewind.provider import OpenAICompatible
from rewind.session import CutEntry, Entry, MessageEntry, Session
from rewind.store import SessionInfo, SessionLocked, SessionStore

STATIC = Path(__file__).with_name("static")


class _Revalidated(StaticFiles):
    """Static files the browser must revalidate (cheap: ETag) before each use, so an
    update shows up at once instead of after a heuristic cache lifetime."""

    async def get_response(self, path: str, scope: Scope) -> Response:
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


TITLE_CHARS = 60
MAX_UPLOAD_FILE_BYTES = 50 * 1024 * 1024
MAX_UPLOAD_TOTAL_BYTES = 100 * 1024 * 1024


class ImageIn(BaseModel):
    media_type: str = Field(pattern=r"^image/[a-z0-9.+-]+$")
    data: str


class MessageIn(BaseModel):
    text: str = ""
    images: list[ImageIn] = []


class EditIn(BaseModel):
    text: str
    resend: bool = False
    """User messages: drop everything after it and run it again."""


class CreateIn(BaseModel):
    cwd: str | None = None
    title: str = ""
    memory: Mode = "learn"
    skills: Mode = "learn"
    model: str | None = None
    thinking: Thinking = "auto"
    check: bool = True


class PatchIn(BaseModel):
    title: str | None = None
    memory: Mode | None = None
    skills: Mode | None = None
    model: str | None = None
    """A model id; "" goes back to the default."""
    thinking: Thinking | None = None
    check: bool | None = None


def _json(data: Any, status: int = 200) -> JSONResponse:
    return JSONResponse(data, status_code=status)


def _error(message: str, status: int) -> JSONResponse:
    return _json({"error": message}, status)


class Chat:
    """One open chat: its log, engine, running turn and subscribers."""

    def __init__(self, info: SessionInfo, session: Session, engine: Engine, lock_fd: int) -> None:
        self.info = info
        self.session = session
        self.engine = engine
        self.lock_fd = lock_fd
        self.task: asyncio.Task[None] | None = None
        self.error: str | None = None
        self.queues: set[asyncio.Queue[dict[str, Any]]] = set()
        self.timeline = Timeline.of(session)
        self.agent_timelines: dict[str, Timeline] = {}
        self.on_agent_ended: Callable[[], None] = lambda: None
        """Set by the manager: wake the idle main agent with a sub-agent's result."""
        session.subscribe(self._on_entry)
        engine.subscribe(self._on_event)
        engine.agents.subscribe(self._on_agent)

    @property
    def running(self) -> bool:
        return self.task is not None and not self.task.done()

    def broadcast(self, event: dict[str, Any]) -> None:
        for queue in self.queues:
            queue.put_nowait(event)

    def snapshot(self) -> dict[str, Any]:
        return {
            "type": "snapshot",
            "info": self.info.model_dump(),
            "items": self.timeline.to_json(),
            "saved": self.timeline.saved,
            "unsent": self.timeline.unsent,
            "context": self.engine.context_tokens(),
            "running": self.running,
            "reflecting": self.engine.reflecting,
            "reviewing": self.engine.reviewing,
            "agents": [
                self._agent_json(a) for a in self.engine.agents.agents.values() if not a.ingested
            ],
            "queued": self.queued_json(),
            "error": self.error,
        }

    def _on_entry(self, entry: Entry) -> None:
        fold = self.timeline.apply(entry)
        match entry:
            case MessageEntry():
                self.broadcast(
                    {
                        "type": "entry",
                        "entry": entry.model_dump(mode="json"),
                        "context": self.engine.context_tokens(),
                        "unsent": self.timeline.unsent,
                    }
                )
            case CutEntry():
                self.broadcast(
                    {
                        "type": "cut",
                        "cut_from": entry.cut_from,
                        "reason": entry.reason,
                        "fold": fold.to_json() if fold else None,
                        "replacement": [e.model_dump(mode="json") for e in entry.replacement],
                        "saved": self.timeline.saved,
                        "unsent": self.timeline.unsent,
                        "context": self.engine.context_tokens(),
                    }
                )

    def _agent_json(self, agent: SubAgent) -> dict[str, Any]:
        timeline = self.agent_timelines.get(agent.id)
        return {
            **agent.info(),
            "items": timeline.to_json() if timeline else [],
            "saved": timeline.saved if timeline else 0,
        }

    def _on_agent(self, event: PoolEvent) -> None:
        agent = event.agent
        match event:
            case AgentStarted():
                self.agent_timelines[agent.id] = Timeline.of(agent.engine.session)
                self.broadcast({"type": "agent_started", "agent": self._agent_json(agent)})
            case AgentEntry(entry=entry):
                timeline = self.agent_timelines.get(agent.id)
                fold = timeline.apply(entry) if timeline else None
                match entry:
                    case MessageEntry():
                        self.broadcast(
                            {
                                "type": "agent_entry",
                                "id": agent.id,
                                "entry": entry.model_dump(mode="json"),
                            }
                        )
                    case CutEntry():
                        self.broadcast(
                            {
                                "type": "agent_cut",
                                "id": agent.id,
                                "cut_from": entry.cut_from,
                                "fold": fold.to_json() if fold else None,
                                "replacement": [
                                    e.model_dump(mode="json") for e in entry.replacement
                                ],
                                "saved": timeline.saved if timeline else 0,
                            }
                        )
            case AgentEngineEvent(event=inner):
                match inner:
                    case Streaming(delta=delta):
                        self.broadcast(
                            {
                                "type": "agent_delta",
                                "id": agent.id,
                                "kind": delta.kind,
                                "text": delta.text,
                            }
                        )
                    case ToolStarted(call=call):
                        self.broadcast(
                            {
                                "type": "agent_tool_started",
                                "id": agent.id,
                                "call": call.model_dump(),
                            }
                        )
                    case _:
                        pass
            case AgentStatus():
                self.broadcast({"type": "agent_status", "agent": agent.info()})
                if agent.parent is None and agent.background and agent.status in ENDED:
                    self.on_agent_ended()
            case AgentIngested():
                self.agent_timelines.pop(agent.id, None)
                self.broadcast({"type": "agent_ingested", "id": agent.id})

    def _on_event(self, event: EngineEvent) -> None:
        match event:
            case ToolStarted(call=call):
                self.broadcast({"type": "tool_started", "call": call.model_dump()})
            case ToolFinished(call=call):
                self.broadcast({"type": "tool_finished", "call_id": call.id})
            case Streaming(delta=delta):
                self.broadcast({"type": "delta", "kind": delta.kind, "text": delta.text})
            case Reflection(state=state):
                self.broadcast({"type": "reflection", "state": state})
            case Review(state=state, saved=saved):
                self.broadcast({"type": "review", "state": state, "saved": list(saved)})
            case Learned(tool=tool, text=text):
                self.broadcast({"type": "learned", "tool": tool, "text": text})
            case Queued():
                self.broadcast({"type": "queued", "messages": self.queued_json()})

    def queued_json(self) -> list[dict[str, Any]]:
        return [
            {
                "id": queue_id,
                "text": joined_text(message.content),
                "images": sum(1 for p in message.content if isinstance(p, ImagePart)),
            }
            for queue_id, message in self.engine.queued
        ]


@dataclass
class ServerConfig:
    settings: Settings
    default_cwd: Path
    model: ModelProfile
    provider_factory: ProviderFactory = OpenAICompatible.from_profile
    system_prompt: str | None = None
    """The chats' main prompt, if not the default (``serve`` adds the restart line)."""


RESTART_LINE = (
    "\n- You run inside Rewind.'s web server, from its source at {root}. After changing that "
    "code, run `{command}` (bash) to load it: it restarts once no chat is busy, so after "
    "your reply. Say so in your reply."
)


def restart_command() -> str:
    """How a chat's shell runs ``rewind restart`` (the script may not be on its PATH)."""
    script = Path(sys.argv[0])
    if script.name == "rewind" and script.is_file():
        return f"{shlex.quote(str(script.resolve()))} restart"
    return f"{shlex.quote(sys.executable)} -m rewind.cli restart"


def source_root() -> Path | None:
    """Rewind.'s source checkout if it runs from one (an editable install), else None."""
    import rewind

    root = Path(rewind.__file__).resolve().parents[2]
    return root if (root / "pyproject.toml").is_file() and (root / "src").is_dir() else None


class ChatManager:
    def __init__(self, config: ServerConfig) -> None:
        self.config = config
        self.store = SessionStore(config.settings.data_dir)
        self.chats: dict[str, Chat] = {}
        self._opening = asyncio.Lock()
        self.restart_due = False
        """A restart was asked for: it happens once :meth:`busy` is empty."""
        self.shutdown: Callable[[], None] = lambda: None
        """Set by ``serve``: stop the server (it then re-executes itself)."""
        self._restarting: asyncio.Task[None] | None = None

    def busy(self) -> list[str]:
        """Chats with something going on: a turn, an end-of-turn check, a background
        review, queued messages or a sub-agent still running."""
        return [
            chat.info.id
            for chat in self.chats.values()
            if chat.running
            or chat.engine.reflecting
            or chat.engine.reviewing
            or chat.engine.queued
            or any(a.status not in ENDED for a in chat.engine.agents.agents.values())
        ]

    def request_restart(self) -> list[str]:
        """Restart once nothing is busy; returns what it waits for."""
        waiting = self.busy()
        if not self.restart_due:
            self.restart_due = True
            for chat in self.chats.values():
                chat.broadcast({"type": "restarting"})
            self._restarting = asyncio.create_task(self._restart_when_idle())
        return waiting

    async def _restart_when_idle(self) -> None:
        while self.busy():
            await asyncio.sleep(1)
        self.shutdown()

    async def open(self, session_id: str) -> Chat:
        async with self._opening:
            chat = self.chats.get(session_id)
            if chat is not None:
                return chat
            info = self.store.get(session_id)
            fd = self.store.hold(session_id)
            try:
                session = self.store.open(info)
                warning = None
                try:
                    profile = self.profile(info.model)
                except copilot.CopilotError as exc:
                    profile, warning = self.config.model, f"{exc}; using {self.config.model.model}"
                engine = Engine(
                    EngineConfig(
                        model=profile,
                        system_prompt=self.config.system_prompt,
                        thinking=info.thinking,
                        reflect=info.check,
                        cwd=Path(info.cwd),
                        home=self.config.settings.data_dir,
                        profiles=self.config.settings.profiles,
                        memory=info.memory,
                        skills=info.skills,
                    ),
                    session=session,
                    provider_factory=self.config.provider_factory,
                )
            except BaseException:
                os.close(fd)
                raise
            chat = Chat(info, session, engine, fd)
            chat.error = warning
            chat.on_agent_ended = lambda: self.wake(chat)
            self.chats[session_id] = chat
            return chat

    def profile(self, model: str | None) -> ModelProfile:
        """The profile for a chat's model id (raises CopilotError if not logged in)."""
        return copilot.resolve(self.config.model, self.config.settings.data_dir, model)

    async def close(self, session_id: str) -> None:
        chat = self.chats.pop(session_id, None)
        if chat is None:
            return
        if chat.task is not None and not chat.task.done():
            chat.task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await chat.task
        await chat.engine.aclose()
        os.close(chat.lock_fd)

    async def restart(self, session_id: str) -> Chat:
        """Recreate an idle chat's engine so newly installed tools are loaded."""
        chat = self.chats.get(session_id)
        if chat is not None and chat.running:
            raise RuntimeError("wait for the turn to end before restarting")
        info = chat.info if chat is not None else self.store.get(session_id)
        reload_tools(Path(info.cwd))
        await self.close(session_id)
        return await self.open(session_id)

    async def close_all(self) -> None:
        for session_id in list(self.chats):
            await self.close(session_id)

    def summary(self, info: SessionInfo) -> dict[str, Any]:
        chat = self.chats.get(info.id)
        return {**info.model_dump(), "running": bool(chat and chat.running)}

    def wake(self, chat: Chat) -> None:
        """Start the idle main agent on what came in: queued messages, then sub-agent results."""
        if chat.running or chat.info.id not in self.chats:
            return  # a running turn picks them up at its next step, or when it ends
        if chat.engine.queued:
            self._turn(chat, chat.engine.run_queued)
        elif chat.engine.has_notes():
            self._turn(chat, chat.engine.run_notes)

    async def send(self, chat: Chat, message: UserMessage) -> None:
        if not chat.info.title:
            text = " ".join(joined_text(message.content).split()) or "Image"
            chat.info = chat.info.model_copy(update={"title": text[:TITLE_CHARS]})
        chat.info = self.store.touch(chat.info)

        async def run() -> object:
            return await chat.engine.run(message)

        self._turn(chat, run)

    def _turn(self, chat: Chat, run: Callable[[], Awaitable[object]]) -> None:
        chat.error = None

        async def turn() -> None:
            try:
                await run()
            except asyncio.CancelledError:
                chat.error = "interrupted"
                handed = chat.engine.drain_queue()  # back to the user, to edit or send
                if handed:
                    chat.broadcast(
                        {
                            "type": "requeue",
                            "text": "\n\n".join(joined_text(m.content) for m in handed),
                            "images": [
                                {"media_type": p.media_type, "data": p.data}
                                for m in handed
                                for p in m.content
                                if isinstance(p, ImagePart)
                            ],
                        }
                    )
            except Exception as exc:
                chat.error = f"{type(exc).__name__}: {exc}"
            finally:
                chat.info = self.store.touch(chat.info)
                chat.broadcast(
                    {
                        "type": "turn",
                        "running": False,
                        "error": chat.error,
                        "info": chat.info.model_dump(),
                    }
                )
                # results that came in during the last request; on the loop's next turn
                asyncio.get_running_loop().call_soon(self.wake, chat)

        chat.task = asyncio.create_task(turn())
        chat.broadcast(
            {"type": "turn", "running": True, "error": None, "info": chat.info.model_dump()}
        )


def create_app(config: ServerConfig) -> Starlette:
    from rewind.board.models import BoardError
    from rewind.board.projects import ProjectBook
    from rewind.board.web import BoardService, routes_for  # the task board: made on first use

    manager = ChatManager(config)
    board: BoardService | None = None
    book = ProjectBook(config.default_cwd, config.settings.data_dir)
    board_dir = book.current()

    def make_board(folder: Path) -> BoardService:
        return BoardService(
            folder, config.settings, config.model, provider_factory=config.provider_factory
        )

    def get_board() -> BoardService:
        nonlocal board
        if board is None:
            board = make_board(board_dir)
        return board

    async def switch_board(text: str) -> BoardService:
        """Point the board at another folder: the old one is closed, the new one opened."""
        nonlocal board, board_dir
        target = book.resolve(text)
        old = get_board()
        if target == board_dir:
            return old
        if old.running or old.chat_busy:
            raise BoardError(
                "Pause the board and stop the orchestrator's answer before changing folder "
                "(they are working in the current one)."
            )
        fresh = make_board(target)
        await fresh.open()
        fresh.inherit_setup(old)
        board, board_dir = fresh, target
        book.remember(target)
        old.hub.publish({"t": "project", "path": str(target)})  # other open pages follow
        await old.close()
        return fresh

    async def board_projects(_: Request) -> Response:
        return JSONResponse(book.listing(board_dir))

    async def set_board_project(request: Request) -> Response:
        try:
            body: Any = await request.json()
            raw: dict[str, Any] = body if isinstance(body, dict) else {}  # type: ignore[assignment]
            path = raw.get("path")
            if not isinstance(path, str):
                raise BoardError("path must be a string")
            fresh = await switch_board(path)
            await fresh.open()
        except (BoardError, ValueError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        return JSONResponse({**book.listing(board_dir), "state": fresh.state()})

    async def index(_: Request) -> Response:
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    async def service_worker(_: Request) -> Response:
        return FileResponse(
            STATIC / "sw.js",
            media_type="text/javascript",
            headers={"Cache-Control": "no-cache", "Service-Worker-Allowed": "/"},
        )

    async def manifest(_: Request) -> Response:
        return FileResponse(STATIC / "manifest.webmanifest", media_type="application/manifest+json")

    async def list_sessions(_: Request) -> Response:
        return _json(
            {
                "sessions": [manager.summary(i) for i in manager.store.list()],
                "default_cwd": str(config.default_cwd),
                "model": config.model.model,
            }
        )

    async def get_models(_: Request) -> Response:
        """The main endpoint's models, then Copilot's (as copilot/<id>) if logged in."""
        models, errors = await copilot.available_models(config.model, config.settings.data_dir)
        return _json(
            {
                "models": [asdict(m) for m in models],
                "default": config.model.model,
                **({"error": "; ".join(errors)} if errors else {}),
            }
        )

    async def create_session(request: Request) -> Response:
        try:
            body = CreateIn.model_validate(await _body(request))
        except ValidationError as exc:
            return _error(str(exc), 400)
        cwd = Path(body.cwd).expanduser() if body.cwd else config.default_cwd
        if not cwd.is_dir():
            return _error(f"{cwd} is not a directory", 400)
        info = manager.store.create(
            cwd.resolve(),
            title=body.title,
            memory=body.memory,
            skills=body.skills,
            model=body.model or None,
            thinking=body.thinking,
            check=body.check,
        )
        return _json(manager.summary(info), 201)

    async def patch_session(request: Request) -> Response:
        """Rename a chat or change its memory and skills modes."""
        session_id = request.path_params["session_id"]
        try:
            body = PatchIn.model_validate(await _body(request))
            info = manager.store.get(session_id)
        except ValidationError as exc:
            return _error(str(exc), 400)
        except KeyError:
            return _error("no such session", 404)
        chat = manager.chats.get(session_id)
        if chat is not None:
            info = chat.info  # the live copy (its "updated" may be newer)
        update: dict[str, Any] = {}
        if body.title is not None:
            update["title"] = body.title.strip()[:200]
        if body.memory is not None:
            update["memory"] = body.memory
        if body.skills is not None:
            update["skills"] = body.skills
        if body.model is not None:
            update["model"] = body.model or None
        if body.thinking is not None:
            update["thinking"] = body.thinking
        if body.check is not None:
            update["check"] = body.check
        profile = None
        if body.model is not None:
            try:
                profile = manager.profile(body.model or None)
            except copilot.CopilotError as exc:
                return _error(str(exc), 400)
        info = info.model_copy(update=update)
        manager.store.save(info)
        if chat is not None:
            chat.info = info
            if body.memory is not None or body.skills is not None:
                chat.engine.set_modes(memory=body.memory, skills=body.skills)
            if profile is not None or body.thinking is not None:
                chat.engine.set_model(profile=profile, thinking=body.thinking)
            if body.check is not None:
                chat.engine.config = replace(chat.engine.config, reflect=body.check)
            chat.broadcast({"type": "info", "info": info.model_dump()})
        return _json(manager.summary(info))

    async def restart_session(request: Request) -> Response:
        session_id = request.path_params["session_id"]
        try:
            await manager.restart(session_id)
        except KeyError:
            return _error("no such session", 404)
        except SessionLocked as exc:
            return _error(str(exc), 423)
        except RuntimeError as exc:
            return _error(str(exc), 409)
        return _json({"ok": True, "restarted": session_id})

    async def archive_session(request: Request) -> Response:
        session_id = request.path_params["session_id"]
        try:
            manager.store.get(session_id)
        except KeyError:
            return _error("no such session", 404)
        await manager.close(session_id)
        manager.store.archive(session_id)
        return _json({"archived": session_id})

    async def delete_session(request: Request) -> Response:
        session_id = request.path_params["session_id"]
        await manager.close(session_id)
        try:
            manager.store.delete(session_id)
        except KeyError:
            return _error("no such session", 404)
        except SessionLocked as exc:
            return _error(str(exc), 423)
        return _json({"deleted": session_id})

    async def post_message(request: Request) -> Response:
        chat = await _chat(request)
        if isinstance(chat, Response):
            return chat
        uploads: list[UploadFile] = []
        if request.headers.get("content-type", "").startswith("multipart/form-data"):
            try:
                form = await request.form()
                text = form.get("text", "")
                raw_images = form.get("images", "[]")
                if not isinstance(text, str) or not isinstance(raw_images, str):
                    raise ValueError("invalid multipart message")
                fields = form.getlist("files")
                if not all(isinstance(item, UploadFile) for item in fields):
                    raise ValueError("files must be uploaded as files")
                uploads = fields  # pyright: ignore[reportAssignmentType]
                body = MessageIn.model_validate({"text": text, "images": json.loads(raw_images)})
            except (MultiPartException, ValidationError, ValueError) as exc:
                return _error(str(exc), 400)
        else:
            try:
                body = MessageIn.model_validate(await _body(request))
            except ValidationError as exc:
                return _error(str(exc), 400)
        images = [ImagePart(media_type=i.media_type, data=i.data) for i in body.images]
        try:
            paths = await _save_uploads(chat, uploads)
        except (OSError, ValueError) as exc:
            return _error(str(exc), 400)
        text = body.text + _file_list(paths)
        if not text.strip() and not images:
            return _error("empty message", 400)
        message = UserMessage.of(text, images)
        if chat.running:  # it goes in at the turn's next step
            return _json({"ok": True, "queued": chat.engine.queue(message)}, 202)
        await manager.send(chat, message)
        return _json({"ok": True}, 202)

    async def delete_entry(request: Request) -> Response:
        chat = await _chat(request)
        if isinstance(chat, Response):
            return chat
        if chat.running:
            return _error("wait for the turn to end (or stop it) first", 409)
        try:
            await chat.engine.delete_message(request.path_params["entry_id"])
        except KeyError:
            return _error("that message is no longer in the context", 404)
        except ValueError as exc:
            return _error(str(exc), 400)
        return _json({"ok": True})

    async def edit_entry(request: Request) -> Response:
        chat = await _chat(request)
        if isinstance(chat, Response):
            return chat
        if chat.running:
            return _error("wait for the turn to end (or stop it) first", 409)
        try:
            body = EditIn.model_validate(await _body(request))
        except ValidationError as exc:
            return _error(str(exc), 400)
        entry_id = request.path_params["entry_id"]
        if entry_id in chat.session:
            old = chat.session.get(entry_id).message
            has_images = isinstance(old, UserMessage) and any(
                isinstance(p, ImagePart) for p in old.content
            )
            if not body.text.strip() and not has_images:
                return _error("empty message: delete it instead", 400)
        try:
            edited = await chat.engine.edit_message(entry_id, body.text, resend=body.resend)
        except KeyError:
            return _error("that message is no longer in the context", 404)
        except ValueError as exc:
            return _error(str(exc), 400)
        if body.resend:
            assert isinstance(edited, UserMessage)
            await manager.send(chat, edited)
        return _json({"ok": True})

    async def restart(_: Request) -> Response:
        waiting = manager.request_restart()
        return _json({"ok": True, "waiting_for": waiting})

    async def cancel_queued(request: Request) -> Response:
        chat = await _chat(request)
        if isinstance(chat, Response):
            return chat
        if chat.engine.unqueue(request.path_params["queue_id"]) is None:
            return _error("not queued (it may have gone in already)", 404)
        return _json({"ok": True})

    async def interrupt(request: Request) -> Response:
        chat = await _chat(request)
        if isinstance(chat, Response):
            return chat
        if chat.task is not None and not chat.task.done():
            chat.task.cancel()
        return _json({"ok": True})

    async def stop_agent(request: Request) -> Response:
        chat = await _chat(request)
        if isinstance(chat, Response):
            return chat
        agent = chat.engine.agents.agents.get(request.path_params["agent_id"])
        if agent is None:
            return _error("no such sub-agent", 404)
        await chat.engine.agents.stop(agent, by="user")
        return _json({"ok": True, "status": agent.status})

    async def events(request: Request) -> Response:
        chat = await _chat(request)
        if isinstance(chat, Response):
            return chat
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        chat.queues.add(queue)

        async def stream() -> AsyncIterator[str]:
            try:
                yield _sse(chat.snapshot())
                while True:
                    try:
                        event = await asyncio.wait_for(queue.get(), 15)
                    except TimeoutError:
                        yield ": ping\n\n"
                        continue
                    yield _sse(event)
            finally:
                chat.queues.discard(queue)

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    async def _chat(request: Request) -> Chat | Response:
        session_id = request.path_params["session_id"]
        try:
            return await manager.open(session_id)
        except KeyError:
            return _error("no such session", 404)
        except SessionLocked as exc:
            return _error(str(exc), 423)

    @contextlib.asynccontextmanager
    async def lifespan(_: Starlette) -> AsyncGenerator[None]:
        load_plugins(config.default_cwd)
        try:
            yield
        finally:
            await manager.close_all()
            if board is not None:
                await board.close()

    routes = [
        Route("/api/board/projects", board_projects, methods=["GET"]),
        Route("/api/board/project", set_board_project, methods=["POST"]),
        *routes_for(get_board),
        Route("/", index),
        Route("/sw.js", service_worker),
        Route("/manifest.webmanifest", manifest),
        Route("/api/models", get_models, methods=["GET"]),
        Route("/api/restart", restart, methods=["POST"]),
        Route("/api/sessions", list_sessions, methods=["GET"]),
        Route("/api/sessions", create_session, methods=["POST"]),
        Route("/api/sessions/{session_id}", patch_session, methods=["PATCH"]),
        Route("/api/sessions/{session_id}", delete_session, methods=["DELETE"]),
        Route("/api/sessions/{session_id}/archive", archive_session, methods=["POST"]),
        Route("/api/sessions/{session_id}/restart", restart_session, methods=["POST"]),
        Route("/api/sessions/{session_id}/messages", post_message, methods=["POST"]),
        Route("/api/sessions/{session_id}/queue/{queue_id}", cancel_queued, methods=["DELETE"]),
        Route("/api/sessions/{session_id}/entries/{entry_id}", delete_entry, methods=["DELETE"]),
        Route("/api/sessions/{session_id}/entries/{entry_id}", edit_entry, methods=["PATCH"]),
        Route("/api/sessions/{session_id}/interrupt", interrupt, methods=["POST"]),
        Route("/api/sessions/{session_id}/events", events, methods=["GET"]),
        Route("/api/sessions/{session_id}/agents/{agent_id}/stop", stop_agent, methods=["POST"]),
        Mount("/static", _Revalidated(directory=STATIC), name="static"),
    ]
    app = Starlette(routes=routes, lifespan=lifespan)
    app.state.manager = manager
    return app


async def _save_uploads(chat: Chat, uploads: list[UploadFile]) -> list[Path]:
    """Save multipart files in the chat's private scratch directory. Keeping them with
    the session means queueing, archiving and deleting a chat all handle the files with
    its other data."""
    if not uploads:
        return []
    directory = chat.engine.data_dir / "uploads" / new_id()
    paths: list[Path] = []
    total = 0
    try:
        for index, upload in enumerate(uploads):
            original = upload.filename or f"file-{index + 1}"
            name = Path(original).name.replace("\r", " ").replace("\n", " ")
            if not name or name in (".", "..") or "\0" in name:
                raise ValueError(f"invalid upload filename: {original!r}")
            data = await upload.read(MAX_UPLOAD_FILE_BYTES + 1)
            if len(data) > MAX_UPLOAD_FILE_BYTES:
                raise ValueError(f"{name} is larger than 50 MiB")
            total += len(data)
            if total > MAX_UPLOAD_TOTAL_BYTES:
                raise ValueError("the files are larger than 100 MiB in total")
            target = directory / str(index) / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            paths.append(target)
    except Exception:
        shutil.rmtree(directory, ignore_errors=True)
        raise
    return paths


def _file_list(paths: list[Path]) -> str:
    if not paths:
        return ""
    listing = "\n".join(f"- {path}" for path in paths)
    return f"\n\nUploaded files (use these absolute paths):\n{listing}"


async def _body(request: Request) -> Mapping[str, Any]:
    try:
        data = await request.json()
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}  # pyright: ignore[reportUnknownVariableType]


def _sse(event: dict[str, Any]) -> str:
    return f"data: {json.dumps(event, separators=(',', ':'))}\n\n"


def serve(config: ServerConfig, host: str, port: int) -> None:
    """Run the server. ``rewind restart`` (``POST /api/restart``) stops it once no chat is
    busy, and it re-executes itself with the same command line (under systemd too: it
    keeps its process)."""
    import uvicorn

    from rewind import prompts

    root = source_root()
    if root is not None and config.system_prompt is None:
        line = RESTART_LINE.format(root=root, command=restart_command())
        config = replace(config, system_prompt=prompts.MAIN + line)
    local = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    os.environ["REWIND_WEB_URL"] = f"http://{local}:{port}"  # for `rewind restart` in chats
    app = create_app(config)
    # Event streams never end on their own; without a timeout Ctrl+C would hang.
    server = uvicorn.Server(
        uvicorn.Config(app, host=host, port=port, log_level="warning", timeout_graceful_shutdown=2)
    )
    manager: ChatManager = app.state.manager
    manager.shutdown = lambda: setattr(server, "should_exit", True)
    server.run()
    if manager.restart_due:
        sys.stdout.flush()
        os.execv(sys.executable, [sys.executable, *sys.orig_argv[1:]])  # as it was run
