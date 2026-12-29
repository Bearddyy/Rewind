"""The board in ``rewind web``: ``/api/board/*``, live over server-sent events.

One ``BoardService`` per web server, for the folder the server was started in, made on first
use (so a server that never opens the board never loads it). It owns the store and the
scheduler, tails the agents' session logs so the browser can show them working, and runs a
chat with the orchestrator.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections import deque
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from rewind import copilot
from rewind.board import pool, prompts
from rewind.board.config import BoardConfig, ConfigError
from rewind.board.gitops import WorkspaceError, build_workspace
from rewind.board.models import TERMINAL, Actor, BoardError
from rewind.board.runtime import AgentRuntime, AgentSession, RewindRuntime, RunRequest
from rewind.board.scheduler import (
    ModeChanged,
    Scheduler,
    SchedulerEvent,
    SeatEnded,
    SeatStarted,
)
from rewind.board.store import Store
from rewind.board.tools import BoardHandle
from rewind.config import ModelProfile, Settings
from rewind.engine import ProviderFactory
from rewind.provider import ModelInfo, OpenAICompatible

HUMAN = Actor(role="human")
TAIL_INTERVAL = 0.3
HISTORY = 30
"""Entries of each session log a browser gets when it connects."""
CLIP = 4000
BACKLOG = 400


def _clip(text: str) -> str:
    return text if len(text) <= CLIP else text[:CLIP] + f"\n… ({len(text) - CLIP} more characters)"


def _text(parts: Any) -> str:
    if isinstance(parts, str):
        return parts
    texts: list[str] = []
    for piece in cast(list[Any], parts):
        if isinstance(piece, dict):
            part = cast(dict[str, Any], piece)
            if part.get("type") == "text":
                texts.append(str(part.get("text", "")))
    return "\n".join(texts)


def normalise(raw: str, run: str) -> dict[str, Any] | None:
    """One session-log line as the browser wants it (None for what isn't worth sending)."""
    try:
        loaded: Any = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(loaded, dict):
        return None
    entry = cast(dict[str, Any], loaded)
    if entry.get("type") == "cut":
        return {"run": run, "cut": True}
    found: Any = entry.get("message")
    if not isinstance(found, dict):
        return None
    message = cast(dict[str, Any], found)
    out: dict[str, Any] = {"run": run, "role": message.get("role")}
    match message.get("role"):
        case "assistant":
            out["reasoning"] = _clip(str(message.get("reasoning") or ""))
            out["content"] = _clip(_text(message.get("content") or ""))
            out["tool_calls"] = [
                {"name": c.get("name"), "arguments": _clip(str(c.get("arguments", "")))}
                for c in cast(list[dict[str, Any]], message.get("tool_calls") or [])
            ]
        case "tool":
            out["name"] = message.get("name")
            out["is_error"] = bool(message.get("is_error"))
            out["content"] = _clip(_text(message.get("content") or []))
        case "user":
            out["content"] = _clip(_text(message.get("content") or []))
        case _:
            return None
    return out


class SessionTailer:
    """Follows every ``*.jsonl`` under the sessions folder, a half-written line at a time."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.offsets: dict[Path, int] = {}
        self.pending: dict[Path, str] = {}

    def poll(self) -> list[dict[str, Any]]:
        if not self.directory.is_dir():
            return []
        found: list[dict[str, Any]] = []
        for path in sorted(self.directory.glob("*.jsonl"), key=lambda p: p.stat().st_mtime):
            size = path.stat().st_size
            first = path not in self.offsets
            offset = self.offsets.get(path, 0)
            if size <= offset:
                continue
            with path.open("rb") as handle:
                handle.seek(offset)
                data = handle.read(size - offset).decode("utf-8", errors="replace")
            self.offsets[path] = size
            text = self.pending.pop(path, "") + data
            lines = text.split("\n")
            if not text.endswith("\n"):
                self.pending[path] = lines.pop()
            lines = [ln for ln in lines if ln.strip()]
            if first:
                lines = lines[-HISTORY:]
            for raw in lines:
                if (entry := normalise(raw, path.stem)) is not None:
                    found.append(entry)
        return found


@dataclass
class Hub:
    """Fans events out to every connected browser, and keeps the recent ones for new ones."""

    clients: set[asyncio.Queue[dict[str, Any]]]
    backlog: deque[dict[str, Any]]

    def publish(self, event: dict[str, Any], *, keep: bool = False) -> None:
        if keep:
            self.backlog.append(event)
        for queue in self.clients:
            queue.put_nowait(event)


list_models = copilot.available_models
"""What the board asks for the models it can offer (the chat's own list; tests replace this)."""


class BoardService:
    def __init__(
        self,
        project: Path,
        settings: Settings,
        model: ModelProfile,
        *,
        provider_factory: ProviderFactory = OpenAICompatible.from_profile,
        runtime: AgentRuntime | None = None,
    ) -> None:
        self.project = project
        self.settings = replace(
            settings,
            profiles={**settings.profiles, "main": settings.profiles.get("main", model)},
            main_endpoint=settings.main_endpoint or model,
        )
        self.model = self.settings.main
        self.runtime = runtime or RewindRuntime(
            project / ".rewind" / "home", provider_factory=provider_factory
        )
        self.hub = Hub(clients=set(), backlog=deque(maxlen=BACKLOG))
        self.error = ""
        self.config: BoardConfig | None = None
        self.config_error = ""
        self.store: Store | None = None
        self.scheduler: Scheduler | None = None
        self.run_task: asyncio.Task[Any] | None = None
        self.chat_agent: AgentSession | None = None
        self.chat_task: asyncio.Task[Any] | None = None
        self.mode = "normal"
        self._tailer = SessionTailer(project / ".rewind" / "sessions")
        self._pump: asyncio.Task[None] | None = None
        self._dirty = False
        self._loop: asyncio.AbstractEventLoop | None = None
        self._listed: list[ModelInfo] = []
        self.models_error = ""
        self._listing: asyncio.Task[None] | None = None

    # -- opening and closing ---------------------------------------------------------------

    async def open(self) -> None:
        """Load the config and store, and start following the agents' logs."""
        if self.store is not None:
            return
        self._loop = asyncio.get_running_loop()
        try:
            self.config = BoardConfig.load(self.project)
        except ConfigError as exc:
            self.config_error = str(exc)
            self.error = self.config_error
            self.config = BoardConfig()
        self.store = Store(self.project / ".rewind" / "board.sqlite")
        self.store.subscribe(self._changed)
        self._pump = asyncio.create_task(self._pump_loop())
        self._listing = asyncio.create_task(self.refresh_models())

    async def refresh_models(self) -> None:
        """Ask the main endpoint and Copilot which models they offer (what the chat can use)."""
        try:
            listed, errors = await list_models(self.settings.main_base, self.settings.data_dir)
        except Exception as exc:  # a dead endpoint must not break the board
            listed, errors = [], [f"{type(exc).__name__}: {exc}"]
        if listed or errors:
            self._listed = listed or self._listed
        self.models_error = "; ".join(errors)
        self._dirty = True

    async def close(self) -> None:
        if self._listing is not None and not self._listing.done():
            self._listing.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._listing
        if self._pump is not None:
            self._pump.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._pump
        await self.pause()
        if self.chat_task is not None:
            self.chat_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self.chat_task
        if self.chat_agent is not None:
            await self.chat_agent.aclose()
        if self.store is not None:
            self.store.dispose()

    def _changed(self, action: str, task_id: str | None) -> None:
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._mark_dirty)

    def _mark_dirty(self) -> None:
        self._dirty = True

    async def _pump_loop(self) -> None:
        """Every moment: new log lines go out, and the board's state if it changed."""
        while True:
            for entry in self._tailer.poll():
                self.hub.publish({"t": "entry", **entry}, keep=True)
            if self._dirty:
                self._dirty = False
                self.hub.publish({"t": "state", **self.state()})
            await asyncio.sleep(TAIL_INTERVAL)

    # -- running -----------------------------------------------------------------------------

    @property
    def running(self) -> bool:
        return self.run_task is not None and not self.run_task.done()

    async def start(self) -> None:
        """Start the seats (a no-op if they are running). Errors in the project are reported."""
        await self.open()
        assert self.store is not None and self.config is not None
        if self.running:
            return
        if self.config_error:
            self.error = self.config_error
            self._dirty = True
            return
        self.error = ""
        workspace = build_workspace(self.config, self.project)
        try:
            await workspace.start(self.store)
        except WorkspaceError as exc:
            self.error = str(exc)
            self._dirty = True
            return
        scheduler = Scheduler(
            self.store,
            self.config,
            self.settings,
            self.runtime,
            project=self.project,
            workspace=workspace,
        )
        scheduler.subscribe(self._scheduler_event)
        self.scheduler = scheduler
        self.run_task = asyncio.create_task(self._run(scheduler))
        self._dirty = True

    async def _run(self, scheduler: Scheduler) -> None:
        try:
            await scheduler.run(until_idle=False)
        except Exception as exc:  # shown in the page, not lost
            self.error = f"{type(exc).__name__}: {exc}"
        finally:
            self._dirty = True

    async def pause(self) -> None:
        """Stop the seats (what they were doing goes back in the queue)."""
        if self.scheduler is not None and self.running:
            self.scheduler.stop()
            assert self.run_task is not None
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self.run_task
        self.mode = "normal"
        self._dirty = True

    async def stop_seat(self, seat: str) -> bool:
        if self.scheduler is None:
            return False
        found = self.scheduler.seats.get(seat)
        if found is None or found.runner.done():
            return False
        found.runner.cancel()
        return True

    def _scheduler_event(self, event: SchedulerEvent) -> None:
        match event:
            case SeatStarted(seat=seat, task=task):
                self.hub.publish(
                    {"t": "seat", "phase": "started", "seat": seat, "task": task.id}, keep=True
                )
            case SeatEnded(seat=seat, task_id=task_id, outcome=outcome):
                self.hub.publish(
                    {
                        "t": "seat",
                        "phase": "ended",
                        "seat": seat,
                        "task": task_id,
                        "outcome": outcome,
                    },
                    keep=True,
                )
            case ModeChanged(mode=mode):
                self.mode = mode
            case _:
                pass
        self._dirty = True

    # -- the orchestrator chat ---------------------------------------------------------------

    @property
    def chat_busy(self) -> bool:
        return self.chat_task is not None and not self.chat_task.done()

    async def chat(self, text: str) -> None:
        await self.open()
        assert self.store is not None and self.config is not None
        if self.config_error:
            raise BoardError(self.config_error)
        if self.chat_busy:
            raise BoardError("the orchestrator is still answering the last message")
        if self.chat_agent is None:
            selector = self.store.get_meta("orchestrator_model") or None
            config = self.config
            role = config.resolve("orchestrator", self.settings, self.project, selector)
            role = replace(role, system_prompt=role.system_prompt + prompts.CHAT_ORCHESTRATOR_NOTE)
            path = self.project / ".rewind" / "sessions" / "chat.jsonl"
            self.chat_agent = self.runtime.open(
                RunRequest(
                    role=role,
                    handle=BoardHandle(
                        self.store,
                        Actor(role="orchestrator"),
                        validator=lambda role, model: config.validate_task(
                            role, self.settings, model
                        ),
                    ),
                    cwd=self.project,
                    session_path=path,
                    reload_session=path.is_file(),
                )
            )
        self.chat_task = asyncio.create_task(self._chat_turn(self.chat_agent, text))
        self._dirty = True

    async def _chat_turn(self, agent: AgentSession, text: str) -> None:
        try:
            await agent.send(text)
        except Exception as exc:
            self.hub.publish({"t": "error", "message": f"orchestrator: {exc}"}, keep=True)
        finally:
            self._dirty = True
        # What it put on the board is worth running.
        await self.start()

    async def interrupt_chat(self) -> None:
        if self.chat_busy:
            assert self.chat_task is not None
            self.chat_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self.chat_task

    async def set_orchestrator_model(self, selector: str) -> None:
        """Persist the default for chat and future orchestrator tasks."""
        await self.open()
        assert self.store is not None and self.config is not None
        if self.config_error:
            raise BoardError(self.config_error)
        if self.chat_busy:
            raise BoardError("stop the orchestrator's current answer before changing its model")
        self.config.profile_for("orchestrator", self.settings, selector or None)
        self.store.set_meta("orchestrator_model", selector)
        if self.chat_agent is not None:
            await self.chat_agent.aclose()
            self.chat_agent = None
        self._dirty = True

    async def set_worker_pool(self, raw: Any) -> None:
        """Replace the worker pool (the models that do the work, and seats for each).

        Takes effect on the next task a seat picks up, even while the board runs: seats in the
        middle of a task finish it first.
        """
        await self.open()
        assert self.store is not None and self.config is not None
        if self.config_error:
            raise BoardError(self.config_error)
        entries = pool.parse(raw)
        for entry in entries:
            if entry.model:
                try:
                    self.config.profile_for("worker", self.settings, entry.model)
                except ConfigError as exc:
                    raise BoardError(str(exc)) from exc
            cap = self.config.seat_cap(entry.model, self.settings)
            if cap is not None and entry.seats > cap:
                raise BoardError(
                    f"{entry.model or 'the worker role default'} serves at most {cap} "
                    f"seat{'s' if cap != 1 else ''} at once (max_seats in board.toml), "
                    f"not {entry.seats}"
                )
        self.store.set_meta(pool.META_KEY, pool.dump(entries))
        self._dirty = True

    def inherit_setup(self, previous: BoardService) -> None:
        """Start a newly opened project with the models chosen in the previous one.

        Only what this project has not set itself, and only choices its own ``board.toml`` still
        offers (a project can define different model endpoints).
        """
        if self.store is None or self.config is None or previous.store is None:
            return
        options = {o["id"] for o in self.config.model_options(self.settings, self._listed)}
        orchestrator = previous.store.get_meta("orchestrator_model")
        if (
            orchestrator
            and not self.store.get_meta("orchestrator_model")
            and orchestrator in options
        ):
            self.store.set_meta("orchestrator_model", orchestrator)
        saved = previous.store.get_meta(pool.META_KEY)
        entries = pool.load(saved)
        if entries and not self.store.get_meta(pool.META_KEY):

            def usable(entry: pool.PoolEntry) -> bool:
                assert self.config is not None
                if entry.model and entry.model not in options:
                    return False
                cap = self.config.seat_cap(entry.model, self.settings)
                return cap is None or entry.seats <= cap

            fits = all(usable(e) for e in entries)
            if fits:
                self.store.set_meta(pool.META_KEY, saved)

    # -- reading ---------------------------------------------------------------------------------

    def state(self) -> dict[str, Any]:
        assert self.store is not None and self.config is not None
        config = self.config

        def role_model(role: str) -> str:
            try:
                return config.profile_for(role, self.settings).model
            except ConfigError as exc:
                self.error = str(exc)
                conf = config.role(role)
                if conf.model in config.models:
                    return config.models[conf.model].model
                return self.settings.main.model

        def model_name(role: str, selector: str) -> str:
            try:
                return config.profile_for(role, self.settings, selector or None).model
            except ConfigError:
                return selector or role_model(role)

        seats: list[dict[str, str]] = []
        if self.scheduler is not None:
            for name, seat in self.scheduler.seats.items():
                if not seat.runner.done():
                    seats.append(
                        {
                            "seat": name,
                            "task": seat.task.id,
                            "model": seat.selector,
                            "model_name": model_name(seat.task.role, seat.selector),
                        }
                    )
        entries = pool.load(self.store.get_meta(pool.META_KEY))
        return {
            "project": str(self.project),
            "running": self.running,
            "mode": self.mode,
            "error": self.error,
            "chat_busy": self.chat_busy,
            "orchestrator_model": self.store.get_meta("orchestrator_model"),
            "orchestrator_model_name": model_name(
                "orchestrator", self.store.get_meta("orchestrator_model")
            ),
            "worker_pool": [e.to_json() for e in entries],
            "default_seats": self.config.board.seats,
            "default_worker_model": role_model("worker"),
            "default_worker_cap": self.config.seat_cap("", self.settings),
            "models": self.config.model_options(self.settings, self._listed),
            "models_error": self.models_error,
            "counts": self.store.counts(),
            "tasks": [t.model_dump() for t in self.store.list()],
            "seats": seats,
            "questions": [q.model_dump() for q in self.store.questions()],
            "settings": {
                "seats": self.config.board.seats,
                "worktrees": self.config.board.worktrees,
                "base_branch": self.config.board.base_branch,
                "test_cmd": self.config.board.test_cmd,
                "resolver": self.config.elevated.resolver,
            },
            "roles": {
                role: {
                    "model": role_model(role),
                    "tools": list(self.config.tools_for(role)),
                    "max_seats": self.config.role(role).max_seats,
                }
                for role in self.config.role_names()
            },
        }

    def detail(self, task_id: str) -> dict[str, Any]:
        assert self.store is not None
        task = self.store.get(task_id)
        return {
            "task": task.model_dump(),
            "events": [e.model_dump() for e in self.store.events(task_id, limit=60)],
            "children": [t.id for t in self.store.children(task_id)],
            "waiting_on": [t.id for t in self.store.blocking(task_id)],
            "dependents": [t.id for t in self.store.dependents(task_id)],
        }


# -- the HTTP side -----------------------------------------------------------------------------


def _json(data: Any, status: int = 200) -> JSONResponse:
    return JSONResponse(data, status_code=status)


def _error(message: str, status: int = 400) -> JSONResponse:
    return _json({"error": message}, status)


async def _body(request: Request) -> dict[str, Any]:
    try:
        loaded: Any = await request.json()
    except json.JSONDecodeError:
        return {}
    return cast(dict[str, Any], loaded) if isinstance(loaded, dict) else {}


def routes_for(get_service: Callable[[], BoardService]) -> list[Route]:
    """The board's routes. ``get_service`` makes (or returns) the one service."""

    async def service() -> BoardService:
        found = get_service()
        await found.open()
        return found

    async def get_state(_: Request) -> Response:
        svc = await service()
        return _json(svc.state())

    async def get_task(request: Request) -> Response:
        svc = await service()
        try:
            return _json(svc.detail(request.path_params["task_id"]))
        except (BoardError, ValueError) as exc:
            return _error(str(exc), 404)

    async def create_task(request: Request) -> Response:
        svc = await service()
        assert svc.store is not None and svc.config is not None
        if svc.config_error:
            return _error(svc.config_error, 409)
        data = await _body(request)
        role = data.get("role", "worker")
        selector = data.get("model")
        if role not in svc.config.role_names():
            return _error(f"role must be one of {', '.join(svc.config.role_names())}")
        if selector is not None and not isinstance(selector, str):
            return _error("model must be a selector ID or null")
        try:
            svc.config.profile_for(role, svc.settings, selector or None)
            task = svc.store.create(
                HUMAN,
                title=str(data.get("title", "")),
                description=str(data.get("description", "")),
                role=role,
                model=selector or None,
                priority=int(data.get("priority", 100)),
                status="queued" if data.get("queue") else "proposed",
            )
        except (BoardError, ValueError) as exc:
            return _error(str(exc))
        await svc.start()
        return _json(task.model_dump(), 201)

    async def act(request: Request) -> Response:
        """approve, close, requeue, update: what the human does to one task."""
        svc = await service()
        assert svc.store is not None and svc.config is not None
        if svc.config_error:
            return _error(svc.config_error, 409)
        task_id: str = request.path_params["task_id"]
        data = await _body(request)
        action = request.path_params["action"]
        try:
            match action:
                case "approve":
                    task = svc.store.approve(HUMAN, task_id, priority=data.get("priority"))
                case "close":
                    task = svc.store.close(
                        HUMAN, task_id, str(data.get("reason") or "closed by you")
                    )
                case "requeue":
                    task = svc.store.force(HUMAN, task_id, "queued", why="requeued by you")
                case "update":
                    changes = {
                        k: data[k]
                        for k in ("title", "description", "priority", "role", "model")
                        if k in data
                    }
                    role = changes.get("role", svc.store.get(task_id).role)
                    if role not in svc.config.role_names():
                        raise BoardError(f"unknown role {role!r}")
                    selector = changes.get("model", svc.store.get(task_id).model)
                    if selector is not None and not isinstance(selector, str):
                        raise BoardError("model must be a selector ID or null")
                    svc.config.profile_for(role, svc.settings, selector or None)
                    task = svc.store.update(HUMAN, task_id, **changes)
                case "note":
                    task = svc.store.note(HUMAN, task_id, str(data.get("text", "")))
                case _:
                    return _error(f"unknown action {action}", 404)
        except (BoardError, ValueError) as exc:
            return _error(str(exc))
        if action in ("approve", "requeue"):
            await svc.start()
        return _json(task.model_dump())

    async def answer(request: Request) -> Response:
        svc = await service()
        assert svc.store is not None
        data = await _body(request)
        try:
            svc.store.answer(
                HUMAN, int(request.path_params["question_id"]), str(data.get("answer", ""))
            )
        except (BoardError, ValueError) as exc:
            return _error(str(exc))
        await svc.start()
        return _json({"ok": True})

    async def brief(request: Request) -> Response:
        """A brief for the orchestrator to plan, quietly (no chat)."""
        svc = await service()
        data = await _body(request)
        text = str(data.get("text", "")).strip()
        if not text:
            return _error("the brief is empty")
        await svc.start()
        if svc.scheduler is None:
            return _error(svc.error or "the board can't start", 409)
        task = svc.scheduler.brief(text)
        return _json(task.model_dump(), 201)

    async def chat(request: Request) -> Response:
        svc = await service()
        data = await _body(request)
        text = str(data.get("text", "")).strip()
        if not text:
            return _error("the message is empty")
        try:
            await svc.chat(text)
        except (BoardError, ValueError) as exc:
            return _error(str(exc), 409 if isinstance(exc, BoardError) else 400)
        return _json({"ok": True}, 202)

    async def control(request: Request) -> Response:
        svc = await service()
        match request.path_params["what"]:
            case "run":
                await svc.start()
            case "pause":
                await svc.pause()
            case "interrupt-chat":
                await svc.interrupt_chat()
            case _:
                return _error("unknown control", 404)
        return _json(svc.state())

    async def set_orchestrator_model(request: Request) -> Response:
        svc = await service()
        data = await _body(request)
        selector = data.get("model", "")
        if not isinstance(selector, str):
            return _error("model must be a selector ID")
        try:
            await svc.set_orchestrator_model(selector)
        except (BoardError, ValueError) as exc:
            return _error(str(exc), 409 if svc.chat_busy else 400)
        return _json(svc.state())

    async def refresh_models(_: Request) -> Response:
        svc = await service()
        await svc.refresh_models()
        return _json(svc.state())

    async def set_worker_pool(request: Request) -> Response:
        svc = await service()
        data = await _body(request)
        try:
            await svc.set_worker_pool(data.get("pool"))
        except (BoardError, ValueError) as exc:
            return _error(str(exc), 400)
        return _json(svc.state())

    async def stop_seat(request: Request) -> Response:
        svc = await service()
        stopped = await svc.stop_seat(request.path_params["seat"])
        return _json({"stopped": stopped})

    async def events(request: Request) -> Response:
        svc = await service()
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        queue.put_nowait({"t": "state", **svc.state()})
        for event in list(svc.hub.backlog):
            queue.put_nowait(event)
        svc.hub.clients.add(queue)

        async def stream() -> AsyncIterator[str]:
            try:
                while not await request.is_disconnected():
                    try:
                        event = await asyncio.wait_for(queue.get(), 15)
                    except TimeoutError:
                        yield ": keep-alive\n\n"
                        continue
                    yield f"data: {json.dumps(event)}\n\n"
            finally:
                svc.hub.clients.discard(queue)

        return StreamingResponse(
            stream(), media_type="text/event-stream", headers={"Cache-Control": "no-store"}
        )

    return [
        Route("/api/board", get_state, methods=["GET"]),
        Route("/api/board/events", events, methods=["GET"]),
        Route("/api/board/tasks", create_task, methods=["POST"]),
        Route("/api/board/tasks/{task_id}", get_task, methods=["GET"]),
        Route("/api/board/tasks/{task_id}/{action}", act, methods=["POST"]),
        Route("/api/board/questions/{question_id}/answer", answer, methods=["POST"]),
        Route("/api/board/brief", brief, methods=["POST"]),
        Route("/api/board/chat", chat, methods=["POST"]),
        Route("/api/board/orchestrator-model", set_orchestrator_model, methods=["POST"]),
        Route("/api/board/models/refresh", refresh_models, methods=["POST"]),
        Route("/api/board/worker-pool", set_worker_pool, methods=["POST"]),
        Route("/api/board/control/{what}", control, methods=["POST"]),
        Route("/api/board/seats/{seat}/stop", stop_seat, methods=["POST"]),
    ]


__all__ = ["TERMINAL", "BoardService", "routes_for"]
