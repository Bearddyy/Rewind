"""The agent loop.

Each step: send the context view to the model, log its reply, run its tool
calls, log their results, then let tools and the engine rewrite the tail of the
context. The engine's own rewrites are:

* failed calls: a step whose calls all failed argument validation is removed
  once a following step makes a valid call, so it looks right first time;
* edit episodes: a run of read/edit/write steps on one file collapses to its
  net change when the model moves on (see :mod:`rewind.episodes`).
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from rewind import episodes, prompts
from rewind.config import ModelProfile
from rewind.messages import (
    AssistantMessage,
    ContentPart,
    SystemMessage,
    TextPart,
    ToolCall,
    ToolMessage,
    UserMessage,
    joined_text,
    new_id,
)
from rewind.provider import CompletionRequest, Delta, OpenAICompatible, Provider
from rewind.session import MessageEntry, Session, previous_step
from rewind.shell import ShellResult, run_shell
from rewind.tools.base import (
    FileTouch,
    StepAction,
    Tool,
    ToolArgumentError,
    ToolParams,
    ToolResult,
    ToolSet,
)

INVALID_TAG = "invalid"
TRIM_HINT = (
    '\n[rewind] If you do not need this output, add rewind(to="trim_last", summary="...") '
    "to your next response."
)


@dataclass(frozen=True)
class ToolStarted:
    call: ToolCall


@dataclass(frozen=True)
class ToolFinished:
    call: ToolCall
    result: ToolMessage


@dataclass(frozen=True)
class Streaming:
    """Part of the model's reply as it is generated (only when streaming)."""

    delta: Delta


EngineEvent = ToolStarted | ToolFinished | Streaming
EventListener = Callable[[EngineEvent], None]
ProviderFactory = Callable[[ModelProfile], Provider]


class StepLimitExceeded(RuntimeError):
    pass


@dataclass(frozen=True)
class EngineConfig:
    model: ModelProfile
    cwd: Path
    home: Path
    system_prompt: str | None = None
    profiles: Mapping[str, ModelProfile] = field(default_factory=dict[str, ModelProfile])
    max_steps: int = 200
    depth: int = 0
    max_depth: int = 2
    trim_hint_chars: int = 1500
    trim_hint_lines: int = 40
    collapse_failed_calls: bool = True
    collapse_edit_episodes: bool = True
    trim_hints: bool = True
    stream: bool = True
    """Stream replies when something is subscribed to the engine's events."""
    params: Mapping[str, Any] = field(default_factory=dict[str, Any])


@dataclass(frozen=True)
class _Prepared:
    call: ToolCall
    tool: Tool[Any] | None
    args: ToolParams | None
    error: str | None


class _StepContext:
    def __init__(
        self, engine: Engine, step: MessageEntry, call: ToolCall, actions: list[StepAction]
    ) -> None:
        self._engine = engine
        self._step = step
        self._call = call
        self._actions = actions

    @property
    def session(self) -> Session:
        return self._engine.session

    @property
    def tools(self) -> ToolSet:
        return self._engine.tools

    @property
    def cwd(self) -> Path:
        return self._engine.config.cwd

    @property
    def data_dir(self) -> Path:
        return self._engine.data_dir

    @property
    def home(self) -> Path:
        return self._engine.config.home

    @property
    def call(self) -> ToolCall:
        return self._call

    @property
    def step(self) -> MessageEntry:
        return self._step

    @property
    def step_message(self) -> AssistantMessage:
        message = self._step.message
        assert isinstance(message, AssistantMessage)
        return message

    def resolve(self, path: str) -> Path:
        return self._engine.resolve(path)

    def after_step(self, action: StepAction) -> None:
        self._actions.append(action)

    async def sh(self, command: str, *, timeout: float = 120.0) -> ShellResult:
        return await run_shell(command, cwd=self.cwd, timeout=timeout)

    async def spawn_agent(
        self,
        prompt: str,
        *,
        model: str | None = None,
        tools: Sequence[str] | None = None,
        system: str | None = None,
    ) -> str:
        return await self._engine.spawn_agent(prompt, model=model, tools=tools, system=system)


class Engine:
    def __init__(
        self,
        config: EngineConfig,
        *,
        session: Session | None = None,
        tools: ToolSet | None = None,
        provider_factory: ProviderFactory = OpenAICompatible.from_profile,
    ) -> None:
        self.config = config
        self.session = session or Session()
        if tools is None:
            from rewind.tools import registry  # importing registers the built-ins

            tools = ToolSet.from_registry(source=registry)
        self.tools = tools
        self._provider_factory = provider_factory
        self.provider = provider_factory(config.model)
        self._listeners: list[EventListener] = []
        self._episode: episodes.Episode | None = None
        self._children: list[Engine] = []
        if self.session.path is not None:
            self.data_dir = self.session.path.with_suffix("")
        else:
            self.data_dir = config.home / "scratch" / new_id()

    # -- public --------------------------------------------------------------

    def subscribe(self, listener: EventListener) -> None:
        self._listeners.append(listener)

    @property
    def system_prompt(self) -> str:
        template = self.config.system_prompt or (
            prompts.SUB_AGENT if self.config.depth else prompts.MAIN
        )
        return prompts.render(template, self.config.cwd)

    def resolve(self, path: str) -> Path:
        candidate = Path(path).expanduser()
        return candidate if candidate.is_absolute() else self.config.cwd / candidate

    async def run(self, user: UserMessage | str) -> AssistantMessage:
        """Run one user turn to completion and return the final reply."""
        if isinstance(user, str):
            user = UserMessage.of(user)
        await self._close_episode(tail=())
        self.session.append(user)
        for _ in range(self.config.max_steps):
            completion = await self.provider.complete(
                CompletionRequest(
                    model=self.config.model.model,
                    messages=[SystemMessage(content=self.system_prompt), *self.session.messages()],
                    tools=self.tools.schemas(),
                    params={**self.config.model.params, **self.config.params},
                ),
                on_delta=self._emit_delta if self.config.stream and self._listeners else None,
            )
            entry = self.session.append(completion.message, usage=completion.usage)
            if not completion.message.tool_calls:
                await self._close_episode(tail=(entry,))
                return completion.message
            await self._run_step(entry)
        await self._close_episode(tail=())
        raise StepLimitExceeded(f"stopped after {self.config.max_steps} steps")

    async def spawn_agent(
        self,
        prompt: str,
        *,
        model: str | None = None,
        tools: Sequence[str] | None = None,
        system: str | None = None,
    ) -> str:
        if self.config.depth >= self.config.max_depth:
            raise RuntimeError(f"sub-agents may only nest {self.config.max_depth} deep")
        profile = self.config.profiles.get(model or "", None)
        if profile is None:
            profile = replace(self.config.model, model=model) if model else self.config.model
        session = None
        if self.session.path is not None:
            session = Session(self.data_dir / "agents" / f"{new_id()}.jsonl")
        names = list(tools) if tools is not None else self.tools.names()
        child = Engine(
            replace(self.config, model=profile, system_prompt=system, depth=self.config.depth + 1),
            session=session,
            tools=ToolSet.from_registry(names),
            provider_factory=self._provider_factory,
        )
        try:
            reply = await child.run(prompt)
        finally:
            await child.aclose()
        return reply.content

    def _emit_delta(self, delta: Delta) -> None:
        for listener in self._listeners:
            listener(Streaming(delta))

    async def aclose(self) -> None:
        await self.tools.aclose()
        await self.provider.aclose()

    # -- steps ---------------------------------------------------------------

    def _prepare(self, call: ToolCall) -> _Prepared:
        tool = self.tools.get(call.name)
        if tool is None:
            names = ", ".join(self.tools.names())
            return _Prepared(call, None, None, f"Unknown tool {call.name!r}. Tools: {names}")
        try:
            return _Prepared(call, tool, tool.parse(call.arguments), None)
        except ToolArgumentError as exc:
            return _Prepared(call, tool, None, str(exc))

    async def _run_step(self, entry: MessageEntry) -> None:
        message = entry.message
        assert isinstance(message, AssistantMessage)
        prepared = [self._prepare(call) for call in message.tool_calls]
        if self.config.collapse_edit_episodes:
            await self._track_episode(entry, prepared)

        actions: list[StepAction] = []
        logged: set[str] = set()
        try:
            for item in prepared:
                for listener in self._listeners:
                    listener(ToolStarted(item.call))
                result = await self._execute(item, _StepContext(self, entry, item.call, actions))
                tool_message = ToolMessage(
                    tool_call_id=item.call.id,
                    name=item.call.name,
                    content=self._with_hints(item, result),
                    is_error=result.is_error,
                )
                self.session.append(tool_message, tags=(INVALID_TAG,) if item.error else ())
                logged.add(item.call.id)
                for listener in self._listeners:
                    listener(ToolFinished(item.call, tool_message))
        except asyncio.CancelledError:
            for item in prepared:
                if item.call.id not in logged:
                    self.session.append(
                        ToolMessage(
                            tool_call_id=item.call.id,
                            name=item.call.name,
                            content=(TextPart(text="[interrupted by the user]"),),
                            is_error=True,
                        )
                    )
            raise

        for action in actions:
            await action()
        if actions:
            if self._episode is not None and self._episode.start_id not in self.session:
                self._episode = None
        elif self.config.collapse_failed_calls and any(item.error is None for item in prepared):
            self._drop_failed_attempts(entry)

    async def _execute(self, item: _Prepared, ctx: _StepContext) -> ToolResult:
        if item.error is not None or item.tool is None or item.args is None:
            return ToolResult.error(item.error or "invalid call")
        try:
            return await item.tool.run(item.args, ctx)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return ToolResult.error(f"{item.call.name} failed: {type(exc).__name__}: {exc}")

    def _with_hints(self, item: _Prepared, result: ToolResult) -> tuple[ContentPart, ...]:
        if not self.config.trim_hints or item.call.name == "rewind" or item.error is not None:
            return result.content
        text = joined_text(result.content)
        if (
            len(text) < self.config.trim_hint_chars
            and text.count("\n") < self.config.trim_hint_lines
        ):
            return result.content
        return (*result.content, TextPart(text=TRIM_HINT))

    def _drop_failed_attempts(self, entry: MessageEntry) -> None:
        """Remove failed attempts that ``entry``'s step corrects.

        Only all-invalid steps directly before this one go, and only if this step
        retries the same tool (or the failure was an unknown tool name, whose
        correction necessarily uses another name). A failed call followed by some
        other tool call stays: the model moved on rather than correcting it.
        """
        view = self.session.view
        start = self.session.index(entry.id)
        message = entry.message
        assert isinstance(message, AssistantMessage)
        retried = {call.name for call in message.tool_calls}
        first_failed: int | None = None
        position = start
        while (step := previous_step(view, position)) is not None:
            if not step.results or not all(INVALID_TAG in r.tags for r in step.results):
                break
            if not all(
                call.name in retried or self.tools.get(call.name) is None
                for call in step.message.tool_calls
            ):
                break
            position -= len(step.entries)
            first_failed = position
        if first_failed is None:
            return
        kept = list(view[start:])
        self.session.cut(view[first_failed].id, kept, reason="failed-call")

    # -- edit episodes -------------------------------------------------------

    async def _track_episode(self, entry: MessageEntry, prepared: list[_Prepared]) -> None:
        valid = [p for p in prepared if p.tool is not None and p.args is not None]
        if not valid:
            return  # all calls invalid: neither continues nor ends an episode
        touches: list[FileTouch | None] = [
            p.tool.touches(p.args) for p in valid if p.tool is not None and p.args is not None
        ]
        paths = {self.resolve(t.path).resolve() for t in touches if t is not None}
        if None in touches or len(paths) != 1:
            await self._close_episode(tail=(entry,))
            return
        path = paths.pop()
        if self._episode is not None and self._episode.path != path:
            await self._close_episode(tail=(entry,))
        if self._episode is None:
            first = next(t for t in touches if t is not None)
            self._episode = episodes.Episode(
                path=path,
                display=first.path,
                start_id=entry.id,
                before=episodes.snapshot(path),
            )
        for touch in touches:
            if touch is not None:
                self._episode.record(touch.writes, touch.whole)

    async def _close_episode(self, tail: Sequence[MessageEntry]) -> None:
        episode, self._episode = self._episode, None
        if episode is None or episode.start_id not in self.session:
            return
        replacement = episodes.collapse(episode)
        if replacement is None:
            return
        self.session.cut(episode.start_id, [*replacement, *tail], reason="edit-episode")
