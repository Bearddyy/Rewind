"""Running one agent for one task: a Rewind ``Engine`` with the role's tools and prompt."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from rewind import prompts as rewind_prompts
from rewind.board.config import ResolvedRole
from rewind.board.roles import build_toolset
from rewind.board.tools import BoardHandle
from rewind.engine import Engine, EngineConfig, EngineEvent, ProviderFactory
from rewind.provider import OpenAICompatible
from rewind.session import Session


@dataclass
class RunRequest:
    role: ResolvedRole
    handle: BoardHandle
    cwd: Path
    session_path: Path
    reload_session: bool = False
    """Carry on from the saved session instead of starting fresh."""
    listeners: list[Callable[[EngineEvent], None]] = field(
        default_factory=list[Callable[[EngineEvent], None]]
    )


class AgentSession(Protocol):
    """One agent working on one task. It can be sent several messages (nudges, fixes)."""

    @property
    def last_activity(self) -> float:
        """``time.monotonic()`` of the last model or tool activity."""
        ...

    async def send(self, message: str) -> str:
        """Run a turn on this message and return the agent's final reply."""
        ...

    async def aclose(self) -> None: ...


class AgentRuntime(Protocol):
    def open(self, request: RunRequest) -> AgentSession: ...


class RewindSession:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self._last = time.monotonic()
        engine.subscribe(self._touch)

    def _touch(self, event: EngineEvent) -> None:
        self._last = time.monotonic()

    @property
    def last_activity(self) -> float:
        return self._last

    async def send(self, message: str) -> str:
        self._last = time.monotonic()
        reply = await self.engine.run(message)
        return reply.content

    async def aclose(self) -> None:
        await self.engine.tools.aclose()


class RewindRuntime:
    """Starts a Rewind engine per task. Memory, skills and background checks are off: an agent
    here does one small task, and what it learns goes on the board."""

    def __init__(
        self, home: Path, *, provider_factory: ProviderFactory = OpenAICompatible.from_profile
    ) -> None:
        self.home = home
        self.provider_factory = provider_factory

    def open(self, request: RunRequest) -> AgentSession:
        role = request.role
        tools = build_toolset(role.tools, request.handle)
        prompt = role.system_prompt
        if "rewind" in tools.names():
            prompt = f"{prompt.rstrip()}\n\n{rewind_prompts.SUB_REWIND}"
        # The engine runs the prompt through str.format: keep a custom prompt's braces literal.
        prompt = prompt.replace("{", "{{").replace("}", "}}")
        config = EngineConfig(
            model=role.profile,
            cwd=request.cwd,
            home=self.home,
            system_prompt=prompt,
            max_steps=role.max_steps,
            thinking=role.thinking,
            memory="off",
            skills="off",
            reflect=False,
        )
        path = request.session_path
        session = Session.load(path) if request.reload_session and path.is_file() else Session(path)
        engine = Engine(
            config, session=session, tools=tools, provider_factory=self.provider_factory
        )
        for listener in request.listeners:
            engine.subscribe(listener)
        return RewindSession(engine)
