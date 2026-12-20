"""Sub-agents: started by an agent, running in the background, under its control.

Every engine in a chat shares one :class:`AgentPool`. A sub-agent runs its own
engine on a driver task. Its parent (the main agent or another sub-agent) can
wait for it, message it, interrupt it (stop the current step, keep the context,
wait for a message), pause and resume it (hold before the next request), or kill
it. The user can stop one from the UI.

When a background sub-agent ends, its result is handed to its parent at the
parent's next step (as a note in its context), or, for the main agent when it is
idle, by whoever runs it (the web server wakes it with :meth:`Engine.run_notes`).
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from rewind.messages import AssistantMessage, ToolMessage, UserMessage
from rewind.session import Entry

if TYPE_CHECKING:
    from rewind.engine import Engine, EngineEvent

type Status = Literal["running", "paused", "interrupted", "done", "killed", "stopped", "failed"]
ENDED: frozenset[Status] = frozenset({"done", "killed", "stopped", "failed"})
MESSAGE_PREFIX = "[From the agent that started you]"
NOTE_TAG = "agent-note"
USER_STOPPED_MAIN = (
    "The user stopped it on purpose. Don't start it again or do its task another way "
    "until you have asked the user and they say yes."
)
USER_STOPPED_NESTED = (
    "The user stopped it on purpose. Don't start it again or do its task another way. "
    "Say in your result that the user stopped it, so they can decide what happens next."
)


@dataclass(eq=False)
class SubAgent:
    id: str
    parent: str | None
    """The parent's agent id; None for the main agent."""
    task: str
    model: str
    engine: Engine
    background: bool
    status: Status = "running"
    result: str = ""
    """What the parent gets once it has ended."""
    ingested: bool = False
    """The parent has its result (the UI drops the pane then)."""
    driver: asyncio.Task[None] | None = None
    run_task: asyncio.Task[AssistantMessage] | None = None
    wake: asyncio.Queue[str] = field(default_factory=asyncio.Queue[str])
    ended: asyncio.Event = field(default_factory=asyncio.Event)
    interrupting: bool = False

    def info(self) -> dict[str, object]:
        return {
            "id": self.id,
            "parent": self.parent,
            "task": self.task,
            "model": self.model,
            "status": self.status,
            "background": self.background,
        }


@dataclass(frozen=True)
class AgentStarted:
    agent: SubAgent


@dataclass(frozen=True)
class AgentStatus:
    agent: SubAgent


@dataclass(frozen=True)
class AgentIngested:
    agent: SubAgent


@dataclass(frozen=True)
class AgentEntry:
    """An entry in a sub-agent's log (its context changing)."""

    agent: SubAgent
    entry: Entry


@dataclass(frozen=True)
class AgentEngineEvent:
    """Streaming text, tool starts and the like, from a sub-agent's engine."""

    agent: SubAgent
    event: EngineEvent


PoolEvent = AgentStarted | AgentStatus | AgentIngested | AgentEntry | AgentEngineEvent
PoolListener = Callable[[PoolEvent], None]


class AgentError(ValueError):
    """A control the model asked for that can't be done (message is for the model)."""


class AgentPool:
    def __init__(self) -> None:
        self.agents: dict[str, SubAgent] = {}
        self._listeners: list[PoolListener] = []
        self._count = 0

    def subscribe(self, listener: PoolListener) -> None:
        self._listeners.append(listener)

    def _emit(self, event: PoolEvent) -> None:
        for listener in self._listeners:
            listener(event)

    # -- starting --------------------------------------------------------------

    def start(self, parent: Engine, child: Engine, task: str, *, background: bool) -> SubAgent:
        self._count += 1
        agent = SubAgent(
            id=f"a{self._count}",
            parent=parent.agent_id,
            task=task,
            model=child.config.model.model,
            engine=child,
            background=background,
        )
        child.agent_id = agent.id
        self.agents[agent.id] = agent
        child.session.subscribe(lambda entry: self._emit(AgentEntry(agent, entry)))
        child.subscribe(lambda event: self._emit(AgentEngineEvent(agent, event)))
        self._emit(AgentStarted(agent))
        agent.driver = asyncio.create_task(self._drive(agent))
        return agent

    async def _drive(self, agent: SubAgent) -> None:
        message = UserMessage.of(agent.task)
        try:
            while True:
                agent.run_task = asyncio.create_task(agent.engine.run(message, from_user=False))
                try:
                    reply = await agent.run_task
                except asyncio.CancelledError:
                    if not agent.interrupting:
                        raise
                    agent.interrupting = False
                    self._set(agent, "interrupted")
                    text = await agent.wake.get()
                    message = UserMessage.of(f"{MESSAGE_PREFIX}\n{text}")
                    self._set(agent, "running")
                    continue
                agent.result = (
                    f"Sub-agent {agent.id} finished.\nTask: {_short(agent.task)}\n"
                    f"Result:\n{reply.content or '[no answer]'}"
                )
                self._end(agent, "done")
                return
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            agent.result = f"Sub-agent {agent.id} failed: {type(exc).__name__}: {exc}\n"
            agent.result += _progress(agent)
            self._end(agent, "failed")
        finally:
            await asyncio.shield(agent.engine.aclose())  # its processes, kernels, connections

    # -- state -----------------------------------------------------------------

    def _set(self, agent: SubAgent, status: Status) -> None:
        agent.status = status
        self._emit(AgentStatus(agent))

    def _end(self, agent: SubAgent, status: Status) -> None:
        self._set(agent, status)
        agent.ended.set()

    def get(self, agent_id: str, *, under: str | None) -> SubAgent:
        """A sub-agent started (directly or not) by ``under``; AgentError otherwise."""
        agent = self.agents.get(agent_id)
        if agent is None or not self._descends(agent, under):
            mine = ", ".join(a.id for a in self.under(under)) or "none"
            raise AgentError(f"no sub-agent {agent_id!r} of yours. Yours: {mine}")
        return agent

    def _descends(self, agent: SubAgent, ancestor: str | None) -> bool:
        parent = agent.parent
        while True:
            if parent == ancestor:
                return True
            if parent is None:
                return False
            parent = self.agents[parent].parent

    def under(self, ancestor: str | None) -> list[SubAgent]:
        return [a for a in self.agents.values() if self._descends(a, ancestor)]

    def children(self, parent: str | None) -> list[SubAgent]:
        return [a for a in self.agents.values() if a.parent == parent]

    def pending(self, parent: str | None) -> list[SubAgent]:
        """Background children whose results the parent doesn't have yet."""
        return [a for a in self.children(parent) if a.background and not a.ingested]

    def take_ended(self, parent: str | None) -> list[SubAgent]:
        """Background children that have ended and not been handed over; marks them handed."""
        ended = [a for a in self.pending(parent) if a.status in ENDED]
        for agent in ended:
            self.ingest(agent)
        return ended

    def ingest(self, agent: SubAgent) -> None:
        if not agent.ingested:
            agent.ingested = True
            self._emit(AgentIngested(agent))

    # -- controls --------------------------------------------------------------

    async def wait(
        self, agents: Sequence[SubAgent], *, any_one: bool = False, timeout: float | None = None
    ) -> list[SubAgent]:
        """Wait until all (or any) of ``agents`` have ended; returns those that have."""
        waits = [asyncio.ensure_future(a.ended.wait()) for a in agents if not a.ended.is_set()]
        if waits:
            try:
                await asyncio.wait(
                    waits,
                    timeout=timeout,
                    return_when=asyncio.FIRST_COMPLETED if any_one else asyncio.ALL_COMPLETED,
                )
            finally:
                for w in waits:
                    w.cancel()
        return [a for a in agents if a.status in ENDED]

    def message(self, agent: SubAgent, text: str) -> str:
        if agent.status in ENDED:
            raise AgentError(f"{agent.id} has ended ({agent.status}); start a new sub-agent")
        if agent.status == "interrupted":
            agent.wake.put_nowait(text)
            return f"{agent.id} resumes with your message."
        agent.engine.inbox.append(text)
        return f"{agent.id} gets your message before its next step."

    def interrupt(self, agent: SubAgent) -> str:
        if agent.status in ENDED or agent.status == "interrupted":
            raise AgentError(f"{agent.id} is {agent.status}")
        self.resume(agent)
        if agent.run_task is not None and not agent.run_task.done():
            agent.interrupting = True
            agent.run_task.cancel()
        return f"{agent.id} interrupted; it keeps its context and waits for a message."

    def pause(self, agent: SubAgent) -> str:
        if agent.status != "running":
            raise AgentError(f"{agent.id} is {agent.status}")
        agent.engine.paused = True
        self._set(agent, "paused")
        return f"{agent.id} paused before its next request."

    def resume(self, agent: SubAgent) -> str:
        if agent.status == "paused":
            agent.engine.paused = False
            self._set(agent, "running")
            return f"{agent.id} resumed."
        return f"{agent.id} is {agent.status}"

    async def stop(self, agent: SubAgent, *, by: Literal["user", "agent"]) -> SubAgent:
        """Kill ``agent`` (and its own sub-agents); its result says who stopped it."""
        for child in self.children(agent.id):
            if child.status not in ENDED:
                await self.stop(child, by=by)
        if agent.status in ENDED:
            return agent
        driver = agent.driver
        if driver is not None and not driver.done():
            driver.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await driver
        who = "the user" if by == "user" else "you"
        agent.result = f"Sub-agent {agent.id} was stopped by {who} before it finished.\n"
        agent.result += f"Task: {_short(agent.task)}\n{_progress(agent)}"
        if by == "user":
            agent.result += "\n" + (
                USER_STOPPED_MAIN if agent.parent is None else USER_STOPPED_NESTED
            )
        self._end(agent, "stopped" if by == "user" else "killed")
        return agent

    async def aclose(self) -> None:
        for agent in list(self.agents.values()):
            if agent.driver is not None and not agent.driver.done():
                agent.driver.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await agent.driver


def notes(messages: Sequence[str], ended: Sequence[SubAgent]) -> str:
    """The note an agent gets: messages from its parent, then its sub-agents' results."""
    parts = [f"{MESSAGE_PREFIX}\n{text}" for text in messages]
    parts += [f"[Rewind. engine] {a.result}" for a in ended]
    return "\n\n".join(parts)


def _short(text: str, limit: int = 160) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _progress(agent: SubAgent) -> str:
    view = agent.engine.session.messages()
    calls = sum(len(m.tool_calls) for m in view if isinstance(m, AssistantMessage))
    results = sum(1 for m in view if isinstance(m, ToolMessage))
    last = next(
        (m.content for m in reversed(view) if isinstance(m, AssistantMessage) and m.content),
        "",
    )
    said = f"Its last message: {_short(last, 600)}" if last else "It had not replied yet."
    return f"{said}\nTool calls made: {calls} ({results} results)."
