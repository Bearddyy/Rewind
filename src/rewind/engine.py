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
import contextlib
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, cast

from rewind import copilot, episodes, prompts
from rewind.agents import ENDED, NOTE_TAG, AgentPool, SubAgent, notes
from rewind.browser import BrowserService
from rewind.config import ModelProfile, Thinking
from rewind.history import REFLECTION_TAG
from rewind.learning import MemoryStore, Mode, SkillStore
from rewind.messages import (
    AssistantMessage,
    ContentPart,
    Message,
    SystemMessage,
    TextPart,
    ToolCall,
    ToolMessage,
    UserMessage,
    estimate_tokens,
    joined_text,
    new_id,
    text_parts,
)
from rewind.provider import (
    Completion,
    CompletionRequest,
    Delta,
    DeltaListener,
    OpenAICompatible,
    Provider,
    ToolSchema,
)
from rewind.session import MessageEntry, Session, previous_step, step_end
from rewind.shell import ShellResult, run_shell
from rewind.tools import rewind as rewind_tool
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
TRANSIENT_TAG = "transient"
USER_DELETE = "user:delete"
"""Cut reason: the user removed a message."""
USER_EDIT = "user:edit"
"""Cut reason: the user changed a message (or resent it, dropping what followed)."""

TRIM_HINT = (
    "That output was ~{size} tokens. Perhaps trim it once you have what you need: "
    'rewind(to="trim_last", summary="<what you need, e.g. 47 passed; test_parse fails: '
    'KeyError id at parser.py:88>").'
)
DETOUR_HINT = (
    "That worked after failing earlier; getting here took ~{size} tokens since {point}. "
    'Perhaps rewind and summarise: rewind(to="{point}", summary="<what works now and how, '
    'e.g. the exact command>").'
)
WORK_HINT = (
    "~{size} tokens of work since {point}. "
    "Consider rewinding when you have completed your current (sub)task."
)
INSTRUCTION_LINE = "\nLast user instruction: {text}"
INSTRUCTION_HEAD = 200
INSTRUCTION_TAIL = 100
"""A hint repeats the user's latest instruction, its middle cut if it is longer than these."""
NUDGE = "{context} context, {size} of it this turn. Perhaps rewind and summarise what is done."
REVIEW_TOOLS = frozenset({"memory", "skill_view", "skill_manage"})
"""What the background review may call (the others stay in its schema, for the cache)."""
LEARNING_WRITES = frozenset({"memory", "skill_manage"})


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


@dataclass(frozen=True)
class Reflection:
    """The end-of-turn rewind check: started, then applied, declined, skipped (a rewind
    not worth making), capped or cancelled."""

    state: Literal["started", "applied", "declined", "skipped", "capped", "cancelled"]


@dataclass(frozen=True)
class Review:
    """The background memory/skills review: started, then done or failed."""

    state: Literal["started", "done", "failed", "cancelled"]
    saved: tuple[str, ...] = ()
    """One line per memory or skill change it made."""


@dataclass(frozen=True)
class Learned:
    """A memory or skill change (by the model in the chat, or by a review)."""

    tool: str
    text: str


@dataclass(frozen=True)
class Queued:
    """The user's messages waiting for the running turn's next step (after any change)."""

    messages: tuple[tuple[str, UserMessage], ...]


EngineEvent = ToolStarted | ToolFinished | Streaming | Reflection | Review | Learned | Queued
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
    trim_hint_tokens: int = 4000
    collapse_failed_calls: bool = True
    collapse_edit_episodes: bool = True
    trim_hints: bool = True
    """Hint after output this large (estimated tokens) from these tools:"""
    trim_hint_tools: frozenset[str] = frozenset({"bash", "python"})
    """Command output; file reads are left alone (the model is usually about to use them)."""
    detour_hints: bool = True
    """Hint when something that failed works again: the detour since the failure can go."""
    detour_hint_tokens: int = 1000
    """The smallest detour worth a hint."""
    work_hint_tokens: int = 8000
    """Hint each time work since the user's message or the last rewind grows by this. 0: off."""
    hint_cap: int = 2
    """Most unheeded hints per user message. Each one also doubles the hint thresholds; a
    rewind by the model resets both."""
    rewind_nudge: bool = False
    """A short context-size nudge after every tool step instead of the work hint."""
    stream: bool = True
    """Stream replies when something is subscribed to the engine's events."""
    reflect: bool = True
    """After each turn, ask the model (in the background) whether to rewind it."""
    reflect_min_tokens: int = 2000
    """Skip the question for turns smaller than this (estimated tokens after the user's message)."""
    reflect_count_reasoning: bool = True
    """Count the model's reasoning towards ``reflect_min_tokens``."""
    reflect_grace: float = 1.0
    """Seconds a new user message waits for a running reflection before cancelling it."""
    reflect_thinking_cap: int = 2000
    """Estimated tokens of thinking the check (and the review) may do before it is cut off
    and made to answer from what it has.

    Only thinking counts: once the answer or tool call starts, there is no limit. 0: off.
    """
    memory: Mode = "learn"
    """off: no memory. use: saved memory in the system prompt. learn: also the memory tool
    and the background review."""
    skills: Mode = "learn"
    """off: no skills. use: listed in the system prompt, skill_view. learn: also skill_manage
    and the background review."""
    memory_review_turns: int = 10
    """Review the chat for memory every this many user messages (learn mode). 0: never."""
    skill_review_calls: int = 15
    """Review the work for skills every this many tool calls (learn mode). 0: never."""
    review_max_steps: int = 12
    allowed_tools: frozenset[str] | None = None
    """Only these tools may run (others stay in the schema). The review uses this."""
    step_thinking_cap: int = 0
    """Thinking cap for every request in :meth:`Engine.run` (the review uses this). 0: off."""
    thinking: Thinking = "auto"
    """Sent as ``reasoning_effort`` (auto: not sent)."""
    params: Mapping[str, Any] = field(default_factory=dict[str, Any])


@dataclass(frozen=True)
class _Prepared:
    call: ToolCall
    tool: Tool[Any] | None
    args: ToolParams | None
    error: str | None


@dataclass
class _HintState:
    """Rewind-hint bookkeeping for one user message (see ``Engine._with_hints``)."""

    given: int = 0
    """Hints given since the user's message or the model's last rewind."""
    scale: int = 1
    """Multiplier on the hint thresholds; doubles with each unheeded hint."""
    detour_start: str | None = None
    """The step whose call failed first, while a detour is open."""
    failed: set[str] = field(default_factory=set[str])
    """Signatures of the calls that failed in the open detour."""
    pending: str = ""
    """The current step's hint, sent as a message once all its results are in."""
    pending_capped: bool = True
    """False for the nudge: it comes every step, outside the cap."""


class _StepContext:
    def __init__(
        self,
        engine: Engine,
        step: MessageEntry,
        call: ToolCall,
        actions: list[StepAction],
        result_id: str,
    ) -> None:
        self._engine = engine
        self._step = step
        self._call = call
        self._actions = actions
        self._result_id = result_id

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
    def browser(self) -> BrowserService:
        return self._engine.browser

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

    @property
    def result_id(self) -> str:
        return self._result_id

    def resolve(self, path: str) -> Path:
        return self._engine.resolve(path)

    def after_step(self, action: StepAction) -> None:
        self._actions.append(action)

    def end_turn(self) -> None:
        self._engine.end_turn_requested = True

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

    def start_agent(
        self,
        prompt: str,
        *,
        model: str | None = None,
        tools: Sequence[str] | None = None,
        background: bool = False,
    ) -> SubAgent:
        return self._engine.start_agent(prompt, model=model, tools=tools, background=background)

    async def wait_agent(self, agent: SubAgent) -> str:
        return await self._engine.wait_agent(agent)

    @property
    def agents(self) -> AgentPool:
        return self._engine.agents

    @property
    def agent_id(self) -> str | None:
        return self._engine.agent_id


class Engine:
    def __init__(
        self,
        config: EngineConfig,
        *,
        session: Session | None = None,
        tools: ToolSet | None = None,
        provider_factory: ProviderFactory = OpenAICompatible.from_profile,
        pool: AgentPool | None = None,
        browser: BrowserService | None = None,
    ) -> None:
        self.config = config
        self.agents = pool or AgentPool()
        """Sub-agents of every engine in this chat (shared down the tree)."""
        self._owns_pool = pool is None
        self.agent_id: str | None = None
        """This engine's sub-agent id; None for the main agent."""
        self.inbox: list[str] = []
        self.queued: list[tuple[str, UserMessage]] = []
        """The user's messages sent during a turn; they go in at its next step."""
        """Messages from the parent, delivered before the next request."""
        self._resume = asyncio.Event()
        self._resume.set()
        self.session = session or Session()
        if tools is None:
            from rewind.tools import registry  # importing registers the built-ins

            tools = ToolSet.from_registry(source=registry)
        self.tools = tools
        self._provider_factory = provider_factory
        self.provider = provider_factory(config.model)
        self._retired: list[Provider] = []
        self._listeners: list[EventListener] = []
        self._episode: episodes.Episode | None = None
        self._children: list[Engine] = []
        self._reflection: asyncio.Task[None] | None = None
        self._review: asyncio.Task[None] | None = None
        self._turns_unreviewed = 0
        self._calls_unreviewed = 0
        self.learned = self._read_learned()
        """Memory and skills as of engine start (or the last :meth:`set_modes`), frozen so
        the system prompt stays the same all session."""
        self.end_turn_requested = False
        self._hints = _HintState()  # per user message
        if self.session.path is not None:
            self.data_dir = self.session.path.with_suffix("")
        else:
            self.data_dir = config.home / "scratch" / new_id()
        self.browser = browser or BrowserService(self.data_dir / "browser")
        self._owns_browser = browser is None

    # -- public --------------------------------------------------------------

    def subscribe(self, listener: EventListener) -> None:
        self._listeners.append(listener)

    @property
    def system_prompt(self) -> str:
        template = self.config.system_prompt or (
            prompts.SUB_AGENT if self.config.depth else prompts.MAIN
        )
        if self.config.depth and self.tools.get("rewind"):
            template = prompts.SUB_REWIND + "\n" + template  # before the agent's own prompt
        rendered = prompts.render(template, self.config.cwd)
        return f"{rendered}\n{self.learned}" if self.learned else rendered

    def set_modes(self, *, memory: Mode | None = None, skills: Mode | None = None) -> None:
        """Change the memory and skills modes; re-reads them into the system prompt.

        Leaving learn stops a running review, so nothing is saved after that.
        """
        leaving = (memory not in (None, "learn") and self.config.memory == "learn") or (
            skills not in (None, "learn") and self.config.skills == "learn"
        )
        if leaving and self._review is not None and not self._review.done():
            self._review.cancel()
        self.config = replace(
            self.config,
            memory=memory or self.config.memory,
            skills=skills or self.config.skills,
        )
        self.learned = self._read_learned()

    def set_model(
        self, *, profile: ModelProfile | None = None, thinking: Thinking | None = None
    ) -> None:
        """Switch model (and endpoint, if it differs) and thinking from the next request on."""
        profile = profile or self.config.model
        if not profile.same_endpoint(self.config.model):
            # requests already under way (the check, a review) keep the old one
            self._retired.append(self.provider)
            self.provider = self._provider_factory(profile)
        self.config = replace(self.config, model=profile, thinking=thinking or self.config.thinking)

    def _read_learned(self) -> str:
        if self.config.depth:
            return ""
        memory = MemoryStore(self.config.home, self.config.cwd).prompt_section(self.config.memory)
        skills = SkillStore(self.config.home).prompt_section(self.config.skills)
        return "\n".join(s for s in (memory, skills) if s)

    def hidden_tools(self) -> frozenset[str]:
        """Tools the chat's memory and skills modes hide from the model."""
        hidden: set[str] = set()
        if self.config.depth or self.config.memory != "learn":
            hidden.add("memory")
        if self.config.depth or self.config.skills == "off":
            hidden |= {"skill_view", "skill_manage"}
        elif self.config.skills == "use":
            hidden.add("skill_manage")
        return frozenset(hidden)

    def schemas(self) -> list[ToolSchema]:
        hidden = self.hidden_tools()
        return [s for s in self.tools.schemas() if s.name not in hidden]

    def resolve(self, path: str) -> Path:
        candidate = Path(path).expanduser()
        return candidate if candidate.is_absolute() else self.config.cwd / candidate

    @property
    def paused(self) -> bool:
        return not self._resume.is_set()

    @paused.setter
    def paused(self, value: bool) -> None:
        if value:
            self._resume.clear()
        else:
            self._resume.set()

    async def run(
        self, user: UserMessage | str, *, from_user: bool = True, tags: tuple[str, ...] = ()
    ) -> AssistantMessage:
        """Run one turn to completion and return the final reply.

        ``from_user=False`` for turns the engine starts (a sub-agent's task, notes
        waking the main agent): no user request, and not counted for reviews.
        """
        if isinstance(user, str):
            user = UserMessage.of(user)
        await self.finish_reflection(self.config.reflect_grace)
        await self._close_episode(tail=())
        user_entry = self.session.append(user, tags=tags)
        self.end_turn_requested = False
        self._hints = _HintState()
        if from_user:
            self._turns_unreviewed += 1
        # Only the first request answers the user; tool follow-ups, sub-agents and
        # reviews are the agent's (Copilot counts only the user's as premium requests).
        main = self.config.depth == 0 and self.config.allowed_tools is None
        for step in range(self.config.max_steps):
            await self._resume.wait()  # paused by the parent
            self._take_notes()
            answering = self._take_queued() or (from_user and step == 0)
            completion = await self._complete(
                [SystemMessage(content=self.system_prompt), *self.session.messages()],
                cap=self.config.step_thinking_cap,
                cutoff=prompts.STEP_CUTOFF,
                on_delta=self._emit_delta if self.config.stream and self._listeners else None,
                initiator="user" if main and answering else "agent",
            )
            entry = self.session.append(completion.message, usage=completion.usage)
            self._drop_transient(entry)
            if not completion.message.tool_calls:
                if self.queued:
                    continue  # the user wrote while this reply came: answer that in this turn
                if await self._await_children():
                    continue  # a sub-agent waits for its own sub-agents, then carries on
                await self._close_episode(tail=(entry,))
                self._start_review()  # sees the turn as it happened, before any rewind
                self._start_reflection(user_entry.id, entry.id)
                return completion.message
            await self._run_step(entry)
            if self.end_turn_requested:  # e.g. a rewind that went back past this turn
                self.end_turn_requested = False
                await self._close_episode(tail=())
                self._start_review()
                last = self.session.view[-1].message if self.session.view else None
                return last if isinstance(last, AssistantMessage) else completion.message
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
        """Run a sub-agent to the end and return its result (blocking)."""
        agent = self.start_agent(prompt, model=model, tools=tools, system=system)
        return await self.wait_agent(agent)

    def start_agent(
        self,
        prompt: str,
        *,
        model: str | None = None,
        tools: Sequence[str] | None = None,
        system: str | None = None,
        background: bool = False,
    ) -> SubAgent:
        if self.config.depth >= self.config.max_depth:
            raise RuntimeError(f"sub-agents may only nest {self.config.max_depth} deep")
        profile = self.config.profiles.get(model or "", None)
        if profile is None:
            if model and model.startswith(copilot.PREFIX):
                profile = copilot.resolve(self.config.model, self.config.home, model)
            elif model:
                profile = replace(self.config.model, model=model)
            else:
                profile = self.config.model
        session = None
        if self.session.path is not None:
            session = Session(self.data_dir / "agents" / f"{new_id()}.jsonl")
        names = list(tools) if tools is not None else self.tools.names()
        child = Engine(
            replace(self.config, model=profile, system_prompt=system, depth=self.config.depth + 1),
            session=session,
            tools=ToolSet.from_registry(names, exclude=("rewind_turn",)),  # it has no check
            provider_factory=self._provider_factory,
            pool=self.agents,
            browser=self.browser,
        )
        return self.agents.start(self, child, prompt, background=background)

    async def wait_agent(self, agent: SubAgent) -> str:
        """Wait for ``agent`` and hand over its result; stopping the wait stops it (the user)."""
        try:
            await self.agents.wait([agent])
        except asyncio.CancelledError:
            await self.agents.stop(agent, by="user")
            self.agents.ingest(agent)
            raise
        self.agents.ingest(agent)
        return agent.result

    def queue(self, message: UserMessage) -> str:
        """Send the user's message to the running turn: it goes in at the next step
        (after the current request and its tool calls). Returns an id for :meth:`unqueue`."""
        queue_id = new_id()
        self.queued.append((queue_id, message))
        self._emit(Queued(tuple(self.queued)))
        return queue_id

    def unqueue(self, queue_id: str) -> UserMessage | None:
        """Take back a queued message that hasn't gone in yet."""
        for index, (qid, message) in enumerate(self.queued):
            if qid == queue_id:
                del self.queued[index]
                self._emit(Queued(tuple(self.queued)))
                return message
        return None

    def drain_queue(self) -> list[UserMessage]:
        """Take back every queued message (a stopped turn hands them back to the user)."""
        messages = [m for _, m in self.queued]
        if messages:
            self.queued = []
            self._emit(Queued(()))
        return messages

    # -- the user's own edits to the context ------------------------------------------

    async def delete_message(self, entry_id: str) -> None:
        """Remove a message from the context: a user message, or a reply with its tool
        results. Like a rewind it is a cut (``user:delete``): the log keeps the original.
        Only between turns."""
        await self.cancel_reflection()
        view = self.session.view
        index = self._editable(entry_id)
        rest = view[step_end(view, index) :]
        self.session.cut(entry_id, list(rest), reason=USER_DELETE)

    async def edit_message(self, entry_id: str, text: str, *, resend: bool = False) -> Message:
        """Change a message's text in the context (a cut, ``user:edit``) and return the
        edited message. A user message keeps its images; a reply keeps its thinking and
        tool calls. ``resend`` (user messages only) drops it and everything after it
        instead: the caller runs the returned message as the next turn. Only between turns."""
        await self.cancel_reflection()
        view = self.session.view
        index = self._editable(entry_id)
        entry = view[index]
        message = entry.message
        edited: Message
        if isinstance(message, UserMessage):
            images = [p for p in message.content if not isinstance(p, TextPart)]
            edited = message.model_copy(update={"content": (*text_parts(text), *images)})
        elif resend:
            raise ValueError("only a user message can be resent")
        else:
            edited = message.model_copy(update={"content": text})
        if resend:
            self.session.cut(entry_id, [], reason=USER_EDIT)
        else:
            replacement = MessageEntry(id=new_id(), message=edited, tags=entry.tags)
            self.session.cut(entry_id, [replacement, *view[index + 1 :]], reason=USER_EDIT)
        return edited

    def _editable(self, entry_id: str) -> int:
        """View index of a message the user may delete or edit (not a tool result)."""
        index = self.session.index(entry_id)
        if isinstance(self.session.view[index].message, ToolMessage):
            raise ValueError("a tool result goes with its call: delete the reply that made it")
        return index

    async def run_queued(self) -> AssistantMessage | None:
        """Start a turn with messages queued after the last one ended."""
        if not self.queued:
            return None
        _, first = self.queued.pop(0)
        self._emit(Queued(tuple(self.queued)))
        return await self.run(first)  # the rest go in at its first step

    def _take_queued(self) -> bool:
        if not self.queued:
            return False
        messages, self.queued = self.queued, []
        for _, message in messages:
            self.session.append(message)
            self._turns_unreviewed += 1
        self._emit(Queued(()))
        return True

    def _take_notes(self) -> None:
        """Put the parent's messages and ended sub-agents' results into the context."""
        messages, self.inbox = self.inbox, []
        ended = self.agents.take_ended(self.agent_id)
        if messages or ended:
            self.session.append(UserMessage.of(notes(messages, ended)), tags=(NOTE_TAG,))

    async def _await_children(self) -> bool:
        """For a sub-agent about to finish: wait for a background sub-agent of its own.

        True when there is a result to read (the loop goes on); the main agent
        never waits here: its turn ends and the results wake it later.
        """
        if self.agent_id is None:
            return False
        pending = self.agents.pending(self.agent_id)
        if not pending:
            return bool(self.inbox)
        await self.agents.wait([a for a in pending if a.status not in ENDED], any_one=True)
        return True

    def has_notes(self) -> bool:
        """Results (or messages) waiting for this agent's next step."""
        return bool(self.inbox) or any(
            a.status in ENDED for a in self.agents.pending(self.agent_id)
        )

    async def run_notes(self) -> AssistantMessage | None:
        """Wake the main agent with sub-agent results that arrived while it was idle."""
        messages, self.inbox = self.inbox, []
        ended = self.agents.take_ended(self.agent_id)
        if not (messages or ended):
            return None
        note = UserMessage.of(notes(messages, ended))
        return await self.run(note, from_user=False, tags=(NOTE_TAG,))

    # -- end-of-turn reflection ---------------------------------------------------

    async def settle(self) -> None:
        """Wait for the background reflection and review to finish (tests and evals).

        Cancelling the caller cancels only the wait, not the tasks.
        """
        tasks = {t for t in (self._reflection, self._review) if t is not None}
        if tasks:
            await asyncio.wait(tasks)

    @property
    def reflecting(self) -> bool:
        return self._reflection is not None and not self._reflection.done()

    async def finish_reflection(self, timeout: float) -> None:
        """Give a running reflection ``timeout`` seconds to finish, then cancel it."""
        task = self._reflection
        if task is not None and not task.done() and timeout > 0:
            await asyncio.wait({task}, timeout=timeout)
        await self.cancel_reflection()

    async def cancel_reflection(self) -> None:
        task, self._reflection = self._reflection, None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    def _start_reflection(self, user_id: str, reply_id: str) -> None:
        if self.config.reflect and self.config.depth == 0 and self.tools.get("rewind_turn"):
            self._reflection = asyncio.create_task(self._reflect(user_id, reply_id))

    # -- background memory/skills review ---------------------------------------------

    @property
    def reviewing(self) -> bool:
        return self._review is not None and not self._review.done()

    def _start_review(self) -> None:
        """Fork a review of the chat so far, if memory or skills are due one.

        It runs on a copy of the context, so new messages and rewinds don't touch
        it, and nothing waits for it. One at a time: if one is still running, the
        due counts carry over to the next turn.
        """
        config = self.config
        if config.depth or config.allowed_tools is not None or self.reviewing:
            return
        memory = (
            config.memory == "learn"
            and config.memory_review_turns > 0
            and self._turns_unreviewed >= config.memory_review_turns
        )
        skills = (
            config.skills == "learn"
            and config.skill_review_calls > 0
            and self._calls_unreviewed >= config.skill_review_calls
        )
        if not (memory or skills):
            return
        if memory:
            self._turns_unreviewed = 0
        if skills:
            self._calls_unreviewed = 0
        if memory and skills:
            prompt = prompts.BOTH_REVIEW
        else:
            prompt = prompts.MEMORY_REVIEW if memory else prompts.SKILL_REVIEW
        self._review = asyncio.create_task(self._run_review(list(self.session.view), prompt))

    async def _run_review(self, snapshot: list[MessageEntry], prompt: str) -> None:
        path = None
        if self.session.path is not None:
            path = self.data_dir / "reviews" / f"{new_id()}.jsonl"
        config = replace(
            self.config,
            reflect=False,
            allowed_tools=REVIEW_TOOLS,
            max_steps=self.config.review_max_steps,
            step_thinking_cap=self.config.reflect_thinking_cap,
            collapse_failed_calls=False,
            collapse_edit_episodes=False,
            trim_hints=False,
            detour_hints=False,
            work_hint_tokens=0,
            rewind_nudge=False,
            stream=False,
        )
        provider = self.provider
        fork = Engine(
            config,
            session=Session.fork(snapshot, path),
            tools=self.tools,  # shared: only memory and skill tools run, and they hold no state
            provider_factory=lambda _: provider,
            browser=self.browser,
        )
        fork.learned = self.learned  # the same system prompt, so the prompt cache holds
        saved: list[str] = []

        def on_event(event: EngineEvent) -> None:
            if isinstance(event, Learned):
                saved.append(event.text)
                self._emit(event)

        fork.subscribe(on_event)
        self._emit(Review("started"))
        state: Literal["done", "failed", "cancelled"] = "failed"
        try:
            await fork.run(UserMessage.of(prompt))
            state = "done"
        except StepLimitExceeded:
            state = "done"  # what it saved stays saved
        except asyncio.CancelledError:
            state = "cancelled"
            raise
        except Exception:
            state = "failed"
        finally:
            # not fork.aclose(): the tools and provider belong to this engine
            self._emit(Review(state, tuple(saved)))

    def _emit(self, event: EngineEvent) -> None:
        for listener in self._listeners:
            listener(event)

    async def _reflect(self, user_id: str, reply_id: str) -> None:
        """Ask whether to rewind this turn; undo the question if not.

        Any turn qualifies: thinking, tool calls and the reply itself can all be
        folded into the summary ("the answer is 48"). Anything other than a valid
        rewind (a plain answer, another tool, a bad target) cuts back to just
        before the question, leaving the context exactly as it was.
        """
        session = self.session
        if user_id not in session or reply_id not in session:
            return
        view = session.view
        start, end = session.index(user_id), session.index(reply_id)
        turn = view[start + 1 : end + 1]  # everything after the user's message, reply included
        if sum(self._reflect_size(e.message) for e in turn) < self.config.reflect_min_tokens:
            return
        points = rewind_tool.menu(
            view,
            end + 1,
            rewind_tool.MENU_LIMIT,
            how=rewind_tool.TURN_HOW,
            tokens=self.session.tokens,
        )
        question = session.append(
            UserMessage.of(prompts.REFLECT.format(points=points)), tags=(REFLECTION_TAG,)
        )
        self._emit(Reflection("started"))
        outcome: Literal["applied", "declined", "skipped", "capped", "cancelled"] = "declined"
        try:
            completion = await self._reflection_answer()
            answer = session.append(
                completion.message, usage=completion.usage, tags=(REFLECTION_TAG,)
            )
            parsed = self._parse_check(answer, reply_id)
            if isinstance(parsed, str):
                # Its call has a fixed shape that is easy to get slightly wrong: one more go.
                message = answer.message
                assert isinstance(message, AssistantMessage)
                for call in message.tool_calls:
                    session.append(
                        ToolMessage(
                            tool_call_id=call.id,
                            name=call.name,
                            content=(TextPart(text=prompts.REFLECT_RETRY.format(error=parsed)),),
                            is_error=True,
                        ),
                        tags=(REFLECTION_TAG,),
                    )
                completion = await self._reflection_answer()
                answer = session.append(
                    completion.message, usage=completion.usage, tags=(REFLECTION_TAG,)
                )
                parsed = self._parse_check(answer, reply_id)
            if isinstance(parsed, tuple):
                outcome = await self._apply_reflection(answer, reply_id, *parsed)
        except asyncio.CancelledError:
            outcome = "cancelled"
            raise
        except ThinkingCapReached:
            outcome = "capped"
        except Exception:
            outcome = "declined"
        finally:
            if outcome != "applied" and question.id in session:
                session.cut(question.id, [], reason=f"reflect-{outcome}")
            self._emit(Reflection(outcome))

    async def _reflection_answer(self) -> Completion:
        """Ask the check's question; if it thinks past the cap, cut it off and make it answer.

        The cut-off thinking goes back as the start of the assistant message, with
        a line telling it to answer now, so the model closes its thinking and
        answers from what it had. A second overrun gives up (ThinkingCapReached).
        """
        messages: list[Message] = [
            SystemMessage(content=self.system_prompt),
            *self.session.messages(),
        ]
        return await self._complete(
            messages, cap=self.config.reflect_thinking_cap, cutoff=prompts.REFLECT_CUTOFF
        )

    async def _complete(
        self,
        messages: Sequence[Message],
        *,
        cap: int,
        cutoff: str,
        on_delta: DeltaListener | None = None,
        initiator: Literal["user", "agent"] = "agent",
    ) -> Completion:
        """One model request; if it thinks past ``cap``, cut it off and make it answer.

        The cut-off thinking goes back as the start of the assistant message, with
        ``cutoff`` telling it to answer now, so the model closes its thinking and
        answers from what it had. A second overrun raises ThinkingCapReached.
        """

        params = {**self.config.model.params, **self.config.params}
        if self.config.thinking != "auto":
            params["reasoning_effort"] = self.config.thinking

        def request(extra: Sequence[Message] = ()) -> CompletionRequest:
            return CompletionRequest(
                model=self.config.model.model,
                messages=[*messages, *extra],
                tools=self.schemas(),
                params=params,
                initiator=initiator,
            )

        if not cap or not getattr(self.provider, "prefills_reasoning", True):
            # a hosted model can't be handed its thinking to finish, so no cap there
            return await self.provider.complete(request(), on_delta=on_delta)
        limit = _ThinkingCap(cap, then=on_delta)
        try:
            return await self.provider.complete(request(), on_delta=limit)
        except ThinkingCapReached:
            pass
        thinking = f"{limit.text}\n\n{cutoff}"
        prefill = AssistantMessage(content="", reasoning=thinking)
        forced = await self.provider.complete(
            request([prefill]), on_delta=_ThinkingCap(cap, then=on_delta)
        )
        message = forced.message.model_copy(
            update={"reasoning": f"{thinking}\n{forced.message.reasoning or ''}".rstrip()}
        )
        return replace(forced, message=message)

    def _parse_check(
        self, answer: MessageEntry, reply_id: str
    ) -> tuple[rewind_tool.RewindTurnParams, int] | str | None:
        """The check's rewind_turn call and the view index it cuts from.

        None: no rewind (a plain answer, or some other tool). A string: a rewind
        attempt that can't be used, and why, so the model can have one more go.
        """
        message = answer.message
        assert isinstance(message, AssistantMessage)
        tool = self.tools.get("rewind_turn")
        calls = message.tool_calls
        if tool is None or not calls:
            return None
        names = {c.name for c in calls}
        if not names & rewind_tool.REWIND_TOOLS:
            return None
        call, *others = calls
        if others:
            return "Call rewind_turn alone."
        if call.name != "rewind_turn":
            return f"{call.name} is for mid-turn. The points are listed above."
        try:
            args = tool.parse(call.arguments)
        except ToolArgumentError as exc:
            return str(exc)
        assert isinstance(args, rewind_tool.RewindTurnParams)
        to = args.to.strip()
        if not args.summary.strip():
            return "summary is required (it is your memory of what is removed)."
        if to in ("trim_last", "drop_last", "list", "list_all"):
            return f"to={to!r} doesn't work here: pick a point listed above, or drop_work."
        turn_end = self.session.index(reply_id) + 1  # the question sits here
        cut = rewind_tool.resolve_target(to, self.session.view, turn_end)
        if isinstance(cut, str):
            return cut
        return args, cut

    def _reflect_size(self, message: Message) -> int:
        size = estimate_tokens(message)
        if not self.config.reflect_count_reasoning and isinstance(message, AssistantMessage):
            size -= len(message.reasoning or "") // 4
        return size

    async def _apply_reflection(
        self,
        answer: MessageEntry,
        reply_id: str,
        args: rewind_tool.RewindTurnParams,
        cut: int,
    ) -> Literal["applied", "declined", "skipped"]:
        """Make the check's rewind, unless it removes nothing or frees too little
        (``rewind_tool.MIN_SAVING``): then it's as if the check was never asked."""
        message = answer.message
        assert isinstance(message, AssistantMessage)
        to, summary = args.to.strip(), args.summary.strip()
        # Kept in history as a plain rewind, like one made mid-turn.
        arguments = json.dumps({"to": to, "summary": summary})
        call = ToolCall(id=message.tool_calls[0].id, name="rewind", arguments=arguments)
        view = self.session.view
        reply_index = self.session.index(reply_id)
        turn_end = reply_index + 1  # the question sits here
        log = self.session.entries
        if args.keep_reply:
            # The reply's text stays as sent; its thinking goes with the rest.
            reply = view[reply_index]
            message = reply.message
            assert isinstance(message, AssistantMessage)
            removed = list(view[cut:reply_index])
            gone = list(removed)
            if message.reasoning:
                thinking = AssistantMessage(content="", reasoning=message.reasoning)
                gone.append(MessageEntry(id=reply.id, message=thinking))
            if not gone:
                return "declined"  # nothing to remove
            replacement = await rewind_tool.rewound_step(
                self.tools,
                gone,
                answer,
                call,
                summary,
                stop=False,
                log=log,
                tokens=self.session.tokens,
            )
            kept = message.model_copy(update={"reasoning": None})
            replacement.append(MessageEntry(id=reply.id, message=kept, tags=reply.tags))
            removed.append(reply)
        else:
            removed = list(view[cut:turn_end])
            replacement = await rewind_tool.rewound_step(
                self.tools,
                removed,
                answer,
                call,
                summary,
                stop=True,
                log=log,
                tokens=self.session.tokens,
            )
        if rewind_tool.saving(removed, replacement) < rewind_tool.MIN_SAVING:
            return "skipped"
        self.session.cut(removed[0].id, replacement, reason="rewind:reflect")
        return "applied"

    def _emit_delta(self, delta: Delta) -> None:
        for listener in self._listeners:
            listener(Streaming(delta))

    async def aclose(self) -> None:
        if self._owns_pool:
            await self.agents.aclose()
        await self.cancel_reflection()
        review, self._review = self._review, None
        if review is not None and not review.done():
            review.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await review
        await self.tools.aclose()
        if self._owns_browser:
            await self.browser.aclose()
        await self.provider.aclose()
        for provider in self._retired:
            await provider.aclose()

    # -- steps ---------------------------------------------------------------

    def _prepare(self, call: ToolCall) -> _Prepared:
        hidden = self.hidden_tools()
        tool = self.tools.get(call.name) if call.name not in hidden else None
        if tool is None:
            names = ", ".join(n for n in self.tools.names() if n not in hidden)
            return _Prepared(call, None, None, f"Unknown tool {call.name!r}. Tools: {names}")
        allowed = self.config.allowed_tools
        if allowed is not None and call.name not in allowed:
            names = ", ".join(sorted(allowed))
            return _Prepared(call, tool, None, f"Not available here. Only: {names}")
        try:
            return _Prepared(call, tool, tool.parse(call.arguments), None)
        except ToolArgumentError as exc:
            return _Prepared(call, tool, None, str(exc))

    async def _run_step(self, entry: MessageEntry) -> None:
        message = entry.message
        assert isinstance(message, AssistantMessage)
        prepared = [self._prepare(call) for call in message.tool_calls]
        self._calls_unreviewed += len(prepared)
        if self.config.collapse_edit_episodes:
            await self._track_episode(entry, prepared)

        actions: list[StepAction] = []
        logged: set[str] = set()
        # each result's id, handed out before its tool runs so the tool can name it
        result_ids = {item.call.id: new_id() for item in prepared}
        work_before = self._work_since_rewind(before=entry.id)
        self._hints.pending = ""
        try:
            done: list[tuple[int, _Prepared, ToolResult]] = []
            start = 0
            while start < len(prepared):
                # neighbouring calls of a concurrent tool (sub-agents) run at once
                end = start + 1
                while (
                    _concurrent(prepared[start])
                    and end < len(prepared)
                    and _concurrent(prepared[end])
                ):
                    end += 1
                group = prepared[start:end]
                for item in group:
                    for listener in self._listeners:
                        listener(ToolStarted(item.call))
                results = await asyncio.gather(
                    *(
                        self._execute(
                            i, _StepContext(self, entry, i.call, actions, result_ids[i.call.id])
                        )
                        for i in group
                    )
                )
                done = [
                    (start + n, item, result)
                    for n, (item, result) in enumerate(zip(group, results, strict=True))
                ]
                start = end
                self._log_results(done, prepared, logged, work_before, entry.id, result_ids)
        except asyncio.CancelledError:
            for item in prepared:
                if item.call.id not in logged:
                    self.session.append(
                        ToolMessage(
                            tool_call_id=item.call.id,
                            name=item.call.name,
                            content=(TextPart(text="[interrupted by the user]"),),
                            is_error=True,
                        ),
                        entry_id=result_ids[item.call.id],
                    )
            raise

        self._give_hint()
        for action in actions:
            await action()
        if actions:
            if self._episode is not None and self._episode.start_id not in self.session:
                self._episode = None
        elif self.config.collapse_failed_calls and any(item.error is None for item in prepared):
            self._drop_failed_attempts(entry)

    def _log_results(
        self,
        done: Sequence[tuple[int, _Prepared, ToolResult]],
        prepared: Sequence[_Prepared],
        logged: set[str],
        work_before: int,
        step_id: str,
        result_ids: Mapping[str, str],
    ) -> None:
        for index, item, result in done:
            tool_message = ToolMessage(
                tool_call_id=item.call.id,
                name=item.call.name,
                content=self._with_hints(
                    item,
                    result,
                    last=index == len(prepared) - 1,
                    work_before=work_before,
                    step_id=step_id,
                ),
                is_error=result.is_error,
            )
            tags = (INVALID_TAG,) if item.error else (TRANSIENT_TAG,) if result.transient else ()
            self.session.append(tool_message, tags=tags, entry_id=result_ids[item.call.id])
            logged.add(item.call.id)
            for listener in self._listeners:
                listener(ToolFinished(item.call, tool_message))
            if item.call.name in LEARNING_WRITES and not item.error and not result.is_error:
                self._emit(Learned(item.call.name, _learned_line(item.call)))

    async def _execute(self, item: _Prepared, ctx: _StepContext) -> ToolResult:
        if item.error is not None or item.tool is None or item.args is None:
            return ToolResult.error(item.error or "invalid call")
        try:
            return await item.tool.run(item.args, ctx)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return ToolResult.error(f"{item.call.name} failed: {type(exc).__name__}: {exc}")

    def _with_hints(
        self,
        item: _Prepared,
        result: ToolResult,
        *,
        last: bool,
        work_before: int,
        step_id: str,
    ) -> tuple[ContentPart, ...]:
        """Note the rewind hint this result earns, if any (ported from rewind-pi).

        Hints come when acting on them pays, not at every chance, so they aren't
        learned to be ignored:

        - detour: a failure opens a detour (no hint yet); when a later call does
          what failed (same program, or same tool and target), the hint names
          the point before the failure and the size, if it's worth a rewind;
        - trim: large command output (``trim_hint_tools``), not file reads;
        - work: on the step's last result, each time the work since the user's
          message or the last rewind passes another ``work_hint_tokens`` (or,
          with ``rewind_nudge``, a size line every step, outside the cap).

        The step's first hint goes out after its results, as a message of its own
        (``_give_hint``). Returns the result's content, unchanged.
        """
        config = self.config
        if self.tools.get("rewind") is None or item.error:
            return result.content
        hints = self._hints
        tokens = self.session.tokens  # sizes as shown; thresholds compare estimates
        if item.call.name in rewind_tool.REWIND_TOOLS:
            if item.call.name != "rewind_points" and not (result.is_error or result.transient):
                self._hints = _HintState()  # it rewound: hints are working, start afresh
            return result.content
        signature = _call_signature(item.call)
        if result.is_error and config.detour_hints and signature:
            if hints.detour_start is None or hints.detour_start not in self.session:
                hints.detour_start, hints.failed = step_id, set()
            hints.failed |= signature
        size = estimate_tokens(
            ToolMessage(tool_call_id=item.call.id, name=item.call.name, content=result.content)
        )
        hint = ""
        if not result.is_error and hints.detour_start is not None and signature & hints.failed:
            hint = self._detour_hint(hints.detour_start, size)
            hints.detour_start, hints.failed = None, set()
        if (
            not hint
            and config.trim_hints
            and item.call.name in config.trim_hint_tools
            and size >= config.trim_hint_tokens * hints.scale
        ):
            hint = TRIM_HINT.format(size=_human(tokens(size)))
        if not hint and last:
            start = self._work_start()
            work = self._work_since_rewind() + size
            if config.rewind_nudge:  # a size line every step: not capped or counted
                if not hints.pending:
                    context = _human(self._context_size() + tokens(size))
                    hints.pending = NUDGE.format(context=context, size=_human(tokens(work)))
                    hints.pending_capped = False
                return result.content
            threshold = config.work_hint_tokens * hints.scale
            if threshold > 0 and work // threshold > work_before // threshold:
                point = self.session.view[start - 1].id if start > 0 else "drop_work"
                hint = WORK_HINT.format(size=_human(tokens(work)), point=point)
        if hint and not hints.pending:
            hints.pending, hints.pending_capped = hint, True
        return result.content

    def _give_hint(self) -> None:
        """Send the step's hint, if it has one and the cap allows: a ``[Rewind.]`` message
        after the results, repeating the user's instruction (a user-role message must not
        read as the latest request). Taken: it stays before the rewind it prompted. Not
        taken: ``_drop_transient`` removes it."""
        hints = self._hints
        hint, hints.pending = hints.pending, ""
        if not hint:
            return
        if hints.pending_capped:
            if hints.given >= self.config.hint_cap:
                return
            hints.given += 1
            hints.scale *= 2
        text = f"{rewind_tool.HINT_PREFIX} {hint}"
        if instruction := self._last_instruction():
            text += INSTRUCTION_LINE.format(text=instruction)
        self.session.append(UserMessage.of(text), tags=(rewind_tool.HINT_TAG,))

    def _last_instruction(self) -> str:
        """The user's latest message, its middle cut if long; "" if there is none."""
        engine_tags = {rewind_tool.HINT_TAG, REFLECTION_TAG, NOTE_TAG}
        for entry in reversed(self.session.view):
            if isinstance(entry.message, UserMessage) and not engine_tags & set(entry.tags):
                text = " ".join(joined_text(entry.message.content).split())
                if len(text) > INSTRUCTION_HEAD + INSTRUCTION_TAIL:
                    text = f"{text[:INSTRUCTION_HEAD]} ... {text[-INSTRUCTION_TAIL:]}"
                return text
        return ""

    def _detour_hint(self, start_id: str, size: int) -> str:
        """The detour hint from the failed step ``start_id`` to now (``size``: the tokens of
        the result that ends it), or "" if not worth it."""
        if start_id not in self.session:
            return ""  # rewound or cleaned away meanwhile
        view = self.session.view
        start = self.session.index(start_id)
        if start == 0:
            return ""
        size += sum(estimate_tokens(e.message) for e in view[start:])
        if size < self.config.detour_hint_tokens * self._hints.scale:
            return ""
        return DETOUR_HINT.format(size=_human(self.session.tokens(size)), point=view[start - 1].id)

    def _work_start(self, end: int | None = None) -> int:
        """View index just after the user's latest message or the latest rewind or trim
        (before ``end``): where the work being counted starts. The model kept what came
        before a rewind or trim, so it isn't counted again."""
        view = self.session.view
        for index in range((len(view) if end is None else end) - 1, -1, -1):
            entry = view[index]
            message = entry.message
            rewound = bool({rewind_tool.SUMMARY_TAG, rewind_tool.TRIM_TAG} & set(entry.tags)) or (
                isinstance(message, ToolMessage)
                and message.name == "rewind"
                and "synthetic" in entry.tags
            )
            user = isinstance(message, UserMessage) and not (
                REFLECTION_TAG in entry.tags or rewind_tool.is_hint(entry)
            )
            if user or rewound:
                return index + 1
        return 0

    def _work_since_rewind(self, before: str | None = None) -> int:
        """Estimated tokens after the user's latest message or the latest rewind.

        With ``before``, count only up to (not including) that entry.
        """
        view = self.session.view
        end = self.session.index(before) if before is not None else len(view)
        return sum(estimate_tokens(e.message) for e in view[self._work_start(end) : end])

    def context_tokens(self) -> int:
        """Roughly how big the context is now (for a status bar)."""
        return self._context_size()

    def _context_size(self) -> int:
        """Prompt tokens of the last request, plus an estimate of what came after it.

        Estimates are in real tokens (:class:`~rewind.session.TokenRatio`); the hint
        thresholds stay in estimated ones, so calibrating changes no hint's timing."""
        view = self.session.view
        tokens = self.session.tokens
        for index in range(len(view) - 1, -1, -1):
            usage = view[index].usage
            if usage is not None and usage.prompt_tokens:
                tail = view[index:]
                return usage.prompt_tokens + tokens(sum(estimate_tokens(e.message) for e in tail))
        return tokens(
            estimate_tokens(SystemMessage(content=self.system_prompt))
            + sum(estimate_tokens(e.message) for e in view)
        )

    def _drop_transient(self, entry: MessageEntry) -> None:
        """Remove what ``entry`` moves on from as if it never happened: steps whose results
        were all transient (a rewind not worth making) and a hint not taken. Kept while
        the model is still rewinding, so it sees why the last one wasn't made."""
        message = entry.message
        assert isinstance(message, AssistantMessage)
        if any(call.name in rewind_tool.REWIND_TOOLS for call in message.tool_calls):
            return
        view = self.session.view
        index = position = self.session.index(entry.id)
        while True:
            if position > 0 and rewind_tool.is_hint(view[position - 1]):
                position -= 1
            elif (step := previous_step(view, position)) is not None and (
                step.results and all(TRANSIENT_TAG in r.tags for r in step.results)
            ):
                position -= len(step.entries)
            else:
                break
        if position < index:
            self.session.cut(view[position].id, list(view[index:]), reason="transient")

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
        if tail:  # a hint right before the step that ends the episode stays with it
            view = self.session.view
            end = self.session.index(tail[0].id)
            first = max(rewind_tool.before_hints(view, end), self.session.index(episode.start_id))
            tail = [*view[first:end], *tail]
        self.session.cut(episode.start_id, [*replacement, *tail], reason="edit-episode")


def _concurrent(item: _Prepared) -> bool:
    return item.tool is not None and item.error is None and item.tool.concurrent


_SKIPPED_WORDS = frozenset(
    [
        "sudo",
        "env",
        "time",
        "nice",
        "exec",
        "command",
        "uv",
        "uvx",
        "poetry",
        "pdm",
        "hatch",
        "pipx",
        "npx",
        "run",
        "xargs",
    ]
)  # wrappers in front of the program that matters (`uv run pytest` is pytest)
_TRIVIAL_PROGRAMS = frozenset(
    [
        "cd",
        "echo",
        "printf",
        "true",
        "false",
        "test",
        "[",
        "ls",
        "cat",
        "head",
        "tail",
        "grep",
        "set",
        "export",
        "which",
        "type",
        "sleep",
        "wc",
        "sort",
        "pwd",
        "mkdir",
        "rm",
        "status",
    ]
)  # failing or not, these say nothing about whether a detour is over


def _call_signature(call: ToolCall) -> set[str]:
    """What a call does, for matching a later success to an earlier failure.

    bash: the programs it runs (``python -m X`` counts as X; version suffixes
    dropped, so python3.12 is python). Other tools: name and first argument.
    """
    try:
        args: object = json.loads(call.arguments or "{}")
    except json.JSONDecodeError:
        return set()
    if not isinstance(args, dict):
        return set()
    values = cast(dict[str, object], args)
    if call.name == "bash":
        command = values.get("command")
        return _programs(command) if isinstance(command, str) else set()
    first = next((v for v in values.values() if isinstance(v, str) and v), "")
    return {f"{call.name}:{first}"}


def _programs(command: str) -> set[str]:
    found: set[str] = set()
    for segment in re.split(r"&&|\|\||[;|\n]", command):
        words = segment.split()
        index = 0
        while index < len(words) and (
            words[index] in _SKIPPED_WORDS
            or words[index].startswith("-")
            or re.match(r"[A-Za-z_]\w*=", words[index])
        ):
            index += 1
        if index >= len(words):
            continue
        program = words[index].rsplit("/", 1)[-1]
        if re.fullmatch(r"python[\d.]*", program) and words[index + 1 : index + 2] == ["-m"]:
            program = words[index + 2] if index + 2 < len(words) else program
        program = re.sub(r"[\d.]+$", "", program) or program
        if program not in _TRIVIAL_PROGRAMS:
            found.add(program)
    return found


def _human(tokens: int) -> str:
    return f"{tokens / 1000:.1f}k" if tokens >= 1000 else str(tokens)


def _learned_line(call: ToolCall) -> str:
    """A short line for the UI about a memory or skill change."""
    import json

    try:
        args: dict[str, Any] = json.loads(call.arguments or "{}")
    except ValueError:
        return call.name
    if call.name == "memory":
        text = args.get("text") or args.get("old") or ""
        return f"memory {args.get('action', '')} ({args.get('category', '')}): {text}"[:200]
    return f"skill {args.get('action', '')}: {args.get('name', '')}"


class ThinkingCapReached(Exception):
    """A request thought for longer than its thinking cap, twice."""


class _ThinkingCap:
    """Delta listener that stops a streamed request once thinking passes a cap.

    Raising here ends the stream (and the HTTP request) at once. Only thinking
    is counted: from the first answer text or tool call on, nothing is.
    """

    def __init__(self, cap_tokens: int, then: DeltaListener | None = None) -> None:
        self.cap_chars = cap_tokens * 4  # the same chars/4 estimate as elsewhere
        self.parts: list[str] = []
        self.chars = 0
        self.answering = False
        self.then = then

    @property
    def text(self) -> str:
        """The thinking received so far."""
        return "".join(self.parts)

    def __call__(self, delta: Delta) -> None:
        if delta.kind != "reasoning":
            self.answering = True
        elif not self.answering:
            self.parts.append(delta.text)
            self.chars += len(delta.text)
            if self.cap_chars and self.chars > self.cap_chars:
                raise ThinkingCapReached
        if self.then is not None:
            self.then(delta)
