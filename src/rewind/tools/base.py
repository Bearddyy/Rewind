"""Tool base class, registry and the context tools receive.

Subclassing :class:`Tool` registers the tool; the parameter model is taken from
the generic argument, so a tool is just::

    class GrepParams(ToolParams):
        pattern: str

    class Grep(Tool[GrepParams]):
        name = "grep"
        description = "Search files with ripgrep."

        async def run(self, args: GrepParams, ctx: ToolContext) -> ToolResult:
            result = await ctx.sh(f"rg -n {shlex.quote(args.pattern)}")
            return ToolResult.text(result.output)

Pass ``register=False`` in the class statement to keep a tool out of the
global registry (useful in tests or for tools built dynamically).
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Protocol, get_args, get_origin

from pydantic import BaseModel, ConfigDict, ValidationError

from rewind.browser import BrowserService
from rewind.messages import AssistantMessage, ContentPart, Message, ToolCall, text_parts
from rewind.provider import ToolSchema
from rewind.session import MessageEntry, Session
from rewind.shell import ShellResult

if TYPE_CHECKING:
    from rewind.agents import AgentPool, SubAgent


class ToolParams(BaseModel):
    """Base for tool parameter models. Unknown arguments are rejected."""

    model_config = ConfigDict(extra="forbid")


@dataclass(frozen=True)
class ToolResult:
    content: tuple[ContentPart, ...]
    is_error: bool = False
    transient: bool = False
    """Drop the step from context once the model moves on (e.g. a rewind not worth making)."""

    @classmethod
    def text(cls, text: str, *, is_error: bool = False) -> ToolResult:
        return cls(text_parts(text), is_error=is_error)

    @classmethod
    def error(cls, text: str) -> ToolResult:
        return cls(text_parts(text), is_error=True)


@dataclass(frozen=True)
class FileTouch:
    """Declares that a call reads or writes one file (used for edit episodes)."""

    path: str
    writes: bool
    whole: bool = True
    """For reads: whether the whole file was read (not a line range)."""


StepAction = Callable[[], Awaitable[None]]


class ToolContext(Protocol):
    """What a running tool can see and do."""

    @property
    def session(self) -> Session: ...

    @property
    def tools(self) -> ToolSet: ...

    @property
    def cwd(self) -> Path: ...

    @property
    def data_dir(self) -> Path:
        """Per-session scratch directory (saved outputs and the like)."""
        ...

    @property
    def browser(self) -> BrowserService:
        """The browsing session shared by this chat and its sub-agents."""
        ...

    @property
    def home(self) -> Path:
        """Rewind's data directory, shared by all sessions."""
        ...

    @property
    def call(self) -> ToolCall: ...

    @property
    def step(self) -> MessageEntry:
        """The assistant entry whose tool calls are running."""
        ...

    @property
    def step_message(self) -> AssistantMessage: ...

    @property
    def result_id(self) -> str:
        """The id this call's result will have in the log (``read_tool_output`` takes it)."""
        ...

    def resolve(self, path: str) -> Path: ...

    def after_step(self, action: StepAction) -> None:
        """Run ``action`` once every call in this step has its result logged.

        This is where tools change the context (e.g. rewind), so that the step
        they are part of is complete when they do.
        """
        ...

    def end_turn(self) -> None:
        """End the turn after this step: the model is not called again."""
        ...

    async def sh(self, command: str, *, timeout: float = 120.0) -> ShellResult: ...

    async def spawn_agent(
        self,
        prompt: str,
        *,
        model: str | None = None,
        tools: Sequence[str] | None = None,
        system: str | None = None,
    ) -> str: ...

    def start_agent(
        self,
        prompt: str,
        *,
        model: str | None = None,
        tools: Sequence[str] | None = None,
        background: bool = False,
    ) -> SubAgent:
        """Start a sub-agent of the agent running this tool."""
        ...

    async def wait_agent(self, agent: SubAgent) -> str:
        """Wait for a sub-agent and take its result (cancelling stops it)."""
        ...

    @property
    def agents(self) -> AgentPool: ...

    @property
    def agent_id(self) -> str | None:
        """The running agent's sub-agent id (None for the main agent)."""
        ...


class ToolArgumentError(ValueError):
    pass


class Tool[P: ToolParams](ABC):
    name: ClassVar[str]
    description: ClassVar[str]
    params_model: ClassVar[type[ToolParams]]
    deferred: ClassVar[bool] = False
    """Deferred tools are registered and callable but not listed to the model."""
    listed_on_rewind: ClassVar[bool] = True
    """List this tool's removed calls in rewind notes (off for tools that leave stand-ins)."""
    concurrent: ClassVar[bool] = False
    """Calls of this tool next to each other in one step run at the same time."""
    companions: ClassVar[tuple[str, ...]] = ()
    """Tools that come with this one when it is picked by name (rewind brings its helpers)."""

    def __init_subclass__(cls, *, register: bool = True, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        model = _params_from_bases(cls)
        if model is not None:
            cls.params_model = model
        if register and "name" in vars(cls):
            registry.add(cls)

    @abstractmethod
    async def run(self, args: P, ctx: ToolContext) -> ToolResult: ...

    # -- optional hooks ------------------------------------------------------

    def touches(self, args: P) -> FileTouch | None:
        """The single file this call reads or writes, if any."""
        return None

    async def rewind_note(self, removed: Sequence[MessageEntry]) -> str | None:
        """A line for the rewind note about what this tool did in ``removed``."""
        return None

    async def rewind_replacement(self, removed: Sequence[MessageEntry]) -> list[Message]:
        """Stand-in messages for this tool's calls in ``removed``.

        They are placed where the removed part was, before the rewind call, so
        the context still shows state that outlives the rewind (e.g. the python
        tool shows one call holding all the code that ran).
        """
        return []

    async def aclose(self) -> None:
        """Release resources (processes, connections) held by this instance."""
        return None

    # -- helpers -------------------------------------------------------------

    @classmethod
    def schema(cls) -> ToolSchema:
        return ToolSchema(
            name=cls.name,
            description=cls.description,
            parameters=_clean_schema(cls.params_model.model_json_schema()),
        )

    def parse(self, arguments: str) -> P:
        try:
            return self.params_model.model_validate_json(arguments or "{}")  # type: ignore[return-value]
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(str(p) for p in err['loc']) or '(arguments)'}: {err['msg']}"
                for err in exc.errors(include_url=False)
            )
            schema = json.dumps(self.schema().parameters, separators=(",", ":"))
            raise ToolArgumentError(
                f"Invalid arguments for {self.name}: {problems}. Expected parameters: {schema}"
            ) from None

    def calls_in(self, entries: Iterable[MessageEntry]) -> Iterator[tuple[ToolCall, P]]:
        """This tool's valid calls among ``entries`` (for rewind notes)."""
        for entry in entries:
            message = entry.message
            if isinstance(message, AssistantMessage):
                for call in message.tool_calls:
                    if call.name == self.name:
                        try:
                            yield call, self.parse(call.arguments)
                        except ToolArgumentError:
                            continue


def _params_from_bases(cls: type) -> type[ToolParams] | None:
    for base in getattr(cls, "__orig_bases__", ()):
        origin = get_origin(base)
        if isinstance(origin, type) and issubclass(origin, Tool):
            args = get_args(base)
            if args and isinstance(args[0], type) and issubclass(args[0], ToolParams):
                return args[0]
    return None


def _clean_schema(node: Any, *, in_properties: bool = False) -> Any:
    """Drop pydantic's ``title`` keys; they cost tokens and say nothing."""
    if isinstance(node, dict):
        cleaned: dict[str, Any] = {}
        for key, value in node.items():  # pyright: ignore[reportUnknownVariableType]
            if key == "title" and not in_properties:
                continue
            cleaned[str(key)] = _clean_schema(value, in_properties=key == "properties")  # pyright: ignore[reportUnknownArgumentType]
        return cleaned
    if isinstance(node, list):
        return [_clean_schema(v) for v in node]  # pyright: ignore[reportUnknownVariableType]
    return node


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, type[Tool[Any]]] = {}

    def add(self, tool: type[Tool[Any]]) -> None:
        existing = self._tools.get(tool.name)
        if existing is not None and existing.__qualname__ != tool.__qualname__:
            raise ValueError(
                f"tool name {tool.name!r} is already registered by {existing.__module__}."
                f"{existing.__qualname__}"
            )
        self._tools[tool.name] = tool

    def get(self, name: str) -> type[Tool[Any]] | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools)

    def __iter__(self) -> Iterator[type[Tool[Any]]]:
        return iter(self._tools.values())


registry = ToolRegistry()


class ToolSet:
    """The tool instances one engine uses. Instances hold per-engine state."""

    def __init__(self, tools: Iterable[Tool[Any]]) -> None:
        self._tools: dict[str, Tool[Any]] = {}
        for tool in tools:
            if tool.name in self._tools:
                raise ValueError(f"duplicate tool {tool.name!r}")
            self._tools[tool.name] = tool

    @classmethod
    def from_registry(
        cls,
        names: Iterable[str] | None = None,
        *,
        source: ToolRegistry | None = None,
        exclude: Iterable[str] = (),
    ) -> ToolSet:
        """Instances of the named tools (all registered ones if None), with their companions."""
        source = source or registry
        left_out = set(exclude)
        if names is None:
            return cls(tool_cls() for tool_cls in source if tool_cls.name not in left_out)
        classes: dict[str, type[Tool[Any]]] = {}
        for name in names:
            tool_cls = source.get(name)
            if tool_cls is None:
                raise KeyError(f"unknown tool {name!r}; registered: {', '.join(source.names())}")
            for picked in (name, *tool_cls.companions):
                picked_cls = source.get(picked)
                if picked_cls is not None and picked not in left_out:
                    classes.setdefault(picked, picked_cls)
        return cls(tool_cls() for tool_cls in classes.values())

    def get(self, name: str) -> Tool[Any] | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools)

    def schemas(self) -> list[ToolSchema]:
        return [tool.schema() for tool in self._tools.values() if not tool.deferred]

    def __iter__(self) -> Iterator[Tool[Any]]:
        return iter(self._tools.values())

    async def aclose(self) -> None:
        for tool in self._tools.values():
            await tool.aclose()
