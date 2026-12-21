from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from rewind.config import ModelProfile
from rewind.engine import Engine, EngineConfig
from rewind.messages import AssistantMessage, Message, ToolCall, ToolMessage, joined_text, new_id
from rewind.provider import Completion, CompletionRequest, Delta, DeltaListener, Provider
from rewind.session import Session
from rewind.tools import ToolSet  # importing the package registers built-ins

Reply = AssistantMessage | Callable[[], AssistantMessage]


class FakeProvider:
    """Returns scripted replies; a callable reply is built when it is reached."""

    def __init__(self, replies: Sequence[Reply]) -> None:
        self.replies = list(replies)
        self.requests: list[CompletionRequest] = []

    async def complete(
        self, request: CompletionRequest, on_delta: DeltaListener | None = None
    ) -> Completion:
        self.requests.append(request)
        if not self.replies:
            raise AssertionError("model asked for more replies than scripted")
        reply = self.replies.pop(0)
        message = reply if isinstance(reply, AssistantMessage) else reply()
        if on_delta is not None:
            reasoning = message.reasoning or ""
            for start in range(0, len(reasoning), 40):
                on_delta(Delta("reasoning", reasoning[start : start + 40]))
            for word in message.content.split(" "):
                on_delta(Delta("text", word + " "))
            for call in message.tool_calls:
                on_delta(Delta("tool_call", call.name))
        return Completion(message)

    async def aclose(self) -> None:
        pass


def call(name: str, raw: str | None = None, **arguments: object) -> ToolCall:
    return ToolCall(
        id=f"c_{new_id()}", name=name, arguments=raw if raw is not None else json.dumps(arguments)
    )


def says(*calls: ToolCall, text: str = "") -> AssistantMessage:
    return AssistantMessage(content=text, tool_calls=calls)


def make_engine(
    tmp_path: Path,
    replies: Sequence[Reply],
    *,
    tools: Sequence[str] | None = ("bash", "read", "edit", "write", "rewind"),
    reflect: bool = False,
    **options: Any,
) -> tuple[Engine, FakeProvider]:
    provider = FakeProvider(replies)

    def factory(_: ModelProfile) -> Provider:
        return provider

    defaults: dict[str, Any] = {
        "reflect": reflect,
        "reflect_min_tokens": 0,
        "trim_hint_tokens": 1000,  # small outputs keep the tests quick
        "memory": "off",
        "skills": "off",
    }
    engine = Engine(
        EngineConfig(
            model=ModelProfile("main", "http://unused", "fake"),
            cwd=tmp_path,
            home=tmp_path / ".home",
            **(defaults | options),
        ),
        session=Session(),
        tools=ToolSet.from_registry(tools),
        provider_factory=factory,
    )
    return engine, provider


def shape(messages: Sequence[Message]) -> list[str]:
    """Compact description of a context for assertions."""
    out: list[str] = []
    for m in messages:
        if isinstance(m, AssistantMessage):
            out.append("A:" + ",".join(c.name for c in m.tool_calls) if m.tool_calls else "A")
        elif isinstance(m, ToolMessage):
            out.append(f"T:{m.name}" + ("!" if m.is_error else ""))
        else:
            out.append(m.role[0].upper())
    return out


def tool_text(message: Message) -> str:
    assert isinstance(message, ToolMessage)
    return joined_text(message.content)
