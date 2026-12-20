"""Model providers. Only OpenAI-compatible Chat Completions for now."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx
from pydantic import BaseModel, ConfigDict, ValidationError

from rewind.config import ModelProfile
from rewind.messages import (
    AssistantMessage,
    ImagePart,
    Message,
    SystemMessage,
    TextPart,
    ToolCall,
    ToolMessage,
    UserMessage,
    joined_text,
    new_id,
)
from rewind.session import Usage

JsonObject = dict[str, Any]


@dataclass(frozen=True)
class ToolSchema:
    name: str
    description: str
    parameters: JsonObject


@dataclass(frozen=True)
class CompletionRequest:
    model: str
    messages: Sequence[Message]
    tools: Sequence[ToolSchema] = ()
    params: Mapping[str, Any] = field(default_factory=dict[str, Any])


@dataclass(frozen=True)
class Completion:
    message: AssistantMessage
    usage: Usage | None = None
    finish_reason: str | None = None


class Provider(Protocol):
    async def complete(self, request: CompletionRequest) -> Completion: ...

    async def aclose(self) -> None: ...


class ProviderError(RuntimeError):
    pass


class OpenAICompatible:
    def __init__(
        self,
        base_url: str,
        *,
        api_key: str | None = None,
        send_reasoning: bool = True,
        timeout: float = 900.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = client or httpx.AsyncClient(
            base_url=base_url.rstrip("/"), headers=headers, timeout=timeout
        )
        self._send_reasoning = send_reasoning

    @classmethod
    def from_profile(cls, profile: ModelProfile) -> OpenAICompatible:
        return cls(profile.base_url, api_key=profile.api_key, send_reasoning=profile.send_reasoning)

    async def complete(self, request: CompletionRequest) -> Completion:
        body: JsonObject = {
            "model": request.model,
            "messages": to_wire(request.messages, send_reasoning=self._send_reasoning),
            **request.params,
        }
        if request.tools:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in request.tools
            ]
        response = await self._client.post("/chat/completions", json=body)
        if response.status_code >= 400:
            raise ProviderError(f"HTTP {response.status_code}: {response.text[:2000]}")
        return parse_completion(response.json())

    async def aclose(self) -> None:
        await self._client.aclose()


def to_wire(messages: Sequence[Message], *, send_reasoning: bool = True) -> list[JsonObject]:
    """Convert messages to Chat Completions format.

    Most servers reject images inside ``tool`` messages, so images returned by
    tools are moved into a user message right after the run of tool results.
    """
    wire: list[JsonObject] = []
    pending_images: list[ImagePart] = []

    def flush_images() -> None:
        if pending_images:
            parts: list[JsonObject] = [{"type": "text", "text": "[Images returned by tools]"}]
            parts.extend(_image_part(p) for p in pending_images)
            wire.append({"role": "user", "content": parts})
            pending_images.clear()

    for message in messages:
        if not isinstance(message, ToolMessage):
            flush_images()
        match message:
            case SystemMessage(content=text):
                wire.append({"role": "system", "content": text})
            case UserMessage(content=parts):
                if all(isinstance(p, TextPart) for p in parts):
                    wire.append({"role": "user", "content": joined_text(parts)})
                else:
                    wire.append(
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": p.text}
                                if isinstance(p, TextPart)
                                else _image_part(p)
                                for p in parts
                            ],
                        }
                    )
            case AssistantMessage():
                item: JsonObject = {"role": "assistant", "content": message.content}
                if message.tool_calls:
                    item["tool_calls"] = [
                        {
                            "id": c.id,
                            "type": "function",
                            "function": {"name": c.name, "arguments": c.arguments},
                        }
                        for c in message.tool_calls
                    ]
                if send_reasoning and message.reasoning:
                    item["reasoning_content"] = message.reasoning
                wire.append(item)
            case ToolMessage():
                text = joined_text(message.content)
                images = [p for p in message.content if isinstance(p, ImagePart)]
                if images and not text:
                    text = f"[{len(images)} image(s) attached below]"
                wire.append({"role": "tool", "tool_call_id": message.tool_call_id, "content": text})
                pending_images.extend(images)
    flush_images()
    return wire


def _image_part(part: ImagePart) -> JsonObject:
    return {"type": "image_url", "image_url": {"url": part.data_url}}


class _Lenient(BaseModel):
    model_config = ConfigDict(extra="ignore")


class _WireFunction(_Lenient):
    name: str = ""
    arguments: str | dict[str, Any] | None = None


class _WireToolCall(_Lenient):
    id: str | None = None
    function: _WireFunction = _WireFunction()


class _WireMessage(_Lenient):
    content: str | None = None
    reasoning_content: str | None = None
    reasoning: str | None = None
    tool_calls: list[_WireToolCall] | None = None


class _WireChoice(_Lenient):
    message: _WireMessage
    finish_reason: str | None = None


class _WireTokenDetails(_Lenient):
    cached_tokens: int | None = None


class _WireUsage(_Lenient):
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    prompt_tokens_details: _WireTokenDetails | None = None


class _WireTimings(_Lenient):
    """llama.cpp's extra timing block."""

    cache_n: int | None = None
    prompt_ms: float | None = None
    predicted_ms: float | None = None


class _WireCompletion(_Lenient):
    choices: list[_WireChoice]
    usage: _WireUsage | None = None
    timings: _WireTimings | None = None


def parse_completion(data: JsonObject) -> Completion:
    try:
        wire = _WireCompletion.model_validate(data)
        choice = wire.choices[0]
    except (ValidationError, IndexError) as exc:
        raise ProviderError(f"unexpected response: {json.dumps(data)[:2000]}") from exc
    calls: list[ToolCall] = []
    for call in choice.message.tool_calls or []:
        arguments = call.function.arguments
        calls.append(
            ToolCall(
                id=call.id or f"call_{new_id()}",
                name=call.function.name,
                arguments=arguments if isinstance(arguments, str) else json.dumps(arguments or {}),
            )
        )
    raw = choice.message
    message = AssistantMessage(
        content=raw.content or "",
        reasoning=raw.reasoning_content or raw.reasoning or None,
        tool_calls=tuple(calls),
    )
    return Completion(message=message, usage=_usage(wire), finish_reason=choice.finish_reason)


def _usage(wire: _WireCompletion) -> Usage | None:
    if wire.usage is None and wire.timings is None:
        return None
    usage = wire.usage or _WireUsage()
    timings = wire.timings or _WireTimings()
    details = usage.prompt_tokens_details
    cached = details.cached_tokens if details is not None else None
    return Usage(
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        cached_tokens=cached if cached is not None else timings.cache_n,
        prompt_ms=timings.prompt_ms,
        completion_ms=timings.predicted_ms,
    )
