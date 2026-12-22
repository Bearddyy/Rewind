"""Model providers: OpenAI-compatible Chat Completions, and GitHub Copilot."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast

import httpx
from pydantic import BaseModel, ConfigDict, ValidationError

from rewind.config import ModelProfile
from rewind.messages import (
    SENDABLE_IMAGE_TYPES,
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

if TYPE_CHECKING:
    from rewind import copilot
    from rewind.anthropic_api import AnthropicMessages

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
    initiator: Literal["user", "agent"] = "user"
    """user: answering the user's message; agent: tool follow-ups and background work."""


@dataclass(frozen=True)
class Completion:
    message: AssistantMessage
    usage: Usage | None = None
    finish_reason: str | None = None


@dataclass(frozen=True)
class Delta:
    """A piece of a reply as it streams in."""

    kind: Literal["text", "reasoning", "tool_call"]
    text: str
    """For tool_call: the tool's name, sent once when the call starts."""


DeltaListener = Callable[[Delta], None]


class Provider(Protocol):
    async def complete(
        self, request: CompletionRequest, on_delta: DeltaListener | None = None
    ) -> Completion:
        """Run the request. With ``on_delta`` the reply is streamed into it as it
        arrives; the returned completion is the same either way."""
        ...

    async def aclose(self) -> None: ...


class ProviderError(RuntimeError):
    pass


@dataclass(frozen=True)
class ModelInfo:
    id: str
    name: str = ""
    """A description, where the server gives one (llama-swap does)."""
    loaded: bool | None = None
    vision: bool | None = None
    context: int | None = None
    """The most prompt tokens it takes, where known (llama-swap knows a loaded model's)."""
    hosted: bool = False
    """Run by someone else (Copilot, a remote API), not on this machine or network."""


async def list_models(
    base_url: str,
    api_key: str | None = None,
    *,
    hosted: bool = False,
    sort: bool = True,
    timeout: float = 10,
) -> list[ModelInfo]:
    """The endpoint's ``/models``, with llama-swap's extra fields when present; sorted
    by id, or with ``sort=False`` in the endpoint's own order."""
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    async with httpx.AsyncClient(timeout=timeout) as client:
        response = await client.get(f"{base_url.rstrip('/')}/models", headers=headers)
        response.raise_for_status()
        data: Any = response.json()
    listed = cast(dict[str, Any], data).get("data") if isinstance(data, dict) else None
    items = cast(list[Any], listed) if isinstance(listed, list) else []
    models: list[ModelInfo] = []
    for raw in items:
        if not isinstance(raw, dict):
            continue
        item = cast(dict[str, Any], raw)
        model_id, name = item.get("id"), item.get("name")
        if not isinstance(model_id, str):
            continue
        status, caps = item.get("status"), item.get("capabilities")
        state = cast(dict[str, Any], status).get("value") if isinstance(status, dict) else None
        vision = cast(dict[str, Any], caps).get("vision") if isinstance(caps, dict) else None
        models.append(
            ModelInfo(
                id=model_id,
                name=name if isinstance(name, str) else "",
                loaded=state == "loaded" if isinstance(state, str) else None,
                vision=vision if isinstance(vision, bool) else None,
                context=_context_length(item),
                hosted=hosted,
            )
        )
    return sorted(models, key=lambda m: m.id) if sort else models


def _context_length(item: Mapping[str, Any]) -> int | None:
    """The context a ``/models`` entry gives: llama-swap's for a loaded model, or the
    ``context_length`` some servers report. llama.cpp's ``n_ctx_train`` is not it."""
    meta = item.get("meta")
    candidates = [item.get("context_length"), item.get("context_window")]
    if isinstance(meta, dict):
        candidates.append(cast(dict[str, Any], meta).get("n_ctx"))
    return next((c for c in candidates if isinstance(c, int) and c > 0), None)


class OpenAICompatible:
    prefills_reasoning = True
    """Whether a request may end with the start of a reply's thinking for the model to
    carry on from (llama.cpp's servers allow it; the engine's thinking caps need it)."""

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
        if profile.kind == "copilot":
            return CopilotProvider(profile.api_key or "", api_url=profile.base_url)
        return cls(profile.base_url, api_key=profile.api_key, send_reasoning=profile.send_reasoning)

    def request_headers(self, request: CompletionRequest) -> dict[str, str]:
        """Per-request headers (none here; Copilot adds some)."""
        return {}

    async def complete(
        self, request: CompletionRequest, on_delta: DeltaListener | None = None
    ) -> Completion:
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
        extra = self.request_headers(request)
        if on_delta is None:
            response = await self._client.post("/chat/completions", json=body, headers=extra)
            if response.status_code >= 400:
                raise ProviderError(f"HTTP {response.status_code}: {response.text[:2000]}")
            return parse_completion(response.json())
        body["stream"] = True
        body["stream_options"] = {"include_usage": True}
        try:
            return await self._stream(body, on_delta, extra)
        except _StreamOptionsRejected:
            del body["stream_options"]  # some servers only know plain streaming
            return await self._stream(body, on_delta, extra)

    async def _stream(
        self, body: JsonObject, on_delta: DeltaListener, extra: Mapping[str, str]
    ) -> Completion:
        state = StreamState()
        async with self._client.stream(
            "POST", "/chat/completions", json=body, headers=extra
        ) as response:
            if response.status_code >= 400:
                text = (await response.aread()).decode(errors="replace")
                if "stream_options" in body and "stream_options" in text:
                    raise _StreamOptionsRejected
                raise ProviderError(f"HTTP {response.status_code}: {text[:2000]}")
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if isinstance(chunk, dict):
                    state.feed(chunk, on_delta)  # pyright: ignore[reportUnknownArgumentType]
        return parse_completion(state.as_response())

    async def aclose(self) -> None:
        await self._client.aclose()


class CopilotProvider(OpenAICompatible):
    """GitHub Copilot: each model through the API it speaks best, with Copilot's headers.

    Claude goes through Anthropic's Messages API, models that speak only OpenAI's
    Responses API through that, and the rest through Chat Completions. Hosted models
    keep their reasoning to themselves (no ``reasoning_content`` back, no prefill).
    ``x-initiator`` tells Copilot whether the user or the agent made a request; only
    the user's count as premium requests.
    """

    prefills_reasoning = False

    def __init__(
        self, token: str, *, api_url: str | None = None, send_reasoning: bool = False
    ) -> None:
        """``api_url``: where this login's Copilot API is (default: github.com's)."""
        from rewind import copilot

        self._api_url = api_url or copilot.API_URL
        super().__init__(self._api_url, send_reasoning=send_reasoning)
        self._client.headers.update(copilot.headers(token))
        self._token = token
        self._models: dict[str, copilot.CopilotModel] | None = None
        self._messages: AnthropicMessages | None = None

    async def complete(
        self, request: CompletionRequest, on_delta: DeltaListener | None = None
    ) -> Completion:
        model = await self._model(request.model)
        api = model.api if model is not None else "chat"
        efforts = model.reasoning_efforts if model is not None else ()
        if api == "messages":
            from rewind import copilot
            from rewind.anthropic_api import AnthropicMessages

            if self._messages is None:
                # Copilot bills by request, not token: the longer cache costs nothing
                # and outlasts a pause between messages.
                self._messages = AnthropicMessages(
                    self._api_url, self._token, copilot.headers(self._token), cache_ttl="1h"
                )
            limit = model.max_output_tokens if model is not None else None
            return await self._messages.complete(
                request,
                on_delta,
                max_tokens=limit or 32000,
                efforts=efforts,
                headers=self.request_headers(request),
            )
        if api == "responses":
            from rewind.responses_api import ResponsesAPI

            return await ResponsesAPI(self._client).complete(
                request, on_delta, efforts=efforts, headers=self.request_headers(request)
            )
        return await super().complete(request, on_delta)

    async def _model(self, model_id: str) -> copilot.CopilotModel | None:
        """What Copilot says about the model (listed once per provider)."""
        from rewind import copilot

        if self._models is None:
            try:
                listed = await copilot.list_models_raw(self._token, self._api_url)
                self._models = {m.id: m for m in listed}
            except copilot.CopilotError:
                return None  # try again next time; Chat Completions meanwhile
        return self._models.get(model_id)

    async def aclose(self) -> None:
        if self._messages is not None:
            await self._messages.aclose()
        await super().aclose()

    def request_headers(self, request: CompletionRequest) -> dict[str, str]:
        extra = {"x-initiator": request.initiator}
        if any(
            isinstance(m, UserMessage | ToolMessage)
            and any(isinstance(p, ImagePart) for p in m.content)
            for m in request.messages
        ):
            extra["Copilot-Vision-Request"] = "true"
        return extra


class _StreamOptionsRejected(Exception):
    pass


class _ChunkFunction(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str | None = None
    arguments: str | None = None


class _ChunkToolCall(BaseModel):
    model_config = ConfigDict(extra="ignore")
    index: int = 0
    id: str | None = None
    function: _ChunkFunction = _ChunkFunction()


class _ChunkDelta(BaseModel):
    model_config = ConfigDict(extra="ignore")
    content: str | None = None
    reasoning_content: str | None = None
    reasoning: str | None = None
    tool_calls: list[_ChunkToolCall] | None = None


class _ChunkChoice(BaseModel):
    model_config = ConfigDict(extra="ignore")
    delta: _ChunkDelta = _ChunkDelta()
    finish_reason: str | None = None


class _Chunk(BaseModel):
    model_config = ConfigDict(extra="ignore")
    choices: list[_ChunkChoice] = []
    usage: dict[str, Any] | None = None
    timings: dict[str, Any] | None = None


@dataclass
class _PartialCall:
    id: str | None = None
    name: str = ""
    arguments: list[str] = field(default_factory=list[str])


class StreamState:
    """Accumulates streamed chunks into the shape of a non-streamed response."""

    def __init__(self) -> None:
        self.content: list[str] = []
        self.reasoning: list[str] = []
        self.calls: dict[int, _PartialCall] = {}
        self.finish_reason: str | None = None
        self.usage: dict[str, Any] | None = None
        self.timings: dict[str, Any] | None = None

    def feed(self, data: JsonObject, on_delta: DeltaListener) -> None:
        try:
            chunk = _Chunk.model_validate(data)
        except ValidationError:
            return
        if chunk.usage:
            self.usage = chunk.usage
        if chunk.timings:
            self.timings = chunk.timings
        for choice in chunk.choices[:1]:
            delta = choice.delta
            if choice.finish_reason:
                self.finish_reason = choice.finish_reason
            reasoning = delta.reasoning_content or delta.reasoning
            if reasoning:
                self.reasoning.append(reasoning)
                on_delta(Delta("reasoning", reasoning))
            if delta.content:
                self.content.append(delta.content)
                on_delta(Delta("text", delta.content))
            for call in delta.tool_calls or []:
                partial = self.calls.setdefault(call.index, _PartialCall())
                if call.id:
                    partial.id = call.id
                # Servers send the name once or repeat it on every chunk; keep the first.
                if call.function.name and not partial.name:
                    partial.name = call.function.name
                    on_delta(Delta("tool_call", call.function.name))
                if call.function.arguments:
                    partial.arguments.append(call.function.arguments)

    def as_response(self) -> JsonObject:
        message: JsonObject = {
            "content": "".join(self.content) or None,
            "reasoning_content": "".join(self.reasoning) or None,
        }
        if self.calls:
            message["tool_calls"] = [
                {
                    "id": call.id,
                    "function": {"name": call.name, "arguments": "".join(call.arguments)},
                }
                for _, call in sorted(self.calls.items())
            ]
        response: JsonObject = {
            "choices": [{"message": message, "finish_reason": self.finish_reason}]
        }
        if self.usage is not None:
            response["usage"] = self.usage
        if self.timings is not None:
            response["timings"] = self.timings
        return response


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
    if part.media_type not in SENDABLE_IMAGE_TYPES:
        # one the server would reject, failing every request from then on
        return {"type": "text", "text": f"[{part.media_type} image not sent: unsupported format]"}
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
