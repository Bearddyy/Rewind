"""Anthropic's Messages API, through the official SDK (Copilot's Claude models).

Claude signs its thinking against everything before it, so a reply's signed blocks
go back only while that reply and its model are unchanged (see :class:`NativeTurn`).
Rewind.'s cuts keep the history before them intact; anything else that changes is
handled by asking the API to drop thinking it can no longer verify, and, if a block
is still refused, by retrying once with no thinking at all.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

from rewind.messages import (
    SENDABLE_IMAGE_TYPES,
    AssistantMessage,
    ContentPart,
    Message,
    NativeTurn,
    SystemMessage,
    TextPart,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from rewind.session import Usage

if TYPE_CHECKING:
    from anthropic import AsyncAnthropic

    from rewind.provider import Completion, CompletionRequest, DeltaListener

JsonObject = dict[str, Any]
API = "anthropic"
BINDING_BETA = "thinking-binding-controls-2026-08-01"
"""Lets a request ask the API to drop thinking blocks it can't verify, not fail."""
THINKING = ("thinking", "redacted_thinking")
KEPT_FIELDS: Mapping[str, tuple[str, ...]] = {
    "text": ("type", "text"),
    "thinking": ("type", "thinking", "signature"),
    "redacted_thinking": ("type", "data"),
    "tool_use": ("type", "id", "name", "input"),
}
"""What of each returned block goes back in a request (responses carry more)."""
LEVELS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
FINISH = {"tool_use": "tool_calls", "end_turn": "stop", "max_tokens": "length"}


def pick_effort(asked: object, efforts: Sequence[str]) -> str | None:
    """The model's effort level closest to Rewind.'s thinking setting (None: the default).

    A level the model lacks becomes the nearest one below it, or its lowest.
    """
    if not isinstance(asked, str) or asked not in LEVELS or not efforts:
        return None
    if asked in efforts:
        return asked
    below = [e for e in efforts if e in LEVELS and LEVELS.index(e) <= LEVELS.index(asked)]
    return below[-1] if below else efforts[0]


def to_anthropic(
    messages: Sequence[Message],
    model: str,
    *,
    thinking: bool = True,
    cache: Mapping[str, str] | None = None,
) -> tuple[str, list[JsonObject]]:
    """The system prompt and messages in Messages API form.

    Tool results join the user turn that follows them, as the API wants; a system
    message after the start becomes a note in the user turn. ``thinking=False``
    leaves every signed thinking block out. ``cache`` (a ``cache_control`` value)
    marks the two points later requests are likely to share (see :func:`_mark_cache`).
    """
    system: list[str] = []
    out: list[JsonObject] = []
    asked: JsonObject | None = None
    """The last block of the user's latest message (not Rewind.'s)."""

    def add(role: str, blocks: list[JsonObject]) -> None:
        if not blocks:
            return
        if out and out[-1]["role"] == role:
            if role == "assistant":  # thinking may only lead an assistant turn
                blocks = [b for b in blocks if b["type"] not in THINKING]
            cast(list[JsonObject], out[-1]["content"]).extend(blocks)
        else:
            out.append({"role": role, "content": blocks})

    for message in messages:
        match message:
            case SystemMessage(content=text):
                if out:
                    add("user", [{"type": "text", "text": f"[System] {text}"}])
                else:
                    system.append(text)
            case UserMessage(content=parts):
                blocks = _parts(parts)
                add("user", blocks)
                if blocks and not _from_rewind(message):
                    asked = blocks[-1]
            case AssistantMessage():
                add("assistant", assistant_blocks(message, model, thinking=thinking))
            case ToolMessage():
                result: JsonObject = {
                    "type": "tool_result",
                    "tool_use_id": message.tool_call_id,
                    "content": _parts(message.content) or [{"type": "text", "text": "(no output)"}],
                }
                if message.is_error:
                    result["is_error"] = True
                add("user", [result])
    if out and out[0]["role"] != "user":
        out.insert(0, {"role": "user", "content": [{"type": "text", "text": "(continuing)"}]})
    if cache is not None:
        _mark_cache(out, asked, messages, cache)
    return "\n\n".join(system), out


def _from_rewind(message: UserMessage) -> bool:
    """A hint, check or note from the harness: it starts ``[Rewind.]``."""
    first = message.content[0] if message.content else None
    return isinstance(first, TextPart) and first.text.startswith("[Rewind.]")


def _mark_cache(
    out: list[JsonObject],
    asked: JsonObject | None,
    messages: Sequence[Message],
    cache: Mapping[str, str],
) -> None:
    """Cache breakpoints where later requests can pick up (the system prompt has its own).

    The API caches a prompt up to each marked block. The end of this prompt is marked
    short of any ``[Rewind.]`` text there: hints and the end-of-turn check go again once
    answered, so the next request shares everything before them. The user's latest
    message is marked too: rewinds keep what goes before the point they go back to,
    usually that message, and the mark keeps its entry in use (and alive) all turn.
    """
    tail = 0  # blocks of Rewind. text at the end of the last user turn
    for message in reversed(messages):
        if not isinstance(message, UserMessage) or not _from_rewind(message):
            break
        tail += len(_parts(message.content))
    blocks = [b for turn in out for b in cast(list[JsonObject], turn["content"])]
    end = next(
        (b for b in reversed(blocks[: len(blocks) - tail]) if b["type"] not in THINKING), None
    )
    for block in (asked, end):
        if block is not None:
            block["cache_control"] = dict(cache)


def assistant_blocks(
    message: AssistantMessage, model: str, *, thinking: bool = True
) -> list[JsonObject]:
    """The reply as content blocks: as returned while unchanged, else from its fields."""
    native = message.native
    if native is not None and native.api == API and native.model == model:
        items = [dict(item) for item in native.items]
        if _says(items) == (message.content, _calls(message.tool_calls)):
            keep = thinking and (message.reasoning or "") == _thinking(items)
            return [b for b in items if keep or b["type"] not in THINKING]
    blocks: list[JsonObject] = []
    if message.content:
        blocks.append({"type": "text", "text": message.content})
    for call in message.tool_calls:
        blocks.append({"type": "tool_use", "id": call.id, "name": call.name, "input": _args(call)})
    return blocks


def parse_message(message: Any, model: str) -> Completion:
    """An SDK message (the final one of a stream) as a :class:`Completion`."""
    from rewind.provider import Completion

    items: list[JsonObject] = []
    for block in cast(list[Any], message.content):
        raw = cast(JsonObject, block.model_dump(mode="json", exclude_none=True))
        fields = KEPT_FIELDS.get(str(raw.get("type")))
        if fields is not None:
            items.append({k: raw[k] for k in fields if k in raw})
    text, calls = _says(items)
    reply = AssistantMessage(
        content=text,
        reasoning=_thinking(items) or None,
        tool_calls=tuple(
            ToolCall(id=call_id, name=name, arguments=json.dumps(arguments))
            for call_id, name, arguments in calls
        ),
        native=NativeTurn(api=API, model=model, items=tuple(items)) if items else None,
    )
    usage = message.usage
    read = int(getattr(usage, "cache_read_input_tokens", None) or 0)
    written = int(getattr(usage, "cache_creation_input_tokens", None) or 0)
    stop = str(message.stop_reason or "")
    return Completion(
        message=reply,
        usage=Usage(
            prompt_tokens=int(usage.input_tokens or 0) + read + written,
            completion_tokens=int(usage.output_tokens or 0),
            cached_tokens=read,
        ),
        finish_reason=FINISH.get(stop, stop or None),
    )


class AnthropicMessages:
    """Requests to one Messages API endpoint (here, Copilot's) with a bearer token."""

    def __init__(
        self,
        base_url: str,
        token: str,
        headers: Mapping[str, str],
        *,
        cache_ttl: str | None = "5m",
        client: AsyncAnthropic | None = None,
    ) -> None:
        """``cache_ttl``: how long cached prompts last ("5m" or "1h"); None caches nothing."""
        self._cache: dict[str, str] | None = (
            None if cache_ttl is None else {"type": "ephemeral", "ttl": cache_ttl}
        )
        if client is None:
            from anthropic import AsyncAnthropic

            # An explicit token: the SDK then sends no Anthropic key from the environment.
            client = AsyncAnthropic(
                base_url=base_url,
                auth_token=token,
                api_key=None,
                default_headers={k: v for k, v in headers.items() if k.lower() != "authorization"},
                timeout=900.0,
            )
        self._client = client

    async def complete(
        self,
        request: CompletionRequest,
        on_delta: DeltaListener | None,
        *,
        max_tokens: int,
        efforts: Sequence[str],
        headers: Mapping[str, str],
    ) -> Completion:
        import anthropic

        try:
            return await self._stream(request, on_delta, max_tokens, efforts, headers, True)
        except anthropic.BadRequestError as exc:
            if "signature" not in str(exc) and "thinking" not in str(exc):
                raise _error(exc) from exc
        try:  # thinking the API still won't take: once more without any
            return await self._stream(request, on_delta, max_tokens, efforts, headers, False)
        except anthropic.APIError as exc:
            raise _error(exc) from exc

    async def _stream(
        self,
        request: CompletionRequest,
        on_delta: DeltaListener | None,
        max_tokens: int,
        efforts: Sequence[str],
        headers: Mapping[str, str],
        thinking: bool,
    ) -> Completion:
        import anthropic

        from rewind.provider import Delta

        system, messages = to_anthropic(
            request.messages, request.model, thinking=thinking, cache=self._cache
        )
        params: JsonObject = {
            "model": request.model,
            "max_tokens": max_tokens,
            "messages": messages,
            "extra_headers": dict(headers),
        }
        if system:
            block: JsonObject = {"type": "text", "text": system}
            if self._cache is not None:  # tools and system: the same in every request
                block["cache_control"] = dict(self._cache)
            params["system"] = [block]
        if request.tools:
            params["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": t.parameters}
                for t in request.tools
            ]
        if efforts:  # adaptive thinking; older models get none
            params["thinking"] = {
                "type": "adaptive",
                "display": "summarized",
                "block_binding": {"prefix_mismatch_behavior": "drop_block"},
            }
            params["betas"] = [BINDING_BETA]
            effort = pick_effort(request.params.get("reasoning_effort"), efforts)
            if effort is not None:
                params["output_config"] = {"effort": effort}
        try:
            async with self._client.beta.messages.stream(**params) as stream:
                async for event in stream:
                    if on_delta is None:
                        continue
                    if event.type == "content_block_start":
                        if event.content_block.type == "tool_use":
                            on_delta(Delta("tool_call", event.content_block.name))
                    elif event.type == "content_block_delta":
                        if event.delta.type == "text_delta":
                            on_delta(Delta("text", event.delta.text))
                        elif event.delta.type == "thinking_delta":
                            on_delta(Delta("reasoning", event.delta.thinking))
                final = await stream.get_final_message()
        except anthropic.BadRequestError:
            raise
        except anthropic.APIError as exc:
            raise _error(exc) from exc
        return parse_message(final, request.model)

    async def aclose(self) -> None:
        await self._client.close()


def _parts(parts: Sequence[ContentPart]) -> list[JsonObject]:
    blocks: list[JsonObject] = []
    for part in parts:
        if isinstance(part, TextPart):
            if part.text:
                blocks.append({"type": "text", "text": part.text})
        else:
            if part.media_type in SENDABLE_IMAGE_TYPES:
                source = {"type": "base64", "media_type": part.media_type, "data": part.data}
                blocks.append({"type": "image", "source": source})
            else:
                note = f"[{part.media_type} image not sent: unsupported format]"
                blocks.append({"type": "text", "text": note})
    return blocks


def _says(items: Sequence[JsonObject]) -> tuple[str, list[tuple[str, str, object]]]:
    """A reply's text and tool calls (id, name, input), from its blocks."""
    text = "\n\n".join(str(b.get("text", "")) for b in items if b["type"] == "text")
    calls: list[tuple[str, str, object]] = [
        (str(b.get("id")), str(b.get("name")), cast(object, b.get("input") or {}))
        for b in items
        if b["type"] == "tool_use"
    ]
    return text, calls


def _calls(calls: Sequence[ToolCall]) -> list[tuple[str, str, object]]:
    return [(c.id, c.name, _args(c)) for c in calls]


def _thinking(items: Sequence[JsonObject]) -> str:
    return "\n".join(str(b.get("thinking", "")) for b in items if b["type"] == "thinking")


def _args(call: ToolCall) -> JsonObject:
    """A call's arguments as a JSON object ({} if they aren't one)."""
    try:
        value: Any = json.loads(call.arguments) if call.arguments.strip() else {}
    except json.JSONDecodeError:
        return {}
    return cast(JsonObject, value) if isinstance(value, dict) else {}


def _error(exc: Exception) -> Exception:
    from rewind.provider import ProviderError

    status = getattr(exc, "status_code", None)
    message = getattr(exc, "message", None) or str(exc)
    return ProviderError(f"HTTP {status}: {message}" if status else str(message))
