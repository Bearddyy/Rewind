"""OpenAI's Responses API (Copilot's models that speak only that, like GPT-5.x).

Nothing is stored server-side (``store: false``): each request carries the whole
conversation, with reasoning sent back as the encrypted items the model returned
while its reply is unchanged (see :class:`NativeTurn`).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

import httpx

from rewind.anthropic_api import pick_effort
from rewind.messages import (
    SENDABLE_IMAGE_TYPES,
    AssistantMessage,
    ContentPart,
    ImagePart,
    Message,
    NativeTurn,
    SystemMessage,
    TextPart,
    ToolCall,
    ToolMessage,
    UserMessage,
    joined_text,
)
from rewind.session import Usage

if TYPE_CHECKING:
    from rewind.provider import Completion, CompletionRequest, DeltaListener

JsonObject = dict[str, Any]
API = "responses"


def to_responses(messages: Sequence[Message], model: str) -> tuple[str, list[JsonObject]]:
    """The instructions (system prompt) and input items.

    Images returned by tools go in a user message right after the tool outputs, as
    for Chat Completions.
    """
    instructions: list[str] = []
    items: list[JsonObject] = []
    images: list[ImagePart] = []

    def flush() -> None:
        if images:
            content = [{"type": "input_text", "text": "[Images returned by tools]"}]
            content += [_image(p) for p in images]
            items.append({"role": "user", "content": content})
            images.clear()

    for message in messages:
        if not isinstance(message, ToolMessage):
            flush()
        match message:
            case SystemMessage(content=text):
                if items:
                    items.append({"role": "developer", "content": text})
                else:
                    instructions.append(text)
            case UserMessage(content=parts):
                content = _content(parts)
                if content:
                    items.append({"role": "user", "content": content})
            case AssistantMessage():
                items.extend(assistant_items(message, model))
            case ToolMessage():
                text = joined_text(message.content)
                found = [p for p in message.content if isinstance(p, ImagePart)]
                if found and not text:
                    text = f"[{len(found)} image(s) attached below]"
                items.append(
                    {
                        "type": "function_call_output",
                        "call_id": message.tool_call_id,
                        "output": text,
                    }
                )
                images.extend(found)
    flush()
    return "\n\n".join(instructions), items


def assistant_items(message: AssistantMessage, model: str) -> list[JsonObject]:
    """The reply as input items: as returned while unchanged, else from its fields."""
    native = message.native
    if native is not None and native.api == API and native.model == model:
        items = [dict(item) for item in native.items]
        if _says(items) == (message.content, _calls(message.tool_calls)):
            keep = (message.reasoning or "") == _summary(items)
            return [i for i in items if keep or i.get("type") != "reasoning"]
    out: list[JsonObject] = []
    if message.content:
        out.append(
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": message.content}],
            }
        )
    for call in message.tool_calls:
        out.append(
            {
                "type": "function_call",
                "call_id": call.id,
                "name": call.name,
                "arguments": call.arguments,
            }
        )
    return out


def parse_response(response: JsonObject, model: str) -> Completion:
    """A finished response (``response.completed``'s) as a :class:`Completion`."""
    from rewind.provider import Completion

    items: list[JsonObject] = []
    for raw in cast(list[Any], response.get("output") or []):
        if not isinstance(raw, dict):
            continue
        item = cast(JsonObject, raw)
        match item.get("type"):
            case "reasoning":
                kept = {
                    k: item[k] for k in ("type", "id", "summary", "encrypted_content") if k in item
                }
                items.append(kept)
            case "message":
                content = [
                    {"type": "output_text", "text": str(c.get("text", ""))}
                    for c in cast(list[JsonObject], item.get("content") or [])
                    if c.get("type") == "output_text"
                ]
                items.append({"type": "message", "role": "assistant", "content": content})
            case "function_call":
                items.append(
                    {k: item[k] for k in ("type", "call_id", "name", "arguments") if k in item}
                )
            case _:
                pass
    text, calls = _says(items)
    reply = AssistantMessage(
        content=text,
        reasoning=_summary(items) or None,
        tool_calls=tuple(ToolCall(id=i, name=n, arguments=a) for i, n, a in calls),
        native=NativeTurn(api=API, model=model, items=tuple(items)) if items else None,
    )
    usage = cast(JsonObject, response.get("usage") or {})
    details = cast(JsonObject, usage.get("input_tokens_details") or {})
    status = response.get("status")
    finish = "tool_calls" if calls else ("length" if status == "incomplete" else "stop")
    return Completion(
        message=reply,
        usage=Usage(
            prompt_tokens=usage.get("input_tokens"),
            completion_tokens=usage.get("output_tokens"),
            cached_tokens=details.get("cached_tokens"),
        )
        if usage
        else None,
        finish_reason=finish,
    )


class ResponsesAPI:
    """Streamed requests to one ``/responses`` endpoint."""

    def __init__(self, client: httpx.AsyncClient) -> None:
        self._client = client

    async def complete(
        self,
        request: CompletionRequest,
        on_delta: DeltaListener | None,
        *,
        efforts: Sequence[str],
        headers: Mapping[str, str],
    ) -> Completion:
        from rewind.provider import Delta, ProviderError

        instructions, items = to_responses(request.messages, request.model)
        body: JsonObject = {
            "model": request.model,
            "input": items,
            "stream": True,
            "store": False,
            "include": ["reasoning.encrypted_content"],
        }
        if instructions:
            body["instructions"] = instructions
        if request.tools:
            body["tools"] = [
                {
                    "type": "function",
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                }
                for t in request.tools
            ]
        if efforts:
            reasoning: JsonObject = {"summary": "auto"}
            effort = pick_effort(request.params.get("reasoning_effort"), efforts)
            if effort is not None:
                reasoning["effort"] = effort
            body["reasoning"] = reasoning
        final: JsonObject | None = None
        async with self._client.stream(
            "POST", "/responses", json=body, headers=dict(headers)
        ) as response:
            if response.status_code >= 400:
                text = (await response.aread()).decode(errors="replace")
                raise ProviderError(f"HTTP {response.status_code}: {text[:2000]}")
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                try:
                    event: Any = json.loads(line[5:].strip())
                except json.JSONDecodeError:
                    continue
                if not isinstance(event, dict):
                    continue
                data = cast(JsonObject, event)
                kind = data.get("type")
                if kind in ("response.completed", "response.incomplete"):
                    final = cast(JsonObject, data.get("response") or {})
                elif kind in ("response.failed", "error"):
                    failed = cast(JsonObject, data.get("response") or data)
                    raise ProviderError(
                        f"Responses API: {json.dumps(failed.get('error') or failed)[:2000]}"
                    )
                elif on_delta is None:
                    continue
                elif kind == "response.output_text.delta":
                    on_delta(Delta("text", str(data.get("delta", ""))))
                elif kind == "response.reasoning_summary_text.delta":
                    on_delta(Delta("reasoning", str(data.get("delta", ""))))
                elif kind == "response.output_item.added":
                    item = cast(JsonObject, data.get("item") or {})
                    if item.get("type") == "function_call":
                        on_delta(Delta("tool_call", str(item.get("name", ""))))
        if final is None:
            raise ProviderError("Responses API: the stream ended without a response")
        return parse_response(final, request.model)


def _content(parts: Sequence[ContentPart]) -> list[JsonObject]:
    content: list[JsonObject] = []
    for part in parts:
        if isinstance(part, TextPart):
            if part.text:
                content.append({"type": "input_text", "text": part.text})
        else:
            content.append(_image(part))
    return content


def _image(part: ImagePart) -> JsonObject:
    if part.media_type not in SENDABLE_IMAGE_TYPES:
        return {
            "type": "input_text",
            "text": f"[{part.media_type} image not sent: unsupported format]",
        }
    return {"type": "input_image", "image_url": part.data_url}


def _says(items: Sequence[JsonObject]) -> tuple[str, list[tuple[str, str, str]]]:
    """A reply's text and tool calls (call id, name, raw arguments), from its items."""
    texts = [
        str(c.get("text", ""))
        for i in items
        if i.get("type") == "message"
        for c in cast(list[JsonObject], i.get("content") or [])
    ]
    calls = [
        (str(i.get("call_id")), str(i.get("name")), str(i.get("arguments", "")))
        for i in items
        if i.get("type") == "function_call"
    ]
    return "\n\n".join(t for t in texts if t), calls


def _calls(calls: Sequence[ToolCall]) -> list[tuple[str, str, str]]:
    return [(c.id, c.name, c.arguments) for c in calls]


def _summary(items: Sequence[JsonObject]) -> str:
    """The reasoning summaries, the only readable part of a reasoning item."""
    return "\n".join(
        str(s.get("text", ""))
        for i in items
        if i.get("type") == "reasoning"
        for s in cast(list[JsonObject], i.get("summary") or [])
    )
