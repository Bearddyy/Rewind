"""Anthropic's Messages API and OpenAI's Responses API, as used for Copilot's models."""

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
from anthropic.types.beta import BetaMessage
from helpers import call, says
from test_turn_end import reflecting, turn_then_settle

from rewind.anthropic_api import parse_message, pick_effort, to_anthropic
from rewind.copilot import CopilotModel
from rewind.messages import (
    AssistantMessage,
    ImagePart,
    NativeTurn,
    SystemMessage,
    TextPart,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from rewind.provider import CompletionRequest, Delta, ToolSchema
from rewind.responses_api import ResponsesAPI, parse_response, to_responses

PNG = ImagePart(media_type="image/png", data="iVBORw0KGgo=")
CALL = ToolCall(id="toolu_1", name="bash", arguments='{"command": "ls"}')


def signed_reply(model: str = "claude-x") -> AssistantMessage:
    """A reply as the Messages API returned it: signed thinking, then a tool call."""
    items = (
        {"type": "thinking", "thinking": "Look first.", "signature": "sig"},
        {"type": "tool_use", "id": "toolu_1", "name": "bash", "input": {"command": "ls"}},
    )
    return AssistantMessage(
        reasoning="Look first.",
        tool_calls=(CALL,),
        native=NativeTurn(api="anthropic", model=model, items=items),
    )


def test_messages_api_shape() -> None:
    system, messages = to_anthropic(
        [
            SystemMessage(content="Be brief."),
            UserMessage.of("look", [PNG]),
            signed_reply(),
            ToolMessage(tool_call_id="toolu_1", name="bash", content=(TextPart(text="a.txt"),)),
            UserMessage.of("[Rewind.] a hint"),
        ],
        "claude-x",
    )
    assert system == "Be brief."
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert messages[0]["content"][1]["source"]["media_type"] == "image/png"
    assert [b["type"] for b in messages[1]["content"]] == ["thinking", "tool_use"]
    # the tool result and the hint after it are one user turn, result first
    assert [b["type"] for b in messages[2]["content"]] == ["tool_result", "text"]
    assert messages[2]["content"][0]["tool_use_id"] == "toolu_1"


def test_cache_marks_the_users_message_and_the_end_before_rewinds_notes() -> None:
    cache = {"type": "ephemeral", "ttl": "1h"}

    def marked(*tail: Any) -> list[str]:
        _, messages = to_anthropic(
            [
                SystemMessage(content="Be brief."),
                UserMessage.of("list the files"),
                signed_reply(),
                ToolMessage(tool_call_id="toolu_1", name="bash", content=(TextPart(text="a"),)),
                *tail,
            ],
            "claude-x",
            cache=cache,
        )
        blocks = [b for m in messages for b in m["content"]]
        assert all(b["cache_control"] == cache for b in blocks if "cache_control" in b)
        return [b.get("text") or b["type"] for b in blocks if "cache_control" in b]

    assert marked() == ["list the files", "tool_result"]
    # a hint (gone again next request) and the end-of-turn check stay outside the mark
    assert marked(UserMessage.of("[Rewind.] a hint")) == ["list the files", "tool_result"]
    reply = AssistantMessage(content="a")
    assert marked(reply, UserMessage.of("[Rewind.] check")) == ["list the files", "a"]
    # Rewind.'s notes are never the user's message
    assert marked(reply, UserMessage.of("thanks"), UserMessage.of("[Rewind.] x")) == ["thanks"]
    _, plain = to_anthropic([UserMessage.of("hi")], "claude-x")
    assert "cache_control" not in plain[0]["content"][0]


def test_signed_thinking_goes_back_only_while_the_reply_is_unchanged() -> None:
    def blocks(reply: AssistantMessage, model: str = "claude-x") -> list[str]:
        _, messages = to_anthropic([UserMessage.of("go"), reply], model)
        return [b["type"] for b in messages[1]["content"]]

    reply = signed_reply()
    assert blocks(reply) == ["thinking", "tool_use"]
    # a rewind that keeps the call but drops (or rewrites) the thinking
    assert blocks(reply.model_copy(update={"reasoning": None})) == ["tool_use"]
    # an edited reply is rebuilt from its fields
    edited = reply.model_copy(update={"content": "edited", "reasoning": None})
    assert blocks(edited) == ["text", "tool_use"]
    # another model can't read this one's thinking
    assert blocks(reply, "claude-y") == ["tool_use"]


def test_parse_message_keeps_what_can_go_back() -> None:
    message = BetaMessage.model_validate(
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-x",
            "content": [
                {"type": "thinking", "thinking": "Plan.", "signature": "sig"},
                {"type": "text", "text": "Checking.", "citations": None},
                {"type": "tool_use", "id": "toolu_9", "name": "bash", "input": {"command": "ls"}},
            ],
            "stop_reason": "tool_use",
            "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 90},
        }
    )
    completion = parse_message(message, "claude-x")
    reply = completion.message
    assert (reply.content, reply.reasoning) == ("Checking.", "Plan.")
    assert reply.tool_calls == (ToolCall(id="toolu_9", name="bash", arguments='{"command": "ls"}'),)
    assert completion.finish_reason == "tool_calls"
    assert completion.usage is not None and completion.usage.prompt_tokens == 100
    assert reply.native is not None
    assert reply.native.items[1] == {"type": "text", "text": "Checking."}  # no citations key
    # and it goes back exactly as it came
    _, messages = to_anthropic([UserMessage.of("go"), reply], "claude-x")
    assert messages[1]["content"] == list(reply.native.items)


def test_effort_levels_map_to_what_the_model_has() -> None:
    efforts = ("low", "medium", "high")
    assert pick_effort("high", efforts) == "high"
    assert pick_effort("max", efforts) == "high"
    assert pick_effort("none", efforts) == "low"
    assert pick_effort(None, efforts) is None
    assert pick_effort("high", ()) is None


def test_copilot_picks_an_api_per_model() -> None:
    def model(*endpoints: str) -> CopilotModel:
        return CopilotModel("m", "", endpoints, True, ())

    assert model("/chat/completions", "/v1/messages").api == "messages"
    assert model("/chat/completions").api == "chat"
    assert model("/responses", "ws:/responses").api == "responses"
    assert model("ws:/responses").api is None


def test_responses_shape_and_replay() -> None:
    reasoning: dict[str, Any] = {
        "type": "reasoning",
        "id": "rs_1",
        "summary": [],
        "encrypted_content": "enc",
    }
    reply = AssistantMessage(
        tool_calls=(ToolCall(id="call_1", name="bash", arguments='{"command":"ls"}'),),
        native=NativeTurn(
            api="responses",
            model="gpt-x",
            items=(
                reasoning,
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "bash",
                    "arguments": '{"command":"ls"}',
                },
            ),
        ),
    )
    instructions, items = to_responses(
        [
            SystemMessage(content="Be brief."),
            UserMessage.of("look"),
            reply,
            ToolMessage(tool_call_id="call_1", name="bash", content=(TextPart(text="x"), PNG)),
        ],
        "gpt-x",
    )
    assert instructions == "Be brief."
    kinds = [i.get("type", i.get("role")) for i in items]
    assert kinds == ["user", "reasoning", "function_call", "function_call_output", "user"]
    assert items[1]["encrypted_content"] == "enc"
    assert items[4]["content"][1]["type"] == "input_image"  # the tool's image, after it
    # another model gets the call without the reasoning
    _, other = to_responses([UserMessage.of("look"), reply], "gpt-y")
    assert [i.get("type") for i in other[1:]] == ["function_call"]


def test_responses_stream() -> None:
    final: dict[str, Any] = {
        "status": "completed",
        "output": [
            {
                "type": "reasoning",
                "id": "rs_1",
                "summary": [{"type": "summary_text", "text": "Hm."}],
                "encrypted_content": "enc",
            },
            {
                "type": "message",
                "id": "msg_1",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Hi", "annotations": []}],
            },
        ],
        "usage": {
            "input_tokens": 12,
            "output_tokens": 3,
            "input_tokens_details": {"cached_tokens": 8},
        },
    }
    events: list[dict[str, Any]] = [
        {"type": "response.reasoning_summary_text.delta", "delta": "Hm."},
        {"type": "response.output_text.delta", "delta": "Hi"},
        {"type": "response.completed", "response": final},
    ]
    body = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
    sent: list[Any] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    async def go() -> tuple[Any, list[Delta]]:
        deltas: list[Delta] = []
        client = httpx.AsyncClient(
            base_url="https://copilot.test", transport=httpx.MockTransport(handler)
        )
        request = CompletionRequest(
            model="gpt-x",
            messages=[SystemMessage(content="sys"), UserMessage.of("hello")],
            tools=[ToolSchema("bash", "Run a command", {"type": "object", "properties": {}})],
            params={"reasoning_effort": "high"},
        )
        result = await ResponsesAPI(client).complete(
            request, deltas.append, efforts=("low", "medium", "high"), headers={}
        )
        await client.aclose()
        return result, deltas

    completion, deltas = asyncio.run(go())
    assert [(d.kind, d.text) for d in deltas] == [("reasoning", "Hm."), ("text", "Hi")]
    assert completion.message.content == "Hi" and completion.message.reasoning == "Hm."
    assert completion.usage is not None and completion.usage.cached_tokens == 8
    body_sent = sent[0]
    assert body_sent["store"] is False and body_sent["reasoning"] == {
        "summary": "auto",
        "effort": "high",
    }
    assert body_sent["instructions"] == "sys" and body_sent["tools"][0]["name"] == "bash"
    native = completion.message.native
    assert native is not None and native.items[0]["encrypted_content"] == "enc"
    assert "id" not in native.items[1]  # message ids aren't sent back without storage
    assert parse_response(final, "gpt-x").message.content == "Hi"


def test_no_thinking_cap_for_models_that_cannot_be_prefilled(tmp_path: Path) -> None:
    engine, provider = reflecting(
        tmp_path,
        [
            says(call("bash", command="true")),
            says(text="Done."),
            AssistantMessage(
                reasoning="hmm " * 400,  # over the cap, but it can't be cut off and resumed
                tool_calls=(
                    call("rewind_turn", to="drop_work", summary="Did it.", keep_reply=True),
                ),
            ),
        ],
        reflect_thinking_cap=100,
    )
    provider.prefills_reasoning = False  # pyright: ignore[reportAttributeAccessIssue]
    turn_then_settle(engine)
    assert len(provider.requests) == 3
    assert not any(isinstance(r.messages[-1], AssistantMessage) for r in provider.requests)
