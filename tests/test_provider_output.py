from pathlib import Path

from rewind.messages import (
    AssistantMessage,
    ImagePart,
    TextPart,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from rewind.output import clip_output
from rewind.provider import parse_completion, to_wire


def test_tool_images_move_to_following_user_message() -> None:
    image = ImagePart(media_type="image/png", data="AAAA")
    wire = to_wire(
        [
            UserMessage.of("look"),
            AssistantMessage(tool_calls=(ToolCall(id="1", name="read", arguments="{}"),)),
            ToolMessage(
                tool_call_id="1", name="read", content=(TextPart(text="Image a.png"), image)
            ),
            AssistantMessage(content="I see it"),
        ]
    )
    assert [m["role"] for m in wire] == ["user", "assistant", "tool", "user", "assistant"]
    assert wire[2]["content"] == "Image a.png"
    assert wire[3]["content"][1]["image_url"]["url"] == "data:image/png;base64,AAAA"


def test_unsendable_images_become_a_note() -> None:
    # sent as they are, the server rejects every request after them
    svg = ImagePart(media_type="image/svg+xml", data="PHN2Zz4=")
    gif = ImagePart(media_type="image/gif", data="R0lGODlh")
    wire = to_wire(
        [
            UserMessage.of("look", [svg, gif]),
            AssistantMessage(tool_calls=(ToolCall(id="1", name="read", arguments="{}"),)),
            ToolMessage(tool_call_id="1", name="read", content=(TextPart(text="Image"), svg)),
        ]
    )
    note = {"type": "text", "text": "[image/svg+xml image not sent: unsupported format]"}
    assert wire[0]["content"][1] == note
    assert wire[0]["content"][2]["text"] == "[image/gif image not sent: unsupported format]"
    assert wire[3]["content"][1] == note
    assert "data:" not in str(wire)


def test_parse_completion_with_llama_cpp_timings() -> None:
    completion = parse_completion(
        {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": None,
                        "reasoning_content": "thinking",
                        "tool_calls": [
                            {
                                "id": "a",
                                "function": {"name": "bash", "arguments": {"command": "ls"}},
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2},
            "timings": {"cache_n": 8, "prompt_ms": 1.5, "predicted_ms": 3.0},
        }
    )
    assert completion.message.tool_calls[0].arguments == '{"command": "ls"}'
    assert completion.message.reasoning == "thinking"
    assert completion.usage is not None and completion.usage.cached_tokens == 8


def test_clip_output_keeps_error_lines_from_the_middle(tmp_path: Path) -> None:
    lines = [f"ok {i}" for i in range(1000)]
    lines[500] = "ERROR: something broke"
    saved = tmp_path / "out.log"
    clipped = clip_output("\n".join(lines), save_to=saved)
    assert "ok 0" in clipped and "ok 999" in clipped and "ok 500" not in clipped
    assert "ERROR: something broke" in clipped
    assert saved.read_text().count("\n") == 999


def test_streaming_accumulates_text_reasoning_and_tool_calls() -> None:
    import asyncio

    import httpx

    from rewind.provider import CompletionRequest, Delta, OpenAICompatible

    chunks: list[dict[str, object]] = [
        {"choices": [{"delta": {"reasoning_content": "hmm "}}]},
        {"choices": [{"delta": {"content": "Hel"}}]},
        {"choices": [{"delta": {"content": "lo"}}]},
        {"choices": [{"delta": {"tool_calls": [
            {"index": 0, "id": "t1", "function": {"name": "bash", "arguments": '{"comm'}}
        ]}}]},
        {"choices": [{"delta": {"tool_calls": [
            {"index": 0, "function": {"name": "bash", "arguments": 'and": "ls"}'}}
        ]}}]},
        {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
        {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 3}},
    ]  # fmt: skip
    sent: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        body = json.loads(request.content)
        sent.append(body)
        if "stream_options" in body:
            return httpx.Response(400, text="unknown field stream_options")
        lines = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, text=lines, headers={"content-type": "text/event-stream"})

    client = httpx.AsyncClient(base_url="http://x", transport=httpx.MockTransport(handler))
    provider = OpenAICompatible("http://x", client=client)
    deltas: list[Delta] = []
    completion = asyncio.run(
        provider.complete(CompletionRequest(model="m", messages=[]), on_delta=deltas.append)
    )
    assert len(sent) == 2 and "stream_options" not in sent[1]  # retried without it
    assert completion.message.content == "Hello"
    assert completion.message.reasoning == "hmm "
    assert completion.message.tool_calls[0].arguments == '{"command": "ls"}'
    assert completion.message.tool_calls[0].name == "bash"
    assert completion.usage is not None and completion.usage.completion_tokens == 3
    assert [d.kind for d in deltas] == ["reasoning", "text", "text", "tool_call"]
