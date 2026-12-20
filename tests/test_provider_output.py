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
