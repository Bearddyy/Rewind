import asyncio
import json
from collections.abc import Coroutine
from pathlib import Path
from typing import Any

from helpers import call, make_engine, says, shape, tool_text

from rewind.messages import (
    AssistantMessage,
    ImagePart,
    TextPart,
    ToolMessage,
    UserMessage,
    joined_text,
)


def run[T](coro: Coroutine[Any, Any, T]) -> T:
    return asyncio.run(coro)


PADDING = "".join(f"# filler line {i}\n" for i in range(20))


def test_edit_episode_collapses_to_net_change(tmp_path: Path) -> None:
    target = tmp_path / "app.py"
    target.write_text(PADDING + "def fetch(url):\n    return get(url)\n")
    engine, _ = make_engine(
        tmp_path,
        [
            says(call("read", path="app.py")),
            says(call("edit", path="app.py", edits=[{"old": "def fetch(uri):", "new": "x"}])),
            says(
                call(
                    "edit",
                    path="app.py",
                    edits=[{"old": "    return get(url)", "new": "    return retry(get, url)"}],
                )
            ),
            says(call("bash", command="true")),
            says(text="done"),
        ],
    )
    reply = run(engine.run("add retry"))
    assert reply.content == "done"
    assert target.read_text() == PADDING + "def fetch(url):\n    return retry(get, url)\n"
    messages = engine.session.messages()
    assert shape(messages) == ["U", "A:edit", "T:edit", "A:read", "T:read", "A:bash", "T:bash", "A"]
    edit_call = messages[1]
    assert isinstance(edit_call, AssistantMessage)
    edits = json.loads(edit_call.tool_calls[0].arguments)["edits"]
    assert edits == [{"old": "    return get(url)\n", "new": "    return retry(get, url)\n"}]
    assert "retry(get, url)" in tool_text(messages[4])  # the read shows the final file


def test_episode_collapses_when_model_replies(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text(PADDING + "one\ntwo\n")
    engine, _ = make_engine(
        tmp_path,
        [
            says(call("edit", path="a.txt", edits=[{"old": "nope", "new": "x"}])),
            says(call("edit", path="a.txt", edits=[{"old": "two", "new": "2"}])),
            says(text="changed it"),
        ],
    )
    run(engine.run("edit"))
    assert shape(engine.session.messages()) == ["U", "A:edit", "T:edit", "A"]


def test_failed_episode_is_kept_so_the_error_stays_visible(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("one\n")
    engine, _ = make_engine(
        tmp_path,
        [
            says(call("edit", path="a.txt", edits=[{"old": "nope", "new": "x"}])),
            says(text="could not"),
        ],
    )
    run(engine.run("edit"))
    assert shape(engine.session.messages()) == ["U", "A:edit", "T:edit!", "A"]


def test_new_file_episode_becomes_write(tmp_path: Path) -> None:
    engine, _ = make_engine(
        tmp_path,
        [
            says(call("write", path="n.txt", content="a\nb\n")),
            says(call("edit", path="n.txt", edits=[{"old": "b", "new": "c"}])),
            says(text="ok"),
        ],
    )
    run(engine.run("make file"))
    messages = engine.session.messages()
    assert shape(messages) == ["U", "A:write", "T:write", "A"]
    write = messages[1]
    assert isinstance(write, AssistantMessage)
    assert json.loads(write.tool_calls[0].arguments)["content"] == "a\nc\n"


def test_invalid_call_is_removed_once_a_valid_call_follows(tmp_path: Path) -> None:
    engine, _ = make_engine(
        tmp_path,
        [
            says(call("bash", cmd="echo hi")),  # wrong argument name
            says(call("bash", raw="{not json")),
            says(call("bash", command="echo hi")),
            says(text="hi"),
        ],
    )
    run(engine.run("say hi"))
    messages = engine.session.messages()
    assert shape(messages) == ["U", "A:bash", "T:bash", "A"]
    assert tool_text(messages[2]).strip() == "hi"


def test_rewind_drop_work_keeps_call_and_note(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("x\n")
    engine, provider = make_engine(
        tmp_path,
        [
            says(call("bash", command="echo setup")),
            says(call("edit", path="a.txt", edits=[{"old": "x", "new": "y"}])),
            says(call("rewind", to="drop_work", summary="Set up and changed a.txt to y.")),
            says(text="all done"),
        ],
    )
    run(engine.run("do it"))
    messages = engine.session.messages()
    assert shape(messages) == ["U", "A:rewind", "T:rewind", "A"]
    note = tool_text(messages[2])
    assert "a.txt" in note and "echo setup" in note
    # The model saw the rewound context on its final request.
    assert shape(provider.requests[-1].messages)[1:] == ["U", "A:rewind", "T:rewind"]


def test_rewind_to_point_and_menu(tmp_path: Path) -> None:
    def rewind_to_first_step() -> AssistantMessage:
        first_step = engine.session.view[1].id  # the "echo one" step
        return says(call("rewind", to=first_step[:5], summary="two ran"))

    engine, provider = make_engine(
        tmp_path,
        [
            says(call("bash", command="echo one")),
            says(call("bash", command="echo two")),
            says(call("rewind_points")),
            rewind_to_first_step,
            says(text="ok"),
        ],
    )
    run(engine.run("go"))
    messages = engine.session.messages()
    assert shape(messages) == ["U", "A:bash", "T:bash", "A:rewind", "T:rewind", "A"]
    note = tool_text(messages[4])
    assert "echo two" in note and "echo one" not in note
    menu_text = tool_text(provider.requests[3].messages[-1])
    assert "Rewind points" in menu_text and "bash(echo one)" in menu_text
    assert "Back to the plan." in menu_text  # the footer comes with the list, goes with the rewind
    assert not any("Back to the plan." in tool_text(m) for m in messages if m.role == "tool")


def test_trim_last_alongside_next_call(tmp_path: Path) -> None:
    engine, _ = make_engine(
        tmp_path,
        [
            says(call("bash", command="seq 1 500")),
            says(
                call("rewind", to="trim_last", summary="succeeded"),
                call("bash", command="echo next"),
            ),
            says(text="ok"),
        ],
    )
    run(engine.run("count"))
    messages = engine.session.messages()
    # The trimming step stays as made, both calls and both results.
    assert shape(messages) == ["U", "A:bash", "T:bash", "A:rewind,bash", "T:rewind", "T:bash", "A"]
    trimmed_id = engine.session.view[2].id
    assert tool_text(messages[2]) == f"[output removed from context, id {trimmed_id}] succeeded"
    assert tool_text(messages[4]).startswith("Trimmed: removed ~")
    assert tool_text(messages[5]).strip() == "next"


def test_rewind_must_be_alone(tmp_path: Path) -> None:
    engine, _ = make_engine(
        tmp_path,
        [
            says(call("bash", command="echo a")),
            says(call("rewind", to="drop_work", summary="s"), call("bash", command="echo b")),
            says(text="ok"),
        ],
    )
    run(engine.run("x"))
    messages = engine.session.messages()
    results = [m for m in messages if isinstance(m, ToolMessage) and m.name == "rewind"]
    assert results and results[0].is_error


def test_large_output_gets_trim_hint(tmp_path: Path) -> None:
    big = says(call("bash", command=f"yes {'x' * 99} | head -n 60"))  # ~6000 chars
    engine, provider = make_engine(tmp_path, [big, says(text="ok")])
    run(engine.run("x"))
    hint = provider.requests[1].messages[-1]
    assert isinstance(hint, UserMessage) and "trim_last" in joined_text(hint.content)


def test_failed_call_stays_if_another_tool_runs_before_the_retry(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("x\n")
    engine, _ = make_engine(
        tmp_path,
        [
            says(call("bash", cmd="echo hi")),  # invalid
            says(call("read", path="a.txt")),  # a different tool: the model moved on
            says(call("bash", command="echo hi")),
            says(text="ok"),
        ],
    )
    run(engine.run("x"))
    assert shape(engine.session.messages()) == [
        "U", "A:bash", "T:bash!", "A:read", "T:read", "A:bash", "T:bash", "A",
    ]  # fmt: skip


def test_unknown_tool_name_is_corrected_by_any_valid_call(tmp_path: Path) -> None:
    engine, _ = make_engine(
        tmp_path,
        [
            says(call("shell", command="echo hi")),
            says(call("bash", command="echo hi")),
            says(text="ok"),
        ],
    )
    run(engine.run("x"))
    assert shape(engine.session.messages()) == ["U", "A:bash", "T:bash", "A"]


def test_user_turn_between_keeps_the_failed_call(tmp_path: Path) -> None:
    engine, _ = make_engine(
        tmp_path,
        [
            says(call("bash", cmd="echo hi")),  # invalid
            says(text="That call failed."),
            says(call("bash", command="echo hi")),
            says(text="ok"),
        ],
    )
    run(engine.run("x"))
    run(engine.run("try again"))
    assert shape(engine.session.messages()) == [
        "U", "A:bash", "T:bash!", "A", "U", "A:bash", "T:bash", "A",
    ]  # fmt: skip


def test_retry_keeps_its_text_and_reasoning(tmp_path: Path) -> None:
    from rewind.messages import AssistantMessage as A

    retry = A(content="Fixing the argument.", reasoning="wrong key", tool_calls=(
        call("bash", command="echo hi"),
    ))  # fmt: skip
    engine, _ = make_engine(tmp_path, [says(call("bash", cmd="echo hi")), retry, says(text="ok")])
    run(engine.run("x"))
    messages = engine.session.messages()
    assert shape(messages) == ["U", "A:bash", "T:bash", "A"]
    assert messages[1] == retry


def test_partial_read_episode_does_not_add_a_whole_file_read(tmp_path: Path) -> None:
    (tmp_path / "big.py").write_text(PADDING * 10 + "x = 1\n")
    engine, _ = make_engine(
        tmp_path,
        [
            says(call("read", path="big.py", start_line=200)),
            says(call("edit", path="big.py", edits=[{"old": "x = 1", "new": "x = 2"}])),
            says(text="done"),
        ],
    )
    run(engine.run("set x to 2"))
    assert shape(engine.session.messages()) == ["U", "A:edit", "T:edit", "A"]


def test_read_gives_svg_source_and_converts_other_images(tmp_path: Path) -> None:
    from PIL import Image

    (tmp_path / "icon.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg"/>\n')
    frames = [Image.new("RGB", (4, 4), colour) for colour in ("red", "blue")]
    frames[0].save(tmp_path / "anim.gif", save_all=True, append_images=frames[1:])
    (tmp_path / "broken.ico").write_bytes(b"\0\0\1\0" + bytes(60))
    engine, _ = make_engine(
        tmp_path,
        [
            says(
                call("read", path="icon.svg"),
                call("read", path="anim.gif"),
                call("read", path="broken.ico"),
            ),
            says(text="done"),
        ],
    )
    run(engine.run("look at the images"))
    svg, gif, ico = [e.message for e in engine.session.view if isinstance(e.message, ToolMessage)]
    assert all(isinstance(p, TextPart) for p in svg.content)
    assert "<svg" in tool_text(svg)
    (_, image) = gif.content
    assert isinstance(image, ImagePart) and image.media_type == "image/png"
    assert tool_text(gif) == "Image anim.gif (image/gif converted to PNG, first of 2 frames)"
    assert ico.is_error and "could not be read as image/vnd.microsoft.icon" in tool_text(ico)
