from __future__ import annotations

import json
from pathlib import Path

from rewind.board.models import Actor
from rewind.board.store import Store
from rewind.board.watch import Follower, render


def entry(**message: object) -> str:
    return json.dumps({"type": "message", "id": "x", "message": message})


def test_render_shows_thinking_calls_results_and_errors() -> None:
    assistant = entry(
        role="assistant",
        content="",
        reasoning="Look first.",
        tool_calls=[{"id": "1", "name": "bash", "arguments": '{"command":"ls"}'}],
    )
    shown = "\n".join(render(assistant))
    assert "Look first." in shown and "▸ bash" in shown and '"command":"ls"' in shown
    ok = render(
        entry(role="tool", name="bash", is_error=False, content=[{"type": "text", "text": "a\nb"}])
    )
    bad = render(
        entry(role="tool", name="bash", is_error=True, content=[{"type": "text", "text": "boom"}])
    )
    assert "a" in "\n".join(ok) and "✗" in "\n".join(bad)
    assert render("not json") == [] and render(json.dumps({"type": "cut"})) != []


def test_follower_prints_new_entries_once_and_survives_a_half_written_line(tmp_path: Path) -> None:
    store = Store(tmp_path / ".rewind" / "board.sqlite")
    store.create(Actor(role="human"), title="Do the thing", status="queued")
    store.dispose()
    sessions = tmp_path / ".rewind" / "sessions"
    sessions.mkdir(parents=True)
    log = sessions / "T-0001-1.jsonl"
    lines: list[str] = []
    follower = Follower(tmp_path, lines.append, history=2)
    follower.poll()
    assert any("board:" in ln for ln in lines)

    first = entry(role="assistant", content="hello there", tool_calls=[])
    second = entry(role="assistant", content="second thought", tool_calls=[])
    log.write_text(first + "\n" + second[:20])  # the second is cut off mid-write
    follower.poll()
    text = "\n".join(lines)
    assert "T-0001-1 (worker) Do the thing" in text and "hello there" in text
    assert "second thought" not in text

    with log.open("a") as handle:
        handle.write(second[20:] + "\n")
    follower.poll()
    follower.poll()
    text = "\n".join(lines)
    assert text.count("second thought") == 1 and text.count("hello there") == 1
    follower.store.dispose()
