"""Rewind hints on tool results, the calls list in notes, and the repeat warning."""

import asyncio
from pathlib import Path

from helpers import call, make_engine, says, tool_text

from rewind.messages import AssistantMessage, ToolMessage


def results(engine_messages: list[object]) -> list[str]:
    return [tool_text(m) for m in engine_messages if isinstance(m, ToolMessage)]  # type: ignore[arg-type]


def test_failed_call_gets_the_detour_hint_once_per_message(tmp_path: Path) -> None:
    engine, _ = make_engine(
        tmp_path,
        [
            says(call("bash", command="false")),
            says(call("bash", command="false")),
            says(text="gave up"),
            says(call("bash", command="false")),
            says(text="again"),
        ],
    )

    async def go() -> None:
        await engine.run("one")
        await engine.run("two")

    asyncio.run(go())
    texts = results(list(engine.session.messages()))
    assert ["detour" in t for t in texts] == [True, False, True]


def test_work_hint_fires_each_time_work_passes_the_threshold(tmp_path: Path) -> None:
    engine, _ = make_engine(
        tmp_path,
        [
            says(call("bash", command="printf 'x%.0s' $(seq 300)")),
            says(call("bash", command="printf 'x%.0s' $(seq 300)")),
            says(call("bash", command="printf 'x%.0s' $(seq 300)")),
            says(call("bash", command="printf 'x%.0s' $(seq 300)")),
            says(text="done"),
        ],
        work_hint_tokens=150,
        trim_hints=False,
    )
    asyncio.run(engine.run("go"))
    texts = results(list(engine.session.messages()))
    hinted = ["tokens of work" in t for t in texts]
    assert hinted == [False, True, False, True]  # ~90 tokens a step; hint at 150 and 300


def test_nudge_replaces_the_work_hint(tmp_path: Path) -> None:
    engine, _ = make_engine(
        tmp_path,
        [says(call("bash", command="echo hi")), says(text="ok")],
        rewind_nudge=True,
    )
    asyncio.run(engine.run("go"))
    (text,) = results(list(engine.session.messages()))
    assert "Consider rewinding." in text and "this turn" in text


def test_no_hints_without_the_rewind_tool(tmp_path: Path) -> None:
    engine, _ = make_engine(
        tmp_path,
        [says(call("bash", command="false")), says(text="ok")],
        tools=("bash",),
        rewind_nudge=True,
    )
    asyncio.run(engine.run("go"))
    (text,) = results(list(engine.session.messages()))
    assert "[rewind]" not in text


def test_note_lists_calls_but_not_failed_ones(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("x\n")
    engine, _ = make_engine(
        tmp_path,
        [
            says(call("read", path="a.txt")),
            says(call("bash", cmd="bad")),  # invalid: cleaned out, not listed
            says(call("bash", command="echo ok")),
            says(call("rewind", to="drop_work", summary="Read a.txt.")),
            says(text="done"),
        ],
    )
    asyncio.run(engine.run("go"))
    note = results(list(engine.session.messages()))[-1]
    assert "Calls removed (results gone, effects remain): read(a.txt); bash(echo ok)" in note
    assert "bad" not in note
    assert "Not a message from the user" in note


def test_rewinding_the_same_step_repeatedly_warns(tmp_path: Path) -> None:
    replies: list[AssistantMessage] = []
    for _ in range(3):
        replies += [
            says(call("bash", command="make")),
            says(call("rewind", to="drop_last", summary="make failed again")),
        ]
    engine, _ = make_engine(tmp_path, [*replies, says(text="stuck")])
    asyncio.run(engine.run("build"))
    notes = [t for t in results(list(engine.session.messages())) if t.startswith("You rewound")]
    assert notes and "rewound this same step 3 times" in notes[-1]
