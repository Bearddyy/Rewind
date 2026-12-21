"""Rewind hints on tool results, the calls list in notes, and the repeat warning."""

import asyncio
from pathlib import Path
from typing import Any

from helpers import call, make_engine, says, shape, tool_text

from rewind.messages import AssistantMessage, ToolMessage
from rewind.session import MessageEntry
from rewind.tools import rewind as rewind_tool


def results(engine_messages: list[object]) -> list[str]:
    return [tool_text(m) for m in engine_messages if isinstance(m, ToolMessage)]  # type: ignore[arg-type]


def write_tool(tmp_path: Path) -> None:
    """bin/slugtool: a program the model 'installs' partway through a detour."""
    (tmp_path / "bin").mkdir()
    tool = tmp_path / "bin" / "slugtool"
    tool.write_text("#!/bin/sh\necho checked\n")
    tool.chmod(0o755)


def test_a_failure_alone_gets_no_hint(tmp_path: Path) -> None:
    engine, _ = make_engine(
        tmp_path, [says(call("bash", command="slugtool --check")), says(text="gave up")]
    )
    asyncio.run(engine.run("check it"))
    (text,) = results(list(engine.session.messages()))
    assert "[rewind]" not in text


def test_detour_hint_when_what_failed_works(tmp_path: Path) -> None:
    write_tool(tmp_path)
    user_id: list[str] = []

    def rewind_to_point() -> AssistantMessage:
        user_id.append(engine.session.view[0].id)
        return says(call("rewind", to=user_id[0], summary="slugtool is at bin/; checked"))

    engine, _ = make_engine(
        tmp_path,
        [
            says(call("bash", command="slugtool --check")),
            says(call("bash", command="ls -la")),  # trivial: neither opens nor closes it
            says(call("bash", command="PATH=bin:$PATH slugtool --check")),
            rewind_to_point,
            says(text="done"),
        ],
        detour_hint_tokens=0,
    )
    asyncio.run(engine.run("check it"))
    view = engine.session.view
    assert view[0].id == user_id[0]  # the user's message stays; the detour went
    note = tool_text(view[2].message)
    assert note.startswith("You rewound") and "slugtool is at bin/" in note
    logged = [
        tool_text(e.message)
        for e in engine.session.entries
        if isinstance(e, MessageEntry) and isinstance(e.message, ToolMessage)
    ]
    hinted = [t for t in logged if "That worked" in t]
    assert len(hinted) == 1 and f'rewind(to="{user_id[0]}"' in hinted[0]


def test_python_m_and_versions_match_the_program(tmp_path: Path) -> None:
    from rewind.engine import _programs  # pyright: ignore[reportPrivateUsage]

    assert _programs("PYTHONPATH=src /tmp/v/bin/python3.14 -m pytest -q") == {"pytest"}
    assert _programs("cd repo && uv run --with pytest pytest -q") == {"pytest"}
    assert _programs("command -v python3 || true; ls /usr/bin") == {"python"}
    assert _programs("sudo pacman -S python | grep Packages") == {"pacman"}


def test_small_detours_get_no_hint(tmp_path: Path) -> None:
    write_tool(tmp_path)
    engine, _ = make_engine(
        tmp_path,
        [
            says(call("bash", command="slugtool --check")),
            says(call("bash", command="PATH=bin:$PATH slugtool --check")),
            says(text="done"),
        ],
    )
    asyncio.run(engine.run("check it"))
    assert all("[rewind]" not in t for t in results(list(engine.session.messages())))


def lines(n: int) -> AssistantMessage:
    """A bash step printing n lines of 100 characters (bash clips single long lines)."""
    return says(call("bash", command=f"yes {'x' * 99} | head -n {n}"))


def test_trim_hint_is_for_command_output_not_reads(tmp_path: Path) -> None:
    (tmp_path / "big.txt").write_text("y" * 5000)
    engine, _ = make_engine(
        tmp_path,
        [
            says(call("read", path="big.txt")),
            lines(30),  # ~3000 chars: under 4000
            lines(50),
            says(text="done"),
        ],
        work_hint_tokens=0,
    )
    asyncio.run(engine.run("go"))
    texts = results(list(engine.session.messages()))
    assert ["Long output" in t for t in texts] == [False, False, True]


def test_hints_back_off_and_stop_at_the_cap_until_a_rewind(tmp_path: Path) -> None:
    engine, _ = make_engine(
        tmp_path,
        [
            lines(50),  # ~5000 chars: hint; the threshold doubles to 8000
            lines(50),  # no hint
            lines(90),  # ~9000: hint; the cap of 2 is reached
            lines(190),  # ~19000: capped
            says(call("rewind", to="trim_last", summary="190 lines of x")),  # heeded: reset
            lines(50),  # hint again
            says(text="done"),
        ],
        work_hint_tokens=0,
    )
    asyncio.run(engine.run("go"))
    texts = [t for t in results(list(engine.session.messages())) if "rewound" not in t]
    hinted = ["Long output" in t for t in texts]
    assert hinted == [True, False, True, False, True]  # the 4th: capped, then trimmed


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
    # ~90 tokens a step: a hint past 150, then (doubled) past 300
    assert hinted == [False, True, False, True]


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


def test_a_rewind_freeing_too_little_isnt_made_and_goes_once_the_model_moves_on(
    tmp_path: Path, monkeypatch: Any
) -> None:
    monkeypatch.setattr(rewind_tool, "MIN_SAVING", 100)
    long_summary = "Ran echo; it printed hi, as expected, nothing else to note here. " * 3
    engine, provider = make_engine(
        tmp_path,
        [
            says(call("bash", command="echo hi")),
            says(call("rewind", to="drop_last", summary=long_summary)),
            says(call("rewind", to="drop_last", summary=long_summary)),
            says(call("bash", command="echo again")),
            says(text="done"),
        ],
    )
    asyncio.run(engine.run("go"))
    seen = [tool_text(m) for m in provider.requests[3].messages if isinstance(m, ToolMessage)]
    assert seen[-1].startswith("Not rewound: that would free ~")  # shown while still rewinding
    assert shape(engine.session.messages()) == ["U", "A:bash", "T:bash", "A:bash", "T:bash", "A"]
    assert [getattr(e, "reason", None) for e in engine.session.entries].count("transient") == 1


def test_a_trim_freeing_too_little_isnt_made(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setattr(rewind_tool, "MIN_SAVING", 100)
    engine, _ = make_engine(
        tmp_path,
        [
            says(call("bash", command="echo hi")),
            says(call("rewind", to="trim_last", summary="it printed hi")),
            says(text="done"),
        ],
    )
    asyncio.run(engine.run("go"))
    assert results(list(engine.session.messages())) == ["hi"]
