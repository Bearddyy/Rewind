"""Rewind hints (a [Rewind.] message after a step), the calls list in notes, the repeat warning."""

import asyncio
import re
from pathlib import Path
from typing import Any

from helpers import FakeProvider, call, make_engine, says, shape, tool_text

from rewind.messages import AssistantMessage, ToolMessage, UserMessage, joined_text
from rewind.provider import CompletionRequest
from rewind.tools import rewind as rewind_tool


def results(engine_messages: list[object]) -> list[str]:
    return [tool_text(m) for m in engine_messages if isinstance(m, ToolMessage)]  # type: ignore[arg-type]


def hint_in(request: CompletionRequest) -> str:
    """The [Rewind.] hint a request ends with, or ""."""
    last = request.messages[-1]
    text = joined_text(last.content) if isinstance(last, UserMessage) else ""
    return text if text.startswith("[Rewind.]") else ""


def hints(provider: FakeProvider) -> list[str]:
    """The hint each step got: what the request after it ended with."""
    return [hint_in(r) for r in provider.requests[1:]]


def write_tool(tmp_path: Path) -> None:
    """bin/slugtool: a program the model 'installs' partway through a detour."""
    (tmp_path / "bin").mkdir()
    tool = tmp_path / "bin" / "slugtool"
    tool.write_text("#!/bin/sh\necho checked\n")
    tool.chmod(0o755)


def test_a_failure_alone_gets_no_hint(tmp_path: Path) -> None:
    engine, provider = make_engine(
        tmp_path, [says(call("bash", command="slugtool --check")), says(text="gave up")]
    )
    asyncio.run(engine.run("check it"))
    assert hints(provider) == [""]


def test_detour_hint_when_what_failed_works(tmp_path: Path) -> None:
    write_tool(tmp_path)
    user_id: list[str] = []

    def rewind_to_point() -> AssistantMessage:
        user_id.append(engine.session.view[0].id)
        return says(call("rewind", to=user_id[0], summary="slugtool is at bin/; checked"))

    engine, provider = make_engine(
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
    given = hints(provider)
    assert [bool(h) for h in given] == [False, False, True, False]
    assert given[2].startswith("[Rewind.] That worked after failing earlier")
    assert f'rewind(to="{user_id[0]}"' in given[2]
    assert given[2].endswith("\nLast user instruction: check it")
    # The detour went; the hint stays before the rewind it prompted, which stays as made.
    view = engine.session.view
    assert view[0].id == user_id[0]
    assert shape(engine.session.messages()) == ["U", "U", "A:rewind", "T:rewind", "A"]
    hint = view[1].message
    assert rewind_tool.is_hint(view[1]) and isinstance(hint, UserMessage)
    assert joined_text(hint.content) == given[2]
    note = tool_text(view[3].message)
    assert note.startswith("Rewound:") and "slugtool --check" in note


def test_python_m_and_versions_match_the_program(tmp_path: Path) -> None:
    from rewind.engine import _programs  # pyright: ignore[reportPrivateUsage]

    assert _programs("PYTHONPATH=src /tmp/v/bin/python3.14 -m pytest -q") == {"pytest"}
    assert _programs("cd repo && uv run --with pytest pytest -q") == {"pytest"}
    assert _programs("command -v python3 || true; ls /usr/bin") == {"python"}
    assert _programs("sudo pacman -S python | grep Packages") == {"pacman"}


def test_small_detours_get_no_hint(tmp_path: Path) -> None:
    write_tool(tmp_path)
    engine, provider = make_engine(
        tmp_path,
        [
            says(call("bash", command="slugtool --check")),
            says(call("bash", command="PATH=bin:$PATH slugtool --check")),
            says(text="done"),
        ],
    )
    asyncio.run(engine.run("check it"))
    assert hints(provider) == ["", ""]


def lines(n: int) -> AssistantMessage:
    """A bash step printing n lines of 100 characters (bash clips single long lines)."""
    return says(call("bash", command=f"yes {'x' * 99} | head -n {n}"))


def test_trim_hint_is_for_command_output_not_reads(tmp_path: Path) -> None:
    (tmp_path / "big.txt").write_text("y" * 5000)
    engine, provider = make_engine(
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
    assert ["trim_last" in h for h in hints(provider)] == [False, False, True]
    # Not taken: gone once the model moves on, and the output was never touched.
    assert shape(engine.session.messages()) == [
        "U", "A:read", "T:read", "A:bash", "T:bash", "A:bash", "T:bash", "A",
    ]  # fmt: skip
    assert [getattr(e, "reason", None) for e in engine.session.entries].count("transient") == 1


def test_hints_back_off_and_stop_at_the_cap_until_a_rewind(tmp_path: Path) -> None:
    engine, provider = make_engine(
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
    assert [bool(h) for h in hints(provider)] == [True, False, True, False, False, True]


def test_work_hint_fires_each_time_work_passes_the_threshold(tmp_path: Path) -> None:
    engine, provider = make_engine(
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
    given = hints(provider)
    # ~90 tokens a step: a hint past 150, then (doubled) past 300
    assert ["tokens of work" in h for h in given] == [False, True, False, True]
    user_id = engine.session.view[0].id
    assert f"tokens of work since {user_id}. Consider rewinding when" in given[1]


def test_nudge_replaces_the_work_hint(tmp_path: Path) -> None:
    engine, provider = make_engine(
        tmp_path,
        [says(call("bash", command="echo hi")), says(text="ok")],
        rewind_nudge=True,
    )
    asyncio.run(engine.run("go"))
    (nudge,) = hints(provider)
    assert nudge.startswith("[Rewind.] ") and "of it this turn. Perhaps rewind" in nudge
    assert results(list(engine.session.messages())) == ["hi"]  # the output is left alone


def test_no_hints_without_the_rewind_tool(tmp_path: Path) -> None:
    engine, provider = make_engine(
        tmp_path,
        [says(call("bash", command="false")), says(text="ok")],
        tools=("bash",),
        rewind_nudge=True,
    )
    asyncio.run(engine.run("go"))
    assert hints(provider) == [""]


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
    assert note.startswith("Rewound: removed")
    calls = r"read\(a\.txt\) \[\w{8}\]; bash\(echo ok\) \[\w{8}\]"
    assert re.search(rf"Calls removed \({re.escape(rewind_tool.CALLS_NOTE)}\): {calls}", note)
    assert "bad" not in note


def test_rewinding_the_same_step_repeatedly_warns(tmp_path: Path) -> None:
    replies: list[AssistantMessage] = []
    for _ in range(3):
        replies += [
            says(call("bash", command="make")),
            says(call("rewind", to="drop_last", summary="make failed again")),
        ]
    engine, _ = make_engine(tmp_path, [*replies, says(text="stuck")])
    asyncio.run(engine.run("build"))
    notes = [t for t in results(list(engine.session.messages())) if t.startswith("Rewound:")]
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


def test_a_trim_stays_as_made_after_its_hint(tmp_path: Path) -> None:
    engine, provider = make_engine(
        tmp_path,
        [
            lines(50),
            says(call("rewind", to="trim_last", summary="50 lines of x")),
            says(text="done"),
        ],
        work_hint_tokens=0,
    )
    asyncio.run(engine.run("go"))
    assert hints(provider)[0].startswith("[Rewind.] That output was ~")
    messages = engine.session.messages()
    assert shape(messages) == ["U", "A:bash", "T:bash", "U", "A:rewind", "T:rewind", "A"]
    trimmed = f"[output removed from context, id {engine.session.view[2].id}]"
    assert tool_text(messages[2]) == f"{trimmed} 50 lines of x"
    hint = messages[3]
    assert isinstance(hint, UserMessage) and joined_text(hint.content) == hints(provider)[0]
    note = tool_text(messages[5])
    assert note.startswith("Trimmed: removed ~") and rewind_tool.TRUST_LINE in note


def test_the_work_count_starts_again_after_a_trim(tmp_path: Path) -> None:
    engine, _ = make_engine(
        tmp_path,
        [
            lines(30),  # kept: the model chose to keep it, so it isn't counted again
            lines(50),
            says(call("rewind", to="trim_last", summary="50 lines of x")),
            says(text="done"),
        ],
        trim_hints=False,
        work_hint_tokens=0,
    )
    asyncio.run(engine.run("go"))
    view = engine.session.view
    trim_result = view[-2]
    assert rewind_tool.TRIM_TAG in trim_result.tags
    assert engine._work_start() == len(view) - 1  # pyright: ignore[reportPrivateUsage]


def test_a_trim_puts_the_summary_in_the_first_result_only(tmp_path: Path) -> None:
    thinking = "a" * 1700 + "b" * 1000 + "c" * 300
    trim = AssistantMessage(
        content="",
        reasoning=thinking,
        tool_calls=(call("rewind", to="trim_last", summary="two big outputs"),),
    )
    two = says(
        call("bash", command=f"yes {'x' * 99} | head -n 30"),
        call("bash", command=f"yes {'y' * 99} | head -n 30"),
    )
    engine, _ = make_engine(tmp_path, [two, trim, says(text="done")], trim_hints=False)
    asyncio.run(engine.run("go"))
    messages = engine.session.messages()
    assert shape(messages) == ["U", "A:bash,bash", "T:bash", "T:bash", "A:rewind", "T:rewind", "A"]
    view = engine.session.view
    assert (
        tool_text(messages[2]) == f"[output removed from context, id {view[2].id}] two big outputs"
    )
    assert (
        tool_text(messages[3]) == f"[output removed from context, id {view[3].id}] (summary above)"
    )
    kept = messages[4]
    assert isinstance(kept, AssistantMessage)
    assert kept.reasoning == "a" * 1700 + " ... " + "c" * 300


def test_hints_are_not_the_user(tmp_path: Path) -> None:
    """drop_work and drop_last look past a hint; it never starts a turn or ends work."""
    engine, provider = make_engine(
        tmp_path,
        [
            lines(50),
            says(call("rewind", to="drop_last", summary="printed x")),
            lines(50),
            says(call("rewind", to="drop_work", summary="printed x twice")),
            says(text="done"),
        ],
        work_hint_tokens=0,
    )
    reply = asyncio.run(engine.run("go"))
    assert reply.content == "done"  # neither rewind went past the user's message
    assert all(hints(provider)[i] for i in (0, 2))
    # drop_work: everything after the user's message, the hint before this rewind kept
    assert shape(engine.session.messages()) == ["U", "U", "A:rewind", "T:rewind", "A"]
    assert engine.session.messages()[0] == UserMessage.of("go")


def test_a_kept_rewind_step_keeps_the_start_and_end_of_long_thinking(tmp_path: Path) -> None:
    thinking = "a" * 1700 + "b" * 1000 + "c" * 300
    step = AssistantMessage(
        content="", reasoning=thinking, tool_calls=(call("rewind", to="drop_work", summary="s"),)
    )
    engine, _ = make_engine(
        tmp_path, [lines(50), step, says(text="done")], work_hint_tokens=0, trim_hints=False
    )
    asyncio.run(engine.run("go"))
    kept = engine.session.messages()[1]
    assert isinstance(kept, AssistantMessage)
    assert kept.reasoning == "a" * 1700 + " ... " + "c" * 300
    assert rewind_tool.kept_thinking("short") == "short"


def test_a_long_instruction_is_cut_in_the_middle(tmp_path: Path) -> None:
    engine, provider = make_engine(tmp_path, [lines(50), says(text="done")], work_hint_tokens=0)
    asyncio.run(engine.run("start " + "word " * 100 + "end"))
    line = hints(provider)[0].split("\nLast user instruction: ")[1]
    assert line.startswith("start word") and line.endswith("word end") and " ... " in line
    assert len(line) == 200 + len(" ... ") + 100
