"""read_tool_output: earlier results again, in full (clipped, trimmed or rewound)."""

import asyncio
import json
import re
from pathlib import Path

import pytest
from helpers import call, make_engine, says, tool_text

from rewind.engine import Engine
from rewind.messages import AssistantMessage, ToolMessage
from rewind.tools import rewind as rewind_tool

TOOLS = ("bash", "read", "rewind", "read_tool_output")
SEQ = says(call("bash", command="seq 1 300 | sed 's/^/line /'"))  # 300 lines: clipped


def last_result(engine: Engine) -> str:
    message = engine.session.view[-2].message  # the final reply follows it
    assert isinstance(message, ToolMessage) and message.name == "read_tool_output"
    return tool_text(message)


def reading(engine_box: list[Engine], index: int = 2, **arguments: object):
    """A reply that reads back the result at view ``index`` (known only once it exists)."""

    def reply() -> AssistantMessage:
        result_id = engine_box[0].session.view[index].id
        return says(call("read_tool_output", json.dumps({"id": result_id, **arguments})))

    return reply


def test_a_clipped_output_names_its_id_and_reads_back_in_pages(tmp_path: Path) -> None:
    box: list[Engine] = []
    engine, _ = make_engine(
        tmp_path,
        [SEQ, reading(box), reading(box, start_line=201), says(text="done")],
        tools=TOOLS,
        trim_hints=False,
    )
    box.append(engine)
    asyncio.run(engine.run("go"))
    view = engine.session.view
    clipped = tool_text(view[2].message)
    assert f'read_tool_output("{view[2].id}") reads all of it' in clipped
    first, rest = tool_text(view[4].message), tool_text(view[6].message)
    assert first.startswith("line 1\nline 2\n") and "line 200\n" in first
    assert first.endswith("[lines 1-200 of 300; start_line=201 for more]")
    assert rest.startswith("line 201\n") and rest.endswith("line 300\n[lines 201-300 of 300]")


def test_search_shows_numbered_matches_with_context(tmp_path: Path) -> None:
    box: list[Engine] = []
    engine, _ = make_engine(
        tmp_path,
        [SEQ, reading(box, pattern="^line (150|160)$", context=2), says(text="done")],
        tools=TOOLS,
        trim_hints=False,
    )
    box.append(engine)
    asyncio.run(engine.run("go"))
    found = last_result(engine)
    assert found.split("\n") == [
        *(f"{n}: line {n}" for n in range(148, 153)),
        "--",
        *(f"{n}: line {n}" for n in range(158, 163)),
        "[2 matching lines of 300]",
    ]


def test_a_trimmed_output_comes_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    box: list[Engine] = []
    engine, _ = make_engine(
        tmp_path,
        [
            says(call("bash", command="echo the secret is 42")),
            says(call("rewind", to="trim_last", summary="printed a secret")),
            reading(box),
            says(text="done"),
        ],
        tools=TOOLS,
        trim_hints=False,
        work_hint_tokens=0,
    )
    box.append(engine)
    monkeypatch.setattr(rewind_tool, "MIN_SAVING", -1000)  # a tiny output: trim it anyway
    asyncio.run(engine.run("go"))
    trimmed = tool_text(engine.session.view[2].message)
    assert (
        trimmed == f"[output removed from context, id {engine.session.view[2].id}] printed a secret"
    )
    assert last_result(engine).strip() == "the secret is 42"


def test_a_rewound_output_comes_back_by_the_id_in_the_note(tmp_path: Path) -> None:
    def from_note() -> AssistantMessage:
        note = tool_text(box[0].session.view[-1].message)
        (result_id,) = re.findall(r"bash\(echo kept in the log\) \[(\w{8})\]", note)
        return says(call("read_tool_output", id=result_id))

    box: list[Engine] = []
    engine, _ = make_engine(
        tmp_path,
        [
            says(call("bash", command="echo kept in the log")),
            says(call("rewind", to="drop_work", summary="Echoed something.")),
            from_note,
            says(text="done"),
        ],
        tools=TOOLS,
        trim_hints=False,
        work_hint_tokens=0,
    )
    box.append(engine)
    asyncio.run(engine.run("go"))
    assert last_result(engine).strip() == "kept in the log"


def test_bad_ids_say_what_to_use(tmp_path: Path) -> None:
    box: list[Engine] = []
    engine, _ = make_engine(
        tmp_path,
        [
            says(call("bash", command="echo hi")),
            reading(box, index=1),  # the step, not its result
            says(call("read_tool_output", id="nope1234")),
            says(text="done"),
        ],
        tools=TOOLS,
        trim_hints=False,
        work_hint_tokens=0,
        collapse_failed_calls=False,
    )
    box.append(engine)
    asyncio.run(engine.run("go"))
    view = engine.session.view
    step_error = tool_text(view[4].message)
    assert step_error == f"{view[1].id} is a step, not a result; its results: {view[2].id}."
    assert "No tool result with id 'nope1234'" in last_result(engine)
