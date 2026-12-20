"""The user-facing timeline: the context with what rewinds removed folded in place."""

import asyncio
from pathlib import Path

from helpers import call, make_engine, says

from rewind.engine import Engine
from rewind.history import Fold, Timeline
from rewind.messages import AssistantMessage
from rewind.session import MessageEntry, Session


def top_entries(timeline: Timeline) -> list[str]:
    return [i.id for i in timeline.items if isinstance(i, MessageEntry)]


def check_matches_view(engine: Engine) -> Timeline:
    timeline = Timeline.of(engine.session)
    assert top_entries(timeline) == [e.id for e in engine.session.view]
    return timeline


def settle(engine: Engine, *texts: str) -> None:
    async def go() -> None:
        for text in texts:
            await engine.run(text)
            await engine.settle()

    asyncio.run(go())


def test_end_of_turn_rewind_folds_the_turn_and_the_engine_exchange(tmp_path: Path) -> None:
    engine, _ = make_engine(
        tmp_path,
        [
            says(call("bash", command="seq 48")),
            says(text="There are 48."),
            says(
                call("rewind_turn", to="drop_work", summary="The answer is 48.", keep_reply=False)
            ),
        ],
        reflect=True,
    )
    settle(engine, "count")
    timeline = check_matches_view(engine)
    fold = timeline.items[1]
    assert isinstance(fold, Fold) and fold.reason == "rewind:reflect"
    assert fold.messages == 3  # bash step, its result, the reply
    tags = [e.tags for e in fold.entries()]
    assert sum("reflection" in t for t in tags) == 2  # the question and the answer
    assert fold.saved == timeline.saved and fold.saved > 0


def test_declined_reflection_leaves_no_trace(tmp_path: Path) -> None:
    engine, _ = make_engine(
        tmp_path,
        [says(call("bash", command="true")), says(text="Done."), says(text="no")],
        reflect=True,
    )
    settle(engine, "x")
    timeline = check_matches_view(engine)
    assert not timeline.folds() and timeline.saved == 0


def test_failed_call_fold_holds_only_the_failure(tmp_path: Path) -> None:
    engine, _ = make_engine(
        tmp_path,
        [
            says(call("bash", cmd="oops")),  # wrong argument name
            says(call("bash", command="echo ok")),
            says(text="done"),
        ],
    )
    settle(engine, "go")
    timeline = check_matches_view(engine)
    (fold,) = timeline.folds()
    assert fold.reason == "failed-call"
    calls = [
        c.arguments
        for e in fold.entries()
        if isinstance(e.message, AssistantMessage)
        for c in e.message.tool_calls
    ]
    assert calls == ['{"cmd": "oops"}']


def test_a_later_rewind_swallows_an_earlier_fold(tmp_path: Path) -> None:
    engine, _ = make_engine(
        tmp_path,
        [
            says(call("bash", command="echo one")),
            says(call("rewind", to="drop_last", summary="one ran")),
            says(call("bash", command="echo two")),
            says(call("rewind", to="drop_work", summary="Both ran.")),
            says(text="done"),
        ],
    )
    settle(engine, "go")
    timeline = check_matches_view(engine)
    (outer,) = timeline.folds()
    assert any(isinstance(i, Fold) for i in outer.items)


def test_trimmed_output_keeps_the_original_in_the_fold(tmp_path: Path) -> None:
    engine, _ = make_engine(
        tmp_path,
        [
            says(call("bash", command="seq 1 300")),
            says(call("rewind", to="trim_last", summary="succeeded"), call("bash", command="true")),
            says(text="ok"),
        ],
    )
    settle(engine, "count")
    timeline = check_matches_view(engine)
    (fold,) = timeline.folds()
    assert any("299" in str(e.message.model_dump()) for e in fold.entries())


def test_timeline_survives_reload(tmp_path: Path) -> None:
    engine, _ = make_engine(
        tmp_path,
        [
            says(call("bash", command="true")),
            says(call("rewind", to="drop_work", summary="Done.")),
            says(text="done"),
        ],
    )
    path = tmp_path / "s.jsonl"
    engine.session = Session(path)
    settle(engine, "go")
    assert Timeline.of(Session.load(path)).to_json() == Timeline.of(engine.session).to_json()
