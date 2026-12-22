"""The user-facing timeline: the context with what rewinds removed folded in place."""

import asyncio
from pathlib import Path

from helpers import call, make_engine, says

from rewind.engine import Engine
from rewind.history import Fold, Timeline
from rewind.messages import AssistantMessage, UserMessage, new_id
from rewind.session import CutEntry, MessageEntry, Session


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


def _reply(prompt: int | None, text: str = "") -> MessageEntry:
    from rewind.session import Usage

    usage = Usage(prompt_tokens=prompt) if prompt else None
    return MessageEntry(id=new_id(), message=AssistantMessage(content=text), usage=usage)


def _output(chars: int) -> MessageEntry:
    from rewind.messages import TextPart, ToolMessage

    text = (TextPart(text="x" * chars),)
    return MessageEntry(
        id=new_id(), message=ToolMessage(tool_call_id="c", name="bash", content=text)
    )


def test_token_ratio_learns_real_tokens_per_estimated_one() -> None:
    from rewind.session import TokenRatio

    tokens = TokenRatio()
    assert tokens(1000) == 1000  # nothing learned yet
    tokens.feed(_reply(5000))
    tokens.feed(_output(4000))  # ~1000 estimated
    tokens.feed(_reply(7000))  # the prompt grew 2000: twice the estimate
    assert tokens.ratio == 2.0 and tokens(1000) == 2000
    # growth across a cut says nothing: the next prompt isn't the last one grown
    tokens.feed(CutEntry(id=new_id(), cut_from="x", replacement=(), reason="trim"))
    tokens.feed(_output(4000))
    tokens.feed(_reply(20000))
    assert tokens.ratio == 2.0
    # nor does a small step (too noisy)
    tokens.feed(_output(40))
    tokens.feed(_reply(20900))
    assert tokens.ratio == 2.0


def test_unsent_counts_what_each_later_request_left_out() -> None:
    timeline = Timeline()
    first, output = _reply(5000), _output(8000)  # ~2000 estimated
    timeline.apply(MessageEntry(id="u", message=UserMessage.of("go")))
    timeline.apply(first)
    timeline.apply(output)
    timeline.apply(CutEntry(id=new_id(), cut_from=output.id, replacement=(), reason="trim"))
    assert timeline.saved == 2000 and timeline.unsent == 0
    for prompt in (5100, 5200, 5300):  # three requests since, each 2000 smaller
        timeline.apply(_reply(prompt))
    assert timeline.unsent == 6000


def test_hosted_and_local_endpoints() -> None:
    from rewind.config import is_local
    from rewind.provider import _context_length  # pyright: ignore[reportPrivateUsage]

    assert is_local("http://localhost:8080/v1") and is_local("http://100.99.1.2:8765")
    assert is_local("http://gpubox:8080") and is_local("http://box.tail9.ts.net")
    assert not is_local("https://api.openai.com/v1") and not is_local("http://100.128.0.1")
    assert _context_length({"meta": {"llamaswap": {}, "n_ctx": 131072}}) == 131072
    assert _context_length({"context_length": 8192}) == 8192
    assert _context_length({"meta": {"n_ctx_train": 1000000}}) is None
