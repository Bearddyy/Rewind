"""Rewinds that end the turn, and the end-of-turn reflection."""

import asyncio
import json
from collections.abc import Coroutine
from pathlib import Path
from typing import Any

from helpers import FakeProvider, Reply, call, make_engine, says, shape, tool_text

from rewind.engine import Engine
from rewind.messages import AssistantMessage, UserMessage, joined_text
from rewind.provider import Completion, CompletionRequest, DeltaListener
from rewind.tools import rewind as rewind_tool
from rewind.tools.rewind import SUMMARY_TAG


def run[T](coro: Coroutine[Any, Any, T]) -> T:
    return asyncio.run(coro)


def first_reply_id(engine: Engine) -> str:
    return engine.session.view[1].id


def kept_call(message: object) -> dict[str, Any]:
    """The arguments of a kept rewind step's call."""
    assert isinstance(message, AssistantMessage)
    (rewind_call,) = message.tool_calls
    assert rewind_call.name == "rewind"
    return json.loads(rewind_call.arguments)


def last_reply(engine: Engine) -> AssistantMessage:
    message = engine.session.view[-1].message
    assert isinstance(message, AssistantMessage)
    return message


# -- the agent's own rewinds ------------------------------------------------------


def test_rewinding_past_the_turn_ends_it_with_the_summary_as_the_reply(tmp_path: Path) -> None:
    """The chat from the bug report: no extra turn re-answering the old request."""

    def rewind_to_linked_list() -> AssistantMessage:
        return says(call("rewind", to=first_reply_id(engine), summary="Dropped the website work."))

    engine, provider = make_engine(
        tmp_path,
        [
            says(text="linked list code"),
            says(call("bash", command="echo website")),
            says(text="here is a file"),
            says(call("rewind_points")),
            rewind_to_linked_list,
            # no more replies: another model call would fail the test
        ],
    )

    async def go() -> AssistantMessage:
        await engine.run("Reverse a linked list")
        await engine.run("Show me a random website file")
        return await engine.run("Rewind back to before any of the website stuff")

    reply = run(go())
    assert shape(engine.session.messages()) == ["U", "A", "A"]
    assert not provider.replies
    final = last_reply(engine)
    assert reply == final
    assert final.content.startswith("Dropped the website work.")
    assert "[Rewind. removed" in final.content and "echo website" in final.content
    assert SUMMARY_TAG in engine.session.view[-1].tags


def test_continuing_rewind_stays_as_the_model_made_it(tmp_path: Path) -> None:
    """Its call (summary included) and its thinking stay; the note doesn't repeat the summary."""

    def rewind_to_first_step() -> AssistantMessage:
        return AssistantMessage(
            content="",
            reasoning="The echo was a check I no longer need.",
            tool_calls=(call("rewind", to=first_reply_id(engine), summary="Checked; fine."),),
        )

    engine, _ = make_engine(
        tmp_path,
        [
            says(call("bash", command="true")),
            says(call("bash", command="echo two")),
            rewind_to_first_step,
            says(text="ok"),
        ],
    )
    run(engine.run("go"))
    messages = engine.session.messages()
    assert shape(messages) == ["U", "A:bash", "T:bash", "A:rewind", "T:rewind", "A"]
    step = messages[3]
    assert isinstance(step, AssistantMessage)
    assert step.reasoning == "The echo was a check I no longer need."
    assert kept_call(step) == {"to": first_reply_id(engine), "summary": "Checked; fine."}
    note = tool_text(messages[4])
    assert note.startswith("Rewound: removed 2 message(s)") and "Checked; fine." not in note


def test_rewind_within_the_turn_continues(tmp_path: Path) -> None:
    engine, _ = make_engine(
        tmp_path,
        [
            says(call("bash", command="true")),
            says(call("rewind", to="drop_work", summary="set up")),
            says(text="continued"),
        ],
    )
    reply = run(engine.run("go"))
    assert reply.content == "continued"


def test_rewind_turn_mid_turn_is_taken_as_a_plain_rewind(tmp_path: Path) -> None:
    engine, _ = make_engine(
        tmp_path,
        [
            says(call("bash", command="true")),
            says(call("rewind_turn", to="drop_work", keep_reply=True, summary="set up")),
            says(text="continued"),
        ],
    )
    reply = run(engine.run("go"))
    assert reply.content == "continued"
    messages = engine.session.messages()
    assert shape(messages) == ["U", "A:rewind", "T:rewind", "A"]
    assert kept_call(messages[1])["summary"] == "set up"
    assert tool_text(messages[2]).startswith("Rewound:")


# -- end-of-turn reflection ---------------------------------------------------------


def reflecting(tmp_path: Path, replies: list[Reply], **options: Any) -> tuple[Engine, FakeProvider]:
    return make_engine(tmp_path, replies, reflect=True, **options)


def turn_then_settle(engine: Engine, text: str = "do the thing") -> list[str]:
    """Run a turn, note the view, let the reflection finish; return the noted ids."""

    async def go() -> list[str]:
        await engine.run(text)
        before = [e.id for e in engine.session.view]
        await engine.settle()
        return before

    return run(go())


def test_reflection_replaces_the_whole_turn_with_the_summary(tmp_path: Path) -> None:
    engine, provider = reflecting(
        tmp_path,
        [
            AssistantMessage(
                content="", reasoning="let me count", tool_calls=(call("bash", command="seq 48"),)
            ),
            AssistantMessage(content="There are 48 lines.", reasoning="it printed 48"),
            says(
                call("rewind_turn", to="drop_work", summary="The answer is 48.", keep_reply=False)
            ),
        ],
    )
    turn_then_settle(engine)
    messages = engine.session.messages()
    assert shape(messages) == ["U", "A"]
    assert last_reply(engine).content.startswith("The answer is 48.")
    assert "seq 48" in last_reply(engine).content  # the code-written note
    question = provider.requests[-1].messages[-1]
    assert isinstance(question, UserMessage)
    assert joined_text(question.content).startswith("[Rewind.] Turn over")


def test_reflection_on_a_turn_without_tools(tmp_path: Path) -> None:
    engine, _ = reflecting(
        tmp_path,
        [
            AssistantMessage(content="48", reasoning="long working " * 40),
            says(
                call("rewind_turn", to="drop_work", summary="The answer is 48.", keep_reply=False)
            ),
        ],
    )
    turn_then_settle(engine, "what is 6 * 8?")
    assert shape(engine.session.messages()) == ["U", "A"]
    assert last_reply(engine).content.startswith("The answer is 48.")


def test_reflection_declined_leaves_the_context_exactly_as_it_was(tmp_path: Path) -> None:
    engine, provider = reflecting(
        tmp_path, [says(call("bash", command="true")), says(text="Done."), says(text="no")]
    )
    before = turn_then_settle(engine)
    assert len(provider.requests) == 3  # the question was asked
    assert [e.id for e in engine.session.view] == before


def test_reflection_may_rewind_into_earlier_turns(tmp_path: Path) -> None:
    def rewind_to_first_answer() -> AssistantMessage:
        return says(
            call(
                "rewind_turn",
                to=first_reply_id(engine),
                summary="Second part: done.",
                keep_reply=False,
            )
        )

    engine, _ = reflecting(
        tmp_path,
        [
            says(text="first answer"),
            says(text="no"),
            says(call("bash", command="true")),
            says(text="second answer"),
            rewind_to_first_answer,
        ],
    )
    turn_then_settle(engine, "one")
    turn_then_settle(engine, "two")
    assert shape(engine.session.messages()) == ["U", "A", "A"]
    assert last_reply(engine).content.startswith("Second part: done.")


def test_small_turns_are_not_reflected_on(tmp_path: Path) -> None:
    engine, provider = reflecting(tmp_path, [says(text="hi")], reflect_min_tokens=600)
    turn_then_settle(engine, "hello")
    assert len(provider.requests) == 1


def test_reasoning_counts_towards_the_threshold_unless_disabled(tmp_path: Path) -> None:
    def thoughtful() -> list[Reply]:
        return [AssistantMessage(content="48", reasoning="x" * 4000), says(text="no")]

    engine, provider = reflecting(tmp_path, thoughtful(), reflect_min_tokens=600)
    turn_then_settle(engine)
    assert len(provider.requests) == 2

    engine, provider = reflecting(
        tmp_path, thoughtful(), reflect_min_tokens=600, reflect_count_reasoning=False
    )
    turn_then_settle(engine)
    assert len(provider.requests) == 1


class SlowReflection(FakeProvider):
    """Takes ``delay`` seconds to answer the reflection question."""

    def __init__(self, replies: list[Reply], delay: float) -> None:
        super().__init__(replies)
        self.delay = delay

    async def complete(
        self, request: CompletionRequest, on_delta: DeltaListener | None = None
    ) -> Completion:
        last = request.messages[-1]
        if isinstance(last, UserMessage) and "Turn over, reply sent" in joined_text(last.content):
            await asyncio.sleep(self.delay)
        return await super().complete(request, on_delta)


def slow_engine(tmp_path: Path, replies: list[Reply], delay: float) -> Engine:
    engine, _ = reflecting(tmp_path, [], reflect_grace=0.3)
    engine.provider = SlowReflection(replies, delay)
    return engine


def test_new_message_waits_briefly_for_reflection(tmp_path: Path) -> None:
    engine = slow_engine(
        tmp_path,
        [
            says(call("bash", command="true")),
            says(text="first done"),
            says(call("rewind_turn", to="drop_work", summary="First: done.", keep_reply=False)),
            says(text="second done"),
        ],
        delay=0.05,
    )

    async def go() -> None:
        await engine.run("first")
        await engine.run("second")  # arrives while the reflection is still thinking
        await engine.cancel_reflection()

    run(go())
    assert shape(engine.session.messages()) == ["U", "A", "U", "A"]
    assert engine.session.messages()[1].model_dump()["content"].startswith("First: done.")


def test_new_message_cancels_a_slow_reflection_and_cleans_up(tmp_path: Path) -> None:
    engine = slow_engine(
        tmp_path,
        [says(call("bash", command="true")), says(text="first done"), says(text="second done")],
        delay=30,
    )

    async def go() -> None:
        await engine.run("first")
        await engine.run("second")
        await engine.cancel_reflection()

    run(go())
    assert shape(engine.session.messages()) == ["U", "A:bash", "T:bash", "A", "U", "A"]
    assert all("reflection" not in e.tags for e in engine.session.view)


def test_reflection_can_keep_the_reply_after_the_summary(tmp_path: Path) -> None:
    engine, _ = reflecting(
        tmp_path,
        [
            says(call("bash", command="seq 48")),
            says(text="There are 48 lines."),
            says(call("rewind_turn", to="drop_work", summary="Counted with seq.", keep_reply=True)),
        ],
    )
    turn_then_settle(engine)
    messages = engine.session.messages()
    assert shape(messages) == ["U", "A:rewind", "T:rewind", "A"]
    assert last_reply(engine).content == "There are 48 lines."
    assert kept_call(messages[1])["summary"] == "Counted with seq."
    assert tool_text(messages[2]).startswith("Rewound:")


def test_reflection_without_keep_reply_gets_one_more_go(tmp_path: Path) -> None:
    engine, provider = reflecting(
        tmp_path,
        [
            says(call("bash", command="true")),
            says(text="Done."),
            says(call("rewind_turn", to="drop_work", summary="Did it.")),
            says(call("rewind_turn", to="drop_work", summary="Did it.", keep_reply=True)),
        ],
    )
    turn_then_settle(engine)
    retry = tool_text(provider.requests[-1].messages[-1])
    assert "keep_reply" in retry and "Call rewind_turn(to, keep_reply, summary)" in retry
    assert shape(engine.session.messages()) == ["U", "A:rewind", "T:rewind", "A"]
    assert last_reply(engine).content == "Done."


def test_reflection_without_a_point_gets_one_more_go(tmp_path: Path) -> None:
    """The music chat: summary and keep_reply, but no to; it meant drop_work."""
    engine, provider = reflecting(
        tmp_path,
        [
            says(call("bash", command="true")),
            says(text="Done."),
            says(call("rewind_turn", keep_reply=True, summary="Did it.")),
            says(call("rewind_turn", to="drop_work", summary="Did it.", keep_reply=True)),
        ],
    )
    turn_then_settle(engine)
    assert "to" in tool_text(provider.requests[-1].messages[-1])
    assert shape(engine.session.messages()) == ["U", "A:rewind", "T:rewind", "A"]


def test_reflection_answered_with_the_mid_turn_tool_gets_one_more_go(tmp_path: Path) -> None:
    engine, provider = reflecting(
        tmp_path,
        [
            says(call("bash", command="true")),
            says(text="Done."),
            says(call("rewind", to="drop_work", summary="Did it.")),
            says(call("rewind_turn", to="drop_work", summary="Did it.", keep_reply=False)),
        ],
    )
    turn_then_settle(engine)
    assert "rewind is for mid-turn" in tool_text(provider.requests[-1].messages[-1])
    assert shape(engine.session.messages()) == ["U", "A"]
    assert last_reply(engine).content.startswith("Did it.")


def test_reflection_with_a_bad_point_gets_one_more_go(tmp_path: Path) -> None:
    engine, provider = reflecting(
        tmp_path,
        [
            says(call("bash", command="true")),
            says(text="Done."),
            says(call("rewind_turn", to="nope", summary="Did it.", keep_reply=True)),
            says(call("rewind_turn", to="drop_work", summary="Did it.", keep_reply=True)),
        ],
    )
    turn_then_settle(engine)
    assert "not a rewind point" in tool_text(provider.requests[-1].messages[-1])
    assert shape(engine.session.messages()) == ["U", "A:rewind", "T:rewind", "A"]


def test_reflection_without_keep_reply_twice_is_declined(tmp_path: Path) -> None:
    engine, _ = reflecting(
        tmp_path,
        [
            says(call("bash", command="true")),
            says(text="Done."),
            says(call("rewind_turn", to="drop_work", summary="Did it.")),
            says(call("rewind_turn", to="drop_work", summary="Did it.")),
        ],
    )
    before = turn_then_settle(engine)
    assert [e.id for e in engine.session.view] == before


def test_the_check_lists_points_for_rewind_turn(tmp_path: Path) -> None:
    engine, provider = reflecting(
        tmp_path, [says(call("bash", command="true")), says(text="Done."), says(text="no")]
    )
    turn_then_settle(engine)
    question = provider.requests[-1].messages[-1]
    assert isinstance(question, UserMessage)
    text = joined_text(question.content)
    assert "rewind_turn(to=ID, keep_reply=..., summary=...) keeps the point" in text
    assert "bash(true)" in text


def test_keep_reply_drops_only_the_thinking_of_a_tool_less_turn(tmp_path: Path) -> None:
    engine, _ = reflecting(
        tmp_path,
        [
            AssistantMessage(content="```\n( o )( o )\n```", reasoning="drafting " * 300),
            says(
                call("rewind_turn", to="drop_work", summary="Drew the art above.", keep_reply=True)
            ),
        ],
    )
    turn_then_settle(engine, "draw something")
    messages = engine.session.messages()
    assert shape(messages) == ["U", "A:rewind", "T:rewind", "A"]
    reply = last_reply(engine)
    assert reply.content == "```\n( o )( o )\n```" and reply.reasoning is None
    assert kept_call(messages[1])["summary"] == "Drew the art above."
    assert tool_text(messages[2]).startswith("Rewound:")


def test_check_that_thinks_past_the_cap_is_cut_off_and_made_to_answer(tmp_path: Path) -> None:
    engine, provider = reflecting(
        tmp_path,
        [
            says(call("bash", command="true")),
            says(text="Done."),
            AssistantMessage(content="", reasoning="hmm " * 400),  # ~400 tokens: over the cap
            says(call("rewind_turn", to="drop_work", summary="Did it.", keep_reply=True)),
        ],
        reflect_thinking_cap=100,
    )
    turn_then_settle(engine)
    forced = provider.requests[-1].messages[-1]
    assert isinstance(forced, AssistantMessage) and forced.content == ""
    assert forced.reasoning and forced.reasoning.startswith("hmm hmm")
    assert forced.reasoning.endswith("or say no.]")
    assert len(forced.reasoning) < 100 * 4 + 200  # cut near the cap, not the whole 1600 chars
    assert shape(engine.session.messages()) == ["U", "A:rewind", "T:rewind", "A"]


def test_check_that_overruns_twice_is_dropped(tmp_path: Path) -> None:
    long = AssistantMessage(content="", reasoning="hmm " * 400)
    engine, provider = reflecting(
        tmp_path,
        [says(call("bash", command="true")), says(text="Done."), long, long],
        reflect_thinking_cap=100,
    )
    before = turn_then_settle(engine)
    assert len(provider.requests) == 4
    assert [e.id for e in engine.session.view] == before


def test_the_cap_does_not_count_the_answer(tmp_path: Path) -> None:
    engine, _ = reflecting(
        tmp_path,
        [
            says(call("bash", command="true")),
            says(text="Done."),
            AssistantMessage(
                content="long answer " * 300,
                reasoning="short",
                tool_calls=(
                    call("rewind_turn", to="drop_work", summary="Did it.", keep_reply=False),
                ),
            ),
        ],
        reflect_thinking_cap=100,
    )
    turn_then_settle(engine)
    assert last_reply(engine).content.startswith("Did it.")


def test_cancelling_settle_does_not_swallow_the_cancel(tmp_path: Path) -> None:
    engine = slow_engine(
        tmp_path, [says(call("bash", command="true")), says(text="done")], delay=30
    )

    async def go() -> bool:
        await engine.run("first")
        try:
            await asyncio.wait_for(engine.settle(), 0.05)
        except TimeoutError:
            return True
        finally:
            await engine.cancel_reflection()
        return False

    assert run(go())


# -- rewinds not worth making -------------------------------------------------------


def test_a_check_rewind_freeing_too_little_is_as_if_never_asked(
    tmp_path: Path, monkeypatch: Any
) -> None:
    monkeypatch.setattr(rewind_tool, "MIN_SAVING", 100)
    engine, provider = reflecting(
        tmp_path,
        [
            says(call("bash", command="true")),
            says(text="Done."),
            says(call("rewind_turn", to="drop_work", summary="Ran true.", keep_reply=True)),
        ],
    )
    before = turn_then_settle(engine)
    assert len(provider.requests) == 3  # the question was asked
    assert [e.id for e in engine.session.view] == before
    assert any(getattr(e, "reason", "") == "reflect-skipped" for e in engine.session.entries)
