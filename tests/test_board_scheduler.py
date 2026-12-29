from __future__ import annotations

import asyncio
from pathlib import Path

from board_helpers import HANG, Script, board, finish
from helpers import call, says

from rewind.board.models import Actor

HUMAN = Actor(role="human")


def run(scheduler_run: object) -> object:
    return asyncio.run(asyncio.wait_for(scheduler_run, 20))  # type: ignore[arg-type]


def test_a_brief_becomes_reviewed_work_that_gets_done(tmp_path: Path) -> None:
    script = Script(
        orchestrator=[
            says(
                call("board_create", title="Parser", description="Write the parser."),
                call("board_create", title="CLI", description="Write the CLI."),
            ),
            *finish("planned"),
        ],
        thinker=[
            says(call("board_queue", id="T-0002", priority=10)),
            says(call("board_done", summary="queued")),
            says(text="ok"),
            says(call("board_queue", id="T-0003", priority=20)),
            says(call("board_done", summary="queued")),
            says(text="ok"),
        ],
        worker=[*finish("parser done"), *finish("cli done")],
    )
    scheduler, store = board(tmp_path, script)
    scheduler.brief("Build a small tool.")
    result = run(scheduler.run())
    assert result.counts == {"complete": 5}  # type: ignore[attr-defined]
    assert store.get("T-0002").summary == "parser done"
    assert store.get("T-0003").summary == "cli done"
    assert [store.get(t).role for t in ("T-0001", "T-0004", "T-0002")] == [
        "orchestrator",
        "thinker",
        "worker",
    ]
    assert script.left("worker") == 0


def test_roles_are_given_only_their_own_tools(tmp_path: Path) -> None:
    script = Script(thinker=finish(), worker=finish())
    scheduler, store = board(tmp_path, script)
    store.create(HUMAN, title="review me", role="thinker", status="queued")
    store.create(HUMAN, title="do me", status="queued")
    run(scheduler.run())
    seen = {p.role: {t.name for t in p.requests[0].tools} for p in script.providers}
    assert "edit" not in seen["thinker"] and "board_queue" in seen["thinker"]
    assert "edit" in seen["worker"] and "board_queue" not in seen["worker"]


def test_a_blocked_worker_hands_over_its_seat_and_resumes_with_where_it_was(
    tmp_path: Path,
) -> None:
    script = Script(
        worker=[
            says(call("board_create", title="Driver", description="Add the driver.", queue=True)),
            says(call("board_block", on=["T-0002"], where_i_am="Parsing done; need the driver.")),
            says(text="stopping"),
            *finish("driver added"),  # T-0002 runs on the one seat
            *finish("finished the feature"),  # T-0001 resumes
        ],
    )
    scheduler, store = board(tmp_path, script)
    store.create(HUMAN, title="Feature", status="queued")
    result = run(scheduler.run())
    assert result.counts == {"complete": 2}  # type: ignore[attr-defined]
    assert store.get("T-0001").summary == "finished the feature"
    resumed = script.providers[-1].requests[0]
    brief = " ".join(str(m.content) for m in resumed.messages if m.role == "user")  # type: ignore[attr-defined]
    assert "Parsing done; need the driver." in brief
    assert "driver added" in brief  # what it was waiting for, and how it went


def test_a_run_that_takes_too_long_is_escalated_to_the_orchestrator(tmp_path: Path) -> None:
    script = Script(
        worker=[HANG],
        orchestrator=[
            says(call("board_close", id="T-0001", reason="too big; replan")),
            *finish("closed it"),
        ],
    )
    scheduler, store = board(tmp_path, script, config={"roles": {"worker": {"timeout": 0.3}}})
    store.create(HUMAN, title="Huge", status="queued")
    result = run(scheduler.run())
    assert store.get("T-0001").status == "closed"
    helper = store.list(kind="escalation")[0]
    assert helper.status == "complete" and "took too long" in helper.description
    assert result.counts == {"closed": 1, "complete": 1}  # type: ignore[attr-defined]


def test_a_stalled_run_is_escalated_too(tmp_path: Path) -> None:
    script = Script(
        worker=[HANG],
        orchestrator=[says(call("board_close", id="T-0001", reason="hangs")), *finish("closed")],
    )
    scheduler, store = board(tmp_path, script, config={"board": {"stall_timeout": 0.3}})
    store.create(HUMAN, title="Hangs", status="queued")
    run(scheduler.run())
    assert "stalled" in store.list(kind="escalation")[0].description
    assert store.get("T-0001").status == "closed"


def test_an_agent_that_never_finishes_is_nudged_then_failed_not_looped(tmp_path: Path) -> None:
    chatter = [says(text="working on it")] * 3
    script = Script(
        worker=chatter,
        orchestrator=[says(call("board_close", id="T-0001", reason="unclear")), *finish("closed")],
    )
    scheduler, store = board(tmp_path, script, config={"board": {"nudges": 2, "max_failures": 1}})
    store.create(HUMAN, title="Vague", status="queued")
    run(scheduler.run())
    assert script.left("worker") == 0  # nudged twice, then failed
    (helper,) = store.list(kind="escalation")
    assert "kept ending without finishing" in helper.description


def test_a_crashing_run_backs_off_and_escalates_after_the_cap(tmp_path: Path) -> None:
    script = Script(  # the worker's model has nothing scripted: every run crashes
        worker=[],
        orchestrator=[says(call("board_close", id="T-0001", reason="crashes")), *finish("closed")],
    )
    scheduler, store = board(tmp_path, script, config={"board": {"max_failures": 2, "poll": 0.01}})
    store.create(HUMAN, title="Crashy", status="queued")
    # Backoff is seconds; fast-forward the store's clock instead of sleeping.
    from datetime import timedelta

    real = store.clock
    store.clock = lambda: real() + timedelta(minutes=30 * len(store.events("T-0001", limit=500)))
    result = run(scheduler.run())
    assert store.get("T-0001").status == "closed"
    assert len(store.list(kind="escalation")) == 1  # two failures, then one escalation, no loop
    assert result.counts == {"closed": 1, "complete": 1}  # type: ignore[attr-defined]


def test_a_design_review_drains_the_board_then_the_orchestrator_decides(tmp_path: Path) -> None:
    script = Script(
        worker=[
            says(call("board_elevate", reason="Should this be async?")),
            says(text="stopping"),
            *finish("did it async"),
        ],
        orchestrator=[
            says(call("board_answer", question_id=1, answer="Yes, async throughout.")),
            *finish("decided"),
        ],
    )
    scheduler, store = board(tmp_path, script)
    store.create(HUMAN, title="Feature", status="queued")
    result = run(scheduler.run())
    assert result.counts == {"complete": 2}  # type: ignore[attr-defined]
    assert "Yes, async throughout." in store.get("T-0001").notes
    assert list((tmp_path / ".rewind" / "snapshots").glob("design-review-*.json"))
    assert store.questions() == []


def test_seats_work_in_parallel_up_to_a_roles_limit(tmp_path: Path) -> None:
    script = Script(worker=[*finish("a"), *finish("b"), *finish("c")])
    scheduler, store = board(
        tmp_path, script, seats=3, config={"roles": {"worker": {"max_seats": 1}}}
    )
    for name in "abc":
        store.create(HUMAN, title=name, status="queued")
    peak = 0

    def watch(_: object) -> None:
        nonlocal peak
        peak = max(peak, len(scheduler.seats))

    scheduler.subscribe(watch)
    run(scheduler.run())
    assert peak == 1 and store.counts() == {"complete": 3}
