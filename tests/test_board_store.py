from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from rewind.board.models import Actor, BoardError
from rewind.board.store import MAX_REVIEWS, Store

HUMAN = Actor(role="human")
WORKER = Actor(role="worker", seat="seat-1")


class Clock:
    def __init__(self) -> None:
        self.now = datetime(2026, 12, 26, 12, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def store(clock: Clock) -> Store:
    return Store(":memory:", clock=clock)


def queued(store: Store, title: str, **fields: object) -> str:
    return store.create(HUMAN, title=title, status="queued", **fields).id  # type: ignore[arg-type]


def test_new_tasks_are_proposed_until_approved(store: Store) -> None:
    task = store.create(HUMAN, title="Add login")
    assert task.status == "proposed"
    assert store.claim_next("seat-1", ["worker"]) is None
    assert store.approve(HUMAN, task.id, priority=5).status == "queued"
    claimed = store.claim_next("seat-1", ["worker"])
    assert claimed is not None
    assert (claimed.id, claimed.status, claimed.seat) == (task.id, "active", "seat-1")


def test_claim_goes_by_priority_then_age_and_role(store: Store) -> None:
    low = queued(store, "low", priority=50)
    first = queued(store, "first", priority=10)
    second = queued(store, "second", priority=10)
    think = queued(store, "think", priority=1, role="thinker")
    assert store.claim_next("s", ["worker"]).id == first  # type: ignore[union-attr]
    assert store.claim_next("s", ["worker"]).id == second  # type: ignore[union-attr]
    assert store.claim_next("s", ["worker"]).id == low  # type: ignore[union-attr]
    assert store.claim_next("s", ["worker"]) is None
    assert store.claim_next("s", ["thinker"]).id == think  # type: ignore[union-attr]


def test_a_blocked_task_waits_and_is_released_when_its_blocker_finishes(store: Store) -> None:
    driver = queued(store, "driver")
    feature = queued(store, "feature", blocked_by=[driver])
    assert store.get(feature).status == "blocked"
    assert store.claim_next("s", ["worker"]).id == driver  # type: ignore[union-attr]
    store.complete(WORKER, driver, "done")
    assert store.get(feature).status == "queued"
    assert store.claim_next("s", ["worker"]).id == feature  # type: ignore[union-attr]


def test_closing_a_blocker_releases_dependents(store: Store) -> None:
    blocker = queued(store, "blocker")
    waiting = queued(store, "waiting", blocked_by=[blocker])
    store.close(HUMAN, blocker, "not needed")
    assert store.get(waiting).status == "queued"


def test_blocker_loops_are_refused(store: Store) -> None:
    a, b = queued(store, "a"), queued(store, "b")
    store.block(HUMAN, b, [a])
    with pytest.raises(BoardError, match="can't block"):
        store.block(HUMAN, a, [b])
    with pytest.raises(BoardError, match="can't block"):
        store.block(HUMAN, a, [a])


def test_a_worker_can_block_its_own_task_and_free_the_seat(store: Store) -> None:
    mine = queued(store, "mine")
    store.claim_next("seat-1", ["worker"])
    need = store.create(WORKER, title="Driver support").id
    store.approve(HUMAN, need)
    store.block(WORKER, mine, [need], reason="needs the driver")
    store.save_resume(mine, session_path="/s/mine.jsonl", summary="Parsed input; need the driver.")
    task = store.get(mine)
    assert (task.status, task.seat) == ("blocked", "")
    assert task.resume_summary.startswith("Parsed input")
    assert store.claim_next("seat-1", ["worker"]).id == need  # type: ignore[union-attr]
    store.complete(WORKER, need, "done")
    resumed = store.claim_next("seat-1", ["worker"])
    assert resumed is not None and resumed.id == mine
    assert resumed.session_path == "/s/mine.jsonl"


def test_split_makes_a_group_that_completes_with_its_parts(store: Store) -> None:
    big = store.create(HUMAN, title="Big").id
    parts = store.split(
        Actor(role="thinker"),
        big,
        [{"title": "one", "description": "x"}, {"title": "two", "description": "y", "after": [0]}],
    )
    assert [p.status for p in parts] == ["queued", "blocked"]
    group = store.get(big)
    assert (group.kind, group.status) == ("group", "blocked")
    assert store.claim_next("s", ["worker"]).id == parts[0].id  # type: ignore[union-attr]
    store.complete(WORKER, parts[0].id, "ok")
    assert store.claim_next("s", ["worker"]).id == parts[1].id  # type: ignore[union-attr]
    store.complete(WORKER, parts[1].id, "ok")
    assert store.get(big).status == "complete"


def test_failures_back_off_instead_of_looping(store: Store, clock: Clock) -> None:
    """The earlier board re-claimed a failing task every two seconds, forever."""
    task = queued(store, "flaky")
    for expected in (1, 2):
        assert store.claim_next("s", ["worker"]) is not None
        store.record_failure(WORKER, task, "boom", max_failures=3)
        assert store.get(task).failures == expected
        assert store.claim_next("s", ["worker"]) is None  # backing off
        clock.advance(600)


def test_past_the_failure_cap_the_orchestrator_is_asked(store: Store, clock: Clock) -> None:
    task = queued(store, "flaky")
    for _ in range(3):
        assert store.claim_next("s", ["worker"]) is not None
        store.record_failure(WORKER, task, "branch already exists", max_failures=3)
        clock.advance(600)
    assert store.claim_next("s", ["worker"]) is None
    assert store.get(task).status == "blocked"
    helper = store.claim_next("orch", ["orchestrator"])
    assert helper is not None and helper.kind == "escalation" and helper.target_id == task
    assert "branch already exists" in helper.description
    store.complete(Actor(role="orchestrator"), helper.id, "fixed the branch")
    again = store.get(task)
    assert (again.status, again.failures) == ("queued", 0)


def test_an_escalation_nobody_can_resolve_goes_to_the_human(store: Store) -> None:
    task = queued(store, "stuck")
    store.claim_next("s", ["worker"])
    store.escalate(WORKER, task, "unclear")
    helper = store.claim_next("orch", ["orchestrator"])
    assert helper is not None
    store.escalate(Actor(role="orchestrator"), helper.id, "can't tell either")
    (question,) = store.questions()
    assert question.task_id == helper.id
    assert store.get(helper.id).status == "blocked"
    store.answer(HUMAN, question.id, "use sqlite")
    assert store.get(helper.id).status == "queued"
    assert "use sqlite" in store.get(helper.id).notes
    assert store.questions() == []


def test_escalating_twice_makes_one_escalation(store: Store) -> None:
    task = queued(store, "stuck")
    store.escalate(WORKER, task, "one")
    store.escalate(WORKER, task, "two")
    assert len(store.list(kind="escalation")) == 1


def test_recover_requeues_tasks_whose_seat_is_gone(store: Store) -> None:
    a, b = queued(store, "a"), queued(store, "b")
    store.claim_next("seat-1", ["worker"])
    store.claim_next("seat-2", ["worker"])
    recovered = store.recover(Actor(role="scheduler"), live_seats=["seat-2"])
    assert [t.id for t in recovered] == [a]
    assert store.get(a).status == "queued" and store.get(b).status == "active"


def test_proposals_get_one_review_and_then_escalate(store: Store) -> None:
    proposal = store.create(WORKER, title="Fix typo in README").id
    (review,) = store.ensure_reviews()
    assert (review.kind, review.role, review.target_id) == ("review", "thinker", proposal)
    assert store.ensure_reviews() == []  # one is open already
    for _ in range(MAX_REVIEWS - 1):
        store.complete(Actor(role="thinker"), review.id, "")
        (review,) = store.ensure_reviews()
    store.complete(Actor(role="thinker"), review.id, "")
    assert store.ensure_reviews() == []
    assert store.get(proposal).status == "blocked"
    assert len(store.list(kind="escalation")) == 1


def test_events_record_who_did_what(store: Store) -> None:
    task = queued(store, "a")
    store.note(WORKER, task, "saw something odd")
    actions = [e.action for e in store.events(task)]
    assert actions == ["created", "noted"] or actions[:2] == ["created", "noted"]
    assert "worker:seat-1" in {e.actor for e in store.events(task)}


def test_terminal_tasks_cannot_be_edited_or_moved(store: Store) -> None:
    task = queued(store, "a")
    store.close(HUMAN, task, "nope")
    with pytest.raises(BoardError):
        store.update(HUMAN, task, title="b")
    with pytest.raises(BoardError):
        store.transition(HUMAN, task, "queued")
    assert store.force(HUMAN, task, "queued", why="reopened by hand").status == "queued"
