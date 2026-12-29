"""The seat loop: give free seats the best waiting tasks, watch them, and escalate what goes wrong.

Everything that goes wrong ends the same way: the task is escalated to the orchestrator, and
only an orchestrator that can't resolve it asks the human. A run that times out or stalls is
escalated at once (it is probably too big); one that crashes is retried with a back-off first.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from rewind.board import pool, prompts
from rewind.board.config import BoardConfig
from rewind.board.models import Actor, BoardError, Role, Task
from rewind.board.runtime import AgentRuntime, AgentSession, RunRequest
from rewind.board.store import Store
from rewind.board.tools import BoardHandle
from rewind.board.workspace import DirectWorkspace, Workspace
from rewind.config import Settings
from rewind.engine import EngineEvent

type Mode = Literal["normal", "draining", "review"]
"""normal: seats take tasks. draining: a design review was asked for; running tasks finish.
review: nothing else runs while the orchestrator (or the human) decides."""

SCHEDULER = Actor(role="scheduler")
DESIGN_REVIEW_TITLE = "Design review"


def _entry_of(seat: str) -> str:
    """The pool entry a seat belongs to: ``m2-3`` -> ``m2`` (generic ``seat-N`` seats share one)."""
    return seat.rsplit("-", 1)[0]


@dataclass(frozen=True)
class SeatStarted:
    seat: str
    task: Task


@dataclass(frozen=True)
class SeatEnded:
    seat: str
    task_id: str
    outcome: str
    """complete, blocked, escalated, failed, timed_out, stalled, stopped"""


@dataclass(frozen=True)
class ModeChanged:
    mode: Mode


@dataclass(frozen=True)
class SeatActivity:
    seat: str
    task_id: str
    event: EngineEvent


type SchedulerEvent = SeatStarted | SeatEnded | ModeChanged | SeatActivity


@dataclass
class Result:
    """Where the board stood when ``run`` returned."""

    counts: dict[str, int]
    waiting_for_human: bool
    stopped: bool = False


@dataclass
class _Seat:
    name: str
    task: Task
    runner: asyncio.Task[None]
    selector: str = ""
    """The model this seat's run uses (``main:…`` / ``profile:…``); empty is the role's default."""
    started: float = field(default_factory=time.monotonic)


class Scheduler:
    def __init__(
        self,
        store: Store,
        config: BoardConfig,
        settings: Settings,
        runtime: AgentRuntime,
        *,
        project: Path,
        workspace: Workspace | None = None,
        state_dir: Path | None = None,
    ) -> None:
        self.store = store
        self.config = config
        self.settings = settings
        self.runtime = runtime
        self.project = project
        self.workspace: Workspace = workspace or DirectWorkspace(project)
        self.state_dir = state_dir or project / ".rewind"
        self.mode: Mode = "normal"
        self.seats: dict[str, _Seat] = {}
        self._listeners: list[Callable[[SchedulerEvent], None]] = []
        self._stop = asyncio.Event()
        self._claims = 0
        self._last_used: dict[str, int] = {}

    def subscribe(self, listener: Callable[[SchedulerEvent], None]) -> None:
        self._listeners.append(listener)

    def _emit(self, event: SchedulerEvent) -> None:
        for listener in self._listeners:
            listener(event)

    # -- giving the board work ---------------------------------------------------------------

    def brief(self, text: str) -> Task:
        """A brief for the orchestrator to plan: the quiet way in (no chat)."""
        return self.store.create(
            Actor(role="human"),
            title="Plan the project",
            description=text.strip(),
            role="orchestrator",
            priority=0,
            status="queued",
        )

    # -- the loop ----------------------------------------------------------------------------

    def stop(self) -> None:
        self._stop.set()

    async def run(self, *, until_idle: bool = True) -> Result:
        """Run seats until the board is finished (or ``stop``). ``until_idle=False`` runs on,
        waiting for new tasks (a chat orchestrator keeps adding them)."""
        self.store.recover(SCHEDULER)
        await self.workspace.start(self.store)
        try:
            while not self._stop.is_set():
                self.tick()
                if until_idle and self._idle():
                    break
                await asyncio.sleep(self.config.board.poll)
        finally:
            await self._shutdown()
        counts = self.store.counts()
        return Result(
            counts=counts,
            waiting_for_human=bool(self.store.questions()),
            stopped=self._stop.is_set(),
        )

    def tick(self) -> None:
        """One pass: reap finished seats, plan reviews, set the mode, fill free seats."""
        for name, seat in list(self.seats.items()):
            if seat.runner.done():
                del self.seats[name]
        self.store.ensure_reviews()
        self._set_mode()
        roles = self._claimable_roles()
        free = [(name, model) for name, model in self._slots() if name not in self.seats]
        busy = Counter(_entry_of(name) for name in self.seats)
        while free and roles:
            # Spread the work: the next task goes to the pool entry with the fewest seats busy
            # (the one that has waited longest when level), so two endpoints share it instead of
            # the first row taking everything while it has a seat free.
            free.sort(
                key=lambda s: (busy[_entry_of(s[0])], self._last_used.get(_entry_of(s[0]), 0))
            )
            name, seat_model = free.pop(0)
            task = self.store.claim_next(name, self._roles_with_room(roles))
            if task is None:
                break  # nothing waiting that any seat may take
            selector = self._selector_for(task, seat_model)
            runner = asyncio.create_task(
                self._run_seat(name, task, selector), name=f"{name}:{task.id}"
            )
            self.seats[name] = _Seat(name, task, runner, selector)
            entry = _entry_of(name)
            busy[entry] += 1
            self._claims += 1
            self._last_used[entry] = self._claims
            self._emit(SeatStarted(name, task))

    def _slots(self) -> list[tuple[str, str]]:
        """The seats to fill, as ``(name, the model that seat's workers use)``.

        The worker pool (read every pass, so edits apply to the next task a seat takes) decides
        them. With no pool they are ``[board] seats`` generic seats on each role's own model. A
        seat that is busy when its entry shrinks or goes finishes its task and isn't refilled.
        """
        entries = pool.load(self.store.get_meta(pool.META_KEY))
        if entries:
            return pool.slots(entries)
        return [(f"seat-{n}", "") for n in range(1, self.config.board.seats + 1)]

    def _selector_for(self, task: Task, seat_model: str) -> str:
        """Which model runs this task: its own pick (if someone pinned one), else the
        orchestrator's setting for orchestrator tasks, else whatever the seat that took it runs.

        With a worker pool, a task goes to the first free seat and runs on that seat's model, even
        if its role names a model of its own in ``board.toml``: the pool is where you choose models,
        not the role. (An entry left on "role default" has no model, so the role's applies.)
        """
        if task.model:
            return task.model
        if task.role == "orchestrator":
            return self.store.get_meta("orchestrator_model")
        return seat_model

    def _idle(self) -> bool:
        if self.seats:
            return False
        counts = self.store.counts()
        return not (counts.get("active") or counts.get("queued") or counts.get("proposed"))

    def _roles_with_room(self, roles: list[Role]) -> list[Role]:
        """Roles still under their own seat limit (``max_seats`` in board.toml).

        With a worker pool the pool's seats are the only limit: the seats you gave each model
        are what you want used, so a role's own cap (set before there was a pool) doesn't
        hold tasks back.
        """
        if pool.load(self.store.get_meta(pool.META_KEY)):
            return roles
        running: dict[str, int] = {}
        for seat in self.seats.values():
            running[seat.task.role] = running.get(seat.task.role, 0) + 1
        room: list[Role] = []
        for role in roles:
            limit = self.config.role(role).max_seats
            if limit is None or running.get(role, 0) < limit:
                room.append(role)
        return room

    def _claimable_roles(self) -> list[Role]:
        match self.mode:
            case "normal":
                return list(self.config.role_names())
            case "review":
                return ["orchestrator"] if self.config.elevated.resolver == "orchestrator" else []
            case "draining":
                return []

    # -- design reviews -----------------------------------------------------------------------

    def _set_mode(self) -> None:
        pending = self.store.elevated_open()
        if not pending:
            mode: Mode = "normal"
        elif self.seats:
            mode = "draining"
        else:
            mode = "review"
        if mode == "review":
            self._begin_review()
        if mode != self.mode:
            self.mode = mode
            self._emit(ModeChanged(mode))

    def _begin_review(self) -> None:
        """All seats are idle: snapshot the board and, if the orchestrator decides, give it the
        questions as a task."""
        pending = self.store.elevated_open()
        key = ",".join(str(q.id) for q in pending)
        if self.store.get_meta("snapshot_for") != key:
            directory = self.state_dir / "snapshots"
            directory.mkdir(parents=True, exist_ok=True)
            stamp = self.store.snapshot()["at"].replace(":", "")
            (directory / f"design-review-{stamp}.json").write_text(
                json.dumps(self.store.snapshot(), indent=2), encoding="utf-8"
            )
            self.store.set_meta("snapshot_for", key)
        if self.config.elevated.resolver != "orchestrator":
            return
        open_reviews = [
            t
            for t in self.store.list(role="orchestrator", kind="escalation")
            if t.target_id is None and t.status not in ("complete", "closed")
        ]
        if open_reviews:
            return
        lines = "\n".join(f"- question {q.id} (from {q.task_id}): {q.text}" for q in pending)
        self.store.create(
            SCHEDULER,
            title=DESIGN_REVIEW_TITLE,
            description=(
                "Tasks asked for a design review. Nothing else is running. Read what you need, "
                "change the board so the plan is right, then board_answer each question:\n" + lines
            ),
            role="orchestrator",
            kind="escalation",
            priority=0,
            status="queued",
        )

    def _close_review(self, task: Task) -> None:
        """The design review task is over: any question left unanswered gets its result."""
        if task.target_id is not None or task.title != DESIGN_REVIEW_TITLE:
            return
        result = self.store.get(task.id).summary or "Reviewed; carry on."
        for question in self.store.elevated_open():
            with contextlib.suppress(BoardError):
                self.store.answer(Actor(role="orchestrator"), question.id, result)

    # -- one seat ----------------------------------------------------------------------------

    async def _run_seat(self, seat: str, task: Task, selector: str = "") -> None:
        outcome = "failed"
        actor = Actor(role=task.role, task_id=task.id, seat=seat)
        try:
            outcome = await self._drive(seat, task, actor, selector)
        except asyncio.CancelledError:
            outcome = "stopped"
            if self.store.get(task.id).status == "active":
                self.store.requeue(SCHEDULER, task.id, "stopped")
            raise
        except Exception as exc:  # the seat must never take the scheduler down
            self.store.record_failure(
                actor, task.id, f"{type(exc).__name__}: {exc}", max_failures=self._max_failures
            )
        finally:
            final = self.store.get(task.id)
            await self.workspace.release(final)
            self._emit(SeatEnded(seat, task.id, outcome))

    @property
    def _max_failures(self) -> int:
        return self.config.board.max_failures

    async def _drive(self, seat: str, task: Task, actor: Actor, selector: str = "") -> str:
        board = self.config.board
        role = self.config.resolve(task.role, self.settings, self.project, selector or None)
        handle = BoardHandle(
            self.store,
            actor,
            validator=lambda role, model: self.config.validate_task(role, self.settings, model),
        )
        cwd = await self.workspace.prepare(task)
        sessions = self.state_dir / "sessions"
        sessions.mkdir(parents=True, exist_ok=True)
        reload = board.resume_mode == "session" and bool(task.session_path)
        path = Path(task.session_path) if reload else self._new_session_path(sessions, task)
        self.store.save_resume(task.id, session_path=str(path))
        request = RunRequest(
            role=role,
            handle=handle,
            cwd=cwd,
            session_path=path,
            reload_session=reload,
            listeners=[lambda event: self._emit(SeatActivity(seat, task.id, event))],
        )
        agent = self.runtime.open(request)
        try:
            message = prompts.briefing(self.store, task)
            nudges = rounds = 0
            while True:
                problem = await self._send(agent, message, role.timeout)
                if problem is not None:
                    self.store.escalate(actor, task.id, problem)
                    return "timed_out" if "too long" in problem else "stalled"
                now = self.store.get(task.id)
                if now.status != "active":
                    return "escalated" if handle.escalated else "blocked"
                if handle.done:
                    verdict = (
                        await self.workspace.finish(now)
                        if task.kind == "work" and task.role not in ("orchestrator", "thinker")
                        else None
                    )
                    if verdict is None or verdict.ok:
                        self.store.complete(actor, task.id, now.summary)
                        self._close_review(self.store.get(task.id))
                        return "complete"
                    rounds += 1
                    if rounds > board.finish_rounds:
                        self.store.escalate(
                            actor,
                            task.id,
                            f"Couldn't finish after {rounds} tries: {verdict.message[:800]}",
                        )
                        return "escalated"
                    handle.done = False
                    message = (
                        "Your work can't be accepted yet:\n\n"
                        f"{verdict.message}\n\nFix what's yours, then call board_done again. If "
                        "the cause isn't your change, create a task for it and board_block on it."
                    )
                    continue
                nudges += 1
                if nudges > board.nudges:
                    self.store.record_failure(
                        actor,
                        task.id,
                        "The agent kept ending without finishing, blocking or escalating.",
                        max_failures=self._max_failures,
                    )
                    return "failed"
                message = prompts.NUDGE
        finally:
            await agent.aclose()

    def _new_session_path(self, directory: Path, task: Task) -> Path:
        number = 1
        while (path := directory / f"{task.id}-{number}.jsonl").exists():
            number += 1
        return path

    async def _send(self, agent: AgentSession, message: str, timeout: float) -> str | None:
        """Run one turn under the run's time limit and stall watchdog. Returns what went wrong."""
        started = time.monotonic()
        turn = asyncio.create_task(agent.send(message))
        stall = self.config.board.stall_timeout
        try:
            while True:
                done, _ = await asyncio.wait({turn}, timeout=min(self.config.board.poll, 1.0))
                if done:
                    turn.result()
                    return None
                now = time.monotonic()
                if now - started > timeout:
                    problem = f"The run took too long (over {timeout:.0f}s) without finishing."
                elif now - agent.last_activity > stall:
                    problem = f"The run stalled: no activity for {stall:.0f}s."
                else:
                    continue
                turn.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await turn
                return problem
        except asyncio.CancelledError:
            turn.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await turn
            raise

    async def _shutdown(self) -> None:
        for seat in list(self.seats.values()):
            if not seat.runner.done():
                seat.runner.cancel()
        for seat in list(self.seats.values()):
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await seat.runner
        self.seats.clear()
