"""The board's SQLite store: tasks, blocking edges, events, questions and the rules between them.

One store per project (``<project>/.rewind/board.sqlite``). Everything the scheduler and the
agents do to the board goes through here, so the rules (what may follow what, what blocks
what, what escalates) live in one place and are testable without a model.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Callable, Generator, Iterable, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from rewind.board.models import (
    ALLOWED,
    DEFAULT_PRIORITY,
    ESCALATION_PRIORITY,
    TERMINAL,
    Actor,
    BoardError,
    Kind,
    Question,
    QuestionKind,
    Role,
    Status,
    Task,
    TaskEvent,
    format_id,
    parse_id,
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL,
    role TEXT NOT NULL,
    model TEXT,
    kind TEXT NOT NULL DEFAULT 'work',
    priority INTEGER NOT NULL DEFAULT 100,
    parent_id INTEGER REFERENCES tasks(id),
    target_id INTEGER REFERENCES tasks(id),
    files TEXT NOT NULL DEFAULT '[]',
    notes TEXT NOT NULL DEFAULT '',
    summary TEXT NOT NULL DEFAULT '',
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    failures INTEGER NOT NULL DEFAULT 0,
    error TEXT NOT NULL DEFAULT '',
    not_before TEXT,
    branch TEXT NOT NULL DEFAULT '',
    session_path TEXT NOT NULL DEFAULT '',
    resume_summary TEXT NOT NULL DEFAULT '',
    seat TEXT NOT NULL DEFAULT '',
    started_at TEXT,
    finished_at TEXT,
    version INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS edges (
    task_id INTEGER NOT NULL REFERENCES tasks(id),
    blocker_id INTEGER NOT NULL REFERENCES tasks(id),
    PRIMARY KEY (task_id, blocker_id)
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id INTEGER,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    detail TEXT NOT NULL DEFAULT '',
    at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS questions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id INTEGER REFERENCES tasks(id),
    kind TEXT NOT NULL,
    text TEXT NOT NULL,
    answer TEXT,
    created_at TEXT NOT NULL,
    answered_at TEXT
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS tasks_status ON tasks(status, priority, id);
"""

EDITABLE = frozenset(
    {"title", "description", "priority", "files", "parent_id", "role", "model", "branch"}
)
"""Fields ``Store.update`` changes (status and blockers have their own methods)."""

BACKOFF_BASE_SECS = 5
BACKOFF_MAX_SECS = 300
MAX_REVIEWS = 2
"""Review tasks a proposal gets before the board gives up and escalates it."""

Clock = Callable[[], datetime]


def _now() -> datetime:
    return datetime.now(UTC)


def _stamp(moment: datetime) -> str:
    return moment.isoformat(timespec="seconds")


class Store:
    def __init__(self, path: Path | str, *, clock: Clock = _now) -> None:
        self.path = str(path)
        self.clock = clock
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        self._depth = 0
        self._listeners: list[Callable[[str, str | None], None]] = []
        with self._lock:
            if self.path != ":memory:":
                self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA foreign_keys=ON")
            self._db.executescript(SCHEMA)
            columns = {row["name"] for row in self._db.execute("PRAGMA table_info(tasks)")}
            if "model" not in columns:
                self._db.execute("BEGIN IMMEDIATE")
                try:
                    columns = {row["name"] for row in self._db.execute("PRAGMA table_info(tasks)")}
                    if "model" not in columns:
                        self._db.execute("ALTER TABLE tasks ADD COLUMN model TEXT")
                except BaseException:
                    self._db.execute("ROLLBACK")
                    raise
                else:
                    self._db.execute("COMMIT")

    def dispose(self) -> None:
        """Close the database connection."""
        with self._lock:
            self._db.close()

    def subscribe(self, listener: Callable[[str, str | None], None]) -> None:
        """``listener(action, task_id)`` runs after every board change (for the UI)."""
        self._listeners.append(listener)

    # -- plumbing -------------------------------------------------------------

    @contextmanager
    def _tx(self) -> Generator[sqlite3.Connection]:
        """One transaction; nested uses join the outer one."""
        with self._lock:
            if self._depth:
                self._depth += 1
                try:
                    yield self._db
                finally:
                    self._depth -= 1
                return
            self._db.execute("BEGIN IMMEDIATE")
            self._depth = 1
            try:
                yield self._db
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
            else:
                self._db.execute("COMMIT")
            finally:
                self._depth = 0

    def _stamp(self) -> str:
        return _stamp(self.clock())

    def _event(self, task: int | None, actor: Actor, action: str, detail: str = "") -> None:
        self._db.execute(
            "INSERT INTO events(task_id, actor, action, detail, at) VALUES (?,?,?,?,?)",
            (task, actor.label, action, detail, self._stamp()),
        )
        for listener in self._listeners:
            listener(action, format_id(task) if task else None)

    def _row(self, number: int) -> sqlite3.Row:
        row: sqlite3.Row | None = self._db.execute(
            "SELECT * FROM tasks WHERE id=?", (number,)
        ).fetchone()
        if row is None:
            raise BoardError(f"no task {format_id(number)}")
        return row

    def _task(self, row: sqlite3.Row) -> Task:
        number: int = row["id"]
        blockers = [
            format_id(r[0])
            for r in self._db.execute(
                "SELECT blocker_id FROM edges WHERE task_id=? ORDER BY blocker_id", (number,)
            )
        ]
        parent: int | None = row["parent_id"]
        target: int | None = row["target_id"]
        return Task(
            id=format_id(number),
            title=row["title"],
            description=row["description"],
            status=row["status"],
            role=row["role"],
            model=row["model"],
            kind=row["kind"],
            priority=row["priority"],
            parent_id=format_id(parent) if parent else None,
            target_id=format_id(target) if target else None,
            files=tuple(json.loads(row["files"])),
            blocked_by=tuple(blockers),
            notes=row["notes"],
            summary=row["summary"],
            created_by=row["created_by"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            failures=row["failures"],
            error=row["error"],
            not_before=row["not_before"],
            branch=row["branch"],
            session_path=row["session_path"],
            resume_summary=row["resume_summary"],
            seat=row["seat"],
            started_at=row["started_at"],
            finished_at=row["finished_at"],
            version=row["version"],
        )

    def _set(self, number: int, **fields: Any) -> None:
        columns = ", ".join(f"{name}=?" for name in fields)
        self._db.execute(
            f"UPDATE tasks SET {columns}, updated_at=?, version=version+1 WHERE id=?",
            (*fields.values(), self._stamp(), number),
        )

    # -- reading --------------------------------------------------------------

    def get(self, task_id: str | int) -> Task:
        with self._lock:
            return self._task(self._row(parse_id(task_id)))

    def list(
        self,
        *,
        status: Status | Sequence[Status] | None = None,
        role: Role | None = None,
        kind: Kind | None = None,
        parent_id: str | None = None,
    ) -> list[Task]:
        clauses: list[str] = []
        args: list[Any] = []
        if status is not None:
            wanted = [status] if isinstance(status, str) else list(status)
            clauses.append(f"status IN ({','.join('?' * len(wanted))})")
            args += wanted
        if role is not None:
            clauses.append("role=?")
            args.append(role)
        if kind is not None:
            clauses.append("kind=?")
            args.append(kind)
        if parent_id is not None:
            clauses.append("parent_id=?")
            args.append(parse_id(parent_id))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            rows = self._db.execute(f"SELECT * FROM tasks {where} ORDER BY priority, id", args)
            return [self._task(row) for row in rows.fetchall()]

    def children(self, task_id: str) -> list[Task]:
        return self.list(parent_id=task_id)

    def blocking(self, task_id: str) -> list[Task]:
        """The tasks ``task_id`` is waiting on that are not finished."""
        with self._lock:
            return [t for t in self._blockers(parse_id(task_id)) if t.status not in TERMINAL]

    def dependents(self, task_id: str) -> list[Task]:
        with self._lock:
            rows = self._db.execute(
                "SELECT t.* FROM tasks t JOIN edges e ON e.task_id=t.id WHERE e.blocker_id=? "
                "ORDER BY t.id",
                (parse_id(task_id),),
            )
            return [self._task(row) for row in rows.fetchall()]

    def events(self, task_id: str | None = None, *, limit: int = 50) -> list[TaskEvent]:
        with self._lock:
            if task_id is None:
                rows = self._db.execute("SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,))
            else:
                rows = self._db.execute(
                    "SELECT * FROM events WHERE task_id=? ORDER BY id DESC LIMIT ?",
                    (parse_id(task_id), limit),
                )
            return [
                TaskEvent(
                    id=r["id"],
                    task_id=format_id(r["task_id"]) if r["task_id"] else None,
                    actor=r["actor"],
                    action=r["action"],
                    detail=r["detail"],
                    at=r["at"],
                )
                for r in reversed(rows.fetchall())
            ]

    def counts(self) -> dict[str, int]:
        with self._lock:
            rows = self._db.execute("SELECT status, COUNT(*) FROM tasks GROUP BY status")
            return {r[0]: r[1] for r in rows.fetchall()}

    # -- creating and editing --------------------------------------------------

    def create(
        self,
        actor: Actor,
        *,
        title: str,
        description: str = "",
        role: Role = "worker",
        model: str | None = None,
        kind: Kind = "work",
        priority: int = DEFAULT_PRIORITY,
        parent_id: str | None = None,
        target_id: str | None = None,
        files: Iterable[str] = (),
        blocked_by: Iterable[str] = (),
        status: Status = "proposed",
    ) -> Task:
        """A new task. ``proposed`` waits for a review; ``queued`` skips it (reviewers' choice)."""
        title = title.strip()
        if not title:
            raise BoardError("a task needs a title")
        with self._tx() as db:
            parent = parse_id(parent_id) if parent_id else None
            target = parse_id(target_id) if target_id else None
            for referenced in (parent, target):
                if referenced is not None:
                    self._row(referenced)
            now = self._stamp()
            cursor = db.execute(
                "INSERT INTO tasks(title, description, status, role, model, kind, priority, "
                "parent_id, target_id, files, created_by, created_at, updated_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    title,
                    description.strip(),
                    status,
                    role,
                    model or None,
                    kind,
                    priority,
                    parent,
                    target,
                    json.dumps(list(files)),
                    actor.label,
                    now,
                    now,
                ),
            )
            number = cursor.lastrowid
            assert number is not None
            for blocker in blocked_by:
                self._add_edge(number, parse_id(blocker))
            self._event(number, actor, "created", f"{kind}/{role} {status}: {title}")
            self._settle(number, actor)
            return self._task(self._row(number))

    def update(self, actor: Actor, task_id: str, **changes: Any) -> Task:
        """Change title, description, priority, files, parent, role, model or branch."""
        unknown = set(changes) - EDITABLE
        if unknown:
            raise BoardError(f"can't edit {', '.join(sorted(unknown))}")
        with self._tx():
            number = parse_id(task_id)
            row = self._row(number)
            if row["status"] in TERMINAL:
                raise BoardError(f"{task_id} is {row['status']}; it can't be edited")
            if row["status"] == "active":
                for name in ("role", "model"):
                    if name in changes:
                        value = changes[name] or None if name == "model" else changes[name]
                        if value != row[name]:
                            raise BoardError(
                                f"{task_id} is active; stop or requeue it before changing {name}"
                            )
            values: dict[str, Any] = {}
            for name, value in changes.items():
                if value is None and name != "model":
                    continue
                if name == "files":
                    assert value is not None
                    values[name] = json.dumps(list(value))
                elif name == "parent_id":
                    assert value is not None
                    parent = parse_id(value)
                    self._row(parent)
                    if self._is_ancestor(number, parent):
                        raise BoardError(f"{value} is under {task_id}; that would be a loop")
                    values["parent_id"] = parent
                elif name == "title":
                    if not str(value).strip():
                        raise BoardError("a task needs a title")
                    values[name] = str(value).strip()
                else:
                    values[name] = value or None if name == "model" else value
            if values:
                self._set(number, **values)
                self._event(number, actor, "updated", ", ".join(sorted(changes)))
            return self._task(self._row(number))

    def note(self, actor: Actor, task_id: str, text: str) -> Task:
        """Append a remark; the task's own text stays as written."""
        with self._tx():
            number = parse_id(task_id)
            row = self._row(number)
            entry = f"[{actor.label} {self._stamp()}] {text.strip()}"
            joined = f"{row['notes']}\n{entry}".strip()
            self._set(number, notes=joined)
            self._event(number, actor, "noted", text.strip()[:200])
            return self._task(self._row(number))

    # -- blockers ---------------------------------------------------------------

    def _blockers(self, number: int) -> list[Task]:
        rows = self._db.execute(
            "SELECT t.* FROM tasks t JOIN edges e ON e.blocker_id=t.id WHERE e.task_id=? "
            "ORDER BY t.id",
            (number,),
        )
        return [self._task(row) for row in rows.fetchall()]

    def _reaches(self, start: int, goal: int) -> bool:
        """``start`` is (transitively) blocked by ``goal``."""
        seen: set[int] = set()
        pending = [start]
        while pending:
            current = pending.pop()
            if current == goal:
                return True
            if current in seen:
                continue
            seen.add(current)
            pending += [
                r[0]
                for r in self._db.execute(
                    "SELECT blocker_id FROM edges WHERE task_id=?", (current,)
                )
            ]
        return False

    def _is_ancestor(self, ancestor: int, of: int) -> bool:
        current: int | None = of
        seen: set[int] = set()
        while current is not None and current not in seen:
            if current == ancestor:
                return True
            seen.add(current)
            row = self._db.execute("SELECT parent_id FROM tasks WHERE id=?", (current,)).fetchone()
            current = row[0] if row else None
        return False

    def _add_edge(self, number: int, blocker: int) -> None:
        self._row(blocker)
        if number == blocker or self._reaches(blocker, number):
            raise BoardError(
                f"{format_id(blocker)} can't block {format_id(number)}: "
                "it already waits on it, directly or not"
            )
        self._db.execute(
            "INSERT OR IGNORE INTO edges(task_id, blocker_id) VALUES (?,?)", (number, blocker)
        )

    def block(self, actor: Actor, task_id: str, on: Iterable[str], *, reason: str = "") -> Task:
        """Make ``task_id`` wait for the tasks in ``on`` (it becomes blocked until they finish)."""
        blockers = [parse_id(b) for b in on]
        if not blockers:
            raise BoardError("name at least one task to wait for")
        with self._tx():
            number = parse_id(task_id)
            row = self._row(number)
            if row["status"] in TERMINAL:
                raise BoardError(f"{task_id} is {row['status']}")
            for blocker in blockers:
                self._add_edge(number, blocker)
            self._event(
                number,
                actor,
                "blocked_by",
                f"{', '.join(format_id(b) for b in blockers)}{': ' + reason if reason else ''}",
            )
            if row["status"] == "active" and self._held(number):
                self._move(number, "blocked", actor, "waiting on a blocker")
            self._settle(number, actor)
            return self._task(self._row(number))

    def unblock(self, actor: Actor, task_id: str, blockers: Iterable[str]) -> Task:
        with self._tx() as db:
            number = parse_id(task_id)
            self._row(number)
            for blocker in blockers:
                db.execute(
                    "DELETE FROM edges WHERE task_id=? AND blocker_id=?",
                    (number, parse_id(blocker)),
                )
            self._event(number, actor, "unblocked_from", ", ".join(blockers))
            self._settle(number, actor)
            return self._task(self._row(number))

    # -- statuses -----------------------------------------------------------------

    def _held(self, number: int) -> bool:
        """Something unfinished (a blocker, or a question for the human) holds this task."""
        open_blockers = self._db.execute(
            "SELECT 1 FROM edges e JOIN tasks t ON t.id=e.blocker_id "
            "WHERE e.task_id=? AND t.status NOT IN ('complete','closed') LIMIT 1",
            (number,),
        ).fetchone()
        if open_blockers:
            return True
        asked = self._db.execute(
            "SELECT 1 FROM questions WHERE task_id=? AND answer IS NULL LIMIT 1", (number,)
        ).fetchone()
        return asked is not None

    def _settle(self, number: int, actor: Actor) -> None:
        """Bring a task's status in line with what holds it, and finish groups.

        A queued task that gains a blocker becomes blocked; a blocked one whose
        blockers are all finished becomes queued; a group whose blockers are finished completes.
        """
        row = self._row(number)
        status: Status = row["status"]
        held = self._held(number)
        if (status == "queued" and held) or (
            status == "proposed" and held and row["kind"] == "group"
        ):
            self._move(number, "blocked", actor, "held")
        elif status == "blocked" and not held:
            if row["kind"] == "group":
                self._move(number, "complete", actor, "all parts finished")
            else:
                self._move(number, "queued", actor, "released")

    def _move(self, number: int, status: Status, actor: Actor, why: str = "") -> None:
        row = self._row(number)
        old: Status = row["status"]
        if old == status:
            return
        fields: dict[str, Any] = {"status": status}
        now = self._stamp()
        if status == "active":
            fields["started_at"] = now
            fields["finished_at"] = None
        if status in TERMINAL:
            fields["finished_at"] = now
            fields["seat"] = ""
        if status in ("queued", "blocked", "proposed"):
            fields["seat"] = ""
        self._set(number, **fields)
        self._event(number, actor, f"{old}->{status}", why)
        if status in TERMINAL:
            self._on_finished(number, actor)

    def _on_finished(self, number: int, actor: Actor) -> None:
        row = self._row(number)
        if row["kind"] == "escalation" and row["target_id"]:
            # The orchestrator has dealt with it: the stuck task gets a clean run.
            self._set(row["target_id"], failures=0, not_before=None, error="")
        for (dependent,) in self._db.execute(
            "SELECT task_id FROM edges WHERE blocker_id=?", (number,)
        ).fetchall():
            self._settle(dependent, actor)
        parent: int | None = row["parent_id"]
        if parent:
            self._settle(parent, actor)

    def transition(self, actor: Actor, task_id: str, status: Status, *, why: str = "") -> Task:
        """A move the ordinary rules allow (see ``ALLOWED``)."""
        with self._tx():
            number = parse_id(task_id)
            old: Status = self._row(number)["status"]
            if status != old and status not in ALLOWED[old]:
                raise BoardError(f"{task_id} is {old}; it can't go to {status}")
            self._move(number, status, actor, why)
            if status in ("queued", "proposed"):
                self._settle(number, actor)
            return self._task(self._row(number))

    def force(self, actor: Actor, task_id: str, status: Status, *, why: str) -> Task:
        """Set any status, whatever it was (orchestrator and human fix the table with this)."""
        if not why.strip():
            raise BoardError("say why in `why`")
        with self._tx():
            number = parse_id(task_id)
            self._move(number, status, actor, f"forced: {why.strip()}")
            if status == "queued":
                self._settle(number, actor)
            return self._task(self._row(number))

    def approve(self, actor: Actor, task_id: str, *, priority: int | None = None) -> Task:
        """proposed -> queued (blocked instead, if something still holds it)."""
        with self._tx():
            number = parse_id(task_id)
            row = self._row(number)
            if row["status"] != "proposed":
                raise BoardError(f"{task_id} is {row['status']}, not proposed")
            if priority is not None:
                self._set(number, priority=priority)
            self._move(number, "queued", actor, "approved")
            self._settle(number, actor)
            return self._task(self._row(number))

    def close(self, actor: Actor, task_id: str, reason: str) -> Task:
        """Reject, or drop, a task that isn't finished."""
        if not reason.strip():
            raise BoardError("say why in `reason`")
        with self._tx():
            number = parse_id(task_id)
            row = self._row(number)
            if row["status"] in TERMINAL:
                raise BoardError(f"{task_id} is already {row['status']}")
            self._set(number, notes=f"{row['notes']}\n[closed] {reason.strip()}".strip())
            self._move(number, "closed", actor, reason.strip())
            return self._task(self._row(number))

    def split(self, actor: Actor, task_id: str, parts: Sequence[dict[str, Any]]) -> list[Task]:
        """Replace a task with parts: it becomes a group that completes when they all do.

        Parts are queued: the reviewer who split it has already looked at them. A part may
        say ``after`` (indexes of earlier parts it waits for).
        """
        if len(parts) < 2:
            raise BoardError("a split needs at least two parts")
        with self._tx():
            number = parse_id(task_id)
            row = self._row(number)
            if row["status"] in ("active", *TERMINAL):
                raise BoardError(f"{task_id} is {row['status']}; it can't be split")
            created: list[Task] = []
            for index, part in enumerate(parts):
                after: list[int] = part.get("after", [])
                waits: list[str] = [created[i].id for i in after if 0 <= i < index]
                created.append(
                    self.create(
                        actor,
                        title=part["title"],
                        description=part.get("description", ""),
                        role=part.get("role", row["role"]),
                        model=part["model"] if "model" in part else row["model"],
                        priority=part.get("priority", row["priority"]),
                        parent_id=format_id(number),
                        files=part.get("files", json.loads(row["files"])),
                        blocked_by=waits,
                        status="queued",
                    )
                )
            self._set(number, kind="group")
            for part_task in created:
                self._add_edge(number, parse_id(part_task.id))
            self._event(number, actor, "split", ", ".join(t.id for t in created))
            if row["status"] == "proposed":
                self._move(number, "queued", actor, "split")
            self._settle(number, actor)
            return created

    # -- seats ---------------------------------------------------------------------

    def claim_next(self, seat: str, roles: Iterable[Role]) -> Task | None:
        """Hand the best waiting task to a free seat (highest priority, then oldest)."""
        wanted = list(roles)
        if not wanted:
            return None
        now = self._stamp()
        with self._tx() as db:
            row = db.execute(
                f"SELECT id FROM tasks WHERE status='queued' AND kind != 'group' "
                f"AND role IN ({','.join('?' * len(wanted))}) "
                "AND (not_before IS NULL OR not_before <= ?) "
                "ORDER BY priority, id LIMIT 1",
                (*wanted, now),
            ).fetchone()
            if row is None:
                return None
            number: int = row["id"]
            self._set(number, seat=seat)
            self._move(number, "active", Actor(role="scheduler", seat=seat), f"claimed by {seat}")
            return self._task(self._row(number))

    def active(self) -> list[Task]:
        return self.list(status="active")

    # -- the end of a run -------------------------------------------------------------

    def complete(self, actor: Actor, task_id: str, summary: str) -> Task:
        with self._tx():
            number = parse_id(task_id)
            self._set(number, summary=summary.strip())
            self._move(number, "complete", actor, "done")
            return self._task(self._row(number))

    def set_summary(self, task_id: str, summary: str) -> None:
        with self._tx():
            self._set(parse_id(task_id), summary=summary.strip())

    def save_resume(
        self, task_id: str, *, session_path: str | None = None, summary: str | None = None
    ) -> None:
        """Keep where a task left off (its session file, a summary), so it carries on from there."""
        changes = {
            k: v for k, v in (("session_path", session_path), ("resume_summary", summary)) if v
        }
        if changes:
            with self._tx():
                self._set(parse_id(task_id), **changes)

    def requeue(self, actor: Actor, task_id: str, why: str) -> Task:
        """Take an active task back (the seat is gone): it waits to be claimed again."""
        with self._tx():
            number = parse_id(task_id)
            self._move(number, "queued", actor, why)
            return self._task(self._row(number))

    def record_failure(
        self, actor: Actor, task_id: str, error: str, *, max_failures: int = 3
    ) -> Task:
        """A run failed. Back off and retry; past the cap, escalate rather than loop."""
        with self._tx():
            number = parse_id(task_id)
            row = self._row(number)
            failures = row["failures"] + 1
            delay = min(BACKOFF_MAX_SECS, BACKOFF_BASE_SECS * 2 ** (failures - 1))
            retry_at = _stamp(self.clock() + timedelta(seconds=delay))
            self._set(number, failures=failures, error=error[:2000], not_before=retry_at)
            self._event(number, actor, "failed", f"{failures}/{max_failures}: {error[:300]}")
            if row["status"] == "active":
                self._move(number, "queued", actor, "failed; will retry")
            if failures >= max_failures:
                self.escalate(
                    actor, task_id, f"Failed {failures} times. Last error: {error[:1000]}"
                )
            return self._task(self._row(number))

    def recover(self, actor: Actor, live_seats: Iterable[str] = ()) -> list[Task]:
        """After a restart (or a lost seat): active tasks with no live seat go back in the queue."""
        alive = set(live_seats)
        recovered: list[Task] = []
        with self._tx():
            for task in self.active():
                if task.seat not in alive:
                    recovered.append(self.requeue(actor, task.id, "its seat is gone"))
        return recovered

    # -- escalation -----------------------------------------------------------------------

    def escalate(self, actor: Actor, task_id: str, reason: str) -> Task:
        """Hand a stuck task to the orchestrator; if it was the orchestrator's, to the human.

        The stuck task waits on an escalation task. When the orchestrator finishes that,
        the stuck task is queued again with a clean failure count.
        """
        with self._tx():
            number = parse_id(task_id)
            row = self._row(number)
            if row["status"] in TERMINAL:
                raise BoardError(f"{task_id} is already {row['status']}")
            if row["kind"] == "escalation":
                return self.ask_human(actor, task_id, reason, kind="escalation")
            if row["status"] in ("active", "proposed"):
                # (A proposal the orchestrator resolves is released to the queue: it has
                # now been looked at.)
                self._move(number, "blocked", actor, "escalated")
            open_escalation = self._db.execute(
                "SELECT 1 FROM tasks WHERE kind='escalation' AND target_id=? "
                "AND status NOT IN ('complete','closed') LIMIT 1",
                (number,),
            ).fetchone()
            if open_escalation:
                return self._task(self._row(number))
            helper = self.create(
                Actor(role="scheduler"),
                title=f"Resolve: {row['title']}",
                description=(
                    f"{format_id(number)} is stuck and needs a decision.\n\nWhy: {reason}\n\n"
                    "Fix the board (reword it, split it, add or remove blockers, close it) or "
                    "do whatever makes it workable, then finish this task. If you can't, say "
                    "so and a human will be asked."
                ),
                role="orchestrator",
                kind="escalation",
                priority=ESCALATION_PRIORITY,
                target_id=format_id(number),
                blocked_by=(),
                status="queued",
            )
            self._add_edge(number, parse_id(helper.id))
            self._event(number, actor, "escalated", reason[:300])
            self._settle(number, actor)
            return self._task(self._row(number))

    def ask_human(
        self,
        actor: Actor,
        task_id: str | None,
        text: str,
        *,
        kind: QuestionKind = "escalation",
    ) -> Task:
        """A question only the human can answer. The task waits until they do."""
        if not task_id:
            raise BoardError("a question needs a task")
        with self._tx() as db:
            number = parse_id(task_id)
            self._row(number)
            db.execute(
                "INSERT INTO questions(task_id, kind, text, created_at) VALUES (?,?,?,?)",
                (number, kind, text.strip(), self._stamp()),
            )
            if self._row(number)["status"] == "active":
                self._move(number, "blocked", actor, "asked the human")
            self._event(number, actor, "asked_human", text.strip()[:300])
            self._settle(number, actor)
            if self._row(number)["status"] in ("queued", "proposed"):
                self._move(number, "blocked", actor, "asked the human")
            return self._task(self._row(number))

    def questions(self, *, open_only: bool = True) -> list[Question]:
        with self._lock:
            where = "WHERE answer IS NULL" if open_only else ""
            rows = self._db.execute(f"SELECT * FROM questions {where} ORDER BY id")
            return [
                Question(
                    id=r["id"],
                    task_id=format_id(r["task_id"]) if r["task_id"] else None,
                    kind=r["kind"],
                    text=r["text"],
                    answer=r["answer"],
                    created_at=r["created_at"],
                    answered_at=r["answered_at"],
                )
                for r in rows.fetchall()
            ]

    def answer(self, actor: Actor, question_id: int, answer: str) -> None:
        """The human's answer: it goes on the task's notes and the task is released."""
        if not answer.strip():
            raise BoardError("an answer can't be empty")
        with self._tx() as db:
            row = db.execute("SELECT * FROM questions WHERE id=?", (question_id,)).fetchone()
            if row is None:
                raise BoardError(f"no question {question_id}")
            if row["answer"] is not None:
                raise BoardError(f"question {question_id} is already answered")
            db.execute(
                "UPDATE questions SET answer=?, answered_at=? WHERE id=?",
                (answer.strip(), self._stamp(), question_id),
            )
            number: int | None = row["task_id"]
            if number is not None:
                task = self._row(number)
                self._set(
                    number,
                    notes=f"{task['notes']}\n[human] Q: {row['text']}\nA: {answer.strip()}".strip(),
                    failures=0,
                    not_before=None,
                )
                self._event(number, actor, "answered", answer.strip()[:300])
                self._settle(number, actor)

    # -- design reviews and the rest of the state ----------------------------------------------

    def request_elevated(self, actor: Actor, task_id: str, reason: str) -> Task:
        """Ask for a design review: the board drains and someone with the big picture decides."""
        if any(q.task_id == task_id for q in self.elevated_open()):
            raise BoardError(f"{task_id} already asked for a design review")
        return self.ask_human(actor, task_id, reason, kind="elevated")

    def elevated_open(self) -> list[Question]:
        return [q for q in self.questions() if q.kind == "elevated"]

    def get_meta(self, key: str, default: str = "") -> str:
        with self._lock:
            row = self._db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
            return row[0] if row else default

    def set_meta(self, key: str, value: str) -> None:
        with self._tx() as db:
            db.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?,?)", (key, value))

    def snapshot(self) -> dict[str, Any]:
        """The whole board as plain data (taken before a design review, for comparison)."""
        with self._lock:
            return {
                "at": self._stamp(),
                "tasks": [t.model_dump() for t in self.list()],
                "questions": [q.model_dump() for q in self.questions(open_only=False)],
            }

    # -- reviews --------------------------------------------------------------------------------

    def ensure_reviews(self) -> list[Task]:
        """A review task for every proposal that has none open; too many reviews escalates it."""
        created: list[Task] = []
        actor = Actor(role="scheduler")
        with self._tx() as db:
            for task in self.list(status="proposed", kind="work"):
                number = parse_id(task.id)
                if self._held(number):
                    continue
                open_review = db.execute(
                    "SELECT 1 FROM tasks WHERE kind='review' AND target_id=? "
                    "AND status NOT IN ('complete','closed') LIMIT 1",
                    (number,),
                ).fetchone()
                if open_review:
                    continue
                reviews: int = db.execute(
                    "SELECT COUNT(*) FROM tasks WHERE kind='review' AND target_id=?", (number,)
                ).fetchone()[0]
                if reviews >= MAX_REVIEWS:
                    self.escalate(actor, task.id, f"Reviewed {reviews} times and still undecided.")
                    continue
                created.append(
                    self.create(
                        actor,
                        title=f"Review: {task.title}",
                        description=(
                            f"Review the proposed task {task.id}. Queue it (with a priority), "
                            "reword it, split it, add blockers or subtasks, link files, or "
                            "reject it."
                        ),
                        role="thinker",
                        kind="review",
                        priority=max(0, task.priority - 1),
                        target_id=task.id,
                        status="queued",
                    )
                )
        return created
