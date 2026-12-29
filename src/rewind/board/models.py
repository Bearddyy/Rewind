"""Task board data types: tasks, statuses, roles, events and questions."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

type Status = Literal["proposed", "blocked", "queued", "active", "complete", "closed"]
type Role = str
type Kind = Literal["work", "review", "escalation", "group"]
"""work: a change to make. review: a thinker reviews ``target``. escalation: the orchestrator
resolves a problem with ``target``. group: a container that completes when its blockers do."""
type QuestionKind = Literal["escalation", "elevated", "chat"]

STATUSES: tuple[Status, ...] = ("proposed", "blocked", "queued", "active", "complete", "closed")
ROLES: tuple[Role, ...] = ("orchestrator", "thinker", "worker")
TERMINAL: frozenset[Status] = frozenset({"complete", "closed"})
DEFAULT_PRIORITY = 100
"""Lower runs first."""

ESCALATION_PRIORITY = 0

ALLOWED: dict[Status, frozenset[Status]] = {
    "proposed": frozenset({"queued", "blocked", "closed"}),
    "blocked": frozenset({"queued", "closed", "proposed"}),
    "queued": frozenset({"active", "blocked", "closed"}),
    "active": frozenset({"complete", "blocked", "queued", "closed"}),
    "complete": frozenset(),
    "closed": frozenset(),
}
"""Moves the ordinary paths may make. ``Store.force`` (orchestrator, human) ignores this."""


class Task(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    title: str
    description: str
    status: Status
    role: Role
    model: str | None = None
    """Model selector ID; empty or NULL means the role default."""
    kind: Kind
    priority: int
    parent_id: str | None
    target_id: str | None
    files: tuple[str, ...]
    blocked_by: tuple[str, ...]
    """Open and finished blockers alike; ``Store.open_blockers`` is the ones still holding."""
    notes: str
    """Append-only remarks from anyone, and reviewers' decisions."""
    summary: str
    """What the agent said it did when it finished."""
    created_by: str
    created_at: str
    updated_at: str
    failures: int
    error: str
    not_before: str | None
    """Backoff: not dispatched before this time."""
    branch: str
    session_path: str
    resume_summary: str
    seat: str
    started_at: str | None
    finished_at: str | None
    version: int


class TaskEvent(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: int
    task_id: str | None
    actor: str
    action: str
    detail: str
    at: str


class Question(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: int
    task_id: str | None
    kind: QuestionKind
    text: str
    answer: str | None
    created_at: str
    answered_at: str | None


class Actor(BaseModel):
    """Who is acting on the board: a role, perhaps on a task, in a seat."""

    model_config = ConfigDict(frozen=True)

    role: Role | Literal["human", "scheduler"]
    task_id: str | None = None
    seat: str | None = None

    @property
    def label(self) -> str:
        if self.seat:
            return f"{self.role}:{self.seat}"
        return self.role


class BoardError(ValueError):
    """A board change that can't be made. The message is written for the agent."""


def format_id(number: int) -> str:
    return f"T-{number:04d}"


def parse_id(value: str | int) -> int:
    """``T-0007``, ``t7``, ``7`` and 7 are all task 7."""
    if isinstance(value, int):
        return value
    text = value.strip().upper().removeprefix("T").removeprefix("-").lstrip("0") or "0"
    if not text.isdigit() or int(text) == 0:
        raise BoardError(f"{value!r} is not a task id (they look like T-0007)")
    return int(text)
