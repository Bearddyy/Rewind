"""Where a seat's agent works, and what happens when it says it is done.

``Workspace`` is the seam for the git lifecycle (own branch and checkout per worker, tests,
merge). ``DirectWorkspace`` has everyone work in the project folder and accepts every finish;
it is for read-only roles and tests of the scheduler.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from rewind.board.models import Task
from rewind.board.store import Store


@dataclass(frozen=True)
class FinishResult:
    ok: bool
    message: str = ""
    """When not ok: what to tell the agent (a failing test, a merge conflict)."""


class Workspace(Protocol):
    async def start(self, store: Store) -> None:
        """Called once when the scheduler starts: check the project, clear what's left over."""
        ...

    async def prepare(self, task: Task) -> Path:
        """The folder the agent for ``task`` works in (made, or found again, if it had one)."""
        ...

    async def finish(self, task: Task) -> FinishResult:
        """The agent says it is done: check and merge its work."""
        ...

    async def release(self, task: Task) -> None:
        """The run is over (``task`` as it now stands). Drop the checkout if the task is finished;
        keep it if the task only paused, so it carries on where it was."""
        ...


class DirectWorkspace:
    def __init__(self, project: Path) -> None:
        self.project = project

    async def prepare(self, task: Task) -> Path:
        return self.project

    async def finish(self, task: Task) -> FinishResult:
        return FinishResult(ok=True)

    async def release(self, task: Task) -> None:
        return None

    async def start(self, store: Store) -> None:
        return None
