"""A scripted model for board tests: each role has a list of replies, shared by all its runs."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from helpers import call, says

from rewind.board.config import BoardConfig
from rewind.board.runtime import RewindRuntime
from rewind.board.scheduler import Scheduler
from rewind.board.store import Store
from rewind.config import ModelProfile, Settings
from rewind.messages import AssistantMessage
from rewind.provider import Completion, CompletionRequest, DeltaListener, Provider

HANG = AssistantMessage(content="__hang__")
"""A reply that never arrives (the model has stalled)."""


class RoleProvider:
    def __init__(self, role: str, script: dict[str, list[AssistantMessage]]) -> None:
        self.role = role
        self.script = script
        self.requests: list[CompletionRequest] = []

    async def complete(
        self, request: CompletionRequest, on_delta: DeltaListener | None = None
    ) -> Completion:
        self.requests.append(request)
        replies = self.script.get(self.role, [])
        if not replies:
            raise AssertionError(f"the {self.role} asked for a reply nobody scripted")
        reply = replies.pop(0)
        if reply is HANG:
            await asyncio.Event().wait()
        return Completion(reply)

    async def aclose(self) -> None:
        pass


class Script:
    def __init__(self, **by_role: list[AssistantMessage]) -> None:
        self.by_role = by_role
        self.providers: list[RoleProvider] = []

    def factory(self, profile: ModelProfile) -> Provider:
        provider = RoleProvider(profile.name.removeprefix("board-"), self.by_role)
        self.providers.append(provider)
        return provider

    def left(self, role: str) -> int:
        return len(self.by_role.get(role, []))


def finish(summary: str = "done") -> list[AssistantMessage]:
    """A run that calls board_done, then says so."""
    return [says(call("board_done", summary=summary)), says(text="ok")]


def board(
    tmp_path: Path,
    script: Script,
    *,
    config: dict[str, Any] | None = None,
    seats: int = 1,
) -> tuple[Scheduler, Store]:
    data: dict[str, Any] = {"board": {"seats": seats, "poll": 0.01}, **(config or {})}
    data["board"] = {"seats": seats, "poll": 0.01, **data["board"]}
    cfg = BoardConfig.from_dict(data, base_dir=tmp_path)
    store = Store(tmp_path / ".rewind" / "board.sqlite")
    settings = Settings.from_env({"REWIND_DATA_DIR": str(tmp_path / "data")})
    runtime = RewindRuntime(tmp_path / ".rewind" / "home", provider_factory=script.factory)
    scheduler = Scheduler(store, cfg, settings, runtime, project=tmp_path)
    return scheduler, store
