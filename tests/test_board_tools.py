from __future__ import annotations

import asyncio
from typing import Any, cast

import pytest

from rewind.board.models import Actor
from rewind.board.roles import DEFAULT_TOOLS, UnknownToolError, build_toolset
from rewind.board.store import Store
from rewind.board.tools import BoardHandle
from rewind.messages import joined_text
from rewind.tools.base import ToolContext


def run(handle: BoardHandle, tool: str, **args: Any) -> tuple[str, bool]:
    tools = build_toolset(["board_*"], handle)
    found = tools.get(tool)
    assert found is not None
    parsed = found.parse(__import__("json").dumps(args))
    result = asyncio.run(found.run(parsed, cast(ToolContext, None)))
    return joined_text(result.content), result.is_error


def names(role: str) -> set[str]:
    handle = BoardHandle(Store(":memory:"), Actor(role="worker"))
    return set(build_toolset(DEFAULT_TOOLS[role], handle).names())  # type: ignore[index]


def test_roles_only_get_the_tools_their_list_names() -> None:
    worker, thinker, orchestrator = names("worker"), names("thinker"), names("orchestrator")
    assert {"edit", "write", "bash", "board_block"} <= worker
    assert not {"board_queue", "board_split", "board_force"} & worker
    assert not {"edit", "write", "bash", "board_block"} & thinker
    assert {"board_queue", "board_split", "read", "python"} <= thinker
    assert "board_force" in orchestrator and "edit" not in orchestrator


def test_a_pattern_that_matches_nothing_is_an_error() -> None:
    handle = BoardHandle(Store(":memory:"), Actor(role="worker"))
    with pytest.raises(UnknownToolError):
        build_toolset(["board_*", "bahs"], handle)


def test_a_custom_tool_list_changes_what_a_role_can_do() -> None:
    handle = BoardHandle(Store(":memory:"), Actor(role="worker"))
    assert "board_force" in build_toolset(["board_force", "read"], handle).names()


def test_worker_flow_through_the_tools() -> None:
    store = Store(":memory:")
    first = store.create(Actor(role="human"), title="Parse input", status="queued")
    store.claim_next("seat-1", ["worker"])
    handle = BoardHandle(store, Actor(role="worker", task_id=first.id, seat="seat-1"))

    created, error = run(handle, "board_create", title="Add a driver", description="Needs X.")
    assert not error and "T-0002" in created
    assert store.get("T-0002").status == "proposed"

    text, error = run(handle, "board_block", on=["T-0002"], where_i_am="Parsed; need driver.")
    assert not error and "Stop now" in text
    assert handle.blocked
    assert store.get(first.id).status == "blocked"
    assert store.get(first.id).resume_summary == "Parsed; need driver."


def test_done_records_the_summary() -> None:
    store = Store(":memory:")
    task = store.create(Actor(role="human"), title="t", status="queued")
    store.claim_next("seat-1", ["worker"])
    handle = BoardHandle(store, Actor(role="worker", task_id=task.id, seat="seat-1"))
    _, error = run(handle, "board_done", summary="Did it.")
    assert not error and handle.done
    assert store.get(task.id).summary == "Did it."


def test_board_errors_come_back_as_tool_errors() -> None:
    handle = BoardHandle(Store(":memory:"), Actor(role="orchestrator"))
    text, error = run(handle, "board_get", id="T-0099")
    assert error and "no task T-0099" in text
    text, error = run(handle, "board_done", summary="x")
    assert error and "no task of your own" in text


def test_reviewer_decisions() -> None:
    store = Store(":memory:")
    store.create(Actor(role="worker"), title="Maybe")
    handle = BoardHandle(store, Actor(role="thinker", seat="seat-2"))
    text, error = run(handle, "board_queue", id="T-0001", priority=5, notes="Mind the tests.")
    assert not error and "queued" in text
    assert "Mind the tests." in store.get("T-0001").notes
    text, error = run(
        handle,
        "board_split",
        id="T-0001",
        parts=[{"title": "a", "description": "x"}, {"title": "b", "description": "y"}],
    )
    assert not error and store.get("T-0001").kind == "group"
