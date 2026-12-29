from __future__ import annotations

import sqlite3
from pathlib import Path

from rewind.board.models import ROLES, Actor
from rewind.board.store import SCHEMA, Store
from rewind.board.tools import (
    BoardCreate,
    BoardHandle,
    BoardSplit,
    BoardUpdate,
    CreateParams,
    Part,
    SplitParams,
    UpdateParams,
)

HUMAN = Actor(role="human")


def test_custom_roles_and_model_updates(tmp_path: Path) -> None:
    store = Store(tmp_path / "board.sqlite")
    task = store.create(HUMAN, title="Custom", role="researcher", model="selector-a")
    assert ROLES == ("orchestrator", "thinker", "worker")
    assert (task.role, task.model) == ("researcher", "selector-a")

    updated = store.update(HUMAN, task.id, model="selector-b", title=None)
    assert updated.model == "selector-b"
    assert updated.title == "Custom"
    cleared = store.update(HUMAN, task.id, model=None)
    assert cleared.model is None


def test_split_inherits_overrides_and_can_clear_parent_model() -> None:
    store = Store(":memory:")
    parent = store.create(HUMAN, title="Parent", model="parent-model")
    parts = store.split(
        HUMAN,
        parent.id,
        [
            {"title": "Inherited"},
            {"title": "Override", "model": "part-model"},
            {"title": "Cleared", "model": None},
        ],
    )
    assert [part.model for part in parts] == ["parent-model", "part-model", None]


def test_board_tools_pass_models_and_explicit_null_clears() -> None:
    store = Store(":memory:")
    handle = BoardHandle(store, HUMAN)
    BoardCreate(handle).act(
        CreateParams(title="Created", description="Details", model="create-model")
    )
    created = store.list()[0]
    assert created.model == "create-model"

    BoardUpdate(handle).act(UpdateParams(id=created.id, model=None, description=None))
    updated = store.get(created.id)
    assert updated.model is None
    assert updated.description == "Details"

    split = BoardSplit(handle).act(
        SplitParams(
            id=created.id,
            parts=[
                Part(title="One", description="First"),
                Part(title="Two", description="Second", model="part-model"),
            ],
        )
    )
    assert "Split" in split
    assert [part.model for part in store.children(created.id)] == [None, "part-model"]


def test_existing_database_model_column_migration_is_idempotent(tmp_path: Path) -> None:
    path = tmp_path / "old.sqlite"
    db = sqlite3.connect(path)
    db.executescript(SCHEMA.replace("    model TEXT,\n", ""))
    db.close()

    Store(path).dispose()
    Store(path).dispose()
    db = sqlite3.connect(path)
    columns = {row[1] for row in db.execute("PRAGMA table_info(tasks)")}
    db.close()
    assert "model" in columns
