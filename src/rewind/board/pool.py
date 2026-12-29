"""The worker pool: which models do the work, and how many seats each one gets.

The pool is a short list of ``{"id", "model", "seats"}`` entries kept in the board's store
(``meta`` key ``worker_pool``), so it survives restarts and can be changed while the board runs.
``model`` is a selector as the model dropdowns use it (``main:<model>`` or ``profile:<name>``);
an empty one means "the role's own default". With no entries the board falls back to
``[board] seats`` generic seats.

Each entry gets stable seat names, ``<id>-1`` … ``<id>-N``. An entry's id never changes when its
neighbours are added or removed, so a seat that is mid-task keeps its name and its model while
the list is edited around it.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from rewind.board.models import BoardError

META_KEY = "worker_pool"
MAX_ENTRY_SEATS = 32
MAX_TOTAL_SEATS = 64
MAX_ENTRIES = 16
_ID = re.compile(r"^[a-z][a-z0-9]{0,11}$")


@dataclass(frozen=True)
class PoolEntry:
    id: str
    model: str
    seats: int

    def to_json(self) -> dict[str, Any]:
        return {"id": self.id, "model": self.model, "seats": self.seats}


def parse(raw: object) -> list[PoolEntry]:
    """Check a list from the UI (or the store) and fill in missing ids. Raises ``BoardError``."""
    if not isinstance(raw, list):
        raise BoardError("worker pool must be a list")
    items: list[Any] = list(raw)  # type: ignore[arg-type]
    if len(items) > MAX_ENTRIES:
        raise BoardError(f"at most {MAX_ENTRIES} models in the worker pool")
    taken: set[str] = set()
    for item in items:
        if isinstance(item, dict):
            given: Any = item.get("id")  # type: ignore[union-attr]
            if isinstance(given, str):
                taken.add(given)
    entries: list[PoolEntry] = []
    used: set[str] = set()
    for position, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            raise BoardError(f"worker pool entry {position} must be an object")
        data: dict[str, Any] = item  # type: ignore[assignment]
        model = data.get("model", "")
        seats = data.get("seats", 1)
        if not isinstance(model, str):
            raise BoardError(f"worker pool entry {position}: model must be a selector ID")
        if isinstance(seats, bool) or not isinstance(seats, int):
            raise BoardError(f"worker pool entry {position}: seats must be a whole number")
        if not 1 <= seats <= MAX_ENTRY_SEATS:
            raise BoardError(f"worker pool entry {position}: seats must be 1 to {MAX_ENTRY_SEATS}")
        entry_id = data.get("id")
        if entry_id is None or entry_id == "":
            entry_id = _fresh_id(taken | used)
        if not isinstance(entry_id, str) or not _ID.match(entry_id):
            raise BoardError(f"worker pool entry {position}: bad id {entry_id!r}")
        if entry_id in used:
            raise BoardError(f"worker pool entry {position}: duplicate id {entry_id!r}")
        used.add(entry_id)
        entries.append(PoolEntry(entry_id, model, seats))
    if sum(e.seats for e in entries) > MAX_TOTAL_SEATS:
        raise BoardError(f"at most {MAX_TOTAL_SEATS} worker seats in total")
    return entries


def _fresh_id(taken: Iterable[str]) -> str:
    seen = set(taken)
    number = 1
    while f"m{number}" in seen:
        number += 1
    return f"m{number}"


def load(text: str) -> list[PoolEntry]:
    """The stored pool. A damaged value means no pool, never a crashed scheduler."""
    if not text:
        return []
    try:
        return parse(json.loads(text))
    except (ValueError, BoardError):
        return []


def dump(entries: list[PoolEntry]) -> str:
    return json.dumps([e.to_json() for e in entries])


def slots(entries: list[PoolEntry]) -> list[tuple[str, str]]:
    """Every seat the pool asks for, as ``(seat name, model selector)``."""
    return [(f"{e.id}-{n}", e.model) for e in entries for n in range(1, e.seats + 1)]
