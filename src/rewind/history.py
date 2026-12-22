"""What the user sees: the context plus everything rewinds removed, folded in place.

The session log keeps every entry a cut removed. :class:`Timeline` replays the
log into a list of messages and :class:`Fold` items: each fold holds what one
cut removed (including earlier folds it swallowed), sitting where it was, and is
followed by whatever the cut put in its place. The messages at the top level are
exactly the current context.

A reflection the model declined is left out entirely: it changed nothing.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from rewind.messages import estimate_tokens
from rewind.session import CutEntry, Entry, MessageEntry, Session, TokenRatio

REFLECTION_TAG = "reflection"


@dataclass
class Fold:
    id: str
    reason: str
    saved: int
    """Tokens the cut took out of the context (removed minus replacement), estimated and
    calibrated to the model's real counts (:class:`~rewind.session.TokenRatio`)."""
    messages: int
    """Context messages removed (the engine's own question and answer not counted)."""
    items: list[Item] = field(default_factory=list["Item"])

    def to_json(self) -> dict[str, Any]:
        return {
            "type": "fold",
            "id": self.id,
            "reason": self.reason,
            "saved": self.saved,
            "messages": self.messages,
            "items": [item_json(i) for i in self.items],
        }

    def entries(self) -> Iterator[MessageEntry]:
        for item in self.items:
            if isinstance(item, Fold):
                yield from item.entries()
            else:
                yield item


type Item = MessageEntry | Fold


def item_json(item: Item) -> dict[str, Any]:
    return item.to_json() if isinstance(item, Fold) else item.model_dump(mode="json")


def _counted(entry: MessageEntry) -> int:
    return 0 if REFLECTION_TAG in entry.tags else estimate_tokens(entry.message)


class Timeline:
    def __init__(self) -> None:
        self.items: list[Item] = []
        self.saved = 0
        """Tokens the context is smaller by, for every cut so far."""
        self.unsent = 0
        """Prompt tokens never sent: each request since a cut would have carried what it
        removed, so every request adds :attr:`saved` as it stood then."""
        self._tokens = TokenRatio()

    @classmethod
    def of(cls, session: Session) -> Timeline:
        timeline = cls()
        for entry in session.entries:
            timeline.apply(entry)
        return timeline

    def apply(self, entry: Entry) -> Fold | None:
        """Add one log entry; for a cut, return the fold it made (if any)."""
        self._tokens.feed(entry)
        if isinstance(entry, MessageEntry):
            self.items.append(entry)
            if entry.usage is not None and entry.usage.prompt_tokens:
                self.unsent += max(0, self.saved)  # this reply's request went out without it
            return None
        return self._cut(entry)

    def _cut(self, cut: CutEntry) -> Fold | None:
        start = next(
            i
            for i, item in enumerate(self.items)
            if isinstance(item, MessageEntry) and item.id == cut.cut_from
        )
        if cut.reason.startswith("reflect-"):
            del self.items[start:]  # a declined or cancelled reflection: nothing changed
            return None
        while start > 0 and isinstance(self.items[start - 1], Fold):
            start -= 1  # earlier folds right before the cut lie in the removed stretch too
        tail, self.items = self.items[start:], self.items[:start]
        kept = {e.id: e for e in cut.replacement}
        removed = [
            item
            for item in tail
            if isinstance(item, Fold) or kept.get(item.id) != item  # unchanged entries stay
        ]
        before = sum(_counted(i) for i in tail if isinstance(i, MessageEntry))
        saved = self._tokens(before - sum(estimate_tokens(e.message) for e in cut.replacement))
        fold = None
        if removed:
            count = sum(
                1 for i in removed if isinstance(i, MessageEntry) and REFLECTION_TAG not in i.tags
            )
            fold = Fold(cut.id, cut.reason, saved, count, removed)
            self.items.append(fold)
        self.items.extend(cut.replacement)
        self.saved += saved
        return fold

    def folds(self) -> list[Fold]:
        """Top-level folds, oldest first."""
        return [i for i in self.items if isinstance(i, Fold)]

    def to_json(self) -> list[dict[str, Any]]:
        return [item_json(i) for i in self.items]
