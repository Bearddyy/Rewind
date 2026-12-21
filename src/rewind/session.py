"""Append-only session log and the context view projected from it.

The log never loses anything. A :class:`CutEntry` removes the *tail* of the view
from one entry onwards and appends replacement entries; that is the only way the
view changes other than appending. Because cuts only ever touch the end of the
context, everything before the cut stays byte-identical and prompt-cacheable.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, TypeAdapter

from rewind.messages import (
    AssistantMessage,
    Frozen,
    Message,
    ToolMessage,
    new_id,
)


class Usage(Frozen):
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached_tokens: int | None = None
    prompt_ms: float | None = None
    completion_ms: float | None = None


class MessageEntry(Frozen):
    type: Literal["message"] = "message"
    id: str
    message: Message
    usage: Usage | None = None
    tags: tuple[str, ...] = ()


class CutEntry(Frozen):
    type: Literal["cut"] = "cut"
    id: str
    cut_from: str
    """Id of the first view entry removed; it and everything after it go."""
    replacement: tuple[MessageEntry, ...]
    reason: str


Entry = Annotated[MessageEntry | CutEntry, Field(discriminator="type")]
_ENTRY: TypeAdapter[Entry] = TypeAdapter(Entry)

EntryListener = Callable[[Entry], None]


class Session:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self._entries: list[Entry] = []
        self._view: list[MessageEntry] = []
        self._index: dict[str, int] = {}
        self._listeners: list[EntryListener] = []
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)

    @classmethod
    def load(cls, path: Path) -> Session:
        session = cls()
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    session._apply(_ENTRY.validate_json(line))
        session.path = path
        return session

    @classmethod
    def fork(cls, entries: Sequence[MessageEntry], path: Path | None = None) -> Session:
        """A session whose context starts as ``entries``; only later entries go to ``path``."""
        session = cls(path)
        for entry in entries:
            session._apply(entry)
        return session

    # -- reading -------------------------------------------------------------

    @property
    def entries(self) -> Sequence[Entry]:
        return self._entries

    @property
    def view(self) -> Sequence[MessageEntry]:
        return self._view

    def messages(self) -> list[Message]:
        return [entry.message for entry in self._view]

    def __contains__(self, entry_id: object) -> bool:
        return entry_id in self._index

    def index(self, entry_id: str) -> int:
        try:
            return self._index[entry_id]
        except KeyError:
            raise KeyError(f"{entry_id} is not in the current context") from None

    def get(self, entry_id: str) -> MessageEntry:
        return self._view[self.index(entry_id)]

    def subscribe(self, listener: EntryListener) -> None:
        self._listeners.append(listener)

    # -- writing -------------------------------------------------------------

    def append(
        self,
        message: Message,
        *,
        usage: Usage | None = None,
        tags: tuple[str, ...] = (),
        entry_id: str | None = None,
    ) -> MessageEntry:
        """Add a message; ``entry_id`` if its id was handed out before (a tool's result)."""
        entry = MessageEntry(id=entry_id or new_id(), message=message, usage=usage, tags=tags)
        self._commit(entry)
        return entry

    def cut(
        self,
        cut_from: str,
        replacement: Sequence[Message | MessageEntry] = (),
        *,
        reason: str,
        tags: tuple[str, ...] = ("synthetic",),
    ) -> CutEntry:
        """Remove ``cut_from`` and everything after it, then append ``replacement``.

        Replacement items that are already entries keep their id (used to re-append
        kept steps unchanged); bare messages get a fresh id and ``tags``.
        """
        start = self.index(cut_from)
        kept_ids = {e.id for e in self._view[:start]}
        entries: list[MessageEntry] = []
        for item in replacement:
            entry = (
                item
                if isinstance(item, MessageEntry)
                else MessageEntry(id=new_id(), message=item, tags=tags)
            )
            if entry.id in kept_ids or any(e.id == entry.id for e in entries):
                raise ValueError(f"duplicate entry id {entry.id} in cut replacement")
            entries.append(entry)
        cut = CutEntry(id=new_id(), cut_from=cut_from, replacement=tuple(entries), reason=reason)
        self._commit(cut)
        return cut

    def _commit(self, entry: Entry) -> None:
        self._apply(entry)
        if self.path is not None:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(entry.model_dump_json() + "\n")
        for listener in self._listeners:
            listener(entry)

    def _apply(self, entry: Entry) -> None:
        match entry:
            case MessageEntry():
                if entry.id in self._index:
                    raise ValueError(f"duplicate entry id {entry.id}")
                self._index[entry.id] = len(self._view)
                self._view.append(entry)
            case CutEntry():
                start = self.index(entry.cut_from)
                for removed in self._view[start:]:
                    del self._index[removed.id]
                del self._view[start:]
                for kept in entry.replacement:
                    self._index[kept.id] = len(self._view)
                    self._view.append(kept)
        self._entries.append(entry)


@dataclass(frozen=True)
class Step:
    """An assistant message plus the tool results that answer it."""

    assistant: MessageEntry
    results: tuple[MessageEntry, ...]

    @property
    def message(self) -> AssistantMessage:
        message = self.assistant.message
        assert isinstance(message, AssistantMessage)
        return message

    @property
    def entries(self) -> tuple[MessageEntry, ...]:
        return (self.assistant, *self.results)


def step_at(view: Sequence[MessageEntry], index: int) -> Step | None:
    """The step whose assistant message is at ``index``, if that is one."""
    if not isinstance(view[index].message, AssistantMessage):
        return None
    end = index + 1
    while end < len(view) and isinstance(view[end].message, ToolMessage):
        end += 1
    return Step(view[index], tuple(view[index + 1 : end]))


def step_end(view: Sequence[MessageEntry], index: int) -> int:
    """Index just past the step (or single message) starting at ``index``."""
    end = index + 1
    if isinstance(view[index].message, AssistantMessage):
        while end < len(view) and isinstance(view[end].message, ToolMessage):
            end += 1
    return end


def previous_step(view: Sequence[MessageEntry], before: int) -> Step | None:
    """The step immediately before view index ``before``, if one ends there."""
    index = before - 1
    while index >= 0 and isinstance(view[index].message, ToolMessage):
        index -= 1
    if index < 0:
        return None
    step = step_at(view, index)
    if step is None or index + 1 + len(step.results) != before:
        return None
    return step
