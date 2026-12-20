"""Edit episodes: a run of reads/edits/writes to one file, collapsed to its net change.

While the model works on one file, failed edits, re-reads and fix-up edits pile
up in context, and its picture of the file goes stale. When it moves on (another
file, any other tool, or a reply), the whole run is replaced by one canonical
edit computed from the file before and after, as if the model had made the right
edit first time. If the run read the whole file, a read of the final file follows;
after partial reads the edit's own text already shows the changed region.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from rewind.edits import EditError, apply_edits, canonical_edits
from rewind.messages import AssistantMessage, Message, ToolCall, ToolMessage, text_parts
from rewind.tools.files import READ_MAX_CHARS, EditParams, ReadParams, WriteParams, format_read

MAX_SNAPSHOT_BYTES = 2_000_000


@dataclass(frozen=True)
class Snapshot:
    text: str | None
    """File content, or None if the file does not exist."""
    usable: bool
    """False for directories, binary or very large files: such episodes never collapse."""


def snapshot(path: Path) -> Snapshot:
    if not path.exists():
        return Snapshot(None, True)
    if not path.is_file() or path.stat().st_size > MAX_SNAPSHOT_BYTES:
        return Snapshot(None, False)
    try:
        return Snapshot(path.read_text(encoding="utf-8"), True)
    except (UnicodeDecodeError, OSError):
        return Snapshot(None, False)


@dataclass
class Episode:
    path: Path
    display: str
    start_id: str
    before: Snapshot
    read_whole: bool = False
    """The model read the whole file during the episode."""
    wrote: bool = False

    def record(self, writes: bool, whole: bool = True) -> None:
        if writes:
            self.wrote = True
        elif whole:
            self.read_whole = True


def collapse(episode: Episode) -> list[Message] | None:
    """Canonical messages for the episode, or None to leave it as it is.

    Episodes that changed nothing are left alone: if every attempt failed, the
    model needs to see the errors or it would repeat the same attempt.
    """
    if not episode.wrote or not episode.before.usable:
        return None
    after = snapshot(episode.path)
    if not after.usable or after.text is None or after.text == episode.before.text:
        return None
    final = after.text
    before = episode.before.text
    call: ToolCall | None = None
    result = ""
    if before:
        edits = canonical_edits(before, final)
        try:
            exact = apply_edits(before, edits) == final
        except EditError:
            exact = False
        size = sum(len(e.old) + len(e.new) for e in edits)
        if exact and size < len(final):
            call = ToolCall.make("edit", EditParams(path=episode.display, edits=edits))
            result = f"Edited {episode.display} ({len(edits)} change{'s' * (len(edits) != 1)})."
    if call is None:
        call = ToolCall.make("write", WriteParams(path=episode.display, content=final))
        lines = final.count("\n") + (bool(final) and not final.endswith("\n"))
        verb = "Created" if before is None else "Overwrote"
        result = f"{verb} {episode.display} ({lines} lines)."
    messages: list[Message] = [
        AssistantMessage(tool_calls=(call,)),
        ToolMessage(tool_call_id=call.id, name=call.name, content=text_parts(result)),
    ]
    if episode.read_whole and len(final) <= READ_MAX_CHARS:
        read = ToolCall.make("read", ReadParams(path=episode.display))
        messages += [
            AssistantMessage(tool_calls=(read,)),
            ToolMessage(tool_call_id=read.id, name="read", content=text_parts(format_read(final))),
        ]
    return messages
