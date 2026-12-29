"""``rewind board watch``: follow what every agent on the board is doing, as it does it.

Reads the session logs under ``<project>/.rewind/sessions/`` (they are written as the agents
work, so this can run in another terminal, before, during or after a run).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

from rewind import theme
from rewind.board.store import Store

REASONING_CHARS = 280
TEXT_CHARS = 700
ARGS_CHARS = 320
RESULT_CHARS = 600
RESULT_LINES = 10
PALETTE = (theme.CYAN, "#ffff55", "#55ff55", "#ff55ff", "#ffaa55", "#55aaff")


def _clip(text: str, chars: int, lines: int = 99) -> str:
    kept = text.strip().splitlines()
    shown = "\n".join(kept[:lines])
    if len(shown) > chars:
        shown = shown[:chars].rstrip() + " …"
    elif len(kept) > lines:
        shown += " …"
    return shown.replace("\n", "\n      ")


def _text(parts: Any) -> str:
    if isinstance(parts, str):
        return parts
    texts: list[str] = []
    for piece in cast(list[Any], parts):
        if isinstance(piece, dict):
            part = cast(dict[str, Any], piece)
            if part.get("type") == "text":
                texts.append(str(part.get("text", "")))
    return "\n".join(texts)


def render(raw: str) -> list[str]:
    """The lines to show for one session-log line (empty for what isn't worth showing)."""
    try:
        loaded: Any = json.loads(raw)
    except json.JSONDecodeError:
        return []
    if not isinstance(loaded, dict):
        return []
    entry = cast(dict[str, Any], loaded)
    if entry.get("type") == "cut":
        return [theme.paint("  ⟲ rewound", theme.MUTED)]
    found: Any = entry.get("message")
    if not isinstance(found, dict):
        return []
    message = cast(dict[str, Any], found)
    role = message.get("role")
    out: list[str] = []
    if role == "assistant":
        if message.get("reasoning"):
            out.append(
                theme.paint("  ░ " + _clip(message["reasoning"], REASONING_CHARS, 3), theme.MUTED)
            )
        if message.get("content"):
            out.append("  " + _clip(_text(message["content"]), TEXT_CHARS))
        for call in cast(list[dict[str, Any]], message.get("tool_calls") or []):
            args = _clip(str(call.get("arguments", "")), ARGS_CHARS, 4)
            out.append(f"  {theme.paint('▸ ' + str(call.get('name')), theme.CYAN)} {args}")
    elif role == "tool":
        mark = theme.paint("  ✗ ", theme.ACCENT_INK) if message.get("is_error") else "  ← "
        body = _clip(_text(message.get("content", [])), RESULT_CHARS, RESULT_LINES)
        out.append(f"{mark}{theme.paint(body, theme.MUTED)}")
    elif role == "user":
        out.append(
            theme.paint("  ▒ " + _clip(_text(message.get("content", [])), TEXT_CHARS, 6), theme.FG)
        )
    return out


class Follower:
    def __init__(self, project: Path, out: Callable[[str], None], *, history: int = 6) -> None:
        self.directory = project / ".rewind" / "sessions"
        self.out = out
        self.history = history
        self.store = Store(project / ".rewind" / "board.sqlite")
        self.offsets: dict[Path, int] = {}
        self.pending: dict[Path, str] = {}
        self.colours: dict[Path, str] = {}
        self.last_counts = ""
        self.last_label: Path | None = None

    def label(self, path: Path) -> str:
        stem = path.stem
        if stem.startswith("T-"):
            try:
                task = self.store.get(stem.rsplit("-", 1)[0])
                return f"{stem} ({task.role if task.kind == 'work' else task.kind}) {task.title}"
            except ValueError:
                pass
        return stem

    def poll(self) -> None:
        counts = ", ".join(f"{n} {s}" for s, n in sorted(self.store.counts().items()))
        if counts != self.last_counts:
            self.last_counts = counts
            self.out(theme.paint(f"━━ board: {counts or 'empty'}", theme.ACCENT))
        if not self.directory.is_dir():
            return
        for path in sorted(self.directory.glob("*.jsonl"), key=lambda p: p.stat().st_mtime):
            first = path not in self.offsets
            size = path.stat().st_size
            offset = self.offsets.get(path, 0)
            if size <= offset:
                continue
            with path.open("rb") as handle:
                handle.seek(offset)
                data = handle.read(size - offset).decode("utf-8", errors="replace")
            self.offsets[path] = size
            text = self.pending.pop(path, "") + data
            lines = text.split("\n")
            if not text.endswith("\n"):
                self.pending[path] = lines.pop()
            lines = [ln for ln in lines if ln.strip()]
            skipped = 0
            if first and self.history >= 0 and len(lines) > self.history:
                skipped = len(lines) - self.history
                lines = lines[-self.history :]
            colour = self.colours.setdefault(path, PALETTE[len(self.colours) % len(PALETTE)])
            shown = [ln for raw in lines for ln in render(raw)]
            if not shown:
                continue
            if self.last_label != path:
                self.out(theme.paint(f"── {self.label(path)}", colour))
                self.last_label = path
            if skipped:
                self.out(theme.paint(f"  … {skipped} earlier entries", theme.MUTED))
            for ln in shown:
                self.out(ln)

    async def run(self, stop: asyncio.Event, interval: float = 0.3) -> None:
        try:
            while not stop.is_set():
                self.poll()
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(stop.wait(), interval)
        finally:
            self.store.dispose()
