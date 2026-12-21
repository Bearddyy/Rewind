"""Clipping of long tool output without losing failures in the middle."""

from __future__ import annotations

import re
from pathlib import Path

ERROR_LINE = re.compile(
    r"error|fail|fatal|exception|traceback|panic|denied|not found|warning|segfault|abort",
    re.IGNORECASE,
)


def clip_output(
    text: str,
    *,
    save_to: Path | None = None,
    ref: str | None = None,
    max_lines: int = 200,
    max_chars: int = 20_000,
    head: int = 40,
    tail: int = 80,
    max_error_lines: int = 30,
    max_line_chars: int = 2_000,
) -> str:
    """Return ``text`` unchanged if small; otherwise head + tail + error-looking
    lines from the omitted middle, with the full text saved to ``save_to``. With
    ``ref`` (the result's id), the note says how to read all of it."""
    lines = [
        line if len(line) <= max_line_chars else line[:max_line_chars] + " …[line clipped]"
        for line in text.splitlines()
    ]
    if len(lines) <= max_lines and sum(len(line) + 1 for line in lines) <= max_chars:
        return "\n".join(lines)
    if len(lines) <= head + tail:
        # Few but very long lines: fall back to a character clip.
        head, tail = max(1, len(lines) // 3), max(1, len(lines) // 3)
    middle = lines[head : len(lines) - tail]
    errors = [line for line in middle if ERROR_LINE.search(line)][:max_error_lines]
    where = ""
    if save_to is not None:
        save_to.parent.mkdir(parents=True, exist_ok=True)
        save_to.write_text(text, encoding="utf-8")
        where = f"; full output saved to {save_to}"
    if ref is not None:
        where = f'; read_tool_output("{ref}") reads all of it'
    out = [*lines[:head], f"… [{len(middle)} lines omitted{where}]"]
    if errors:
        out.append("[lines from the omitted part that look like errors or warnings:]")
        out.extend(errors)
        out.append("[end of those lines]")
    out.extend(lines[len(lines) - tail :])
    clipped = "\n".join(out)
    if len(clipped) > max_chars:
        clipped = clipped[: max_chars // 2] + "\n… [clipped] …\n" + clipped[-max_chars // 2 :]
    return clipped
