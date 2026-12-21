"""read_tool_output: an earlier tool result again, in full.

Clipped output was saved whole; trimmed and rewound results are still in the log
(it keeps everything). Their ids are shown where that happened: the clip note,
the trimmed stand-in, the rewind note's list of removed calls.
"""

from __future__ import annotations

import re

from pydantic import Field

from rewind.messages import AssistantMessage, ToolMessage, joined_text
from rewind.session import CutEntry, MessageEntry, Session
from rewind.tools.base import Tool, ToolContext, ToolParams, ToolResult

MAX_LINES = 200
MAX_CHARS = 20_000
MAX_LINE_CHARS = 2_000


class ReadToolOutputParams(ToolParams):
    id: str = Field(
        description="The result's id, as shown where its output was clipped, trimmed or rewound."
    )
    start_line: int = Field(default=1, ge=1, description="First line to return.")
    max_lines: int | None = Field(
        default=None, ge=1, description=f"How many lines to return (at most {MAX_LINES})."
    )
    pattern: str | None = Field(
        default=None,
        description="Only lines matching this regular expression (case-insensitive), numbered.",
    )
    context: int = Field(
        default=0,
        ge=0,
        le=50,
        description="With pattern: lines to show before and after each match.",
    )


class ReadToolOutput(Tool[ReadToolOutputParams]):
    name = "read_tool_output"
    description = (
        "Read an earlier tool result again, in full: one that was clipped, trimmed or rewound "
        "out of the context (its id is shown where that happened). Page with start_line and "
        "max_lines, or search with pattern (and context for the lines around each match)."
    )

    async def run(self, args: ReadToolOutputParams, ctx: ToolContext) -> ToolResult:
        found = find_result(ctx.session, args.id.strip().strip('"[]'))
        if isinstance(found, str):
            return ToolResult.error(found)
        saved = ctx.data_dir / "outputs" / f"{found.tool_call_id}.log"
        text = saved.read_text(errors="replace") if saved.is_file() else joined_text(found.content)
        lines = [
            line if len(line) <= MAX_LINE_CHARS else line[:MAX_LINE_CHARS] + " …[line clipped]"
            for line in text.splitlines()
        ]
        if not lines:
            return ToolResult.text("[empty output]")
        limit = min(args.max_lines or MAX_LINES, MAX_LINES)
        if args.pattern:
            return ToolResult.text(
                _search(lines, args.pattern, args.context, args.start_line, limit)
            )
        return ToolResult.text(_page(lines, args.start_line, limit))


def find_result(session: Session, result_id: str) -> ToolMessage | str:
    """The tool result with this id as it first went in (before any trim), or why not.

    The log holds every entry ever made: trimmed stand-ins reuse the id inside a
    cut, so the first top-level entry with it is the original.
    """
    entries: list[MessageEntry] = []
    for entry in session.entries:
        entries.extend(entry.replacement if isinstance(entry, CutEntry) else (entry,))
    match = next((e for e in entries if e.id == result_id), None)
    if match is None:
        return (
            f"No tool result with id {result_id!r}: ids are shown where output was clipped, "
            "trimmed or rewound."
        )
    message = match.message
    if isinstance(message, ToolMessage):
        return message
    if isinstance(message, AssistantMessage) and message.tool_calls:
        calls = {c.id for c in message.tool_calls}
        ids: list[str] = []
        for e in entries:
            if (
                isinstance(e.message, ToolMessage)
                and e.message.tool_call_id in calls
                and e.id not in ids
            ):
                ids.append(e.id)
        return f"{result_id} is a step, not a result; its results: {', '.join(ids) or 'none'}."
    return f"{result_id} is not a tool result."


def _page(lines: list[str], start_line: int, limit: int) -> str:
    first = start_line - 1
    if first >= len(lines):
        return f"[the output has {len(lines)} lines]"
    shown: list[str] = []
    size = 0
    for line in lines[first : first + limit]:
        if shown and size + len(line) + 1 > MAX_CHARS:
            break
        shown.append(line)
        size += len(line) + 1
    end = first + len(shown)
    body = "\n".join(shown)
    if first > 0 or end < len(lines):
        body += f"\n[lines {first + 1}-{end} of {len(lines)}"
        body += f"; start_line={end + 1} for more]" if end < len(lines) else "]"
    return body


def _search(lines: list[str], pattern: str, context: int, start_line: int, limit: int) -> str:
    try:
        regex = re.compile(pattern, re.IGNORECASE)
    except re.error:
        regex = re.compile(re.escape(pattern), re.IGNORECASE)
    first = start_line - 1
    hits = [i for i in range(first, len(lines)) if regex.search(lines[i])]
    if not hits:
        return f"[no lines match {pattern!r}; the output has {len(lines)} lines]"
    groups: list[list[int]] = []
    for i in hits:
        low, high = max(first, i - context), min(len(lines) - 1, i + context)
        if groups and low <= groups[-1][1] + 1:
            groups[-1][1] = max(groups[-1][1], high)
        else:
            groups.append([low, high])
    out: list[str] = []
    size = 0
    last = first - 1
    for low, high in groups:
        if out:
            out.append("--")
        for i in range(low, high + 1):
            row = f"{i + 1}: {lines[i]}"
            if len(out) >= limit or (out and size + len(row) + 1 > MAX_CHARS):
                more = sum(1 for h in hits if h > last)
                return "\n".join(out) + (
                    f"\n[{len(hits)} matching lines; {more} more after line {last + 1}: "
                    f"start_line={last + 2} for them]"
                )
            out.append(row)
            size += len(row) + 1
            last = i
    return "\n".join(out) + f"\n[{len(hits)} matching lines of {len(lines)}]"
