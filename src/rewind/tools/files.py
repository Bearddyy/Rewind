"""Built-in file tools: read, edit, write."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from pydantic import Field

from rewind.edits import EditError, Replacement, apply_edits
from rewind.messages import ImagePart, TextPart, image_media_type
from rewind.session import MessageEntry
from rewind.tools.base import FileTouch, Tool, ToolContext, ToolParams, ToolResult

READ_MAX_CHARS = 60_000
READ_MAX_LINES = 2_000


def format_read(text: str, start_line: int = 1, max_lines: int | None = None) -> str:
    lines = text.splitlines(keepends=True)
    total = len(lines)
    first = max(start_line, 1) - 1
    limit = min(max_lines or READ_MAX_LINES, READ_MAX_LINES)
    chunk = lines[first : first + limit]
    body = "".join(chunk)
    notes: list[str] = []
    if len(body) > READ_MAX_CHARS:
        body = body[:READ_MAX_CHARS]
        shown = body.count("\n")
        notes.append(f"[clipped at {READ_MAX_CHARS} characters, about line {first + shown}]")
    end = first + len(chunk)
    if first > 0 or end < total:
        notes.append(f"[lines {first + 1}-{end} of {total}; use start_line to read more]")
    if not text:
        return "[empty file]"
    return body + ("\n" if notes and not body.endswith("\n") else "") + "\n".join(notes)


class ReadParams(ToolParams):
    path: str = Field(description="File to read, absolute or relative to the working directory.")
    start_line: int = Field(default=1, ge=1, description="First line to return.")
    max_lines: int | None = Field(default=None, ge=1, description="How many lines to return.")


class Read(Tool[ReadParams]):
    name = "read"
    description = (
        "Read a text file (or view an image file). Returns the file's text exactly as it is, "
        "without line numbers."
    )

    async def run(self, args: ReadParams, ctx: ToolContext) -> ToolResult:
        path = ctx.resolve(args.path)
        if not path.is_file():
            return ToolResult.error(f"{args.path}: no such file")
        media_type = image_media_type(path)
        if media_type is not None:
            return ToolResult((TextPart(text=f"Image {args.path}"), ImagePart.from_path(path)))
        data = path.read_bytes()
        if b"\0" in data[:8192]:
            return ToolResult.error(f"{args.path}: binary file ({len(data)} bytes)")
        text = data.decode("utf-8", errors="replace")
        return ToolResult.text(format_read(text, args.start_line, args.max_lines))

    def touches(self, args: ReadParams) -> FileTouch | None:
        whole = args.start_line == 1 and args.max_lines is None
        return FileTouch(args.path, writes=False, whole=whole)


class EditParams(ToolParams):
    path: str = Field(description="File to edit.")
    edits: list[Replacement] = Field(
        min_length=1,
        description=(
            "Replacements, all matched against the file as it is now. Each old text must "
            "appear exactly once; copy it exactly, including indentation."
        ),
    )


class Edit(Tool[EditParams]):
    name = "edit"
    description = (
        "Edit a file by replacing exact text. Every old text must match the current file "
        "exactly once. Use write to create a file."
    )

    async def run(self, args: EditParams, ctx: ToolContext) -> ToolResult:
        path = ctx.resolve(args.path)
        if not path.is_file():
            return ToolResult.error(f"{args.path}: no such file; use write to create it")
        before = path.read_text(encoding="utf-8")
        try:
            after = apply_edits(before, args.edits)
        except EditError as exc:
            return ToolResult.error(f"{args.path}: {exc}. The file was not changed.")
        path.write_text(after, encoding="utf-8")
        count = len(args.edits)
        return ToolResult.text(f"Edited {args.path} ({count} change{'s' * (count != 1)}).")

    def touches(self, args: EditParams) -> FileTouch | None:
        return FileTouch(args.path, writes=True)

    async def rewind_note(self, removed: Sequence[MessageEntry]) -> str | None:
        paths: dict[str, None] = {}
        for _, args in self.calls_in(removed):
            paths[args.path] = None
        writer = Write()
        for _, args in writer.calls_in(removed):
            paths[args.path] = None
        if not paths:
            return None
        return "Files edited or written in the removed part (changes are still on disk): " + (
            ", ".join(paths)
        )


class WriteParams(ToolParams):
    path: str = Field(description="File to create or overwrite.")
    content: str = Field(description="Complete new content of the file.")


class Write(Tool[WriteParams]):
    name = "write"
    description = "Create a file, or replace a file's entire content. Creates parent directories."

    async def run(self, args: WriteParams, ctx: ToolContext) -> ToolResult:
        path: Path = ctx.resolve(args.path)
        existed = path.exists()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(args.content, encoding="utf-8")
        lines = args.content.count("\n") + (not args.content.endswith("\n") and bool(args.content))
        verb = "Overwrote" if existed else "Created"
        return ToolResult.text(f"{verb} {args.path} ({lines} lines).")

    def touches(self, args: WriteParams) -> FileTouch | None:
        return FileTouch(args.path, writes=True)
