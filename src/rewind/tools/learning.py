"""memory, skill_view and skill_manage: the model's notes and procedures.

Which of these the model sees depends on the chat's memory and skills modes
(see :mod:`rewind.learning`); the engine hides the rest.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from rewind.learning import (
    CATEGORY_HINTS,
    CHAR_LIMIT,
    Category,
    LearningError,
    MemoryStore,
    SkillStore,
)
from rewind.tools.base import Tool, ToolContext, ToolParams, ToolResult

_CATEGORIES = "; ".join(f"{name}: {hint}" for name, hint in CATEGORY_HINTS.items())


class MemoryParams(ToolParams):
    action: Literal["add", "replace", "remove"]
    category: Category = Field(description=_CATEGORIES)
    # old before text: with text first, the model garbles replace calls (old swallows text).
    old: str | None = Field(
        None, description="Part of the entry to replace or remove, unique to it."
    )
    text: str | None = Field(None, description="The entry (add, replace): one terse line.")


class Memory(Tool[MemoryParams]):
    name = "memory"
    description = (
        "Save a lasting fact for future sessions (shown in your system prompt from the next "
        f"one). Each category holds {CHAR_LIMIT} chars; when full, replace or remove first."
    )
    listed_on_rewind = False

    async def run(self, args: MemoryParams, ctx: ToolContext) -> ToolResult:
        store = MemoryStore(ctx.home, ctx.cwd)
        try:
            match args.action:
                case "add":
                    store.add(args.category, args.text or "")
                case "replace":
                    store.replace(args.category, args.old or "", args.text or "")
                case "remove":
                    store.remove(args.category, args.old or "")
        except LearningError as exc:
            return ToolResult.error(str(exc))
        return ToolResult.text(f"Saved. {args.category}: {store.size(args.category)}/{CHAR_LIMIT}")


class SkillViewParams(ToolParams):
    name: str
    file: str | None = Field(None, description="A file in the skill, e.g. references/api.md.")


class SkillView(Tool[SkillViewParams]):
    name = "skill_view"
    description = "Load a skill (or one of its files) before a task it covers."

    async def run(self, args: SkillViewParams, ctx: ToolContext) -> ToolResult:
        try:
            return ToolResult.text(SkillStore(ctx.home).view(args.name, args.file))
        except LearningError as exc:
            return ToolResult.error(str(exc))


class SkillManageParams(ToolParams):
    action: Literal["create", "patch", "write_file", "delete"]
    name: str = Field(description="lowercase-with-dashes")
    description: str | None = Field(None, description="create: one line, when to use it.")
    body: str | None = Field(None, description="create: the procedure, markdown.")
    old: str | None = Field(None, description="patch: exact text, found once.")
    new: str | None = Field(None, description="patch: its replacement.")
    file: str | None = Field(
        None,
        description="patch or write_file: references/, templates/ or scripts/ file. "
        "Omit to patch SKILL.md.",
    )
    content: str | None = Field(None, description="write_file: the file's full content.")


class SkillManage(Tool[SkillManageParams]):
    name = "skill_manage"
    description = (
        "Create or improve a skill: a reusable procedure for a class of task, with steps, "
        "pitfalls and why. View a skill before patching it; fix in place, don't duplicate."
    )
    listed_on_rewind = False

    async def run(self, args: SkillManageParams, ctx: ToolContext) -> ToolResult:
        store = SkillStore(ctx.home)
        try:
            match args.action:
                case "create":
                    store.create(args.name, args.description or "", args.body or "")
                case "patch":
                    if args.old is None or args.new is None:
                        raise LearningError("patch needs old and new")
                    store.patch(args.name, args.old, args.new, args.file)
                case "write_file":
                    store.write_file(args.name, args.file or "", args.content or "")
                case "delete":
                    store.delete(args.name)
        except LearningError as exc:
            return ToolResult.error(str(exc))
        return ToolResult.text(f"Done: {args.action} {args.name}.")
