"""The rewind tool: the model cuts finished work and noise out of its own context."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Literal

from pydantic import Field

from rewind.messages import (
    AssistantMessage,
    Message,
    ToolCall,
    ToolMessage,
    UserMessage,
    estimate_tokens,
    joined_text,
    text_parts,
)
from rewind.session import MessageEntry, previous_step, step_end
from rewind.tools.base import Tool, ToolContext, ToolParams, ToolResult, ToolSet

MENU_LIMIT = 60
SUMMARY_TAG = "rewind-summary"
"""Tag on the reply a turn-ending rewind leaves in place of the removed work."""
MIN_PREFIX = 4
TRUST_LINE = (
    "Only your context changed: files, installs, processes and the python interpreter are as "
    "they were. The summary above is your memory of the removed part; trust it and carry on "
    "without re-checking unless something new contradicts it."
)


class RewindParams(ToolParams):
    to: str | None = Field(
        default=None,
        description=(
            "Where to go back to. A point id from the list (it stays; everything after it is "
            "removed); 'drop_work' to remove all work since the user's last message; "
            "'drop_last' to remove the previous tool step; 'trim_last' to keep the previous "
            "step's call but replace its output with your summary. Omit to list points."
        ),
    )
    then: Literal["auto", "stop", "continue"] = Field(
        default="auto",
        description=(
            "After rewinding: 'stop' ends your turn (nothing more to do), 'continue' keeps "
            "working. 'auto' stops when the rewind goes back past the message that started "
            "this turn, otherwise continues."
        ),
    )
    summary: str | None = Field(
        default=None,
        description=(
            "Required unless listing. Your only memory of what is removed: what was done and "
            "learned, exact facts you will need (paths, names, errors), changes made on disk "
            "or in the environment, what the user asked that still matters, next steps. For "
            "trim_last a few words are enough, e.g. 'succeeded'."
        ),
    )


class Rewind(Tool[RewindParams]):
    name = "rewind"
    description = (
        "Remove finished work, detours or output you no longer need from your own context, "
        "leaving your summary in its place. rewind() lists points; rewind(to=ID, summary=...) "
        "keeps that point and removes everything after it; drop_work and drop_last are one-call "
        "forms. Call these alone. trim_last replaces the previous step's output with your "
        "summary and may be called alongside your next tool call."
    )

    async def run(self, args: RewindParams, ctx: ToolContext) -> ToolResult:
        to = (args.to or "").strip()
        view = ctx.session.view
        current = ctx.session.index(ctx.step.id)
        if to in ("", "list_all"):
            return ToolResult.text(menu(view, current, None if to == "list_all" else MENU_LIMIT))
        summary = (args.summary or "").strip()
        if not summary:
            return ToolResult.error("summary is required (it is your memory of what is removed)")
        if to == "trim_last":
            return self._trim(ctx, current, summary)
        if len(ctx.step_message.tool_calls) > 1:
            return ToolResult.error(
                "rewind must be the only tool call in your response (except to='trim_last'). "
                "Nothing was removed."
            )
        cut = resolve_target(to, view, current)
        if isinstance(cut, str):
            return ToolResult.error(cut)
        removed = list(view[cut:current])
        call = ctx.call
        step = ctx.step
        stop = args.then == "stop" or (args.then == "auto" and cut <= turn_start(view, current))

        async def apply() -> None:
            replacement = await rewound_step(
                ctx.tools,
                removed,
                step,
                call,
                summary,
                to=to,
                stop=stop,
                content=ctx.step_message.content,
            )
            ctx.session.cut(removed[0].id, replacement, reason=f"rewind:{to}")

        ctx.after_step(apply)
        if stop:
            ctx.end_turn()
        return ToolResult.text("Rewinding.")

    def _trim(self, ctx: ToolContext, current: int, summary: str) -> ToolResult:
        view = ctx.session.view
        previous = previous_step(view, current)
        if previous is None or not previous.results:
            return ToolResult.error("trim_last: there is no tool step right before this one.")
        result_ids = [e.id for e in previous.results]
        call = ctx.call
        step = ctx.step

        async def apply() -> None:
            session = ctx.session
            view = session.view
            first = session.index(result_ids[0])
            trimmed: list[MessageEntry] = []
            for entry_id in result_ids:
                old = session.get(entry_id)
                message = old.message
                assert isinstance(message, ToolMessage)
                trimmed.append(
                    MessageEntry(
                        id=old.id,
                        message=ToolMessage(
                            tool_call_id=message.tool_call_id,
                            name=message.name,
                            content=text_parts(f"[output removed from context] {summary}"),
                            is_error=message.is_error,
                        ),
                        tags=(*old.tags, "trimmed"),
                    )
                )
            start = session.index(step.id)
            end = step_end(view, start)
            message = ctx.step_message
            others = tuple(c for c in message.tool_calls if c.id != call.id)
            current_step: list[MessageEntry] = []
            if others:
                current_step.append(
                    MessageEntry(
                        id=step.id,
                        message=AssistantMessage(
                            content=message.content, reasoning=message.reasoning, tool_calls=others
                        ),
                        tags=step.tags,
                    )
                )
                for entry in view[start + 1 : end]:
                    result = entry.message
                    if isinstance(result, ToolMessage) and result.tool_call_id != call.id:
                        current_step.append(entry)
            between = list(view[first + len(result_ids) : start])
            session.cut(
                view[first].id, [*trimmed, *between, *current_step, *view[end:]], reason="trim"
            )

        ctx.after_step(apply)
        return ToolResult.text("Trimmed.")


def turn_start(view: Sequence[MessageEntry], current: int) -> int:
    """View index of the user message that started the turn containing ``current``."""
    for index in range(current - 1, -1, -1):
        if isinstance(view[index].message, UserMessage):
            return index
    return -1


async def rewound_step(
    tools: ToolSet,
    removed: Sequence[MessageEntry],
    step: MessageEntry,
    call: ToolCall,
    summary: str,
    *,
    to: str,
    stop: bool,
    content: str = "",
) -> list[Message | MessageEntry]:
    """What replaces ``removed`` (and the rewinding step itself).

    The note is written in code: size removed, plus a line from each tool about
    what it did in the removed part (files edited, commands run, ...). Tools may
    also leave stand-ins, e.g. one python call holding all the code that ran.

    A rewind that ends the turn becomes a plain reply holding the summary, as if
    the agent had answered that way straight off. One that carries on keeps a
    short ``rewind(to=...)`` call; the summary goes in its result, not twice.
    """
    notes: list[str] = []
    stand_ins: list[Message | MessageEntry] = []
    for tool in tools:
        note = await tool.rewind_note(removed)
        if note:
            notes.append(note)
        stand_ins.extend(await tool.rewind_replacement(removed))
    size = (
        f"removed {len(removed)} message(s), about "
        f"{sum(estimate_tokens(e.message) for e in removed)} tokens"
    )
    if stop:
        engine_line = "\n".join([f"[Rewind. {size}.]", *notes])
        reply = AssistantMessage(content=f"{summary}\n\n{engine_line}")
        return [*stand_ins, MessageEntry(id=step.id, message=reply, tags=(SUMMARY_TAG,))]
    short_call = ToolCall(id=call.id, name=call.name, arguments=json.dumps({"to": to}))
    kept_step = MessageEntry(
        id=step.id,
        message=AssistantMessage(content=content, tool_calls=(short_call,)),
        tags=step.tags,
    )
    lines = [f"Rewound: {size}.", f"Summary: {summary}", *notes, TRUST_LINE]
    note_message = ToolMessage(
        tool_call_id=call.id, name=call.name, content=text_parts("\n".join(lines))
    )
    return [*stand_ins, kept_step, note_message]


def resolve_target(to: str, view: Sequence[MessageEntry], current: int) -> int | str:
    """View index of the first entry to remove, or an error message."""
    if to == "drop_work":
        users = [i for i in range(current) if isinstance(view[i].message, UserMessage)]
        if not users or users[-1] + 1 >= current:
            return "drop_work: there is no work since the user's last message to remove."
        return users[-1] + 1
    if to == "drop_last":
        previous = previous_step(view, current)
        if previous is None or not previous.results:
            return "drop_last: there is no tool step right before this one."
        return current - len(previous.entries)
    if to == "all":
        return "to='all' is not supported; use 'drop_work', or rewind() to list points."
    matches = [i for i in range(current) if view[i].id == to]
    if not matches and len(to) >= MIN_PREFIX:
        matches = [i for i in range(current) if view[i].id.startswith(to)]
    if not matches:
        return f"{to!r} is not a rewind point. Call rewind() to list them."
    if len(matches) > 1:
        return f"{to!r} matches several points; give more of the id."
    index = matches[0]
    while isinstance(view[index].message, ToolMessage):
        index -= 1  # a tool result id means its whole step
    cut = step_end(view, index)
    if cut >= current:
        return f"Nothing comes after {to} to remove."
    return cut


def menu(view: Sequence[MessageEntry], current: int, limit: int | None, *, first: int = 0) -> str:
    rows: list[str] = []
    for index in range(first, current):
        entry = view[index]
        if not isinstance(entry.message, UserMessage | AssistantMessage):
            continue
        end = step_end(view, index)
        if end >= current:
            continue
        freed = sum(estimate_tokens(e.message) for e in view[end:current])
        rows.append(f"{entry.id} | ~{freed} tokens | {describe(view, index)}")
    if not rows:
        return "No rewind points: there is nothing before this call that could be removed."
    hidden = 0
    if limit is not None and len(rows) > limit:
        hidden = len(rows) - limit
        rows = rows[-limit:]
    header = (
        "Rewind points (id | context freed | what it is). rewind(to=ID, summary=...) keeps the "
        "point and removes everything after it."
    )
    if hidden:
        header += f" {hidden} older points hidden; to='list_all' shows them."
    return "\n".join([header, *rows])


def describe(view: Sequence[MessageEntry], index: int) -> str:
    message = view[index].message
    if isinstance(message, UserMessage):
        return "user: " + _short(joined_text(message.content))
    assert isinstance(message, AssistantMessage)
    if not message.tool_calls:
        return "reply: " + _short(message.content)
    results = view[index + 1 : step_end(view, index)]
    failed = any(isinstance(r.message, ToolMessage) and r.message.is_error for r in results)
    calls = ", ".join(_describe_call(c) for c in message.tool_calls)
    return calls + (" [failed]" if failed else "")


def _describe_call(call: ToolCall) -> str:
    try:
        args: object = json.loads(call.arguments or "{}")
    except json.JSONDecodeError:
        return f"{call.name}(?)"
    if isinstance(args, dict):
        for value in args.values():  # pyright: ignore[reportUnknownVariableType]
            if isinstance(value, str) and value:
                return f"{call.name}({_short(value, 50)})"
    return f"{call.name}()"


def _short(text: str, limit: int = 70) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."
