"""The rewind tool: the model cuts finished work and noise out of its own context."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence

from pydantic import Field

from rewind.messages import (
    AssistantMessage,
    Message,
    ToolCall,
    ToolMessage,
    UserMessage,
    estimate_tokens,
    joined_text,
    new_id,
    text_parts,
)
from rewind.session import Entry, MessageEntry, previous_step, step_end
from rewind.tools.base import Tool, ToolContext, ToolParams, ToolResult, ToolSet

MENU_LIMIT = 60
SUMMARY_TAG = "rewind-summary"
"""Tag on the reply a turn-ending rewind leaves in place of the removed work."""
MIN_PREFIX = 4
MENU_FOOTER = (
    "Pick the last thing to keep. A reply stays as is; don't repeat it in the summary.\n"
    'e.g. back to the plan: rewind(to=<the plan reply\'s id>, summary="Back to the plan.")'
)
"""Shown under the points list only; the rewind that follows removes it with the rest."""
MAX_LISTED_CALLS = 30
REPEAT_WARNING_AT = 3
KEY_TAG = "rewind-key:"
TRUST_LINE = (
    "Only context changed. Trust the summary; don't redo the work unless something contradicts it."
)
CALLS_NOTE = "effects remain; read_tool_output(id) shows a result"
HINT_TAG = "rewind-hint"
TRIM_TAG = "trim"
"""On a trim's own result: the work count starts again after it."""
"""On the engine's ``[Rewind.]`` hint messages: user-role, but not the user (see ``is_hint``)."""
HINT_PREFIX = "[Rewind.]"
TRIMMED = "[output removed from context, id {id}]"
"""A trimmed result's stand-in starts so; read_tool_output(id) brings the output back."""
THINKING_HEAD = 1700
THINKING_TAIL = 300
"""A kept rewind step keeps this much of its thinking, start and end, with "..." between."""


REWIND_TOOLS = frozenset({"rewind", "rewind_points", "rewind_turn"})
"""The rewind family: never hinted at, never listed in rewind notes."""

_TO = (
    "A point id from rewind_points() (it stays; everything after it goes), 'drop_work' "
    "(everything after the user's latest message), 'drop_last' (your previous tool step) or "
    "'trim_last' (the previous step's output only)."
)
SUMMARY_EXAMPLE = (
    "e.g. 'Added retry to fetch() in client.py. Tests: cd api && uv run pytest "
    "tests/test_client.py -> 12 passed.'"
)
_SUMMARY = (
    "Your only memory of what goes. Terse: results, facts you will need, what the user still "
    "wants. If you were asked to do or answer something, restate the answer. Your tool calls "
    "are listed for you, shortened; their results are not. Keep what you will need again, "
    f"such as commands and paths, {SUMMARY_EXAMPLE} For trim_last, what you need from the "
    "output, e.g. '47 passed; test_parse fails: KeyError id at parser.py:88'."
)
MIN_SAVING = 100
"""A rewind must free this many tokens more than its summary and note add, or it isn't made."""
SKIPPED = (
    "Not rewound: that would free ~{freed} tokens, but the summary and note add ~{added}. "
    "Nothing changed; carry on."
)


def saving(removed: Sequence[MessageEntry], replacement: Sequence[Message | MessageEntry]) -> int:
    """Estimated tokens a rewind frees: what goes, less what takes its place."""
    added = sum(
        estimate_tokens(m.message if isinstance(m, MessageEntry) else m) for m in replacement
    )
    return sum(estimate_tokens(e.message) for e in removed) - added


def is_hint(entry: MessageEntry) -> bool:
    """An engine hint: a user-role message the user didn't write, never a turn boundary."""
    return HINT_TAG in entry.tags


def before_hints(view: Sequence[MessageEntry], index: int) -> int:
    """``index``, moved back past any hint messages right before it."""
    while index > 0 and is_hint(view[index - 1]):
        index -= 1
    return index


def kept_thinking(reasoning: str | None) -> str | None:
    """The thinking a kept rewind step keeps: all of it, or its start and end."""
    if not reasoning or len(reasoning) <= THINKING_HEAD + THINKING_TAIL:
        return reasoning or None
    return f"{reasoning[:THINKING_HEAD]} ... {reasoning[-THINKING_TAIL:]}"


def _same(estimate: int) -> int:
    return estimate


def _skipped(
    freed: int, removed: Sequence[MessageEntry], tokens: Callable[[int], int] = _same
) -> ToolResult:
    """The result of a rewind not worth making (see ``MIN_SAVING``); ``tokens`` turns
    estimates into the real tokens shown (``Session.tokens``)."""
    added = sum(estimate_tokens(e.message) for e in removed) - freed
    text = SKIPPED.format(freed=tokens(freed + added), added=tokens(added))
    return ToolResult(text_parts(text), transient=True)


class RewindParams(ToolParams):
    to: str = Field(description=_TO)
    summary: str = Field(description=_SUMMARY)


class Rewind(Tool[RewindParams]):
    name = "rewind"
    description = (
        "Edit your context: keep a point, remove everything after it (your work, your replies, "
        "user messages) and leave your summary in its place. rewind_points() lists the points. "
        "Call it alone, except trim_last, which swaps the previous step's output for the "
        "summary and may go with your next call. Going back past the user's latest message "
        "ends your turn and the summary is your reply. Only context changes; files and "
        "processes stay as they are."
    )
    companions = ("rewind_points", "rewind_turn")

    async def run(self, args: RewindParams, ctx: ToolContext) -> ToolResult:
        return await self.rewind(args.to, args.summary, ctx, ctx.call)

    async def rewind(self, to: str, summary: str, ctx: ToolContext, call: ToolCall) -> ToolResult:
        """Do the rewind; ``call`` is how the rewinding call is kept in the context.

        One that would free less than it adds (``MIN_SAVING``) isn't made: the call
        gets a transient result, dropped once the model moves on.
        """
        to = to.strip()
        view = ctx.session.view
        current = ctx.session.index(ctx.step.id)
        if to in ("list", "list_all"):
            limit = None if to == "list_all" else MENU_LIMIT
            return ToolResult.text(points(view, current, limit, ctx.session.tokens))
        summary = summary.strip()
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
        step = ctx.step
        stop = cut <= turn_start(view, current)
        replacement = await rewound_step(
            ctx.tools,
            removed,
            step,
            call,
            summary,
            stop=stop,
            content=ctx.step_message.content,
            reasoning=ctx.step_message.reasoning,
            log=ctx.session.entries,
            tokens=ctx.session.tokens,
        )
        # Against not rewinding at all (a skipped rewind's own step is dropped too):
        if (freed := saving(removed, replacement)) < MIN_SAVING:
            return _skipped(freed, removed, ctx.session.tokens)

        async def apply() -> None:
            ctx.session.cut(removed[0].id, replacement, reason=f"rewind:{to}")

        ctx.after_step(apply)
        if stop:
            ctx.end_turn()
        return ToolResult.text("Rewinding.")

    def _trim(self, ctx: ToolContext, current: int, summary: str) -> ToolResult:
        """Swap the previous step's output for the summary.

        Like a rewind that carries on, the trimming step stays as the model made it
        (its thinking capped by ``kept_thinking``), with its result and any hint
        before it, so the model sees it trimmed the output itself.
        """
        view = ctx.session.view
        previous = previous_step(view, before_hints(view, current))
        if previous is None or not previous.results:
            return ToolResult.error("trim_last: there is no tool step right before this one.")
        result_ids = [e.id for e in previous.results]
        step = ctx.step
        # The summary goes in the first result only; the others point to it.
        stand_ins = [
            text_parts(
                f"{TRIMMED.format(id=rid)} {summary}"
                if n == 0
                else f"{TRIMMED.format(id=rid)} (summary above)"
            )
            for n, rid in enumerate(result_ids)
        ]
        placeholders = [ToolMessage(tool_call_id="", name="", content=c) for c in stand_ins]
        if (freed := saving(previous.results, placeholders)) < MIN_SAVING:
            return _skipped(freed, previous.results, ctx.session.tokens)
        size = ctx.session.tokens(sum(estimate_tokens(e.message) for e in previous.results))

        async def apply() -> None:
            session = ctx.session
            view = session.view
            first = session.index(result_ids[0])
            trimmed: list[MessageEntry] = []
            for entry_id, stand_in in zip(result_ids, stand_ins, strict=True):
                old = session.get(entry_id)
                message = old.message
                assert isinstance(message, ToolMessage)
                trimmed.append(
                    MessageEntry(
                        id=old.id,
                        message=message.model_copy(update={"content": stand_in}),
                        tags=(*old.tags, "trimmed"),
                    )
                )
            rest = [
                e.model_copy(update={"tags": (*e.tags, TRIM_TAG)})
                if isinstance(e.message, ToolMessage) and e.message.tool_call_id == ctx.call.id
                else e
                for e in view[first + len(result_ids) :]
            ]
            at = session.index(step.id) - first - len(result_ids)
            kept = rest[at]
            message = kept.message
            assert isinstance(message, AssistantMessage)
            thinking = kept_thinking(message.reasoning)
            if thinking != message.reasoning:
                rest[at] = kept.model_copy(
                    update={"message": message.model_copy(update={"reasoning": thinking})}
                )
            session.cut(view[first].id, [*trimmed, *rest], reason="trim")

        ctx.after_step(apply)
        return ToolResult.text(f"Trimmed: removed ~{size} tokens of output.\n{TRUST_LINE}")


class RewindPointsParams(ToolParams):
    all: bool = Field(
        default=False, description=f"Also list points older than the latest {MENU_LIMIT}."
    )


class RewindPoints(Tool[RewindPointsParams]):
    name = "rewind_points"
    description = (
        "List the points you can rewind to, with the context each would free. Use it whenever "
        "you are unsure what to rewind or how much it would save; then rewind(to=ID, "
        "summary=...)."
    )
    listed_on_rewind = False

    async def run(self, args: RewindPointsParams, ctx: ToolContext) -> ToolResult:
        view = ctx.session.view
        current = ctx.session.index(ctx.step.id)
        limit = None if args.all else MENU_LIMIT
        return ToolResult.text(points(view, current, limit, ctx.session.tokens))


class RewindTurnParams(ToolParams):
    to: str = Field(
        description="A point id from the check's list (it stays; everything after it goes) or "
        "'drop_work' (everything after the user's latest message)."
    )
    keep_reply: bool = Field(
        description="true: your reply's text stays as sent, after the summary; its thinking "
        "goes. false: the summary replaces the reply, so whatever the user needs from it must "
        "be in the summary."
    )
    summary: str = Field(description=_SUMMARY)


class RewindTurn(Tool[RewindTurnParams]):
    name = "rewind_turn"
    description = (
        "Only for the end-of-turn check, after your reply is sent: rewind the turn. "
        "Mid-turn, use rewind."
    )
    listed_on_rewind = False

    async def run(self, args: RewindTurnParams, ctx: ToolContext) -> ToolResult:
        # Mid-turn it means a plain rewind (keep_reply has nothing to keep): do that, and
        # keep it in the context as one, since the call says all a rewind needs.
        plain = {"to": args.to, "summary": args.summary}
        call = ToolCall(id=ctx.call.id, name="rewind", arguments=json.dumps(plain))
        return await Rewind().rewind(args.to, args.summary, ctx, call)


TURN_HOW = "rewind_turn(to=ID, keep_reply=..., summary=...)"
"""How the end-of-turn check's points list says to use a point."""


def points(
    view: Sequence[MessageEntry],
    current: int,
    limit: int | None,
    tokens: Callable[[int], int] = _same,
) -> str:
    """The rewind points list with its footer, as rewind_points() shows it."""
    listed = menu(view, current, limit, tokens=tokens)
    if listed.startswith("Rewind points"):
        listed += "\n" + MENU_FOOTER
    return listed


def turn_start(view: Sequence[MessageEntry], current: int) -> int:
    """View index of the user message that started the turn containing ``current``."""
    for index in range(current - 1, -1, -1):
        if isinstance(view[index].message, UserMessage) and not is_hint(view[index]):
            return index
    return -1


async def rewound_step(
    tools: ToolSet,
    removed: Sequence[MessageEntry],
    step: MessageEntry,
    call: ToolCall,
    summary: str,
    *,
    stop: bool,
    content: str = "",
    reasoning: str | None = None,
    log: Sequence[Entry] = (),
    tokens: Callable[[int], int] = _same,
) -> list[Message | MessageEntry]:
    """What replaces ``removed`` (and the rewinding step itself).

    The note is written in code: size removed, the tool calls removed (their
    results are what the summary stands for), any line a tool adds, and a
    warning if the same step keeps being rewound. Tools may also leave
    stand-ins, e.g. one python call holding all the code that ran.

    A rewind that ends the turn becomes a plain reply holding the summary, as if
    the agent had answered that way straight off. One that carries on stays as
    the model made it: its call (summary included) and its thinking
    (``kept_thinking``), after the hint that prompted it, if one did. Without
    them the model takes the rewind for something done to it, not by it.
    """
    hint = removed[-1] if removed and is_hint(removed[-1]) and not stop else None
    if hint is not None:
        removed = removed[:-1]
    notes: list[str] = []
    stand_ins: list[Message | MessageEntry] = []
    for tool in tools:
        note = await tool.rewind_note(removed)
        if note:
            notes.append(note)
        stand_ins.extend(await tool.rewind_replacement(removed))
    freed = tokens(sum(estimate_tokens(e.message) for e in removed))
    size = f"removed {len(removed)} message(s), ~{freed} tokens"
    calls = listed_calls(tools, removed)
    if calls:
        notes.insert(0, f"Calls removed ({CALLS_NOTE}): " + calls)
    key = _step_key(removed)
    tags: tuple[str, ...] = (f"{KEY_TAG}{key}",) if key else ()
    repeats = 1 + _count_tag(log, tags[0]) if tags else 1
    if repeats >= REPEAT_WARNING_AT:
        notes.append(
            f"Warning: you have rewound this same step {repeats} times. Don't repeat it unless "
            "something has changed."
        )
    if stop:
        engine_line = "\n".join([f"[Rewind. {size}.]", *notes])
        reply = AssistantMessage(content=f"{summary}\n\n{engine_line}")
        return [*stand_ins, MessageEntry(id=step.id, message=reply, tags=(SUMMARY_TAG, *tags))]
    kept_step = MessageEntry(
        id=step.id,
        message=AssistantMessage(
            content=content, reasoning=kept_thinking(reasoning), tool_calls=(call,)
        ),
        tags=step.tags,
    )
    lines = [f"Rewound: {size}.", *notes, TRUST_LINE]
    note_message = ToolMessage(
        tool_call_id=call.id, name=call.name, content=text_parts("\n".join(lines))
    )
    note_entry = MessageEntry(id=new_id(), message=note_message, tags=("synthetic", *tags))
    return [*stand_ins, *([hint] if hint else []), kept_step, note_entry]


def listed_calls(tools: ToolSet, removed: Sequence[MessageEntry]) -> str:
    """The removed tool calls in short form, each with its result's id, for the note.
    Failed and rewind calls are left out."""
    results = {e.message.tool_call_id: e.id for e in removed if isinstance(e.message, ToolMessage)}
    shown: list[str] = []
    for entry in removed:
        message = entry.message
        if not isinstance(message, AssistantMessage) or "invalid" in entry.tags:
            continue
        for call in message.tool_calls:
            tool = tools.get(call.name)
            if tool is None or call.name in REWIND_TOOLS or not tool.listed_on_rewind:
                continue
            described = _describe_call(call)
            if call.id in results:
                described += f" [{results[call.id]}]"
            if not shown or shown[-1] != described:
                shown.append(described)
    if len(shown) > MAX_LISTED_CALLS:
        more = len(shown) - MAX_LISTED_CALLS
        shown = [*shown[:MAX_LISTED_CALLS], f"+{more} more"]
    return "; ".join(shown)


def _step_key(removed: Sequence[MessageEntry]) -> str:
    """Identifies "the same work again": the first removed step's calls."""
    for entry in removed:
        message = entry.message
        if isinstance(message, AssistantMessage) and message.tool_calls:
            if all(c.name in REWIND_TOOLS for c in message.tool_calls):
                continue
            described = "; ".join(_describe_call(c) for c in message.tool_calls)
            return hashlib.sha1(described.encode()).hexdigest()[:12]
    return ""


def _count_tag(log: Sequence[Entry], tag: str) -> int:
    count = 0
    for entry in log:
        entries = (entry,) if isinstance(entry, MessageEntry) else entry.replacement
        count += sum(1 for e in entries if tag in e.tags)
    return count


def resolve_target(to: str, view: Sequence[MessageEntry], current: int) -> int | str:
    """View index of the first entry to remove, or an error message."""
    if to == "drop_work":
        users = [
            i
            for i in range(current)
            if isinstance(view[i].message, UserMessage) and not is_hint(view[i])
        ]
        if not users or users[-1] + 1 >= current:
            return "drop_work: there is no work since the user's last message to remove."
        return users[-1] + 1
    if to == "drop_last":
        before = before_hints(view, current)
        previous = previous_step(view, before)
        if previous is None or not previous.results:
            return "drop_last: there is no tool step right before this one."
        return before - len(previous.entries)
    if to == "all":
        return "to='all' is not supported; use 'drop_work', or rewind_points() to list points."
    matches = [i for i in range(current) if view[i].id == to]
    if not matches and len(to) >= MIN_PREFIX:
        matches = [i for i in range(current) if view[i].id.startswith(to)]
    if not matches:
        return f"{to!r} is not a rewind point. rewind_points() lists them."
    if len(matches) > 1:
        return f"{to!r} matches several points; give more of the id."
    index = matches[0]
    while isinstance(view[index].message, ToolMessage):
        index -= 1  # a tool result id means its whole step
    cut = step_end(view, index)
    if cut >= current:
        return f"Nothing comes after {to} to remove."
    return cut


def menu(
    view: Sequence[MessageEntry],
    current: int,
    limit: int | None,
    *,
    first: int = 0,
    how: str = "rewind(to=ID, summary=...)",
    tokens: Callable[[int], int] = _same,
) -> str:
    rows: list[str] = []
    for index in range(first, current):
        entry = view[index]
        if not isinstance(entry.message, UserMessage | AssistantMessage) or is_hint(entry):
            continue
        end = step_end(view, index)
        if end >= current:
            continue
        freed = tokens(sum(estimate_tokens(e.message) for e in view[end:current]))
        rows.append(f"{entry.id} | ~{freed} tokens | {describe(view, index)}")
    if not rows:
        return "No rewind points: there is nothing before this call that could be removed."
    hidden = 0
    if limit is not None and len(rows) > limit:
        hidden = len(rows) - limit
        rows = rows[-limit:]
    header = (
        f"Rewind points (id | context freed | what it is). {how} keeps the point and removes "
        "everything after it."
    )
    if hidden:
        header += f" {hidden} older points hidden; rewind_points(all=true) shows them."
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
                return f"{call.name}({_short(value, 150 if call.name == 'bash' else 50)})"
    return f"{call.name}()"


def _short(text: str, limit: int = 70) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."
