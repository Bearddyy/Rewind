"""The ``board_*`` tools agents use to read and change the board.

There are no role checks in here. A role can do what its tool list lets it do: the list
comes from the config file (``roles.py`` turns it into a ``ToolSet``). A tool only enforces
what's true of the task itself: ``board_block`` and ``board_done`` act on the agent's own task.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import Field

from rewind.board.models import (
    DEFAULT_PRIORITY,
    TERMINAL,
    Actor,
    BoardError,
    Role,
    Status,
    Task,
)
from rewind.board.store import Store
from rewind.tools.base import Tool, ToolContext, ToolParams, ToolResult

LIST_LIMIT = 60


@dataclass
class BoardHandle:
    """The board as one agent sees it: the store, who they are and what they did."""

    store: Store
    actor: Actor
    done: bool = False
    """The agent said it finished its task (the runtime then merges and completes it)."""
    blocked: bool = False
    """The agent put its own task behind another one."""
    escalated: bool = False
    log: list[str] = field(default_factory=list[str])
    validator: Callable[[str, str | None], None] | None = None
    """Optional config-aware validation for role/model changes made by agents."""

    def validate_task(self, role: str, model: str | None) -> None:
        if self.validator is not None:
            self.validator(role, model or None)

    @property
    def own(self) -> str:
        if not self.actor.task_id:
            raise BoardError("you have no task of your own; name the task in `id`")
        return self.actor.task_id


def line(task: Task) -> str:
    flags = [task.status, task.role if task.kind == "work" else task.kind, f"p{task.priority}"]
    if task.parent_id:
        flags.append(f"under {task.parent_id}")
    waiting = [b for b in task.blocked_by]
    text = f"{task.id} [{', '.join(flags)}] {task.title}"
    if waiting and task.status not in TERMINAL:
        text += f"  (waits for {', '.join(waiting)})"
    return text


def describe(store: Store, task: Task) -> str:
    out = [line(task)]
    if task.description:
        out.append(f"\n{task.description}")
    if task.files:
        out.append(f"\nFiles: {', '.join(task.files)}")
    if task.target_id:
        out.append(f"\nAbout: {task.target_id}")
    open_ones = {t.id for t in store.blocking(task.id)}
    if task.blocked_by:
        out.append(
            "\nBlocked by: "
            + ", ".join(f"{b}{'' if b in open_ones else ' (finished)'}" for b in task.blocked_by)
        )
    kids = store.children(task.id)
    if kids:
        out.append("\nSubtasks:\n" + "\n".join(f"  {line(k)}" for k in kids))
    if task.notes:
        out.append(f"\nNotes:\n{task.notes}")
    if task.summary:
        out.append(f"\nResult: {task.summary}")
    if task.resume_summary:
        out.append(f"\nWhere it was left: {task.resume_summary}")
    if task.error:
        out.append(f"\nLast error: {task.error}")
    return "".join(out)


class BoardTool[P: ToolParams](Tool[P], register=False):
    """A tool bound to one agent's view of the board.

    Never in Rewind's global registry: it needs a handle, so ``roles.build_toolset`` makes it.
    """

    def __init_subclass__(cls, *, register: bool = False, **kwargs: Any) -> None:
        super().__init_subclass__(register=False, **kwargs)

    def __init__(self, handle: BoardHandle) -> None:
        self.handle = handle

    @property
    def store(self) -> Store:
        return self.handle.store

    @property
    def actor(self) -> Actor:
        return self.handle.actor

    async def run(self, args: P, ctx: ToolContext) -> ToolResult:
        try:
            return ToolResult.text(self.act(args))
        except BoardError as exc:
            return ToolResult.error(str(exc))

    def act(self, args: P) -> str:
        raise NotImplementedError


# -- reading -------------------------------------------------------------------------------------


class ListParams(ToolParams):
    status: list[Status] | None = Field(default=None, description="Only these statuses.")
    role: Role | None = Field(default=None, description="Only tasks for this role.")
    parent_id: str | None = Field(default=None, description="Only subtasks of this task.")


class BoardList(BoardTool[ListParams]):
    name = "board_list"
    description = (
        "List tasks on the board, most urgent first (lower priority number runs first). "
        "Check here before adding a task, so you don't duplicate one."
    )

    def act(self, args: ListParams) -> str:
        tasks = self.store.list(status=args.status, role=args.role, parent_id=args.parent_id)
        if not tasks:
            return "No tasks."
        shown = tasks[:LIST_LIMIT]
        more = (
            f"\n…and {len(tasks) - LIST_LIMIT} more; narrow with status or parent_id."
            if (len(tasks) > LIST_LIMIT)
            else ""
        )
        return "\n".join(line(t) for t in shown) + more


class GetParams(ToolParams):
    id: str = Field(description="A task id, like T-0007.")


class BoardGet(BoardTool[GetParams]):
    name = "board_get"
    description = "Read one task in full: description, files, blockers, subtasks, notes, result."

    def act(self, args: GetParams) -> str:
        return describe(self.store, self.store.get(args.id))


# -- adding and editing --------------------------------------------------------------------------


class CreateParams(ToolParams):
    title: str = Field(description="One line, imperative: what is to be done.")
    description: str = Field(
        description="What to do and what done looks like. Whoever picks it up has none of "
        "your context: include exact file names, commands and behaviours asked for, what you "
        "saw and why it matters."
    )
    role: Role = Field(default="worker", description="Who should do it.")
    model: str | None = Field(
        default=None,
        description=(
            "Leave empty: the first free worker takes the task, on whatever model it runs. "
            "Only set a model selector ID to pin this task to that model."
        ),
    )
    parent_id: str | None = Field(default=None, description="The task this is part of.")
    files: list[str] = Field(
        default_factory=list[str],
        description="Files to read or change (paths to be created too): saves searching.",
    )
    priority: int = Field(
        default=DEFAULT_PRIORITY, description="Lower runs first. 100 is normal; 10 is urgent."
    )
    queue: bool = Field(
        default=False,
        description="true: skip review and queue it now. Leave false unless you were told to.",
    )


class BoardCreate(BoardTool[CreateParams]):
    name = "board_create"
    description = (
        "Add a task to the board. This is how you report anything outside your own task: "
        "don't fix it yourself, post it. New tasks are proposed and get reviewed before they run."
    )

    def act(self, args: CreateParams) -> str:
        self.handle.validate_task(args.role, args.model)
        task = self.store.create(
            self.actor,
            title=args.title,
            description=args.description,
            role=args.role,
            model=args.model,
            parent_id=args.parent_id,
            files=args.files,
            priority=args.priority,
            status="queued" if args.queue else "proposed",
        )
        self.handle.log.append(f"created {task.id}")
        return f"Created {line(task)}"


class UpdateParams(ToolParams):
    id: str
    title: str | None = None
    description: str | None = Field(default=None, description="Replaces the description.")
    priority: int | None = None
    files: list[str] | None = Field(default=None, description="Replaces the file list.")
    parent_id: str | None = None
    role: Role | None = None
    model: str | None = Field(
        default=None,
        description="Model selector ID to pin the task to; null clears it (any free worker).",
    )


class BoardUpdate(BoardTool[UpdateParams]):
    name = "board_update"
    description = (
        "Reword a task, set its priority, link files, move it under another, or change its role."
    )

    def act(self, args: UpdateParams) -> str:
        current = self.store.get(args.id)
        role = args.role if args.role is not None else current.role
        model = args.model if "model" in args.model_fields_set else current.model
        self.handle.validate_task(role, model)
        changes = args.model_dump(exclude={"id"}, exclude_none=True)
        if "model" in args.model_fields_set:
            changes["model"] = args.model
        if not changes:
            return "Nothing to change."
        return f"Updated {line(self.store.update(self.actor, args.id, **changes))}"


class NoteParams(ToolParams):
    text: str = Field(description="What to add.")
    id: str | None = Field(default=None, description="Defaults to your own task.")


class BoardNote(BoardTool[NoteParams]):
    name = "board_note"
    description = (
        "Add a remark to a task (yours by default). Notes are kept for whoever works on it next."
    )

    def act(self, args: NoteParams) -> str:
        task = self.store.note(self.actor, args.id or self.handle.own, args.text)
        return f"Noted on {task.id}."


class SetBlockersParams(ToolParams):
    id: str
    add: list[str] = Field(default_factory=list[str], description="Tasks it must wait for.")
    remove: list[str] = Field(default_factory=list[str], description="Blockers to drop.")


class BoardSetBlockers(BoardTool[SetBlockersParams]):
    name = "board_set_blockers"
    description = "Change which tasks another task waits for."

    def act(self, args: SetBlockersParams) -> str:
        task = self.store.get(args.id)
        if args.remove:
            task = self.store.unblock(self.actor, args.id, args.remove)
        if args.add:
            task = self.store.block(self.actor, args.id, args.add)
        return f"{line(task)}"


# -- review decisions ----------------------------------------------------------------------------


class QueueParams(ToolParams):
    id: str
    priority: int | None = Field(default=None, description="Set it now (lower runs first).")
    notes: str = Field(default="", description="Anything the worker should know.")


class BoardQueue(BoardTool[QueueParams]):
    name = "board_queue"
    description = "Approve a proposed task: it joins the queue (or waits, if blockers hold it)."

    def act(self, args: QueueParams) -> str:
        if args.notes:
            self.store.note(self.actor, args.id, args.notes)
        task = self.store.approve(self.actor, args.id, priority=args.priority)
        return f"Approved: {line(task)}"


class CloseParams(ToolParams):
    id: str
    reason: str = Field(description="Why: a duplicate, not needed, out of scope, …")


class BoardClose(BoardTool[CloseParams]):
    name = "board_close"
    description = (
        "Reject or drop a task that isn't finished. It stops blocking whatever waits on it."
    )

    def act(self, args: CloseParams) -> str:
        return f"Closed {line(self.store.close(self.actor, args.id, args.reason))}"


class Part(ToolParams):
    title: str
    description: str
    files: list[str] = Field(
        default_factory=list[str], description="Files this part reads or changes."
    )
    priority: int | None = None
    role: Role | None = None
    model: str | None = Field(
        default=None, description="Overrides the parent model; null clears it."
    )
    after: list[int] = Field(
        default_factory=list[int], description="Indexes of earlier parts this one waits for."
    )


class SplitParams(ToolParams):
    id: str
    parts: list[Part] = Field(description="At least two. Each must be one small task.")


class BoardSplit(BoardTool[SplitParams]):
    name = "board_split"
    description = (
        "Split a task that is really several. The parts are queued; the original becomes a "
        "group that completes when they all do."
    )

    def act(self, args: SplitParams) -> str:
        parent = self.store.get(args.id)
        parts: list[dict[str, Any]] = []
        for part in args.parts:
            role = part.role if part.role is not None else parent.role
            model = part.model if "model" in part.model_fields_set else parent.model
            self.handle.validate_task(role, model)
            data = part.model_dump(exclude_none=True)
            if "model" in part.model_fields_set:
                data["model"] = part.model
            parts.append(data)
        made = self.store.split(self.actor, args.id, parts)
        return f"Split {args.id} into:\n" + "\n".join(line(t) for t in made)


# -- the agent's own task ------------------------------------------------------------------------


class BlockParams(ToolParams):
    on: list[str] = Field(
        description="Tasks that must finish first (create them with board_create)."
    )
    where_i_am: str = Field(
        description="What you did so far and what you were about to do, so you can pick up from it."
    )


class BoardBlock(BoardTool[BlockParams]):
    name = "board_block"
    description = (
        "Put your own task behind other tasks and stop. Use it when you can't continue until "
        "something outside your task is done: create that task first, then block on it. You "
        "keep your place and carry on when it finishes."
    )

    def act(self, args: BlockParams) -> str:
        own = self.handle.own
        self.store.block(self.actor, own, args.on, reason=args.where_i_am[:200])
        self.store.save_resume(own, summary=args.where_i_am)
        self.handle.blocked = True
        return (
            f"{own} now waits for {', '.join(args.on)}. Stop now: reply with one short line. "
            "You'll be resumed when they're done."
        )


class DoneParams(ToolParams):
    summary: str = Field(description="What you did, and anything the next person should know.")


class BoardDone(BoardTool[DoneParams]):
    name = "board_done"
    description = "Say your own task is finished. Then stop: reply with one short line."

    def act(self, args: DoneParams) -> str:
        own = self.handle.own
        self.store.set_summary(own, args.summary)
        self.handle.done = True
        return f"Recorded as the result of {own}. Stop now."


class EscalateParams(ToolParams):
    reason: str = Field(description="What's wrong and what you tried.")


class BoardEscalate(BoardTool[EscalateParams]):
    name = "board_escalate"
    description = (
        "You can't do your task and no new task would fix it (it's unclear, contradicts "
        "itself, or you're stuck). The orchestrator is asked to sort it out. Then stop."
    )

    def act(self, args: EscalateParams) -> str:
        own = self.handle.own
        self.store.escalate(self.actor, own, args.reason)
        self.handle.escalated = True
        return f"Escalated {own} to the orchestrator. Stop now."


class ElevateParams(ToolParams):
    reason: str = Field(
        description="The decision you need: architecture, a design that conflicts with this "
        "task, or a change that reaches across the project."
    )


class BoardElevate(BoardTool[ElevateParams]):
    name = "board_elevate"
    description = (
        "Ask for a design review. Use it only when your task can't be done well without a "
        "bigger decision (not for ordinary problems: those are board_create or board_escalate). "
        "Other work pauses until it's decided. Then stop."
    )

    def act(self, args: ElevateParams) -> str:
        own = self.handle.own
        self.store.request_elevated(self.actor, own, args.reason)
        self.handle.escalated = True
        return f"Design review requested; {own} waits for it. Stop now."


class AnswerParams(ToolParams):
    question_id: int
    answer: str = Field(description="The decision, and what changed on the board because of it.")


class BoardAnswer(BoardTool[AnswerParams]):
    name = "board_answer"
    description = (
        "Answer a design review request. The task that asked is released with your answer."
    )

    def act(self, args: AnswerParams) -> str:
        self.store.answer(self.actor, args.question_id, args.answer)
        return f"Answered question {args.question_id}."


# -- the orchestrator's levers -------------------------------------------------------------------


class AskHumanParams(ToolParams):
    id: str = Field(description="The task the question holds up.")
    question: str


class BoardAskHuman(BoardTool[AskHumanParams]):
    name = "board_ask_human"
    description = (
        "Ask the human a question you can't settle yourself. The task waits for the answer. "
        "Use it last, after you've tried to resolve the problem on the board."
    )

    def act(self, args: AskHumanParams) -> str:
        task = self.store.ask_human(self.actor, args.id, args.question)
        return f"Asked. {task.id} waits for the answer."


class ForceParams(ToolParams):
    id: str
    status: Status
    why: str


class BoardForce(BoardTool[ForceParams]):
    name = "board_force"
    description = (
        "Set any task to any status, bypassing the usual order. For fixing the board by hand."
    )

    def act(self, args: ForceParams) -> str:
        return f"{line(self.store.force(self.actor, args.id, args.status, why=args.why))}"


BOARD_TOOLS: tuple[type[BoardTool[ToolParams]], ...] = (
    BoardList,  # type: ignore[assignment]
    BoardGet,  # type: ignore[assignment]
    BoardCreate,  # type: ignore[assignment]
    BoardUpdate,  # type: ignore[assignment]
    BoardNote,  # type: ignore[assignment]
    BoardSetBlockers,  # type: ignore[assignment]
    BoardQueue,  # type: ignore[assignment]
    BoardClose,  # type: ignore[assignment]
    BoardSplit,  # type: ignore[assignment]
    BoardBlock,  # type: ignore[assignment]
    BoardDone,  # type: ignore[assignment]
    BoardEscalate,  # type: ignore[assignment]
    BoardElevate,  # type: ignore[assignment]
    BoardAnswer,  # type: ignore[assignment]
    BoardAskHuman,  # type: ignore[assignment]
    BoardForce,  # type: ignore[assignment]
)
BOARD_TOOL_NAMES: tuple[str, ...] = tuple(t.name for t in BOARD_TOOLS)
