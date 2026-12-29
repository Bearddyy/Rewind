"""``rewind board``: run the task board from a project folder.

    rewind board "Build a markdown-to-HTML converter"   quiet: the orchestrator plans and decides
    rewind board                                         chat with the orchestrator while it runs
    rewind board status                                  what's on the board
    rewind board watch                                   follow every agent live (another terminal)
    rewind board answer 3 "use sqlite"                   answer a question the board asked you

State lives in ``<project>/.rewind/``; running it again carries on where it stopped.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import signal
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from rewind import copilot, theme
from rewind.board import prompts
from rewind.board.config import BoardConfig, ConfigError
from rewind.board.gitops import WorkspaceError, build_workspace, init_repo
from rewind.board.models import TERMINAL, Actor, BoardError
from rewind.board.runtime import AgentRuntime, RewindRuntime, RunRequest
from rewind.board.scheduler import (
    ModeChanged,
    Scheduler,
    SchedulerEvent,
    SeatEnded,
    SeatStarted,
)
from rewind.board.store import Store
from rewind.board.tools import BoardHandle, line
from rewind.config import Settings

HUMAN = Actor(role="human")
Out = Callable[[str], None]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rewind board",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "words",
        nargs="*",
        help='a brief to build (quiet mode), or "status", "watch", or "answer N text"',
    )
    parser.add_argument(
        "--history", type=int, default=6, help="watch: entries to show from each agent first"
    )
    parser.add_argument("--cwd", type=Path, help="the project folder (default: current)")
    parser.add_argument("--model", help="model for every role without its own (default: Rewind's)")
    parser.add_argument("--base-url", help="OpenAI-compatible base URL")
    parser.add_argument("--seats", type=int, help="agents working at once")
    parser.add_argument("--test-cmd", help="run in a worker's branch before it merges")
    parser.add_argument("--base-branch", help="branch the work merges into (default: main)")
    parser.add_argument(
        "--no-worktrees", action="store_true", help="everyone works in the project folder"
    )
    parser.add_argument(
        "--init-git", action="store_true", help="make the folder a git repo if it isn't one"
    )
    return parser


def paint(text: str, colour: str) -> str:
    return theme.paint(text, colour)


class Reporter:
    """Prints what the board is doing, one line at a time."""

    def __init__(self, out: Out) -> None:
        self.out = out

    def event(self, event: SchedulerEvent) -> None:
        match event:
            case SeatStarted(seat=seat, task=task):
                what = task.role if task.kind == "work" else task.kind
                self.out(f"{paint('▸', theme.CYAN)} {seat}  {task.id} ({what})  {task.title}")
            case SeatEnded(seat=seat, task_id=task_id, outcome=outcome):
                bad = outcome in ("failed", "timed_out", "stalled", "escalated")
                mark = paint("!", theme.ACCENT_INK) if bad else paint("·", theme.MUTED)
                self.out(f"{mark} {seat}  {task_id}  {outcome}")
            case ModeChanged(mode=mode) if mode != "normal":
                self.out(paint(f"  design review: {mode}", theme.ACCENT_INK))
            case ModeChanged():
                self.out(paint("  back to normal", theme.MUTED))
            case _:
                pass

    def question(self, store: Store) -> None:
        for question in store.questions():
            self.out(
                paint(f"? question {question.id}", theme.ACCENT_INK)
                + f" ({question.task_id}): {question.text}\n"
                f'  answer with: rewind board answer {question.id} "..."'
            )


def table(store: Store) -> list[str]:
    tasks = store.list()
    rows = [line(t) for t in tasks if t.status not in TERMINAL]
    done = [t for t in tasks if t.status in TERMINAL]
    rows += [paint(line(t), theme.MUTED) for t in done[-8:]]
    return rows or ["(empty)"]


def _summary(store: Store) -> str:
    counts = store.counts()
    return ", ".join(f"{n} {status}" for status, n in sorted(counts.items())) or "nothing"


async def prepare(
    args: argparse.Namespace, out: Out
) -> tuple[Path, BoardConfig, Settings, Store] | None:
    project = (args.cwd or Path.cwd()).resolve()
    try:
        config = BoardConfig.load(project)
    except ConfigError as exc:
        out(paint(f"[error] {exc}", theme.ACCENT_INK))
        return None
    updates = {
        key: value
        for key, value in (
            ("seats", args.seats),
            ("test_cmd", args.test_cmd),
            ("base_branch", args.base_branch),
            ("worktrees", False if args.no_worktrees else None),
        )
        if value is not None
    }
    config.board = config.board.model_copy(update=updates)
    settings = Settings.from_env()
    main = settings.main
    if args.model:
        main = replace(main, model=args.model)
    if args.base_url:
        main = replace(main, base_url=args.base_url)
    try:
        settings, main = await copilot.with_default(
            replace(settings, profiles={**settings.profiles, "main": main}), main
        )
    except (copilot.NoModel, copilot.CopilotError) as exc:
        out(paint(f"[error] {exc}", theme.ACCENT_INK))
        return None
    return (
        project,
        config,
        settings,
        Store(project / ".rewind" / "board.sqlite"),
    )


async def run_board(
    args: argparse.Namespace,
    *,
    out: Out = print,
    runtime: AgentRuntime | None = None,
    read: Callable[[str], str] = input,
) -> int:
    words: list[str] = list(args.words)
    if words[:1] in (["status"], ["answer"], ["watch"]):
        return await light(args, words, out)
    prepared = await prepare(args, out)
    if prepared is None:
        return 1
    project, config, settings, store = prepared
    reporter = Reporter(out)
    try:
        if (
            config.board.worktrees
            and args.init_git
            and await init_repo(project, config.board.base_branch)
        ):
            out(f"made {project} a git repo on {config.board.base_branch}")
        workspace = build_workspace(config, project)
        await workspace.start(store)  # check the project now, before anything goes on the board
        runtime = runtime or RewindRuntime(project / ".rewind" / "home")
        scheduler = Scheduler(
            store, config, settings, runtime, project=project, workspace=workspace
        )
        scheduler.subscribe(reporter.event)
        store.subscribe(
            lambda action, _task: reporter.question(store) if action == "asked_human" else None
        )
        if words:
            scheduler.brief(" ".join(words))
            return await quiet(scheduler, store, reporter, out)
        return await chat(scheduler, store, config, settings, runtime, project, reporter, out, read)
    except WorkspaceError as exc:
        out(paint(f"[error] {exc}", theme.ACCENT_INK))
        return 1
    finally:
        store.dispose()


async def light(args: argparse.Namespace, words: list[str], out: Out) -> int:
    """status, answer and watch: they only read or write the board, so they need no model."""
    project = (args.cwd or Path.cwd()).resolve()
    if words[0] == "watch":
        from rewind.board.watch import Follower

        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        with contextlib.suppress(NotImplementedError, RuntimeError):
            loop.add_signal_handler(signal.SIGINT, stop.set)
        await Follower(project, out, history=args.history).run(stop)
        return 0
    store = Store(project / ".rewind" / "board.sqlite")
    try:
        if words[0] == "answer":
            return answer(store, words[1:], out)
        out(f"{_summary(store)}\n" + "\n".join(table(store)))
        Reporter(out).question(store)
        return 0
    finally:
        store.dispose()


async def quiet(scheduler: Scheduler, store: Store, reporter: Reporter, out: Out) -> int:
    """No chat: the orchestrator plans and decides; run until nothing is left to do."""
    loop = asyncio.get_running_loop()
    with contextlib.suppress(NotImplementedError, RuntimeError):
        loop.add_signal_handler(signal.SIGINT, scheduler.stop)
    result = await scheduler.run(until_idle=True)
    out(f"\n{_summary(store)}")
    if result.stopped:
        out("Stopped. Run `rewind board` again to carry on.")
        return 130
    if result.waiting_for_human:
        reporter.question(store)
        out("Then run `rewind board` again to carry on.")
        return 2
    left = [t for t in store.list() if t.status not in TERMINAL]
    if left:
        out(paint("Stuck: nothing can run, and nobody was asked.", theme.ACCENT_INK))
        out("\n".join(line(t) for t in left))
        return 1
    return 0


async def chat(
    scheduler: Scheduler,
    store: Store,
    config: BoardConfig,
    settings: Settings,
    runtime: AgentRuntime,
    project: Path,
    reporter: Reporter,
    out: Out,
    read: Callable[[str], str],
) -> int:
    """Talk to the orchestrator; the other agents work in the background."""
    selector = store.get_meta("orchestrator_model") or None
    role = config.resolve("orchestrator", settings, project, selector)
    role = replace(role, system_prompt=role.system_prompt + prompts.CHAT_ORCHESTRATOR_NOTE)
    sessions = project / ".rewind" / "sessions"
    sessions.mkdir(parents=True, exist_ok=True)
    path = sessions / "chat.jsonl"
    agent = runtime.open(
        RunRequest(
            role=role,
            handle=BoardHandle(
                store,
                Actor(role="orchestrator"),
                validator=lambda role, model: config.validate_task(role, settings, model),
            ),
            cwd=project,
            session_path=path,
            reload_session=path.is_file(),
        )
    )
    runner = asyncio.create_task(scheduler.run(until_idle=False))
    out(
        "Tell the orchestrator what to build. /board shows the board, "
        "/answer N text answers a question, /quit leaves."
    )
    try:
        while True:
            try:
                text = (await asyncio.to_thread(read, "> ")).strip()
            except EOFError:
                break
            if not text:
                continue
            if text in ("/quit", "/exit", "/q"):
                break
            if text == "/board":
                out(f"{_summary(store)}\n" + "\n".join(table(store)))
            elif text.startswith("/answer"):
                answer(store, text.split()[1:], out)
            elif text == "/help":
                out("/board  /answer N text  /quit")
            else:
                out(await agent.send(text))
    finally:
        scheduler.stop()
        await runner
        await agent.aclose()
    return 0


def answer(store: Store, words: list[str], out: Out) -> int:
    if len(words) < 2 or not words[0].isdigit():
        out('usage: rewind board answer N "your answer"')
        return 1
    try:
        store.answer(HUMAN, int(words[0]), " ".join(words[1:]))
    except BoardError as exc:
        out(paint(f"[error] {exc}", theme.ACCENT_INK))
        return 1
    out(f"Answered {words[0]}.")
    return 0


def board_main(argv: list[str]) -> int:
    args = build_parser().parse_args(argv)
    try:
        return asyncio.run(run_board(args))
    except KeyboardInterrupt:
        sys.stdout.write(theme.reset() + "\n")
        return 130
