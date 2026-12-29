"""``rewind`` command: the full-screen TUI, or a plain line-based REPL / one-shot run."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import os
import signal
import sys
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from rewind import copilot, theme
from rewind.agents import ENDED, AgentEngineEvent, AgentStarted, AgentStatus, PoolEvent
from rewind.commands import HELP, Commands, parse_user_input
from rewind.config import THINKING_LEVELS, ModelProfile, Settings
from rewind.display import fold_why, short_args
from rewind.engine import (
    REFLECTION_TAG,
    Engine,
    EngineConfig,
    EngineEvent,
    Learned,
    Queued,
    Reflection,
    Review,
    Streaming,
    ToolFinished,
    ToolStarted,
)
from rewind.history import Fold, Timeline
from rewind.learning import MODES
from rewind.messages import (
    AssistantMessage,
    ToolMessage,
    UserMessage,
    joined_text,
)
from rewind.plugins import load_plugins
from rewind.session import CutEntry, Entry, MessageEntry, Session
from rewind.store import SessionInfo, SessionLocked, SessionStore
from rewind.tools.rewind import HINT_TAG, SUMMARY_TAG


def out(text: str = "") -> None:
    for line in text.splitlines() or [""]:
        sys.stdout.write(
            f"{theme.base()}{line}\x1b[K{theme.reset()}\n" if theme.enabled() else line + "\n"
        )
    sys.stdout.flush()


EXPAND_KEY = "Ctrl+O"


def fold_line(fold: Fold, *, hint: bool = True) -> str:
    why = fold_why(fold)
    sign = "-" if fold.saved >= 0 else "+"
    meta = f"  {fold.messages} msg · {sign}{abs(fold.saved)} tok · {why}"
    if hint:
        meta += f" · {EXPAND_KEY} or /rewound to expand"
    return theme.paint("⟲ Rewound.", theme.CYAN) + theme.paint(meta, theme.MUTED)


def show_fold(fold: Fold, depth: int = 0) -> None:
    """Print what a rewind removed, dimmed and indented."""
    pad = "  " * depth + "│ "

    def dim(text: str, colour: str = theme.MUTED) -> None:
        for line in text.splitlines() or [""]:
            out(theme.paint(pad + line[:200], colour))

    for item in fold.items:
        if isinstance(item, Fold):
            out("  " * depth + "│ " + fold_line(item, hint=False))
            show_fold(item, depth + 1)
            continue
        message = item.message
        if isinstance(message, UserMessage):
            engine = REFLECTION_TAG in item.tags or HINT_TAG in item.tags
            prefix = "// engine: " if engine else "> "
            dim(prefix + joined_text(message.content), theme.CYAN)
        elif isinstance(message, AssistantMessage):
            if message.reasoning:
                dim(f"░ thinking ({len(message.reasoning)} chars)")
            if message.content.strip():
                dim(message.content.strip(), theme.FG)
            for call in message.tool_calls:
                dim(f"▓▒░ {call.name} {short_args(call)}", theme.ACCENT)
        elif isinstance(message, ToolMessage):
            lines = joined_text(message.content).splitlines()
            dim(
                "\n".join(
                    ["    " + line for line in lines[:4]] + (["    …"] if len(lines) > 4 else [])
                )
            )


class Prompt:
    """The input line; lets background output print above it without wrecking it."""

    def __init__(self) -> None:
        self.active = False
        self.marker = ""

    def text(self) -> str:
        prompt = f"\n{self.marker}> "
        return f"{theme.base()}{prompt}" if theme.enabled() else prompt

    def above(self, text: str) -> None:
        if not self.active or not sys.stdout.isatty():
            out(text)
            return
        buffer = _line_buffer()
        sys.stdout.write("\r\x1b[K")
        out(text)
        sys.stdout.write(self.text().lstrip("\n") + buffer)
        sys.stdout.flush()

    def set_marker(self, marker: str) -> None:
        if marker == self.marker:
            return
        self.marker = marker
        if self.active and sys.stdout.isatty():
            sys.stdout.write("\r\x1b[K" + self.text().lstrip("\n") + _line_buffer())
            sys.stdout.flush()


def _line_buffer() -> str:
    try:
        import readline
    except ImportError:
        return ""
    return readline.get_line_buffer()


class Printer:
    def __init__(self, session: Session, prompt: Prompt) -> None:
        self.streamed = False  # the current reply's text has been printed as it came
        self.thinking = False
        self.timeline = Timeline.of(session)
        self.prompt = prompt

    def write_stream(self, text: str) -> None:
        if theme.enabled():
            text = text.replace("\n", f"\x1b[K{theme.reset()}\n{theme.base()}")
            sys.stdout.write(f"{theme.base()}{text}")
        else:
            sys.stdout.write(text)
        sys.stdout.flush()

    def end_stream(self) -> None:
        if self.streamed or self.thinking:
            sys.stdout.write(("\x1b[K" + theme.reset()) if theme.enabled() else "")
            sys.stdout.write("\n")
            sys.stdout.flush()
        self.streamed = self.thinking = False

    def on_entry(self, entry: Entry) -> None:
        fold = self.timeline.apply(entry)
        match entry:
            case MessageEntry(tags=tags) if REFLECTION_TAG in tags:
                pass  # the engine's end-of-turn question and its answer
            case MessageEntry(message=AssistantMessage() as message):
                streamed = self.streamed
                self.end_stream()
                if message.content.strip() and not streamed:
                    out()
                    out(message.content.strip())
            case CutEntry() if fold is not None:
                self.end_stream()
                self.rewound(fold)
                for kept in entry.replacement:
                    if SUMMARY_TAG in kept.tags and isinstance(kept.message, AssistantMessage):
                        self.prompt.above(theme.paint("⟲ ", theme.CYAN) + kept.message.content)
            case _:
                pass

    def rewound(self, fold: Fold) -> None:
        """The fold line, glitching for a moment as it lands."""
        line = fold_line(fold)
        if theme.enabled() and not self.prompt.active:
            label = "⟲ Rewound."
            for amount in (0.6, 0.35, 0.15):
                frame = theme.paint(theme.glitch(label, amount=amount), theme.ACCENT)
                sys.stdout.write(f"\r{theme.base()}{frame}\x1b[K")
                sys.stdout.flush()
                time.sleep(0.05)
            sys.stdout.write("\r\x1b[K")
        self.prompt.above(line)

    def expand(self, nth: int = 1) -> None:
        folds = self.timeline.folds()
        if not 1 <= nth <= len(folds):
            out(
                theme.paint(
                    "nothing rewound yet" if not folds else f"only {len(folds)}", theme.MUTED
                )
            )
            return
        fold = folds[-nth]
        out(fold_line(fold, hint=False))
        show_fold(fold)

    def on_event(self, event: EngineEvent) -> None:
        match event:
            case Reflection(state="started"):
                self.prompt.set_marker(theme.paint("░ ", theme.MUTED))
            case Reflection():
                self.prompt.set_marker("")
            case Learned(text=text):
                self.prompt.above(theme.paint(f"◆ {text}", theme.CYAN))
            case Review() | Queued():
                pass
            case Streaming(delta=delta):
                if delta.kind == "text":
                    text = delta.text
                    if not self.streamed:
                        self.write_stream("\n\n" if self.thinking else "\n")
                        self.streamed = True
                        text = text.lstrip("\n")
                    self.write_stream(text)
                elif delta.kind == "reasoning" and not self.thinking and not self.streamed:
                    self.thinking = True
                    self.write_stream(theme.paint("░ thinking…", theme.MUTED))
            case ToolStarted(call=call):
                out(
                    theme.paint(f"▓▒░ {call.name} ", theme.ACCENT)
                    + theme.paint(short_args(call), theme.MUTED)
                )
            case ToolFinished(result=result):
                lines = joined_text(result.content).splitlines()
                preview = lines[:3] + (["…"] if len(lines) > 3 else [])
                colour = theme.ACCENT_INK if result.is_error else theme.MUTED
                for line in preview:
                    out(theme.paint("    " + line[:160], colour))


async def finish_review(engine: Engine) -> None:
    """Let a running memory/skills review finish before exiting (up to two minutes)."""
    if engine.reviewing:
        out(theme.paint("░ finishing the memory/skills review…", theme.MUTED))
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(engine.settle(), 120)


def agent_printer(prompt: Prompt) -> Callable[[PoolEvent], None]:
    """Sub-agents in the CLI: one line when they start, call tools and end."""

    def show(event: PoolEvent) -> None:
        agent = event.agent
        tag = theme.paint(f"  {agent.id} │ ", theme.CYAN)
        match event:
            case AgentStarted():
                task = " ".join(agent.task.split())[:100]
                where = f" ← {agent.parent}" if agent.parent else ""
                prompt.above(tag + theme.paint(f"started{where}: {task}", theme.MUTED))
            case AgentEngineEvent(event=ToolStarted(call=call)):
                prompt.above(tag + theme.paint(f"{call.name} ", theme.ACCENT) + short_args(call))
            case AgentStatus() if agent.status in ENDED:
                later = (
                    " (its result goes to the agent with your next message)"
                    if agent.parent is None and agent.background and prompt.active
                    else ""
                )
                prompt.above(tag + theme.paint(f"{agent.status}{later}", theme.MUTED))
            case _:
                pass

    return show


def bind_keys() -> None:
    """Ctrl+O expands the last rewind (Ctrl+H is Backspace in many terminals)."""
    try:
        import readline
    except ImportError:
        return
    readline.parse_and_bind(r'"\C-o": "\C-a\C-k/rewound\n"')


DESCRIPTION = """\
Rewind. agent harness.

How it runs:
  rewind                 in a terminal: the full-screen TUI
  rewind "a prompt"      run one prompt, print plain text, exit (good for scripts and agents)
  rewind --plain         the line-based REPL, no full-screen UI
  ... | rewind           piped input or output: the line-based REPL, plain text

Other commands: `rewind web --help` (the web app), `rewind login copilot`."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rewind",
        description=DESCRIPTION,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("prompt", nargs="*", help="run this prompt, print the reply and exit")
    parser.add_argument(
        "--plain", action="store_true", help="the line-based REPL instead of the full-screen TUI"
    )
    parser.add_argument("--model", help="model id (default $REWIND_MODEL)")
    parser.add_argument("--base-url", help="OpenAI-compatible base URL (default $REWIND_BASE_URL)")
    parser.add_argument("--cwd", type=Path, help="working directory (default: current)")
    parser.add_argument(
        "--resume",
        nargs="?",
        const="latest",
        metavar="ID",
        help="continue a session: an id, an id prefix, or nothing for the latest",
    )
    parser.add_argument("--sessions", action="store_true", help="list sessions and exit")
    parser.add_argument(
        "--thinking",
        choices=THINKING_LEVELS,
        help="reasoning_effort to send (auto: none, the server's default)",
    )
    for name in ("memory", "skills"):
        parser.add_argument(
            f"--{name}",
            choices=MODES,
            help=f"{name}: learn (use and update), use (read only) or off "
            "(default: learn, or the resumed session's setting)",
        )
    return parser


def use_tui(args: argparse.Namespace) -> bool:
    """The TUI only for an interactive session in a real terminal."""
    return not args.prompt and not args.plain and sys.stdin.isatty() and sys.stdout.isatty()


def build_web_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rewind web", description="Rewind. web app")
    parser.add_argument("--host", default="127.0.0.1", help="bind address (0.0.0.0 for tailnet)")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--cwd", type=Path, default=Path.cwd(), help="default folder for new chats")
    parser.add_argument("--model", help="model id (default $REWIND_MODEL)")
    parser.add_argument("--base-url", help="OpenAI-compatible base URL (default $REWIND_BASE_URL)")
    return parser


def _profile(settings: Settings, args: argparse.Namespace) -> ModelProfile:
    main = settings.main
    if args.model:
        main = replace(main, model=args.model)
    if args.base_url:
        main = replace(main, base_url=args.base_url)
    return main


def list_sessions(store: SessionStore) -> None:
    for info in store.list()[:50]:
        out(f"{info.id}  {info.updated[:16].replace('T', ' ')}  {info.title or 'untitled'}")
        out(theme.paint(f"    {info.cwd}", theme.MUTED))


async def amain(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    main = _profile(settings, args)
    store = SessionStore(settings.data_dir)
    if args.sessions:
        list_sessions(store)
        return 0
    try:
        settings, main = await copilot.with_default(settings, main)
    except (copilot.NoModel, copilot.CopilotError) as exc:
        out(theme.paint(f"[error] {exc}", theme.ACCENT_INK))
        return 1
    if args.resume:
        try:
            info = store.find(args.resume)
        except KeyError as exc:
            out(theme.paint(f"[error] {exc.args[0]}", theme.ACCENT_INK))
            return 1
        cwd: Path = (args.cwd or Path(info.cwd)).resolve()
        keys = ("memory", "skills", "model", "thinking")
        changes = {k: getattr(args, k) for k in keys if getattr(args, k)}
        if changes:
            info = info.model_copy(update=changes)
            store.save(info)
    else:
        cwd = (args.cwd or Path.cwd()).resolve()
        info = store.create(
            cwd,
            memory=args.memory or "learn",
            skills=args.skills or "learn",
            model=args.model,
            thinking=args.thinking or "auto",
        )
    default = main  # the endpoint's own default; a chat may pick another model
    try:
        main = copilot.resolve(default, settings.data_dir, info.model)
    except copilot.CopilotError as exc:
        out(theme.paint(f"[error] {exc}", theme.ACCENT_INK))
        return 1
    try:
        lock = store.hold(info.id)
    except SessionLocked as exc:
        out(theme.paint(f"[error] {exc}", theme.ACCENT_INK))
        return 1
    try:
        return await _session_main(args, store, info, cwd, main, default, settings)
    finally:
        os.close(lock)


async def _session_main(
    args: argparse.Namespace,
    store: SessionStore,
    info: SessionInfo,
    cwd: Path,
    main: ModelProfile,
    default: ModelProfile,
    settings: Settings,
) -> int:
    load_plugins(cwd)
    session = store.open(info)
    engine = Engine(
        EngineConfig(
            model=main,
            cwd=cwd,
            home=settings.data_dir,
            profiles=settings.profiles,
            memory=info.memory,
            skills=info.skills,
            thinking=info.thinking,
            reflect=info.check,
        ),
        session=session,
    )
    commands = Commands(store, info, engine, default, settings)
    try:
        if use_tui(args):
            from rewind.tui.app import RewindApp

            await RewindApp(commands).run_async()
            return 0
        return await _plain(args, commands)
    finally:
        await engine.aclose()
        sys.stdout.write(theme.reset())


async def _plain(args: argparse.Namespace, commands: Commands) -> int:
    """The line-based REPL, or one prompt and out."""
    engine, cwd = commands.engine, commands.engine.config.cwd
    session = engine.session
    prompt = Prompt()
    printer = Printer(session, prompt)
    session.subscribe(printer.on_entry)
    engine.subscribe(printer.on_event)
    engine.agents.subscribe(agent_printer(prompt))
    if args.prompt:
        await engine.run(commands.titled(parse_user_input(" ".join(args.prompt), cwd)))
        await finish_review(engine)
        return 0
    info, main = commands.info, engine.config.model
    out(theme.banner())
    out(
        theme.paint(f"model {main.model} @ {main.base_url}   thinking {info.thinking}", theme.MUTED)
    )
    out(theme.paint(f"cwd {cwd}   session {info.id}", theme.MUTED))
    out(theme.paint(f"memory {info.memory}   skills {info.skills}", theme.MUTED))
    if session.view:
        out(theme.paint(f"resumed: {len(session.view)} messages in context", theme.CYAN))
    out(
        theme.paint(
            f"@file.png attaches an image · Ctrl+O shows what a rewind removed · {HELP}"
            " · Ctrl+D quits · Ctrl+C interrupts a turn",
            theme.MUTED,
        )
    )
    current: list[asyncio.Task[AssistantMessage]] = []

    def interrupt() -> None:
        if current and not current[0].done():
            current[0].cancel()
        else:
            out(theme.paint("(Ctrl+D or /exit to quit)", theme.MUTED))

    asyncio.get_running_loop().add_signal_handler(signal.SIGINT, interrupt)
    bind_keys()
    while True:
        prompt.active = True
        try:
            line = await asyncio.to_thread(input, prompt.text())
        except EOFError:
            await finish_review(engine)
            return 0
        finally:
            prompt.active = False
        if not line.strip():
            continue
        if line.strip() in ("/exit", "/quit"):
            await finish_review(engine)
            return 0
        command, _, rest = line.strip().partition(" ")
        if command == "/rewound":
            printer.expand(int(rest) if rest.strip().isdigit() else 1)
            continue
        notes = await commands.run(line)
        if notes is not None:
            for note in notes:
                out(note.painted())
            continue
        task = asyncio.create_task(engine.run(commands.titled(parse_user_input(line, cwd))))
        current[:] = [task]
        try:
            await task
        except asyncio.CancelledError:
            if not task.cancelled():
                raise
            out(theme.paint("[turn interrupted]", theme.ACCENT))
        except Exception as exc:
            out(theme.paint(f"[error] {type(exc).__name__}: {exc}", theme.ACCENT_INK))
        finally:
            current.clear()


def login_main(argv: list[str]) -> int:
    """``rewind login copilot [--token] [--client-id ID] [--host HOST]``: log in to
    GitHub Copilot.

    GitHub's device flow, as Rewind.'s own OAuth app unless ``--client-id`` names
    another (``--client-id rewind`` goes back), on github.com unless ``--host`` names
    an enterprise's own GitHub (``<company>.ghe.com``, or a GitHub Enterprise Server;
    ``--host github.com`` goes back). Both are remembered for later logins. OAuth apps
    belong to one GitHub, so on another host the app must be registered there. With
    ``--token``, a token you already have instead (read from stdin, or asked for
    without echoing it). The login goes in the data folder.
    """
    usage = "usage: rewind login copilot [--token] [--client-id ID|rewind] [--host HOST]"
    args = argv[1:]
    options: dict[str, str] = {}
    for flag in ("--client-id", "--host"):
        if flag in args:
            at = args.index(flag)
            if at + 1 >= len(args):
                print(usage)
                return 2
            options[flag] = args[at + 1]
            del args[at : at + 2]
    by_hand = "--token" in args
    if argv[:1] != ["copilot"] or [a for a in args if a != "--token"]:
        print(usage)
        return 2
    data_dir = Settings.from_env().data_dir
    if "--client-id" in options:
        chosen = options["--client-id"]
        copilot.choose_client_id(data_dir, None if chosen == "rewind" else chosen)
    if "--host" in options:
        copilot.choose_host(data_dir, options["--host"])
    app, host = copilot.client_id(data_dir), copilot.host(data_dir)
    if host != copilot.HOST:
        print(theme.paint(f"Logging in to {host}, not github.com.", theme.ACCENT_INK))
        if app == copilot.CLIENT_ID and not by_hand:
            print(
                "Rewind.'s own OAuth app is registered on github.com only: if the login "
                f"fails, register one on {host} and pass its --client-id."
            )
    if app != copilot.CLIENT_ID and not by_hand:
        print(theme.paint(f"Logging in as OAuth app {app}, not Rewind.'s own.", theme.ACCENT_INK))
    try:
        if by_hand:
            import getpass

            token = sys.stdin.readline() if not sys.stdin.isatty() else getpass.getpass("Token: ")
            token = token.strip()
            if not token:
                print(theme.paint("[error] no token given", theme.ACCENT_INK))
                return 1
        else:

            def show(url: str, code: str) -> None:
                print(
                    f"Open {url} and enter {theme.paint(code, theme.CYAN)} (waiting…)", flush=True
                )

            token = asyncio.run(copilot.device_login(show, client_id=app, host=host))
        api_url = asyncio.run(copilot.find_api_url(token, host))
        models = asyncio.run(copilot.list_models_raw(token, api_url))
    except copilot.CopilotError as exc:
        print(theme.paint(f"[error] {exc}", theme.ACCENT_INK))
        return 1
    path = copilot.save_token(data_dir, token, None if by_hand else app, host=host, api_url=api_url)
    if api_url != copilot.API_URL:
        print(f"Copilot API: {api_url}")
    usable = [m.id for m in models if m.api is not None]  # as the model pickers list them
    other = [m.id for m in models if m.api is None]
    print(f"Logged in. Token saved to {path}; models appear as copilot/<id>.")
    print(f"Copilot offers {len(usable)} model(s) here: {', '.join(usable) or 'none'}.")
    if other:
        print(f"Not usable (no API Rewind. speaks): {', '.join(other)}.")
    return 0


def restart_main(argv: list[str]) -> int:
    """``rewind restart [URL]``: restart ``rewind web`` once no chat is busy (from a chat's
    shell the server's address is in ``REWIND_WEB_URL``)."""
    import httpx

    url = argv[0] if argv else os.environ.get("REWIND_WEB_URL")
    if len(argv) > 1 or not url:
        print("usage: rewind restart [URL]  (in a chat of rewind web, the URL is known)")
        return 2
    try:
        response = httpx.post(f"{url.rstrip('/')}/api/restart", timeout=10)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        print(f"[error] {url}: {exc}")
        return 1
    waiting = response.json().get("waiting_for", [])
    if waiting:
        print(
            f"Restarting once no chat is busy (waiting for {len(waiting)}; "
            "that includes this chat if you're in one)."
        )
    else:
        print("Restarting now.")
    return 0


def main() -> None:
    if sys.argv[1:2] == ["login"]:
        sys.exit(login_main(sys.argv[2:]))
    if sys.argv[1:2] == ["restart"]:
        sys.exit(restart_main(sys.argv[2:]))
    if sys.argv[1:2] == ["board"]:
        from rewind.board.cli import board_main

        sys.exit(board_main(sys.argv[2:]))
    if sys.argv[1:2] == ["web"]:
        web_main(build_web_parser().parse_args(sys.argv[2:]))
        return
    args = build_parser().parse_args()
    try:
        sys.exit(asyncio.run(amain(args)))
    except KeyboardInterrupt:
        sys.stdout.write(theme.reset() + "\n")
        sys.exit(130)


def web_main(args: argparse.Namespace) -> None:
    from rewind.web.server import ServerConfig, serve

    settings = Settings.from_env()
    try:
        settings, main = asyncio.run(copilot.with_default(settings, _profile(settings, args)))
    except (copilot.NoModel, copilot.CopilotError) as exc:
        print(theme.paint(f"[error] {exc}", theme.ACCENT_INK))
        sys.exit(1)
    config = ServerConfig(settings=settings, default_cwd=args.cwd.resolve(), model=main)
    print(theme.banner())
    print(f"Rewind. web on http://{args.host}:{args.port}  (model {config.model.model})")
    if args.host in ("127.0.0.1", "localhost"):
        print("Only reachable from this machine; use --host 0.0.0.0 to reach it over Tailscale.")
    serve(config, args.host, args.port)


if __name__ == "__main__":
    main()
