"""``rewind`` command: a plain line-based REPL (the Textual TUI comes later)."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import signal
import sys
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from rewind import copilot, theme
from rewind.agents import ENDED, AgentEngineEvent, AgentStarted, AgentStatus, PoolEvent
from rewind.config import THINKING_LEVELS, ModelProfile, Settings, Thinking
from rewind.engine import (
    REFLECTION_TAG,
    Engine,
    EngineConfig,
    EngineEvent,
    Learned,
    Reflection,
    Review,
    Streaming,
    ToolFinished,
    ToolStarted,
)
from rewind.history import Fold, Timeline
from rewind.learning import MODES, Mode
from rewind.messages import (
    AssistantMessage,
    ImagePart,
    ToolCall,
    ToolMessage,
    UserMessage,
    image_media_type,
    joined_text,
)
from rewind.plugins import load_plugins
from rewind.session import CutEntry, Entry, MessageEntry, Session
from rewind.store import SessionInfo, SessionLocked, SessionStore
from rewind.tools.rewind import SUMMARY_TAG


def out(text: str = "") -> None:
    for line in text.splitlines() or [""]:
        sys.stdout.write(
            f"{theme.base()}{line}\x1b[K{theme.reset()}\n" if theme.enabled() else line + "\n"
        )
    sys.stdout.flush()


def short_args(call: ToolCall, limit: int = 100) -> str:
    try:
        args = json.loads(call.arguments or "{}")
    except json.JSONDecodeError:
        return call.arguments[:limit]
    text = " ".join(f"{k}={v}" for k, v in args.items()) if isinstance(args, dict) else str(args)  # pyright: ignore[reportUnknownVariableType]
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


REASONS = {
    "rewind:reflect": "end-of-turn rewind",
    "failed-call": "failed call retried",
    "edit-episode": "edits collapsed",
    "trim": "output trimmed",
}
EXPAND_KEY = "Ctrl+O"


def fold_line(fold: Fold, *, hint: bool = True) -> str:
    why = REASONS.get(fold.reason) or fold.reason.replace("rewind:", "rewind ")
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
            prefix = "// engine: " if REFLECTION_TAG in item.tags else "> "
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
            case Review():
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


def parse_thinking(text: str) -> Thinking | None:
    for level in THINKING_LEVELS:
        if text == level:
            return level
    return None


def parse_mode(text: str) -> Mode | None:
    for mode in MODES:
        if text == mode:
            return mode
    return None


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
                    if agent.parent is None and agent.background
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


def parse_user_input(text: str, cwd: Path) -> UserMessage:
    """``@path`` words naming image files are attached as images."""
    words: list[str] = []
    images: list[ImagePart] = []
    for word in text.split(" "):
        if word.startswith("@") and len(word) > 1:
            path = (cwd / Path(word[1:]).expanduser()).resolve()
            if path.is_file() and image_media_type(path):
                images.append(ImagePart.from_path(path))
                continue
        words.append(word)
    return UserMessage.of(" ".join(words).strip(), images)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rewind",
        description="Rewind. agent harness. `rewind web --help` for the web app.",
    )
    parser.add_argument("prompt", nargs="*", help="run this prompt and exit")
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

    def titled(message: UserMessage) -> UserMessage:
        nonlocal info
        if not info.title:
            text = " ".join(joined_text(message.content).split()) or "Image"
            info = info.model_copy(update={"title": text[:60]})
        info = store.touch(info)
        return message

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
    prompt = Prompt()
    printer = Printer(session, prompt)
    session.subscribe(printer.on_entry)
    engine.subscribe(printer.on_event)
    engine.agents.subscribe(agent_printer(prompt))
    try:
        if args.prompt:
            await engine.run(titled(parse_user_input(" ".join(args.prompt), cwd)))
            await finish_review(engine)
            return 0
        out(theme.banner())
        out(
            theme.paint(
                f"model {main.model} @ {main.base_url}   thinking {info.thinking}", theme.MUTED
            )
        )
        out(theme.paint(f"cwd {cwd}   session {info.id}", theme.MUTED))
        out(theme.paint(f"memory {info.memory}   skills {info.skills}", theme.MUTED))
        if session.view:
            out(theme.paint(f"resumed: {len(session.view)} messages in context", theme.CYAN))
        out(
            theme.paint(
                "@file.png attaches an image · /rewound [n] or Ctrl+O shows what a rewind removed"
                " · /model [id], /think [level], /check [on|off], /memory, /skills [learn|use|off]"
                " · /agents, /stop <id>"
                " · /exit or Ctrl+D quits"
                " · Ctrl+C interrupts a turn",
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
            if command == "/model":
                wanted = rest.strip()
                models, errors = await copilot.available_models(default, settings.data_dir)
                for error in errors:
                    out(theme.paint(f"[error] listing models: {error}", theme.ACCENT_INK))
                if wanted:
                    matches = [m for m in models if m.id == wanted] or [
                        m for m in models if wanted in m.id
                    ]
                    if len(matches) == 1 or not models:
                        chosen = matches[0].id if matches else wanted
                        try:
                            profile = copilot.resolve(default, settings.data_dir, chosen)
                        except copilot.CopilotError as exc:
                            out(theme.paint(f"[error] {exc}", theme.ACCENT_INK))
                            continue
                        info = info.model_copy(update={"model": chosen})
                        store.save(info)
                        engine.set_model(profile=profile)
                        out(theme.paint(f"model {chosen}", theme.CYAN))
                        continue
                    out(theme.paint(f"{wanted!r} matches {len(matches)} models", theme.ACCENT))
                chosen_id = info.model or default.model
                for m in models:
                    mark = "▓" if m.id == chosen_id else " "
                    loaded = theme.paint(" ● loaded", theme.CYAN) if m.loaded else ""
                    out(f"{mark} {m.id}{loaded}")
                    if m.name:
                        out(theme.paint(f"    {m.name}", theme.MUTED))
                continue
            if command == "/think":
                level = parse_thinking(rest.strip())
                if level is not None:
                    info = info.model_copy(update={"thinking": level})
                    store.save(info)
                    engine.set_model(thinking=level)
                levels = ", ".join(THINKING_LEVELS)
                out(theme.paint(f"thinking {info.thinking} ({levels})", theme.MUTED))
                continue
            if command == "/agents":
                agents = list(engine.agents.agents.values())
                for a in agents:
                    handed = " · result handed over" if a.ingested else ""
                    out(f"{a.id} [{a.status}{handed}] {' '.join(a.task.split())[:90]}")
                if not agents:
                    out(theme.paint("no sub-agents yet", theme.MUTED))
                continue
            if command == "/stop":
                agent = engine.agents.agents.get(rest.strip())
                if agent is None:
                    out(theme.paint("usage: /stop <sub-agent id> (see /agents)", theme.MUTED))
                else:
                    await engine.agents.stop(agent, by="user")
                continue
            if command == "/check":
                if rest.strip() in ("on", "off"):
                    info = info.model_copy(update={"check": rest.strip() == "on"})
                    store.save(info)
                    engine.config = replace(engine.config, reflect=info.check)
                state = "on" if info.check else "off"
                out(theme.paint(f"end-of-turn rewind check {state} (on or off)", theme.MUTED))
                continue
            if command in ("/memory", "/skills"):
                key, wanted = command[1:], rest.strip()
                mode = parse_mode(wanted)
                if mode is not None:
                    info = info.model_copy(update={key: mode})
                    store.save(info)
                    if key == "memory":
                        engine.set_modes(memory=mode)
                    else:
                        engine.set_modes(skills=mode)
                out(theme.paint(f"{key} {getattr(info, key)} (learn, use or off)", theme.MUTED))
                continue
            task = asyncio.create_task(engine.run(titled(parse_user_input(line, cwd))))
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
    finally:
        await engine.aclose()
        sys.stdout.write(theme.reset())


def login_main(argv: list[str]) -> int:
    """``rewind login copilot``: GitHub's device flow; the token goes in the data folder."""
    if argv != ["copilot"]:
        print("usage: rewind login copilot")
        return 2

    def show(url: str, code: str) -> None:
        print(f"Open {url} and enter {theme.paint(code, theme.CYAN)} (waiting…)", flush=True)

    try:
        token = asyncio.run(copilot.device_login(show))
    except copilot.CopilotError as exc:
        print(theme.paint(f"[error] {exc}", theme.ACCENT_INK))
        return 1
    path = copilot.save_token(Settings.from_env().data_dir, token)
    print(f"Logged in. Token saved to {path}; models appear as copilot/<id>.")
    return 0


def main() -> None:
    if sys.argv[1:2] == ["login"]:
        sys.exit(login_main(sys.argv[2:]))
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
    config = ServerConfig(
        settings=settings, default_cwd=args.cwd.resolve(), model=_profile(settings, args)
    )
    print(theme.banner())
    print(f"Rewind. web on http://{args.host}:{args.port}  (model {config.model.model})")
    if args.host in ("127.0.0.1", "localhost"):
        print("Only reachable from this machine; use --host 0.0.0.0 to reach it over Tailscale.")
    serve(config, args.host, args.port)


if __name__ == "__main__":
    main()
