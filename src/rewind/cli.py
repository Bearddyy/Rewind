"""``rewind`` command: a plain line-based REPL (the Textual TUI comes later)."""

from __future__ import annotations

import argparse
import asyncio
import datetime
import json
import signal
import sys
from dataclasses import replace
from pathlib import Path

from rewind import theme
from rewind.config import Settings
from rewind.engine import Engine, EngineConfig, EngineEvent, ToolFinished, ToolStarted
from rewind.messages import (
    AssistantMessage,
    ImagePart,
    ToolCall,
    UserMessage,
    image_media_type,
    joined_text,
    new_id,
)
from rewind.plugins import load_plugins
from rewind.session import CutEntry, Entry, MessageEntry, Session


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


class Printer:
    def on_entry(self, entry: Entry) -> None:
        match entry:
            case MessageEntry(message=AssistantMessage() as message):
                if message.content.strip():
                    out()
                    out(message.content.strip())
            case CutEntry():
                out(
                    theme.paint(
                        f"⟲ rewound [{entry.reason}] → {len(entry.replacement)} entr"
                        f"{'y' if len(entry.replacement) == 1 else 'ies'} replace the tail",
                        theme.CYAN,
                    )
                )
            case _:
                pass

    def on_event(self, event: EngineEvent) -> None:
        match event:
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
    parser = argparse.ArgumentParser(prog="rewind", description="Rewind. agent harness")
    parser.add_argument("prompt", nargs="*", help="run this prompt and exit")
    parser.add_argument("--model", help="model id (default $REWIND_MODEL)")
    parser.add_argument("--base-url", help="OpenAI-compatible base URL (default $REWIND_BASE_URL)")
    parser.add_argument("--cwd", type=Path, default=Path.cwd(), help="working directory")
    parser.add_argument("--resume", type=Path, help="session .jsonl file to continue")
    return parser


async def amain(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    main = settings.main
    if args.model:
        main = replace(main, model=args.model)
    if args.base_url:
        main = replace(main, base_url=args.base_url)
    cwd: Path = args.cwd.resolve()
    load_plugins(cwd)
    if args.resume:
        session = Session.load(args.resume)
    else:
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        session = Session(settings.data_dir / "sessions" / f"{stamp}-{new_id()}.jsonl")
    engine = Engine(
        EngineConfig(model=main, cwd=cwd, home=settings.data_dir, profiles=settings.profiles),
        session=session,
    )
    printer = Printer()
    session.subscribe(printer.on_entry)
    engine.subscribe(printer.on_event)
    try:
        if args.prompt:
            await engine.run(parse_user_input(" ".join(args.prompt), cwd))
            return 0
        out(theme.banner())
        out(theme.paint(f"model {main.model} @ {main.base_url}", theme.MUTED))
        out(theme.paint(f"cwd {cwd}   session {session.path}", theme.MUTED))
        out(
            theme.paint(
                "@file.png attaches an image · /exit or Ctrl+D quits · Ctrl+C interrupts a turn",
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
        while True:
            try:
                line = await asyncio.to_thread(
                    input, f"{theme.base()}\n> " if theme.enabled() else "\n> "
                )
            except EOFError:
                return 0
            if not line.strip():
                continue
            if line.strip() in ("/exit", "/quit"):
                return 0
            task = asyncio.create_task(engine.run(parse_user_input(line, cwd)))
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


def main() -> None:
    args = build_parser().parse_args()
    try:
        sys.exit(asyncio.run(amain(args)))
    except KeyboardInterrupt:
        sys.stdout.write(theme.reset() + "\n")
        sys.exit(130)


if __name__ == "__main__":
    main()
