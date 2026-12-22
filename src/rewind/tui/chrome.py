"""Everything around the transcripts: top bar, status bar, composer, pickers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.screen import ModalScreen
from textual.widgets import OptionList, Static, TextArea
from textual.widgets.option_list import Option

from rewind import theme
from rewind.display import FULL, fullness, pie, tokens
from rewind.messages import ImagePart, UserMessage, joined_text
from rewind.tui.images import pasted_images


class TopBar(Horizontal):
    def __init__(self) -> None:
        super().__init__(id="top")
        self.title_view = Static(classes="title")
        self.saved = Static(classes="saved")

    def compose(self) -> ComposeResult:
        yield Static(Text("Rewind.", style=f"bold {theme.FG}"), classes="brand")
        yield self.title_view
        yield self.saved

    def show(self, title: str, cwd: Path, saved: int, unsent: int, *, hosted: bool) -> None:
        """``hosted``: show the prompt tokens never sent (what costs with an API), not what
        rewinds took out of the context (what matters when it's your own memory)."""
        self.title_view.update(
            Text.assemble((title or "untitled", theme.FG), ("  " + str(cwd), theme.MUTED))
        )
        kept = f"{tokens(max(0, unsent))} unsent" if hosted else f"{tokens(max(0, saved))} saved"
        self.saved.update(Text(f"⟲ {kept}", style=theme.CYAN))

    def rewinding(self) -> None:
        self.saved.add_class("rewinding")
        self.set_timer(0.5, lambda: self.saved.remove_class("rewinding"))


class DitherBar(Static):
    def __init__(self) -> None:
        super().__init__(id="bar")

    def on_resize(self, event: events.Resize) -> None:
        self.update(Text(theme.dither_bar(max(1, event.size.width), seed=7), style=theme.CYAN))


class Setting(Static):
    """A clickable status-bar setting."""

    class Clicked(Message):
        def __init__(self, key: str) -> None:
            super().__init__()
            self.key = key

    def __init__(self, key: str, tooltip: str) -> None:
        super().__init__(classes="setting", id=f"set-{key}")
        self.key = key
        self.tooltip = tooltip

    def on_click(self, event: events.Click) -> None:
        event.stop()
        self.post_message(self.Clicked(self.key))


@dataclass
class Stats:
    context: int = 0
    limit: int | None = None
    """The model's context limit, where known."""
    tok_s: float | None = None
    live: bool = False
    prompt_tok_s: float | None = None
    cached: int | None = None
    prompt: int | None = None
    agents: int = 0
    activity: str = ""


class StatusBar(Horizontal):
    SETTINGS = (
        ("model", "click to pick a model (/model)"),
        ("think", "click for the next thinking level (/think)"),
        ("check", "click to turn the end-of-turn rewind check on or off (/check)"),
        ("memory", "click to cycle memory: learn, use, off (/memory)"),
        ("skills", "click to cycle skills: learn, use, off (/skills)"),
        ("engine", "click to show or hide the engine's rewind prompts (/engine)"),
    )

    def __init__(self) -> None:
        super().__init__(id="status")
        self.settings = {key: Setting(key, tip) for key, tip in self.SETTINGS}
        self.stats = Static(classes="stats")
        self.activity = Static(classes="activity")

    def compose(self) -> ComposeResult:
        yield from self.settings.values()
        yield self.activity
        yield self.stats

    def show_settings(
        self, model: str, think: str, check: bool, memory: str, skills: str, engine: bool
    ) -> None:
        values = {
            "model": (model, theme.FG),
            "think": (f"think {think}", theme.FG),
            "check": (f"check {'on' if check else 'off'}", theme.FG if check else theme.MUTED),
            "memory": (f"mem {memory}", theme.FG if memory != "off" else theme.MUTED),
            "skills": (f"skl {skills}", theme.FG if skills != "off" else theme.MUTED),
            "engine": (
                f"engine {'shown' if engine else 'hidden'}",
                theme.FG if engine else theme.MUTED,
            ),
        }
        for key, (text, colour) in values.items():
            self.settings[key].update(Text(text, style=colour))

    def show_stats(self, stats: Stats) -> None:
        parts: list[tuple[str, str]] = []
        if stats.agents:
            parts.append(
                (f"{stats.agents} sub-agent{'s' if stats.agents != 1 else ''}", theme.CYAN)
            )
        full = fullness(stats.context, stats.limit)
        if full is None:
            parts.append((f"ctx {tokens(stats.context)}", theme.FG))
        else:
            colour = theme.ACCENT if full >= FULL else theme.FG
            parts.append(
                (f"{pie(full)} ctx {tokens(stats.context)}/{tokens(stats.limit or 0)}", colour)
            )
        if stats.tok_s is not None:
            prefix = "~" if stats.live else ""
            parts.append(
                (f"{prefix}{stats.tok_s:.1f} tok/s", theme.CYAN if stats.live else theme.FG)
            )
        if stats.prompt_tok_s is not None:
            parts.append((f"pp {tokens(stats.prompt_tok_s)} tok/s", theme.MUTED))
        if stats.cached is not None and stats.prompt:
            parts.append((f"cache {round(100 * stats.cached / stats.prompt)}%", theme.MUTED))
        text = Text()
        for i, (part, colour) in enumerate(parts):
            if i:
                text.append(" · ", style=theme.MUTED)
            text.append(part, style=colour)
        self.stats.update(text)
        self.activity.update(Text(stats.activity, style=theme.CYAN))


class Composer(TextArea):
    """Enter sends; Ctrl+J, Alt+Enter or Shift+Enter starts a new line."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("enter", "submit", "send", show=False, priority=True),
        Binding("ctrl+j,alt+enter,shift+enter", "newline", "new line", show=False),
        Binding("up", "history(-1)", show=False),
        Binding("down", "history(1)", show=False),
    ]

    class Submitted(Message):
        def __init__(self, text: str) -> None:
            super().__init__()
            self.text = text

    class ImagesPasted(Message):
        def __init__(self, paths: list[Path]) -> None:
            super().__init__()
            self.paths = paths

    def __init__(self, cwd: Path) -> None:
        super().__init__(id="input", soft_wrap=True, show_line_numbers=False, compact=True)
        self.placeholder = "message Rewind.  (Enter sends · Ctrl+J new line · /help)"
        self.cwd = cwd
        self.sent: list[str] = []
        self.back = 0
        self.highlight_cursor_line = False

    def action_submit(self) -> None:
        text = self.text
        if text.strip():
            self.sent.append(text)
        self.back = 0
        self.post_message(self.Submitted(text))

    def action_newline(self) -> None:
        self.insert("\n")

    def action_history(self, step: int) -> None:
        row, _ = self.cursor_location
        on_edge = row == 0 if step < 0 else row == self.document.line_count - 1
        if not on_edge or not self.sent or (self.text and not self.back):
            if step < 0:
                self.action_cursor_up()
            else:
                self.action_cursor_down()
            return
        self.back = max(0, min(len(self.sent), self.back - step))
        self.load_text(self.sent[-self.back] if self.back else "")
        self.move_cursor(self.document.end)

    async def _on_paste(self, event: events.Paste) -> None:
        paths = pasted_images(event.text, self.cwd)
        if paths:
            event.stop()
            event.prevent_default()
            self.post_message(self.ImagesPasted(paths))
            return
        await super()._on_paste(event)


class Chip(Static):
    def __init__(self, name: str, image: ImagePart) -> None:
        size = len(image.data) * 3 // 4
        text = Text(f"▣ {name} ({tokens(size)}B) ✕", style=theme.CYAN)
        super().__init__(text, classes="chip")
        self.image = image
        self.tooltip = "click to remove"

    def on_click(self, event: events.Click) -> None:
        event.stop()
        bar = self.parent
        self.remove()
        if isinstance(bar, Attachments):
            bar.images.remove(self.image)
            bar.display = bool(bar.images)


class Attachments(Horizontal):
    """Images waiting to go with the next message."""

    def __init__(self) -> None:
        super().__init__(id="attachments")
        self.images: list[ImagePart] = []

    def on_mount(self) -> None:
        self.display = False

    def add(self, paths: list[Path]) -> None:
        for path in paths:
            self.add_image(path.name, ImagePart.from_path(path))

    def add_image(self, name: str, image: ImagePart) -> None:
        if image not in self.images:
            self.images.append(image)
            self.mount(Chip(name, image))
        self.display = True

    def take(self) -> list[ImagePart]:
        images, self.images = self.images, []
        self.remove_children()
        self.display = False
        return images


class QueueBox(Vertical):
    """Messages sent while the agent works: they go in at its next step."""

    class Cancel(Message):
        def __init__(self, queue_id: str) -> None:
            super().__init__()
            self.queue_id = queue_id

    def __init__(self) -> None:
        super().__init__(id="queued")

    def on_mount(self) -> None:
        self.display = False

    def show(self, messages: Sequence[tuple[str, UserMessage]]) -> None:
        self.remove_children()
        self.mount_all([QueuedRow(qid, message) for qid, message in messages])
        self.display = bool(messages)


class QueuedRow(Horizontal):
    def __init__(self, queue_id: str, message: UserMessage) -> None:
        super().__init__(classes="queued-row")
        self.queue_id = queue_id
        self.message = message

    def compose(self) -> ComposeResult:
        text = " ".join(joined_text(self.message.content).split())
        images = sum(1 for p in self.message.content if isinstance(p, ImagePart))
        line = Text("↳ queued  ", style=theme.CYAN)
        line.append(text or "(image)", style=theme.MUTED)
        if images:
            line.append(f"  ▣ {images}", style=theme.CYAN)
        yield Static(line, classes="queued-text")
        yield CancelQueued(self.queue_id)


class CancelQueued(Static):
    def __init__(self, queue_id: str) -> None:
        super().__init__("✕", classes="cancel")
        self.queue_id = queue_id
        self.tooltip = "take it back"

    def on_click(self, event: events.Click) -> None:
        event.stop()
        self.post_message(QueueBox.Cancel(self.queue_id))


class ModelPicker(ModalScreen[str | None]):
    """Pick a model from the endpoint's list (and Copilot's, if logged in)."""

    BINDINGS: ClassVar[list[BindingType]] = [Binding("escape", "dismiss(None)", "close")]

    def __init__(self, options: list[tuple[str, str, bool]], current: str) -> None:
        super().__init__(classes="picker")
        self.options = options
        self.current = current

    def compose(self) -> ComposeResult:
        items: list[Option] = []
        for model_id, name, loaded in self.options:
            text = Text("▓ " if model_id == self.current else "  ", style=theme.CYAN)
            text.append(model_id, style=theme.FG)
            if loaded:
                text.append(" ● loaded", style=theme.CYAN)
            if name:
                text.append(f"  {name}", style=theme.MUTED)
            items.append(Option(text, id=model_id))
        picker = OptionList(*items, id="models")
        picker.border_title = "model · Enter picks · Esc closes"
        yield picker

    def on_mount(self) -> None:
        picker = self.query_one(OptionList)
        ids = [o[0] for o in self.options]
        if self.current in ids:
            picker.highlighted = ids.index(self.current)
        picker.focus()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        self.dismiss(event.option.id)
