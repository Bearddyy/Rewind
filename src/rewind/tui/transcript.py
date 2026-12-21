"""A chat's transcript as widgets: messages, tool calls, folds and the live reply.

The main agent and every sub-agent pane use the same :class:`Transcript`. It
mirrors a :class:`~rewind.history.Timeline`: after each log entry the widgets
from the first changed item onwards are rebuilt (a cut changes only the tail).
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from typing import ClassVar

from rich.console import Group, RenderableType
from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.containers import Vertical, VerticalScroll
from textual.widget import Widget
from textual.widgets import Markdown, Static

from rewind import theme
from rewind.agents import MESSAGE_PREFIX, NOTE_TAG
from rewind.commands import Note
from rewind.display import fold_why, short_args, tokens
from rewind.history import REFLECTION_TAG, Fold, Item
from rewind.messages import (
    AssistantMessage,
    ImagePart,
    ToolCall,
    ToolMessage,
    UserMessage,
    joined_text,
)
from rewind.provider import Delta
from rewind.session import MessageEntry
from rewind.tools.rewind import HINT_TAG, SUMMARY_TAG
from rewind.tui.images import ascii_art

RESULT_LINES = 60
"""Lines of a tool result shown when it is opened."""


def images_of(content: str | Sequence[object]) -> list[ImagePart]:
    if isinstance(content, str):
        return []
    return [p for p in content if isinstance(p, ImagePart)]


class Toggle(Static):
    """A one-line summary; clicking it shows (or hides) more underneath."""

    def __init__(self, summary: Text, *, classes: str = "") -> None:
        super().__init__(classes=f"toggle {classes}".strip())
        self.summary = summary
        self.open = False

    def body(self) -> RenderableType | None:
        return None

    def on_mount(self) -> None:
        self.redraw()

    def redraw(self) -> None:
        body = self.body() if self.open else None
        mark = Text(" ▾" if self.open else " ▸", style=theme.MUTED)
        head = Text.assemble(self.summary, mark)
        self.update(Group(head, body) if body is not None else head)

    def on_click(self, event: events.Click) -> None:
        event.stop()
        self.open = not self.open
        self.redraw()


class TextToggle(Toggle):
    def __init__(self, summary: Text, text: str, *, classes: str = "") -> None:
        super().__init__(summary, classes=classes)
        self.text = text

    def body(self) -> RenderableType:
        return Text(self.text, style=theme.MUTED)


class ToolView(Toggle):
    """``▓▒░ name args``: opens to the full arguments and the result."""

    def __init__(self, call: ToolCall, result: ToolMessage | None, *, synthetic: bool) -> None:
        self.call = call
        self.result = result
        self.synthetic = synthetic
        super().__init__(self._summary(), classes="tool")

    def _summary(self) -> Text:
        result = self.result
        bars = "▓▒░ " if result is not None else "░▒▓ "
        colour = theme.ACCENT_INK if result is not None and result.is_error else theme.ACCENT
        text = Text.assemble((bars, colour), (self.call.name, f"bold {theme.FG}"), " ")
        text.append(short_args(self.call, 90), style=theme.MUTED)
        if self.synthetic:
            text.append(" ⟲", style=theme.CYAN)
        if result is None:
            text.append(" …", style=theme.CYAN)
        else:
            lines = len(joined_text(result.content).splitlines())
            if lines:
                text.append(f"  · {lines} line{'s' if lines != 1 else ''}", style=theme.MUTED)
        return text

    def set_result(self, result: ToolMessage) -> None:
        self.result = result
        self.summary = self._summary()
        self.redraw()

    def body(self) -> RenderableType:
        try:
            args = json.dumps(json.loads(self.call.arguments or "{}"), indent=2)
        except json.JSONDecodeError:
            args = self.call.arguments
        parts: list[RenderableType] = [Text(args, style=theme.MUTED)]
        if self.result is not None:
            lines = joined_text(self.result.content).splitlines()
            shown = lines[:RESULT_LINES]
            if len(lines) > RESULT_LINES:
                shown.append(f"… {len(lines) - RESULT_LINES} more lines")
            colour = theme.ACCENT_INK if self.result.is_error else theme.FG
            parts.append(Text("\n".join(shown), style=colour))
            parts.extend(ascii_art(image, 40) for image in images_of(self.result.content))
        return Group(*parts)


class UserView(Static):
    def __init__(self, message: UserMessage) -> None:
        super().__init__(classes="user")
        self.message = message
        self.previews: list[Text] = []

    def on_mount(self) -> None:
        self.previews = [ascii_art(image) for image in images_of(self.message.content)]
        """ASCII previews of its images (the model gets the images themselves)."""
        self.update(Group(Text(joined_text(self.message.content)), *self.previews))


class NoteView(Static):
    """Lines a command printed (not part of the chat)."""

    def __init__(self, notes: Sequence[Note]) -> None:
        super().__init__(classes="note")
        self.notes = list(notes)

    def on_mount(self) -> None:
        text = Text()
        for i, note in enumerate(self.notes):
            if i:
                text.append("\n")
            for span, colour in note.spans:
                text.append(span, style=colour)
        self.update(text)


class AssistantView(Vertical):
    def __init__(self, entry: MessageEntry, transcript: Transcript) -> None:
        summary = SUMMARY_TAG in entry.tags
        super().__init__(classes="assistant summary" if summary else "assistant")
        assert isinstance(entry.message, AssistantMessage)
        self.entry = entry
        self.message: AssistantMessage = entry.message
        self.transcript = transcript

    def compose(self) -> ComposeResult:
        message = self.message
        if SUMMARY_TAG in self.entry.tags:
            yield Static(Text("⟲ summary", style=theme.CYAN), classes="who")
        if message.reasoning:
            chars = len(message.reasoning)
            summary = Text(f"░ thinking · {tokens(chars)} chars", style=theme.MUTED)
            yield TextToggle(summary, message.reasoning, classes="thinking")
        if message.content.strip():
            yield Markdown(message.content.strip())
        synthetic = "synthetic" in self.entry.tags
        for call in message.tool_calls:
            view = ToolView(call, self.transcript.results.get(call.id), synthetic=synthetic)
            self.transcript.calls[call.id] = view
            yield view


class FoldView(Vertical):
    """``⟲ Rewound.`` and what the rewind took out, folded until clicked."""

    def __init__(self, fold: Fold, transcript: Transcript, *, fresh: bool) -> None:
        super().__init__(classes="fold")
        self.fold = fold
        self.transcript = transcript
        self.fresh = fresh
        self.open = False
        self.head = Static(classes="fold-head")
        self.inner = Vertical(classes="fold-body")

    def compose(self) -> ComposeResult:
        yield self.head
        yield self.inner

    def label(self, label: str = "Rewound.", colour: str = theme.CYAN) -> Text:
        fold = self.fold
        sign = "\u2212" if fold.saved >= 0 else "+"  # a real minus sign
        meta = f"  {fold.messages} msg · {sign}{tokens(fold.saved)} tok · {fold_why(fold)}"
        return Text.assemble(
            ("⟲ ", theme.CYAN),
            (label, f"bold {colour}"),
            (meta, theme.MUTED),
            (" ▾" if self.open else " ▸", theme.MUTED),
        )

    def on_mount(self) -> None:
        self.inner.display = False
        self.head.update(self.label())
        if self.fresh:
            self.glitch_in()

    def glitch_in(self) -> None:
        frames = [0.7, 0.5, 0.3, 0.15, 0.0]

        def frame(i: int = 0) -> None:
            if i >= len(frames):
                self.head.update(self.label())
                return
            text = theme.glitch("Rewound.", amount=frames[i])
            self.head.update(self.label(text, theme.ACCENT if i % 2 == 0 else theme.CYAN))
            self.set_timer(0.06, lambda: frame(i + 1))

        frame()

    def toggle(self) -> None:
        self.open = not self.open
        if self.open and not self.inner.children:
            self.inner.mount_all(self.transcript.build_all(self.fold.items, top=False))
        self.inner.display = self.open
        self.head.update(self.label())

    def on_click(self, event: events.Click) -> None:
        if event.widget is self.head:
            event.stop()
            self.toggle()


class LiveView(Vertical):
    """The reply as it streams in: thinking, text, tool calls being written."""

    def __init__(self) -> None:
        super().__init__(classes="assistant live")
        self.reasoning = 0
        self.text = ""
        self.pending = ""
        self.tools: list[str] = []
        self.started = time.monotonic()
        self.chars = 0
        self.thinking = Static(classes="thinking")
        self.markdown = Markdown(classes="live-text")
        self.tool_lines = Static(classes="tool")

    def compose(self) -> ComposeResult:
        yield self.thinking
        yield self.markdown
        yield self.tool_lines

    def on_mount(self) -> None:
        self.markdown.display = False
        self.tool_lines.display = False
        self.thinking.update(Text("░ thinking…", style=theme.MUTED))
        self.set_interval(1 / 12, self.flush)

    def add(self, delta: Delta) -> None:
        self.chars += len(delta.text)
        match delta.kind:
            case "text":
                self.pending += delta.text
            case "reasoning":
                self.reasoning += len(delta.text)
            case "tool_call":
                self.tools.append(delta.text)

    def tok_per_s(self) -> float | None:
        """A rough live speed: about four characters a token."""
        spent = time.monotonic() - self.started
        return self.chars / 4 / spent if spent > 0.5 and self.chars else None

    async def flush(self) -> None:
        phase = int(time.monotonic() * 6) % 3
        bars = ("░▒▓", "▒▓░", "▓░▒")[phase]
        if self.reasoning:
            line = f"{bars[0]} thinking · {tokens(self.reasoning)} chars"
            self.thinking.update(Text(line, style=theme.MUTED))
        elif not self.text and not self.pending:
            self.thinking.update(Text(f"{bars[0]} thinking…", style=theme.MUTED))
        if self.pending:
            chunk, self.pending = self.pending, ""
            if not self.text:
                chunk = chunk.lstrip("\n")
                self.markdown.display = True
            self.text += chunk
            transcript = self.parent
            if isinstance(transcript, Transcript):
                transcript.follow()
            await self.markdown.append(chunk)
        if self.tools:
            self.tool_lines.display = True
            lines = [f"{bars} {name} …" for name in self.tools]
            self.tool_lines.update(Text("\n".join(lines), style=theme.ACCENT))


class Splash(Static):
    def on_mount(self) -> None:
        self.update(Text(theme.glitch(theme.LOGO.strip("\n"), amount=0.03), style=theme.FG))


class Transcript(VerticalScroll):
    """Widgets for a timeline's items, kept in step with it."""

    show_engine: ClassVar[bool] = False
    """Show the engine's rewind prompts (hints, the end-of-turn question): /engine."""

    def __init__(self, *, splash: str | None = None, id: str | None = None, classes: str = ""):
        super().__init__(id=id, classes=f"transcript {classes}".strip())
        self.items: list[Item] = []
        self.views: list[Widget | None] = []
        self.results: dict[str, ToolMessage] = {}
        self.calls: dict[str, ToolView] = {}
        self.live: LiveView | None = None
        self.splash_text = splash
        self.splash: Widget | None = None

    def on_mount(self) -> None:
        self._splash()
        self.call_after_refresh(self._to_end)

    def follow(self) -> None:
        """Stay at the end as content arrives, unless the user has scrolled up."""
        if self.scroll_y >= self.max_scroll_y - 2:
            self.call_after_refresh(self._to_end)

    def _to_end(self) -> None:
        self.scroll_end(animate=False, immediate=True)

    def _splash(self) -> None:
        if self.splash_text is None:
            return
        if not self.items and self.splash is None:
            self.splash = Vertical(
                Splash(classes="logo"),
                Static(Text(self.splash_text, style=theme.MUTED), classes="hint"),
                classes="splash",
            )
            self.mount(self.splash)
        elif self.items and self.splash is not None:
            self.splash.remove()
            self.splash = None

    # building

    def build(self, item: Item, *, top: bool, fresh: Fold | None = None) -> Widget | None:
        if isinstance(item, Fold):
            return FoldView(item, self, fresh=item is fresh)
        message = item.message
        reflection = REFLECTION_TAG in item.tags
        if reflection and top:
            return None  # the engine's end-of-turn question, being asked right now
        if isinstance(message, UserMessage):
            prompt = reflection or HINT_TAG in item.tags
            if prompt and not self.show_engine:
                return None  # the engine's rewind prompts: hidden unless /engine show
            if NOTE_TAG in item.tags or prompt:
                text = joined_text(message.content)
                who = (
                    "// from its parent"
                    if text.startswith(MESSAGE_PREFIX)
                    else "// Rewind. engine · sub-agents"
                    if NOTE_TAG in item.tags
                    else "// Rewind. engine"
                )
                return TextToggle(Text(who, style=theme.MUTED), text, classes="engine")
            return UserView(message)
        if isinstance(message, AssistantMessage):
            if not message.content.strip() and not message.tool_calls and not message.reasoning:
                return None
            return AssistantView(item, self)
        return None  # tool results show inside their calls

    def build_all(self, items: Sequence[Item], *, top: bool) -> list[Widget]:
        return [w for w in (self.build(i, top=top) for i in items) if w is not None]

    def learn(self, items: Sequence[Item]) -> None:
        """Note the tool results among ``items`` (folds included)."""
        for item in items:
            if isinstance(item, Fold):
                self.learn(item.items)
            elif isinstance(item.message, ToolMessage):
                self.results[item.message.tool_call_id] = item.message

    # keeping in step

    def sync(self, items: Sequence[Item], *, fresh: Fold | None = None) -> None:
        """Rebuild the widgets from the first item that changed."""
        start = 0
        while start < len(self.items) and start < len(items) and self.items[start] is items[start]:
            start += 1
        appending = start == len(self.items)
        self.follow()
        self.learn(items[start:])
        for view in self.views[start:]:
            if view is not None:
                view.remove()
        new = [self.build(item, top=True, fresh=fresh) for item in items[start:]]
        self.items = list(items)
        self.views = self.views[:start] + new
        widgets = [w for w in new if w is not None]
        if widgets:
            kept = [v for v in self.views[:start] if v is not None]
            if appending or not kept:
                if self.live is not None and self.live.parent is self:
                    self.mount_all(widgets, before=self.live)
                elif not kept and not appending and self.children:
                    self.mount_all(widgets, before=0)
                else:
                    self.mount_all(widgets)
            else:
                self.mount_all(widgets, after=kept[-1])
        for item in items[start:]:
            if isinstance(item, MessageEntry) and isinstance(item.message, ToolMessage):
                view = self.calls.get(item.message.tool_call_id)
                if view is not None:
                    view.set_result(item.message)
        self._splash()

    def rebuild(self) -> None:
        """Build every item again (after a display setting changes)."""
        items, self.items = self.items, []
        self.sync(items)

    def add_notes(self, notes: Sequence[Note]) -> None:
        if notes:
            self.follow()
            view = NoteView(notes)
            if self.live is not None and self.live.parent is self:
                self.mount(view, before=self.live)
            else:
                self.mount(view)

    def delta(self, delta: Delta) -> None:
        if self.live is None:
            self.follow()
            self.live = LiveView()
            self.mount(self.live)
        self.live.add(delta)

    def end_live(self) -> None:
        if self.live is not None:
            self.live.remove()
            self.live = None

    def toggle_last_fold(self) -> bool:
        folds = [v for v in self.views if isinstance(v, FoldView)]
        if not folds:
            return False
        folds[-1].toggle()
        return True
