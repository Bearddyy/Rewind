"""The Textual app: the main agent on top, sub-agents in columns below, as on the web."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Awaitable, Callable
from typing import ClassVar

from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal
from textual.theme import Theme
from textual.widgets import Static, TextArea

from rewind import copilot, theme
from rewind.agents import (
    ENDED,
    AgentEngineEvent,
    AgentEntry,
    AgentIngested,
    AgentStarted,
    AgentStatus,
    PoolEvent,
)
from rewind.commands import Commands, Note, error, parse_user_input
from rewind.config import THINKING_LEVELS
from rewind.engine import EngineEvent, Learned, Queued, Reflection, Review, Streaming
from rewind.history import REFLECTION_TAG, Timeline
from rewind.learning import MODES
from rewind.messages import AssistantMessage, ImagePart, UserMessage, joined_text
from rewind.provider import ModelInfo
from rewind.session import Entry, MessageEntry
from rewind.tui.chrome import (
    Attachments,
    Composer,
    DitherBar,
    ModelPicker,
    QueueBox,
    Setting,
    Stats,
    StatusBar,
    TopBar,
)
from rewind.tui.panes import AgentPane, AgentsArea, StopRequested
from rewind.tui.transcript import Transcript

REWIND_THEME = Theme(
    name="rewind",
    primary=theme.CYAN,
    secondary=theme.ACCENT,
    accent=theme.CYAN,
    foreground=theme.FG,
    background=theme.BG,
    surface=theme.BG,
    panel=theme.BG_DEEP,
    error=theme.ACCENT,
    warning=theme.ACCENT,
    success=theme.CYAN,
    dark=True,
)

COMMANDS = ("/model", "/think", "/check", "/memory", "/skills", "/agents", "/stop", "/help")

HINT = (
    "Enter sends · Ctrl+J new line · @file.png or drop an image to attach\n"
    "Tab moves between panes · in a sub-agent pane, s stops it · Ctrl+N jumps to the next one\n"
    "Ctrl+O opens the last rewind · Esc / Ctrl+C interrupts · Ctrl+C twice quits · /help"
)

KEYS_HELP = [
    Note.of("keys: Enter sends · Ctrl+J / Alt+Enter new line · ↑↓ history"),
    Note.of("      Tab / Shift+Tab move between the composer, the chat and sub-agent panes"),
    Note.of("      in a pane: s stops it · ↑↓ PgUp PgDn scroll · Esc back to the composer"),
    Note.of("      Ctrl+N next sub-agent · Ctrl+O open or close the last rewind"),
    Note.of("      Esc / Ctrl+C interrupt the turn (Ctrl+C copies a selection when idle)"),
    Note.of(
        "      Ctrl+C twice (when idle) or Ctrl+Q quits · the status bar's settings are clickable"
    ),
    Note.of("/engine [show|hide]: the engine's rewind prompts in the chat (hidden by default)"),
]


QUIT_WINDOW = 2.0
"""Seconds within which a second Ctrl+C (with nothing to interrupt or copy) quits."""


class RewindApp(App[None]):
    CSS_PATH = "rewind.tcss"
    TITLE = "Rewind."
    ENABLE_COMMAND_PALETTE = False
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("ctrl+c", "interrupt_or_copy", "interrupt", priority=True),
        Binding("escape", "interrupt", "interrupt", show=False),
        Binding("ctrl+d", "quit_if_empty", show=False, priority=True),
        Binding("ctrl+q", "quit", "quit", priority=True),
        Binding("ctrl+o", "toggle_fold", "open the last rewind", priority=True),
        Binding("ctrl+n", "next_agent", "next sub-agent", priority=True),
    ]

    def __init__(
        self,
        commands: Commands,
        *,
        models: Callable[[], Awaitable[list[ModelInfo]]] | None = None,
    ) -> None:
        """``models``: lists the models (for their context limits); by default, the main
        endpoint's and Copilot's."""
        super().__init__()
        self._models = models or self._available_models
        self._quit_armed = -QUIT_WINDOW
        """When Ctrl+C last asked to be pressed again to quit."""
        self.limits: dict[str, int] = {}
        """Context limits by model id, as listed."""
        self.commands = commands
        self.engine = commands.engine
        self.cwd = self.engine.config.cwd
        self.timeline = Timeline.of(self.engine.session)
        self.turn: asyncio.Task[None] | None = None
        self.stats = Stats()
        self.top = TopBar()
        self.main = Transcript(splash=HINT, id="main")
        self.area = AgentsArea()
        self.attachments = Attachments()
        self.queue_box = QueueBox()
        self.composer = Composer(self.cwd)
        self.status = StatusBar()

    # layout

    def compose(self) -> ComposeResult:
        yield self.top
        yield DitherBar()
        yield self.main
        yield self.area
        yield self.queue_box
        yield self.attachments
        with Horizontal(id="composer-row"):
            yield Static(">", classes="caret")
            yield self.composer
        yield self.status

    def on_mount(self) -> None:
        self.register_theme(REWIND_THEME)
        self.theme = "rewind"
        self.main.sync(self.timeline.items)
        for entry in reversed(self.engine.session.view):
            if entry.usage is not None:
                self.note_usage(entry)
                break
        self.engine.session.subscribe(self.on_entry)
        self.engine.subscribe(self.on_engine)
        self.engine.agents.subscribe(self.on_agent)
        self.set_interval(0.25, self.tick)
        self.run_worker(self.load_limits())
        self.refresh_chrome()
        self.composer.focus()

    async def _available_models(self) -> list[ModelInfo]:
        models, _ = await copilot.available_models(
            self.commands.default, self.commands.settings.data_dir
        )
        return models

    async def load_limits(self) -> None:
        """Fetch the models' context limits (llama-swap gives one only once it's loaded)."""
        with contextlib.suppress(Exception):
            models = await self._models()
            self.limits = {m.id: m.context for m in models if m.context}
            self.refresh_chrome()

    @property
    def running(self) -> bool:
        return self.turn is not None and not self.turn.done()

    def refresh_chrome(self) -> None:
        info = self.commands.info
        timeline = self.timeline
        hosted = self.engine.config.model.hosted
        self.top.show(info.title, self.cwd, timeline.saved, timeline.unsent, hosted=hosted)
        self.status.show_settings(
            self.commands.model,
            info.thinking,
            info.check,
            info.memory,
            info.skills,
            Transcript.show_engine,
        )
        self.tick()

    def tick(self) -> None:
        live = self.main.live
        speed = live.tok_per_s() if live is not None else None
        stats = self.stats
        stats.live = speed is not None
        if speed is not None:
            stats.tok_s = speed
        stats.context = self.engine.context_tokens()
        stats.limit = self.limits.get(self.commands.model)
        stats.agents = sum(1 for a in self.engine.agents.agents.values() if a.status not in ENDED)
        focused = self.focused
        if isinstance(focused, AgentPane):
            stats.activity = f"{focused.agent.id}: s stops it · ↑↓ scroll · Esc back"
        elif not stats.activity.startswith(("░", "◆")):
            stats.activity = ""
        self.status.show_stats(stats)
        for pane in self.area.panes():
            if pane.agent.status == "running":
                pane.refresh_state()

    def note_usage(self, entry: MessageEntry) -> None:
        usage = entry.usage
        if usage is None:
            return
        if usage.completion_tokens and usage.completion_ms:
            self.stats.tok_s = usage.completion_tokens / usage.completion_ms * 1000
        if usage.prompt_tokens and usage.prompt_ms:
            fresh = usage.prompt_tokens - (usage.cached_tokens or 0)
            self.stats.prompt_tok_s = fresh / usage.prompt_ms * 1000 if fresh > 0 else None
        self.stats.prompt = usage.prompt_tokens
        self.stats.cached = usage.cached_tokens

    def set_activity(self, text: str) -> None:
        self.stats.activity = text
        self.tick()

    # the engine and its sub-agents

    def on_entry(self, entry: Entry) -> None:
        if not self.is_running:
            return
        reply = (
            isinstance(entry, MessageEntry)
            and isinstance(entry.message, AssistantMessage)
            and REFLECTION_TAG not in entry.tags
        )
        if reply:
            self.main.end_live()
        fold = self.timeline.apply(entry)
        self.main.sync(self.timeline.items, fresh=fold)
        if isinstance(entry, MessageEntry) and reply:
            self.note_usage(entry)
        if fold is not None:
            self.top.rewinding()
        self.refresh_chrome()

    def on_engine(self, event: EngineEvent) -> None:
        if not self.is_running:
            return
        match event:
            case Streaming(delta=delta):
                self.main.delta(delta)
            case Reflection(state="started"):
                self.set_activity("░ end-of-turn rewind check…")
            case Reflection():
                self.set_activity("")
            case Review(state="started"):
                self.set_activity("◆ reviewing memory and skills…")
            case Review():
                self.set_activity("")
            case Learned(text=text):
                self.main.add_notes([Note.of(f"◆ {text}", theme.CYAN)])
            case Queued(messages=messages):
                self.queue_box.show(messages)
            case _:
                pass

    def on_agent(self, event: PoolEvent) -> None:
        if not self.is_running:
            return
        agent = event.agent
        match event:
            case AgentStarted():
                self.area.add(agent)
            case AgentEntry(entry=entry):
                pane = self.area.pane(agent.id)
                if pane is None:
                    return
                if isinstance(entry, MessageEntry) and isinstance(entry.message, AssistantMessage):
                    pane.body.end_live()
                fold = pane.timeline.apply(entry)
                pane.body.sync(pane.timeline.items, fresh=fold)
            case AgentEngineEvent(event=Streaming(delta=delta)):
                pane = self.area.pane(agent.id)
                if pane is not None:
                    pane.body.delta(delta)
            case AgentStatus():
                pane = self.area.pane(agent.id)
                if pane is not None:
                    pane.refresh_state()
                    if agent.status in ENDED:
                        pane.body.end_live()
                if agent.parent is None and agent.background and agent.status in ENDED:
                    self.call_later(self.wake)
            case AgentIngested():
                self.area.leave(agent.id)
            case _:
                pass
        self.tick()

    # turns

    def start_turn(self, run: Callable[[], Awaitable[object]]) -> None:
        self.turn = asyncio.create_task(self._turn(run))

    async def _turn(self, run: Callable[[], Awaitable[object]]) -> None:
        try:
            await run()
        except asyncio.CancelledError:
            self.main.end_live()
            self.main.add_notes([Note.of("[turn interrupted]", theme.ACCENT)])
            self.hand_back(self.engine.drain_queue())
        except Exception as exc:
            self.main.end_live()
            self.main.add_notes([error(f"{type(exc).__name__}: {exc}")])
        finally:
            self.turn = None
            if self.commands.model not in self.limits:
                self.run_worker(self.load_limits())  # loaded now, it may have one
            self.refresh_chrome()
            if self.is_running:
                self.call_later(self.wake)

    def wake(self) -> None:
        """Start the idle main agent on what came in: queued messages, then sub-agent results."""
        if self.running:
            return
        if self.engine.queued:
            self.start_turn(self.engine.run_queued)
        elif self.engine.has_notes():
            self.start_turn(self.engine.run_notes)

    def hand_back(self, messages: list[UserMessage]) -> None:
        """Queued messages a stopped turn never took: back into the composer to edit or send."""
        if not messages:
            return
        texts = [joined_text(m.content) for m in messages]
        if self.composer.text.strip():
            texts.append(self.composer.text)
        self.composer.load_text("\n\n".join(t for t in texts if t))
        self.composer.move_cursor(self.composer.document.end)
        for message in messages:
            for part in message.content:
                if isinstance(part, ImagePart):
                    self.attachments.add_image("image", part)
        self.notify("Your queued messages are back in the box.")

    async def on_composer_submitted(self, message: Composer.Submitted) -> None:
        text = message.text.strip()
        command, _, rest = text.partition(" ")
        if text in ("/exit", "/quit"):
            self.composer.clear()
            await self.action_quit()
            return
        if command == "/rewound":
            self.composer.clear()
            if not self.main.toggle_last_fold():
                self.main.add_notes([Note.of("nothing rewound yet")])
            return
        if command == "/help":
            self.composer.clear()
            self.main.add_notes([*(await self.commands.run("/help") or []), *KEYS_HELP])
            return
        if command == "/engine":
            self.composer.clear()
            choice = rest.strip()
            if choice not in ("", "show", "hide"):
                self.main.add_notes([Note.of("usage: /engine [show|hide]")])
                return
            self.set_engine(None if not choice else choice == "show")
            return
        if command == "/model" and not rest.strip():
            self.composer.clear()
            self.run_worker(self.pick_model())
            return
        if command in COMMANDS:
            self.composer.clear()
            self.run_worker(self.run_command(text))
            return
        if not text and not self.attachments.images:
            return
        user = parse_user_input(message.text, self.cwd, self.attachments.take())
        self.composer.clear()
        if self.running:
            self.engine.queue(user)  # it goes in at the turn's next step
            return
        self.start_turn(lambda: self.engine.run(self.commands.titled(user)))
        self.refresh_chrome()

    def set_engine(self, show: bool | None) -> None:
        """Show or hide the engine's rewind prompts (None: toggle), in every transcript."""
        Transcript.show_engine = not Transcript.show_engine if show is None else show
        for transcript in [self.main, *(pane.body for pane in self.area.panes())]:
            transcript.rebuild()
        self.refresh_chrome()
        self.notify(f"Engine prompts {'shown' if Transcript.show_engine else 'hidden'}.")

    async def run_command(self, line: str) -> None:
        notes = await self.commands.run(line)
        if notes:
            self.main.add_notes(notes)
        self.refresh_chrome()

    async def pick_model(self) -> None:
        models, errors = await copilot.available_models(
            self.commands.default, self.commands.settings.data_dir
        )
        if errors:
            self.main.add_notes([error(f"listing models: {e}") for e in errors])
        if not models:
            self.notify("The endpoint listed no models; use /model <id>.", severity="warning")
            return
        options = [(m.id, m.name or "", bool(m.loaded)) for m in models]

        def chosen(model_id: str | None) -> None:
            if model_id and model_id != self.commands.model:
                self.run_worker(self.run_command(f"/model {model_id}"))

        self.push_screen(ModelPicker(options, self.commands.model), chosen)

    def on_queue_box_cancel(self, message: QueueBox.Cancel) -> None:
        taken = self.engine.unqueue(message.queue_id)
        if taken is not None:
            self.hand_back([taken])

    def on_composer_images_pasted(self, message: Composer.ImagesPasted) -> None:
        self.attachments.add(message.paths)
        names = ", ".join(p.name for p in message.paths)
        self.notify(f"Attached {names}; it goes with your next message.")

    async def on_setting_clicked(self, message: Setting.Clicked) -> None:
        info = self.commands.info
        match message.key:
            case "model":
                await self.pick_model()
                return
            case "engine":
                self.set_engine(None)
                return
            case "think":
                levels = list(THINKING_LEVELS)
                line = f"/think {levels[(levels.index(info.thinking) + 1) % len(levels)]}"
            case "check":
                line = f"/check {'off' if info.check else 'on'}"
            case _:
                modes = list(MODES)
                current = getattr(info, message.key)
                line = f"/{message.key} {modes[(modes.index(current) + 1) % len(modes)]}"
        notes = await self.commands.run(line)
        if notes:
            self.notify(notes[0].text)
        self.refresh_chrome()

    async def on_stop_requested(self, message: StopRequested) -> None:
        agent = self.engine.agents.agents.get(message.agent_id)
        if agent is not None and agent.status not in ENDED:
            await self.engine.agents.stop(agent, by="user")
            self.notify(f"Stopped {agent.id}; its parent is told you stopped it.")

    # keys

    def action_interrupt(self) -> None:
        if self.screen is not self.screen_stack[0]:
            self.pop_screen()
            return
        if self.running and self.turn is not None:
            self.turn.cancel()
        elif self.focused is not self.composer:
            self.composer.focus()

    def action_interrupt_or_copy(self) -> None:
        if self.running:
            self.action_interrupt()
            return
        selected = self.screen.get_selected_text()
        focused = self.focused
        if not selected and isinstance(focused, TextArea):
            selected = focused.selected_text
        if selected:
            self.copy_to_clipboard(selected)
            self.notify("Copied.")
            return
        # Ctrl+Q doesn't reach every terminal: a second Ctrl+C soon after quits too
        now = time.monotonic()
        if now - self._quit_armed <= QUIT_WINDOW:
            self.run_worker(self.action_quit())
            return
        self._quit_armed = now
        self.notify("Press Ctrl+C again to quit.", timeout=QUIT_WINDOW)

    async def action_quit_if_empty(self) -> None:
        if self.focused is self.composer and self.composer.text:
            self.composer.action_delete_right()
            return
        await self.action_quit()

    async def action_quit(self) -> None:
        self.run_worker(self._quit(), exclusive=True, group="quit")

    async def _quit(self) -> None:
        if self.turn is not None and not self.turn.done():
            self.turn.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self.turn
        if self.engine.reviewing:
            self.set_activity("◆ finishing the memory/skills review before quitting…")
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self.engine.settle(), 120)
        self.exit()

    def action_toggle_fold(self) -> None:
        if not self.main.toggle_last_fold():
            self.notify("Nothing rewound yet.")

    def action_next_agent(self) -> None:
        panes = self.area.panes()
        if not panes:
            self.notify("No sub-agents running.")
            return
        current = self.focused
        index = panes.index(current) + 1 if isinstance(current, AgentPane) else 0
        if index >= len(panes):
            self.composer.focus()
            return
        self.area.select(panes[index].agent.id)
        panes[index].focus()

    def action_focus_composer(self) -> None:
        self.composer.focus()
