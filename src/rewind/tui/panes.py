"""Sub-agent panes: one column each under the main agent, tabs when there's no room."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import ClassVar

from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.widgets import Static

from rewind import theme
from rewind.agents import ENDED, SubAgent
from rewind.history import Timeline
from rewind.tui.transcript import Transcript

MIN_COLUMN = 38
"""Narrower than this and the panes become tabs."""

STATE = {
    "running": "running",
    "paused": "‖ paused",
    "interrupted": "interrupted",
    "done": "✓ done · result waiting",
    "stopped": "■ stopped",
    "killed": "killed",
    "failed": "failed",
}


class StopRequested(Message):
    def __init__(self, agent_id: str) -> None:
        super().__init__()
        self.agent_id = agent_id


class StopButton(Static):
    def __init__(self, agent_id: str) -> None:
        super().__init__("■ stop", classes="stop")
        self.agent_id = agent_id
        self.tooltip = f"Stop {agent_id}; the agent that started it is told you stopped it"

    def on_click(self, event: events.Click) -> None:
        event.stop()
        self.post_message(StopRequested(self.agent_id))


class AgentPane(Vertical, can_focus=True):
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("s,delete", "stop", "stop agent"),
        Binding("up", "scroll(-1)", show=False),
        Binding("down", "scroll(1)", show=False),
        Binding("pageup", "scroll(-10)", show=False),
        Binding("pagedown", "scroll(10)", show=False),
        Binding("escape", "app.focus_composer", show=False),
    ]

    def __init__(self, agent: SubAgent) -> None:
        super().__init__(classes="pane")
        self.agent = agent
        self.timeline = Timeline.of(agent.engine.session)
        self.body = Transcript(classes="pane-body")
        self.body.can_focus = False
        self.state = Static(classes="state")
        self.stop_button = StopButton(agent.id)
        self.leaving = False

    def compose(self) -> ComposeResult:
        agent = self.agent
        label = f"{agent.id} ← {agent.parent}" if agent.parent else agent.id
        with Horizontal(classes="pane-head"):
            yield Static(Text(label, style=f"bold {theme.CYAN}"), classes="id")
            yield Static(Text(" ".join(agent.task.split()), style=theme.MUTED), classes="task")
            yield self.state
            yield self.stop_button
        yield self.body

    def on_mount(self) -> None:
        self.body.sync(self.timeline.items)
        self.refresh_state()

    def refresh_state(self) -> None:
        status = self.agent.status
        ended = status in ENDED
        text = STATE.get(status, status)
        colour = theme.MUTED
        if status == "running":
            bars = ("▓▒░", "▒░▓", "░▓▒")[int(time.monotonic() * 4) % 3]
            text, colour = f"{bars} running", theme.CYAN
        elif status in ("stopped", "killed", "failed"):
            colour = theme.ACCENT
        self.state.update(Text(text, style=colour))
        self.stop_button.display = not ended

    def action_scroll(self, lines: int) -> None:
        self.body.scroll_relative(y=lines, animate=False)

    def action_stop(self) -> None:
        if self.agent.status not in ENDED:
            self.post_message(StopRequested(self.agent.id))

    def glitch_out(self, done: Callable[[], None]) -> None:
        """Its result is with its parent now: glitch, then ``done`` (which removes it)."""
        if self.leaving:
            return
        self.leaving = True
        self.disabled = True
        steps = [
            ("glitch-a", -2, 1.0),
            ("glitch-b", 2, 0.9),
            ("glitch-a", -1, 0.7),
            ("glitch-b", 3, 0.5),
            ("glitch-a", -3, 0.3),
            ("glitch-b", 1, 0.15),
        ]

        def frame(i: int = 0) -> None:
            if i >= len(steps):
                done()
                return
            cls, dx, opacity = steps[i]
            self.set_class(cls == "glitch-a", "glitch-a")
            self.set_class(cls == "glitch-b", "glitch-b")
            self.styles.offset = (dx, 0)
            self.styles.opacity = opacity
            self.state.update(Text(theme.glitch("░▒▓ handed over ▓▒░", amount=0.5), theme.ACCENT))
            self.set_timer(0.09, lambda: frame(i + 1))

        frame()


class Tab(Static):
    def __init__(self, agent_id: str, *, selected: bool) -> None:
        super().__init__(f" {agent_id} ", classes="tab selected" if selected else "tab")
        self.agent_id = agent_id

    def on_click(self, event: events.Click) -> None:
        event.stop()
        area = next(a for a in self.ancestors if isinstance(a, AgentsArea))
        area.select(self.agent_id)


class AgentsArea(Vertical):
    """The bottom half: a column per sub-agent, or tabs if they'd be too narrow."""

    def __init__(self) -> None:
        super().__init__(id="agents")
        self.tabs = Horizontal(classes="tabs")
        self.row = Horizontal(classes="row")
        self.selected: str | None = None

    def compose(self) -> ComposeResult:
        yield self.tabs
        yield self.row

    def on_mount(self) -> None:
        self.display = False

    def panes(self) -> list[AgentPane]:
        return [p for p in self.row.children if isinstance(p, AgentPane) and not p.leaving]

    def pane(self, agent_id: str) -> AgentPane | None:
        return next((p for p in self.panes() if p.agent.id == agent_id), None)

    def add(self, agent: SubAgent) -> AgentPane:
        pane = AgentPane(agent)
        self.row.mount(pane)
        self.selected = agent.id
        self.relayout()
        return pane

    def leave(self, agent_id: str) -> None:
        pane = self.pane(agent_id)
        if pane is None:
            return

        def done() -> None:
            self.run_worker(self._drop(pane))

        pane.glitch_out(done)

    async def _drop(self, pane: AgentPane) -> None:
        await pane.remove()
        self.relayout()

    def select(self, agent_id: str) -> None:
        self.selected = agent_id
        self.relayout()

    def on_resize(self, event: events.Resize) -> None:
        self.relayout()

    def relayout(self) -> None:
        panes = self.panes()
        leaving = [p for p in self.row.children if isinstance(p, AgentPane) and p.leaving]
        self.display = bool(panes or leaving)
        if not self.display:
            return
        width = self.size.width or self.screen.size.width
        narrow = len(panes) > 1 and width / len(panes) < MIN_COLUMN
        ids = [p.agent.id for p in panes]
        if self.selected not in ids and ids:
            self.selected = ids[-1]
        self.tabs.display = narrow
        if narrow:
            self.tabs.remove_children()
            self.tabs.mount_all([Tab(i, selected=i == self.selected) for i in ids])
        for pane in panes:
            pane.display = not narrow or pane.agent.id == self.selected
