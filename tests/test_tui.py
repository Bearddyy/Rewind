"""The TUI, driven headless with scripted models."""

import argparse
import asyncio
import io
import sys
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path

import pytest
from helpers import FakeProvider, Reply, call, says
from test_agents import Router
from textual import events
from textual.pilot import Pilot

from rewind.cli import build_parser, use_tui
from rewind.commands import Commands
from rewind.config import ModelProfile, Settings
from rewind.engine import Engine, EngineConfig
from rewind.messages import AssistantMessage, ImagePart, UserMessage, joined_text
from rewind.provider import Completion, CompletionRequest, Delta, DeltaListener, ModelInfo, Provider
from rewind.store import SessionStore
from rewind.tools import ToolSet
from rewind.tools import rewind as rewind_tool
from rewind.tui.app import RewindApp
from rewind.tui.chrome import CancelQueued, Chip, QueuedRow
from rewind.tui.images import ascii_art, pasted_images
from rewind.tui.panes import AgentPane, StopButton, Tab
from rewind.tui.transcript import (
    AssistantView,
    FoldView,
    LiveView,
    NoteView,
    Transcript,
    UserView,
)

TOOLS = ("bash", "read", "rewind", "agent", "agents")


def png() -> bytes:
    """A 2x1 image: a red pixel and a blue one."""
    from PIL import Image

    image = Image.new("RGB", (2, 1))
    image.putpixel((0, 0), (255, 0, 0))
    image.putpixel((1, 0), (0, 0, 255))
    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


def make_app(
    tmp_path: Path,
    provider: Provider,
    *,
    base_url: str = "http://localhost:9",
    models: Sequence[ModelInfo] = (),
) -> tuple[RewindApp, Engine]:
    store = SessionStore(tmp_path / "data")
    info = store.create(tmp_path, memory="off", skills="off")

    def factory(_: ModelProfile) -> Provider:
        return provider

    engine = Engine(
        EngineConfig(
            model=ModelProfile("main", base_url, "fake"),
            cwd=tmp_path,
            home=tmp_path / ".home",
            reflect=False,
            memory="off",
            skills="off",
        ),
        session=store.open(info),
        tools=ToolSet.from_registry(TOOLS),
        provider_factory=factory,
    )
    commands = Commands(store, info, engine, engine.config.model, Settings.from_env())

    async def listed() -> list[ModelInfo]:
        return list(models)

    return RewindApp(commands, models=listed), engine


def drive(
    app: RewindApp,
    engine: Engine,
    script: Callable[[Pilot[None]], Awaitable[None]],
    size: tuple[int, int] = (150, 46),
) -> None:
    async def go() -> None:
        async with app.run_test(size=size) as pilot:
            await pilot.pause()
            await script(pilot)
        await engine.aclose()

    asyncio.run(go())


async def settle(pilot: Pilot[None], until: Callable[[], bool], tries: int = 200) -> None:
    for _ in range(tries):
        if until():
            return
        await pilot.pause(0.02)
    raise AssertionError("timed out waiting")


async def send(pilot: Pilot[None], app: RewindApp, text: str) -> None:
    app.composer.load_text(text)
    await pilot.press("enter")


def fake(tmp_path: Path, replies: Sequence[Reply]) -> tuple[RewindApp, Engine, FakeProvider]:
    provider = FakeProvider(replies)
    app, engine = make_app(tmp_path, provider)
    return app, engine, provider


def test_a_reply_streams_in_and_lands(tmp_path: Path) -> None:
    app, engine, _ = fake(
        tmp_path,
        [AssistantMessage(content="Hello **there**.", reasoning="let me think about it")],
    )

    async def script(pilot: Pilot[None]) -> None:
        await send(pilot, app, "hi")
        await settle(pilot, lambda: not app.running and bool(app.main.query(AssistantView)))
        assert not app.main.query(LiveView)
        assert next(v.message for v in app.main.query(UserView)) == UserMessage.of("hi")
        assert app.commands.info.title == "hi"
        assert app.composer.text == ""

    drive(app, engine, script)


def test_enter_sends_and_ctrl_j_makes_a_new_line(tmp_path: Path) -> None:
    app, engine, provider = fake(tmp_path, [says(text="ok")])

    async def script(pilot: Pilot[None]) -> None:
        await pilot.press("a", "ctrl+j", "b")
        assert app.composer.text == "a\nb"
        await pilot.press("enter")
        await settle(pilot, lambda: not app.running and bool(provider.requests))
        sent = provider.requests[0].messages[-1]
        assert isinstance(sent, UserMessage) and sent == UserMessage.of("a\nb")

    drive(app, engine, script)


def three_agents() -> Router:
    task = "go"
    return Router(
        {
            task: [
                says(
                    call("agent", prompt="one", wait=False),
                    call("agent", prompt="two", wait=False),
                    call("agent", prompt="three", wait=False),
                    text="started three",
                ),
                says(text="waiting"),
                says(text="all in"),
            ],
            "one": [None, says(text="one done")],
            "two": [None, says(text="two done")],
            "three": [None, says(text="three done")],
        }
    )


def test_sub_agents_get_a_column_each_and_glitch_out_when_handed_over(tmp_path: Path) -> None:
    router = three_agents()
    app, engine = make_app(tmp_path, router)

    async def script(pilot: Pilot[None]) -> None:
        await send(pilot, app, "go")
        await settle(pilot, lambda: len(app.area.panes()) == 3 and len(router.release) == 3)
        assert app.area.display and not app.area.tabs.display
        assert all(p.display for p in app.area.panes())
        widths = {p.size.width for p in app.area.panes()}
        assert min(widths) >= 45, widths
        for event in router.release.values():
            event.set()
        await settle(pilot, lambda: not app.area.panes() and not app.area.display, tries=400)
        await settle(pilot, lambda: not app.running)
        replies = [v.message.content for v in app.main.query(AssistantView)]
        assert "all in" in replies

    drive(app, engine, script)


def test_the_stop_button_stops_it_as_the_user(tmp_path: Path) -> None:
    router = three_agents()
    app, engine = make_app(tmp_path, router)

    async def script(pilot: Pilot[None]) -> None:
        await send(pilot, app, "go")
        await settle(pilot, lambda: len(app.area.panes()) == 3 and len(router.release) == 3)
        pane = app.area.pane("a2")
        assert pane is not None
        await pilot.click(pane.query_one(StopButton))
        await settle(pilot, lambda: engine.agents.agents["a2"].status == "stopped")
        assert "stopped by the user" in engine.agents.agents["a2"].result
        for event in router.release.values():
            event.set()
        await settle(pilot, lambda: not app.area.panes(), tries=400)

    drive(app, engine, script)


def test_s_stops_the_focused_pane_and_ctrl_n_moves_between_them(tmp_path: Path) -> None:
    router = three_agents()
    app, engine = make_app(tmp_path, router)

    async def script(pilot: Pilot[None]) -> None:
        await send(pilot, app, "go")
        await settle(pilot, lambda: len(app.area.panes()) == 3 and len(router.release) == 3)
        await pilot.press("ctrl+n")
        assert isinstance(app.focused, AgentPane) and app.focused.agent.id == "a1"
        await pilot.press("ctrl+n")
        assert isinstance(app.focused, AgentPane) and app.focused.agent.id == "a2"
        await pilot.press("s")
        await settle(pilot, lambda: engine.agents.agents["a2"].status == "stopped")
        await pilot.press("escape")
        assert app.focused is app.composer
        for event in router.release.values():
            event.set()
        await settle(pilot, lambda: not app.area.panes(), tries=400)

    drive(app, engine, script)


def test_narrow_terminals_get_tabs(tmp_path: Path) -> None:
    router = three_agents()
    app, engine = make_app(tmp_path, router)

    async def script(pilot: Pilot[None]) -> None:
        await send(pilot, app, "go")
        await settle(pilot, lambda: len(app.area.panes()) == 3 and len(router.release) == 3)
        await pilot.pause()
        assert app.area.tabs.display
        assert [p.agent.id for p in app.area.panes() if p.display] == ["a3"]
        tab = next(t for t in app.area.tabs.query(Tab) if t.agent_id == "a1")
        await pilot.click(tab)
        assert [p.agent.id for p in app.area.panes() if p.display] == ["a1"]
        for event in router.release.values():
            event.set()
        await settle(pilot, lambda: not app.area.panes(), tries=400)

    drive(app, engine, script, size=(90, 40))


def test_a_background_result_wakes_the_idle_main_agent(tmp_path: Path) -> None:
    router = Router(
        {
            "go": [
                says(call("agent", prompt="slow", wait=False)),
                says(text="started it"),
                says(text="got the slow result"),
            ],
            "slow": [None, says(text="slow done")],
        }
    )
    app, engine = make_app(tmp_path, router)

    async def script(pilot: Pilot[None]) -> None:
        await send(pilot, app, "go")
        await settle(pilot, lambda: not app.running and "slow" in router.release)
        router.release["slow"].set()
        await settle(
            pilot,
            lambda: any(
                v.message.content == "got the slow result" for v in app.main.query(AssistantView)
            ),
        )

    drive(app, engine, script)


def test_escape_interrupts_a_turn(tmp_path: Path) -> None:
    router = Router({"go": [None, says(text="never")]})
    app, engine = make_app(tmp_path, router)

    async def script(pilot: Pilot[None]) -> None:
        await send(pilot, app, "go")
        await settle(pilot, lambda: "go" in router.release)
        await pilot.press("escape")
        await settle(pilot, lambda: not app.running)
        notes = [v.notes[0].text for v in app.main.query(NoteView)]
        assert "[turn interrupted]" in notes

    drive(app, engine, script)


def test_a_rewind_folds_and_ctrl_o_opens_it(tmp_path: Path) -> None:
    app, engine, _ = fake(
        tmp_path,
        [
            says(call("bash", command="echo one")),
            says(call("rewind", to="drop_work", summary="echoed one")),
            says(text="done"),
        ],
    )

    async def script(pilot: Pilot[None]) -> None:
        await send(pilot, app, "echo things")
        await settle(pilot, lambda: not app.running and bool(app.main.query(FoldView)))
        fold = app.main.query_one(FoldView)
        assert not fold.inner.display
        await pilot.press("ctrl+o")
        assert fold.open and fold.inner.display and fold.inner.children
        assert app.timeline.saved != 0

    drive(app, engine, script)


def test_commands_and_clickable_settings(tmp_path: Path) -> None:
    app, engine, _ = fake(tmp_path, [])

    async def script(pilot: Pilot[None]) -> None:
        await send(pilot, app, "/think high")
        await settle(pilot, lambda: app.commands.info.thinking == "high")
        assert engine.config.thinking == "high"
        await pilot.click("#set-check")
        await settle(pilot, lambda: not app.commands.info.check)
        assert not engine.config.reflect
        await pilot.click("#set-memory")
        await settle(pilot, lambda: app.commands.info.memory == "learn")
        await send(pilot, app, "/help")
        await settle(pilot, lambda: bool(app.main.query(NoteView)))

    drive(app, engine, script)


def test_engine_prompts_are_hidden_unless_shown(tmp_path: Path) -> None:
    app, engine, _ = fake(
        tmp_path,
        [
            says(call("bash", command=f"yes {'x' * 99} | head -n 190")),  # ~4.7k tokens: hint
            says(call("rewind", to="drop_work", summary="printed x")),  # taken: it stays
            says(text="done"),
        ],
    )

    def prompts() -> int:
        return len(app.main.query(".engine"))

    async def script(pilot: Pilot[None]) -> None:
        try:
            await send(pilot, app, "print things")
            await settle(pilot, lambda: not app.running)
            assert any(rewind_tool.is_hint(e) for e in engine.session.view)
            assert prompts() == 0
            await send(pilot, app, "/engine show")
            await settle(pilot, lambda: prompts() == 1)
            await pilot.click("#set-engine")
            await settle(pilot, lambda: prompts() == 0)
        finally:
            Transcript.show_engine = False

    drive(app, engine, script)


def test_a_dropped_image_path_attaches_the_image(tmp_path: Path) -> None:
    (tmp_path / "dot s.png").write_bytes(png())
    app, engine, provider = fake(tmp_path, [says(text="a tiny square")])

    async def script(pilot: Pilot[None]) -> None:
        app.composer.post_message(events.Paste(f"'{tmp_path / 'dot s.png'}'"))
        await settle(pilot, lambda: bool(app.attachments.query(Chip)))
        assert app.composer.text == ""
        await send(pilot, app, "what is this")
        await settle(pilot, lambda: not app.running and bool(provider.requests))
        sent = provider.requests[0].messages[-1]
        assert isinstance(sent, UserMessage)
        assert any(isinstance(p, ImagePart) for p in sent.content)
        assert not app.attachments.images and not app.attachments.display
        (art,) = app.main.query_one(UserView).previews
        assert art.plain and set(art.plain) <= set("░▒▓█\n")

    drive(app, engine, script)


def test_pasted_paths_and_ascii_previews(tmp_path: Path) -> None:
    (tmp_path / "a b.png").write_bytes(png())
    (tmp_path / "c.png").write_bytes(png())
    assert pasted_images(f"{tmp_path}/a\\ b.png", tmp_path) == [tmp_path / "a b.png"]
    assert pasted_images(f"file://{tmp_path}/a%20b.png 'c.png'", tmp_path) == [
        tmp_path / "a b.png",
        tmp_path / "c.png",
    ]
    assert pasted_images("just some text", tmp_path) is None
    assert pasted_images(f"{tmp_path}/c.png and more", tmp_path) is None
    art = ascii_art(ImagePart.from_bytes(png(), "image/png"), width=2)
    assert art.plain.count("\n") == 0 and len(art.plain) == 2
    assert len({str(span.style) for span in art.spans}) == 2  # each cell in its own colour


class Tty:
    def isatty(self) -> bool:
        return True


def test_the_tui_is_only_for_an_interactive_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    parser = build_parser()
    assert parser.description is not None and "full-screen TUI" in parser.description

    def args(*argv: str) -> argparse.Namespace:
        return parser.parse_args(list(argv))

    assert not use_tui(args())  # under pytest stdin isn't a terminal
    monkeypatch.setattr(sys, "stdin", Tty())
    monkeypatch.setattr(sys, "stdout", Tty())
    assert use_tui(args())
    assert not use_tui(args("--plain"))
    assert not use_tui(args("a", "prompt"))


def test_enter_while_running_queues_for_the_next_step(tmp_path: Path) -> None:
    router = Router({"go": [None, says(text="first answer"), says(text="answered the extra")]})
    app, engine = make_app(tmp_path, router)

    async def script(pilot: Pilot[None]) -> None:
        await send(pilot, app, "go")
        await settle(pilot, lambda: "go" in router.release)
        await send(pilot, app, "also this")
        await settle(pilot, lambda: bool(app.queue_box.query(QueuedRow)))
        assert app.queue_box.display and app.composer.text == ""
        assert app.running  # nothing was stopped
        router.release["go"].set()
        await settle(pilot, lambda: not app.running)
        assert not app.queue_box.display
        users = [joined_text(v.message.content) for v in app.main.query(UserView)]
        assert users == ["go", "also this"]
        replies = [v.message.content for v in app.main.query(AssistantView)]
        assert replies[-1] == "answered the extra"

    drive(app, engine, script)


def test_cancelling_or_stopping_hands_queued_messages_back(tmp_path: Path) -> None:
    router = Router({"go": [None, says(text="never")]})
    app, engine = make_app(tmp_path, router)

    async def script(pilot: Pilot[None]) -> None:
        await send(pilot, app, "go")
        await settle(pilot, lambda: "go" in router.release)
        await send(pilot, app, "take me back")
        await settle(pilot, lambda: bool(app.queue_box.query(QueuedRow)))
        await pilot.click(app.queue_box.query_one(CancelQueued))
        await settle(pilot, lambda: not engine.queued)
        assert app.composer.text == "take me back"
        await pilot.press("enter")  # queue it again
        await settle(pilot, lambda: bool(engine.queued))
        await pilot.press("escape")  # stop the turn: it comes back to the box, nothing runs
        await settle(pilot, lambda: not app.running and app.composer.text == "take me back")
        assert not engine.queued and not app.queue_box.display
        await pilot.pause(0.2)
        assert not app.running

    drive(app, engine, script)


def test_the_bars_show_how_full_the_context_is_and_what_rewinds_kept_out(tmp_path: Path) -> None:
    def bars(name: str, base_url: str) -> tuple[str, str]:
        provider = FakeProvider([AssistantMessage(content="ok")])
        app, engine = make_app(
            tmp_path / name,
            provider,
            base_url=base_url,
            models=[ModelInfo("fake", context=1000)],
        )
        seen: list[tuple[str, str]] = []

        async def script(pilot: Pilot[None]) -> None:
            await settle(pilot, lambda: "fake" in app.limits)
            app.tick()
            await pilot.pause()
            seen.append((str(app.top.saved.render()), str(app.status.stats.render())))

        drive(app, engine, script)
        return seen[0]

    top, status = bars("local", "http://localhost:9")  # your own machine: what rewinds took out
    assert "saved" in top and "/1.0k" in status and status.split()[0] in "○◔◑◕●"
    top, _ = bars("hosted", "https://api.example.com/v1")  # someone else's: what was never sent
    assert "unsent" in top


def test_ctrl_c_twice_quits_when_there_is_nothing_to_interrupt(tmp_path: Path) -> None:
    app, engine, _ = fake(tmp_path, [AssistantMessage(content="ok")])

    async def script(pilot: Pilot[None]) -> None:
        await pilot.press("ctrl+c")
        await pilot.pause()
        assert app.is_running  # the first only says how
        await pilot.press("ctrl+c")
        await settle(pilot, lambda: not app.is_running)

    drive(app, engine, script)


class SlowProvider(FakeProvider):
    """Streams each reply a line at a time, like a model writing it."""

    async def complete(
        self, request: CompletionRequest, on_delta: DeltaListener | None = None
    ) -> Completion:
        self.requests.append(request)
        message = self.replies.pop(0)
        assert isinstance(message, AssistantMessage)
        for line in message.content.splitlines(keepends=True):
            if on_delta is not None:
                on_delta(Delta("text", line))
            await asyncio.sleep(0.03)
        return Completion(message)


def test_the_chat_follows_a_streaming_reply_until_you_scroll_up(tmp_path: Path) -> None:
    long = "\n\n".join(f"Paragraph {n} of a long reply." for n in range(80))
    provider = SlowProvider([AssistantMessage(content=long), AssistantMessage(content=long)])
    app, engine = make_app(tmp_path, provider)

    def at_end() -> bool:
        return app.main.scroll_y >= app.main.max_scroll_y - 1

    async def script(pilot: Pilot[None]) -> None:
        await send(pilot, app, "write a lot")
        seen = 0
        while app.running or app.main.live is not None:
            await pilot.pause(0.1)
            if app.main.max_scroll_y > 0:
                seen += 1
                assert at_end(), f"lost the end while streaming ({app.main.scroll_y=})"
        assert seen > 3 and at_end()
        # scrolled up, it stays put while the next reply streams in
        await send(pilot, app, "more")
        await settle(pilot, lambda: app.main.live is not None and app.main.max_scroll_y > 0)
        app.main.scroll_home(animate=False, immediate=True)
        await settle(pilot, lambda: not app.running)
        assert app.main.scroll_y < app.main.max_scroll_y / 2

    drive(app, engine, script, size=(100, 30))
