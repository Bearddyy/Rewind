"""Messages the user sends while a turn runs go in at its next step."""

import asyncio
from pathlib import Path

from helpers import call, make_engine, says
from test_agents import Router

from rewind.engine import Engine, Queued
from rewind.messages import AssistantMessage, ToolMessage, UserMessage, joined_text
from rewind.web.server import ChatManager


def user_texts(engine: Engine) -> list[str]:
    return [joined_text(m.content) for m in engine.session.messages() if isinstance(m, UserMessage)]


def test_a_message_sent_during_a_tool_step_goes_in_before_the_next_request(
    tmp_path: Path,
) -> None:
    engine: Engine | None = None

    def working() -> AssistantMessage:
        assert engine is not None
        engine.queue(UserMessage.of("also count the blank lines"))
        return says(call("bash", command="echo hi"))

    engine, provider = make_engine(tmp_path, [working, says(text="done, blanks too")])
    reply = asyncio.run(engine.run("count lines"))
    assert reply.content == "done, blanks too"
    second = provider.requests[1].messages
    assert isinstance(second[-2], ToolMessage)  # after the tool result, before the next request
    assert second[-1] == UserMessage.of("also count the blank lines")
    assert provider.requests[1].initiator == "user"  # it answers the user
    assert not engine.queued


def test_a_message_sent_during_the_final_reply_is_answered_in_the_same_turn(
    tmp_path: Path,
) -> None:
    engine: Engine | None = None

    def answering() -> AssistantMessage:
        assert engine is not None
        engine.queue(UserMessage.of("and in French?"))
        return says(text="Hello")

    engine, provider = make_engine(tmp_path, [answering, says(text="Bonjour")])
    reply = asyncio.run(engine.run("say hello"))
    assert reply.content == "Bonjour"
    assert len(provider.requests) == 2
    assert user_texts(engine) == ["say hello", "and in French?"]


def test_queued_after_the_turn_ends_start_the_next_one_in_order(tmp_path: Path) -> None:
    engine, provider = make_engine(tmp_path, [says(text="one"), says(text="two and three")])
    asyncio.run(engine.run("first"))
    engine.queue(UserMessage.of("second"))
    engine.queue(UserMessage.of("third"))
    reply = asyncio.run(engine.run_queued())
    assert reply is not None and reply.content == "two and three"
    assert user_texts(engine) == ["first", "second", "third"]
    assert len(provider.requests) == 2
    assert asyncio.run(engine.run_queued()) is None


def test_unqueue_and_drain_take_messages_back(tmp_path: Path) -> None:
    engine, _ = make_engine(tmp_path, [])
    seen: list[int] = []
    engine.subscribe(lambda e: seen.append(len(e.messages)) if isinstance(e, Queued) else None)
    first = engine.queue(UserMessage.of("a"))
    engine.queue(UserMessage.of("b"))
    taken = engine.unqueue(first)
    assert taken == UserMessage.of("a")
    assert engine.unqueue(first) is None
    assert engine.drain_queue() == [UserMessage.of("b")]
    assert engine.drain_queue() == []
    assert seen == [1, 2, 1, 0]


def web_manager(tmp_path: Path, router: Router) -> ChatManager:
    from rewind.config import ModelProfile, Settings
    from rewind.provider import Provider
    from rewind.web.server import ChatManager, ServerConfig

    profile = ModelProfile("main", "http://unused", "fake")

    def factory(_: ModelProfile) -> Provider:
        return router

    return ChatManager(
        ServerConfig(
            settings=Settings(profiles={"main": profile}, data_dir=tmp_path / "data"),
            default_cwd=tmp_path,
            model=profile,
            provider_factory=factory,
        )
    )


def test_web_stop_hands_queued_messages_back_and_starts_nothing(tmp_path: Path) -> None:
    router = Router({"go": [None, says(text="never")]})
    manager = web_manager(tmp_path, router)

    async def go() -> None:
        info = manager.store.create(tmp_path, memory="off", skills="off", check=False)
        chat = await manager.open(info.id)
        events: asyncio.Queue[dict[str, object]] = asyncio.Queue()
        chat.queues.add(events)
        await manager.send(chat, UserMessage.of("go"))
        while "go" not in router.release:
            await asyncio.sleep(0)
        chat.engine.queue(UserMessage.of("one more thing"))
        assert [q["text"] for q in chat.snapshot()["queued"]] == ["one more thing"]
        assert chat.task is not None
        first = chat.task
        first.cancel()
        await asyncio.gather(first, return_exceptions=True)
        for _ in range(20):
            await asyncio.sleep(0)
        assert chat.task is first  # no turn started from the queue
        seen: list[dict[str, object]] = []
        while not events.empty():
            seen.append(events.get_nowait())
        handed = [e for e in seen if e["type"] == "requeue"]
        assert handed and handed[0]["text"] == "one more thing"
        assert chat.snapshot()["queued"] == []
        await manager.close_all()

    asyncio.run(go())


def test_web_wakes_an_idle_chat_with_a_message_queued_as_the_turn_ended(tmp_path: Path) -> None:
    router = Router({"go": [says(text="first"), says(text="answered late")]})
    manager = web_manager(tmp_path, router)

    async def go() -> None:
        info = manager.store.create(tmp_path, memory="off", skills="off", check=False)
        chat = await manager.open(info.id)
        await manager.send(chat, UserMessage.of("go"))
        assert chat.task is not None
        first = chat.task
        await first
        for _ in range(5):
            await asyncio.sleep(0)
        assert chat.task is first and not chat.running
        chat.engine.queue(UserMessage.of("late"))  # sent as the turn was finishing
        manager.wake(chat)
        assert chat.task is not first
        await chat.task
        replies = [m.content for m in chat.session.messages() if isinstance(m, AssistantMessage)]
        assert replies == ["first", "answered late"]
        assert user_texts(chat.engine) == ["go", "late"] and not chat.engine.queued
        await manager.close_all()

    asyncio.run(go())


def test_web_routes_queue_while_running_and_take_back(tmp_path: Path) -> None:
    import httpx

    from rewind.web.server import ServerConfig, create_app

    router = Router({"go": [None, says(text="done"), says(text="done too")]})
    manager = web_manager(tmp_path, router)
    config: ServerConfig = manager.config

    async def go() -> None:
        app = create_app(config)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            chat = (await client.post("/api/sessions", json={"check": False})).json()
            base = f"/api/sessions/{chat['id']}"
            assert (await client.post(f"{base}/messages", json={"text": "go"})).status_code == 202
            while "go" not in router.release:
                await asyncio.sleep(0)
            queued = (await client.post(f"{base}/messages", json={"text": "also"})).json()
            assert queued["queued"]
            gone = await client.delete(f"{base}/queue/{queued['queued']}")
            assert gone.status_code == 200
            again = await client.delete(f"{base}/queue/{queued['queued']}")
            assert again.status_code == 404
            await client.post(f"{base}/interrupt")

    asyncio.run(go())
