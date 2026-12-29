# Starlette's TestClient is untyped with the httpx backend.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
import asyncio
from pathlib import Path

import pytest
from helpers import FakeProvider, call, says
from starlette.testclient import TestClient

from rewind.config import ModelProfile, Settings
from rewind.messages import UserMessage, joined_text
from rewind.provider import Provider
from rewind.store import SessionLocked, SessionStore
from rewind.web.server import ChatManager, ServerConfig, create_app


def config(tmp_path: Path, provider: FakeProvider) -> ServerConfig:
    profile = ModelProfile("main", "http://unused", "fake")

    def factory(_: ModelProfile) -> Provider:
        return provider

    return ServerConfig(
        settings=Settings(profiles={"main": profile}, data_dir=tmp_path / "data"),
        default_cwd=tmp_path,
        model=profile,
        provider_factory=factory,
    )


def test_rest_lifecycle(tmp_path: Path) -> None:
    app = create_app(config(tmp_path, FakeProvider([])))
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/sw.js").headers["service-worker-allowed"] == "/"
        assert client.get("/manifest.webmanifest").json()["short_name"] == "Rewind."
        created = client.post("/api/sessions", json={}).json()
        assert created["cwd"] == str(tmp_path.resolve())
        assert client.post("/api/sessions", json={"cwd": "/nope/missing"}).status_code == 400
        renamed = client.patch(f"/api/sessions/{created['id']}", json={"title": "hello"}).json()
        assert renamed["title"] == "hello"
        listed = client.get("/api/sessions").json()["sessions"]
        assert [s["id"] for s in listed] == [created["id"]]
        assert client.post(f"/api/sessions/{created['id']}/messages", json={}).status_code == 400
        assert client.post(f"/api/sessions/{created['id']}/archive").status_code == 200
        assert client.get("/api/sessions").json()["sessions"] == []
        assert (tmp_path / "data" / "sessions" / "archive" / f"{created['id']}.meta.json").exists()


def test_file_upload_is_saved_and_added_to_the_message(tmp_path: Path) -> None:
    provider = FakeProvider([says(text="done")])
    app = create_app(config(tmp_path, provider))
    with TestClient(app) as client:
        chat = client.post("/api/sessions", json={"check": False}).json()
        response = client.post(
            f"/api/sessions/{chat['id']}/messages",
            data={"text": "Summarize these files.", "images": "[]"},
            files=[
                ("files", ("notes.txt", b"hello upload", "text/plain")),
                ("files", ("notes.txt", b"second upload", "text/plain")),
            ],
        )
        assert response.status_code == 202, response.text
        live = app.state.manager.chats[chat["id"]]
        assert live.task is not None

        async def wait_for_turn() -> None:
            await live.task

        client.portal.call(wait_for_turn)  # type: ignore[attr-defined]
        user = next(m for m in live.session.messages() if m.role == "user")
        text = joined_text(user.content)
        assert text.startswith("Summarize these files.")
        paths = [line[2:] for line in text.splitlines() if line.startswith("- ")]
        assert len(paths) == 2
        assert Path(paths[0]).read_bytes() == b"hello upload"
        assert Path(paths[1]).read_bytes() == b"second upload"
        assert [Path(path).name for path in paths] == ["notes.txt", "notes.txt"]
        assert len({Path(path).parent for path in paths}) == 2  # equal names cannot overwrite


def test_file_upload_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("rewind.web.server.MAX_UPLOAD_FILE_BYTES", 4)
    app = create_app(config(tmp_path, FakeProvider([])))
    with TestClient(app) as client:
        chat = client.post("/api/sessions", json={}).json()
        response = client.post(
            f"/api/sessions/{chat['id']}/messages",
            data={"text": "Read it"},
            files={"files": ("large.txt", b"12345", "text/plain")},
        )
        assert response.status_code == 400
        assert "larger than" in response.json()["error"]
        assert not app.state.manager.chats[chat["id"]].session.messages()


def test_delete_removes_a_chat_for_good(tmp_path: Path) -> None:
    provider = FakeProvider([says(text="hi")])
    app = create_app(config(tmp_path, provider))
    sessions = tmp_path / "data" / "sessions"
    with TestClient(app) as client:
        chat = client.post("/api/sessions", json={}).json()
        client.post(f"/api/sessions/{chat['id']}/messages", json={"text": "hello"})
        app.state.manager.store.root.joinpath(chat["id"]).mkdir(exist_ok=True)  # scratch dir
        assert client.delete(f"/api/sessions/{chat['id']}").status_code == 200
        assert client.get("/api/sessions").json()["sessions"] == []
        assert not list(sessions.glob(f"{chat['id']}*"))
        assert client.delete(f"/api/sessions/{chat['id']}").status_code == 404


def test_delete_refuses_a_chat_open_elsewhere(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "data")
    info = store.create(tmp_path)
    with store.lock(info.id), pytest.raises(SessionLocked):
        store.delete(info.id)
    assert store.get(info.id).id == info.id


def test_chat_turn_titles_and_locks(tmp_path: Path) -> None:
    provider = FakeProvider([says(call("bash", command="echo hi")), says(text="said hi")])
    manager = ChatManager(config(tmp_path, provider))

    async def go() -> None:
        info = manager.store.create(tmp_path)
        chat = await manager.open(info.id)
        queue: asyncio.Queue[dict[str, object]] = asyncio.Queue()
        chat.queues.add(queue)
        from rewind.messages import UserMessage

        await manager.send(chat, UserMessage.of("please say hi to everyone"))
        assert chat.task is not None
        await chat.task
        kinds: list[object] = []
        while not queue.empty():
            kinds.append((await queue.get())["type"])
        assert kinds[0] == "turn" and kinds[-1] == "turn"
        assert "tool_started" in kinds and kinds.count("entry") == 4
        assert chat.info.title == "please say hi to everyone"
        assert manager.store.get(info.id).title == "please say hi to everyone"
        # Another process (here: another store) cannot open the same chat.
        with pytest.raises(SessionLocked):
            SessionStore(tmp_path / "data").hold(info.id)
        await manager.close_all()
        SessionStore(tmp_path / "data").hold(info.id)

    asyncio.run(go())


def test_restart_recreates_engine_and_preserves_conversation(tmp_path: Path) -> None:
    app = create_app(config(tmp_path, FakeProvider([])))
    with TestClient(app) as client:
        chat = client.post("/api/sessions", json={}).json()
        session_id = chat["id"]
        assert client.post(f"/api/sessions/{session_id}/restart").status_code == 200
        manager = app.state.manager
        old_engine = manager.chats[session_id].engine
        manager.chats[session_id].session.append(UserMessage.of("keep this"))
        assert client.post(f"/api/sessions/{session_id}/restart").status_code == 200
        new_chat = manager.chats[session_id]
        assert new_chat.engine is not old_engine
        assert any("keep this" in joined_text(m.content) for m in new_chat.session.messages())
        assert 'data-action="restart"' in client.get("/").text


def test_store_find(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    first = store.create(tmp_path)
    assert store.find("latest").id == first.id
    assert store.find(first.id[:18]).id == first.id
    with pytest.raises(KeyError):
        store.find("zzz")


def test_deltas_are_broadcast(tmp_path: Path) -> None:
    provider = FakeProvider([says(text="streamed reply")])
    manager = ChatManager(config(tmp_path, provider))

    async def go() -> list[dict[str, object]]:
        from rewind.messages import UserMessage

        info = manager.store.create(tmp_path)
        chat = await manager.open(info.id)
        queue: asyncio.Queue[dict[str, object]] = asyncio.Queue()
        chat.queues.add(queue)
        await manager.send(chat, UserMessage.of("hi"))
        assert chat.task is not None
        await chat.task
        await manager.close_all()
        return [queue.get_nowait() for _ in range(queue.qsize())]

    events = asyncio.run(go())
    text = "".join(str(e["text"]) for e in events if e["type"] == "delta")
    assert text.strip() == "streamed reply"


def test_rewinds_arrive_as_folds(tmp_path: Path) -> None:
    provider = FakeProvider(
        [
            says(call("bash", command="echo hi")),
            says(call("rewind", to="drop_work", summary="Said hi.")),
            says(text="hi"),
        ]
    )
    manager = ChatManager(config(tmp_path, provider))

    async def go() -> tuple[list[dict[str, object]], dict[str, object]]:
        from rewind.messages import UserMessage

        info = manager.store.create(tmp_path)
        chat = await manager.open(info.id)
        queue: asyncio.Queue[dict[str, object]] = asyncio.Queue()
        chat.queues.add(queue)
        await manager.send(chat, UserMessage.of("say hi"))
        assert chat.task is not None
        await chat.task
        snapshot = chat.snapshot()
        await manager.close_all()
        return [queue.get_nowait() for _ in range(queue.qsize())], snapshot

    events, snapshot = asyncio.run(go())
    (cut,) = [e for e in events if e["type"] == "cut"]
    fold = cut["fold"]
    assert (
        isinstance(fold, dict) and fold["type"] == "fold" and fold["reason"] == "rewind:drop_work"
    )
    items = snapshot["items"]
    assert isinstance(items, list)
    # the user's message, the fold, the short rewind call, its note, the reply
    assert [i["type"] for i in items] == ["message", "fold", "message", "message", "message"]
    assert snapshot["saved"] == cut["saved"]
    # each entry and cut carries the context size; the cut changes it by the fold's net saving
    sizes = [e["context"] for e in events if e["type"] in ("entry", "cut")]
    assert all(isinstance(n, int) and n > 0 for n in sizes)
    assert snapshot["context"] == sizes[-1]
    (before, *_) = [e for e in reversed(events[: events.index(cut)]) if e["type"] == "entry"]
    assert isinstance(before["context"], int) and isinstance(cut["context"], int)
    assert cut["context"] == before["context"] - fold["saved"]


def test_static_files_are_revalidated(tmp_path: Path) -> None:
    app = create_app(config(tmp_path, FakeProvider([])))
    with TestClient(app) as client:
        response = client.get("/static/style.css")
        assert response.status_code == 200
        assert response.headers["cache-control"] == "no-cache"
