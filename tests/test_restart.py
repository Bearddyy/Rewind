"""Restarting the web server once nothing is busy (``rewind restart``)."""

# Starlette's TestClient is untyped with the httpx backend.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
import asyncio
from pathlib import Path

import pytest
from helpers import FakeProvider
from starlette.testclient import TestClient
from test_web import config

from rewind.cli import restart_main
from rewind.web.server import ChatManager, create_app, source_root


def test_a_restart_waits_until_no_chat_is_busy(tmp_path: Path) -> None:
    manager = ChatManager(config(tmp_path, FakeProvider([])))
    stopped: list[bool] = []
    manager.shutdown = lambda: stopped.append(True)

    async def go() -> None:
        info = manager.store.create(tmp_path)
        chat = await manager.open(info.id)
        queue: asyncio.Queue[dict[str, object]] = asyncio.Queue()
        chat.queues.add(queue)
        turn = asyncio.Event()

        async def going() -> None:  # a turn that is still going
            await turn.wait()

        chat.task = asyncio.create_task(going())
        assert manager.request_restart() == [info.id]
        assert (await queue.get())["type"] == "restarting"
        await asyncio.sleep(1.2)
        assert not stopped
        turn.set()
        await asyncio.sleep(1.2)
        assert stopped == [True]
        await manager.close_all()

    asyncio.run(go())


def test_the_endpoint_restarts_an_idle_server(tmp_path: Path) -> None:
    app = create_app(config(tmp_path, FakeProvider([])))
    with TestClient(app) as client:
        stopped: list[bool] = []
        app.state.manager.shutdown = lambda: stopped.append(True)
        response = client.post("/api/restart")
        assert response.status_code == 200 and response.json()["waiting_for"] == []
        for _ in range(50):
            if stopped:
                break
            client.get("/api/sessions")  # lets the server's loop run
        assert stopped == [True]


def test_restart_needs_a_server(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("REWIND_WEB_URL", raising=False)
    assert restart_main([]) == 2


def test_running_from_source_is_noticed() -> None:
    root = source_root()
    assert root is not None and (root / "src" / "rewind" / "web" / "server.py").is_file()
