"""The user's own edits to the context: deleting and editing messages (cuts)."""

# Starlette's TestClient is untyped with the httpx backend.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
import asyncio
import time
from collections.abc import Sequence
from pathlib import Path

import pytest
from helpers import FakeProvider, call, make_engine, says, shape
from starlette.testclient import TestClient
from test_web import config

from rewind.engine import USER_DELETE, USER_EDIT
from rewind.messages import AssistantMessage, ImagePart, UserMessage, joined_text
from rewind.session import CutEntry, MessageEntry
from rewind.web.server import create_app

PNG = ImagePart(media_type="image/png", data="iVBORw0KGgo=")


def texts(view: Sequence[MessageEntry]) -> list[str]:
    out: list[str] = []
    for entry in view:
        m = entry.message
        out.append(joined_text(m.content) if isinstance(m, UserMessage) else str(m.content))
    return out


def two_turns(tmp_path: Path, *extra: AssistantMessage):
    engine, provider = make_engine(tmp_path, [says(text="A"), says(text="B"), *extra])
    asyncio.run(engine.run("a"))
    asyncio.run(engine.run("b"))
    return engine, provider


def test_deleting_a_message_keeps_what_follows(tmp_path: Path) -> None:
    engine, _ = two_turns(tmp_path)
    first = engine.session.view[0]
    asyncio.run(engine.delete_message(first.id))
    assert texts(engine.session.view) == ["A", "b", "B"]
    cut = engine.session.entries[-1]
    assert isinstance(cut, CutEntry) and cut.reason == USER_DELETE
    assert first in engine.session.entries  # the log keeps it


def test_deleting_a_tool_step_takes_its_results(tmp_path: Path) -> None:
    engine, _ = make_engine(tmp_path, [says(call("bash", command="echo hi")), says(text="said hi")])
    asyncio.run(engine.run("say hi"))
    ids = [e.id for e in engine.session.view]
    assert shape(engine.session.messages()) == ["U", "A:bash", "T:bash", "A"]
    asyncio.run(engine.delete_message(ids[1]))
    assert shape(engine.session.messages()) == ["U", "A"]
    with pytest.raises(KeyError):
        asyncio.run(engine.delete_message(ids[2]))  # went with its call


def test_a_tool_result_cant_be_deleted_alone(tmp_path: Path) -> None:
    engine, _ = make_engine(tmp_path, [says(call("bash", command="echo hi")), says(text="said hi")])
    asyncio.run(engine.run("say hi"))
    with pytest.raises(ValueError, match="goes with its call"):
        asyncio.run(engine.delete_message(engine.session.view[2].id))


def test_editing_in_place_keeps_what_follows_and_the_images(tmp_path: Path) -> None:
    engine, _ = make_engine(tmp_path, [says(text="A"), says(text="B")])
    asyncio.run(engine.run(UserMessage.of("a", [PNG])))
    asyncio.run(engine.run("b"))
    first = engine.session.view[0]
    asyncio.run(engine.edit_message(first.id, "a, but better"))
    view = engine.session.view
    assert texts(view) == ["a, but better", "A", "b", "B"]
    assert view[0].id != first.id
    edited = view[0].message
    assert isinstance(edited, UserMessage) and PNG in edited.content
    cut = engine.session.entries[-1]
    assert isinstance(cut, CutEntry) and cut.reason == USER_EDIT


def test_editing_a_reply_keeps_its_thinking(tmp_path: Path) -> None:
    engine, _ = make_engine(tmp_path, [AssistantMessage(content="48", reasoning="6 * 8")])
    asyncio.run(engine.run("6 times 8?"))
    reply = engine.session.view[1]
    asyncio.run(engine.edit_message(reply.id, "It's 48."))
    edited = engine.session.view[1].message
    assert isinstance(edited, AssistantMessage)
    assert edited.content == "It's 48." and edited.reasoning == "6 * 8"


def test_resending_drops_everything_after_and_runs_it_again(tmp_path: Path) -> None:
    engine, _ = two_turns(tmp_path, says(text="A again"))
    first = engine.session.view[0]
    edited = asyncio.run(engine.edit_message(first.id, "a again", resend=True))
    assert texts(engine.session.view) == []
    assert isinstance(edited, UserMessage)
    asyncio.run(engine.run(edited))
    assert texts(engine.session.view) == ["a again", "A again"]


def test_only_a_user_message_can_be_resent(tmp_path: Path) -> None:
    engine, _ = two_turns(tmp_path)
    with pytest.raises(ValueError, match="only a user message"):
        asyncio.run(engine.edit_message(engine.session.view[1].id, "x", resend=True))


def test_web_delete_and_edit(tmp_path: Path) -> None:
    provider = FakeProvider([says(text="A"), says(text="A again")])
    app = create_app(config(tmp_path, provider))
    with TestClient(app) as client:
        chat = client.post("/api/sessions", json={}).json()
        base = f"/api/sessions/{chat['id']}"
        client.post(f"{base}/messages", json={"text": "a"})
        manager = app.state.manager

        def chat_state():
            return manager.chats[chat["id"]]

        def settle() -> None:
            for _ in range(500):
                if not any(s["running"] for s in client.get("/api/sessions").json()["sessions"]):
                    return
                time.sleep(0.01)
            raise AssertionError("the turn never ended")

        settle()
        user, reply = chat_state().session.view
        assert client.patch(f"{base}/entries/{user.id}", json={"text": "  "}).status_code == 400
        assert client.delete(f"{base}/entries/nope").status_code == 404
        response = client.patch(f"{base}/entries/{user.id}", json={"text": "b", "resend": True})
        assert response.status_code == 200
        settle()
        assert texts(chat_state().session.view) == ["b", "A again"]
        reply = chat_state().session.view[1]
        assert client.delete(f"{base}/entries/{reply.id}").status_code == 200
        assert texts(chat_state().session.view) == ["b"]
        items = chat_state().snapshot()["items"]
        reasons = [i["reason"] for i in items if i["type"] == "fold"]
        assert reasons == [USER_EDIT, USER_DELETE]
