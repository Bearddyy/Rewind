# Starlette's TestClient is untyped with the httpx backend.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from board_helpers import Script, finish
from helpers import call, says
from starlette.testclient import TestClient

from rewind.board.models import Actor
from rewind.board.store import Store
from rewind.config import ModelProfile, Settings
from rewind.web.server import ServerConfig, create_app


def app_for(tmp_path: Path, script: Script) -> Any:
    (tmp_path / ".rewind").mkdir(exist_ok=True)
    (tmp_path / ".rewind" / "board.toml").write_text(
        "[board]\nseats = 2\npoll = 0.05\nworktrees = false\n"
    )
    profile = ModelProfile("main", "http://unused", "fake")
    return create_app(
        ServerConfig(
            settings=Settings(profiles={"main": profile}, data_dir=tmp_path / "data"),
            default_cwd=tmp_path,
            model=profile,
            provider_factory=script.factory,
        )
    )


def wait_for(
    client: TestClient, done: Callable[[dict[str, Any]], bool], seconds: float = 20
) -> dict[str, Any]:
    state: dict[str, Any] = {}
    deadline = time.time() + seconds
    while time.time() < deadline:
        state = client.get("/api/board").json()
        if done(state):
            return state
        time.sleep(0.05)
    raise AssertionError(f"timed out; last state: {state.get('counts')} {state.get('error')}")


def test_an_empty_board_shows_its_settings_and_roles(tmp_path: Path) -> None:
    with TestClient(app_for(tmp_path, Script())) as client:
        state = client.get("/api/board").json()
        assert state["tasks"] == [] and state["running"] is False
        assert state["settings"]["seats"] == 2
        assert "edit" in state["roles"]["worker"]["tools"]
        assert "edit" not in state["roles"]["thinker"]["tools"]
        assert state["roles"]["worker"]["model"] == "fake"


def test_a_brief_plans_reviews_and_builds(tmp_path: Path) -> None:
    script = Script(
        orchestrator=[
            says(call("board_create", title="Greeter", description="Write it.")),
            *finish("planned"),
        ],
        thinker=[says(call("board_queue", id="T-0002")), *finish("queued")],
        worker=[says(call("write", path="g.py", content="x\n")), *finish("done")],
    )
    with TestClient(app_for(tmp_path, script)) as client:
        assert client.post("/api/board/brief", json={"text": ""}).status_code == 400
        assert client.post("/api/board/brief", json={"text": "Build a greeter"}).status_code == 201
        state = wait_for(client, lambda s: s["counts"] == {"complete": 3})
        assert (tmp_path / "g.py").exists()
        detail = client.get("/api/board/tasks/T-0002").json()
        assert detail["task"]["summary"] == "done"
        assert any(e["action"] == "proposed->queued" for e in detail["events"])
        assert state["tasks"][0]["id"] == "T-0001"


def test_you_can_add_approve_edit_and_close_tasks(tmp_path: Path) -> None:
    script = Script(worker=[says(call("write", path="a.py", content="1\n")), *finish("did a")])
    with TestClient(app_for(tmp_path, script)) as client:
        assert (
            client.post("/api/board/tasks", json={"title": "x", "role": "wizard"}).status_code
            == 400
        )
        assert client.post("/api/board/tasks", json={"title": " "}).status_code == 400
        made = client.post("/api/board/tasks", json={"title": "Do a", "description": "d"}).json()
        assert made["status"] == "proposed"
        client.post("/api/board/control/pause")
        updated = client.post(
            f"/api/board/tasks/{made['id']}/update", json={"title": "Do A properly", "priority": 5}
        ).json()
        assert (updated["title"], updated["priority"]) == ("Do A properly", 5)
        other = client.post("/api/board/tasks", json={"title": "Unwanted"}).json()
        closed = client.post(f"/api/board/tasks/{other['id']}/close", json={"reason": "no"}).json()
        assert closed["status"] == "closed"
        assert client.post(f"/api/board/tasks/{other['id']}/close", json={}).status_code == 400
        assert client.post(f"/api/board/tasks/{made['id']}/approve").json()["status"] == "queued"
        wait_for(client, lambda s: s["counts"].get("complete") == 1)
        assert (tmp_path / "a.py").exists()
        assert client.get("/api/board/tasks/T-0099").status_code == 404


def test_a_question_for_you_is_shown_and_answering_releases_the_task(tmp_path: Path) -> None:
    script = Script(worker=finish("done after the answer"))
    with TestClient(app_for(tmp_path, script)) as client:
        client.get("/api/board")  # opens the store
        store = Store(tmp_path / ".rewind" / "board.sqlite")
        task = store.create(Actor(role="human"), title="Pick a store", status="queued")
        store.ask_human(Actor(role="orchestrator"), task.id, "SQLite or Postgres?")
        store.dispose()
        state = wait_for(client, lambda s: bool(s["questions"]))
        assert state["questions"][0]["text"] == "SQLite or Postgres?"
        assert client.post("/api/board/questions/1/answer", json={"answer": " "}).status_code == 400
        assert (
            client.post("/api/board/questions/1/answer", json={"answer": "SQLite"}).status_code
            == 200
        )
        wait_for(client, lambda s: s["counts"] == {"complete": 1})
        assert "SQLite" in client.get(f"/api/board/tasks/{task.id}").json()["task"]["notes"]


def test_chatting_with_the_orchestrator_puts_work_on_the_board(tmp_path: Path) -> None:
    script = Script(
        orchestrator=[
            says(call("board_create", title="Make g", description="d", queue=True)),
            says(text="Put one task on the board."),
        ],
        worker=[says(call("write", path="g.py", content="x\n")), *finish("made g")],
    )
    with TestClient(app_for(tmp_path, script)) as client:
        assert client.post("/api/board/chat", json={"text": ""}).status_code == 400
        assert client.post("/api/board/chat", json={"text": "build g"}).status_code == 202
        wait_for(client, lambda s: s["counts"] == {"complete": 1})
        assert (tmp_path / "g.py").exists()
        log = (tmp_path / ".rewind" / "sessions" / "chat.jsonl").read_text()
        assert "Put one task on the board." in log


def test_the_event_stream_starts_with_the_state_and_carries_agent_activity(tmp_path: Path) -> None:
    script = Script(worker=finish("done"))
    with TestClient(app_for(tmp_path, script)) as client:
        client.post("/api/board/tasks", json={"title": "t", "queue": True})
        wait_for(client, lambda s: s["counts"] == {"complete": 1})
        seen: list[str] = []
        with client.stream("GET", "/api/board/events") as stream:
            for line in stream.iter_lines():
                if line.startswith("data: "):
                    seen.append(line)
                if len(seen) >= 4:
                    break
        assert seen[0].startswith('data: {"t": "state"')
        joined = "\n".join(seen)
        assert '"t": "seat"' in joined or '"t": "entry"' in joined


def test_pausing_stops_the_seats_and_a_bad_project_is_reported(tmp_path: Path) -> None:
    (tmp_path / ".rewind").mkdir()
    (tmp_path / ".rewind" / "board.toml").write_text("[board]\nworktrees = true\n")  # not a repo
    profile = ModelProfile("main", "http://unused", "fake")
    app = create_app(
        ServerConfig(
            settings=Settings(profiles={"main": profile}, data_dir=tmp_path / "data"),
            default_cwd=tmp_path,
            model=profile,
            provider_factory=Script().factory,
        )
    )
    with TestClient(app) as client:
        state = client.post("/api/board/control/run").json()
        assert state["running"] is False and "not a git repository" in state["error"]
        assert client.post("/api/board/control/pause").json()["running"] is False
        assert client.post("/api/board/control/nonsense").status_code == 404
