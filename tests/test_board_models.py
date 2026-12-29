from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from board_helpers import Script, board, finish
from starlette.applications import Starlette
from starlette.testclient import TestClient

from rewind.board.config import BoardConfig
from rewind.board.models import Actor
from rewind.board.store import Store
from rewind.config import ModelProfile, Settings
from rewind.messages import AssistantMessage
from rewind.provider import Provider
from rewind.web.server import ServerConfig, create_app

HUMAN = Actor(role="human")


class RecordingScript(Script):
    """Scripted providers plus the exact profiles selected for each agent run."""

    def __init__(self, **by_role: list[AssistantMessage]) -> None:
        super().__init__(**by_role)
        self.profiles: list[ModelProfile] = []

    def factory(self, profile: ModelProfile) -> Provider:
        self.profiles.append(profile)
        return super().factory(profile)


def app_for(tmp_path: Path, script: Script) -> Starlette:
    """An HTTP board with no seats, so persistence tests never start a model run."""
    (tmp_path / ".rewind").mkdir(exist_ok=True)
    (tmp_path / ".rewind" / "board.toml").write_text(
        """
[board]
seats = 0
poll = 0.01
worktrees = false

[models.muse]
base_url = "https://muse.example/v1"
model = "muse-large"

[models.fast]
base_url = "https://fast.example/v1"
model = "fast-model"

[roles.researcher]
model = "muse"
""".strip()
    )
    profile = ModelProfile("main", "https://main.example/v1", "main-default", api_key="main-secret")
    return create_app(
        ServerConfig(
            settings=Settings(profiles={"main": profile}, data_dir=tmp_path / "data"),
            default_cwd=tmp_path,
            model=profile,
            provider_factory=script.factory,
        )
    )


def test_custom_roles_and_profile_and_main_selectors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MUSE_TOKEN", "muse-secret")
    main = ModelProfile(
        name="main",
        base_url="https://main.example/v1",
        model="main-default",
        api_key="main-secret",
        send_reasoning=False,
    )
    settings = Settings(profiles={"main": main}, data_dir=tmp_path / "data")
    config = BoardConfig.from_dict(
        {
            "models": {
                "muse": {
                    "base_url": "https://muse.example/v1",
                    "model": "muse-large",
                    "api_key_env": "MUSE_TOKEN",
                }
            },
            "roles": {"researcher": {"model": "muse", "prompt": "Research carefully."}},
        },
        base_dir=tmp_path,
    )

    assert config.role_names() == ("orchestrator", "thinker", "worker", "researcher")
    assert config.resolve("researcher", settings, tmp_path).system_prompt == "Research carefully."
    assert config.profile_for("researcher", settings) == ModelProfile(
        name="board-researcher",
        base_url="https://muse.example/v1",
        model="muse-large",
        api_key="muse-secret",
    )
    assert config.profile_for("worker", settings, "profile:muse") == ModelProfile(
        name="board-worker",
        base_url="https://muse.example/v1",
        model="muse-large",
        api_key="muse-secret",
    )
    assert config.profile_for("researcher", settings, "main:main-small") == ModelProfile(
        name="board-researcher",
        base_url="https://main.example/v1",
        model="main-small",
        api_key="main-secret",
        send_reasoning=False,
    )


def test_scheduler_dispatches_custom_role_with_task_model_override(tmp_path: Path) -> None:
    script = RecordingScript(researcher=finish("researched"))
    scheduler, store = board(
        tmp_path,
        script,
        config={
            "models": {
                "muse": {"base_url": "https://muse.example/v1", "model": "muse-large"},
                "fast": {"base_url": "https://fast.example/v1", "model": "fast-model"},
            },
            "roles": {"researcher": {"model": "muse"}},
        },
    )
    task = store.create(
        HUMAN, title="Research", role="researcher", model="profile:fast", status="queued"
    )

    result = asyncio.run(asyncio.wait_for(scheduler.run(), 20))

    assert result.counts == {"complete": 1}
    assert store.get(task.id).summary == "researched"
    assert [provider.role for provider in script.providers] == ["researcher"]
    assert len(script.profiles) == 1
    selected = script.profiles[0]
    assert (selected.name, selected.base_url, selected.model) == (
        "board-researcher",
        "https://fast.example/v1",
        "fast-model",
    )
    store.dispose()


def test_scheduler_uses_orchestrator_meta_default(tmp_path: Path) -> None:
    script = RecordingScript(orchestrator=finish("planned"))
    scheduler, store = board(
        tmp_path,
        script,
        config={
            "models": {
                "muse": {"base_url": "https://muse.example/v1", "model": "muse-large"},
                "fast": {"base_url": "https://fast.example/v1", "model": "fast-model"},
            },
            "roles": {"orchestrator": {"model": "fast"}},
        },
    )
    store.set_meta("orchestrator_model", "profile:muse")
    task = store.create(HUMAN, title="Plan", role="orchestrator", status="queued")

    result = asyncio.run(asyncio.wait_for(scheduler.run(), 20))

    assert result.counts == {"complete": 1}
    assert store.get(task.id).model is None
    assert len(script.profiles) == 1
    selected = script.profiles[0]
    assert (selected.name, selected.base_url, selected.model) == (
        "board-orchestrator",
        "https://muse.example/v1",
        "muse-large",
    )
    store.dispose()


def test_orchestrator_model_http_validation_and_persistence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    script = Script()
    with TestClient(app_for(tmp_path, script)) as client:
        response = client.post("/api/board/orchestrator-model", json={"model": "profile:muse"})
        assert response.status_code == 200
        assert response.json()["orchestrator_model"] == "profile:muse"

        invalid = client.post("/api/board/orchestrator-model", json={"model": "profile:missing"})
        assert invalid.status_code == 400
        assert "unknown board model selector" in invalid.json()["error"]
        wrong_type = client.post("/api/board/orchestrator-model", json={"model": 42})
        assert wrong_type.status_code == 400
        assert wrong_type.json()["error"] == "model must be a selector ID"
        assert client.get("/api/board").json()["orchestrator_model"] == "profile:muse"

    assert script.providers == []
    store = Store(tmp_path / ".rewind" / "board.sqlite")
    assert store.get_meta("orchestrator_model") == "profile:muse"
    store.dispose()


def test_task_model_http_validation_and_persistence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    script = Script()
    with TestClient(app_for(tmp_path, script)) as client:
        invalid_create = client.post(
            "/api/board/tasks",
            json={"title": "Bad", "role": "researcher", "model": "profile:missing"},
        )
        assert invalid_create.status_code == 400
        wrong_type = client.post("/api/board/tasks", json={"title": "Bad", "model": 42})
        assert wrong_type.status_code == 400

        created_response = client.post(
            "/api/board/tasks",
            json={"title": "Research", "role": "researcher", "model": "profile:fast"},
        )
        assert created_response.status_code == 201
        created = created_response.json()
        assert (created["role"], created["model"]) == ("researcher", "profile:fast")

        invalid_update = client.post(
            f"/api/board/tasks/{created['id']}/update", json={"model": "profile:missing"}
        )
        assert invalid_update.status_code == 400
        unchanged = client.get(f"/api/board/tasks/{created['id']}").json()["task"]
        assert unchanged["model"] == "profile:fast"
        wrong_type_update = client.post(
            f"/api/board/tasks/{created['id']}/update", json={"model": 42}
        )
        assert wrong_type_update.status_code == 400

        updated_response = client.post(
            f"/api/board/tasks/{created['id']}/update", json={"model": "main:main-small"}
        )
        assert updated_response.status_code == 200
        assert updated_response.json()["model"] == "main:main-small"

    assert script.providers == []
    store = Store(tmp_path / ".rewind" / "board.sqlite")
    assert store.get(created["id"]).model == "main:main-small"
    store.dispose()
