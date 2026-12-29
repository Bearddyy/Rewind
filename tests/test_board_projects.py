from __future__ import annotations

import json
from pathlib import Path

import pytest
from board_helpers import Script
from starlette.testclient import TestClient
from test_board_models import app_for

from rewind.board.models import BoardError
from rewind.board.projects import FILE_NAME, ProjectBook

TOML = (
    "[board]\nseats = 0\npoll = 0.01\nworktrees = false\n\n"
    '[models.muse]\nbase_url = "https://muse.example/v1"\nmodel = "muse-large"\n'
)


def test_resolve_relative_absolute_and_bad(tmp_path: Path) -> None:
    (tmp_path / "tankgame").mkdir()
    (tmp_path / "afile").write_text("x")
    book = ProjectBook(tmp_path, tmp_path / "data")
    assert book.resolve("tankgame") == (tmp_path / "tankgame").resolve()
    assert book.resolve(str(tmp_path / "tankgame")) == (tmp_path / "tankgame").resolve()
    for bad in ("", "  ", "nope", "afile"):
        with pytest.raises(BoardError):
            book.resolve(bad)


def test_folders_are_listed_git_first_and_remembered(tmp_path: Path) -> None:
    for name in ("zeta", "alpha", ".hidden"):
        (tmp_path / name).mkdir()
    (tmp_path / "zeta" / ".git").mkdir()
    book = ProjectBook(tmp_path, tmp_path / "data")
    assert [(f.name, f.git) for f in book.folders()] == [("zeta", True), ("alpha", False)]
    assert book.current() == tmp_path
    book.remember(tmp_path / "alpha")
    book.remember(tmp_path / "zeta")
    assert book.current() == tmp_path / "zeta"
    assert book.recent() == [str(tmp_path / "zeta"), str(tmp_path / "alpha")]
    (tmp_path / "zeta" / ".git").rmdir()
    (tmp_path / "zeta").rmdir()
    assert book.current() == tmp_path  # a folder that went away is not reopened


def test_a_damaged_file_means_the_launch_folder(tmp_path: Path) -> None:
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / FILE_NAME).write_text("{nope")
    assert ProjectBook(tmp_path, tmp_path / "data").current() == tmp_path


def test_http_switch_moves_the_board_and_carries_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    app = app_for(tmp_path, Script())
    game = tmp_path / "tankgame"
    (game / ".rewind").mkdir(parents=True)
    (game / ".rewind" / "board.toml").write_text(TOML)
    with TestClient(app) as client:
        first = client.get("/api/board").json()
        assert first["project"] == str(tmp_path)
        pool = [{"model": "profile:muse", "seats": 2}]
        assert client.post("/api/board/worker-pool", json={"pool": pool}).status_code == 200
        assert (
            client.post("/api/board/orchestrator-model", json={"model": "profile:muse"}).status_code
            == 200
        )

        listing = client.get("/api/board/projects").json()
        assert listing["current"] == str(tmp_path)
        assert "tankgame" in [f["name"] for f in listing["folders"]]

        done = client.post("/api/board/project", json={"path": "tankgame"})
        assert done.status_code == 200
        assert done.json()["current"] == str((game).resolve())
        now = client.get("/api/board").json()
        assert now["project"] == str(game.resolve())
        assert [(e["model"], e["seats"]) for e in now["worker_pool"]] == [("profile:muse", 2)]
        assert now["orchestrator_model"] == "profile:muse"
        assert (game / ".rewind" / "board.sqlite").exists()

        assert client.post("/api/board/project", json={"path": "missing"}).status_code == 400
        assert client.post("/api/board/project", json={"path": 3}).status_code == 400
        assert client.get("/api/board").json()["project"] == str(game.resolve())

    saved = json.loads((tmp_path / "data" / FILE_NAME).read_text())
    assert saved["current"] == str(game.resolve())
    # a restart reopens the project that was last chosen
    with TestClient(app_for(tmp_path, Script())) as client:
        assert client.get("/api/board").json()["project"] == str(game.resolve())


def test_switching_is_refused_while_the_board_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "other").mkdir()
    with TestClient(app_for(tmp_path, Script())) as client:
        assert client.post("/api/board/control/run").status_code == 200
        refused = client.post("/api/board/project", json={"path": "other"})
        assert refused.status_code == 400
        assert "Pause the board" in refused.json()["error"]
        client.post("/api/board/control/pause")
        assert client.post("/api/board/project", json={"path": "other"}).status_code == 200


def test_models_the_new_project_lacks_are_not_carried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    app = app_for(tmp_path, Script())
    bare = tmp_path / "bare"
    (bare / ".rewind").mkdir(parents=True)
    (bare / ".rewind" / "board.toml").write_text("[board]\nseats = 0\nworktrees = false\n")
    with TestClient(app) as client:
        client.post(
            "/api/board/worker-pool", json={"pool": [{"model": "profile:muse", "seats": 1}]}
        )
        client.post("/api/board/orchestrator-model", json={"model": "profile:muse"})
        assert client.post("/api/board/project", json={"path": "bare"}).status_code == 200
        state = client.get("/api/board").json()
        assert state["worker_pool"] == [] and state["orchestrator_model"] == ""
