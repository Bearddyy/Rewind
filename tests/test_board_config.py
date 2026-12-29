from __future__ import annotations

from pathlib import Path

import pytest

from rewind.board.config import BoardConfig, ConfigError
from rewind.config import Settings

SETTINGS = Settings.from_env({"REWIND_BASE_URL": "http://x/v1", "REWIND_MODEL": "m"})


def test_defaults_need_no_file(tmp_path: Path) -> None:
    config = BoardConfig.load(tmp_path, home=tmp_path / "nohome")
    worker = config.resolve("worker", SETTINGS, tmp_path)
    assert (worker.profile.base_url, worker.profile.model) == ("http://x/v1", "m")
    assert "edit" in worker.tools and "board_done" in worker.tools
    assert "edit" not in config.tools_for("thinker")
    assert str(tmp_path) in worker.system_prompt


def test_each_role_can_be_customised(tmp_path: Path) -> None:
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts" / "w.md").write_text("Work in {cwd}. Be terse. {not a field}")
    config = BoardConfig.from_dict(
        {
            "models": {"big": {"base_url": "http://big/v1", "model": "large"}},
            "roles": {
                "orchestrator": {"model": "big", "thinking": "high"},
                "thinker": {"remove_tools": ["browser"], "append_prompt": "Prefer small tasks."},
                "worker": {"prompt_file": "prompts/w.md", "tools": ["board_*", "read", "bash"]},
            },
        },
        base_dir=tmp_path,
    )
    orch = config.resolve("orchestrator", SETTINGS, tmp_path)
    assert (orch.profile.model, orch.profile.base_url, orch.thinking) == (
        "large",
        "http://big/v1",
        "high",
    )
    thinker = config.resolve("thinker", SETTINGS, tmp_path)
    assert "browser" not in thinker.tools and "python" in thinker.tools
    assert thinker.system_prompt.rstrip().endswith("Prefer small tasks.")
    worker = config.resolve("worker", SETTINGS, tmp_path)
    assert worker.system_prompt.startswith(f"Work in {tmp_path}.")
    assert "edit" not in worker.tools and "bash" in worker.tools
    assert worker.profile.model == "m"  # not set: Rewind's own endpoint


def test_project_file_overrides_the_users(tmp_path: Path) -> None:
    home = tmp_path / "home"
    (home / ".config" / "rewind").mkdir(parents=True)
    (home / ".config" / "rewind" / "board.toml").write_text(
        "[board]\nseats = 6\ntask_timeout = 99\n[roles.worker]\nthinking = 'low'\n"
    )
    project = tmp_path / "proj"
    (project / ".rewind").mkdir(parents=True)
    (project / ".rewind" / "board.toml").write_text("[board]\nseats = 2\n")
    config = BoardConfig.load(project, home=home)
    assert (config.board.seats, config.board.task_timeout) == (2, 99)
    assert config.role("worker").thinking == "low"


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"roles": {"worker": {"tools": ["board_*", "bahs"]}}}, "roles.worker: tool 'bahs'"),
        ({"roles": {"worker": {"model": "nope"}}}, r"no \[models.nope\]"),
        ({"roles": {"worker": {"prompt": "a", "prompt_file": "b"}}}, "not both"),
        ({"roles": {"worker": {"prompt_file": "missing.md"}}}, "not found"),
        ({"roles": {"worker": {"colour": "red"}}}, "colour"),
        ({"board": {"seats": "many"}}, "board.seats"),
    ],
)
def test_mistakes_are_reported_up_front(
    tmp_path: Path, data: dict[str, object], message: str
) -> None:
    with pytest.raises(ConfigError, match=message):
        BoardConfig.from_dict(data, base_dir=tmp_path)
