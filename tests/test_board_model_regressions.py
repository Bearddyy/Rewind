from __future__ import annotations

from pathlib import Path

from rewind import copilot
from rewind.board.config import BoardConfig
from rewind.config import ModelProfile, Settings


def test_copilot_selector_uses_the_original_main_endpoint(tmp_path: Path) -> None:
    main = ModelProfile("main", "https://main.example/v1", "local-default")
    copilot.save_token(tmp_path, "gho_test", copilot.CLIENT_ID)
    resolved = copilot.resolve(main, tmp_path, "copilot/gpt-test")
    settings = Settings(profiles={"main": resolved}, data_dir=tmp_path, main_endpoint=main)
    config = BoardConfig.from_dict({}, base_dir=tmp_path)

    selected = config.profile_for("worker", settings, "main:copilot/gpt-other")

    assert selected.kind == "copilot"
    assert selected.model == "gpt-other"
    assert selected.api_key == "gho_test"
    assert selected.base_url == copilot.API_URL
    assert config.profile_for("worker", settings).model == "gpt-test"
    assert config.model_options(settings)[0]["id"] == "main:copilot/gpt-test"


def test_user_prompt_path_survives_project_config_merge(tmp_path: Path) -> None:
    home = tmp_path / "home"
    user_dir = home / ".config" / "rewind"
    user_dir.mkdir(parents=True)
    (user_dir / "prompts").mkdir()
    (user_dir / "prompts" / "researcher.md").write_text("Research carefully.")
    (user_dir / "board.toml").write_text(
        '[roles.researcher]\nprompt_file = "prompts/researcher.md"\n'
    )
    project = tmp_path / "project"
    (project / ".rewind").mkdir(parents=True)
    (project / ".rewind" / "board.toml").write_text(
        '[roles.researcher]\nappend_prompt = "Be concise."\n'
    )

    config = BoardConfig.load(project, home=home)

    assert config.prompt_for("researcher", project).startswith("Research carefully.")
    assert config.prompt_for("researcher", project).rstrip().endswith("Be concise.")
