"""Board configuration: ``<project>/.rewind/board.toml`` over ``~/.config/rewind/board.toml``.

Each role's model, system prompt, tools, thinking and limits can be set there. Anything left
out comes from the defaults, and with no ``[models.*]`` at all every role uses the endpoint
Rewind itself is configured for (``REWIND_BASE_URL`` / ``REWIND_MODEL``), which is the simplest
way to try the board against one model.

.. code-block:: toml

    [board]
    seats = 4
    task_timeout = 3600

    [models.big]
    base_url = "http://localhost:8080/v1"
    model = "some-large-model"
    max_seats = 4   # optional: it serves at most 4 agents at once (caps the seat dropdown)

    [roles.orchestrator]
    model = "big"
    thinking = "high"

    [roles.thinker]
    remove_tools = ["browser"]
    append_prompt = "Prefer small tasks."

    [roles.worker]
    prompt_file = "prompts/worker.md"
    tools = ["board_*", "read", "edit", "write"]

    # Additional agent types inherit worker behavior unless overridden.
    [roles.researcher]
    model = "big"
    max_seats = 2

    # Tasks can override a role with profile:big or main:some-other-model.

    # One endpoint fronting several models (e.g. a llama-swap) can cap each on its own.
    [board.main_seat_caps]
    "some-model-id" = 6

The board page's SETUP panel also keeps a *worker pool* (models and seats for each, e.g. one
seat on ``main:...`` and four on ``profile:big``) in the board's database. With a pool, it
decides the seats and their models and ``[board] seats`` is not used: a task goes to the first
free seat and runs on that seat's model, whatever its role (a role's own ``model`` applies only
when there is no pool). See :mod:`rewind.board.pool`.
"""

from __future__ import annotations

import datetime
import os
import platform
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from rewind import copilot
from rewind.board import prompts
from rewind.board.models import ROLES, BoardError, Role
from rewind.board.roles import DEFAULT_TOOLS, UnknownToolError, expand, known_tool_names
from rewind.config import THINKING_LEVELS, ModelProfile, Settings, Thinking
from rewind.provider import ModelInfo

CONFIG_NAME = "board.toml"


class ConfigError(ValueError):
    """The config file is wrong. The message says where."""


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelConf(Strict):
    base_url: str
    model: str = ""
    api_key: str | None = None
    api_key_env: str | None = None
    max_seats: int | None = Field(default=None, ge=1)
    """How many agents this endpoint can serve at once (its ``--streams``). The setup panel's
    seat dropdown stops here. Endpoints don't report it, so it is set here. Default: no cap."""

    def profile(self, name: str) -> ModelProfile:
        key = self.api_key or (os.environ.get(self.api_key_env) if self.api_key_env else None)
        return ModelProfile(name=name, base_url=self.base_url, model=self.model, api_key=key)


class RoleConf(Strict):
    model: str = "default"
    """A ``[models.<name>]`` entry; ``default`` is Rewind's own endpoint unless you define it."""
    prompt: str | None = None
    prompt_file: str | None = None
    """Replaces the built-in prompt (path relative to the config file). ``{cwd}``, ``{date}``
    and ``{system}`` fill in."""
    append_prompt: str = ""
    """Added after the prompt (built-in or yours)."""
    tools: list[str] | None = None
    """Replaces the role's tool list. Names or globs: ``board_*``, ``read``."""
    add_tools: list[str] = Field(default_factory=list[str])
    remove_tools: list[str] = Field(default_factory=list[str])
    thinking: Thinking = "auto"
    max_steps: int = 200
    max_seats: int | None = None
    """At most this many of this role at once (default: any number of the board's seats)."""
    timeout: float | None = None
    """Seconds one run may take (default: the board's ``task_timeout``)."""


class ElevatedConf(Strict):
    resolver: Literal["orchestrator", "human"] = "orchestrator"
    """Who answers a design review: the orchestrator model (quiet runs), or the human."""


class BoardSection(Strict):
    seats: int = 3
    task_timeout: float = 3600.0
    """A run past this is stopped and escalated to the orchestrator."""
    stall_timeout: float = 900.0
    """No model or tool activity for this long: stopped and escalated."""
    max_failures: int = 3
    """Failed runs of one task before it is escalated."""
    nudges: int = 2
    """Times an agent that ends without finishing, blocking or escalating is reminded."""
    finish_rounds: int = 3
    """Times a worker is sent back to fix a failed test or merge before it is escalated."""
    resume_mode: Literal["summary", "session"] = "summary"
    """A resumed task starts fresh with a summary of where it was, or reloads its whole session."""
    poll: float = 1.0
    base_branch: str = "main"
    test_cmd: str = ""
    """Run in a worker's branch before it merges (empty: no tests)."""
    main_max_seats: int | None = Field(default=None, ge=1)
    """Like ``[models.*] max_seats``, for every model on Rewind's own endpoint (``main:``)."""
    main_seat_caps: dict[str, int] = Field(default_factory=dict[str, int])
    """Per-model caps for Rewind's own endpoint, by model id (these win over ``main_max_seats``).
    One endpoint (e.g. a llama-swap) often fronts models with different seat counts."""
    worktrees: bool = True
    """Give each worker its own git branch and checkout (needs the project to be a git repo)."""


class BoardConfig(Strict):
    board: BoardSection = Field(default_factory=BoardSection)
    elevated: ElevatedConf = Field(default_factory=ElevatedConf)
    models: dict[str, ModelConf] = Field(default_factory=dict[str, ModelConf])
    roles: dict[str, RoleConf] = Field(default_factory=dict[str, RoleConf])
    base_dir: Path = Path()
    """Where relative paths in the file (``prompt_file``) start. Not read from the file."""

    # -- loading ---------------------------------------------------------------------------

    @classmethod
    def load(cls, project: Path, *, home: Path | None = None) -> BoardConfig:
        """The project's config over the user's, or the defaults if neither exists."""
        user = (home or Path.home()) / ".config" / "rewind" / CONFIG_NAME
        local = project / ".rewind" / CONFIG_NAME
        merged: dict[str, Any] = {}
        base_dir = project
        for path in (user, local):
            if path.is_file():
                try:
                    data = tomllib.loads(path.read_text(encoding="utf-8"))
                except tomllib.TOMLDecodeError as exc:
                    raise ConfigError(f"{path}: {exc}") from exc
                data = _absolute_prompt_files(data, path.parent)
                merged = _merge(merged, data)
                base_dir = path.parent
        return cls.from_dict(merged, base_dir=base_dir)

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, base_dir: Path = Path()) -> BoardConfig:
        try:
            config = cls.model_validate({**data, "base_dir": base_dir})
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()
            )
            raise ConfigError(f"board config: {problems}") from None
        config.validate_roles()
        return config

    def validate_roles(self) -> None:
        """Fail now, not mid-run: unknown models, tools that match nothing, missing prompt files."""
        for role in self.role_names():
            conf = self.role(role)
            if not role.strip() or any(c.isspace() for c in role):
                raise ConfigError(
                    f"roles.{role!r}: role names cannot be empty or contain whitespace"
                )
            if conf.model != "default" and conf.model not in self.models:
                raise ConfigError(
                    f"roles.{role}.model: no [models.{conf.model}] "
                    f"(defined: {', '.join(self.models) or 'none'})"
                )
            if conf.model in self.models and not self.models[conf.model].model.strip():
                raise ConfigError(f"roles.{role}.model: models.{conf.model}.model is empty")
            if conf.prompt is not None and conf.prompt_file is not None:
                raise ConfigError(f"roles.{role}: set prompt or prompt_file, not both")
            if conf.prompt_file is not None and not self._path(conf.prompt_file).is_file():
                raise ConfigError(
                    f"roles.{role}.prompt_file: {self._path(conf.prompt_file)} not found"
                )
            if conf.thinking not in THINKING_LEVELS:
                raise ConfigError(f"roles.{role}.thinking: {conf.thinking!r}")
            try:
                self.tools_for(role)
            except UnknownToolError as exc:
                raise ConfigError(f"roles.{role}: {exc.args[0]}") from None

    # -- resolving ---------------------------------------------------------------------------

    def role_names(self) -> tuple[Role, ...]:
        """Built-in roles plus every custom worker/agent type configured here."""
        return tuple(dict.fromkeys((*ROLES, *self.roles)))

    def role(self, role: Role) -> RoleConf:
        return self.roles.get(role, RoleConf())

    def _path(self, name: str) -> Path:
        path = Path(name).expanduser()
        return path if path.is_absolute() else self.base_dir / path

    def tools_for(self, role: Role) -> tuple[str, ...]:
        """The tool names this role gets, with globs expanded."""
        conf = self.role(role)
        available = known_tool_names()
        defaults = DEFAULT_TOOLS.get(role, DEFAULT_TOOLS["worker"])
        listed = list(conf.tools if conf.tools is not None else defaults)
        chosen = expand([*listed, *conf.add_tools], available)
        dropped: set[str] = set(expand(conf.remove_tools, available))
        return tuple(name for name in chosen if name not in dropped)

    def prompt_for(self, role: Role, cwd: Path) -> str:
        conf = self.role(role)
        if conf.prompt_file is not None:
            text = self._path(conf.prompt_file).read_text(encoding="utf-8")
        elif conf.prompt is not None:
            text = conf.prompt
        else:
            text = prompts.PROMPTS.get(role, prompts.WORKER)
        if conf.append_prompt:
            text = f"{text.rstrip()}\n\n{conf.append_prompt.strip()}\n"
        return (
            text.replace("{cwd}", str(cwd))
            .replace("{date}", datetime.date.today().isoformat())
            .replace("{system}", f"{platform.system()} {platform.release()}")
        )

    def validate_task(self, role: Role, settings: Settings, selector: str | None = None) -> None:
        """Validate a role/model pair at HTTP and agent-tool boundaries."""
        if role not in self.role_names():
            raise BoardError(f"unknown role {role!r}")
        try:
            self.profile_for(role, settings, selector or None)
        except ConfigError as exc:
            raise BoardError(str(exc)) from exc

    def _main_profile(self, settings: Settings, model: str | None = None) -> ModelProfile:
        try:
            if model is None:
                main = settings.main
                if main.model.startswith(copilot.PREFIX):
                    return copilot.resolve(main, settings.data_dir, None)
                return main
            return copilot.resolve(settings.main_base, settings.data_dir, model)
        except copilot.CopilotError as exc:
            raise ConfigError(str(exc)) from exc

    def profile_for(
        self, role: Role, settings: Settings, selector: str | None = None
    ) -> ModelProfile:
        """Resolve a UI selector, or the role's configured default.

        ``profile:name`` selects a ``[models.name]`` endpoint. ``main:<model>``
        selects a model on Rewind's own endpoint. An empty selector means the
        role default. Credentials stay in this config and are never serialized.
        """
        if selector:
            if selector.startswith("profile:"):
                name = selector.removeprefix("profile:")
                if name not in self.models:
                    raise ConfigError(f"unknown board model selector {selector!r}")
                if not self.models[name].model.strip():
                    raise ConfigError(f"models.{name}.model is empty")
                return self.models[name].profile(f"board-{role}")
            if selector.startswith("main:"):
                model = selector.removeprefix("main:")
                if not model:
                    raise ConfigError("main: selector needs a model name")
                return replace(self._main_profile(settings, model), name=f"board-{role}")
            raise ConfigError(f"unknown board model selector {selector!r}")
        name = self.role(role).model
        if name in self.models:
            if not self.models[name].model.strip():
                raise ConfigError(f"models.{name}.model is empty")
            return self.models[name].profile(f"board-{role}")
        if name != "default":
            raise ConfigError(f"roles.{role}.model: unknown model {name!r}")
        main = self._main_profile(settings)
        return replace(main, name=f"board-{role}")

    def seat_cap(self, selector: str, settings: Settings, role: Role = "worker") -> int | None:
        """The most seats the endpoint behind ``selector`` can serve, if the config says.

        An empty selector means ``role``'s own model."""
        if selector.startswith("profile:"):
            conf = self.models.get(selector.removeprefix("profile:"))
            return conf.max_seats if conf else None
        if selector.startswith("main:"):
            return self._main_cap(selector.removeprefix("main:"))
        name = self.role(role).model
        if name in self.models:
            return self.models[name].max_seats
        return self._main_cap(settings.main.model) if name == "default" else None

    def _main_cap(self, model: str) -> int | None:
        return self.board.main_seat_caps.get(model, self.board.main_max_seats)

    def model_options(
        self, settings: Settings, listed: Sequence[ModelInfo] = ()
    ) -> list[dict[str, Any]]:
        """Safe, credential-free choices for the board's model dropdowns.

        The default model and the ``[models.*]`` entries come first (always there, and the
        page keys each model's glyph to its place, so these stay put). ``listed`` is what the
        main endpoint and Copilot report, the same models the chat can use.
        """
        options: list[dict[str, Any]] = []
        main_model = settings.main.model
        if main_model:
            selector_model = (
                f"{copilot.PREFIX}{main_model}"
                if settings.main.kind == "copilot" and not main_model.startswith(copilot.PREFIX)
                else main_model
            )
            options.append(
                {
                    "id": f"main:{selector_model}",
                    "label": f"main — {main_model}",
                    "group": "Main endpoint",
                    "max_seats": self._main_cap(main_model),
                }
            )
        options.extend(
            {
                "id": f"profile:{name}",
                "label": f"{name} — {conf.model}",
                "group": "board.toml models",
                "max_seats": conf.max_seats,
            }
            for name, conf in self.models.items()
            if conf.model.strip()
        )
        seen = {o["id"] for o in options}
        for info in listed:
            selector = f"main:{info.id}"
            if selector in seen:
                continue
            seen.add(selector)
            hosted = info.id.startswith(copilot.PREFIX)
            shown = info.id.removeprefix(copilot.PREFIX)
            if hosted and info.name:
                shown = info.name.removeprefix("GitHub Copilot · ")
            options.append(
                {
                    "id": selector,
                    "label": f"{'copilot' if hosted else 'main'} — {shown}",
                    "group": "GitHub Copilot" if hosted else "Main endpoint",
                    "max_seats": None if hosted else self._main_cap(info.id),
                }
            )
        return options

    def resolve(
        self, role: Role, settings: Settings, cwd: Path, selector: str | None = None
    ) -> ResolvedRole:
        conf = self.role(role)
        return ResolvedRole(
            role=role,
            profile=self.profile_for(role, settings, selector),
            system_prompt=self.prompt_for(role, cwd),
            tools=self.tools_for(role),
            thinking=conf.thinking,
            max_steps=conf.max_steps,
            max_seats=conf.max_seats,
            timeout=conf.timeout if conf.timeout is not None else self.board.task_timeout,
        )


@dataclass(frozen=True)
class ResolvedRole:
    """A role with everything the runtime needs to start an agent for it."""

    role: Role
    profile: ModelProfile
    system_prompt: str
    tools: tuple[str, ...]
    thinking: Thinking
    max_steps: int
    max_seats: int | None
    timeout: float


def _absolute_prompt_files(data: dict[str, Any], base_dir: Path) -> dict[str, Any]:
    """Make each file's relative prompt paths absolute before configs are merged."""
    roles = data.get("roles")
    if not isinstance(roles, dict):
        return data
    for raw_conf in cast(dict[str, Any], roles).values():
        if not isinstance(raw_conf, dict):
            continue
        conf = cast(dict[str, Any], raw_conf)
        prompt_file = conf.get("prompt_file")
        if not isinstance(prompt_file, str) or not prompt_file:
            continue
        path = Path(prompt_file).expanduser()
        conf["prompt_file"] = str(path if path.is_absolute() else base_dir / path)
    return data


def _merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)  # type: ignore[arg-type]
        else:
            out[key] = value
    return out
