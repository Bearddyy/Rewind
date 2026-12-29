"""GitHub Copilot as a model endpoint.

Login is GitHub's OAuth device flow; the GitHub token it gives is sent as the
bearer token to the Copilot API, which speaks OpenAI Chat Completions for the
models that list ``/chat/completions``, Anthropic's Messages API for Claude, and
OpenAI's Responses API for models that speak only that (see :class:`CopilotProvider`).

Copilot models appear as ``copilot/<id>`` next to the main endpoint's.

An enterprise on its own GitHub (``<company>.ghe.com``, or a GitHub Enterprise
Server) logs in with ``--host``; Copilot names its API endpoint for each login
(``copilot_internal/user``), so the requests go wherever that account's Copilot is.
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import urlsplit

import httpx

from rewind.config import ModelProfile, Settings, is_local

if TYPE_CHECKING:
    from rewind.provider import ModelInfo

API_URL = "https://api.githubcopilot.com"
"""github.com's Copilot API, for logins that don't name their own."""
HOST = "github.com"
API_VERSION = "2026-06-01"
PREFIX = "copilot/"
CLIENT_ID_ENV = "REWIND_COPILOT_CLIENT_ID"
"""Overrides the GitHub OAuth app used to log in (it needs the device flow enabled)."""
CLIENT_ID = "Ov23lieZAnNGeRjyvyRW"
"""Rewind.'s own OAuth app (client IDs are public).

Until GitHub approves it, Copilot only offers it a few old models. ``rewind login
copilot --client-id <ID>`` logs in as another app instead, and is remembered.
"""
USER_AGENT = "rewind-harness"


class CopilotError(RuntimeError):
    pass


def token_path(data_dir: Path) -> Path:
    return data_dir / "auth" / "copilot.json"


def app_path(data_dir: Path) -> Path:
    return data_dir / "auth" / "copilot-app.json"


def client_id(data_dir: Path) -> str:
    """The OAuth app logins use: ``REWIND_COPILOT_CLIENT_ID``, else the one chosen with
    ``--client-id``, else Rewind.'s own."""
    chosen = _read(app_path(data_dir)).get("client_id")
    return os.environ.get(CLIENT_ID_ENV) or (chosen if isinstance(chosen, str) else CLIENT_ID)


def choose_client_id(data_dir: Path, chosen: str | None) -> None:
    """Remember the app to log in as (None: Rewind.'s own)."""
    _choose(data_dir, "client_id", None if chosen == CLIENT_ID else chosen)


def host(data_dir: Path) -> str:
    """The GitHub logins go to: the one chosen with ``--host``, else github.com."""
    chosen = _read(app_path(data_dir)).get("host")
    return chosen if isinstance(chosen, str) and chosen else HOST


def choose_host(data_dir: Path, chosen: str | None) -> None:
    """Remember the GitHub to log in to (None: github.com)."""
    _choose(data_dir, "host", None if chosen is None or normal_host(chosen) == HOST else chosen)


def normal_host(given: str) -> str:
    """``https://Company.ghe.com/`` and the like as a bare host name."""
    text = given.strip().lower()
    if "://" in text:
        text = urlsplit(text).netloc
    return text.strip("/") or HOST


def _choose(data_dir: Path, key: str, value: str | None) -> None:
    path = app_path(data_dir)
    data = _read(path)
    if value is None:
        data.pop(key, None)
    else:
        data[key] = normal_host(value) if key == "host" else value
    if data:
        _write_private(path, data)
    else:
        path.unlink(missing_ok=True)


@dataclass(frozen=True)
class Login:
    token: str
    api_url: str
    """Where this account's Copilot API is."""


def load_login(data_dir: Path) -> Login | None:
    """The saved login, unless it came from another app or GitHub than the ones chosen now."""
    data = _read(token_path(data_dir))
    token = data.get("token")
    if not isinstance(token, str) or not token:
        return None
    issuer = data.get("client_id", CLIENT_ID)  # older logins were Rewind.'s own app
    if issuer is not None and issuer != client_id(data_dir):
        return None
    if data.get("host", HOST) != host(data_dir):
        return None
    api_url = data.get("api_url")
    return Login(token, api_url if isinstance(api_url, str) and api_url else API_URL)


def load_token(data_dir: Path) -> str | None:
    """The saved login's token (see :func:`load_login`)."""
    login = load_login(data_dir)
    return login.token if login is not None else None


def save_token(
    data_dir: Path,
    token: str,
    issuer: str | None,
    *,
    host: str = HOST,
    api_url: str = API_URL,
) -> Path:
    """Save a login; ``issuer`` is the app it came from (None: a token given by hand)."""
    path = token_path(data_dir)
    data: dict[str, Any] = {"token": token, "client_id": issuer}
    if host != HOST or api_url != API_URL:
        data |= {"host": host, "api_url": api_url}
    _write_private(path, data)
    return path


def rest_url(host: str) -> str:
    """GitHub's REST API on ``host``: api.github.com, ``api.<company>.ghe.com``, or a
    GitHub Enterprise Server's ``/api/v3``."""
    if host == HOST:
        return "https://api.github.com"
    if host.endswith(".ghe.com"):
        return f"https://api.{host}"
    return f"https://{host}/api/v3"


async def find_api_url(token: str, host: str = HOST) -> str:
    """Where this login's Copilot API is, as Copilot says (``endpoints.api``).

    If it won't say, github.com's, or ``copilot-api.<company>.ghe.com`` (the documented
    pattern) for a ghe.com enterprise.
    """
    fallback = f"https://copilot-api.{host}" if host.endswith(".ghe.com") else API_URL
    request = {"Authorization": f"Bearer {token}", "User-Agent": USER_AGENT}
    try:
        async with httpx.AsyncClient(timeout=20) as client:
            response = await client.get(
                f"{rest_url(host)}/copilot_internal/user",
                headers={**request, "Accept": "application/json"},
            )
        if response.status_code >= 400:
            return fallback
        data: Any = response.json()
    except (httpx.HTTPError, ValueError):
        return fallback
    api = _dict(_dict(data).get("endpoints")).get("api")
    return api.rstrip("/") if isinstance(api, str) and api.startswith("https://") else fallback


def _read(path: Path) -> dict[str, Any]:
    try:
        data: Any = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return cast(dict[str, Any], data) if isinstance(data, dict) else {}


def _write_private(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(data, fh)
    tmp.replace(path)


def headers(token: str) -> dict[str, str]:
    """Headers every Copilot API request carries."""
    return {
        "Authorization": f"Bearer {token}",
        "User-Agent": USER_AGENT,
        "X-GitHub-Api-Version": API_VERSION,
        "Openai-Intent": "conversation-edits",
    }


async def device_login(
    show: Callable[[str, str], None], *, client_id: str = CLIENT_ID, host: str = HOST
) -> str:
    """Run GitHub's device flow: ``show(url, code)``, then wait for the user to approve."""
    accept = {"Accept": "application/json", "User-Agent": USER_AGENT}
    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.post(
            f"https://{host}/login/device/code",
            headers=accept,
            data={"client_id": client_id, "scope": "read:user"},
        )
        if response.status_code >= 400:
            raise CopilotError(f"device code request failed: HTTP {response.status_code}")
        start = cast(dict[str, Any], response.json())
        show(str(start["verification_uri"]), str(start["user_code"]))
        interval = float(start.get("interval", 5))
        while True:
            await asyncio.sleep(interval + 1)
            poll = await client.post(
                f"https://{host}/login/oauth/access_token",
                headers=accept,
                data={
                    "client_id": client_id,
                    "device_code": start["device_code"],
                    "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
                },
            )
            result = cast(dict[str, Any], poll.json())
            token = result.get("access_token")
            if isinstance(token, str) and token:
                return token
            match result.get("error"):
                case "authorization_pending":
                    continue
                case "slow_down":
                    interval = float(result.get("interval") or interval + 5)
                case error:
                    raise CopilotError(f"login failed: {error or poll.status_code}")


@dataclass(frozen=True)
class CopilotModel:
    id: str
    name: str
    endpoints: tuple[str, ...]
    vision: bool
    reasoning_efforts: tuple[str, ...]
    max_output_tokens: int | None = None
    max_prompt_tokens: int | None = None
    """The largest prompt Copilot takes for it (less than its context window)."""

    @property
    def chat(self) -> bool:
        """Whether it speaks Chat Completions."""
        return "/chat/completions" in self.endpoints

    @property
    def api(self) -> str | None:
        """The API Rewind. uses for it: Anthropic's Messages API where it has it, else
        Chat Completions, else the Responses API (None: none Rewind. speaks)."""
        if "/v1/messages" in self.endpoints:
            return "messages"
        if self.chat:
            return "chat"
        if "/responses" in self.endpoints:
            return "responses"
        return None


async def list_models_raw(
    token: str, api_url: str = API_URL, *, sort: bool = True
) -> list[CopilotModel]:
    """The models this account may use (enabled, in the model picker)."""
    async with httpx.AsyncClient(timeout=15) as client:
        response = await client.get(f"{api_url}/models", headers=headers(token))
    if response.status_code >= 400:
        raise CopilotError(f"listing models: HTTP {response.status_code}: {response.text[:300]}")
    data: Any = response.json()
    raw = cast(dict[str, Any], data).get("data") if isinstance(data, dict) else None
    models: list[CopilotModel] = []
    for item in cast(list[Any], raw) if isinstance(raw, list) else []:
        if not isinstance(item, dict):
            continue
        model = cast(dict[str, Any], item)
        policy = _dict(model.get("policy"))
        if not model.get("model_picker_enabled") or policy.get("state") == "disabled":
            continue
        caps = _dict(model.get("capabilities"))
        supports = _dict(caps.get("supports"))
        limits = _dict(caps.get("limits"))
        output, prompt = limits.get("max_output_tokens"), limits.get("max_prompt_tokens")
        efforts = supports.get("reasoning_effort")
        endpoints = model.get("supported_endpoints")
        models.append(
            CopilotModel(
                id=str(model.get("id")),
                name=str(model.get("name") or ""),
                endpoints=tuple(str(e) for e in cast(list[Any], endpoints))
                if isinstance(endpoints, list)
                else ("/chat/completions",),
                vision=bool(supports.get("vision")),
                reasoning_efforts=tuple(str(e) for e in cast(list[Any], efforts))
                if isinstance(efforts, list)
                else (),
                max_output_tokens=output if isinstance(output, int) and output > 0 else None,
                max_prompt_tokens=prompt if isinstance(prompt, int) and prompt > 0 else None,
            )
        )
    return sorted(models, key=lambda m: m.id) if sort else models


def resolve(main: ModelProfile, data_dir: Path, model: str | None) -> ModelProfile:
    """The profile for a chat's model id: ``copilot/<id>`` or one on the main endpoint
    (None: the default, ``main.model``, which may be a Copilot one too)."""
    model = model or main.model
    if model == main.model and not model.startswith(PREFIX):
        return main
    if not model.startswith(PREFIX):
        return ModelProfile(
            name=main.name,
            base_url=main.base_url,
            model=model,
            api_key=main.api_key,
            params=main.params,
            send_reasoning=main.send_reasoning,
        )
    login = load_login(data_dir)
    if login is None:
        raise CopilotError(
            "not logged in to Copilot (or logged in as another app or GitHub): "
            "run `rewind login copilot`"
        )
    return ModelProfile(
        name="copilot",
        base_url=login.api_url,
        model=model[len(PREFIX) :],
        api_key=login.token,
        kind="copilot",
    )


class NoModel(RuntimeError):
    """No model was set and none could be found."""


async def default_model(main: ModelProfile, data_dir: Path) -> str:
    """The model new chats start on when none is set (``REWIND_MODEL``, ``--model``):
    the first the endpoint lists, else, if logged in, the first Copilot model."""
    from rewind.provider import list_models

    problems: list[str] = []
    try:
        listed = await list_models(main.base_url, main.api_key, sort=False, timeout=5)
        if listed:
            return listed[0].id
        problems.append(f"{main.base_url} lists no models")
    except Exception as exc:
        problems.append(f"{main.base_url}: {type(exc).__name__}: {exc}")
    login = load_login(data_dir)
    if login is not None:
        try:
            usable = [m for m in await list_models_raw(login.token, login.api_url, sort=False)]
            usable = [m for m in usable if m.api is not None]
            if usable:
                return PREFIX + usable[0].id
            problems.append("Copilot offers no usable model")
        except Exception as exc:
            problems.append(f"Copilot: {exc}")
    raise NoModel(
        "no model set and none found ("
        + "; ".join(problems)
        + "). Set REWIND_MODEL or pass --model, point REWIND_BASE_URL at an endpoint, "
        "or run `rewind login copilot`."
    )


async def with_default(settings: Settings, main: ModelProfile) -> tuple[Settings, ModelProfile]:
    """``settings`` and ``main`` with a model where none was set (:func:`default_model`),
    and Copilot roles (``REWIND_EDITOR_MODEL=copilot/<id>`` and the like) resolved."""
    if not main.model:
        main = replace(main, model=await default_model(main, settings.data_dir))
    profiles: dict[str, ModelProfile] = {}
    for name, profile in settings.profiles.items():
        model = main.model if name == "main" or not profile.model else profile.model
        if model.startswith(PREFIX):
            profiles[name] = replace(resolve(main, settings.data_dir, model), name=name)
        else:
            profiles[name] = replace(profile, model=model)
    return replace(settings, profiles=profiles, main_endpoint=main), main


async def available_models(main: ModelProfile, data_dir: Path) -> tuple[list[ModelInfo], list[str]]:
    """The main endpoint's models, then Copilot's as ``copilot/<id>`` (if logged in).

    Returns the models and any errors (one endpoint failing doesn't hide the other).
    """
    from rewind.provider import ModelInfo, list_models

    models: list[ModelInfo] = []
    errors: list[str] = []
    try:
        models += await list_models(main.base_url, main.api_key, hosted=not is_local(main.base_url))
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
    login = load_login(data_dir)
    if login is not None:
        try:
            for m in await list_models_raw(login.token, login.api_url):
                if m.api is not None:
                    name = f"GitHub Copilot · {m.name}" if m.name else "GitHub Copilot"
                    models.append(
                        ModelInfo(
                            PREFIX + m.id,
                            name,
                            None,
                            m.vision,
                            context=m.max_prompt_tokens,
                            hosted=True,
                        )
                    )
        except Exception as exc:
            errors.append(f"Copilot: {exc}")
    return models, errors


def _dict(value: object) -> Mapping[str, Any]:
    return cast(dict[str, Any], value) if isinstance(value, dict) else {}
