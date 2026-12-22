"""GitHub Copilot as a model endpoint.

Login is GitHub's OAuth device flow; the GitHub token it gives is sent as the
bearer token to the Copilot API, which speaks OpenAI Chat Completions for the
models that list ``/chat/completions`` (others use ``/responses`` or Anthropic's
``/v1/messages``, which Rewind. doesn't speak yet).

Copilot models appear as ``copilot/<id>`` next to the main endpoint's.
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import httpx

from rewind.config import ModelProfile

if TYPE_CHECKING:
    from rewind.provider import ModelInfo

API_URL = "https://api.githubcopilot.com"
API_VERSION = "2026-06-01"
PREFIX = "copilot/"
CLIENT_ID_ENV = "REWIND_COPILOT_CLIENT_ID"
"""The GitHub OAuth app used to log in (needs the device flow enabled)."""
CLIENT_ID: str | None = "Ov23lieZAnNGeRjyvyRW"
"""Rewind.'s own OAuth app (client IDs are public); ``REWIND_COPILOT_CLIENT_ID`` overrides it."""
USER_AGENT = "rewind-harness"


class CopilotError(RuntimeError):
    pass


def token_path(data_dir: Path) -> Path:
    return data_dir / "auth" / "copilot.json"


def load_token(data_dir: Path) -> str | None:
    path = token_path(data_dir)
    if not path.exists():
        return None
    try:
        data: Any = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return None
    token = cast(dict[str, Any], data).get("token") if isinstance(data, dict) else None
    return token if isinstance(token, str) and token else None


def save_token(data_dir: Path, token: str) -> Path:
    path = token_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(path.with_suffix(".tmp"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump({"token": token}, fh)
    path.with_suffix(".tmp").replace(path)
    return path


def headers(token: str) -> dict[str, str]:
    """Headers every Copilot API request carries."""
    return {
        "Authorization": f"Bearer {token}",
        "User-Agent": USER_AGENT,
        "X-GitHub-Api-Version": API_VERSION,
        "Openai-Intent": "conversation-edits",
    }


async def device_login(
    show: Callable[[str, str], None], *, client_id: str | None = None, host: str = "github.com"
) -> str:
    """Run GitHub's device flow: ``show(url, code)``, then wait for the user to approve."""
    client_id = client_id or os.environ.get(CLIENT_ID_ENV) or CLIENT_ID
    if not client_id:
        raise CopilotError(f"no OAuth app: set {CLIENT_ID_ENV}")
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

    @property
    def chat(self) -> bool:
        """Whether Rewind. can use it (Chat Completions)."""
        return "/chat/completions" in self.endpoints


async def list_models_raw(token: str) -> list[CopilotModel]:
    """The models this account may use (enabled, in the model picker)."""
    async with httpx.AsyncClient(timeout=15) as client:
        response = await client.get(f"{API_URL}/models", headers=headers(token))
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
            )
        )
    return sorted(models, key=lambda m: m.id)


def resolve(main: ModelProfile, data_dir: Path, model: str | None) -> ModelProfile:
    """The profile for a chat's model id: ``copilot/<id>`` or one on the main endpoint."""
    if not model:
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
    token = load_token(data_dir)
    if token is None:
        raise CopilotError("not logged in to Copilot: run `rewind login copilot`")
    return ModelProfile(
        name="copilot", base_url=API_URL, model=model[len(PREFIX) :], api_key=token, kind="copilot"
    )


async def available_models(main: ModelProfile, data_dir: Path) -> tuple[list[ModelInfo], list[str]]:
    """The main endpoint's models, then Copilot's as ``copilot/<id>`` (if logged in).

    Copilot models that only speak ``/responses`` or ``/v1/messages`` are left out.
    Returns the models and any errors (one endpoint failing doesn't hide the other).
    """
    from rewind.provider import ModelInfo, list_models

    models: list[ModelInfo] = []
    errors: list[str] = []
    try:
        models += await list_models(main.base_url, main.api_key)
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
    token = load_token(data_dir)
    if token is not None:
        try:
            for m in await list_models_raw(token):
                if m.chat:
                    name = f"GitHub Copilot · {m.name}" if m.name else "GitHub Copilot"
                    models.append(ModelInfo(PREFIX + m.id, name, None, m.vision))
        except Exception as exc:
            errors.append(f"Copilot: {exc}")
    return models, errors


def _dict(value: object) -> Mapping[str, Any]:
    return cast(dict[str, Any], value) if isinstance(value, dict) else {}
