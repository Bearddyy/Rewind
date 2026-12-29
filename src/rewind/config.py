"""Settings and model profiles, read from the environment."""

from __future__ import annotations

import ipaddress
import os
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

DEFAULT_BASE_URL = "http://localhost:8080/v1"
DEFAULT_MODEL = ""
"""None set: new chats start on the first model the endpoint lists (see
:func:`rewind.copilot.default_model`)."""
TAILNET = ipaddress.ip_network("100.64.0.0/10")
"""Tailscale's addresses (carrier-grade NAT space): machines of your own."""


def is_local(base_url: str) -> bool:
    """Whether an endpoint runs on this machine or your own network (a LAN or tailnet
    address, or a bare or ``.local``/``.ts.net`` name), so its context is your memory."""
    host = (urlsplit(base_url).hostname or "").lower()
    if not host:
        return False
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return host == "localhost" or "." not in host or host.endswith((".local", ".ts.net"))
    return address.is_private or address.is_loopback or address.is_link_local or address in TAILNET


type Thinking = Literal["auto", "none", "minimal", "low", "medium", "high", "xhigh", "max"]
"""Sent as ``reasoning_effort``; auto sends nothing (the server's default)."""
THINKING_LEVELS: tuple[Thinking, ...] = (
    "auto",
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
)


@dataclass(frozen=True)
class ModelProfile:
    """One model on one OpenAI-compatible endpoint."""

    name: str
    base_url: str
    model: str
    api_key: str | None = None
    params: Mapping[str, Any] = field(default_factory=dict[str, Any])
    send_reasoning: bool = True
    kind: Literal["openai", "copilot"] = "openai"
    """copilot: GitHub Copilot's API (extra headers; see :mod:`rewind.copilot`)."""

    @property
    def hosted(self) -> bool:
        """Run by someone else (Copilot, a remote API), not on your machine or network."""
        return self.kind == "copilot" or not is_local(self.base_url)

    def same_endpoint(self, other: ModelProfile) -> bool:
        mine = (self.kind, self.base_url, self.api_key)
        return mine == (other.kind, other.base_url, other.api_key)


@dataclass(frozen=True)
class Settings:
    profiles: Mapping[str, ModelProfile]
    data_dir: Path
    main_endpoint: ModelProfile | None = None
    """Unresolved main endpoint profile used to resolve model selectors."""

    @property
    def main(self) -> ModelProfile:
        return self.profiles["main"]

    @property
    def main_base(self) -> ModelProfile:
        """The endpoint profile to use when resolving a model ID."""
        return self.main_endpoint or self.main

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        env = os.environ if env is None else env
        base_url = env.get("REWIND_BASE_URL", DEFAULT_BASE_URL)
        main = ModelProfile(
            name="main",
            base_url=base_url,
            model=env.get("REWIND_MODEL", DEFAULT_MODEL),
            api_key=env.get("REWIND_API_KEY"),
            send_reasoning=env.get("REWIND_SEND_REASONING", "1") != "0",
        )
        profiles = {"main": main}
        for role in ("editor", "selector"):
            model = env.get(f"REWIND_{role.upper()}_MODEL")
            profiles[role] = replace(main, name=role, model=model or main.model)
        xdg = env.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
        data_dir = Path(env.get("REWIND_DATA_DIR") or Path(xdg) / "rewind")
        return cls(profiles=profiles, data_dir=data_dir)
