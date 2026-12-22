"""Small text helpers shared by the terminal front ends."""

from __future__ import annotations

import json

from rewind.history import Fold
from rewind.messages import ToolCall

REASONS = {
    "rewind:reflect": "end-of-turn rewind",
    "failed-call": "failed call retried",
    "edit-episode": "edits collapsed",
    "transient": "not needed",
    "trim": "output trimmed",
    "user:delete": "deleted by you",
    "user:edit": "edited by you",
}


def short_args(call: ToolCall, limit: int = 100) -> str:
    try:
        args = json.loads(call.arguments or "{}")
    except json.JSONDecodeError:
        return call.arguments[:limit]
    text = " ".join(f"{k}={v}" for k, v in args.items()) if isinstance(args, dict) else str(args)  # pyright: ignore[reportUnknownVariableType]
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def fold_why(fold: Fold) -> str:
    return REASONS.get(fold.reason) or fold.reason.replace("rewind:", "rewind ")


PIE = "○◔◑◕●"
FULL = 0.9
"""How full the context is before it shows as a warning."""


def fullness(used: int, limit: int | None) -> float | None:
    """How much of the model's context ``used`` takes (0 to 1), if its limit is known."""
    return min(1.0, used / limit) if limit else None


def pie(full: float) -> str:
    """A pie that fills with the context, like VS Code's (empty below 1/8), as the web shows."""
    return PIE[min(4, round(full * 4))]


def tokens(n: float) -> str:
    """1234 → 1.2k, like the web client."""
    n = abs(n)
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1000:
        return f"{n / 1000:.1f}k"
    return str(round(n))
