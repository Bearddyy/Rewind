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


def tokens(n: float) -> str:
    """1234 → 1.2k, like the web client."""
    n = abs(n)
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1000:
        return f"{n / 1000:.1f}k"
    return str(round(n))
