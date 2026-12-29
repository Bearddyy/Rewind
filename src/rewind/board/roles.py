"""Turning a role's configured tool list into the tools an agent actually gets.

A tool list is names and globs (``board_*``, ``read``). Board tools are bound to the agent's
``BoardHandle``; everything else comes from Rewind's registry. Tools not in the list are not
in the agent's schema at all, so a researcher is never offered ``edit``.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from fnmatch import fnmatchcase
from typing import Any

from rewind.board.models import ROLES, Role
from rewind.board.tools import BOARD_TOOLS, BoardHandle
from rewind.tools import registry
from rewind.tools.base import Tool, ToolSet

DEFAULT_TOOLS: dict[Role, tuple[str, ...]] = {
    "orchestrator": ("board_*", "read", "rewind"),
    "thinker": (
        "board_list",
        "board_get",
        "board_create",
        "board_update",
        "board_note",
        "board_set_blockers",
        "board_queue",
        "board_close",
        "board_split",
        "board_escalate",
        "board_elevate",
        "board_done",
        "read",
        "python",
        "browser",
        "rewind",
    ),
    "worker": (
        "board_list",
        "board_get",
        "board_create",
        "board_note",
        "board_block",
        "board_escalate",
        "board_elevate",
        "board_done",
        "read",
        "edit",
        "write",
        "bash",
        "python",
        "browser",
        "rewind",
    ),
}
"""What each role gets unless the config says otherwise."""


class UnknownToolError(KeyError):
    """A tool name or pattern in a role's list that matches nothing."""


def expand(patterns: Iterable[str], available: Sequence[str]) -> list[str]:
    """Names from ``available`` matching any pattern, in pattern order, once each.

    A pattern that matches nothing is an error: a typo in the config would otherwise
    silently leave a role without a tool.
    """
    chosen: list[str] = []
    for pattern in patterns:
        matches = [name for name in available if fnmatchcase(name, pattern)]
        if not matches:
            raise UnknownToolError(
                f"tool {pattern!r} matches nothing. Available: {', '.join(available)}"
            )
        chosen += [name for name in matches if name not in chosen]
    return chosen


def known_tool_names() -> list[str]:
    """Every tool a role's list may name: the board tools, then Rewind's registered ones."""
    board = [tool.name for tool in BOARD_TOOLS]
    return [*board, *(name for name in registry.names() if name not in board)]


def build_toolset(patterns: Iterable[str], handle: BoardHandle) -> ToolSet:
    """The tools for one agent: the named board tools (bound to ``handle``) and Rewind tools."""
    board = {tool.name: tool for tool in BOARD_TOOLS}
    names = expand(patterns, known_tool_names())
    instances: list[Tool[Any]] = []
    plain: list[str] = []
    for name in names:
        if name in board:
            instances.append(board[name](handle))
        else:
            plain.append(name)
    rewind_tools = ToolSet.from_registry(plain) if plain else ToolSet([])
    return ToolSet([*instances, *rewind_tools])


def known_roles() -> tuple[Role, ...]:
    return ROLES
