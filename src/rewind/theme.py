"""Rewind.'s look: DOS-blue background, white text, ASCII dithering."""

from __future__ import annotations

import os
import random
import sys

BG = "#0000aa"
BG_DEEP = "#000088"
FG = "#ffffff"
ACCENT = "#ff5555"
ACCENT_INK = "#ff3333"
CYAN = "#55ffff"
MUTED = "#aaaaaa"

DITHER = " ░▒▓█"

LOGO = r"""
 ██████╗ ███████╗██╗    ██╗██╗███╗   ██╗██████╗
 ██╔══██╗██╔════╝██║    ██║██║████╗  ██║██╔══██╗
 ██████╔╝█████╗  ██║ █╗ ██║██║██╔██╗ ██║██║  ██║
 ██╔══██╗██╔══╝  ██║███╗██║██║██║╚██╗██║██║  ██║
 ██║  ██║███████╗╚███╔███╔╝██║██║ ╚████║██████╔╝██╗
 ╚═╝  ╚═╝╚══════╝ ╚══╝╚══╝ ╚═╝╚═╝  ╚═══╝╚═════╝ ╚═╝
"""


def _rgb(hex_colour: str) -> tuple[int, int, int]:
    value = hex_colour.lstrip("#")
    return int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)


def enabled() -> bool:
    return sys.stdout.isatty() and "NO_COLOR" not in os.environ


def fg(hex_colour: str) -> str:
    r, g, b = _rgb(hex_colour)
    return f"\x1b[38;2;{r};{g};{b}m" if enabled() else ""


def bg(hex_colour: str) -> str:
    r, g, b = _rgb(hex_colour)
    return f"\x1b[48;2;{r};{g};{b}m" if enabled() else ""


def reset() -> str:
    return "\x1b[0m" if enabled() else ""


def base() -> str:
    """Escape for normal Rewind. text: white on DOS blue."""
    return bg(BG) + fg(FG)


def paint(text: str, colour: str) -> str:
    return f"{fg(colour)}{text}{fg(FG)}" if enabled() else text


def dither_bar(width: int, *, seed: int | None = None) -> str:
    """A strip that fades from solid to empty through dither characters."""
    rng = random.Random(seed)
    out: list[str] = []
    for i in range(width):
        level = 1 - i / max(width - 1, 1)
        jitter = rng.uniform(-0.18, 0.18)
        index = round(max(0.0, min(1.0, level + jitter)) * (len(DITHER) - 1))
        out.append(DITHER[index])
    return "".join(out)


def glitch(text: str, *, amount: float = 0.04, seed: int | None = None) -> str:
    """Swap a few non-space characters for dither blocks."""
    rng = random.Random(seed)
    return "".join(
        rng.choice(DITHER[1:4]) if ch not in " \n" and rng.random() < amount else ch for ch in text
    )


def banner(width: int = 60) -> str:
    logo = glitch(LOGO.strip("\n"), amount=0.03)
    lines = [paint(line, FG) for line in logo.splitlines()]
    bar = paint(dither_bar(width), CYAN)
    return "\n".join([bar, *lines, bar])
