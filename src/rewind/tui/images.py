"""Images in the terminal: dithered ASCII previews, and image paths dropped or pasted in.

Only the preview is ASCII; the model is sent the real image.
"""

from __future__ import annotations

import base64
import io
import shlex
from pathlib import Path
from urllib.parse import unquote, urlparse

from rich.text import Text

from rewind.messages import ImagePart, image_media_type
from rewind.theme import DITHER

CELL_ASPECT = 0.5
"""A terminal cell is about twice as tall as it is wide."""


def ascii_art(image: ImagePart, width: int = 48, max_rows: int = 22) -> Text:
    """The image as dither characters, each in its pixel's colour."""
    try:
        from PIL import Image

        with Image.open(io.BytesIO(base64.b64decode(image.data))) as source:
            picture = source.convert("RGB")
    except Exception:
        return Text(f"[image: {image.media_type}]", style="italic")
    w, h = picture.size
    cols = max(1, min(width, w))
    rows = max(1, round(h / w * cols * CELL_ASPECT))
    if rows > max_rows:
        cols = max(1, round(cols * max_rows / rows))
        rows = max_rows
    pixels: bytes = picture.resize((cols, rows)).tobytes()  # pyright: ignore[reportUnknownMemberType]
    text = Text(no_wrap=True, overflow="crop")
    ramp = DITHER[1:]  # never blank: dark pixels still show as ░
    for y in range(rows):
        for x in range(cols):
            at = (y * cols + x) * 3
            r, g, b = pixels[at], pixels[at + 1], pixels[at + 2]
            light = (0.299 * r + 0.587 * g + 0.114 * b) / 255
            char = ramp[min(len(ramp) - 1, int(light * len(ramp)))]
            text.append(char, style=f"rgb({r},{g},{b})")
        if y < rows - 1:
            text.append("\n")
    return text


def _as_path(word: str, cwd: Path) -> Path | None:
    if word.startswith("file://"):
        word = unquote(urlparse(word).path)
    path = (cwd / Path(word).expanduser()).resolve()
    return path if path.is_file() and image_media_type(path) else None


def pasted_images(text: str, cwd: Path) -> list[Path] | None:
    """The image files a paste names, if it is nothing but image paths.

    Dropping a file on a terminal pastes its path: quoted, backslash-escaped or
    as a ``file://`` URL depending on the terminal.
    """
    text = text.strip()
    if not text or len(text) > 4096:
        return None
    try:
        words = shlex.split(text)
    except ValueError:
        return None
    paths = [_as_path(word, cwd) for word in words]
    if not paths or any(p is None for p in paths):
        return None
    return [p for p in paths if p is not None]
