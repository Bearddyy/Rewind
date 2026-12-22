"""Message and content types shared by the engine, the session log and providers."""

from __future__ import annotations

import base64
import io
import json
import mimetypes
import uuid
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field


def new_id() -> str:
    """Short random id used for log entries and synthetic tool calls."""
    return uuid.uuid4().hex[:8]


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class TextPart(Frozen):
    type: Literal["text"] = "text"
    text: str


class ImagePart(Frozen):
    type: Literal["image"] = "image"
    media_type: str
    data: str
    """Base64-encoded image bytes."""

    @classmethod
    def from_bytes(cls, data: bytes, media_type: str) -> ImagePart:
        return cls(media_type=media_type, data=base64.b64encode(data).decode("ascii"))

    @classmethod
    def from_path(cls, path: Path) -> ImagePart:
        return load_image(path)[0]

    @property
    def data_url(self) -> str:
        return f"data:{self.media_type};base64,{self.data}"


SENDABLE_IMAGE_TYPES = frozenset({"image/png", "image/jpeg", "image/webp"})
"""Image formats sent to models as they are (llama.cpp's server refuses GIF)."""

CONVERTED_IMAGE_TYPES = frozenset(
    {"image/gif", "image/bmp", "image/tiff", "image/vnd.microsoft.icon", "image/x-icon"}
)
"""Image formats turned into PNG to be shown. Others, like SVG (XML text), are not images here."""


def image_media_type(path: Path) -> str | None:
    """The file's image type, if it is one a model can be shown (perhaps converted)."""
    media_type = mimetypes.guess_type(path.name)[0]
    if media_type in SENDABLE_IMAGE_TYPES or media_type in CONVERTED_IMAGE_TYPES:
        return media_type
    return None


def load_image(path: Path) -> tuple[ImagePart, str | None]:
    """The image as a model can be shown it, and a note if it had to be converted.

    Raises ``ValueError`` if the file is not an image Rewind. can show.
    """
    media_type = image_media_type(path)
    if media_type is None:
        raise ValueError(f"{path.name} is not a PNG, JPEG, WebP, GIF, BMP, TIFF or ICO image")
    data = path.read_bytes()
    if media_type in SENDABLE_IMAGE_TYPES:
        return ImagePart.from_bytes(data, media_type), None
    try:
        from PIL import Image

        with Image.open(io.BytesIO(data)) as source:
            frames: int = getattr(source, "n_frames", 1)
            out = io.BytesIO()
            source.save(out, "PNG")  # the first frame
    except Exception as exc:
        raise ValueError(f"{path.name} could not be read as {media_type}: {exc}") from exc
    note = f"{media_type} converted to PNG"
    if frames > 1:
        note += f", first of {frames} frames"
    return ImagePart.from_bytes(out.getvalue(), "image/png"), note


ContentPart = Annotated[TextPart | ImagePart, Field(discriminator="type")]


def text_parts(text: str) -> tuple[ContentPart, ...]:
    return (TextPart(text=text),)


def joined_text(parts: Iterable[ContentPart]) -> str:
    return "\n".join(p.text for p in parts if isinstance(p, TextPart))


class ToolCall(Frozen):
    id: str
    name: str
    arguments: str
    """Raw JSON arguments exactly as the model produced them."""

    @classmethod
    def make(cls, name: str, arguments: BaseModel | dict[str, object]) -> ToolCall:
        raw = (
            arguments.model_dump_json(exclude_defaults=True)
            if isinstance(arguments, BaseModel)
            else json.dumps(arguments)
        )
        return cls(id=f"rw_{new_id()}", name=name, arguments=raw)


class SystemMessage(Frozen):
    role: Literal["system"] = "system"
    content: str


class UserMessage(Frozen):
    role: Literal["user"] = "user"
    content: tuple[ContentPart, ...]

    @classmethod
    def of(cls, text: str, images: Sequence[ImagePart] = ()) -> UserMessage:
        parts: list[ContentPart] = [TextPart(text=text)] if text else []
        parts.extend(images)
        return cls(content=tuple(parts))


class NativeTurn(Frozen):
    """A reply as its provider's own API returned it, kept so signed thinking (Anthropic)
    or encrypted reasoning (Responses) can go back verbatim to the same model.

    Providers replay it only while the message still says what it says; once a rewind
    or an edit changes the message, it is rebuilt from the plain fields instead.
    """

    api: Literal["anthropic", "responses"]
    model: str
    items: tuple[dict[str, Any], ...]


class AssistantMessage(Frozen):
    role: Literal["assistant"] = "assistant"
    content: str = ""
    reasoning: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    native: NativeTurn | None = None


class ToolMessage(Frozen):
    role: Literal["tool"] = "tool"
    tool_call_id: str
    name: str
    content: tuple[ContentPart, ...]
    is_error: bool = False


Message = Annotated[
    SystemMessage | UserMessage | AssistantMessage | ToolMessage,
    Field(discriminator="role"),
]

IMAGE_TOKEN_ESTIMATE = 1000


def estimate_tokens(message: Message) -> int:
    """Cheap size estimate (chars/4); exact counts come from provider usage."""
    match message:
        case SystemMessage(content=text):
            return len(text) // 4
        case UserMessage(content=parts) | ToolMessage(content=parts):
            images = sum(1 for p in parts if isinstance(p, ImagePart))
            return len(joined_text(parts)) // 4 + images * IMAGE_TOKEN_ESTIMATE
        case AssistantMessage():
            chars = len(message.content) + len(message.reasoning or "")
            chars += sum(len(c.name) + len(c.arguments) for c in message.tool_calls)
            return chars // 4
