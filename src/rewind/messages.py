"""Message and content types shared by the engine, the session log and providers."""

from __future__ import annotations

import base64
import json
import mimetypes
import uuid
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Annotated, Literal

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
        media_type = image_media_type(path)
        if media_type is None:
            raise ValueError(f"{path} is not a recognised image type")
        return cls.from_bytes(path.read_bytes(), media_type)

    @property
    def data_url(self) -> str:
        return f"data:{self.media_type};base64,{self.data}"


SENDABLE_IMAGE_TYPES = frozenset({"image/png", "image/jpeg", "image/gif", "image/webp"})
"""Image formats vision models take; others (an SVG is XML text) are not sent as images."""


def image_media_type(path: Path) -> str | None:
    """The file's image type, if it is one a model can be shown."""
    media_type = mimetypes.guess_type(path.name)[0]
    return media_type if media_type in SENDABLE_IMAGE_TYPES else None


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


class AssistantMessage(Frozen):
    role: Literal["assistant"] = "assistant"
    content: str = ""
    reasoning: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()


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
