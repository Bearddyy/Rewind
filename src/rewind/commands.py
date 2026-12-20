"""Slash commands shared by the line-based REPL and the TUI.

They change the chat's settings (saved with the session) and return what to
show as :class:`Note` lines; each front end draws those its own way. Commands
that only make sense in one front end (``/rewound``, ``/exit``) stay there.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from rewind import copilot, theme
from rewind.config import THINKING_LEVELS, ModelProfile, Settings, Thinking
from rewind.engine import Engine
from rewind.learning import MODES, Mode
from rewind.messages import ImagePart, UserMessage, image_media_type, joined_text
from rewind.store import SessionInfo, SessionStore

TITLE_CHARS = 60

HELP = (
    "/model [id] · /think [level] · /check [on|off] · /memory, /skills [learn|use|off]"
    " · /agents · /stop <id> · /rewound [n] · /exit"
)


@dataclass(frozen=True)
class Note:
    """One line of command output: (text, colour) spans."""

    spans: tuple[tuple[str, str], ...]

    @classmethod
    def of(cls, text: str, colour: str = theme.MUTED) -> Note:
        return cls(((text, colour),))

    @property
    def text(self) -> str:
        return "".join(text for text, _ in self.spans)

    def painted(self) -> str:
        return "".join(theme.paint(text, colour) for text, colour in self.spans)


def parse_user_input(text: str, cwd: Path, images: Sequence[ImagePart] = ()) -> UserMessage:
    """``@path`` words naming image files are attached as images (after ``images``)."""
    words: list[str] = []
    attached = list(images)
    for word in text.split(" "):
        if word.startswith("@") and len(word) > 1:
            path = (cwd / Path(word[1:]).expanduser()).resolve()
            if path.is_file() and image_media_type(path):
                attached.append(ImagePart.from_path(path))
                continue
        words.append(word)
    return UserMessage.of(" ".join(words).strip(), attached)


def parse_thinking(text: str) -> Thinking | None:
    for level in THINKING_LEVELS:
        if text == level:
            return level
    return None


def parse_mode(text: str) -> Mode | None:
    for mode in MODES:
        if text == mode:
            return mode
    return None


def error(text: str) -> Note:
    return Note.of(f"[error] {text}", theme.ACCENT_INK)


class Commands:
    """A chat's settings and the commands that change them."""

    def __init__(
        self,
        store: SessionStore,
        info: SessionInfo,
        engine: Engine,
        default: ModelProfile,
        settings: Settings,
    ) -> None:
        self.store = store
        self.info = info
        self.engine = engine
        self.default = default
        """The endpoint's own default model; a chat may pick another."""
        self.settings = settings

    @property
    def model(self) -> str:
        return self.info.model or self.default.model

    def titled(self, message: UserMessage) -> UserMessage:
        """Name an untitled chat after its first message, and mark it updated."""
        if not self.info.title:
            text = " ".join(joined_text(message.content).split()) or "Image"
            self.info = self.info.model_copy(update={"title": text[:TITLE_CHARS]})
        self.info = self.store.touch(self.info)
        return message

    def _save(self, **changes: object) -> None:
        self.info = self.info.model_copy(update=changes)
        self.store.save(self.info)

    async def run(self, line: str) -> list[Note] | None:
        """Run a slash command; None if ``line`` isn't one of these."""
        command, _, rest = line.strip().partition(" ")
        rest = rest.strip()
        match command:
            case "/model":
                return await self.set_model(rest)
            case "/think":
                level = parse_thinking(rest)
                if level is not None:
                    self._save(thinking=level)
                    self.engine.set_model(thinking=level)
                levels = ", ".join(THINKING_LEVELS)
                return [Note.of(f"thinking {self.info.thinking} ({levels})")]
            case "/check":
                if rest in ("on", "off"):
                    self._save(check=rest == "on")
                    self.engine.config = replace(self.engine.config, reflect=self.info.check)
                state = "on" if self.info.check else "off"
                return [Note.of(f"end-of-turn rewind check {state} (on or off)")]
            case "/memory" | "/skills":
                key = command[1:]
                mode = parse_mode(rest)
                if mode is not None:
                    self._save(**{key: mode})
                    if key == "memory":
                        self.engine.set_modes(memory=mode)
                    else:
                        self.engine.set_modes(skills=mode)
                return [Note.of(f"{key} {getattr(self.info, key)} (learn, use or off)")]
            case "/agents":
                agents = list(self.engine.agents.agents.values())
                if not agents:
                    return [Note.of("no sub-agents yet")]
                return [
                    Note.of(
                        f"{a.id} [{a.status}{' · result handed over' if a.ingested else ''}] "
                        f"{' '.join(a.task.split())[:90]}",
                        theme.FG,
                    )
                    for a in agents
                ]
            case "/stop":
                agent = self.engine.agents.agents.get(rest)
                if agent is None:
                    return [Note.of("usage: /stop <sub-agent id> (see /agents)")]
                await self.engine.agents.stop(agent, by="user")
                return [Note.of(f"stopped {agent.id}", theme.CYAN)]
            case "/help":
                return [Note.of(HELP)]
            case _:
                return None

    async def set_model(self, wanted: str) -> list[Note]:
        """Switch to a model on the endpoint (or Copilot), or list them."""
        notes: list[Note] = []
        models, errors = await copilot.available_models(self.default, self.settings.data_dir)
        notes += [error(f"listing models: {e}") for e in errors]
        if wanted:
            matches = [m for m in models if m.id == wanted] or [m for m in models if wanted in m.id]
            if len(matches) == 1 or not models:
                chosen = matches[0].id if matches else wanted
                try:
                    profile = copilot.resolve(self.default, self.settings.data_dir, chosen)
                except copilot.CopilotError as exc:
                    return [*notes, error(str(exc))]
                self._save(model=chosen)
                self.engine.set_model(profile=profile)
                return [*notes, Note.of(f"model {chosen}", theme.CYAN)]
            notes.append(Note.of(f"{wanted!r} matches {len(matches)} models", theme.ACCENT))
        for m in models:
            mark = "▓" if m.id == self.model else " "
            spans = [(f"{mark} {m.id}", theme.FG)]
            if m.loaded:
                spans.append((" ● loaded", theme.CYAN))
            notes.append(Note(tuple(spans)))
            if m.name:
                notes.append(Note.of(f"    {m.name}"))
        return notes
