"""Which folder the board works in, and the folders it can be pointed at.

The web server starts the board in the folder Rewind was launched from. ``ProjectBook`` lets the
page change it: it resolves what was typed (``tankgame`` means a folder inside the launch folder),
suggests the folders to pick from, and remembers the choice (and recent ones) in the data folder
so a restart reopens the same project.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from rewind.board.models import BoardError

FILE_NAME = "board-projects.json"
RECENT = 8
MAX_FOLDERS = 300


@dataclass(frozen=True)
class Folder:
    name: str
    git: bool


class ProjectBook:
    def __init__(self, base: Path, data_dir: Path) -> None:
        self.base = base
        """Where Rewind was launched: relative names are looked for here, and its folders are
        offered as choices."""
        self._file = data_dir / FILE_NAME

    # -- what is remembered --------------------------------------------------------------------

    def _read(self) -> dict[str, object]:
        try:
            data = json.loads(self._file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}  # type: ignore[return-value]

    def current(self) -> Path:
        """The last project chosen if it is still there, else the launch folder."""
        saved = self._read().get("current")
        if isinstance(saved, str) and Path(saved).is_dir():
            return Path(saved)
        return self.base

    def recent(self) -> list[str]:
        saved = self._read().get("recent")
        items = [p for p in saved if isinstance(p, str)] if isinstance(saved, list) else []  # type: ignore[reportUnknownVariableType]
        return [p for p in items if Path(p).is_dir()]

    def remember(self, project: Path) -> None:
        """Make ``project`` the current one. Failing to save never blocks the switch."""
        keep = [str(project), *(p for p in self.recent() if p != str(project))][:RECENT]
        try:
            self._file.parent.mkdir(parents=True, exist_ok=True)
            self._file.write_text(
                json.dumps({"current": str(project), "recent": keep}), encoding="utf-8"
            )
        except OSError:
            pass

    # -- choosing --------------------------------------------------------------------------------

    def resolve(self, text: str) -> Path:
        """The folder a typed name or path means. Raises ``BoardError`` if it is not a folder."""
        text = text.strip()
        if not text:
            raise BoardError("type a folder name or path")
        path = Path(text).expanduser()
        if not path.is_absolute():
            path = self.base / path
        try:
            path = path.resolve()
        except OSError as exc:
            raise BoardError(f"can't open {text}: {exc.strerror or exc}") from exc
        if not path.is_dir():
            raise BoardError(f"{path} is not a folder")
        return path

    def folders(self) -> list[Folder]:
        """The folders inside the launch folder, git projects first."""
        found: list[Folder] = []
        try:
            for entry in sorted(self.base.iterdir(), key=lambda p: p.name.lower()):
                if entry.name.startswith(".") or not entry.is_dir():
                    continue
                found.append(Folder(entry.name, (entry / ".git").exists()))
                if len(found) >= MAX_FOLDERS:
                    break
        except OSError:
            return []
        return sorted(found, key=lambda f: not f.git)

    def listing(self, current: Path) -> dict[str, object]:
        return {
            "current": str(current),
            "base": str(self.base),
            "recent": self.recent(),
            "folders": [{"name": f.name, "git": f.git} for f in self.folders()],
        }
