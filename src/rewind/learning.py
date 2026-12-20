"""Memory and skills: markdown files kept per machine in Rewind.'s data folder.

Memory is a few short bulleted files, one per category, plus one per working
folder. Skills are ``skills/<name>/SKILL.md`` (name and description in front
matter) with optional ``references/``, ``templates/`` and ``scripts/`` files.

Both are read into the system prompt when an engine starts (and when a chat's
setting changes), then left alone, so writes during a session do not break the
prompt cache; the model that wrote them knows what it wrote.
"""

from __future__ import annotations

import fcntl
import hashlib
import os
import re
import shutil
from collections.abc import Generator, Iterable
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

type Mode = Literal["off", "use", "learn"]
"""off: not in the prompt, no tools. use: in the prompt, read only. learn: also updated."""
MODES: tuple[Mode, ...] = ("learn", "use", "off")

type Category = Literal["user", "feedback", "environment", "project"]
CATEGORIES: tuple[Category, ...] = ("user", "feedback", "environment", "project")
CATEGORY_HINTS: dict[Category, str] = {
    "user": "who the user is, how they want you to work",
    "feedback": "corrections to your approach",
    "environment": "this machine: tools, paths, endpoints, quirks",
    "project": "this working folder: conventions, state, decisions",
}
CHAR_LIMIT = 1500
"""Per category file (~375 tokens), so the prompt section stays bounded."""

SKILL_NAME = re.compile(r"^[a-z0-9][a-z0-9-]{1,62}$")
SKILL_SUBDIRS = ("references", "templates", "scripts")


class LearningError(ValueError):
    """A memory or skill operation that cannot be done (message is for the model)."""


@contextmanager
def _locked(root: Path) -> Generator[None]:
    """Serialise writers across chats and processes."""
    root.mkdir(parents=True, exist_ok=True)
    fd = os.open(root / ".lock", os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _one_line(text: str) -> str:
    return " ".join(text.split())


# -- memory ---------------------------------------------------------------------


class MemoryStore:
    def __init__(self, home: Path, cwd: Path) -> None:
        self.root = home / "memory"
        self.cwd = cwd

    def path(self, category: Category) -> Path:
        if category != "project":
            return self.root / f"{category}.md"
        resolved = str(self.cwd.resolve())
        slug = re.sub(r"[^A-Za-z0-9]+", "-", resolved).strip("-")[-48:] or "root"
        digest = hashlib.sha1(resolved.encode()).hexdigest()[:8]
        return self.root / "projects" / f"{slug}-{digest}.md"

    def entries(self, category: Category) -> list[str]:
        path = self.path(category)
        if not path.exists():
            return []
        lines = path.read_text(encoding="utf-8").splitlines()
        return [line[2:].strip() for line in lines if line.startswith("- ")]

    def size(self, category: Category) -> int:
        return len(self._render(category, self.entries(category)))

    def _render(self, category: Category, entries: Iterable[str]) -> str:
        body = "".join(f"- {entry}\n" for entry in entries)
        if category == "project":
            return f"<!-- {self.cwd.resolve()} -->\n{body}"
        return body

    def _save(self, category: Category, entries: list[str]) -> None:
        text = self._render(category, entries)
        if len(text) > CHAR_LIMIT:
            raise LearningError(
                f"{category} memory is full ({self.size(category)}/{CHAR_LIMIT} chars): "
                "replace or remove an entry first."
            )
        _write(self.path(category), text)

    def add(self, category: Category, text: str) -> None:
        entry = _one_line(text)
        if not entry:
            raise LearningError("text is empty")
        with _locked(self.root):
            entries = self.entries(category)
            if entry in entries:
                raise LearningError("that entry is already saved")
            self._save(category, [*entries, entry])

    def _find(self, entries: list[str], old: str) -> int:
        needle = _one_line(old)
        matches = [i for i, e in enumerate(entries) if needle and needle in e]
        if len(matches) != 1:
            found = "no entry" if not matches else f"{len(matches)} entries"
            raise LearningError(f"old matches {found}; give a part unique to one entry")
        return matches[0]

    def replace(self, category: Category, old: str, text: str) -> None:
        entry = _one_line(text)
        if not entry:
            raise LearningError("text is empty")
        with _locked(self.root):
            entries = self.entries(category)
            entries[self._find(entries, old)] = entry
            self._save(category, entries)

    def remove(self, category: Category, old: str) -> None:
        with _locked(self.root):
            entries = self.entries(category)
            del entries[self._find(entries, old)]
            self._save(category, entries)

    def prompt_section(self, mode: Mode) -> str:
        if mode == "off":
            return ""
        lines = ["# Memory"]
        intro = "Notes saved on this machine; trust them unless this conversation contradicts them."
        if mode == "learn":
            intro += (
                " memory(...) adds, replaces or removes one when you learn something lasting; "
                "changes show here from the next session."
            )
        lines.append(intro)
        empty = True
        for category in CATEGORIES:
            entries = self.entries(category)
            if entries:
                empty = False
                lines.append(f"## {category}")
                lines.extend(f"- {entry}" for entry in entries)
        if empty:
            lines.append("None saved yet.")
        return "\n".join(lines) + "\n"


# -- skills ---------------------------------------------------------------------


@dataclass(frozen=True)
class SkillInfo:
    name: str
    description: str


def _front_matter(text: str) -> dict[str, str]:
    if not text.startswith("---\n"):
        return {}
    end = text.find("\n---", 4)
    if end < 0:
        return {}
    fields: dict[str, str] = {}
    for line in text[4:end].splitlines():
        key, sep, value = line.partition(":")
        if sep and not line.startswith(" "):
            fields[key.strip()] = value.strip().strip("\"'")
    return fields


class SkillStore:
    def __init__(self, home: Path) -> None:
        self.root = home / "skills"

    def skill_dir(self, name: str) -> Path:
        if not SKILL_NAME.match(name):
            raise LearningError("skill names are lowercase words joined by '-', e.g. 'pdf-export'")
        return self.root / name

    def list(self) -> list[SkillInfo]:
        if not self.root.is_dir():
            return []
        skills: list[SkillInfo] = []
        for path in sorted(self.root.glob("*/SKILL.md")):
            fields = _front_matter(path.read_text(encoding="utf-8"))
            name = fields.get("name", path.parent.name)
            skills.append(SkillInfo(name, fields.get("description", "")))
        return skills

    def file(self, name: str, file: str | None = None) -> Path:
        base = self.skill_dir(name)
        if file is None:
            return base / "SKILL.md"
        relative = Path(file)
        parts = relative.parts
        if relative.is_absolute() or ".." in parts or not parts or parts[0] not in SKILL_SUBDIRS:
            raise LearningError(f"file must be under {', '.join(SKILL_SUBDIRS)}/ in the skill")
        return base / relative

    def view(self, name: str, file: str | None = None) -> str:
        path = self.file(name, file)
        if not path.exists():
            known = ", ".join(s.name for s in self.list()) or "none yet"
            raise LearningError(f"no such skill file. Skills: {known}")
        text = path.read_text(encoding="utf-8")
        if file is None:
            extras = sorted(
                str(p.relative_to(path.parent))
                for sub in SKILL_SUBDIRS
                for p in (path.parent / sub).rglob("*")
                if p.is_file()
            )
            if extras:
                text += "\n\nFiles: " + ", ".join(extras)
        return text

    def create(self, name: str, description: str, body: str) -> None:
        description = _one_line(description)
        if not description:
            raise LearningError("description is required: one line saying when to use the skill")
        path = self.file(name)
        with _locked(self.root):
            if path.exists():
                raise LearningError(f"skill {name!r} exists; view it, then patch it")
            _write(path, f"---\nname: {name}\ndescription: {description}\n---\n\n{body.strip()}\n")

    def patch(self, name: str, old: str, new: str, file: str | None = None) -> None:
        path = self.file(name, file)
        with _locked(self.root):
            if not path.exists():
                raise LearningError("no such skill file")
            text = path.read_text(encoding="utf-8")
            count = text.count(old) if old else 0
            if count != 1:
                raise LearningError(f"old text found {count} times; it must match exactly once")
            _write(path, text.replace(old, new, 1))

    def delete(self, name: str) -> None:
        base = self.skill_dir(name)
        with _locked(self.root):
            if not base.is_dir():
                raise LearningError(f"no skill {name!r}")
            shutil.rmtree(base)

    def write_file(self, name: str, file: str, content: str) -> None:
        if not file:
            raise LearningError("file is required")
        if not self.file(name).exists():
            raise LearningError(f"no skill {name!r}; create it first")
        path = self.file(name, file)
        with _locked(self.root):
            _write(path, content)

    def prompt_section(self, mode: Mode) -> str:
        if mode == "off":
            return ""
        skills = self.list()
        lines = ["# Skills"]
        intro = "Procedures for classes of task, saved on this machine. Before such a task, load "
        intro += "its skill with skill_view(name)."
        if mode == "learn":
            intro += (
                " When you learn something that would help next time, fix or extend the skill "
                "with skill_manage (view it first)."
            )
        lines.append(intro)
        if skills:
            lines.extend(f"- {s.name}: {s.description}" for s in skills)
        else:
            lines.append("None saved yet.")
        return "\n".join(lines) + "\n"
