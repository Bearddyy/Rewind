"""Session storage shared by the CLI and the web server.

Each chat is ``sessions/<id>.jsonl`` (the log) plus ``sessions/<id>.meta.json``
(title, working directory, timestamps). A ``<id>.lock`` file, held with
``flock`` while a process has the chat open, stops two processes writing the
same log.
"""

from __future__ import annotations

import datetime
import fcntl
import os
import shutil
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

from pydantic import BaseModel

from rewind.config import Thinking
from rewind.learning import Mode
from rewind.messages import new_id
from rewind.session import Session


class SessionInfo(BaseModel):
    id: str
    title: str = ""
    cwd: str
    created: str
    updated: str
    memory: Mode = "learn"
    skills: Mode = "learn"
    model: str | None = None
    """Model id on the endpoint; None: the default."""
    thinking: Thinking = "auto"
    check: bool = True
    """The end-of-turn rewind check (a background request after each turn)."""


class SessionLocked(RuntimeError):
    pass


def _now() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


class SessionStore:
    def __init__(self, data_dir: Path) -> None:
        self.root = data_dir / "sessions"
        self.root.mkdir(parents=True, exist_ok=True)

    def log_path(self, session_id: str) -> Path:
        return self.root / f"{session_id}.jsonl"

    def _meta_path(self, session_id: str) -> Path:
        return self.root / f"{session_id}.meta.json"

    def create(
        self,
        cwd: Path,
        title: str = "",
        *,
        memory: Mode = "learn",
        skills: Mode = "learn",
        model: str | None = None,
        thinking: Thinking = "auto",
        check: bool = True,
    ) -> SessionInfo:
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        now = _now()
        info = SessionInfo(
            id=f"{stamp}-{new_id()}",
            title=title,
            cwd=str(cwd),
            created=now,
            updated=now,
            memory=memory,
            skills=skills,
            model=model,
            thinking=thinking,
            check=check,
        )
        self.save(info)
        return info

    def save(self, info: SessionInfo) -> None:
        path = self._meta_path(info.id)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(info.model_dump_json(indent=1), encoding="utf-8")
        tmp.replace(path)

    def touch(self, info: SessionInfo) -> SessionInfo:
        info = info.model_copy(update={"updated": _now()})
        self.save(info)
        return info

    def get(self, session_id: str) -> SessionInfo:
        path = self._meta_path(session_id)
        if not path.exists():
            raise KeyError(session_id)
        return SessionInfo.model_validate_json(path.read_text(encoding="utf-8"))

    def list(self) -> list[SessionInfo]:
        infos: list[SessionInfo] = []
        for path in self.root.glob("*.meta.json"):
            try:
                infos.append(SessionInfo.model_validate_json(path.read_text(encoding="utf-8")))
            except ValueError:
                continue
        return sorted(infos, key=lambda i: i.updated, reverse=True)

    def find(self, ref: str) -> SessionInfo:
        """Look a session up by id, unique id prefix, or 'latest'."""
        infos = self.list()
        if ref == "latest":
            if not infos:
                raise KeyError("there are no sessions yet")
            return infos[0]
        matches = [i for i in infos if i.id == ref] or [i for i in infos if i.id.startswith(ref)]
        if len(matches) != 1:
            raise KeyError(f"{ref!r} matches {len(matches)} sessions")
        return matches[0]

    def open(self, info: SessionInfo) -> Session:
        path = self.log_path(info.id)
        return Session.load(path) if path.exists() else Session(path)

    def archive(self, session_id: str) -> None:
        target = self.root / "archive"
        target.mkdir(exist_ok=True)
        for path in self.root.glob(f"{session_id}.*"):
            if path.suffix != ".lock":
                shutil.move(path, target / path.name)
        scratch = self.root / session_id
        if scratch.is_dir():
            shutil.move(scratch, target / session_id)

    def delete(self, session_id: str) -> None:
        """Remove a chat for good: log, meta, lock and scratch files.

        Raises :class:`SessionLocked` if another process has it open.
        """
        self.get(session_id)  # KeyError if there is no such chat
        fd = self.hold(session_id)
        try:
            for path in self.root.glob(f"{session_id}.*"):
                if path.suffix != ".lock":
                    path.unlink()
            scratch = self.root / session_id
            if scratch.is_dir():
                shutil.rmtree(scratch)
        finally:
            os.close(fd)
        (self.root / f"{session_id}.lock").unlink(missing_ok=True)

    @contextmanager
    def lock(self, session_id: str) -> Generator[None]:
        handle = self.hold(session_id)
        try:
            yield
        finally:
            os.close(handle)

    def hold(self, session_id: str) -> int:
        """Take the session's lock; returns the fd to close to release it."""
        fd = os.open(self.root / f"{session_id}.lock", os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            raise SessionLocked(f"session {session_id} is open in another process") from None
        return fd
