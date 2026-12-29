"""Git for the board: a branch and checkout per worker task, tests, and the merge.

The rules that keep it from falling over the way the first attempt did:
- A branch is named for the work (``board/add-greeting``), not for the agent doing it; the name
  is kept on the task, and gets the task's id added only if it would clash.
- Preparing a task's checkout is idempotent. A branch left over from an earlier run is reused
  (with the work already on it), a stale worktree registration is pruned, and nothing here
  fails because something already exists.
- A checkout is kept while its task is unfinished (blocked, escalated, failed) so the work
  survives, and removed once the task is complete or closed.
- Merging into the base branch is one at a time. The task's branch first takes in the
  base branch, inside its own checkout, so conflicts are the worker's to resolve with its tools.
  Tests run there. Only then does the base branch fast-forward.
"""

from __future__ import annotations

import asyncio
import contextlib
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

from rewind.board.config import BoardConfig
from rewind.board.models import TERMINAL, Actor, Task
from rewind.board.store import Store
from rewind.board.workspace import DirectWorkspace, FinishResult, Workspace
from rewind.shell import run_shell

TEST_TIMEOUT = 900.0
OUTPUT_TAIL = 6000
SYNC_ATTEMPTS = 3
"""Times a finish re-syncs with the base branch if it moves while the tests run."""
IDENTITY = ("-c", "user.name=Rewind Board", "-c", "user.email=board@rewind.invalid")
FIRST_COMMIT_MAX_FILES = 5000
"""A repo with no commits is committed as it stands, unless that is more files than this (the
folder is probably not a project, or lacks a .gitignore)."""


class WorkspaceError(RuntimeError):
    """Something about the project's git state the agents can't fix (the message says what)."""


@dataclass(frozen=True)
class Git:
    cwd: Path

    async def run(self, *args: str, check: bool = True) -> tuple[int, str]:
        proc = await asyncio.create_subprocess_exec(
            "git",
            "-C",
            str(self.cwd),
            *args,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env={**_env(), "GIT_TERMINAL_PROMPT": "0", "GIT_EDITOR": "true"},
        )
        out, _ = await proc.communicate()
        text = out.decode("utf-8", errors="replace").strip()
        code = proc.returncode if proc.returncode is not None else -1
        if check and code != 0:
            raise WorkspaceError(f"git {' '.join(args)} failed in {self.cwd}: {text}")
        return code, text

    async def out(self, *args: str) -> str:
        return (await self.run(*args))[1]

    async def ok(self, *args: str) -> bool:
        return (await self.run(*args, check=False))[0] == 0


def _env() -> dict[str, str]:
    import os

    return dict(os.environ)


SLUG_MAX = 48


def slug(title: str) -> str:
    """``Add the CLI's --verbose flag`` -> ``add-the-cli-s-verbose-flag``."""
    words = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    if len(words) > SLUG_MAX:
        words = words[:SLUG_MAX].rsplit("-", 1)[0] or words[:SLUG_MAX]
    return words.strip("-") or "task"


def branch_name(task: Task) -> str:
    """The task's branch: the one recorded on it, or what its title would be called."""
    return task.branch or f"board/{slug(task.title)}"


def uses_checkout(task: Task) -> bool:
    """Coding roles get a branch; orchestrators and reviewers read the base branch.

    Custom roles default to worker behavior and can override tools/prompt in board.toml.
    """
    return task.role not in ("orchestrator", "thinker") and task.kind == "work"


class GitWorkspace:
    def __init__(
        self,
        project: Path,
        *,
        base_branch: str = "main",
        test_cmd: str = "",
        worktrees: Path | None = None,
    ) -> None:
        self.project = project
        self.base = base_branch
        self.test_cmd = test_cmd
        self.worktrees = worktrees or project / ".rewind" / "worktrees"
        self.git = Git(project)
        self._merge_lock = asyncio.Lock()
        self._store: Store | None = None

    # -- setup --------------------------------------------------------------------------------

    async def check(self) -> None:
        """The project is a git repo on its base branch with at least one commit."""
        if not await self.git.ok("rev-parse", "--git-dir"):
            raise WorkspaceError(
                f"{self.project} is not a git repository. Run `git init` there (or run with "
                "--init-git; the board makes the first commit itself), or turn worktrees off in "
                "board.toml "
                "([board] worktrees = false)."
            )
        await self._hide_board_folder()
        if not await self.git.ok("rev-parse", "--verify", "HEAD"):
            await self._first_commit()
        current = await self.git.out("rev-parse", "--abbrev-ref", "HEAD")
        if current != self.base:
            raise WorkspaceError(
                f"{self.project} is on {current!r} but the board merges into {self.base!r}. "
                f"Check out {self.base}, or set base_branch in board.toml."
            )

    async def _hide_board_folder(self) -> None:
        """Keep the board's own ``.rewind/`` folder out of git, without touching .gitignore."""
        exclude = Path(await self.git.out("rev-parse", "--git-path", "info/exclude"))
        exclude = exclude if exclude.is_absolute() else self.project / exclude
        exclude.parent.mkdir(parents=True, exist_ok=True)
        lines = exclude.read_text().splitlines() if exclude.exists() else []
        if ".rewind/" not in lines:
            exclude.write_text("\n".join([*lines, ".rewind/"]) + "\n")

    async def _first_commit(self) -> None:
        """A repo with no commits has nothing for workers' branches to start from, so commit
        what is there (honouring .gitignore) on the base branch. An empty folder gets an empty
        commit."""
        waiting = (await self.git.out("ls-files", "--others", "--exclude-standard")).splitlines()
        if len(waiting) > FIRST_COMMIT_MAX_FILES:
            raise WorkspaceError(
                f"{self.project} has no commits yet and {len(waiting)} files that aren't "
                "ignored, so I won't commit them all as a first commit. Add a .gitignore or "
                "make the first commit yourself."
            )
        await self.git.run("symbolic-ref", "HEAD", f"refs/heads/{self.base}")
        await self.git.run("add", "-A")
        await self.git.run(*IDENTITY, "commit", "--allow-empty", "-m", "Initial commit")

    async def start(self, store: Store) -> None:
        self._store = store
        await self.check()
        await self.git.run("worktree", "prune")
        if not self.worktrees.is_dir():
            return
        for path in sorted(self.worktrees.iterdir()):
            try:
                task = store.get(path.name)
            except ValueError:
                continue
            if task.status in TERMINAL:
                await self._remove_checkout(task)

    # -- a task's checkout ------------------------------------------------------------------------

    def path_for(self, task: Task) -> Path:
        return self.worktrees / task.id

    async def prepare(self, task: Task) -> Path:
        if not uses_checkout(task):
            return self.project
        path = self.path_for(task)
        branch = task.branch or await self._choose_branch(task)
        if path.is_dir() and await Git(path).ok("rev-parse", "--git-dir"):
            return path  # still there from before: carry on in it
        # Whatever is left of an earlier attempt must not get in the way.
        if path.exists():
            shutil.rmtree(path, ignore_errors=True)
        await self.git.run("worktree", "prune")
        path.parent.mkdir(parents=True, exist_ok=True)
        if await self.git.ok("rev-parse", "--verify", "--quiet", f"refs/heads/{branch}"):
            await self.git.run("worktree", "add", str(path), branch)
        else:
            await self.git.run("worktree", "add", "-b", branch, str(path), self.base)
        await self._ensure_identity(Git(path))
        return path

    async def _choose_branch(self, task: Task) -> str:
        """A readable name for the feature (``board/add-greeting``), kept on the task so a
        reworded title doesn't rename it. The task's id is added only if the name is taken."""
        wanted = branch_name(task)
        taken: set[str] = set()
        if self._store is not None:
            taken = {t.branch for t in self._store.list() if t.branch and t.id != task.id}
        exists = await self.git.ok("rev-parse", "--verify", "--quiet", f"refs/heads/{wanted}")
        name = (
            wanted
            if wanted not in taken and not exists
            else f"{wanted}-{task.id.lower().replace('-', '')}"
        )
        if self._store is not None:
            self._store.update(Actor(role="scheduler"), task.id, branch=name)
        return name

    async def _ensure_identity(self, git: Git) -> None:
        for key, value in (("user.name", "Rewind Board"), ("user.email", "board@rewind.invalid")):
            if not (await git.run("config", key, check=False))[1]:
                await git.run("config", key, value)

    async def release(self, task: Task) -> None:
        if task.status in TERMINAL and uses_checkout(task):
            await self._remove_checkout(task)

    async def _remove_checkout(self, task: Task) -> None:
        path = self.path_for(task)
        if path.exists():
            if not await self.git.ok("worktree", "remove", "--force", str(path)):
                shutil.rmtree(path, ignore_errors=True)
            await self.git.run("worktree", "prune", check=False)
        branch = branch_name(task)
        # Only a branch that is merged into the base goes. A task marked complete by hand (or
        # closed) may have work on its branch that never merged: that stays.
        if task.status == "complete" and await self.git.ok(
            "rev-parse", "--verify", "--quiet", f"refs/heads/{branch}"
        ):
            await self.git.run("branch", "-d", branch, check=False)

    # -- finishing --------------------------------------------------------------------

    async def finish(self, task: Task) -> FinishResult:
        if not uses_checkout(task):
            return FinishResult(ok=True)
        path = self.path_for(task)
        if not path.is_dir():
            raise WorkspaceError(f"{task.id} has no checkout at {path}")
        work = Git(path)
        for _ in range(SYNC_ATTEMPTS):
            if (problem := await self._commit_all(work, task)) is not None:
                return FinishResult(ok=False, message=problem)
            if (problem := await self._take_in_base(work)) is not None:
                return FinishResult(ok=False, message=problem)
            if (problem := await self._run_tests(path)) is not None:
                return FinishResult(ok=False, message=problem)
            async with self._merge_lock:
                # The base may have moved while the tests ran: then go round again.
                if not await work.ok("merge-base", "--is-ancestor", self.base, "HEAD"):
                    continue
                await self._fast_forward(task)
                return FinishResult(ok=True)
        return FinishResult(
            ok=False,
            message=f"{self.base} keeps changing under you. Call board_done again to retry.",
        )

    async def _commit_all(self, work: Git, task: Task) -> str | None:
        """Commit what the agent left uncommitted, and refuse while conflicts are unresolved."""
        unmerged = await work.out("diff", "--name-only", "--diff-filter=U")
        if unmerged:
            return _conflict_message(unmerged)
        if await work.out("status", "--porcelain"):
            await work.run("add", "-A")
            await work.run(*IDENTITY, "commit", "-m", f"{task.id}: {task.title}")
        return None

    async def _take_in_base(self, work: Git) -> str | None:
        """Merge the base branch into the task's branch, inside its own checkout."""
        if await work.ok("merge-base", "--is-ancestor", self.base, "HEAD"):
            return None
        code, text = await work.run(*IDENTITY, "merge", "--no-edit", self.base, check=False)
        if code == 0:
            return None
        unmerged = await work.out("diff", "--name-only", "--diff-filter=U")
        if unmerged:
            return _conflict_message(unmerged)
        with contextlib.suppress(WorkspaceError):
            await work.run("merge", "--abort")
        raise WorkspaceError(f"merging {self.base} failed: {text}")

    def _passing_codes(self) -> tuple[int, ...]:
        """Exit codes that pass the gate. pytest's 5 means "no tests collected", which is fine
        early in a project (a docs-only task must be mergeable before any test exists)."""
        return (0, 5) if "pytest" in self.test_cmd else (0,)

    async def _run_tests(self, cwd: Path) -> str | None:
        if not self.test_cmd:
            return None
        result = await run_shell(self.test_cmd, cwd=cwd, timeout=TEST_TIMEOUT)
        if result.timed_out is False and result.exit_code in self._passing_codes():
            return None
        tail = result.output[-OUTPUT_TAIL:]
        how = "timed out" if result.timed_out else f"failed (exit {result.exit_code})"
        return f"The tests ({self.test_cmd}) {how}:\n\n{tail}"

    async def _fast_forward(self, task: Task) -> None:
        current = await self.git.out("rev-parse", "--abbrev-ref", "HEAD")
        if current != self.base:
            raise WorkspaceError(
                f"{self.project} is on {current!r}, not {self.base!r}; can't merge {task.id}."
            )
        code, text = await self.git.run("merge", "--ff-only", branch_name(task), check=False)
        if code != 0:
            raise WorkspaceError(
                f"couldn't merge {task.id} into {self.base} (is the project folder dirty?): {text}"
            )


def _conflict_message(files: str) -> str:
    listed = "\n".join(f"- {name}" for name in files.splitlines())
    return (
        "Merging the latest changes from the base branch into your branch left conflicts in:\n"
        f"{listed}\n\nResolve them in your checkout: edit the files to the right result and "
        "remove the <<<<<<< ======= >>>>>>> markers, then `git add` them and `git commit`. "
        "Keep both sides' intent. Then call board_done again."
    )


def build_workspace(config: BoardConfig, project: Path) -> Workspace:
    """Branches and checkouts per worker, or (``worktrees = false``) everyone in the folder."""
    if not config.board.worktrees:
        return DirectWorkspace(project)
    return GitWorkspace(
        project, base_branch=config.board.base_branch, test_cmd=config.board.test_cmd
    )


async def init_repo(project: Path, base_branch: str) -> bool:
    """Make ``project`` a git repo with an empty first commit, if it isn't one. True if it did."""
    git = Git(project)
    if await git.ok("rev-parse", "--git-dir"):
        return False
    project.mkdir(parents=True, exist_ok=True)
    await git.run("init", "-b", base_branch)
    await git.run(*IDENTITY, "commit", "--allow-empty", "-m", "Initial commit")
    return True
