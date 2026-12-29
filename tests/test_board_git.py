from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path
from typing import cast

import pytest
from board_helpers import Script, board, finish
from helpers import call, says

from rewind.board.gitops import GitWorkspace, WorkspaceError, branch_name, slug
from rewind.board.models import Actor
from rewind.board.store import Store

HUMAN = Actor(role="human")


def git(cwd: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    path = tmp_path / "proj"
    path.mkdir()
    git(path, "init", "-b", "main")
    (path / "README.md").write_text("hello\n")
    (path / "app.py").write_text("print('one')\nprint('two')\n")
    git(path, "add", "-A")
    git(path, "commit", "-m", "first")
    return path


def task(store: Store, title: str = "Do it") -> object:
    return store.create(HUMAN, title=title, status="queued")


def commit(work: Path, name: str, text: str, message: str = "change") -> None:
    (work / name).write_text(text)
    git(work, "add", "-A")
    git(work, "commit", "-m", message)


def go(coro: object) -> object:
    return asyncio.run(coro)  # type: ignore[arg-type]


def claimed(store: Store) -> object:
    return store.claim_next("seat-1", ["worker"])


def test_prepare_makes_a_branch_and_reuses_it(repo: Path) -> None:
    store = Store(":memory:")
    ws = GitWorkspace(repo)
    task(store)
    t = claimed(store)

    async def scenario() -> tuple[Path, Path]:
        await ws.start(store)
        first = await ws.prepare(t)  # type: ignore[arg-type]
        (first / "note.txt").write_text("work in progress")
        second = await ws.prepare(t)  # type: ignore[arg-type]
        return first, second

    first, second = go(scenario())  # type: ignore[misc]
    assert first == second == repo / ".rewind" / "worktrees" / "T-0001"
    assert (cast(Path, second) / "note.txt").exists()
    assert git(repo, "branch", "--list", "board/do-it")
    assert ".rewind/" in (repo / ".git" / "info" / "exclude").read_text()
    assert git(repo, "status", "--porcelain") == ""  # the worktrees don't dirty the project


def test_a_leftover_branch_does_not_break_preparing(repo: Path) -> None:
    """The first board looped forever on 'a branch named ... already exists'."""
    store = Store(":memory:")
    ws = GitWorkspace(repo)
    task(store)
    t = claimed(store)
    git(repo, "branch", "board/do-it")
    git(repo, "worktree", "prune")

    async def scenario() -> Path:
        await ws.start(store)
        return await ws.prepare(t)  # type: ignore[arg-type]

    work = go(scenario())
    assert (cast(Path, work) / "README.md").exists()


def test_leftover_work_on_the_branch_is_picked_up_again(repo: Path) -> None:
    store = Store(":memory:")
    ws = GitWorkspace(repo)
    task(store)
    go(ws.start(store))
    t = claimed(store)

    async def first_run() -> None:
        work = await ws.prepare(t)  # type: ignore[arg-type]
        commit(work, "half.py", "x = 1\n")

    go(first_run())
    # The checkout is lost (a crash, a deleted folder), the branch remains.
    git(repo, "worktree", "remove", "--force", str(repo / ".rewind" / "worktrees" / "T-0001"))

    async def second_run() -> Path:
        return await ws.prepare(store.get("T-0001"))

    work = go(second_run())
    assert (cast(Path, work) / "half.py").read_text() == "x = 1\n"


def test_finishing_merges_into_main_and_cleans_up(repo: Path) -> None:
    store = Store(":memory:")
    ws = GitWorkspace(repo)
    task(store)
    t = claimed(store)

    async def scenario() -> bool:
        work = await ws.prepare(t)  # type: ignore[arg-type]
        (work / "feature.py").write_text("def f(): ...\n")  # left uncommitted on purpose
        result = await ws.finish(t)  # type: ignore[arg-type]
        done = store.complete(Actor(role="worker"), "T-0001", "ok")
        await ws.release(done)
        return result.ok

    assert go(scenario())
    assert (repo / "feature.py").exists()
    assert "T-0001: Do it" in git(repo, "log", "--format=%s")
    assert not (repo / ".rewind" / "worktrees" / "T-0001").exists()
    assert git(repo, "branch", "--list", "board/do-it") == ""


def test_conflicts_are_the_workers_to_resolve(repo: Path) -> None:
    store = Store(":memory:")
    ws = GitWorkspace(repo)
    task(store, "A")
    task(store, "B")
    a, b = claimed(store), store.claim_next("seat-2", ["worker"])

    async def scenario() -> tuple[bool, str, bool]:
        work_a, work_b = await ws.prepare(a), await ws.prepare(b)  # type: ignore[arg-type]
        commit(work_a, "app.py", "print('A')\nprint('two')\n")
        commit(work_b, "app.py", "print('B')\nprint('two')\n")
        assert (await ws.finish(a)).ok  # type: ignore[arg-type]
        blocked = await ws.finish(b)  # type: ignore[arg-type]
        # Still unresolved: asking again says so, it doesn't commit the markers.
        again = await ws.finish(b)  # type: ignore[arg-type]
        assert not again.ok
        (work_b / "app.py").write_text("print('A')\nprint('B')\n")
        git(work_b, "add", "app.py")
        git(work_b, "commit", "--no-edit")
        resolved = await ws.finish(b)  # type: ignore[arg-type]
        return blocked.ok, blocked.message, resolved.ok

    ok, message, resolved = go(scenario())  # type: ignore[misc]
    assert not ok and "app.py" in message and "board_done" in message
    assert resolved
    assert (repo / "app.py").read_text() == "print('A')\nprint('B')\n"
    assert "<<<<<<<" not in (repo / "app.py").read_text()


def test_work_that_touches_different_files_merges_without_fuss(repo: Path) -> None:
    store = Store(":memory:")
    ws = GitWorkspace(repo)
    task(store, "A")
    task(store, "B")
    a, b = claimed(store), store.claim_next("seat-2", ["worker"])

    async def scenario() -> None:
        work_a, work_b = await ws.prepare(a), await ws.prepare(b)  # type: ignore[arg-type]
        commit(work_a, "a.py", "a\n")
        commit(work_b, "b.py", "b\n")
        assert (await ws.finish(a)).ok  # type: ignore[arg-type]
        assert (await ws.finish(b)).ok  # type: ignore[arg-type]

    go(scenario())
    assert (repo / "a.py").exists() and (repo / "b.py").exists()


def test_failing_tests_stop_the_merge_and_say_why(repo: Path) -> None:
    store = Store(":memory:")
    ws = GitWorkspace(repo, test_cmd="test -f ok.txt || { echo 'ok.txt is missing'; exit 3; }")
    task(store)
    t = claimed(store)

    async def scenario() -> tuple[str, bool]:
        work = await ws.prepare(t)  # type: ignore[arg-type]
        commit(work, "feature.py", "x\n")
        failed = await ws.finish(t)  # type: ignore[arg-type]
        assert not failed.ok
        commit(work, "ok.txt", "yes\n")
        return failed.message, (await ws.finish(t)).ok  # type: ignore[arg-type]

    message, ok = go(scenario())  # type: ignore[misc]
    assert "exit 3" in message and "ok.txt is missing" in message
    assert ok and (repo / "feature.py").exists()


def test_a_project_with_no_tests_yet_can_still_merge_a_docs_task(repo: Path) -> None:
    """pytest exits 5 when nothing is collected; that mustn't block the first task."""
    store = Store(":memory:")
    ws = GitWorkspace(repo, test_cmd="echo 'no tests ran in 0.00s'; exit 5 # pytest")
    task(store)
    t = claimed(store)

    async def scenario() -> bool:
        work = await ws.prepare(t)  # type: ignore[arg-type]
        commit(work, "AGENTS.md", "notes\n")
        return (await ws.finish(t)).ok  # type: ignore[arg-type]

    assert go(scenario())
    other = GitWorkspace(repo, test_cmd="exit 5")
    assert other._passing_codes() == (0,)  # pyright: ignore[reportPrivateUsage]


def test_a_project_that_isnt_ready_says_what_to_do(tmp_path: Path, repo: Path) -> None:
    bare = tmp_path / "plain"
    bare.mkdir()
    with pytest.raises(WorkspaceError, match="not a git repository"):
        go(GitWorkspace(bare).check())
    git(repo, "checkout", "-b", "dev")
    with pytest.raises(WorkspaceError, match="Check out main"):
        go(GitWorkspace(repo).check())


def test_start_removes_checkouts_of_finished_tasks(repo: Path) -> None:
    store = Store(":memory:")
    ws = GitWorkspace(repo)
    task(store)
    t = claimed(store)
    go(ws.prepare(t))  # type: ignore[arg-type]
    store.close(HUMAN, "T-0001", "not wanted")
    go(ws.start(store))
    assert not (repo / ".rewind" / "worktrees" / "T-0001").exists()
    assert git(repo, "branch", "--list", branch_name(store.get("T-0001")))  # work is kept
    assert branch_name(store.get("T-0001")) == "board/do-it"


def test_a_worker_through_the_whole_scheduler(repo: Path) -> None:
    script = Script(
        worker=[
            says(call("write", path="greet.py", content="print('hi')\n")),
            *finish("added greet.py"),
        ],
    )
    scheduler, store = board(repo, script, config={"board": {"test_cmd": "python greet.py"}})
    scheduler.workspace = GitWorkspace(repo, test_cmd="python greet.py")
    store.create(HUMAN, title="Add greeting", status="queued")
    result = asyncio.run(asyncio.wait_for(scheduler.run(), 30))
    assert result.counts == {"complete": 1}
    assert (repo / "greet.py").read_text() == "print('hi')\n"
    assert git(repo, "branch", "--list", "board/*") == ""
    assert git(repo, "status", "--porcelain") == ""


def test_a_task_that_fails_to_merge_is_sent_back_and_then_escalated(repo: Path) -> None:
    broken = says(call("write", path="x.py", content="x\n"))
    script = Script(
        worker=[broken, *finish(), *finish(), *finish()],  # keeps saying done, tests keep failing
        orchestrator=[says(call("board_close", id="T-0001", reason="tests can't pass")), *finish()],
    )
    scheduler, store = board(repo, script, config={"board": {"finish_rounds": 2}})
    scheduler.workspace = GitWorkspace(repo, test_cmd="exit 1")
    store.create(HUMAN, title="Doomed", status="queued")
    asyncio.run(asyncio.wait_for(scheduler.run(), 30))
    (helper,) = store.list(kind="escalation")
    assert "Couldn't finish" in helper.description
    assert store.get("T-0001").status == "closed"


def test_branches_are_named_for_the_work() -> None:
    assert slug("Add the CLI's --verbose flag") == "add-the-cli-s-verbose-flag"
    assert slug("   ") == "task"
    assert len(slug("word " * 40)) <= 48 and not slug("word " * 40).endswith("-")


def test_a_branch_keeps_its_name_when_the_task_is_reworded(repo: Path) -> None:
    store = Store(":memory:")
    ws = GitWorkspace(repo)
    store.create(HUMAN, title="Add greeting", status="queued")
    go(ws.start(store))
    first = claimed(store)
    go(ws.prepare(first))  # type: ignore[arg-type]
    assert store.get("T-0001").branch == "board/add-greeting"
    store.update(HUMAN, "T-0001", title="Add a friendly greeting")
    go(ws.prepare(store.get("T-0001")))
    assert git(repo, "branch", "--format=%(refname:short)", "--list", "board/*") == (
        "board/add-greeting"
    )


def test_the_id_is_added_only_when_a_name_clashes(repo: Path) -> None:
    store = Store(":memory:")
    ws = GitWorkspace(repo)
    store.create(HUMAN, title="Fix the parser", status="queued")
    store.create(HUMAN, title="Fix the parser", status="queued")
    store.create(HUMAN, title="Fix the lexer", status="queued")
    git(repo, "branch", "board/fix-the-lexer")  # someone else's branch of that name
    go(ws.start(store))
    tasks = [store.claim_next(f"seat-{i}", ["worker"]) for i in range(3)]
    for t in tasks:
        go(ws.prepare(t))  # type: ignore[arg-type]
    assert [store.get(f"T-000{i}").branch for i in (1, 2, 3)] == [
        "board/fix-the-parser",
        "board/fix-the-parser-t0002",
        "board/fix-the-lexer-t0003",
    ]


def test_a_task_marked_complete_by_hand_keeps_work_that_never_merged(repo: Path) -> None:
    """The first real run lost a worker's commits: the orchestrator force-completed its task."""
    store = Store(":memory:")
    ws = GitWorkspace(repo)
    task(store)
    go(ws.start(store))
    t = claimed(store)

    async def scenario() -> None:
        work = await ws.prepare(t)  # type: ignore[arg-type]
        commit(work, "tests.py", "def test_x(): ...\n")
        done = store.force(HUMAN, "T-0001", "complete", why="by hand")
        await ws.release(done)

    go(scenario())
    assert not (repo / ".rewind" / "worktrees" / "T-0001").exists()
    assert git(repo, "branch", "--list", "board/do-it")  # the commits are still reachable
    assert "tests.py" in git(repo, "ls-tree", "--name-only", "board/do-it")


def fresh_repo(tmp_path: Path, branch: str = "main") -> Path:
    path = tmp_path / "newproj"
    path.mkdir()
    git(path, "init", "-b", branch)
    return path


def test_a_repo_with_no_commits_gets_its_first_commit(tmp_path: Path) -> None:
    path = fresh_repo(tmp_path)
    (path / "main.py").write_text("print(1)\n")
    (path / "notes.txt").write_text("x\n")
    (path / ".gitignore").write_text("*.log\n")
    (path / "debug.log").write_text("noise\n")

    asyncio.run(GitWorkspace(path).check())

    assert git(path, "log", "--format=%s") == "Initial commit"
    assert set(git(path, "ls-files").split()) == {".gitignore", "main.py", "notes.txt"}
    assert "debug.log" not in git(path, "ls-files")  # ignored files are not swept in
    assert ".rewind/" in (path / ".git" / "info" / "exclude").read_text()


def test_first_commit_moves_an_unborn_master_to_the_base_branch(tmp_path: Path) -> None:
    path = fresh_repo(tmp_path, branch="master")
    (path / "a.txt").write_text("a\n")

    asyncio.run(GitWorkspace(path, base_branch="main").check())

    assert git(path, "rev-parse", "--abbrev-ref", "HEAD") == "main"
    assert git(path, "ls-files") == "a.txt"


def test_first_commit_in_an_empty_folder_is_empty(tmp_path: Path) -> None:
    path = fresh_repo(tmp_path)

    asyncio.run(GitWorkspace(path).check())

    assert git(path, "log", "--format=%s") == "Initial commit"
    assert git(path, "ls-files") == ""


def test_first_commit_leaves_the_boards_own_folder_out(tmp_path: Path) -> None:
    path = fresh_repo(tmp_path)
    (path / "a.txt").write_text("a\n")
    (path / ".rewind").mkdir()
    (path / ".rewind" / "board.sqlite").write_text("db")

    asyncio.run(GitWorkspace(path).check())

    assert git(path, "ls-files") == "a.txt"


def test_first_commit_refuses_a_huge_untracked_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("rewind.board.gitops.FIRST_COMMIT_MAX_FILES", 2)
    path = fresh_repo(tmp_path)
    for n in range(3):
        (path / f"f{n}.txt").write_text("x")

    with pytest.raises(WorkspaceError, match="won't commit them all"):
        asyncio.run(GitWorkspace(path).check())
    assert git(path, "status", "--porcelain").count("??") == 3  # nothing was added


def test_a_board_on_a_new_repo_runs_workers_in_their_own_branches(tmp_path: Path) -> None:
    path = fresh_repo(tmp_path)
    (path / "app.py").write_text("print('one')\n")
    script = Script(
        worker=[says(call("write", path="new.py", content="x = 1\n")), *finish("did it")]
    )
    scheduler, store = board(path, script, config={"board": {"worktrees": True}})
    scheduler.workspace = GitWorkspace(path, worktrees=tmp_path / "wt")
    task = store.create(HUMAN, title="Add new", role="worker", status="queued")

    result = asyncio.run(asyncio.wait_for(scheduler.run(), 30))

    assert result.counts == {"complete": 1}, store.get(task.id).error
    assert "new.py" in git(path, "ls-files")
    store.dispose()
