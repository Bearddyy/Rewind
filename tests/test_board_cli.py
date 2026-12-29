from __future__ import annotations

import asyncio
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

from board_helpers import Script, finish
from helpers import call, says

from rewind.board.cli import build_parser, run_board
from rewind.board.runtime import RewindRuntime
from rewind.board.store import Store


def git(cwd: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout.strip()


def project(tmp_path: Path) -> Path:
    path = tmp_path / "proj"
    path.mkdir()
    git(path, "init", "-b", "main")
    (path / "README.md").write_text("x\n")
    git(path, "add", "-A")
    git(path, "commit", "-m", "first")
    return path


def launch(
    path: Path,
    *argv: str,
    script: Script | None = None,
    inputs: list[str] | None = None,
    then: Callable[[], str] | None = None,
) -> tuple[int, str]:
    lines: list[str] = []
    args = build_parser().parse_args(["--cwd", str(path), "--model", "test", *argv])
    runtime = RewindRuntime(
        path / ".rewind" / "home", provider_factory=(script or Script()).factory
    )
    queue = list(inputs or [])

    def read(_: str) -> str:
        if not queue:
            if then is not None:
                return then()
            raise EOFError
        return queue.pop(0)

    code = asyncio.run(
        asyncio.wait_for(run_board(args, out=lines.append, runtime=runtime, read=read), 60)
    )
    return code, "\n".join(lines)


def test_a_brief_runs_quietly_to_merged_work(tmp_path: Path) -> None:
    path = project(tmp_path)
    script = Script(
        orchestrator=[
            says(call("board_create", title="Add greeting", description="Write greet.py.")),
            *finish("planned"),
        ],
        thinker=[says(call("board_queue", id="T-0002")), *finish("queued")],
        worker=[says(call("write", path="greet.py", content="print('hi')\n")), *finish("done")],
    )
    code, output = launch(path, "--seats", "1", "Build a greeter", script=script)
    assert code == 0, output
    assert (path / "greet.py").exists()
    assert "board/add-greeting" not in git(path, "branch")  # merged and tidied away
    assert "T-0002 (worker)  Add greeting" in output
    assert "3 complete" in output


def test_a_question_for_the_human_stops_the_run_with_a_distinct_code(tmp_path: Path) -> None:
    path = project(tmp_path)
    script = Script(
        orchestrator=[
            says(call("board_create", title="Pick a store", description="d", queue=True)),
            says(call("board_ask_human", id="T-0002", question="SQLite or Postgres?")),
            *finish("asked"),
        ],
    )
    code, output = launch(path, "Build it", script=script)
    assert code == 2
    assert "SQLite or Postgres?" in output and "rewind board answer 1" in output

    code, output = launch(path, "answer", "1", "SQLite")
    assert code == 0 and "Answered 1" in output
    code, output = launch(path, "status")
    assert "queued" in output and "SQLite" not in output.split("\n")[0]
    assert "SQLite" in Store(path / ".rewind" / "board.sqlite").get("T-0002").notes


def test_a_folder_that_is_not_a_repo_is_explained_or_initialised(tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()
    code, output = launch(plain, "Build it")
    assert code == 1 and "--init-git" in output

    script = Script(orchestrator=[*finish("nothing to plan")])
    code, output = launch(plain, "--init-git", "Build it", script=script)
    assert code == 0 and "made" in output
    assert git(plain, "rev-parse", "--abbrev-ref", "HEAD") == "main"


def test_chat_mode_talks_to_the_orchestrator_while_the_board_runs(tmp_path: Path) -> None:
    path = project(tmp_path)
    script = Script(
        orchestrator=[
            says(call("board_create", title="Add greeting", description="d", queue=True)),
            says(text="I've put one task on the board."),
        ],
        worker=[says(call("write", path="g.py", content="x\n")), *finish("done")],
    )
    (path / ".rewind").mkdir(exist_ok=True)
    (path / ".rewind" / "board.toml").write_text("[board]\npoll = 0.05\n")

    def wait_for_the_work() -> str:
        for _ in range(400):
            if (path / "g.py").exists():
                return "/quit"
            time.sleep(0.05)
        return "/quit"

    code, output = launch(
        path,
        "--seats",
        "1",
        inputs=["build a greeter", "/board"],
        script=script,
        then=wait_for_the_work,
    )
    assert code == 0, output
    assert "I've put one task on the board." in output
    assert "T-0001" in output
    assert (path / "g.py").exists()
