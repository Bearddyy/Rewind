"""Running shell commands with timeouts that also stop child processes."""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ShellResult:
    output: str
    exit_code: int | None
    timed_out: bool


async def run_shell(command: str, *, cwd: Path, timeout: float = 120.0) -> ShellResult:
    """Run ``command`` with bash, stdout and stderr interleaved.

    The command gets its own process group so a timeout kills everything it
    started. Output read so far is kept on timeout.
    """
    proc = await asyncio.create_subprocess_exec(
        "bash",
        "-c",
        command,
        cwd=cwd,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        start_new_session=True,
    )
    stdout = proc.stdout
    assert stdout is not None
    chunks: list[bytes] = []

    async def pump() -> None:
        while chunk := await stdout.read(65536):
            chunks.append(chunk)

    reader = asyncio.create_task(pump())
    timed_out = False
    try:
        await asyncio.wait_for(proc.wait(), timeout)
    except TimeoutError:
        timed_out = True
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        await proc.wait()
    except asyncio.CancelledError:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        raise
    # A backgrounded child can hold the pipe open; don't wait on it forever.
    try:
        await asyncio.wait_for(reader, 1.0)
    except TimeoutError:
        reader.cancel()
    output = b"".join(chunks).decode("utf-8", errors="replace")
    return ShellResult(output=output, exit_code=proc.returncode, timed_out=timed_out)
