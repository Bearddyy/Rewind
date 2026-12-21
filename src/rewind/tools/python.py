"""Built-in python tool: a persistent, notebook-style interpreter.

The interpreter is a separate process using a separate environment from the one
running Rewind. By default that is a venv in the data directory (created on
first use, with pip, so the model can install packages into it). ``interpreter``
picks another: a version such as ``"3.12"`` (found with ``uv python find`` or
``python3.12`` on PATH) or a path to a python binary.

Rewinding the context does not reset the interpreter, the same way it does not
undo file changes; instead the removed cells are shown as one combined call.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import shutil
import signal
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import Field

from rewind.messages import AssistantMessage, Message, ToolCall, ToolMessage, text_parts
from rewind.output import clip_output
from rewind.session import MessageEntry
from rewind.tools.base import Tool, ToolContext, ToolParams, ToolResult

KERNEL_SOURCE = (Path(__file__).with_name("_kernel.py")).read_text(encoding="utf-8")
STARTUP_TIMEOUT = 60.0


class KernelDied(RuntimeError):
    pass


class Kernel:
    def __init__(self, interpreter: str, cwd: Path) -> None:
        self.interpreter = interpreter
        self.cwd = cwd
        self.version = ""
        self._proc: asyncio.subprocess.Process | None = None

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    async def start(self) -> None:
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
        self._proc = await asyncio.create_subprocess_exec(
            self.interpreter,
            "-u",
            "-c",
            KERNEL_SOURCE,
            cwd=self.cwd,
            env=env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            start_new_session=True,
            limit=64 * 1024 * 1024,
        )
        ready = await self._read(STARTUP_TIMEOUT)
        self.version = str(ready.get("ready", ""))

    async def request(self, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        proc = self._proc
        if proc is None or proc.stdin is None or not self.alive:
            raise KernelDied("kernel is not running")
        proc.stdin.write((json.dumps(payload) + "\n").encode())
        await proc.stdin.drain()
        try:
            return await self._read(timeout)
        except TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                proc.send_signal(signal.SIGINT)
            try:
                return await self._read(5.0)
            except TimeoutError:
                await self.close()
                raise KernelDied("cell did not stop after interrupt; kernel killed") from None

    async def _read(self, timeout: float) -> dict[str, Any]:
        proc = self._proc
        assert proc is not None and proc.stdout is not None
        line = await asyncio.wait_for(proc.stdout.readline(), timeout)
        if not line:
            await self.close()
            raise KernelDied("kernel process exited")
        data: dict[str, Any] = json.loads(line)
        return data

    async def close(self) -> None:
        proc, self._proc = self._proc, None
        if proc is not None and proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            await proc.wait()


async def _capture(*cmd: str) -> tuple[int, str]:
    proc = await asyncio.create_subprocess_exec(
        *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT
    )
    out, _ = await proc.communicate()
    return proc.returncode or 0, out.decode(errors="replace").strip()


async def resolve_interpreter(spec: str | None, data_dir: Path) -> str:
    spec = spec or os.environ.get("REWIND_PYTHON")
    if not spec:
        return await ensure_default_env(data_dir)
    if "/" in spec:
        path = Path(spec).expanduser()
        if not os.access(path, os.X_OK):
            raise FileNotFoundError(f"{spec} is not an executable")
        return str(path)
    if re.fullmatch(r"\d+(\.\d+)*", spec):
        if shutil.which("uv"):
            code, out = await _capture("uv", "python", "find", spec)
            if code == 0 and out:
                return out.splitlines()[-1]
        spec = f"python{spec}"
    found = shutil.which(spec)
    if found is None:
        raise FileNotFoundError(f"no interpreter found for {spec!r}")
    return found


async def ensure_default_env(data_dir: Path) -> str:
    env_dir = data_dir / "python-env"
    python = env_dir / "bin" / "python"
    if python.exists():
        return str(python)
    env_dir.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which("uv"):
        code, out = await _capture("uv", "venv", "--seed", "--quiet", str(env_dir))
    else:
        base = Path(sys.base_prefix) / "bin" / "python3"
        code, out = await _capture(str(base), "-m", "venv", str(env_dir))
    if code != 0 or not python.exists():
        raise RuntimeError(f"could not create the python environment at {env_dir}: {out}")
    return str(python)


class PythonParams(ToolParams):
    code: str = Field(
        default="",
        description="Python to run. Variables, imports and functions persist between calls. "
        "The value of a final expression is shown, like a notebook cell.",
    )
    fresh: bool = Field(
        default=False, description="Discard all state and start a new interpreter first."
    )
    interpreter: str | None = Field(
        default=None,
        description="Python version (e.g. '3.12') or path to a python binary. Changing it "
        "starts a new interpreter.",
    )
    timeout: float = Field(default=120, gt=0, le=3600, description="Seconds before interrupt.")


class Python(Tool[PythonParams]):
    name = "python"
    listed_on_rewind = False
    description = (
        "Run Python in a persistent interpreter, like a notebook cell. It has its own "
        "environment, separate from the harness. Install packages with "
        "subprocess.run([sys.executable, '-m', 'pip', 'install', NAME])."
    )

    def __init__(self) -> None:
        self._kernel: Kernel | None = None

    async def run(self, args: PythonParams, ctx: ToolContext) -> ToolResult:
        notes: list[str] = []
        try:
            interpreter = (
                await resolve_interpreter(args.interpreter, ctx.home)
                if args.interpreter or self._kernel is None
                else self._kernel.interpreter
            )
        except (FileNotFoundError, RuntimeError) as exc:
            return ToolResult.error(str(exc))
        kernel = self._kernel
        if kernel is not None and (args.fresh or kernel.interpreter != interpreter):
            await kernel.close()
            kernel = None
            notes.append("[started a fresh interpreter; previous state discarded]")
        if kernel is not None and not kernel.alive:
            kernel = None
            notes.append("[the previous interpreter had exited; its state is gone]")
        if kernel is None:
            kernel = Kernel(interpreter, ctx.cwd)
            self._kernel = kernel
            try:
                await kernel.start()
            except (KernelDied, TimeoutError, OSError) as exc:
                self._kernel = None
                return ToolResult.error(f"could not start {interpreter}: {exc}")
        if not args.code.strip():
            notes.append(f"[Python {kernel.version} ready]")
            return ToolResult.text("\n".join(notes))
        try:
            reply = await kernel.request({"op": "exec", "code": args.code}, args.timeout)
        except KernelDied as exc:
            self._kernel = None
            return ToolResult.error("\n".join([*notes, f"[{exc}; interpreter state is lost]"]))
        parts = [*notes]
        if reply.get("output"):
            parts.append(str(reply["output"]).rstrip("\n"))
        if reply.get("value") is not None:
            parts.append(f"Out: {reply['value']}")
        error = reply.get("error")
        if error:
            parts.append(str(error).rstrip("\n"))
        text = "\n".join(parts) or "[no output]"
        text = clip_output(
            text, save_to=ctx.data_dir / "outputs" / f"{ctx.call.id}.log", ref=ctx.result_id
        )
        return ToolResult.text(text, is_error=bool(error))

    async def rewind_replacement(self, removed: Sequence[MessageEntry]) -> list[Message]:
        """One python call holding the code of every removed cell that ran.

        Rewinding does not reset the interpreter, so the context keeps a single
        call that accounts for its state. Cells that raised are left out; a
        ``fresh`` call starts the combined code over.
        """
        failed = {
            e.message.tool_call_id
            for e in removed
            if isinstance(e.message, ToolMessage) and e.message.is_error
        }
        cells: list[str] = []
        fresh = False
        interpreter: str | None = None
        for call, args in self.calls_in(removed):
            if args.interpreter:
                interpreter = args.interpreter
            if args.fresh:
                cells, fresh = [], True
            if call.id not in failed and args.code.strip():
                cells.append(args.code.strip("\n"))
        if not cells and not fresh:
            return []
        params = PythonParams(code="\n\n".join(cells), fresh=fresh, interpreter=interpreter)
        call = ToolCall.make(self.name, params)
        count = len(cells)
        result = f"[{count} cell{'s' * (count != 1)} combined by rewind; output removed]"
        return [
            AssistantMessage(tool_calls=(call,)),
            ToolMessage(tool_call_id=call.id, name=self.name, content=text_parts(result)),
        ]

    async def aclose(self) -> None:
        if self._kernel is not None:
            await self._kernel.close()
            self._kernel = None
