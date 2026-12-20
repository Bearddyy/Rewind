"""Eval framework: tasks, conditions, workspaces, metrics."""

from __future__ import annotations

import ast
import asyncio
import difflib
import io
import json
import subprocess
import tarfile
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from rewind import prompts
from rewind.config import ModelProfile
from rewind.engine import Engine, EngineConfig
from rewind.messages import AssistantMessage, ToolMessage, estimate_tokens
from rewind.session import MessageEntry, Session
from rewind.tools import ToolSet


@dataclass(frozen=True)
class Check:
    ok: bool
    detail: str = ""


@dataclass(frozen=True)
class Workspace:
    root: Path
    originals: dict[str, str]

    def read(self, rel: str) -> str:
        return (self.root / rel).read_text(encoding="utf-8")

    def changed_lines(self, rel: str) -> int:
        before = self.originals.get(rel, "").splitlines()
        after = self.read(rel).splitlines() if (self.root / rel).exists() else []
        return sum(
            1
            for line in difflib.unified_diff(before, after, lineterm="", n=0)
            if line[:1] in "+-" and not line.startswith(("+++", "---"))
        )


Mutation = Callable[[Workspace], None]
Checker = Callable[[Workspace], Check]


@dataclass(frozen=True)
class Task:
    name: str
    turns: Sequence[str]
    """User messages, in order."""
    check: Checker
    files: Sequence[str]
    """Files the task is about (for collateral-change metrics)."""
    expected_changed_lines: int
    """Lines a minimal correct solution changes (added + removed)."""
    between_turns: Sequence[Mutation] = ()
    """Changes made to the workspace after turn i (simulates someone else editing)."""


@dataclass(frozen=True)
class Condition:
    name: str
    tools: Sequence[str]
    system_prompt: str
    collapse: bool
    trim_hints: bool
    reflect: bool
    """Ask after each turn whether to rewind it (waited for, so it shows in the results)."""


CONDITIONS = {
    "plain": Condition(
        "plain",
        ("bash", "read", "edit", "write"),
        prompts.PLAIN,
        collapse=False,
        trim_hints=False,
        reflect=False,
    ),
    "rewind": Condition(
        "rewind",
        ("bash", "read", "edit", "write", "rewind"),
        prompts.MAIN,
        collapse=True,
        trim_hints=True,
        reflect=True,
    ),
}


@dataclass
class Result:
    task: str
    condition: str
    rep: int
    model: str
    ok: bool = False
    detail: str = ""
    error: str | None = None
    seconds: float = 0.0
    model_calls: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    edit_failures: int = 0
    full_rewrites: int = 0
    """write calls on files that already existed."""
    rewinds: int = 0
    auto_collapses: int = 0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    final_context_tokens: int = 0
    collateral_lines: int = 0
    """Changed lines beyond what a minimal solution needs."""
    extra: dict[str, Any] = field(default_factory=dict[str, Any])


def make_workspace(repo: Path, paths: Sequence[str]) -> Workspace:
    data = subprocess.run(
        ["git", "-C", str(repo), "archive", "HEAD", "--", *paths],
        check=True,
        capture_output=True,
    ).stdout
    root = Path(tempfile.mkdtemp(prefix="rewind-eval-"))
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        tar.extractall(root, filter="data")
    originals = {
        str(p.relative_to(root)): p.read_text(encoding="utf-8")
        for p in root.rglob("*")
        if p.is_file()
    }
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    return Workspace(root, originals)


def function_from(source: str, name: str, preamble: str = "") -> Callable[..., Any]:
    """Compile one top-level function out of a module's source, without importing it."""
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            namespace: dict[str, Any] = {}
            segment = ast.get_source_segment(source, node) or ""
            code = preamble + "\n" + segment
            exec(compile(code, f"<{name}>", "exec"), namespace)
            fn: Callable[..., Any] = namespace[name]
            return fn
    raise LookupError(f"function {name} not found")


def measure(result: Result, session: Session) -> None:
    """Fill in metrics from the full log (including entries later cut from the view)."""
    seen_paths: set[str] = set()
    for entry in session.entries:
        if not isinstance(entry, MessageEntry):
            result.auto_collapses += entry.reason in ("edit-episode", "failed-call")
            result.rewinds += entry.reason.startswith("rewind") or entry.reason == "trim"
            continue
        if "synthetic" in entry.tags:
            continue
        message = entry.message
        if isinstance(message, AssistantMessage):
            result.model_calls += 1
            result.tool_calls += len(message.tool_calls)
            for call in message.tool_calls:
                try:
                    args: object = json.loads(call.arguments)
                    path = ""
                    if isinstance(args, dict):
                        path = str(args.get("path", ""))  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
                except json.JSONDecodeError:
                    path = ""
                if call.name == "write" and path in seen_paths:
                    result.full_rewrites += 1
                if call.name in ("read", "edit") and path:
                    seen_paths.add(path)
            if entry.usage is not None:
                result.prompt_tokens += entry.usage.prompt_tokens or 0
                result.cached_tokens += entry.usage.cached_tokens or 0
                result.completion_tokens += entry.usage.completion_tokens or 0
        elif isinstance(message, ToolMessage) and message.is_error:
            result.tool_errors += 1
            result.edit_failures += message.name == "edit"
    result.final_context_tokens = sum(estimate_tokens(e.message) for e in session.view)


async def run_one(
    task: Task,
    condition: Condition,
    profile: ModelProfile,
    repo: Path,
    workspace_paths: Sequence[str],
    rep: int,
    log_dir: Path,
    max_steps: int = 40,
) -> Result:
    workspace = make_workspace(repo, workspace_paths)
    result = Result(task.name, condition.name, rep, profile.model)
    log = log_dir / f"{task.name}.{condition.name}.{rep}.jsonl"
    log.unlink(missing_ok=True)
    engine = Engine(
        EngineConfig(
            model=profile,
            cwd=workspace.root,
            home=log_dir / "home",
            system_prompt=condition.system_prompt,
            max_steps=max_steps,
            collapse_failed_calls=condition.collapse,
            collapse_edit_episodes=condition.collapse,
            trim_hints=condition.trim_hints,
            reflect=condition.reflect,
        ),
        session=Session(log),
        tools=ToolSet.from_registry(condition.tools),
    )
    started = time.monotonic()
    try:
        for index, turn in enumerate(task.turns):
            await engine.run(turn)
            await engine.settle()
            if index < len(task.between_turns):
                task.between_turns[index](workspace)
        check = task.check(workspace)
        result.ok, result.detail = check.ok, check.detail
    except Exception as exc:
        result.error = f"{type(exc).__name__}: {exc}"
    finally:
        result.seconds = round(time.monotonic() - started, 1)
        await engine.aclose()
    measure(result, engine.session)
    changed = sum(workspace.changed_lines(f) for f in task.files)
    result.collateral_lines = max(0, changed - task.expected_changed_lines)
    result.extra["workspace"] = str(workspace.root)
    return result


def summarise(results: Sequence[Result]) -> str:
    rows: list[str] = []
    header = (
        f"{'condition':<8} {'runs':>4} {'ok':>4} {'calls':>6} {'tool err':>8} {'edit fail':>9} "
        f"{'rewrites':>8} {'collat':>6} {'prompt tok':>10} {'cached':>7} {'ctx tok':>7} {'sec':>6}"
    )
    rows.append(header)
    for condition in sorted({r.condition for r in results}):
        rs = [r for r in results if r.condition == condition]
        n = len(rs)

        def mean(attr: str, rs: list[Result] = rs, n: int = n) -> float:
            return sum(float(getattr(r, attr)) for r in rs) / n

        rows.append(
            f"{condition:<8} {n:>4} {sum(r.ok for r in rs):>4} {mean('model_calls'):>6.1f} "
            f"{mean('tool_errors'):>8.1f} {mean('edit_failures'):>9.1f} "
            f"{mean('full_rewrites'):>8.1f} {mean('collateral_lines'):>6.1f} "
            f"{mean('prompt_tokens'):>10.0f} {mean('cached_tokens'):>7.0f} "
            f"{mean('final_context_tokens'):>7.0f} {mean('seconds'):>6.1f}"
        )
    rows.append("")
    rows.append("per task (ok / model calls):")
    tasks = sorted({r.task for r in results})
    conditions = sorted({r.condition for r in results})
    rows.append(f"{'task':<24}" + "".join(f"{c:>16}" for c in conditions))
    for task in tasks:
        cells: list[str] = []
        for condition in conditions:
            rs = [r for r in results if r.task == task and r.condition == condition]
            ok = sum(r.ok for r in rs)
            calls = sum(r.model_calls for r in rs) / max(len(rs), 1)
            cells.append(f"{ok}/{len(rs)} {calls:>5.1f}".rjust(16))
        rows.append(f"{task:<24}" + "".join(cells))
    return "\n".join(rows)


def result_json(result: Result) -> str:
    return json.dumps(asdict(result))


def run_all(
    tasks: Sequence[Task],
    conditions: Sequence[Condition],
    profile: ModelProfile,
    repo: Path,
    workspace_paths: Sequence[str],
    reps: int,
    out: Path,
    jobs: int = 1,
) -> list[Result]:
    log_dir = out.with_suffix("")
    log_dir.mkdir(parents=True, exist_ok=True)
    plan = [(t, c, r) for r in range(reps) for t in tasks for c in conditions]
    results: list[Result] = []

    async def worker(queue: asyncio.Queue[tuple[Task, Condition, int]]) -> None:
        while not queue.empty():
            task, condition, rep = queue.get_nowait()
            result = await run_one(task, condition, profile, repo, workspace_paths, rep, log_dir)
            results.append(result)
            with out.open("a", encoding="utf-8") as fh:
                fh.write(result_json(result) + "\n")
            mark = "PASS" if result.ok else "FAIL"
            print(
                f"[{len(results)}/{len(plan)}] {mark} {task.name} {condition.name} #{rep} "
                f"calls={result.model_calls} errs={result.tool_errors} {result.seconds}s "
                f"{result.error or result.detail}",
                flush=True,
            )

    async def main() -> None:
        queue: asyncio.Queue[tuple[Task, Condition, int]] = asyncio.Queue()
        for item in plan:
            queue.put_nowait(item)
        await asyncio.gather(*(worker(queue) for _ in range(jobs)))

    asyncio.run(main())
    return results
