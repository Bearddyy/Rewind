"""Run evals: python -m evals.run --repo ~/repos/website [--conditions plain,rewind]."""

from __future__ import annotations

import argparse
import asyncio
import datetime
import json
from dataclasses import replace
from pathlib import Path

from evals import website
from evals.core import CONDITIONS, Result, run_all, summarise
from rewind import copilot
from rewind.config import Settings


def main() -> None:
    parser = argparse.ArgumentParser(description="Rewind. evals")
    parser.add_argument("--repo", type=Path, default=Path.home() / "repos" / "website")
    parser.add_argument("--conditions", default="plain,rewind")
    parser.add_argument("--tasks", default="all", help="comma-separated task names")
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--jobs", type=int, default=1, help="runs in parallel")
    parser.add_argument("--model", help="model id (default $REWIND_MODEL)")
    parser.add_argument("--out", type=Path, help="results .jsonl (default evals/results/...)")
    parser.add_argument("--summary", type=Path, help="only summarise an existing results file")
    args = parser.parse_args()

    if args.summary:
        lines = args.summary.read_text().splitlines()
        print(summarise([Result(**json.loads(line)) for line in lines if line.strip()]))
        return

    settings = Settings.from_env()
    profile = settings.main
    if args.model:
        profile = replace(profile, model=args.model)
    _, profile = asyncio.run(copilot.with_default(settings, profile))
    profile = copilot.resolve(profile, settings.data_dir, None)
    tasks = website.TASKS
    if args.tasks != "all":
        wanted = set(args.tasks.split(","))
        tasks = [t for t in tasks if t.name in wanted]
    conditions = [CONDITIONS[c] for c in args.conditions.split(",")]
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = args.out or Path(__file__).parent / "results" / f"{stamp}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"model {profile.model}; {len(tasks)} tasks x {len(conditions)} conditions x {args.reps}")
    print(f"results -> {out}")
    results = run_all(
        tasks, conditions, profile, args.repo, website.PATHS, args.reps, out, jobs=args.jobs
    )
    print()
    print(summarise(results))


if __name__ == "__main__":
    main()
