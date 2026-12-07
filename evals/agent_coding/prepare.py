#!/usr/bin/env python3
"""Make a fresh run folder: one copy of each selected task plus a Python with pytest.

Usage: prepare.py RUN_DIR [--pack {a,b,c,fast4,all}] [TASK ...]
Prints the agent prompt for each task, filled in, as JSON lines.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROMPT = (HERE / "prompt.md").read_text().split("```text\n", 1)[1].split("```", 1)[0].strip()

# Disjoint stratified 3-task packs (1 hard long-context + 1 fast + 1 medium, ordered so
# C=2 pairs the hard task in slot 0 against fast -> medium in slot 1). Rotate A -> B -> C
# across iterations to avoid overfitting to any single subset.
PACKS: dict[str, list[str]] = {
    "a": ["json_patch", "intervals", "semver"],
    "b": ["cron_next", "shop_pricing", "ttl_lru"],
    "c": ["expr_eval", "wordfreq", "csv_fix"],
    "fast4": ["ttl_lru", "wordfreq", "shop_pricing", "intervals"],
    # All 9 tasks ordered heaviest-first (LPT) to minimize straggler tail at C=4..8.
    "bundle9": [
        "json_patch", "cron_next", "expr_eval", "semver", "csv_fix",
        "ttl_lru", "shop_pricing", "wordfreq", "intervals",
    ],
}


def resolve_tasks(pack: str | None, tasks: list[str]) -> list[str]:
    available = sorted(p.name for p in (HERE / "tasks").iterdir() if p.is_dir())
    if pack and tasks:
        sys.exit("pass either --pack or explicit TASK names, not both")
    if pack:
        if pack == "all":
            return available
        return list(PACKS[pack])
    if tasks:
        unknown = [t for t in tasks if t not in available]
        if unknown:
            sys.exit(f"unknown task(s): {', '.join(unknown)} (available: {', '.join(available)})")
        return tasks
    return available


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", help="Empty or new directory for the prepared run")
    parser.add_argument("--pack", choices=[*PACKS.keys(), "all"], default=None,
                        help="Stratified subset pack (rotate a -> b -> c; fast4 for quick smoke; all for 9 tasks)")
    parser.add_argument("tasks", nargs="*", help="Explicit task names (overrides default all)")
    args = parser.parse_args()

    run = Path(args.run_dir).resolve()
    names = resolve_tasks(args.pack, args.tasks)
    if run.exists() and any(run.iterdir()):
        sys.exit(f"{run} is not empty; use a new folder for each run")
    run.mkdir(parents=True, exist_ok=True)
    py = run / ".venv" / "bin" / "python"
    subprocess.run(["uv", "venv", "-q", str(run / ".venv")], check=True)
    subprocess.run(["uv", "pip", "install", "-q", "--python", str(py), "pytest"], check=True)
    for name in names:
        shutil.copytree(HERE / "tasks" / name, run / name)
        print(json.dumps({"task": name, "dir": str(run / name),
                          "prompt": PROMPT.format(task_dir=run / name, python=py)}))


if __name__ == "__main__":
    main()
