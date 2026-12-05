#!/usr/bin/env python3
"""Make a fresh run folder: one copy of every task plus a Python with pytest.

Usage: prepare.py RUN_DIR [TASK ...]
Prints the agent prompt for each task, filled in, as JSON lines.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROMPT = (HERE / "prompt.md").read_text().split("```text\n", 1)[1].split("```", 1)[0].strip()


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    run = Path(sys.argv[1]).resolve()
    names = sys.argv[2:] or sorted(p.name for p in (HERE / "tasks").iterdir())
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
