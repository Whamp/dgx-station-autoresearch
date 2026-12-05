#!/usr/bin/env python3
"""Check that the reference solutions pass every hidden test.

Run this after changing a task or its hidden tests. Usage: check_reference.py
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from score import score  # noqa: E402


def main():
    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp)
        subprocess.run(["uv", "venv", "-q", str(run / ".venv")], check=True)
        subprocess.run(["uv", "pip", "install", "-q", "--python", str(run / ".venv/bin/python"), "pytest"], check=True)
        for task in (HERE / "tasks").iterdir():
            shutil.copytree(task, run / task.name)
            shutil.copytree(HERE / "reference" / task.name, run / task.name, dirs_exist_ok=True)
        res = score(run)
    bad = {k: v for k, v in res.items() if v["passed"] != v["total"] or v["total"] == 0}
    for k, v in res.items():
        print(f"{k:14s} {v['passed']}/{v['total']}")
    sys.exit(f"reference failures: {bad}" if bad else 0)


if __name__ == "__main__":
    main()
