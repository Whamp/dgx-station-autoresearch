#!/usr/bin/env python3
"""Score a run folder with the hidden tests.

Usage: score.py RUN_DIR [--json OUT] [--python PYTHON]
PYTHON defaults to RUN_DIR/.venv/bin/python, which prepare.py makes.
Each task folder is copied to a scratch folder, the hidden tests are added,
and pytest runs there, so the agent's own folder is not changed.
"""
import json
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run_pytest(python, folder):
    xml = folder / "report.xml"
    subprocess.run([python, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--junitxml={xml}",
                    "tests/test_hidden.py"], cwd=folder, capture_output=True, text=True, timeout=300)
    if not xml.exists():
        return 0, 0, ["collection failed"]
    root = ET.parse(xml).getroot()
    cases = root.iter("testcase")
    total, failed = 0, []
    for c in cases:
        total += 1
        if c.find("failure") is not None or c.find("error") is not None:
            failed.append(c.get("name"))
    return total - len(failed), total, failed


def score(run, python=None):
    run = Path(run).resolve()
    python = python or str(run / ".venv" / "bin" / "python")
    out = {}
    for hidden in sorted((HERE / "hidden").iterdir()):
        task = run / hidden.name
        if not task.exists():
            continue
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / hidden.name
            shutil.copytree(task, dst, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
            (dst / "tests").mkdir(exist_ok=True)
            shutil.copy(hidden / "test_hidden.py", dst / "tests" / "test_hidden.py")
            passed, total, failed = run_pytest(python, dst)
        out[hidden.name] = {"passed": passed, "total": total, "failed": failed}
    return out


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    py = sys.argv[sys.argv.index("--python") + 1] if "--python" in sys.argv else None
    res = score(sys.argv[1], py)
    p = sum(r["passed"] for r in res.values())
    t = sum(r["total"] for r in res.values())
    for name, r in res.items():
        print(f"{name:14s} {r['passed']:3d}/{r['total']:<3d} {', '.join(r['failed'])}")
    print(f"{'TOTAL':14s} {p:3d}/{t}")
    if "--json" in sys.argv:
        Path(sys.argv[sys.argv.index("--json") + 1]).write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
