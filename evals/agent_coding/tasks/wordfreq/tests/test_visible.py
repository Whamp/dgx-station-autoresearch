import subprocess
import sys
from pathlib import Path

TOOL = Path(__file__).resolve().parent.parent / "wordfreq.py"


def run(args, stdin=None):
    return subprocess.run([sys.executable, str(TOOL), *args], input=stdin, capture_output=True, text=True)


def test_basic(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("the cat and the hat")
    r = run([str(f)])
    assert r.returncode == 0
    assert r.stdout.splitlines()[0] == "2\tthe"
