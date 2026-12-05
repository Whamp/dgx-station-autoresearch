import subprocess
import sys
from pathlib import Path

TOOL = Path(__file__).resolve().parent.parent / "wordfreq.py"


def run(args, stdin=None):
    return subprocess.run([sys.executable, str(TOOL), *args], input=stdin, capture_output=True, text=True)


def w(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text)
    return str(p)


def test_tie_sort_codepoint(tmp_path):
    f = w(tmp_path, "a", "b a B a b c")
    assert run([f]).stdout == "2\ta\n2\tb\n1\tB\n1\tc\n"


def test_ignore_case(tmp_path):
    f = w(tmp_path, "a", "Dog dog DOG cat")
    assert run(["--ignore-case", f]).stdout == "3\tdog\n1\tcat\n"


def test_min_length_and_top(tmp_path):
    f = w(tmp_path, "a", "a bb ccc bb ccc ccc dddd")
    assert run(["--min-length", "2", "--top", "2", f]).stdout == "3\tccc\n2\tbb\n"


def test_top_zero_all(tmp_path):
    words = " ".join(f"w{i}" for i in range(15))
    f = w(tmp_path, "a", words)
    assert len(run(["--top", "0", f]).stdout.splitlines()) == 15
    assert len(run([f]).stdout.splitlines()) == 10


def test_multiple_files_and_stdin(tmp_path):
    f = w(tmp_path, "a", "x y")
    r = run([f, "-"], stdin="x z x")
    assert r.stdout == "3\tx\n1\ty\n1\tz\n"


def test_apostrophes(tmp_path):
    f = w(tmp_path, "a", "'quoted' don't ''' it's 'tis")
    out = run(["--top", "0", f]).stdout.splitlines()
    assert sorted(out) == sorted(["1\tquoted", "1\tdon't", "1\tit's", "1\ttis"])


def test_missing_file(tmp_path):
    f = w(tmp_path, "a", "x")
    r = run([f, str(tmp_path / "nope.txt")])
    assert r.returncode == 2
    assert r.stdout == ""
    assert "error: cannot read" in r.stderr and "nope.txt" in r.stderr


def test_digits_and_punctuation(tmp_path):
    f = w(tmp_path, "a", "v2, v2; foo-bar foo_bar")
    out = run(["--top", "0", f]).stdout
    assert "2\tv2\n" in out
    assert "\tfoo\n" in out and "\tbar\n" in out
