import argparse
import re
import sys
from collections import Counter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--min-length", type=int, default=1)
    ap.add_argument("--ignore-case", action="store_true")
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    c = Counter()
    for name in a.files:
        try:
            text = sys.stdin.read() if name == "-" else open(name, encoding="utf-8").read()
        except OSError:
            print(f"error: cannot read {name}", file=sys.stderr)
            sys.exit(2)
        for m in re.findall(r"[A-Za-z0-9']+", text):
            w = m.strip("'")
            if not w or len(w) < a.min_length:
                continue
            c[w.lower() if a.ignore_case else w] += 1
    items = sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))
    if a.top:
        items = items[: a.top]
    for w, n in items:
        print(f"{n}\t{w}")


if __name__ == "__main__":
    main()
