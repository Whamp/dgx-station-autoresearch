#!/usr/bin/env python3
"""Summarize external EAR@10 depth reports by checkpoint and depth bucket.

Usage: python3 -I evals/quant_quality/summarize_depth.py results/ear10-external-*.json

Each report's samples are named <depth>-<session>. A later report replaces an
earlier one for the same checkpoint and sample. Sample sizes use a one-sided
alpha of 0.10 and power 0.8: n = ((1.2816 + 0.8416) * sd / delta) ** 2.
"""

import json
import math
import pathlib
import statistics
import sys

Z = 1.2816 + 0.8416
DEPTHS = ["8k", "32k", "128k", "512k"]


def checkpoint_name(path: str) -> str:
    return pathlib.Path(path).name


def main() -> int:
    scores: dict[tuple[str, str], dict[str, tuple[float, float]]] = {}
    for report_path in sorted(sys.argv[1:]):
        report = json.loads(pathlib.Path(report_path).read_text())
        settings = report["reference"]["settings"]
        if "depth_target_tokens" not in settings:
            continue  # a short-prompt report, not a depth report
        checkpoint = checkpoint_name(report["checkpoint"])
        for domain, summary in report["by_domain"].items():
            depth, session = domain.split("-", 1)
            scores.setdefault((checkpoint, depth), {})[session] = (
                summary["ear10_mean"],
                summary["top1_agreement"],
            )
    checkpoints = sorted({c for c, _ in scores})
    print(
        "| Checkpoint | Depth | Sessions | Mean EAR@10 | Top-1 | SD across sessions | n for ±0.01 |"
    )
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for checkpoint in checkpoints:
        for depth in DEPTHS:
            values = scores.get((checkpoint, depth))
            if not values:
                continue
            ear = [v[0] for v in values.values()]
            top1 = [v[1] for v in values.values()]
            sd = statistics.stdev(ear) if len(ear) > 1 else float("nan")
            print(
                f"| {checkpoint} | {depth} | {len(ear)} | {statistics.mean(ear):.3f} | "
                f"{statistics.mean(top1):.1%} | {sd:.3f} | {math.ceil((Z * sd / 0.01) ** 2)} |"
            )
    if len(checkpoints) == 2:
        a, b = checkpoints
        print(f"\nPaired difference, {b} minus {a}, same sessions:\n")
        print("| Depth | Sessions | Mean difference | SD of difference | n for 0.01 |")
        print("| --- | ---: | ---: | ---: | ---: |")
        for depth in DEPTHS:
            left, right = scores.get((a, depth), {}), scores.get((b, depth), {})
            shared = sorted(set(left) & set(right))
            if len(shared) < 2:
                continue
            diff = [right[s][0] - left[s][0] for s in shared]
            sd = statistics.stdev(diff)
            print(
                f"| {depth} | {len(shared)} | {statistics.mean(diff):+.3f} | {sd:.3f} | "
                f"{math.ceil((Z * sd / 0.01) ** 2)} |"
            )
    print("\nDepth change within each checkpoint, same sessions (deeper minus 8k):\n")
    print("| Checkpoint | Depth | Sessions | Mean change | SD |")
    print("| --- | --- | ---: | ---: | ---: |")
    for checkpoint in checkpoints:
        base = scores.get((checkpoint, "8k"), {})
        for depth in DEPTHS[1:]:
            other = scores.get((checkpoint, depth), {})
            shared = sorted(set(base) & set(other))
            if len(shared) < 2:
                continue
            diff = [other[s][0] - base[s][0] for s in shared]
            print(
                f"| {checkpoint} | {depth} | {len(shared)} | {statistics.mean(diff):+.3f} | "
                f"{statistics.stdev(diff):.3f} |"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
