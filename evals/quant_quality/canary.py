#!/usr/bin/env python3
"""Layer 2a canary: re-score fixed transcripts and compare with frozen scores.

The canary is a few Layer 1 samples (8K, 32K and, where the cycle cap allows,
128K) taken from the same sessions. A known-good build scored them on
2026-12-09; those per-position EAR@10 values are frozen in
canary-frozen.json. Teacher-forced scoring is deterministic, so an unchanged
build reproduces them exactly. An approved precision change moves them a
little. A broken build moves them a lot.

    canary.py build  --layer1 DIR --out DIR        # reference files (transcripts; keep out of Git)
    canary.py freeze REPORT... --out FILE          # frozen scores from known-good reports
    canary.py check  REPORT... [--frozen FILE]     # verdict; exit 1 when broken
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FROZEN = HERE / "canary-frozen.json"
STAMP = "20261209-003053"
# Sessions present at every depth, in manifest order. One cycle per
# checkpoint: Mix-128G loads in about 55 s and Maya-S in 130-200 s.
SESSIONS = ("d6d25c53", "6a64ad44", "338d7272")
PLAN = {
    "Mix-128G": {"8k": SESSIONS, "32k": SESSIONS[:2], "128k": SESSIONS[:1]},
    "Maya-S": {"8k": SESSIONS[:2], "32k": SESSIONS[:1]},
}
# Approved precision changes must keep EAR@10 >= 0.97 against the exact build
# (AGENTS.md), so they can move agreement with DeepSeek by up to about 0.03.
BROKEN_DROP = 0.03
SAMPLE_BROKEN_DROP = 0.06


def checkpoint_name(path: str) -> str:
    for name in PLAN:
        if f"/{name}" in path:
            return name
    raise SystemExit(f"unknown checkpoint in report: {path}")


def build(layer1: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, depths in PLAN.items():
        samples, base = [], None
        for depth, sessions in depths.items():
            reference = json.loads(
                (layer1 / f"depth-reference-{depth}-{STAMP}.json").read_text()
            )
            base = base or reference
            by_domain = {s["domain"]: s for s in reference["samples"]}
            samples += [by_domain[f"{depth}-{session}"] for session in sessions]
        settings = {
            k: v for k, v in base["settings"].items() if k != "depth_target_tokens"
        }
        settings["canary"] = name
        target = out / f"canary-reference-{name}.json"
        target.write_text(
            json.dumps(
                dict(base, settings=settings, samples=samples), ensure_ascii=False
            )
        )
        print(target, len(samples), "samples")


def per_domain(report: dict) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    for p in report["positions"]:
        row = rows.setdefault(p["domain"], {"ear10": [], "top1": []})
        row["ear10"].append(p["ear10"])
        row["top1"].append(p["top1_agreement"])
    return rows


def load(paths: list[Path]) -> dict[str, dict[str, dict]]:
    found: dict[str, dict[str, dict]] = {}
    for path in paths:
        report = json.loads(path.read_text())
        name = checkpoint_name(report["checkpoint"])
        for domain, row in per_domain(report).items():
            row["report"] = path.name
            found.setdefault(name, {})[domain] = row
    return found


def wanted(name: str) -> list[str]:
    return [f"{depth}-{s}" for depth, sessions in PLAN[name].items() for s in sessions]


def freeze(paths: list[Path], out: Path) -> None:
    found = load(paths)
    frozen = {}
    for name in PLAN:
        missing = [d for d in wanted(name) if d not in found.get(name, {})]
        if missing:
            raise SystemExit(f"{name}: no known-good scores for {missing}")
        frozen[name] = {d: found[name][d] for d in wanted(name)}
    out.write_text(json.dumps({"plan": PLAN, "checkpoints": frozen}, indent=1) + "\n")
    print(out)


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def check(paths: list[Path], frozen_path: Path) -> int:
    frozen = json.loads(frozen_path.read_text())["checkpoints"]
    broken = False
    for name, rows in load(paths).items():
        expected = frozen[name]
        domains = [d for d in wanted(name) if d in rows]
        missing = [d for d in wanted(name) if d not in rows]
        print(f"{name}")
        drops, identical = [], True
        for d in domains:
            new, old = rows[d], expected[d]
            if len(new["ear10"]) != len(old["ear10"]):
                raise SystemExit(
                    f"{name} {d}: {len(new['ear10'])} positions, frozen has {len(old['ear10'])}"
                )
            diffs = [a - b for a, b in zip(new["ear10"], old["ear10"])]
            flips = sum(a != b for a, b in zip(new["top1"], old["top1"]))
            drop = mean(old["ear10"]) - mean(new["ear10"])
            identical &= max(map(abs, diffs)) == 0 and flips == 0
            drops.append(drop)
            flag = "  BROKEN" if drop >= SAMPLE_BROKEN_DROP else ""
            print(
                f"  {d:14} EAR@10 {mean(new['ear10']):.4f} (frozen {mean(old['ear10']):.4f}, "
                f"drop {drop:+.4f}), max |position change| {max(map(abs, diffs)):.4f}, "
                f"top-1 flips {flips}/{len(diffs)}{flag}"
            )
            broken |= drop >= SAMPLE_BROKEN_DROP
        if missing:
            print(f"  not measured: {', '.join(missing)}")
        if not domains:
            continue
        overall = mean(drops)
        broken |= overall >= BROKEN_DROP
        verdict = (
            "BROKEN"
            if broken
            else "identical to the frozen build"
            if identical
            else "changed, within the precision tolerance; run Layer 1 to size the change"
        )
        print(f"  mean drop {overall:+.4f} over {len(domains)} samples: {verdict}")
    return 1 if broken else 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--layer1", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    f = sub.add_parser("freeze")
    f.add_argument("reports", type=Path, nargs="+")
    f.add_argument("--out", type=Path, default=FROZEN)
    c = sub.add_parser("check")
    c.add_argument("reports", type=Path, nargs="+")
    c.add_argument("--frozen", type=Path, default=FROZEN)
    args = parser.parse_args()
    if args.command == "build":
        build(args.layer1, args.out)
    elif args.command == "freeze":
        freeze(args.reports, args.out)
    else:
        return check(args.reports, args.frozen)
    return 0


if __name__ == "__main__":
    sys.exit(main())
