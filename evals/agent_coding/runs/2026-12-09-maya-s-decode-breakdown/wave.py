#!/usr/bin/env python3
"""One concurrent wave of 22K Pi agent cuts for the decode breakdown.

Reuses the request, metrics and aggregation code of the 2026-12-09 context sweep so the
numbers are computed the same way. Temperature 1.0, top_p 0.95, unseeded, 384 output
tokens per stream. Appends one JSON line per wave to --out.
"""
import argparse, importlib.util, json, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("sweep", HERE.parent / "2026-12-09-maya-s-context-sweep.py")
sweep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sweep)

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:18103")
ap.add_argument("--c", type=int, required=True)
ap.add_argument("--label", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--tokens", type=int, default=384)
ap.add_argument("--prime", action="store_true", help="cold 64-token pass over the four cuts")
a = ap.parse_args()

waves = []
if a.prime:
    for name in sweep.CUT_NAMES:
        waves.append(sweep.wave(a.url, f"prime_{name}", [sweep.cut_body(name, 64)], "agent_cold"))
else:
    bodies = [sweep.cut_body(sweep.CUT_NAMES[k % 4], a.tokens) for k in range(a.c)]
    waves.append(sweep.wave(a.url, a.label, bodies, "agent"))
with open(a.out, "a") as f:
    for w in waves:
        w["at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        f.write(json.dumps(w) + "\n")
