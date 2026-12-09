#!/usr/bin/env python3
"""Estimate the C=4 and C=8 aggregate decode gain of lookup drafting.

Reads the simulator summary (`lookup_sim --summary`) and the measured Maya-S 256K
plain-decode and DSpark step times from the 2026-12-09 context sweep receipt.

Model: every stream in a batch takes one step together. Per stream step, lookup
emits `tokens / steps` tokens on average and adds `k * fires / steps` verify rows.
A batch step that adds R rows costs `T0(C) + R * row_ms`. The decode-only gain is

    gain = (tokens / steps) / (1 + C * extra_rows * row_ms / T0(C)) - 1

which ignores prefill time, so it is an upper bound on the end-to-end gain.

usage: lookup_sim_gain.py SUMMARY.json SWEEP.json [OUT.json]
"""

import json
import sys
from pathlib import Path

# (region drafts?, region counted?) per policy. "no_reasoning_workload" drops the
# reasoning tokens entirely: it shows the gain for agents run without thinking.
POLICIES = {
    "all": (lambda region: True, lambda region: True),
    "tool_calls_only": (lambda region: region.startswith("tool:"), lambda region: True),
    "no_reasoning_workload": (
        lambda region: True,
        lambda region: region != "reasoning",
    ),
}


def policy_rates(by_region, drafts, counted):
    tokens = steps = fires = 0
    for region, tally in by_region.items():
        if not counted(region):
            continue
        tokens += tally["tokens"]
        if drafts(region):
            steps += tally["steps"]
            fires += tally["fires"]
        else:
            steps += tally["tokens"]
    return tokens / steps, fires / steps


def measured_costs(sweep):
    plain = sweep["summary"]["256k-none"]
    drafted = sweep["summary"]["256k-dspark"]
    step_ms = {c: 1000 * c / plain[f"ag{c}"]["agg_decode_tps"] for c in (1, 4, 8)}
    # Extra decode rows from four more streams, C=4 -> C=8.
    plain_row_ms = (step_ms[8] - step_ms[4]) / 4
    # One stream verifying six rows (DSpark, drafter included) against one plain row.
    verify_step_ms = (
        1000
        * drafted["ag1"]["tokens_per_verify_step"]
        / drafted["ag1"]["agg_decode_tps"]
    )
    serial_row_ms = (verify_step_ms - step_ms[1]) / 5
    return step_ms, {
        "free (ceiling)": 0.0,
        "pipelined floor (serial verify row / 4 GPUs)": serial_row_ms / 4,
        "plain decode row, C=4->8": plain_row_ms,
        "serial verify row, C=1": serial_row_ms,
    }


def main():
    summary_path, sweep_path, *out = sys.argv[1:]
    summary = json.loads(Path(summary_path).read_text())
    sweep = json.loads(Path(sweep_path).read_text())
    step_ms, row_costs = measured_costs(sweep)
    rows = []
    for k, block in summary["by_draft_length"].items():
        for policy, (drafts, counted) in POLICIES.items():
            tokens_per_step, fire_rate = policy_rates(
                block["by_region"], drafts, counted
            )
            extra_rows = int(k) * fire_rate
            for c in (4, 8):
                # Largest per-row cost that still leaves a 10% gain; None when even free rows fall short.
                breakeven_10 = (
                    (tokens_per_step / 1.10 - 1) * step_ms[c] / (c * extra_rows)
                )
                breakeven_10 = round(breakeven_10, 2) if breakeven_10 >= 0 else None
                for label, row_ms in row_costs.items():
                    slowdown = 1 + c * extra_rows * row_ms / step_ms[c]
                    rows.append(
                        {
                            "k": int(k),
                            "policy": policy,
                            "c": c,
                            "row_cost": label,
                            "row_ms": round(row_ms, 2),
                            "tokens_per_step": round(tokens_per_step, 4),
                            "extra_rows_per_stream_step": round(extra_rows, 4),
                            "gain_pct": round(
                                100 * (tokens_per_step / slowdown - 1), 1
                            ),
                            "row_ms_for_10pct": breakeven_10,
                        }
                    )
    result = {
        "step_ms": {str(c): round(v, 1) for c, v in step_ms.items()},
        "row_costs_ms": {k: round(v, 2) for k, v in row_costs.items()},
        "estimates": rows,
    }
    text = json.dumps(result, indent=1)
    if out:
        Path(out[0]).write_text(text + "\n")
    print(f"step ms {result['step_ms']}  row costs ms {result['row_costs_ms']}")
    print(
        f"{'k':>3} {'policy':<21} {'C':>2} {'tok/step':>8} {'+rows':>6} {'10% needs':>9}  gain % by row cost"
    )
    for i in range(0, len(rows), len(row_costs)):
        group = rows[i : i + len(row_costs)]
        g = group[0]
        gains = "  ".join(f"{r['gain_pct']:>5}" for r in group)
        print(
            f"{g['k']:>3} {g['policy']:<21} {g['c']:>2} {g['tokens_per_step']:>8} "
            f"{g['extra_rows_per_stream_step']:>6} {(str(g['row_ms_for_10pct']) + 'ms') if g['row_ms_for_10pct'] is not None else 'n/a':>9}  {gains}"
        )


if __name__ == "__main__":
    main()
