# Autoresearch history: 78 runs, and what they cost

Source: `/home/user/src/deepseek-tps-autoresearch/.auto/{log.jsonl,ideas.md}`
(branch `autoresearch/deepseek-tps-20261128`). This is the only place the best
numbers live — see the `latest.md` provenance note in
[benchmarking-and-receipts.md](benchmarking-and-receipts.md).

Tally: **22 keep, 43 discard, 13 crash** over one session. Objective:
`decode_tps_c1`, higher is better, with C=4/8/16 monitored as co-equal goals.

## The curve

| | C=1 decode | Note |
| --- | ---: | --- |
| run #1 baseline | 47.7 tok/s | TTFT 22,802 ms, C=16 agg 129 |
| historical pre-session | ~81 tok/s | short-context, ~809 input tokens, max batch 8 |
| run #52 (best kept) | **458.8 tok/s** | ITL 2.18 ms, draft 0.87 ms, verify 9.69 ms, 4.85 tok/step |
| run #54/#55 (discarded) | 424.4 / 285.6 | TTFT **1,837 ms**, C=8 533.6 agg, C=16 599.6 agg |

Keep ladder: 47.7, 126, 159, 167, 174, 180, 186, 193, 199, 202, 203, 207, 208, 269,
298, 394, 405, 408, 417, 426, 429, **459**.

## What actually moved the needle

- **#20 — DSpark-5 lossless greedy speculation** (207.5 -> 269). A B=5 draft graph
  proposes 5 tokens, a B=6 causal verify graph scores them, ~3.5-4.85 are accepted.
  Lossless, so legal under the no-quality-loss rule. This was the largest single
  structural win and it converted the MoE from per-token weight traffic to
  per-step weight traffic.
- **#37 — Engram overla + UVA-first wave-aligned MoE grid** (297.6 -> 393.6).
  Issuing cold Grace-UVA experts in Wave 0 alongside HBM experts
  (`2-UVA+4-HBM` interleaving) hid 1-2 cold misses per layer behind HBM work, and
  moving the Engram gather behind GPU L0..L13 took it to 0.00 ms critical path.
- **#48 — compute-engine table patching** (see
  [memory-and-expert-residency.md](memory-and-expert-residency.md)). Removed a
  0.50-0.70 ms/step Copy-Engine head-of-line stall.
- **#52 — cuBLASLt determinism** (428.8 -> 458.8). Not a kernel win: 6 warmups,
  32 autotune iterations, 5% hysteresis to stop random splitK flips. See the noise
  hazard below.

## Negatives — do not re-try these blind

**The persistent megakernel has been tried and lost by 10x.** #50 "Stage 2a
Persistent 640-CTA Fused MoE (w13+SwiGLU -> per-expert L2-hot w2)" scored
**44.1 tok/s** against ~426 at the time. `ideas.md` correctly defers it: *"Revisit
persistent MoE megakernel (Exp#50) once `tcgen05` cuts register pressure to ~40-50
regs"*. Do not restate the "full GPU-resident megakernel" goal as if it were
untried — it was tried, and register pressure is the named blocker.

**The Blackwell Tensor Core path is 0-for-16.** Sixteen runs describe a `tcgen05` /
`m16n8k32` MXFP8-MXFP4 attempt (Stage 3a/3b): **11 crashes, 5 discards, 0 keeps**.
The only one that ran to a measurement gave 279.4 tok/s (#65) against cuBLASLt's
425.9. (23 runs mention the path somewhere, mostly in hypotheses; the 16 above are
the ones that were actually attempts.)
cuBLASLt therefore still owns every dense GEMM, and the winning commit #52 is
literally "zero-spill deterministic cuBLASLt". This is the single largest gap
between AGENTS.md's hardware-native direction and the measured state.

**The 1M-context ATS KV line costs C=1.** #75-#78 all carry "HBM3e Node-1 ATS KV +
RoPE" and scored 423.9 / 305.7 / 399.4 — all discarded, ~35-60 tok/s below #52. It
was landed in `main` anyway, because it is what makes the 1,048,576-token admission
real. That is the correct call under the context floor, but it means **main's C=1 is
not the session best**.

## The governance problem this log exposes

The metric gate is `decode_tps_c1` only. Consequence: the *best concurrency and
TTFT* numbers in the whole session — TTFT 1,837 ms, C=8 533.6 agg, C=16 599.6 agg —
were recordered inside runs #54/#55 that were **discarded** because C=1 fell to
424.4. Likewise #52's own note says *"lazy capture regressed TTFT 2388ms, C=8 396,
C=16 338"*.

So the kept line buys C=1 latency with TTFT and concurrent throughput. AGENTS.md
says never buy a microbenchmark gain by degrrading another goal. The single-metric
gate cannot see that tradeoff. Do not "fix" it by changing the metric mid-flight
(that is forbidden); raise it as a harness change with the evidence above.

## Hazards for the next session

- **cuBLASLt autotune noise is ~1.5%.** Without warmups + hysteresis, run-to-run
  flips look like signal. Any C=1 delta under ~1.5% needs the A/B shape from
  `results/fp4-b8-ab-*` before it is believable.
- **Copy Engine head-of-line blocking is invisible in timings.** A tiny H2D on a
  busy stream can cost half a millisecond. Prefer compute-engine patching for small
  table updates.
- **`checks.sh` does not gate on context or reference parity.** It gates build, unit
  tests, CUDA kernels, coherenc, `timed_out`, `failure` — and then prints *"Full-
  context and reference-model quality NOT VALIDATED"*. A green check is not a
  quality claim.
- **Draft-side prunning is legal** (#45 Cauchy-Schwarz on the DSpark Markov head):
  verification preserves the target distribution. Target-side prunning is not.
- **The 300 s cap is real.** 13 crashes plus a 226 s agent timeout show the cap
  binds. Split evaluations rather than raising `MAX_CYCLE_SECONDS` (it cannot be
  raised above 300).
