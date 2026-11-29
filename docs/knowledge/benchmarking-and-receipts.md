# Benchmarking and how to read a receipt

## The runner

`scripts/run_test_cycle.sh` is the only sanctioned entrypoint (AGENTS.md). It:

- enforces a hard **300 s** wall cap: `MAX_CYCLE_SECONDS` must match
  `^[1-9][0-9]{0,2}$` and be `<= 300`, else exit 2;
- sets the fixed invariants itself — `CUDA_VISIBLE_DEVICES` to the GB300 UUID,
  `CUDA_DEVICE_MODALITY=ATS`, `CUDA_HOME` — they are not user configuration;
- runs stages build -> unit tests -> CUDA kernels -> bench with a `timeout
  --kill-after`, treats `124` as a timeout and `137`/`143` as a timeout only when
  the budget is exhausted;
- on any failure emits a **fallback receipt** rather than leaving a stale
  `latest.md` behind;
- writes `results/cycle-<YYYYMMDD-HHMMSS>.json` (schema v2) and `results/latest.md`.

A stale `latest.md` is not evidence for a new change. Always match the receipt's
`revision.git_sha` and `revision.model_snapshot` against what you actually ran.

## What each mode proves

| Mode | Runs | Proves |
| --- | --- | --- |
| `Mock` | deterministic stream, no GPU KV | Responses API, SSE, concurrency plumbing. **No TPS claim.** |
| `Probe` | Layer 0 only, 128-token KV, <1.2 GiB HBM | Kernel correctness and kernel-level timings. **No model TPS claim.** Safe beside a live service. |
| `Gb300Full` | all 40 layers | The only mode that produces a model TPS number. Needs >=215 GiB free HBM. |

In this tree, of the 161 receipts, 148 carry a `mode`: **122 are `Probe`**, 13
`Command`, 7 `Mock`, 4 legacy `Gb300Full_DiagnosticShortContext`, 2
`cpu_mock_correctness_diagnosis`. So the corpus is overwhelmingly kernel-level, by
design — but "161 experiment receipts" must never be read as 161 model runs.

## The aggregation semantics (and why two TPS columns disagree)

- `mean_decode_tps` — mean of per-stream decode rates.
- `aggregate_decode_tps` — **total output tokens divided by the union wall-clock
  decode span** `[min(first_decode_wall_s), max(last_decode_wall_s)]`. Unit-tested
  by `aggregate_decode_tps_uses_shared_clock_for_staggered_vs_overlapping_streams`.
- `itl_ms` / `decode_tps` are `None` unless >=2 distinct HTTP delta chunks were seen
  and the span is positive. Missing values stay `None`; they are never zero-filled.
- If any stream's usage is unknown, the aggregates are `None`, not a partial sum.

So at C=4 a row can honestly read `mean 158.4` and `aggregate 92.1`. That gap *is*
the finding: the streams were staggereed, so the shared clock was mostly idle. Do not
"fix" it by changing the formula.

## Two quality gates, only one of them real

- **Python coherenc check** (`run_python_coherence_check`): ask for `fib(n)` asserting
  `fib(10) == 55`, then `ast.parse` + `exec` it and check `stdout.contains("55")`.
  That is a substring test on one trivival prompt. `PASS` here means "the model can
  emit parsible, runnable Python once", nothing more. Note the substring match would
  also accept `155`.
- **Ruby longform check** (`run_ruby_gol_longform_check`): ask for Conway's Game of
  Life on a 100x100 grid, run it, and verify **all 20,000 cell transitions across two
  steps cell-for-cell** against the Rust reference `gol_step_100x100`, after a
  `ruby -c` syntax gate and a "does step0 look random" guard (`100..=9900` alive).
  This is a real gate. Copy this shape for future quality probes.

Neither validates long-context retrieval, multi-turn tool use, or numerical parity
against the reference model. Those remain **not validated**.

## The `8192` constant is load-bearing in four unrelated places

This has already caused one doc error. `8192` is currently:

1. `GPU_PREFAULT_TOKS` — the ATS KV hot-page window (`model.rs`);
2. the initial capacity of the prompt arena (`template.rs`, `arena.new_string(8192)`);
3. the Terminus-2 `max_output_tokens` (`max_input_tokens` is `32768` = 4x);
4. the retired Stage 1 admission bound, which no longer exists in code.

`.auto/prompt.md` in the research worktree inherited the confusion and says "Current
8192 context is noncompliant with >=500k floor". The enforced bound is
`GB300_ACTUAL_MAX_CONTEXT_TOKENS = 1,048,576`. Do not reintroduce that sentence.

## The `latest.md` provenance problem

`results/latest.md` is a generated summary. The copy in this tree reports
**425.6 tok/s C=1** at `revision.fc2ecd9`, and that revision is
`chore(autoresearch): #78 discard` — a discarded experiment. Two consequences:

- No `cycle-*.json` in this checkout matches it, so it is not reproducible from
  what is checked in.
- The best-known C=1 is **458.8 tok/s** (autoresearch #52, commit `c5fb4aa`), which
  lives only in the research worktree's `.auto/log.jsonl`.

When citing a headline number, cite the worktree log and the commit, not
`latest.md`.

## The HBM line in a receipt is not a loaded-state measurement

`gb300_free_gib` / `gb300_total_gib` come from a **passive `nvidia-smi` query taken
before the cycle runs**. A receipt showing `248.81 / 249.50 GiB` describes an empty
GPU. See [memory-and-expert-residency.md](memory-and-expert-residency.md).

## Microbenchmark bandwidths (what the headroom is)

| Kernel | Tier | GB/s |
| --- | --- | ---: |
| `fp8_block32_wq_b` | HBM3e | 4,706.8 |
| `mxfp4_expert_w1` | HBM3e | 1,150.2 |
| `mxfp4_expert_w1` | Grace-C2C-UVA | 288.1 |

The measured C2C number is **~288 GB/s** against a ~5 TB/s HBM3e. The MXFP4 expert
GEMV reaching only 1,150 GB/s is ~14% of HBM peak — that is the headroom the whole
autoresearch effort is chasing, and it is why the MoE path (not attention) is the
optimum target.

## Copy the A/B shape from `results/fp4-b8-ab-*`

The one experiment in this tree with a fully trustworthy receipt:

- interleaved `A1 / B1 / A2 / B2` runs, so drift cannot masquerade as a win;
- SHA-256 of the changed source **and of both binaries**;
- a determinism gate (`r1_eq_r2_output`, `r1_eq_r2_reasoning`, and
  `reasoning_same_as_A1` to prove bit-identical model behaviour);
- an explicit `decision` line — here `REJECT_FOR_LANDING (... within run-to-run
  noise; only +2.46% at C=8)`.

Also note `reasoning_len` differed between A1 (690) and A2 (398) because the token
budgets differed (256 vs 200). Match budgts across arms or the determinism gate lies.

## There is no agentic benchmark score yet

`scripts/run_terminal_bench.sh` drives a real **Terminus-2** agent in docker against
`/v1/responses` on a `polyglot-c-py` task. The one recorded attempt:
`agent_timed_out`, 226 s, 1 trial, 1 exception, **reward 0.0**.

So the "agetic coding workload" table in `latest.md` is a *synthetic* prompt sweep
(shared prefix + DSML tool calls + think), not an agent run. Until a Terminus trial
finishes inside the 300 s cap, no agentic capability claim is supported.
