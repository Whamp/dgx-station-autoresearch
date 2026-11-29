# `evals/` — LightEval + Terminal-Bench Suite for `deepseek-scratch`

Self-contained `uv` project wrapping Hugging Face **LightEval** (`0.13.0`, Inspect-AI backend) with our ported coherence/quality tasks and subject-balanced MMLU-Pro. All runs should stay bounded inside `../scripts/run_test_cycle.sh --command` (300s cap).

## Tasks (`evals/custom_tasks.py`)

- **`ds_python_fib`** — Python `fib(10) == 55` AST parse + execution check (ported from `crates/ds-bench`).
- **`ds_ruby_gol`** — Ruby 10×10 Conway's Game of Life (`B3/S23`, dead borders): script reads a 10×10 `0`/`1` grid from stdin, computes two steps forward, and prints the resulting 10×10 grid to stdout; verified cell-for-cell across 3 deterministic test grids (`glider_blinker_block`, `borders_corners`, `random_dense_10x10`).
- **`ds_mmlu_pro_200`** — Deterministic, subject-balanced 200-question stratified sample across all 14 disciplines of `TIGER-Lab/MMLU-Pro` (seed 42, pinned revision), shuffled across disciplines and sliceable via `--slice START:END`.
- **Any built-in LightEval task** — e.g. `mmlu_pro`, `gpqa:diamond`, `gsm8k`.

## KV / prefix-cache serving eval (`evals/cache_eval.py`)

A serving-invariant eval, not a model-quality `@task`: it needs a *sequence* of
requests plus per-request TTFT and the reported
`usage.input_tokens_details.cached_tokens`, which Inspect/LightEval's
independently scored samples cannot observe. It drives `/v1/responses` over SSE
and writes `summary.json` to `evals/logs/cache-eval-<stamp>/`.

| Check | Severity | Asserts |
| --- | --- | --- |
| `cold_miss` | gate | a unique prompt reports `cached_tokens=0` |
| `exact_repeat_hit` | gate | an identical repeat reports ~all prompt tokens cached **and** TTFT drops ≥3x (reported hit must be real reuse) |
| `no_false_hit` | gate | same-length prompt with a different *first* token reports `cached_tokens=0` |
| `shared_prefix_reuse` | gate | a different tail under an identical long prefix reuses that prefix (AGENTS.md shared-prefix requirement) |
| `capacity_survives` | gate | after `max_num_seqs + 4` distinct prompts, an early prompt still answers; `/health` stays `ok` |
| `correctness_cold_warm` | gate | a fact embedded deep in the prefix is answered correctly cold **and** identically on the cache-hit request |
| `no_stale_kv` | gate | two prompts with an identical long prefix but different embeded facts each return their own fact (catches wrong/stale KV reuse) |
| `health_after` | gate | `engine_mode` and `max_model_len` unchanged |

`gate` failures exit non-zero. A check may also be declared `gap` when it names a
contract requirement that is known unmet but must not block the suite; such
failures print as **KNOWN GAP** and `--strict-gaps` promotes them to gates. No
check is currently a `gap`.

Current result against the live GB300 server (2026-11-29, `prefix-tokens=5000`):
all 7 gates pass. Whole-prompt repeats reuse KV (`5725/5726` cached, TTFT
`5774ms -> 155ms`, `37.3x`) and so do *shared prefixes*: an identical `5709`-token
prefix with a different tail reuses `5720` tokens (`TTFT 151.6ms -> 156.2ms`).
The `no_stale_kv` gate shows the reuse is content-correct: two prompts sharing a
5.7k-token prefix but carrying different facts at 60% depth reused `3436` tokens
and each returned its own fact. Reuse comes from the GPU prefix-snapshot path
(`save_prefix_snapshot` / `restore_prefix_snapshot` -> `seq.cached_tokens`), not
from the paged allocator's `match_prefix`, which `Gb300Full` does not feed into
the runner. Correctness holds on both the cold and cache-hit path.

```bash
# Direct, against the auto-detected live server
uv --project evals run --no-sync python evals/cache_eval.py
uv --project evals run --no-sync python evals/cache_eval.py --prefix-tokens 5000 --strict-gaps

# Inside the bounded 300s cycle
./scripts/run_test_cycle.sh --command uv --project evals run --no-sync python evals/cache_eval.py
```

## Defaults (`evals/run.py`)

- Transport: `--api responses` (`/v1/responses`, auto-detects live native `ds` server on localhost; `--api chat` also supported)
- Concurrency: `--max-connections 4`
- Output budget: `--max-tokens 32768` (unlocked for reasoning models)
- Per-request timeout: `--timeout 90`

## Commands (run from repo root)

```bash
# 1. Ported Python fib + Ruby 10x10 GOL checks
./scripts/run_test_cycle.sh --command uv --project evals run --no-sync python evals/run.py \
  --tasks ds_python_fib,ds_ruby_gol

# 2. Subject-balanced MMLU-Pro (50-sample slices fit cleanly inside the 300s cap at C=4)
./scripts/run_test_cycle.sh --command uv --project evals run --no-sync python evals/run.py \
  --tasks ds_mmlu_pro_200 --slice 0:50
./scripts/run_test_cycle.sh --command uv --project evals run --no-sync python evals/run.py \
  --tasks ds_mmlu_pro_200 --slice 50:100

# 3. Terminal-Bench 2.0 smoke test (Docker + Harbor, single cached task)
DS_BENCH_BASE_URL=http://127.0.0.1:<ds_port>/v1 ./scripts/run_terminal_bench.sh
```
