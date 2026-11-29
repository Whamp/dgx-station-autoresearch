# `evals/` — LightEval + Terminal-Bench Suite for `deepseek-scratch`

Self-contained `uv` project wrapping Hugging Face **LightEval** (`0.13.0`, Inspect-AI backend) with our ported coherence/quality tasks and subject-balanced MMLU-Pro. All runs should stay bounded inside `../scripts/run_test_cycle.sh --command` (300s cap).

## Tasks (`evals/custom_tasks.py`)

- **`ds_python_fib`** — Python `fib(10) == 55` AST parse + execution check (ported from `crates/ds-bench`).
- **`ds_ruby_gol`** — Ruby 10×10 Conway's Game of Life (`B3/S23`, dead borders): script reads a 10×10 `0`/`1` grid from stdin, computes two steps forward, and prints the resulting 10×10 grid to stdout; verified cell-for-cell across 3 deterministic test grids (`glider_blinker_block`, `borders_corners`, `random_dense_10x10`).
- **`ds_mmlu_pro_200`** — Deterministic, subject-balanced 200-question stratified sample across all 14 disciplines of `TIGER-Lab/MMLU-Pro` (seed 42, pinned revision), shuffled across disciplines and sliceable via `--slice START:END`.
- **Any built-in LightEval task** — e.g. `mmlu_pro`, `gpqa:diamond`, `gsm8k`.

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
