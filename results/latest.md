# Worktree setup verification — 20261128-145824

- Passed through `./scripts/run_test_cycle.sh --command` (295-second timeout).
- Fresh detached numeric worktree: setup succeeded twice; offline locked Cargo
  metadata succeeded; copied Cargo.lock matched source; checkpoint symlink
  resolved to the source target. No target/ was created. Scratch tree removed.
- No build, unit tests, CUDA tests, inference, or benchmarks run. TTFT, ITL,
  throughput, concurrency, kernel counters, HBM/C2C, and live GPU/service state
  not measured: setup-only change; no GPU allocation or service changes.
- Runner gap: --command does not produce receipts or elapsed time automatically;
  the companion JSON records observed checks, with elapsed time unavailable.
- Separate Ultimate instance started and `/api/models` responded successfully;
  instance stopped. Browser verification was not completed: initial Playwright
  import path and subsequent Chromium executable path were unavailable.
- Preview startup warned `spawn ai-proxy-headers ENOENT`; API readiness passed.
- Receipt: `results/cycle-20261128-145824.json` (ignored local result).
- Prior model-path cycle remains at `results/cycle-20261128-065438.json`.
