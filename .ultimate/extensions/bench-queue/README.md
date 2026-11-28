# bench-queue

Serialized, single-GB300 benchmark, correctness, and profiling queue inside the
Ultimate host (code-only executor pattern, zero LLM tokens per job). Multiple
coordinators can develop and build in parallel in their own worktrees while one
serial runner executes bounded `<=300s` cycles from committed source in a
dedicated detached worktree (`<host.home>/bench-runner`).

## Hardware & Safety Contract

- **Fixed GB300 target:** `GPU-266a22fe-380a-3200-afa4-40faf996ff4a`,
  `CUDA_DEVICE_MODALITY=ATS`, `CUDA_HOME=/usr/local/cuda`. No hardware
  selectors or user tuning knobs.
- **Hard 300-second cycle cap:** Every job runs through
  `./scripts/run_test_cycle.sh` with `expectedSeconds` in `1..=300`.
- **Startup paused:** Initial durable state is `paused: true` so the queue
  never auto-drains on startup until explicitly resumed via `bench_queue`
  `resume`.
- **Advisory lock:** Non-build GPU jobs coordinate via `/usr/bin/flock -n` on
  `/tmp/gb300-266a22fe-380a-3200-afa4-40faf996ff4a.lock` (shared across
  projects, previews, and homes). **`flock` is advisory** and only coordinates
  participating executors; it cannot prevent an external process from touching
  the GPU.
- **Passive GPU preflight:** Before launching any non-build job, the runner
  queries `nvidia-smi` (memory and compute apps) and `systemctl is-active
  vllm-current.service`. If free HBM is below `hbmBoundGib` or any compute app
  occupies the GB300, the queue pauses with `blockedReason` and leaves the job
  queued. It **never** kills, stops, or restarts external services.
- **Trust model:** Arbitrary shell strings are rejected and only allowlisted
  `./scripts/run_test_cycle.sh` templates are executed. However, repository
  commits contain native Rust/CUDA source, `build.rs`, and scripts, so this
  queue executes **trusted project code only** and is **not** an untrusted-code
  security sandbox.

## Scheduling, Limits & Validation

- **Priority order:** `correctness` (0) > `kernel` (1) > `fullmodel` (2) >
  `profile` (3), FIFO within each priority class.
- **Phases:** `combined` (default), `build` (CPU workspace release build in the
  runner worktree), `eval` (runs pre-built `./target/release/ds-bench` directly
  through `./scripts/run_test_cycle.sh --command`).
- **Backlog caps:** Maximum 12 queued jobs total, maximum 2 queued jobs per
  submitting conversation.
- **Context floor:** Optional `contextFloorTokens` (default `null` = full
  native context). If specified, must be an integer `>= 500_000`.
- **Concurrencies:** Subset of `[1, 4, 6, 8]` (deduped, sorted).
- **Commit pinning:** `commit` (and optional `baseCommit`) must be verified
  40-hex commit SHAs. Queued jobs are pinned at `refs/bench-queue/<jobId>` and
  unpinned when they reach a terminal state.

## Crash Recovery & Artifact Publication

- **PID ownership:** Each spawned process group records `{ bootId, pid, pgid,
  startTicks }` from `/proc/sys/kernel/random/boot_id` and `/proc/<pid>/stat`
  before waiting. On host restart (`onOpen`), any `running` job is verified for
  PID ownership before signaling `-pgid`, marked `failed` with
  `reason: 'interrupted_by_restart'` (never silently retried or marked
  `complete`), and pauses the queue if cleanup/ownership is uncertain.
- **Canonical receipt, log & sidecar publication:** Before resetting or
  cleaning up the runner worktree, the runner publishes to
  `<projectRoot>/results/`:
  1. Raw `cycle-*.json` copied **byte-for-byte unchanged** (atomic no-clobber;
     uses a collision-safe `-<jobId>.json` suffix if a different file already
     exists at the target name).
  2. Job stdout/stderr log at `results/bench-queue-<jobId>.log` (atomic
     no-clobber).
  3. Provenance sidecar at `results/bench-queue-<jobId>.json` including
     `receiptSha256`, `logSha256`, `binarySha256`, `commit`, `baseCommit`,
     `workload`, `concurrencies`, `cacheState`, `contextFloorTokens`, and
     `unmeasured` (atomic no-clobber).
- Publication is idempotent and **never overwrites `<projectRoot>/results/latest.md`**.

## Tool & Actions

- **Tool `bench_queue`:** `action` in `'submit' | 'status' | 'list' | 'cancel' | 'pause' | 'resume'`.
- **Read-only actions:** `status` (in `pollActions`, returns `QueueStatusSummary`)
  and `list` (returns recorded jobs).
