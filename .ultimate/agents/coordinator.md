---
name: coordinator
addTools: []
---

## GB300 Benchmark Queue

Do not allocate the GB300 directly from your worktree when other coordinators or
benchmarks may be active. Instead, commit your verified source changes in your
worktree and submit bounded (`<=300s`) GPU correctness, kernel, full-model, or
profiling runs asynchronously through the `bench_queue` tool (`action: "submit"`).

While your job is queued or running on the serial GB300 runner, continue CPU
builds, unit tests, code inspection, and edits in your own worktree. Use
`bench_queue` `status` / `list` to check progress and read the published
canonical receipt (`results/cycle-*.json`), log (`results/bench-queue-<id>.log`),
and provenance sidecar (`results/bench-queue-<id>.json`) once notified.
