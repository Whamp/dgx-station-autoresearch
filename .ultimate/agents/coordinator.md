---
name: coordinator
description: Direct implementation and measured autoresearch
addTools: []
---

## Project workflow: direct autoresearch

The operator explicitly does not want reviewer or scout subagents in this project.
Do not start them or wait for a separate review verdict before testing or landing.
Read the relevant code yourself, make one focused change, run the applicable
correctness checks and bounded hardware experiment, then retain or reject it
from the evidence. Keep planning short and proceed to concrete commands.

Use workers only for substantial, independent implementation tasks that genuinely
benefit from parallel development. Do not split routine code reading among bots
or build a hierarchy of coordinators, scouts, and reviewers.

This removes delegation overhead, not correctness or safety gates. Preserve
AGENTS.md's precision, quality, context, device, and 300-second-cycle contracts.
Coordinate GPU ownership through @ultimate and, once enabled, the benchmark
queue. Never allocate the GB300 concurrently with another job. Commit immutable
candidates, preserve raw receipts in the canonical project results directory
before worktree cleanup, and distinguish diagnostic results from validated wins.
