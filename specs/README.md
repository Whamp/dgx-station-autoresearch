# Formal State-Machine Specs (`everystate` / TLA+)

This directory holds executable TLA+ specifications verified with
[`everystate`](https://github.com/mattzcarey/everystate) (`cargo install everystate`),
covering the core concurrent GPU, scheduling, streaming-API, and CLI state machines.

## Quick Run

```bash
# Exhaustively verify all 4 specs + liveness + 5 bug-catching mutations (< 1s):
./scripts/verify_specs.sh
# or via Just:
just verify-specs

# Run Rust trace-conformance tests (`everystate conform` inside `cargo test`):
just test-conform
```

## Specs & Code Mapping

| Spec | Rust implementation | Promises verified | Broken-mutation check |
| --- | --- | --- | --- |
| `Gb300Engine.tla` | `crates/ds-cuda/src/lib.rs` (`UvaAtsBuf::bind_range_node0`), `crates/ds-engine/src/model.rs` (`forward_real_prefill_large`, `flush_async_prefill`, `stage_bank_cursor`/`stage_bank_used`) | `NoHbmExhaustion`, `NoColdStageOverwrite`, `NoAsyncPrefillDecodeRace`, `NoEngramSpinDeadlock`, deadlock-freedom (29,120 states at 3 slots × 3 layers), plus `PrefillChunkAlwaysCompletes` & `AsyncPrefillAlwaysDrains` liveness | `Gb300EngineDeadlock.cfg` (exit 11 deadlock: ATS overflow draining Node 1 HBM3e), `Gb300EngineCurrent.cfg` (exit 12: cross-layer `bi=0` cold-stage bank clobber) |
| `SchedulerLane.tla` | `crates/ds-engine/src/lane.rs`, `crates/ds-engine/src/scheduler.rs`, `crates/ds-engine/src/kv_block.rs` | `KvAccountingExact`, `NoDecodeStarvation`, `DsparkSyncSoundness`, `CleanIdleSlots`, deadlock-freedom | `SchedulerLaneBroken.cfg` (exit 12: KV reservation leak on abort) |
| `ResponsesSse.tla` | `crates/ds-server/src/sse_fsm.rs`, `crates/ds-server/src/lib.rs` (`stream_responses_sse`) | `SingleOpenItem`, `NoEmitAfterTerminal`, `AllItemsClosedOnTerminal`, `IndexAccounting`, exact wire `seqNum`, deadlock-freedom | `ResponsesSseBroken.cfg` (exit 12: legacy dual-open reasoning + message item bug) |
| `StreamPrinter.tla` | `crates/ds-cli/src/ui.rs` (`printer_fsm`, `StreamPrinter`) | `NoFormatViolation`, `NoRailOpenDuringAnswerOrFinish`, `HiddenThinkingNeverOpensRail`, deadlock-freedom | `StreamPrinterBroken.cfg` (exit 12: legacy `think_started` blocking second thinking rail) |

## Trace Conformance (`everystate conform`)

The Rust unit test suites directly emit JSONL traces from the pure Rust state machines
and check them against the `.tla` specs using `everystate conform`:

- `ds-engine`: `lane::tests::everystate_conform_scheduler_lane_trace` → `specs/SchedulerLane.tla`
- `ds-server`: `sse_fsm::tests::everystate_conform_responses_sse_trace` → `specs/ResponsesSse.tla`
- `ds-cli`: `ui::printer_fsm_tests::everystate_conform_stream_printer_trace` → `specs/StreamPrinter.tla`

## Bounds & Scope

Exhaustive verification covers finite small-model bounds (2–3 slots, 2–3 layers, 2 staging
banks, 4–6 KV blocks, up to 4 SSE output items per stream). Model checking proves design-level
interleaving safety and liveness within those bounds; numerical kernel parity and full-scale
GPU behavior are still gated separately by `./scripts/run_test_cycle.sh` and `evals/`.
