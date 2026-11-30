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
| `PrefixCacheThinking.tla` | `crates/ds-frontend/src/template.rs` (`format_deepseek_v41_prompt`), `crates/ds-engine/src/scheduler.rs` (`save_prefix_snapshot`), `crates/ds-engine/src/model.rs` (`restore_prefix_snapshot`) | `CachedPrefixExactMatch`, `EvenAlignedPartialRestore`, `NeverMissPriorPromptOnNextTurn`, `ToolContinuationHitsPostDecode`, `PreThinkSnapStopsBeforeThink`, deadlock-freedom | `PrefixCacheThinkingBrokenSnap.cfg` (exit 12: caching `<think>` at `plen` instead of `plen - 1`), `PrefixCacheThinkingBrokenEvict.cfg` (exit 12: overwriting pre-`<think>` snapshot with post-decode snapshot loses odd-boundary hit on Turn 3) |
| `ChatCompletionsSse.tla` | `crates/ds-server/src/chat.rs` (`stream_chat_completion_sse`, `StopSequenceMatcher`) | `RoleChunkFirst`, `FinishReasonSound`, `UsageChunkContract`, `DoneOnlyAfterTerminalFinish`, `EngineRxClosedAtTerminal`, deadlock-freedom | `ChatCompletionsSseBroken.cfg` (exit 12: emitting usage chunk when `include_usage = FALSE`) |
| `HttpApiSurface.tla` | `crates/ds-server/src/{lib,chat,bootstrap}.rs` (all 9 routes, admission validation, HTTP metrics middleware, `SIGHUP` graceful drain) | `HttpMetricsExactAccounting`, `InFlightBoundedAndClean`, `InvalidRequestNeverEntersEngine`, `UsageBoundsExact`, `GracefulReloadNeverDropsActiveStream`, plus `DrainingAlwaysCompletesReload` liveness | `HttpApiSurfaceBrokenReload.cfg` (exit 12: forced `SIGHUP` exec while `inFlight > 0`), `HttpApiSurfaceBrokenValidation.cfg` (exit 12: admitting invalid request to engine) |
| `KvCachePool.tla` | `crates/ds-engine/src/{kv_block,kv_cache}.rs` (`PagedKvAllocator`, `IntrusiveFreeList`) | `NeverEvictPinned`, `FreeListUnique`, `FreeListMatchesZeroRef`, `BlockConservation`, `SeqRefCountsExact`, `HashIndexExact`, deadlock-freedom | `KvCachePoolBrokenEvictPinned.cfg` (exit 12: evicting a `refCount > 0` pinned block), `KvCachePoolBrokenStaleHash.cfg` (exit 12: leaving stale prefix hash in `hashIndex` after LRU recycle) |

## Trace Conformance (`everystate conform`)

The Rust unit test suites directly emit JSONL traces from the pure Rust state machines
and check them against the `.tla` specs using `everystate conform`:

- `ds-frontend`: `template::tests::everystate_conform_prefix_cache_thinking_trace` → `specs/PrefixCacheThinking.tla`
- `ds-engine`: `lane::tests::everystate_conform_scheduler_lane_trace` → `specs/SchedulerLane.tla`
- `ds-engine`: `kv_cache::tests::everystate_conform_kv_cache_pool_trace` → `specs/KvCachePool.tla`
- `ds-server`: `sse_fsm::tests::everystate_conform_responses_sse_trace` → `specs/ResponsesSse.tla`
- `ds-server`: `tests::everystate_conform_chat_completions_sse_trace` → `specs/ChatCompletionsSse.tla`
- `ds-server`: `tests::everystate_conform_http_api_surface_trace` → `specs/HttpApiSurface.tla`
- `ds-cli`: `ui::printer_fsm_tests::everystate_conform_stream_printer_trace` → `specs/StreamPrinter.tla`

## Bounds & Scope

Exhaustive verification covers finite small-model bounds (2–3 slots, 2–3 layers, 2 staging
banks, 4–6 KV blocks, up to 4 SSE output items per stream). Model checking proves design-level
interleaving safety and liveness within those bounds; numerical kernel parity and full-scale
GPU behavior are still gated separately by `./scripts/run_test_cycle.sh` and `evals/`.
