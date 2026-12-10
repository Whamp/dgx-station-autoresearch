# Formal State-Machine Specs (`everystate` / TLA+)

This directory holds executable TLA+ specifications verified with
[`everystate`](https://github.com/mattzcarey/everystate) (`cargo install everystate`),
covering the core concurrent GPU, scheduling, streaming-API, and CLI state machines.

## Run the checks

```bash
# Check 27 configurations, including 4 liveness checks, and 44 broken mutations.
just verify-specs

# Run Rust trace-conformance tests (`everystate conform` inside `cargo test`):
just test-conform
```

## Specs and code mapping

| Spec | Implementation | Promises verified | Broken-mutation check |
| --- | --- | --- | --- |
| `RigEngine.tla` | `crates/ds-engine/src/model/prefill.rs`, `model.rs` and `model/pipeline.rs` (prefill, staging banks, lane handoff) | VRAM reserve, safe cold-expert staging, race-free lane switching, Engram epoch agreement, prefill and drain liveness | `RigEngineDeadlock.cfg` (exit 11, unbacked KV overflow exhausts VRAM), `RigEngineCurrent.cfg` (exit 12, early bank reuse violates an invariant) |
| `GgufPrefillHandoff.tla` | `crates/ds-engine/src/model/layer.rs` and `model/pipeline.rs` (CUDA prefill waves and chunk-level Engram flags) | Causal stage input, unread stage output, rolling KV capture before reuse, and Engram publication before each chunk consumes it | `GgufPrefillHandoffBrokenOverwrite.cfg`, `GgufPrefillHandoffBrokenIngress.cfg`, `GgufPrefillHandoffBrokenWindow.cfg`, and `GgufPrefillHandoffBrokenEngram.cfg` (exit 12) |
| `GgufPrefillKv.tla` | `crates/ds-engine/src/model/layer.rs` (compressed KV and index-key row copies, packed or BF16) | Mapped data is published before copying and each device view is read before reuse | `GgufPrefillKvBrokenPublish.cfg`, `GgufPrefillKvBrokenOverwrite.cfg` (exit 12) |
| `GgufGpuExpertStage.tla` | `crates/ds-cuda/csrc/ds_gguf_gemm.cu` (GPU route selection and expert staging) | Both routed MMA kernels see the current packed weights and the scratch survives until down projection completes | `GgufGpuExpertStageBrokenCopy.cfg`, `GgufGpuExpertStageBrokenReuse.cfg` (exit 12) |
| `GgufDecodeRing.tla` | `crates/ds-cuda/csrc/ds_gguf_gemm.cu` (per-layer decode expert-reuse ring: `stage_iq3_decode_plan`, `stage_iq3_decode_copy`, `start_ev`/`done_ev` ordering) | Cold-expert compute reads only slots that hold its expert's bytes, ring metadata matches slot bytes between steps (so hits are never stale), across hits, misses, the shared buffer and host fallback | `GgufDecodeRingBrokenStart.cfg` (stage skips `start_ev`, overwrites a slot the previous step still reads), `GgufDecodeRingBrokenDone.cfg` (compute skips `done_ev`), `GgufDecodeRingBrokenUsed.cfg` (a miss evicts a slot used this step) (exit 12) |
| `GgufLiveExperts.tla` | GGUF decode promotion in `model/live_experts.rs` | Active descriptors reference completed copies. A decode finishes before its resident slot becomes spare. | `GgufLiveExpertsBrokenEarlyPublish.cfg` |
| `GgufColdSlabs.tla` | `crates/ds-engine/src/model.rs` (packed cold expert banks) | Read after DMA completion and wait for all layer use before overwriting a bank. Checked with one and two banks | `GgufColdSlabsBrokenOverwrite.cfg` (exit 12) |
| `PrefixChunkCharge.tla` | Host snapshot accounting in `model/prefix_budget.rs` | Two histories own one four-byte chunk. Each pays for its private bytes, and the backing stays charged until the last owner leaves. | `PrefixChunkChargeBrokenDouble.cfg`, `PrefixChunkChargeBrokenDrop.cfg` |
| `PrefillPriority.tla` | `crates/ds-engine/src/lane.rs` | Each pending short or long class gets a prefill turn within two selections | `PrefillPriorityBrokenRotation.cfg` |
| `SchedulerLane.tla` | `crates/ds-engine/src/lane.rs`, `crates/ds-engine/src/scheduler.rs`, `crates/ds-engine/src/kv_block.rs` | `KvAccountingExact`, `NoDecodeStarvation`, `DsparkSyncSoundness`, `CleanIdleSlots`, deadlock-freedom | `SchedulerLaneBroken.cfg` (exit 12: KV reservation leak on abort), `SchedulerLaneBrokenPairSeed.cfg` (paired verification with one stale draft seed), `SchedulerLaneBrokenPipelineSeed.cfg` (target-only pipeline omits a required draft KV update) |
| `ResponsesSse.tla` | `crates/ds-server/src/sse_fsm.rs`, `crates/ds-server/src/lib.rs` (`stream_responses_sse`) | `SingleOpenItem`, `NoEmitAfterTerminal`, `AllItemsClosedOnTerminal`, `IndexAccounting`, exact wire `seqNum`, deadlock-freedom | `ResponsesSseBroken.cfg` (exit 12: legacy dual-open reasoning + message item bug) |
| `StreamPrinter.tla` | `crates/ds-cli/src/ui.rs` (`printer_fsm`, `StreamPrinter`) | `NoFormatViolation`, `NoRailOpenDuringAnswerOrFinish`, `HiddenThinkingNeverOpensRail`, deadlock-freedom | `StreamPrinterBroken.cfg` (exit 12: legacy `think_started` blocking second thinking rail) |
| `PromptLogits.tla` | Complete short text prompt snapshots in `model/prefix_cache.rs` and `scheduler.rs` | Only identical tokens restore the saved distribution. Sampling uses the current draw. Drafted hits require seeded rings, and new copies require host headroom. | `PromptLogitsBrokenPrefix.cfg`, `PromptLogitsBrokenDraw.cfg`, `PromptLogitsBrokenSeed.cfg`, `PromptLogitsBrokenBudget.cfg` |
| `PrefixCacheThinking.tla` | `crates/ds-frontend/src/template.rs` (`format_deepseek_v41_prompt`), `crates/ds-engine/src/scheduler.rs` (`save_prefix_snapshot`), `crates/ds-engine/src/model/prefix_cache.rs` (`restore_prefix_snapshot`) | `CachedPrefixExactMatch`, `EvenAlignedPartialRestore`, `NeverMissPriorPromptOnNextTurn`, `ToolContinuationHitsPostDecode`, `PreThinkSnapStopsBeforeThink`, deadlock-freedom | `PrefixCacheThinkingBrokenSnap.cfg` (exit 12: caching `<think>` at `plen` instead of `plen - 1`), `PrefixCacheThinkingBrokenEvict.cfg` (exit 12: overwriting pre-`<think>` snapshot with post-decode snapshot loses odd-boundary hit on Turn 3) |
| `ChatCompletionsSse.tla` | `crates/ds-server/src/chat.rs` (`stream_chat_completion_sse`, `StopSequenceMatcher`) | `RoleChunkFirst`, `FinishReasonSound`, `UsageChunkContract`, `DoneOnlyAfterTerminalFinish`, `EngineRxClosedAtTerminal`, deadlock-freedom | `ChatCompletionsSseBroken.cfg` (exit 12: emitting usage chunk when `include_usage = FALSE`) |
| `HttpApiSurface.tla` | `crates/ds-server/src/{lib,chat,bootstrap}.rs` (all 9 routes, admission validation, HTTP metrics middleware, `SIGHUP` graceful drain) | `HttpMetricsExactAccounting`, `InFlightBoundedAndClean`, `InvalidRequestNeverEntersEngine`, `UsageBoundsExact`, `GracefulReloadNeverDropsActiveStream`, plus `DrainingAlwaysCompletesReload` liveness | `HttpApiSurfaceBrokenReload.cfg` (exit 12: forced `SIGHUP` exec while `inFlight > 0`), `HttpApiSurfaceBrokenValidation.cfg` (exit 12: admitting invalid request to engine) |
| `KvCachePool.tla` | `crates/ds-engine/src/{kv_block,kv_cache}.rs` (`PagedKvAllocator`, `IntrusiveFreeList`) | `NeverEvictPinned`, `FreeListUnique`, `FreeListMatchesZeroRef`, `BlockConservation`, `SeqRefCountsExact`, `HashIndexExact`, deadlock-freedom | `KvCachePoolBrokenEvictPinned.cfg` (exit 12: evicting a `refCount > 0` pinned block), `KvCachePoolBrokenStaleHash.cfg` (exit 12: leaving stale prefix hash in `hashIndex` after LRU recycle) |
| `ExpertHotSwap.tla` | `crates/ds-engine/src/model/decode.rs` (`step_async_hot_swap`, `commit_completed_hot_swaps`, `ds_patch_expert_tables`, lazy spare UVA packing) | `EveryExpertAlwaysValidPtr`, `EvictedExpertAlwaysBackedInUva`, `SpareUvaSlotsNeverOverflow`, `HbmMaskMatchesTable`, `WarmupNeverSwaps`, plus `PendingSwapAlwaysCommits` liveness | `ExpertHotSwapBrokenPatchOrder.cfg` (exit 12: starting H2D DMA before patching evicted expert to UVA), `ExpertHotSwapBrokenNoLazyBack.cfg` (exit 12: evicting unbacked hot expert without lazy UVA pack) |
| `DsmlParser.tla` | `crates/ds-frontend/src/parser.rs` (`DeepSeekV41OutputParser`), `crates/ds-frontend/src/tool_recovery.rs` (plain-text tool calls) | `ReasoningClosedBeforeTextOrTool`, `ChatModeNeverEmitsReasoning`, `NoDroppedInvokeAtEof`, `CleanTerminalBuffer`, `HeldTextNotDuplicated`, `HeldTextNotLost`, deadlock-freedom | `DsmlParserBrokenEof.cfg` (exit 12: dropping final `<｜DSML｜ invoke>` at EOF without `</｜DSML｜ calls>`); `DsmlParserBrokenLeak.cfg` (exit 12: streaming held text that is later recovered as a tool call) |
| `IdleWarmup.tla` | `crates/ds-engine/src/scheduler.rs` and `model/warmup.rs` (`idle_warmup_queue`, `warmup_next_idle_task`, `in_warmup`) | `RequestPreemptsWarmup`, `Slot0CleanBeforeServe`, `WarmupQueueBounded`, plus `AllRequestsAlwaysComplete` & `WarmupDrainsWhenIdle` liveness | `IdleWarmupBrokenNoPreempt.cfg` (exit 12: running warmup ahead of waiting requests), `IdleWarmupBrokenDirtySlot0.cfg` (exit 12: serving real request with dirty warmup slot 0) |
| `KvHostPin.tla` | `crates/ds-engine/src/model/kv_host.rs` (`reserve_slot_kv`, `pin_kv_rows`) and `scheduler.rs` (`admit_waiting_sequences_with_limit`) | `RamBound` (pinned KV plus RAM snapshots fit the budget), `GpuReadsPinnedRows`, `SnapshotsReadPinnedRows` (a post-decode snapshot is copied before admission can release its slot) | `KvHostPinBrokenEarlyAdmit.cfg` (admission runs before a finished slot's snapshot copy and releases its rows), `KvHostPinBrokenNoPin.cfg` (admission skips pinning) (exit 12) |
| `VisionCache.tla` | `crates/ds-engine/src/vision.rs` (scratch arena and encoded-image cache) | Bounded cache, unique keys, exclusive/reset scratch arena, valid pinned image handles | `VisionCacheBrokenCap.cfg` and `VisionCacheBrokenArena.cfg` (exit 12) |

## Trace Conformance (`everystate conform`)

Run the Rust trace-conformance tests with `just test-conform`. The tests feed JSONL traces to
`everystate conform` and check the transitions against their specs.

- `ds-frontend`: `template::tests::everystate_conform_prefix_cache_thinking_trace` → `specs/PrefixCacheThinking.tla`
- `ds-frontend`: `parser::tests::everystate_conform_dsml_parser_trace` → `specs/DsmlParser.tla`
- `ds-engine`: `model::tests::everystate_conform_rig_engine` → `specs/RigEngine.tla`
- `ds-engine`: `model::tests::everystate_conform_gguf_prefill_handoff` → `specs/GgufPrefillHandoff.tla`
- `ds-engine`: `model::tests::everystate_conform_gguf_prefill_kv` → `specs/GgufPrefillKv.tla`
- `ds-engine`: `model::tests::everystate_conform_gguf_gpu_expert_stage` → `specs/GgufGpuExpertStage.tla`
- `ds-engine`: `model::live_experts::tests::everystate_conform_gguf_live_experts` → `specs/GgufLiveExperts.tla`
- `ds-engine`: `model::tests::everystate_conform_gguf_cold_slabs` → `specs/GgufColdSlabs.tla`
- `ds-engine`: `vision::tests::everystate_conform_vision_cache_trace` → `specs/VisionCache.tla`
- `ds-engine`: `model::prefix_budget::tests::everystate_conform_prefix_chunk_charge` → `specs/PrefixChunkCharge.tla`
- `ds-engine`: `lane::tests::everystate_conform_prefill_priority` → `specs/PrefillPriority.tla`
- `ds-engine`: `lane::tests::everystate_conform_scheduler_lane_trace` → `specs/SchedulerLane.tla`
- `ds-engine`: `kv_cache::tests::everystate_conform_kv_cache_pool_trace` → `specs/KvCachePool.tla`
- `ds-engine`: `scheduler::tests::everystate_conform_kv_host_pin_trace` → `specs/KvHostPin.tla`
- `ds-engine`: `scheduler::tests::everystate_conform_expert_hot_swap_trace` → `specs/ExpertHotSwap.tla`
- `ds-engine`: `scheduler::tests::everystate_conform_idle_warmup_trace` → `specs/IdleWarmup.tla`
- `ds-server`: `sse_fsm::tests::everystate_conform_responses_sse_trace` → `specs/ResponsesSse.tla`
- `ds-server`: `tests::everystate_conform_chat_completions_sse_trace` → `specs/ChatCompletionsSse.tla`
- `ds-server`: `tests::everystate_conform_http_api_surface_trace` → `specs/HttpApiSurface.tla`
- `ds-cli`: `ui::printer_fsm_tests::everystate_conform_stream_printer_trace` → `specs/StreamPrinter.tla`

`GgufDecodeRing.tla` has no trace test yet: its plan logic runs inside a CUDA kernel, so a
Rust-side trace would only restate the spec. Checking it needs a device-side trace of real plans.

## Bounds and scope

Exhaustive verification covers finite small-model bounds (2–3 engine slots, 2–3 layers,
and 2 staging banks). `RigEngine` represents the four GPUs through abstract VRAM
headroom and models pinned DDR4 as backing for overflow KV. The Engram epoch models
the completion signal from the NVMe/host staging path. This model checks the protocol
within those bounds. PCIe transfer behavior, numerical kernel parity, full-length KV,
and C=8 throughput require real execution through `./scripts/run_test_cycle.sh` and `evals/`.
