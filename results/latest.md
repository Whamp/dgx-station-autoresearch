# CPU/mock correctness diagnosis — 20261128-161000

- Mode: `cpu_mock_correctness_diagnosis` via `./scripts/run_test_cycle.sh --command` (300s cap; 0 GPU tests, 0 GPU allocations, no service touched).
- Build / workspace check + CPU/mock unit tests: **pass** (`cargo test -p ds-engine -p ds-server -p ds-frontend -p ds-config -p ds-arena -p ds-cli -- --nocapture && cargo check --workspace`, **5s** elapsed; **31 passed, 0 failed**: `ds-arena`=3, `ds-cli`=14, `ds-config`=3, `ds-engine`=7, `ds-frontend`=2, `ds-server`=2).
- CUDA kernel tests: **not run** (explicit CPU/mock diagnosis scope; live GB300 HBM occupied).
- Single-stream TTFT / ITL / decode TPS / e2e TPS, concurrent aggregate & per-stream TPS/latency, SM103 kernel bandwidth/latency, register/spill/stall counters, reference-model numerical checks, output quality, and full-context KV validation: **not measured** (CPU/mock diagnosis only; mock mode does not validate native precision, real model quality, or full-context execution).
- Live GPU/service state (`2026-11-28T16:05:07Z`, read-only `nvidia-smi`):
  - GB300 (`GPU-266a22fe-380a-3200-afa4-40faf996ff4a`): `252,892 MiB` used / `256,703 MiB` total / `2,597 MiB` free.
  - Live occupant: PID `270902` (`/home/user/.cargo/bin/ds`) using `250,364 MiB`. Untouched.

## Audited hypotheses & narrow host-side fixes

1. **Disconnect cancellation (bug confirmed & fixed):**
   - `ds-server::stream_responses_sse` ignored `sse_tx.send(...)` errors and never watched `sse_tx.closed()`, so dropped SSE clients left the bridge task draining engine tokens until completion.
   - `ds-engine::scheduler` never pruned closed waiting jobs while the batch was full and never checked `tx.is_closed()` on active prefilling sequences.
   - Fixed both; covered by `ds_server::tests::sse_client_disconnect_drops_engine_receiver_while_idle_in_prefill` (using an in-memory tokenizer fixture and dropping after consuming initial lifecycle events) and `ds_engine::scheduler::tests::scheduler_prunes_cancelled_waiting_and_active_reclaiming_slots_and_kv`.
2. **Per-request `temperature` / `top_p` & concurrent batch token delivery (bugs confirmed & fixed):**
   - `ResponsesRequest.top_p` was dropped before `GenerationRequest` (hardcoded `0.95` in `scheduler.rs`), `scheduler.rs` collapsed active temperatures via `max()`, `sample_top_p` truncated at 256 candidates and clamped `top_p >= 0.01`, `forward_real_step` used exact-length `copy_to_host` on partially occupied batches against a `max_batch * vocab` device buffer, and the scheduler's token-delivery loop read `toks[i]` after `active.swap_remove(i)` could move a batchmate into index `i`.
   - Fixed all five host-side:
     - Exercised by CPU unit tests: exact full-distribution `sample_top_p` (`ds_engine::model::tests::sample_top_p_honors_small_and_full_nucleus_boundaries`), per-sequence `sample_batch_logits` (`ds_engine::model::tests::sample_batch_logits_keeps_per_request_temperature_and_top_p`), and reverse-order `deliver_step_and_retire` (`ds_engine::scheduler::tests::deliver_step_and_retire_preserves_token_index_when_first_row_finishes`).
     - Verified by inspection, not exercised (no GPU run): synchronous `DeviceBuf::copy_prefix_to_host` D2H transfer and the all-greedy GPU `out_ids` fast path in `forward_real_step`.
3. **`cached_tokens` accuracy in GB300 vs mock (bug confirmed & fixed):**
   - `Gb300Full` always starts at `pos=0, prefill_idx=0` without passing `kv_blocks` to GPU, yet reported `PagedKvAllocator` matched `cached_tokens > 0`.
   - Fixed via `effective_cached_tokens(EngineMode::Gb300Full, _) -> 0` while preserving `Mock` prefix matching until real GPU prefix-cache reuse is implemented; covered by `ds_engine::scheduler::tests::effective_cached_tokens_is_zero_for_gb300_full_and_matches_in_mock`.
4. **`seq_slot` reuse/reset & cache read-before-write (no bug in current `pos=0` serial prefill):**
   - Index write-before-read invariants for `window_kv` (`pos % 128`), `comp_kv_state`/`comp_sc_state` (`pos & 1`), and `compress_kv`/`index_k` (`(pos+1)/ratio`) are checked on CPU by `ds_engine::model::tests::seq_slot_reuse_write_before_read_invariants_hold_from_pos_zero`; `engram_hist` reset (`crates/ds-engine/src/scheduler.rs:241`) and GPU kernel execution are **verified by inspection, not exercised**. Zeroing all KV buffers on slot reuse is unnecessary today (future hazard only if `init_pos > 0` prefix skipping is later added).
5. **Actual allocated context vs advertised bounds (blocker confirmed; separately scoped):**
   - `ds-server` advertises `max_model_len = 1_048_576`, while `Gb300Full` `ScratchBuffers` allocates `max_seq_len = 8_192` (`compress_max_lens = [4096, 4096, 4096, 8192]`) and RoPE tables of length `32_768` with no GPU bounds check in `ds_norm_rope.cu` (OOB read at `pos >= 32_768`; silent compressed-KV drop at `pos >= 8_192`) and no request-length validation. Left as a separately scoped GPU memory-layout/context blocker per `AGENTS.md`.

- Receipt: `results/cycle-20261128-161000.json` (gitignored local result; prior cycle preserved at `results/cycle-20261128-160507.json`).
