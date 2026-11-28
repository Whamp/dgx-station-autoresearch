# CPU/mock correctness diagnosis — 20261128-160029

- Mode: `cpu_mock_correctness_diagnosis` via `./scripts/run_test_cycle.sh --command` (300s cap; 0 GPU tests, 0 GPU allocations, no service touched).
- Build / workspace check: **pass** (`cargo check --workspace`, 7s).
- CPU/mock unit tests: **pass** (`29 passed, 0 failed`, 6s across `ds-arena`=3, `ds-cli`=14, `ds-config`=3, `ds-engine`=5, `ds-frontend`=2, `ds-server`=2).
- CUDA kernel tests: **not run** (explicit CPU/mock diagnosis scope; live GB300 HBM occupied).
- Single-stream TTFT / ITL / decode TPS / e2e TPS, concurrent aggregate & per-stream TPS/latency, SM103 kernel bandwidth/latency, register/spill/stall counters, reference-model numerical checks, output quality, and full-context KV validation: **not measured** (CPU/mock diagnosis only; mock mode does not validate native precision, real model quality, or full-context execution).
- Live GPU/service state (`2026-11-28T16:00:29Z`, read-only `nvidia-smi`):
  - GB300 (`GPU-266a22fe-380a-3200-afa4-40faf996ff4a`): `252,892 MiB` used / `256,703 MiB` total / `2,597 MiB` free.
  - Live occupant: PID `270902` (`/home/user/.cargo/bin/ds`) using `250,364 MiB`. Untouched.

## Audited hypotheses & narrow host-side fixes

1. **Disconnect cancellation (bug confirmed & fixed):**
   - `ds-server::stream_responses_sse` ignored `sse_tx.send(...)` errors and never watched `sse_tx.closed()`, so dropped SSE clients left the bridge task draining engine tokens until completion.
   - `ds-engine::scheduler` never checked `tx.is_closed()` before admitting waiting jobs or stepping active sequences (so cancelled requests leaked `seq_slot` + KV blocks through full prefill).
   - Fixed both; covered by `ds_server::tests::sse_client_disconnect_drops_engine_receiver` and `ds_engine::scheduler::tests::scheduler_cancels_dropped_receiver_and_frees_slot_for_next_request`.
2. **Per-request `temperature` / `top_p` batch semantics (bug confirmed & fixed):**
   - `ResponsesRequest.top_p` was dropped before `GenerationRequest` (hardcoded `0.95` in `scheduler.rs`), and `scheduler.rs` collapsed active temperatures via `max()` into a single scalar for `forward_real_step`, causing greedy (`0.0`) requests to inherit stochastic batchmates' temperature.
   - Fixed by threading `top_p` on `GenerationRequest` and passing per-sequence `temperatures`/`top_ps` into host-side `sample_batch_logits` (keeping the zero-copy GPU argmax fast path when all sequences in the batch are greedy); covered by `ds_engine::model::tests::sample_batch_logits_keeps_per_request_temperature_and_top_p`.
3. **`cached_tokens` accuracy in GB300 vs mock (bug confirmed & fixed):**
   - `Gb300Full` always starts at `pos=0, prefill_idx=0` without passing `kv_blocks` to GPU, yet reported `PagedKvAllocator` matched `cached_tokens > 0`.
   - Fixed via `effective_cached_tokens(EngineMode::Gb300Full, _) -> 0` while preserving `Mock` prefix matching until real GPU prefix-cache reuse is implemented; covered by `ds_engine::scheduler::tests::effective_cached_tokens_is_zero_for_gb300_full_and_matches_in_mock`.
4. **`seq_slot` reuse/reset & cache read-before-write (no bug in current `pos=0` serial prefill):**
   - Verified `window_kv` (`pos % 128`), `comp_kv_state`/`comp_sc_state` (`pos & 1`), `compress_kv`/`index_k` (`(pos+1)/ratio`), and `engram_hist`: all write before read when `pos` starts at `0` and advances by `1`. Zeroing all KV buffers on slot reuse is unnecessary today (future hazard only if `init_pos > 0` prefix skipping is later added). Covered by `ds_engine::model::tests::seq_slot_reuse_write_before_read_invariants_hold_from_pos_zero`.
5. **Actual allocated context vs advertised bounds (blocker confirmed; separately scoped):**
   - `ds-server` advertises `max_model_len = 1_048_576`, while `Gb300Full` `ScratchBuffers` allocates `max_seq_len = 8_192` (`compress_max_lens = [4096, 4096, 4096, 8192]`) and RoPE tables of length `32_768` with no GPU bounds check in `ds_norm_rope.cu` (OOB read at `pos >= 32_768`; silent compressed-KV drop at `pos >= 8_192`) and no request-length validation. Left as a separately scoped GPU memory-layout/context blocker per `AGENTS.md`.

- Receipt: `results/cycle-20261128-160029.json` (gitignored local result).
