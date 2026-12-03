# Autoresearch Cycle 20 — bit-exact warp GEMVs, DSpark weight deduplication, and global per-GPU expert knapsack

On `server60` with `Mix-128G`, Cycle 20 **beats all three Project Maya performance targets** while keeping exact checkpoint GGUF weights, native BF16 activations, `25.00 GiB` native BF16 compressed MLA KV (`8 × 1,048,576`-token slots), and zero register spills across all 1,236 GGUF, DFly2, and attention kernels:

| Target (`Mix-128G`, `server60`) | Project Maya baseline | Cycle 19 | **Cycle 20** | Margin vs Maya |
| --- | ---: | ---: | ---: | ---: |
| C=1 AR=1 decode (no draft) | 37.9 tok/s | 38.96 tok/s | **41.55 tok/s** (23.92 ms ITL) | **+9.6%** |
| C=1 DSpark K=5 decode | 48.1 tok/s | 45.94 tok/s | **48.86 tok/s** (108.14 ms p50) | **+1.6%** |
| C=1 DSpark K=4 decode | — | 43.56 tok/s | **46.70 tok/s** (98.59 ms p50) | — |
| 131,072-token cold prefill (128-chunk) | 1,821 tok/s | 2,393.54 tok/s | **2,465.20 tok/s** (53.17 s) | **+35.4%** |
| 131,072-token cold prefill (default 16-chunk) | 1,821 tok/s | 2,182.46 tok/s | **2,225.11 tok/s** (58.91 s) | **+22.2%** |
| 65,536-token cold prefill (64-chunk) | — | 2,471.45 tok/s | **2,482.43 tok/s** (26.40 s) | — |
| 32,768-token cold prefill | — | 2,253.34 tok/s | **2,307.12 tok/s** (14.20 s) | — |
| 16,384-token cold prefill | — | 2,166.74 tok/s | **2,196.90 tok/s** (7.46 s) | — |

## What changed

1. **Bit-exact zero-SMEM `Q5_K` warp subblock sum (`ExactWarpSubblockSum`) in `crates/ds-cuda/csrc/ds_gguf_gemm.cu`**:
   - Computes the exact IEEE-754 32-element subblock sum of `stage_compact_activation` inside the zero-shared-memory, zero-barrier `gguf_reordered_k_gemv` kernel using warp shuffles (`40–56` registers, `0` bytes shared memory, `0` spills).
   - Enabled by default (`DS_GGUF_EXACT_WARP_K_GEMV=1`, disabled by `DS_GGUF_EXACT_REF=1`) for `Q5_K` grouped `wo_a` (`m = 1, 4, 5, 6`) and `Q5_K` dense projections (`m = 4, 5, 6`).
   - Lifted AR=1 decode from `38.96 -> 40.54 tok/s` standalone before placement wins, with zero precision drift (`0.000000` delta vs Cycle 19 on all `EAR@10` scopes and identical DSpark acceptance `552 / 135`).
2. **Bit-exact zero-SMEM vectorized `Q6_K` direct GEMV in `crates/ds-cuda/csrc/ds_gguf_gemm.cu`**:
   - Replaced redundant shared-memory activation staging and block barriers in `Q6_K` `lm_head` (`M = 1, 4, 5, 6`) with `gguf_reordered_k_gemv<DS_GGUF_Q6_K>` using coalesced 9-lane `uint16_t` scale+`d` loads broadcast via `__shfl_sync` and 8-byte `float4` L1-cached BF16 activation loads (`40–56` registers, `0` bytes SMEM, `0` spills).
   - Preserves exact FP32 FMA order (`quant_dot4`), reducing both target `M=6` and draft `M=5` `lm_head` latency and cutting DSpark `draft_med` to `9.37 ms` and `verify_med` to `98.61 ms`.
3. **DSpark weight deduplication and GPU 3 head consolidation in `crates/ds-engine/src/model.rs`**:
   - Removed the duplicate `355.1 MiB` `embed` projection on GPU 0 (reusing the backbone's mapped `PinnedHostBuf` `pipeline.embed` for 5 draft tokens).
   - Removed the duplicate `517.8 MiB` `head` projection on GPU 2 and moved `markov_embed` (`63.1 MiB`), `markov_head` (`63.1 MiB`), `draft_logits` (`2.5 MiB`), and `draft_logits_batch` (`5.9 MiB`) from VRAM-constrained GPU 2 to GPU 3 (`GGUF_HEAD_GPU`). After `mtp.2` finishes on GPU 2, a `50 KiB` P2P copy hands `h_norm` to GPU 3 to run `pipeline.head` and the Markov step locally alongside `verify_gguf_speculation`.
4. **Global per-GPU expert knapsack and tightened reserve in `crates/ds-engine/src/model.rs`**:
   - Reads both backbone (`layers 0..40`) and DSpark MTP (`layers 40..43`) route frequency counts from `maya-ds4/expert-profile.bin` and packs all experts on each GPU jointly by expected per-step touch probability (`1 - (1 - top_k * p)^M`).
   - With default `DS_DSPARK_EXPERT_WEIGHT=1000.0`, all active DSpark experts (`116 / 99 / 74` on GPUs `0 / 1 / 2`) remain resident in VRAM while the `94` zero-count dead DSpark experts (`1.69 GiB`) move to mapped host DDR4, freeing VRAM for backbone routed experts.
   - Tightened `GGUF_EXPERT_RESERVE_BYTES` from `480 MiB` to `320 MiB`, raising resident backbone experts from `11,280 -> 11,777` (+497) in DSpark mode and `12,568 -> 12,675` (+107) in AR=1 mode while keeping `140–242 MiB` warm free VRAM on every GPU across `C=8` and `131K` workloads.

## Rejected trials recorded in Cycle 20

- **`warp_burst_load` inside `gguf_grouped_expert_kernel` (`trial1-k5`)**: Improved isolated mapped MoE microbenchmarks (`-13%` to `-27%`), but pushed `IQ1_S` `down` from `58 -> 94` registers (halving occupancy from `63.4% -> 33%`), regressing real DSpark K=5 from `45.94 -> 40.19 tok/s` (`verify_med 106.41 -> 121.30 ms`). Reverted cleanly.
- **`Q4_K` `ExactWarpSubblockSum` verify dispatch (`trial2-k5-q4`)**: Slower than `gguf_small_batch_mma_kernel<Q4_K>` at `M=6` (`verify_med 105.57 -> 110.97 ms`, `41.26 tok/s`) and shifted draft acceptance (`552 -> 547`). Removed cleanly.
- **Equal-weight (`DS_DSPARK_EXPERT_WEIGHT=1.0`) DSpark expert eviction (`trial3-k5`)**: Cut `verify_med` to `97.46 ms` (`12,075` backbone experts), but evicting active `18.8 MiB` MXFP4 draft experts raised `draft_med` from `9.50 -> 22.80 ms` (`44.13 tok/s` net). Switching to `DS_DSPARK_EXPERT_WEIGHT=1000.0` (evicting only zero-count dead DSpark experts) kept `draft_med = 9.37 ms` and `verify_med = 98.61 ms` (`48.86 tok/s`).

## Decode, concurrency, and long-context measurements

| Decode mode | Median tok/s | Median SSE ITL | First TTFT | Warm TTFT | Step medians |
| --- | ---: | ---: | ---: | ---: | --- |
| AR=1 (`trial4-ar1`) | **41.55** | **23.92 ms** | 499.58 ms | 328.80 ms | `decode_batched p50 = 24.09 ms` |
| AR=1 (`final-serving`) | **41.36** | **23.98 ms** | 505.74 ms | 327.88 ms | `decode_batched p50 = 24.25 ms` |
| DSpark K=4 (`final-k4`) | **46.70** | 0.029 ms | 523.17 ms | 354.18 ms | `decode_dspark_b1 p50 = 98.59 ms` |
| DSpark K=5 (`trial4-k5`) | **48.86** | 0.026 ms | 558.60 ms | 352.53 ms | `draft_med = 9.37 ms`, `verify_med = 98.61 ms`, `p50 = 108.14 ms` (`552 / 135` accepted) |

- **Concurrency (`final-serving`)**:
  - `C=4` sustained: **86.97 tok/s** aggregate decode (`80.25 tok/s` E2E, `22.69–32.42 tok/s` per stream, `291.3–1,245.4 ms` TTFT; up from Cycle 19's `83.59 / 77.33`).
  - `C=8` sustained: **82.91 tok/s** aggregate decode (`80.31 tok/s` E2E, `11.13–17.20 tok/s` per stream, `294.3–2,711.2 ms` TTFT; up from Cycle 19's `81.97 / 79.42`).
  - Pipelined steady decode (`decode_pipelined B=2`): **138.86 tok/s** (`14.40 ms` p50; up from `137.70 tok/s`).
- **Long context and KV capacity**:
  - Native BF16 compressed MLA KV: **`25.00 GiB`** allocated for **`8 × 1,048,576`-token** slots (16-token reference-counted pages, zero compression, zero silent truncation).
  - Warm VRAM headroom across `C=8`, `64K`, `131K`, and `DSpark K=5`: `222–242 MiB` free on GPUs 0–1 and `140–162 MiB` free on GPUs 2–3; `61–66 GiB` host DDR4 available.
  - Retrieval passed exact `47 / 47` at `4K`, `16K`, `32K` (restored `32,767` in `73.6 ms`), `64K` (restored `65,535` in `138.1 ms`), `131K` cold and restored (`131,071` in `271.2–288.9 ms`), and **`132,688`-token mapped tail** (`131,068` cached -> `47`).
  - 16K 112-token generation passed coherently at **38.00 tok/s** (up from `36.3 tok/s`).

## Numerical parity, quality, and formal verification gates

| EAR@10 scope (vs Cycle 18 `DS_GGUF_EXACT_REF=1`) | Positions | Fixed-router EAR@10 (gate `>= 0.99`) | Free-router EAR@10 (gate `>= 0.97`) |
| --- | ---: | ---: | ---: |
| `prefill` | 640 | **0.999554** | **0.993338** |
| `decode` | 640 | **0.999344** | **0.992181** |
| `verify` | 640 | **0.999353** | **0.992672** |
| `verify-six` | 640 | **0.999376** | **0.992233** |

All four `EAR@10` scores match Cycle 18/19 to six decimal places.

| Gate | Result |
| --- | --- |
| 4K serial-vs-rolling prefill parity (`final-parity`) | **PASS** — `0.000000000` max absolute logit error |
| Real-weight CUDA tests (`final-cuda`) | **PASS** — 2 passed, 0 failed |
| Workspace tests, default logging, `--test-threads=1` (`final-workspace`) | **PASS** — 163 passed, 0 failed, 7 ignored |
| TLA+ formal models (`formal`) | **PASS** — all 21 configurations (including 4 liveness) + 28 broken mutations verified |
| Bounded mock cycle (`final-mock`) | **PASS** |
| Bounded rig cycle (`final-rig`) | **PASS** — Python Fibonacci(10) = `55`, Ruby 100×100 Game of Life (`44` lines, `2,014` tokens, `alive = [5062, 2726, 2555]`) |
| Two-turn tool round trip, SSE cancellation, stochastic sampling (`final-serving`) | **PASS** — Turn 2 reused `7,990` tokens and returned `47` at `41.39 tok/s` |
| Ampere `sm_86` compiler resources (`ptxas-final.log`) | **PASS** — `0` register spills across `1,203` GGUF, `7` DFly2, and `26` attention/MLA kernel entries |
| Handback GPU state (`nvidia-smi`) | All 4× RTX 3090 GPUs idle (`1 / 1 / 17 / 1 MiB` used, no compute processes) |

## Reproduction

All runs used `./models/deepseek-4.1-flash-1017` (`Mix-128G`), fixed `server60` GPU UUID order, and `./scripts/run_test_cycle.sh` under `MAX_CYCLE_SECONDS=300` from base revision `82e4851`. Set `DS_GGUF_EXACT_REF=1` to restore exact reference kernels, `DS_GGUF_GLOBAL_KNAPSACK=0` to restore per-layer expert budgeting, or `DS_GGUF_PREFILL_CHUNKS=128` for 128-chunk rolling 131K prefill.
