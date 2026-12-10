# Hawkeye hardware-aware kernel optimization on SM86

This note distills the practical lessons from
*Hawkeye: Hardware-Aware GPU Kernel Optimization with Minimal Supervision*
(Tschand et al., 2026;
[AlphaXiv overview](https://www.alphaxiv.org/overview/2608.hawkeye-hardware-aware-gpu-kernel-optimizationv1))
and maps them to this repository's native CUDA (`sm_86`, 4× RTX 3090) inference
engine for DeepSeek-V4.1-Flash-1017 GGUFs.

## Why agents plateau on GPU kernels

Hawkeye benchmarked frontier coding agents across four GPU architectures
(Ampere, Hopper, Blackwell, AMD MI350) under six context strategies and found
that failures fall into three repeatable clusters:

1. **Missing algorithm structure (Cluster 1).** High-level DSL references or
   finished production kernels (CUTLASS, Composable Kernel, inlined GEMMs)
   entangle algorithm, tile geometry, and hardware primitives. Agents either
   emit scalar loops that leave hardware idle or cannot decompose the exemplar
   onto a new kernel.
2. **Missing API ground truth (Cluster 2).** Dumping raw PTX manuals or broad
   ISA docs floods the context window (context pollution), causes string-match
   retrieval to anchor on wrong chapters, and leads agents to hallucinate
   intrinsics or register layouts from prose.
3. **Missing composition patterns (Cluster 3).** Standalone PTX wrappers give
   valid syntax in isolation, yet agents still fail to stack coupled primitives
   (for example, async copy + swizzled shared memory + `ldmatrix` + `mma.sync`)
   and settle for a slow, partial implementation.

## The Hawkeye pattern

Hawkeye keeps agent context in the productive ~10–20K-token sweet spot by
organizing architecture knowledge as a **10-row taxonomy of recurring
optimization strategies** plus a **kernel pool** of previously verified kernels
for the same GPU. Each taxonomy cell ships four load-bearing artifacts:

1. **Naive baseline (`naive_kernel.cu`).** Intentionally omits the target
   hardware feature so the target profiling counter sits at its floor and is
   easy to read.
2. **Minimal expert reference (`optimized_kernel.cu`).** Executable ground-truth
   syntax that agents can inspect, invoke, or lift fragments from without
   reverse-engineering a giant production library.
3. **Metric spec (`config.json`).** Pairs the optimization to the exact
   hardware counter(s) and direction (`higher_is_better` / `lower_is_better`)
   that prove the targeted unit actually engaged.
4. **Protocol guide (`guide.md`).** Concise invariants that syntax alone does
   not encode (swizzle stride, barrier parity, wait-group depth, lane mapping,
   and cross-precision cascades).

Across workloads on one architecture, 80–90% of a fast kernel is a shared
hardware substrate drawn from these cells, with only a thin workload-specific
layer on top.

## Mapping the 10-strategy taxonomy to Gargantua (`sm_86`)

Ampere (`sm_86`, RTX 3090) supports `mma.sync`, `ldmatrix`, and `cp.async`,
but does **not** have Hopper/Blackwell TMA, WGMMA, `tcgen05`, TMEM, or native
FP8/FP4 Tensor Cores. On Gargantua, our precision axis is native GGUF
dequant-fused compute (BF16/FP32 accumulation) across four PCIe Gen4 ×16 GPUs.

| # | Hawkeye strategy | SM86 (`sm_86`) primitive | Verification counters (NCU + static SASS) | Repo exemplars and Gargantua focus |
| --- | --- | --- | --- | --- |
| 1 | **MMA Unit** | `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` + `ldmatrix.sync.aligned.m8n8.x4/.x2/.trans` | NCU: `sm__pipe_tensor_op_hmma_cycles_active`, `sm__inst_executed_pipe_tensor_op_hmma` (higher); SASS: `MMA`, `LDSM` | [`ds_attention.cu`](../../crates/ds-cuda/csrc/ds_attention.cu) (`mla_ldmatrix_x4`, `mla_ldmatrix_x4_trans`), [`ds_gguf_gemm.cu`](../../crates/ds-cuda/csrc/ds_gguf_gemm.cu) (`load_mma_weight_fragment`, `accumulate_gguf_mma`). Use for prefill, MLA, and grouped verify batches (`K=5`, `C=2`/`C=4`). |
| 2 | **Quantized Precision** | On-the-fly GGUF unpack (`IQ1_S`, `IQ1_M`, `IQ2_*`, `IQ3_*`, `Q4_K`–`Q8_0`, DSpark `MXFP4`) into BF16/FP32 with FP32 subblock scales applied outside the integer dot | NCU: `dram__throughput`, `sm__pipe_tensor_op_hmma_cycles_active`; exact-ref parity + `EAR@10` | [`ds_gguf_gemm.cu`](../../crates/ds-cuda/csrc/ds_gguf_gemm.cu) (`gguf_small_batch_mma_dot`). Treat quant changes as a **coupled cascade** across unpack stride, SMEM swizzle stride, K-tile step, and epilogue scaling. |
| 3 | **Shared Memory Layout** | XOR bank swizzle matching `ldmatrix` bank groups (e.g., `column = half ^ ((row & 4) >> 2)` or `s32/s64/s256`) | NCU: `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum`, `..._op_st.sum` (lower) | [`ds_gguf_gemm.cu`](../../crates/ds-cuda/csrc/ds_gguf_gemm.cu) (`MmaIq1Tile` XOR swizzle), [`ds_attention.cu`](../../crates/ds-cuda/csrc/ds_attention.cu) (`mla_swizzle_sf_idx`). |
| 4 | **Vectorized Memory** | 128-bit `uint4` loads/stores (`__ldg`, alignment guards) and grid-stride loops | NCU: `dram__throughput.avg.pct_of_peak_sustained_elapsed` (higher), global load sectors per request (lower); SASS: fewer `LDG`/`STG`, `LDS128` | [`ds_attention.cu`](../../crates/ds-cuda/csrc/ds_attention.cu) (`2 × uint4` per lane for `D=512`), [`ds_gguf_gemm.cu`](../../crates/ds-cuda/csrc/ds_gguf_gemm.cu) (`uint4` activation and codebook loads). Critical for bandwidth-bound decode. |
| 5 | **Async Pipeline** | 2- or 3-stage `cp.async.ca.shared.global.L2::256B` + `cp.async.commit_group` + `cp.async.wait_group N` | NCU: `dram__throughput` (higher), `smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct` (lower); SASS: `LDGSTS`, `copyBarrier` | [`ds_attention.cu`](../../crates/ds-cuda/csrc/ds_attention.cu) (`mla_cp_async_16`, double-buffered KV tiles). High-leverage target for decode/verify MoE paths where Cycle 31 NCU showed 53.4% `long_scoreboard` stalls on weight loads. |
| 6 | **Producer / Consumer** | Software warp specialization: loader warp(s) issue `cp.async` into multi-stage SMEM while compute warps run `ldmatrix`/`mma.sync` | NCU: `dram__throughput` (higher), `smsp__warp_issue_stalled_barrier` vs `long_scoreboard` | Only keep when paired with a multi-stage buffer (≥ 2–3 stages). Hawkeye observed ~2× regressions from producer/consumer splits without sufficient ring depth. |
| 7 | **Epilogue Pipeline** | Fuse scaling, clamping, SwiGLU, and BF16 conversion directly in FP32 accumulator registers before global store; avoid SMEM materialization between chained stages | NCU: `dram__bytes_write.sum` (lower), `dram__throughput` (higher) | [`ds_gguf_gemm.cu`](../../crates/ds-cuda/csrc/ds_gguf_gemm.cu) fused gate/up + SwiGLU + BF16 store. In Hawkeye's Ampere Linear Attention run, register-chaining instead of SMEM staging more than doubled throughput (45.0 → 99.3 TFLOPS). |
| 8 | **Warp Reduction** | Hierarchical `__shfl_down_sync` / `__shfl_xor_sync` (4-, 8-, or 32-lane sub-warp reductions matching lane-to-row ownership) instead of SMEM or global atomics | NCU: warp execution efficiency (higher); SASS: `SHFL`, fewer `BAR`/`LDS`/`STS` | [`ds_gguf_gemm.cu`](../../crates/ds-cuda/csrc/ds_gguf_gemm.cu) (4-lane and 32-lane shuffle reductions, route-ordered 6-expert combine), [`ds_attention.cu`](../../crates/ds-cuda/csrc/ds_attention.cu) (online softmax shuffles). |
| 9 | **Multi-Unit Coordination** | Cooperative grid sync (`grid_sync()`) / split-K L2 partial-sum reuse, plus Gargantua's 4-GPU PCIe Gen4 ×16 P2P activation transfers and pinned-host expert DMA overlap | NCU: `lts__t_sector_hit_rate.pct` (higher); stream/event overlap timings | Overlap host-resident expert staging and inter-GPU P2P with independent compute across the four Gen4 ×16 links. |
| 10 | **Persistent Scheduling** | L2-friendly `blockIdx` tile swizzling (`SWIZZLE_GROUP`), persistent CTA work loops, and heavy-first chunk ordering (e.g., reversed causal chunks to eliminate tail stragglers) | NCU: `lts__t_sector_hit_rate.pct` (higher), `sm__throughput` (higher), reduced wave tail imbalance | Respects [AGENTS.md](../../AGENTS.md): a persistent scheduler must only wait for work that can become resident and must preserve cancellation and chunked prefill. |

## Agent workflow for kernel optimization in this repo

Combine Hawkeye's closed-loop pattern with this repository's 300-second cycle
cap and exact-parity gates:

1. **Inspect static resources first (CPU-only, safe alongside Maya).**
   Run `./scripts/run_test_cycle.sh --command node scripts/sm86_static_audit.ts --out-dir ...`
   to verify registers per thread (SM86: 65,536 regs/SM, target zero spills in
   `spillStoreBytes`/`spillLoadBytes`/`LDL`/`STL`), static shared memory
   (≤ 99 KiB/block, 100 KiB/SM), and expected instruction families (`MMA`,
   `LDSM`, `LDGSTS`, `SHFL`, `BAR`). See
   [SM86 kernels and static audit](sm86-kernels-and-audit.md).
2. **Profile a single isolated launch in an idle GPU window.**
   Follow Hawkeye Appendix G.4: run Nsight Compute on a single isolated kernel
   invocation, never on a long serving or multi-hundred-iteration benchmark
   loop (which overflows the profiler database and blows the 300-second cycle
   budget):
   ```bash
   ncu --set full --launch-skip 3 --launch-count 1 <isolated-probe-command>
   ```
3. **Diagnose from hardware counters, not wall time or SM-busy alone.**
   A scalar kernel can report high SM-busy while leaving Tensor Cores idle.
   Match the dominant counter to the taxonomy row before editing:
   - High `smsp__warp_issue_stalled_long_scoreboard` → **Async Pipeline** (`cp.async`), **Vectorized Memory** (`uint4`), or wider load packing before first dependent use.
   - High `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_*` → **Shared Memory Layout** (XOR swizzle).
   - High SM-busy with low `sm__pipe_tensor_op_hmma_cycles_active` → **MMA Unit** (`mma.sync` + `ldmatrix`).
   - High `smsp__warp_issue_stalled_barrier` → oversynchronized loop or under-buffered **Producer / Consumer** split; deepen staging or remove redundant `__syncthreads()`.
   - Low `lts__t_sector_hit_rate` or uneven CTA wave tails → **Persistent Scheduling** / L2 `blockIdx` swizzle / heavy-first tile order.
4. **Consult repo exemplars ("kernel pool"), not raw manuals.**
   Read the verified working primitive already in `crates/ds-cuda/csrc/` (or a
   minimal micro-test cell) rather than grepping full PTX manuals or vendor
   library trees. Keep the kernel's active context compact and protocol-explicit.
5. **Stack coherent bundles and expect non-monotonic steps.**
   Coupled optimizations (`cp.async` + swizzle + `ldmatrix` + `mma.sync`, or
   quant-format stride cascades) often produce a **discontinuous jump** once
   all pieces align and can temporarily regress if applied piecemeal. Verify
   that the targeted counter moved in the expected direction **and** that real
   kernel/end-to-end latency improved. Revert immediately on unverified counter
   movement or net regression.
6. **Verify correctness before celebrating speed.**
   Gate every kernel change on:
   - Exact reference switch (`DS_GGUF_EXACT_REF=1`) and CPU/GPU unit parity.
   - Fixed-router `EAR@10 >= 0.99` and end-to-end `EAR@10 >= 0.97` when
     arithmetic order changes, plus long-context retrieval through 131K.
   - TensorLean PTX verification (`specs/tensorlean/verify.sh`) for covered
     IQ1_S / IQ3 / indexer paths.
   - Bounded `./scripts/run_test_cycle.sh` receipts in `results/`.

## Authoring reusable SM86 micro-test cells

When introducing a new SM86 optimization pattern that does not yet have a clean
exemplar in `crates/ds-cuda/csrc/` (for example, 3-stage `cp.async` GGUF block
prefetching, warp-specialized verify GEMM, or L2-swizzled MoE dispatch),
capture it in the Hawkeye 4-part pattern:

- A minimal **baseline** (or `DS_GGUF_EXACT_REF=1` toggle) that omits the
  feature so its bottleneck counter is visible.
- A minimal **optimized** reference implementation with clean, reusable device
  helpers.
- The **target counter check** (static `sm86_static_audit.ts` instruction
  signature + NCU counter name and direction).
- A short **protocol note** in `docs/knowledge/` recording alignment, register
  ceiling, bank-swizzle formula, wait-group depth, and failure modes so future
  agents can compose it without re-deriving invariants from scratch.

## Key differences from Hawkeye's benchmark setup

| Dimension | Hawkeye paper | Gargantua (`gargantua-autoresearch`) |
| --- | --- | --- |
| Primary bottleneck | Single-GPU compute-bound GEMM, Conv2D, attention | 4× RTX 3090 memory-bandwidth- and PCIe-bound GGUF decode, DSpark verify (`K=5`), and concurrent serving (`C=1`/`2`/`4`) |
| Precision contract | BF16, FP8, NVFP4, MXFP4 (`atol = rtol = 0.01`, `0.10` for low-prec attention) | Exact checkpoint GGUF quant types preserved; reference-precision KV (packed FP4 rows and index keys, `DS_GGUF_KV_FORMAT=bf16` toggle) and FP32 accumulation; `DS_GGUF_EXACT_REF=1` fallback and `EAR@10` gates |
| Highest-priority rows | Rows 1, 2, 3, 5, 6 (MMA + TMA/async + producer-consumer) | **Decode/verify:** Rows 4, 5, 7, 8, 9, 10 (vectorized loads, `cp.async` latency hiding, fused epilogues, warp shuffles, P2P/DMA overlap, L2 swizzle). **Prefill / MLA / grouped verify:** Rows 1, 2, 3, 5, 6. |
