# AGENTS.md — gargantua-autoresearch (4× RTX 3090 GGUF Inference)

## Mission

Build and autoresearch a Rust + native CUDA inference engine for Project Maya's
`DeepSeek-V4.1-Flash-1017` GGUFs on Will's **Gargantua** workstation (formerly
`server60`, 4× RTX 3090). Follow the rigorous hardware-specialized autoresearch
discipline established by Tobi's `dgx-station-autoresearch`: hypothesis first,
one controlled change at a time, strict quality and full-context gates, bounded
300-second measurement cycles, and preserved receipts. Keep the existing `ds-*`
crate names and `ds` commands. Optimize persistent and fused Ampere `sm_86`
kernels together with the four-GPU pipeline and batched execution. Measure every
step on this rig.

## Repository lineage

This repository began as a fork of `tobi/dgx-station-autoresearch`, which targeted
one NVIDIA GB300 (Blackwell, HBM3e, Grace CPU with a coherent host link) and the
FP8 safetensors checkpoint. This document and the README are the current
contract. When older text disagrees with them, follow them.

- `server60` is Gargantua's former hostname. Code, receipts, and the Pi provider
  `server60-ds` still use it, and they mean this machine.
- In code, `hbm` means GPU device memory (GDDR6X here), and `uva` means mapped
  pinned host memory that the GPU reads over PCIe. Gargantua has no Grace CPU,
  NVLink-C2C, ATS, `tcgen05`, or FP4 Tensor Cores.
- [docs/knowledge/archive/dgx-station/](docs/knowledge/archive/dgx-station/)
  holds upstream GB300 history. Its numbers and techniques do not apply here.
- Git remotes: `main` tracks `gargantua` (`Whamp/gargantua-autoresearch`).
  `origin` is still Tobi's public upstream. Never push to it or open pull
  requests against it. `whamp` is an older backup fork.
- The main checkout still lives at `/mnt/models-2tb/dgx-station-autoresearch`.

## Performance priorities

1. Substantially exceed live Project Maya at single-user (C=1) decode with
   DSpark or prompt lookup on realistic coding, repository edits, and reasoning.
   Compare the same GGUF, prompts, cache state, and rig. Report decode rate, inter-token
   latency, time to first token, and prefill throughput separately. Track
   undrafted C=1 as a reference. Historical Maya drafted rates on Mix-128G
   were 83.0 tok/s on short code, 68.4 on reasoning plus code, and 44.2 and
   52.4 at 16K and 131K. Prefill reached 1,755 and 2,141 tok/s at 16K and 131K.
   The matched short-workload results already favor this engine on both checkpoints.
   Preserve those rates as regression benchmarks during cleanup. Give measured
   gaps in time to first token, long context, or concurrency priority over
   further short-prompt tuning. [Matched comparisons](docs/knowledge/project-maya-decode.md#drafted-single-user-results)
2. Optimize concurrency for **C=1, C=2, and C=4** (dropping the C=8 target so
   host RAM and device scratch go toward faster C=1/C=2/C=4 serving). Preserve
   Maya's 512K–1,048,576-token per-request KV capacity (`4 × 1M` native
   packed slots = `3.48 GiB` compressed payload), including generation allowance.
   Exercise long shared repository prefixes, multi-turn reasoning, tool calls,
   and different suffixes. Report both per-stream and aggregate results.

## Quality, context, and KV capacity

- Preserve the checkpoint's exact GGUF quant types, the reference's native
  BF16/FP32 activations and FP32 accumulation, and its native KV precision. The native
  KV precision is the rounding DeepSeek-V4.1's reference `inference/model.py`
  applies before attention reads its state: compressed KV rows in FP4 (E2M1)
  with one E4M3 scale per 16 values, index keys and indexer queries in FP4 with
  one power-of-two (E8M0) scale per 32 values, and the sliding window in FP8
  (E4M3) with one power-of-two scale per 32 values. Storing those codes and
  scales (`DS_GGUF_KV_FORMAT=packed`, the default) is native, not compression.
  The window values are rounded to FP8 but still stored in BF16.
  `DS_GGUF_KV_FORMAT=bf16` keeps the older unrounded BF16 state as an A/B
  toggle, and the DFly2 drafter requires it. Single-pass
  BF16 weight dequantization into `cuBLASLt` BF16 Tensor Core GEMMs (dense and
  routed MoE prefill) and non-bit-identical FP32-reordered decode/verify kernels
  are approved when paired with an exact bit-identical reference toggle and
  gated on **fixed-router `EAR@10 >= 0.99`** (isolating numerical precision from
  384-expert MoE router tie-breaking), **end-to-end `EAR@10 >= 0.97`**,
  long-context retrieval through 131K, and generation quality. Dynamic `q8_1`
  matmul activation quantization remains opt-in under the same `EAR@10` audit.
  Forbid additional weight quantization, any KV compression beyond that
  reference rounding, approximate attention, and skipped model computation. Speculation must preserve the target
  distribution.
- Support the full native 1,048,576-token context as the goal. Preserve the
  524,288-token Maya operating point and never admit a request by silently
  truncating input or discarding required KV. Report the enforced limit and
  tested context lengths.
- Reserve device and host capacity for KV, prefix reuse, activations, scratch,
  DMA staging, and runtime headroom before placing weights. Budget at least
  one full-context request and useful concurrency. Use 16-token pages for
  exact, reference-counted prefix sharing. Report the actual token capacity,
  simultaneous slot limits, and memory per tier.
- Gate changes on numerical parity with the same Maya GGUFs and on representative
  output quality. Include long-context retrieval and reasoning and multi-turn
  tool round trips. A budget estimate or short smoke test cannot validate
  full-context output quality.

## Hardware contract and Project Maya safety

Specialize for **Gargantua** (formerly `server60`), x86_64 Linux. Fix the GPU
order by UUID before CUDA initialization. Reject conflicting device state. Keep
placement and kernel selection in code.

| GPU | UUID | PCIe address | Link and measured bandwidth |
| --- | --- | --- | --- |
| 0 | `GPU-b7d91730-fe96-db79-403e-14436f8d5a4e` | `0000:01:00.0` | Gen4 ×16, ~26.2 GB/s |
| 1 | `GPU-6cf42ade-786c-ff00-0b29-9a57c8bea017` | `0000:2B:00.0` | Gen4 ×16, ~26.3 GB/s |
| 2 | `GPU-ba35e12d-1d29-2ad5-6c00-c08697b8639d` | `0000:41:00.0` | Gen4 ×16, ~26.3 GB/s |
| 3 | `GPU-4ac7d064-93e5-eca1-73b7-1062935863e8` | `0000:61:00.0` | Gen4 ×16, ~26.2 GB/s |

- Four GeForce RTX 3090s, Ampere SM 8.6. Each has 24,576 MiB (24 GiB) of
  GDDR6X, ~936 GB/s memory bandwidth, and a 230 W power cap. The 96 GiB total
  is split into four separate device budgets. All four GPUs serve inference.
- One NUMA node, PCIe Gen4 NODE topology, and PCIe peer-to-peer access on all
  six pairs. All four links are ×16. The backbone assigns ten consecutive
  layers to each GPU. DSpark and DFly2 each place draft layers on GPUs 0–2.
  There is no NVLink or coherent GPU-to-host memory interconnect.
- AMD Ryzen Threadripper PRO 3945WX, 12 cores and 24 threads, Zen 2, AVX2,
  FMA, F16C, and 64 MiB L3. System memory is 128 GB DDR4 (~123 GiB Linux
  usable), with zero swap.
- NVMe at `/mnt/models-2tb` provides 1.9 TiB. Maya checkpoints live under
  `/mnt/models-2tb/Maya-data/models/`.
- Rust 1.100.0, edition 2024, `-C target-cpu=znver2`. CUDA 12.4 uses
  `/usr/bin/nvcc -gencode=arch=compute_86,code=sm_86`, headers in
  `/usr/include`, and `/usr/lib/x86_64-linux-gnu/libcublasLt.so.12`.

**Project Maya coexistence & head-to-head benchmarking:** Check `nvidia-smi`
and active Maya gateway traffic before running GPU work so you do not disrupt
other agents if Maya is actively serving on port `8080`. When GPUs are idle,
running clean head-to-head benchmarks against Project Maya on an isolated local
port (e.g., `18099` with `--profile-readonly` and a temporary config, leaving
port `8080` and saved configs untouched) is encouraged to verify real
apples-to-apples speedups. Always stop temporary benchmark servers cleanly and
leave all four GPUs idle at handback.

## Model paths

- Run from the repository root. The required `./models/deepseek-4.1-flash-1017`
  entry is a symlink to the installed Maya `Mix-128G` or `Maya-S` directory.
  Follow [the link setup](README.md#models-symlinks-only).
- Resolve model, tokenizer metadata, Engram, and optional draft and vision data
  through that entry and the checkpoint's documented layout. Reject missing,
  broken, non-symlink, or incompatible checkpoints clearly. Keep checkpoint
  contents and the complete `models/` directory out of Git.
- Change the symlink to select a checkpoint. The loader must never download
  weights at startup, scan external caches, or accept model-path flags or
  environment overrides.

## Ampere optimization direction

- Fuse native GGUF unpacking with GEMV for decode and tiled GEMM for prefill
  where it preserves model arithmetic. Evaluate `mma.sync`, `ldmatrix`, and
  `cp.async` with explicit staging and barriers. Reuse on-chip state where the
  register and shared-memory budgets permit it.
- Overlap P2P activation transfers and pinned-host DMA with independent work.
  Measure DMA, peer transfers, and contention separately.
- Evaluate two CPU work lanes on Zen 2 for Engram and cold expert unpacking.
  Reuse bounded pinned buffers. Use AVX2/FMA/F16C where suitable. Avoid
  `pdep` in IQ1_S/IQ2 hot paths because Zen 2 implements it in slow microcode.
- Target zero register spills and hide exposed synchronization and transfer
  stalls. Check compiler resources, SASS, local-memory activity, scoreboard
  and barrier stalls, and measured occupancy. Require a gain on a representative
  workload before keeping a larger fused stage.
- Apply the counter-driven 10-strategy SM86 workflow in
  [Hawkeye hardware-aware kernel optimization](docs/knowledge/hawkeye-hardware-aware-kernel-opt.md):
  start from static SASS (`scripts/sm86_static_audit.ts`) and single-launch
  `ncu` profiles (`--launch-skip 3 --launch-count 1`) in idle GPU windows,
  consult verified `crates/ds-cuda/csrc/` exemplars and concise protocol guides
  rather than raw PTX manuals, verify the targeted hardware counter moved, and
  revert regressions from partial optimization stacks.
- Keep cancellation, chunked prefill, continuous batching, fairness, and
  prefix reuse intact. A persistent scheduler must only wait for work that
  can become resident.

## Implementation

Use Rust for orchestration and serving and native `sm_86` CUDA for GPU kernels.
Use `ds-arena::BumpArena` and `ds-cuda::PinnedArena` where they fit. Reuse buffers
and bound scratch allocation. Keep prompt formatting, tokenization, cache
semantics, and incremental DSML parsing explicit. Check unsafe lifetimes,
device ownership, alignment, and producer/consumer synchronization.

## Autoresearch and the 300-second cycle cap

1. Write the bottleneck hypothesis, expected trade-offs, metric, and baseline
   before editing.
2. Change one idea at a time. Record revision, exact Maya GGUF set, draft mode,
   workload, generation settings, concurrency, cache state, and device state.
3. Gate on relevant CPU, CUDA reference, tokenizer, API, and real-weight output
   checks. For changed attention, scheduling, or precision, include long-context
   quality and KV accounting.
4. Run every test and benchmark cycle through `./scripts/run_test_cycle.sh`.
   Keep `MAX_CYCLE_SECONDS` in 1–300. Split larger evaluations into separately
   recorded cycles. Compare equivalent workloads and repeat noisy gains.
5. Preserve receipts and record the decision and reason. Mark skipped or
   unavailable results as **not measured**. A mock or layer probe cannot
   establish model TPS.

Each cycle produces `results/cycle-<YYYYMMDD-HHMMSS>.json` and `results/latest.md`.
Record stage outcomes and timeouts, passive per-GPU and aggregate VRAM use, and
live Maya state. Record single-stream TTFT/ITL/TPS, concurrent latency and
throughput, context and KV capacity, precision and quality checks, and kernel
resources or profiling counters when available. Include KV reservation, unique
token capacity, prefix allowance, and safety headroom. See
[benchmarking and receipts](docs/knowledge/benchmarking-and-receipts.md).

## Serving contract

- Keep `POST /v1/responses` streaming SSE and non-streaming JSON as the primary
  coding-agent API, with `GET /v1/models`, `GET /health`, and `GET /metrics`.
  Preserve current clients and compatibility routes.
- Support instructions, string and item-list input, messages, reasoning items,
  function calls and results, tool choice, reasoning effort, output limits,
  stop sequences, temperature, and top-p.
- Preserve lifecycle ordering for response creation and progress, output items,
  reasoning and text deltas, tool arguments, completion, and `[DONE]`.
  Cancel requests on client disconnect.
- Keep reference-counted paged KV, exact prefix reuse with `cached_tokens`
  (both prefill and post-decode snapshots, including 128-token `WindowBlock`
  capture during decode), bounded eviction, and continuous batching. Chunk long
  prefills so decodes can continue.
- Expose live and rolling concurrency load telemetry (`1m`, `5m`, `15m`, `30m`,
  `60m` windows plus `available_slots_estimate`) on `GET /health` and
  `GET /metrics` so orchestrator agents can size concurrency safely across
  tool-execution pauses.
- Keep automatic healthy-localhost reuse and explicit local loading. Explicit
  unreachable URLs fail. A Pi session shuts down its own bridge and leaves
  reused servers running.

## DeepSeek-V4.1-Flash-1017 GGUFs

| Item | Budget or checkpoint fact |
| --- | --- |
| `Mix-128G` | 107 GiB model GGUFs. Types include IQ1_S, IQ1_M, IQ2_XXS, Q4_K, Q5_K, Q6_K, Q8_0, BF16, F32. |
| `Maya-S` | 166 GiB model GGUFs. Types include IQ2_XXS, IQ2_S, IQ3_XXS, IQ3_S, Q8_0, Q6_K, BF16, F32. |
| Engram | 151 GiB of Q6_K on NVMe, with bounded host staging and caching. |
| Draft and vision | 7.5 GiB `dspark.bin` (MXFP4/Q8_0) and 926 MiB `vision.bin` for Mix-128G. Maya-S also has draft and vision assets. |
| Device and host weights | Budget per GPU from 24 GiB after KV, scratch, and headroom. Put remaining weight residency and staging in the ~123 GiB DDR4 budget where feasible. |
| Packed compressed MLA KV (default) | 890 bytes (0.87 KiB) per token: 2.5 rows of 288-byte FP4 KV and 68-byte FP4 index key. About 0.43 GiB per 512K slot or 0.87 GiB per 1M slot, before metadata and runtime overhead. The `bf16` toggle uses 3.125 KiB/token. |
| Four independent 1M slots (default) | 3.48 GiB of compressed payload (12.5 GiB with `bf16`). `--max-num-seqs` allows up to eight (6.95 GiB), but eight is a limit, not a target. Identical 16-token pages may be shared. |

Preserve the 128-token sliding window, compressed MLA sources at layers 2, 8,
14, and 20, DeepSeek's prompt tokens, and incremental reasoning and DSML
tool-result round trips. Keep `current` and
`deepseek-ai/DeepSeek-V4.1-Flash-1017` model identifiers. The table is capacity
planning. Report actual residency and measured supported concurrency separately.

## Formal verification

The protocol suite runs 27 configurations across 22 TLA+ modules, including
four liveness checks. It also checks 44 broken mutations. See the
[specifications and code mapping](specs/README.md).

Run `just test` after protocol, scheduler, KV, parser, or API changes. Extend the
spec, broken mutation, and Rust `everystate conform` trace test when changing
a protocol. Finite-state proofs cover the modeled interleavings. Real-weight
parity, transfer behavior, and production-scale capacity have separate gates.

## Roadmap against Project Maya

Recent wins on Gargantua (`Mix-128G`, four 1M-token BF16 KV slots):
- Live GGUF expert cache (`95–98%+` decode/verify VRAM hit rate).
- Post-decode KV prefix caching with decode-time 128-token `WindowBlock`
  capture and speculative dirty-tail tracking (closed the multi-turn agent
  cache-hit gap from 92% to ~98%).
- Exact one-hot non-greedy prompt and decoded-output lookup (`temperature > 0`
  support via `draft_logits == nullptr` residual sampling, searching decoded
  output first and a 32K prompt tail).

Remaining high-leverage work:

1. Reduce DSpark verification time on reasoning and improve proposal acceptance
   at 16K/131K. Compare each change with plain decoding on the same prompts.
2. Extend speculative decoding and prompt/decoded lookup cleanly to concurrent
   `C=2` sampled decoding (`temperature > 0`) without regressing C=2/C=4
   throughput.
3. Maintain the live GGUF expert cache's `95–98%+` decode/verify VRAM hit rate,
   keep the default four full-context slots, and optimize the decode and verify
   kernels that limit end-to-end drafted throughput on 4× Gen4 ×16.
4. Gate major serving/speculation changes on both bounded cycles
   (`results/latest.md`) and real multi-turn agent coding benchmarks
   (`evals/agent_coding/`, 9 Pi tasks / 215 hidden tests at `C=1`, `C=2`, `C=4`).
5. Extend the measured 512K and 1M shared-prefix lookups to four unrelated
   histories in the native `4 × 1M` allocation (`3.48 GiB`). Exercise 16-token
   prefix reuse on multi-turn reasoning and tool calls at `C=1`, `C=2`, and `C=4`.
6. Keep scope exclusively on `DeepSeek-V4.1-Flash-1017` Project Maya GGUFs
   (`Mix-128G`, `Maya-S`). Do not add other model families unless requested.

See [results/latest.md](results/latest.md) for the current cycle receipt and
[evals/agent_coding/results.md](evals/agent_coding/results.md) for matched
multi-turn Pi agent coding benchmarks against Project Maya on Gargantua.

## Workspace commands

See the [crate map](README.md#workspace). Run these from the repository root.

```bash
just verify-specs
just test
./scripts/run_test_cycle.sh --mode mock
./scripts/run_model_path_cycle.sh
./target/release/ds serve --engine mock --port 8080
```

The following modes require an operator-approved GPU window with enough
per-device VRAM. Keep them idle while Project Maya is running.

```bash
./scripts/run_test_cycle.sh --mode probe
./scripts/run_test_cycle.sh --mode rig
./target/release/ds serve --engine probe --port 8080
./target/release/ds serve --engine rig --port 8002
```

Documentation-only changes require checking paths, flags, and links. Record
any checks that depend on unfinished Rust/CUDA port work.
