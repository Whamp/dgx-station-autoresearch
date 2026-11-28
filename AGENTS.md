# AGENTS.md — deepseek-scratch

From-scratch Rust + SM103 CUDA inference engine for **`deepseek-ai/DeepSeek-V4.1-Flash-1017`**, built exclusively for this NVIDIA DGX Station GB300 host.

## Mission & Optimization Targets

This inference system has **two primary, co-equal optimization goals**:

1. **Maximum single-stream TPS (tokens/sec)** — lowest possible inter-token latency (ITL) for interactive coding sessions (CUDA graphs, fused SM103 MXFP4/FP8 kernels, zero Python/GIL overhead, DSpark-5 speculative decoding, hot-expert HBM pinning).
2. **Maximum concurrent throughput for coding-style agentic workloads** — high aggregate TPS under multi-agent concurrency (C = 4..24+) with:
   - Long shared system + repository prefixes (prefix-cached paged compressed MLA KV cache).
   - Multi-turn `<think>...</think>` reasoning + DeepSeek-V4.1 DSML tool calls (`<｜DSML｜ calls>` / `<｜DSML｜ invoke>` / `<｜DSML｜ parameter>`).
   - Continuous batching with chunked prefill and dynamic expert residency across HBM3e + coherent Grace LPDDR5x.

## Hardware Contract (100% Fit to This Box — Zero Portability Goal)

This code will **never run on any other machine**. Optimize directly for this exact silicon, memory topology, and driver/CUDA stack:

- **Compute GPU**: `NVIDIA GB300` (Blackwell Ultra, **SM 10.3 / `sm_103a`**)
  - UUID: `GPU-266a22fe-380a-3200-afa4-40faf996ff4a` (NVML index 1)
  - Memory: **256,703 MiB HBM3e** (~250.7 GiB)
  - Coherency: **ATS-coherent NVLink-C2C** with Grace CPU
- **Display GPU (DO NOT USE FOR INFERENCE)**: `NVIDIA RTX PRO 2000 Blackwell` (16 GiB PCIe, NVML index 0, `GPU-286193ac-34a5-bcf6-1b1d-516e184c0e00`).
  - **CRITICAL**: Never mix GB300 (ATS) and RTX PRO (HMM/NONATS) in the same CUDA process. Always enforce `CUDA_VISIBLE_DEVICES=GPU-266a22fe-380a-3200-afa4-40faf996ff4a` and/or `CUDA_DEVICE_MODALITY=ATS`.
- **Host CPU**: ARM **Grace Neoverse-V2**, 72 cores (`aarch64`, SVE2, BF16, I8MM), 114 MiB L3.
- **Host Memory**: **744 GiB total system RAM** (~488 GiB coherent LPDDR5x accessible from GB300 over NVLink-C2C via UVA without PCIe copies).
- **Toolchain**: Rust **1.100.0** (`edition = "2024"`, pinned in `rust-toolchain.toml`, using stable `std::alloc::Allocator` arenas), CUDA 13.2 (`/usr/local/cuda/bin/nvcc -arch=sm_103a`, `tileiras` also installed for future `cutile-rs` Tile IR kernels once CUDA 13.3 lands), cuBLASLt 13.3 (`/usr/local/cuda/lib64`).
- **Memory & Zero-Churn Design**:
  - Use custom `BumpArena` (and Grace-pinned UVA `PinnedArena`) implementing Rust 1.100's `std::alloc::Allocator` trait for per-step batch metadata, Engram gather staging, KV slot tables, and per-request prompt formatting (`Vec<T, &BumpArena>`). Reset arenas in O(1) after each decode step — zero heap allocation churn on the hot decode path.
  - **Direct hardcoded DeepSeek-V4.1 prompt template**: no Jinja/template parser or generic model registry — write DeepSeek-V4.1 tokens (`<｜begin▁of▁sentence｜>`, `<｜System｜>`, `<｜User｜>`, `<｜Assistant｜>`, `<think>`, `</think>`, `<｜DSML｜ calls>`, `<｜DSML｜ invoke>`, `<｜DSML｜ parameter>`, `<tool_result>`) directly into the request arena.

## Target Model & Tiered Memory Layout

Model snapshot on disk (**475.24 GiB**, 48 safetensors shards, 96,085 tensors):
```
/home/user/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017/snapshots/1bae0e1088993b9b82de08f59de5be5a34e42170
```

Exact memory tiering for GB300 (250.7 GiB HBM3e + 488 GiB coherent Grace LPDDR5x):

| Component | Format | Size | Placement |
|-----------|--------|------|-----------|
| Embeddings + LM Head + Attention + Shared Experts + HC + Norms + DSpark dense | BF16 / FP8 (32x32 UE8M0) / F32 | ~8.2 GiB | **GB300 HBM3e (pinned)** |
| Routed Experts — Hot Tier (~295/384 per layer + DSpark MTP experts) | MXFP4 (`I8` packed E2M1 + `F8_E8M0` 1x32) | ~206 GiB | **GB300 HBM3e (pinned)** |
| Routed Experts — Cold Tier (~89/384 per layer) | MXFP4 (`I8` + `F8_E8M0`) | ~71 GiB | **Grace LPDDR5x UVA** (zero-copy SM103 reads over NVLink-C2C; async hot-swap promotion) |
| Engram N-Gram Tables (Layers 1 & 14, 384M rows x 256) | FP8 + E8M0 | 189.1 GiB | **Grace LPDDR5x** (parallel Neoverse-V2 lookup + dequant, 0 HBM!) |
| KV Cache (Sliding Window 128 + 4 Compressed MLA KV Sources) + Scratch | FP8 / BF16 | ~30–36 GiB | **GB300 HBM3e** |

**Weight precision rule**: Never quantize weights below the checkpoint's native precision (MXFP4 for routed experts, FP8 block-32 UE8M0 for dense projections/Engram, BF16/FP32 for norms/router/HC/embeddings/head).

## Non-Negotiable Production Serving Requirements

Performance optimizations MUST preserve and advance real production serving — never trade away serving functionality for microbenchmark gains:

- **Paged KV Cache & Automatic Prefix Caching**:
  - Full paged compressed MLA KV cache (sliding window 128 + 4 compressed MLA KV sources at layers 2, 8, 14, 20) with block-level content-hashed **prefix caching** (automatic radix/block reuse across shared system prompts, tool definitions, repo context, and multi-turn coding sessions, reporting `cached_tokens` in usage).
  - Reference-counted LRU eviction and zero-copy KV block sharing across concurrent requests.
- **Full Streaming & Non-Streaming OpenAI Responses API**:
  - Speak OpenAI Responses API: `POST /v1/responses` (both real-time `stream: true` SSE and `stream: false` JSON), plus `GET /v1/models` (advertising `current` and `deepseek-ai/DeepSeek-V4.1-Flash-1017`) and `GET /health`.
  - Real-time SSE token streaming with proper OpenAI Responses lifecycle events (`response.created`, `response.in_progress`, `response.output_item.added/done`, `response.reasoning_summary_text.delta/done`, `response.output_text.delta/done`, `response.function_call_arguments.delta/done`, `response.completed`, plus `[DONE]` / clean client disconnect cancellation).
  - Full agentic coding features: `instructions`, `input` (string or item list with messages, `reasoning`, `function_call`, `function_call_output`), `tools`, `tool_choice`, `reasoning.effort`, streaming `<think>` reasoning items and DeepSeek-V4.1 DSML tool call items, `max_output_tokens`, stop sequences, sampling controls (`temperature`, `top_p`).
  - `/v1/chat/completions` is NOT required (ignore or keep minimal).
- **Continuous Batching, Chunked Prefill & Speculative Decoding**:
  - Dynamic continuous batching mixing prefill chunks and active decode streams with zero head-of-line blocking, DSpark-5 speculative draft+verify, and Grace-CPU Engram N-Gram lookup.

## Test Cycle Rule — Hard 5-Minute Cap

- **Every test and benchmark cycle MUST be capped at 5 minutes (300 seconds)** using `./scripts/run_test_cycle.sh`.
- Every cycle MUST output structured results to stdout AND persist:
  - `results/cycle-<YYYYMMDD-HHMMSS>.json`
  - `results/latest.md`
- Always record:
  - Build/unit/CUDA-kernel pass status
  - Single-stream TPS (TTFT, ITL, decode TPS, e2e TPS)
  - Concurrent agentic coding TPS (aggregate + per-stream TPS at tested concurrencies)
  - SM103 kernel microbenchmarks (HBM vs Grace-C2C bandwidth & latency)
  - Free HBM / live GPU state

## Live Production Service Caution

`vllm-current.service` may be running on GPU 1 (GB300) using ~249 GiB of HBM (~5.8 GiB free).
- **Do NOT stop or kill `vllm-current.service` without explicit operator approval.**
- All workspace unit tests, Responses API tests, Engram CPU tests, SM103 CUDA kernel tests, and single-layer real-weight probe tests fit inside **<2 GiB HBM** and run safely alongside `vllm-current.service`.
- Full 40-layer model serving (`ds-server --engine gb300`) requires freeing GB300 HBM first (`systemctl --user stop vllm-current.service`), and restoring it afterwards if requested.

## Workspace Layout

- `crates/ds-arena` — `BumpArena` + `AlignedSlab` implementing Rust 1.100 `std::alloc::Allocator` (plus O(1) reset & arena-backed UTF-8/byte builders)
- `crates/ds-config` — DeepSeek-V4.1-Flash-1017 config, GB300 hardware constants, safetensors index metadata
- `crates/ds-weights` — Zero-copy mmap safetensors loader + HBM/Grace-UVA tiered residency planner
- `crates/ds-engram` — Exact DeepSeek-V4.1 compressed-vocab normalizer, prime bucket layout, deterministic hash multipliers, Grace-CPU parallel gather
- `crates/ds-cuda` — Native CUDA 13.2 `sm_103a` kernels (RMSNorm, HC Sinkhorn-20, YaRN RoPE, FP8 UE8M0 GEMM/GEMV, MXFP4 UE8M0 expert GEMV/GEMM, sparse MLA attention, MoE gate/SwiGLU) + GB300 ATS guard + `PinnedArena` (`Allocator` over NVLink-C2C UVA pinned RAM)
- `crates/ds-engine` — Continuous batching scheduler, prefix-cached MLA KV cache, 40-layer + Engram + DSpark-5 forward executor using `StepArena`
- `crates/ds-frontend` — Direct DeepSeek-V4.1 prompt formatter (no template parser), HF tokenizer + incremental decoder, streaming `<think>` + DSML tool parser (adapted from vLLM Rust frontend)
- `crates/ds-server` — Axum OpenAI Responses API HTTP/SSE server
- `crates/ds-bench` — 5-minute-capped benchmark & verification runner (single-stream TPS, concurrent agentic coding, SM103 kernel microbenchmarks)
- `scripts/run_test_cycle.sh` — Enforces 300s hard cap and writes `results/`

## Quick Commands

```bash
# Run a full 5-minute-capped test + microbenchmark cycle (safe alongside vllm-current.service)
./scripts/run_test_cycle.sh

# Build release binaries for Grace Neoverse-V2 + GB300 SM103
cargo build --release

# Run server (mock/probe mode for API testing while vLLM holds HBM)
cargo run --release -p ds-server -- --port 8080 --engine probe

# Run server with full 475 GiB DeepSeek-V4.1-Flash-1017 on GB300 (requires free GB300 HBM)
CUDA_VISIBLE_DEVICES=GPU-266a22fe-380a-3200-afa4-40faf996ff4a \
  cargo run --release -p ds-server -- --port 8080 --engine gb300
```
