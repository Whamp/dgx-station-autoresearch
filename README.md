# deepseek-scratch

From-scratch Rust 1.100.0 + SM103 CUDA inference engine for **`deepseek-ai/DeepSeek-V4.1-Flash-1017`**, built exclusively for this **NVIDIA DGX Station GB300** (Blackwell Ultra SM 10.3 + Grace 72-core Neoverse-V2 + 256.7 GiB HBM3e + 488 GiB coherent NVLink-C2C LPDDR5x).

See [`AGENTS.md`](AGENTS.md) for the full optimization targets, hardware contract, and 5-minute test-cycle policy.

## Highlights

- **Goals**: Maximum single-stream TPS + maximum concurrent throughput for coding-style agentic workloads (long shared system/repo prefixes, `<think>` reasoning, DeepSeek-V4.1 DSML tool calls).
- **Rust 1.100.0 `std::alloc::Allocator` arenas** (`ds-arena` + `ds-cuda::PinnedArena`): O(1) per-step reset over coherent Grace NVLink-C2C UVA pinned RAM and pooled per-request prompt arenas.
- **Direct hardcoded DeepSeek-V4.1 prompt formatter**: no Jinja or template parser overhead.
- **OpenAI Responses API only**: `POST /v1/responses` (streaming SSE + non-streaming JSON), `GET /v1/models`, `GET /health`.
- **Native SM103 CUDA 13.2 kernels**: `uint4`-vectorized MXFP4 (`I8` + `UE8M0`) across both HBM3e and Grace C2C UVA, FP8 32x32 `UE8M0` GEMV/GEMM, Sparse MLA attention (`H=64, D=512, attn_sink`), Hyper-Connections Sinkhorn-20, YaRN RoPE, `sqrtsoftplus` top-6 MoE router, and Grace-CPU zero-HBM Engram lookup.
- **5-minute hard-capped test cycle**: `./scripts/run_test_cycle.sh` builds, runs unit + live GB300 GPU tests, runs kernel & Responses API benchmarks, and writes `results/latest.md` + `results/cycle-<ts>.json`.
