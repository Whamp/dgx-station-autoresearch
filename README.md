# deepseek-scratch

From-scratch Rust 1.100.0 + SM103 CUDA inference engine for **`deepseek-ai/DeepSeek-V4.1-Flash-1017`**, built exclusively for this **NVIDIA DGX Station GB300** (Blackwell Ultra SM 10.3 + Grace 72-core Neoverse-V2 + 256.7 GiB HBM3e + 488 GiB coherent NVLink-C2C LPDDR5x).

See [`AGENTS.md`](AGENTS.md) for the full optimization targets, hardware contract, and 5-minute test-cycle policy.

## CLI: automatic remote reuse or in-process inference

`query`, `chat`, and `pi` reuse a healthy server on **localhost:8000** by default.
If none is available, they load their own model **in-process**. Pass `--local` to
skip server discovery and always load in-process, even when port 8000 is occupied.
Startup explicitly reports **remote inference** (with endpoint) or **in-process
inference**. Only a successful `/health` response counts as an available server.

```bash
ds query "Write a Rust ring buffer"      # reuse :8000, otherwise load in-process
ds query --local "Write a Rust ring buffer"
ds chat --local                         # load once for the chat session
ds pi                                   # reuse :8000, otherwise own an engine
ds pi --local -- -p "Explain this project"
```

Use `--port` to choose a different server port; `query` and `chat` also accept
`--url` for an explicit remote endpoint (an unavailable explicit URL fails rather
than silently loading a local model). `--url` and `--local` are mutually exclusive.
Use `--model-dir PATH` to select a local checkpoint. `--engine mock` /
`--engine probe` are available for testing; the default local engine is `gb300`.

Pi runs as a separate process. In local mode, `ds pi` owns the engine and provides
a private, session-only Responses API bridge on an OS-assigned loopback port.
The bridge closes when Pi exits; a reused remote server is left running.
Use `--pi-bin PATH` to select Pi and `--` to pass Pi arguments.
`--new-server` remains an alias for `ds pi --local`.

**Loading the full model locally requires free GB300 HBM.** The CLI never stops
other inference services. Do not stop `vllm-current.service` without explicit
operator approval. Run `ds serve --port 8000` to explicitly serve HTTP clients.

## Highlights

- **Goals**: Maximum single-stream TPS + maximum concurrent throughput for coding-style agentic workloads (long shared system/repo prefixes, `<think>` reasoning, DeepSeek-V4.1 DSML tool calls).
- **Rust 1.100.0 `std::alloc::Allocator` arenas** (`ds-arena` + `ds-cuda::PinnedArena`): O(1) per-step reset over coherent Grace NVLink-C2C UVA pinned RAM and pooled per-request prompt arenas.
- **Direct hardcoded DeepSeek-V4.1 prompt formatter**: no Jinja or template parser overhead.
- **OpenAI Responses API only**: `POST /v1/responses` (streaming SSE + non-streaming JSON), `GET /v1/models`, `GET /health`.
- **Native SM103 CUDA 13.2 kernels**: `uint4`-vectorized MXFP4 (`I8` + `UE8M0`) across both HBM3e and Grace C2C UVA, FP8 32x32 `UE8M0` GEMV/GEMM, Sparse MLA attention (`H=64, D=512, attn_sink`), Hyper-Connections Sinkhorn-20, YaRN RoPE, `sqrtsoftplus` top-6 MoE router, and Grace-CPU zero-HBM Engram lookup.
- **5-minute hard-capped test cycle**: `./scripts/run_test_cycle.sh` builds, runs unit + live GB300 GPU tests, runs kernel & Responses API benchmarks, and writes `results/latest.md` + `results/cycle-<ts>.json`.
