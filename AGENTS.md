# AGENTS.md — dgx-station-autoresearch

## Mission

Build and autoresearch **Rust LLM inference providers for worthwhile models** on
this NVIDIA DGX Station GB300. This is a hardware-specialized inference repository,
not a generic model zoo or a wrapper around a Python serving stack.

**Autoresearch toward a full, persistent inference megakernel, ideally with no
exposed stalls or register spills, shaped specifically for this machine. Prefer
Blackwell-family hardware features over generic GPU implementation patterns.**
This is the architectural north star; measure progress rather than claiming the
ideal has already been reached.

A worthwhile model has a concrete use case and a meaningful capability, quality,
latency, or throughput advantage on this host. Before adding a provider, document
why it matters, its checkpoint/native precision, memory budget, correctness
reference, representative workloads, and baseline. Do not add speculative model
support or build a generic registry ahead of a demonstrated need.

The existing provider is `deepseek-ai/DeepSeek-V4.1-Flash-1017`. Existing `ds-*`
crate names and `ds` commands remain valid. Broader repository scope is not
evidence that additional providers exist.

## Co-equal optimization goals

1. **Maximum single-stream TPS / minimum inter-token latency** for interactive
   coding, with TTFT measured separately.
2. **Maximum concurrent throughput** for agentic coding workloads, initially
   testing concurrency 4–24+ where resources allow.

Use realistic long shared system/repository prefixes, multi-turn reasoning, tool
calls, and mixed prefill/decode traffic. Aggregate TPS alone is insufficient:
report per-stream TPS and latency too. Never buy a microbenchmark gain by removing
serving functionality, weakening correctness checks, or degrading model quality.

## Non-negotiable quality, context, and KV capacity

**Never compromise output quality to improve speed or make a model fit.** These
are hard constraints on every autoresearch experiment, including megakernel work:

- **No additional quantization.** Preserve the checkpoint's native weight formats
  and the reference model's activation, accumulation, and KV-cache precision.
  Native checkpoint MXFP4/FP8 is allowed; requantizing weights, lowering KV or
  activation precision, or using lossy cache compression as an optimization is
  not. Prefer Blackwell instructions only when they preserve this contract.
- **At least 500,000 tokens of supported context per request.** Prefer the
  model's complete native context (currently 1,048,576 tokens). The operator
  permits a lower context limit only for a measured speed benefit, never below
  500,000 tokens including the generation allowance. This is a per-request
  floor, not aggregate KV capacity across streams. Preserve the intended
  positional encoding, attention rules, and native cache semantics; never
  silently truncate prompts/history, discard required KV state, or introduce
  approximate attention. Report the actual supported limit and validation
  coverage. Temporary safety guards below this floor are not goal compliance.
- **Useful KV capacity is part of fitting the model.** Reserve an explicit memory
  budget for KV, prefix reuse, activations, scratch, runtime overhead, and safety
  headroom before deciding how many weights or experts to pin in HBM. Loading
  weights while leaving only a token demonstration's worth of KV space is not
  success. Budget for at least one full-context request, including its generation
  allowance, and meaningful concurrent coding-agent/prefix-cache use; report
  the actual supported concurrency and token capacity instead of assuming them.
- Use coherent Grace memory and better weight residency/layout/scheduling to
  recover capacity rather than quantizing or preemptively shrinking context.
  Any permitted context/speed tradeoff above the floor needs matched measured
  evidence; a budget estimate alone is not a reason to reduce the limit. If
  the supported context and a useful KV budget cannot fit, report the memory
  blocker; do not silently weaken these requirements or claim production
  readiness.
- Gate changes on reference-model numerical checks and representative output
  quality, including long-context retrieval/reasoning and multi-turn tool use.
  Speculation must preserve the target distribution. Faster plausible-looking
  output, a short-prompt smoke test, or a kernel tolerance check alone is not
  evidence that model quality is preserved.

## Hardware contract and operational safety

**This exact DGX Station GB300 + RTX PRO 2000 Blackwell machine only. No
configuration.** Hardcode the known hardware contract and specialize for it.
Do not add device selectors, hardware profiles, portable backends, architecture
fallbacks, environment overrides, or user-authored tuning/configuration files.
Select kernels and memory policies in code using measured results on this box.

| Component | Contract |
| --- | --- |
| Compute GPU | NVIDIA GB300, Blackwell Ultra SM 10.3, `sm_103a` |
| Compute UUID | `GPU-266a22fe-380a-3200-afa4-40faf996ff4a` (NVML index 1) |
| HBM | 256,703 MiB, approximately 250.7 GiB |
| CPU | Grace Neoverse-V2, 72 ARM cores, SVE2/BF16/I8MM, 114 MiB L3 |
| System RAM | Approximately 744 GiB total; roughly 488 GiB for the coherent Grace tier |
| Interconnect | ATS-coherent NVLink-C2C; Grace memory accessible through UVA |
| Display GPU | RTX PRO 2000 Blackwell, 16 GiB, NVML index 0; **not for inference** |
| Display UUID | `GPU-286193ac-34a5-bcf6-1b1d-516e184c0e00` |
| Toolchain | Rust 1.100.0 / edition 2024; CUDA 13.2; cuBLASLt 13.3 |
| Profiling | Full GPU hardware performance counter access is enabled for the user (`ncu` at `/usr/local/cuda/bin/ncu` and `nsys` at `/usr/local/cuda/bin/nsys`) for stall, warp, roofline, memory, and Tensor Core profiling |

- Providers/launchers must enforce the fixed GB300 UUID and ATS modality before
  CUDA initialization. Internal launch guards may set `CUDA_VISIBLE_DEVICES` to
  the compute UUID above and `CUDA_DEVICE_MODALITY=ATS`; these are fixed safety
  invariants, not user configuration. Reject conflicting device state rather
  than silently selecting another GPU.
- Never mix the GB300 ATS device and the display GPU's HMM/non-ATS device in one
  CUDA process. Use UUIDs rather than assuming CUDA ordinals match NVML indices.
- Compile native kernels with `/usr/local/cuda/bin/nvcc -arch=sm_103a`.
- **Do not stop, kill, restart, or reconfigure `vllm-current.service` or another
  live inference service without explicit operator approval.** Do not change MIG
  or device state to make an experiment fit.
- Inspect current GPU use and free HBM before allocating. The live service may
  occupy nearly all HBM; historical free-memory numbers are not a reservation.
- Existing small tests/probes are intended to stay below 2 GiB HBM. Check the
  actual test path and available headroom; do not assume new tests are safe.
- Full DeepSeek model loading requires freeing substantial GB300 HBM first.
  If approval is needed, ask instead of evicting the running service.

## Model location contract — symlinks only

- Every model must be linked at **`./models/{name}`**, relative to the repository
  root. The entry itself must be a symlink to an existing checkpoint directory
  containing weights, tokenizer files, and checkpoint metadata.
- Each provider uses a fixed, documented name. The current provider's entry is
  `./models/deepseek-4.1-flash-1017`.
- Resolve all model files through that entry. Never bake a Hugging Face cache
  path or snapshot hash into inference code, scan caches, download on startup,
  or accept model-path flags, environment variables, or configuration files.
- Fail clearly for missing/broken links, non-symlink entries, or incompatible
  checkpoints. Do not fall back to another location or model.
- Do not copy, move, modify, or commit checkpoint contents. Changing the symlink
  target is the only checkpoint-location setup; validate compatibility on load.
- Checkpoint metadata such as `config.json` is model data, not a reason to add
  a user-authored provider configuration layer.
- Run providers from the repository root. The CLI/server reject `--model-dir`;
  `DS_MODEL_DIR` is ignored. Do not reintroduce either override.
- Keep all of `models/` ignored by Git, including checkpoint symlinks and any
  directory contents. Only the layout and setup instructions belong in Git.

## Megakernel and Blackwell optimization direction

- Aim for a full GPU-resident inference megakernel: fuse the model execution
  pipeline across operators and layers, retain intermediate state on chip where
  practical, and eliminate CPU launch gaps, redundant synchronization, and
  unnecessary HBM round trips. Persistent execution is the destination, not just
  replacing many launches with a CUDA graph. Graphs and smaller fused kernels
  remain useful measured stepping stones and correctness/performance baselines.
- Prefer hardware-native Blackwell paths: Tensor Cores and native MXFP4/FP8
  block-scaled arithmetic where compatible with checkpoint precision; evaluate
  `tcgen05`/TMEM, TMA, asynchronous transfers and barriers, and thread-block
  clusters/distributed shared memory where supported and beneficial on SM103.
  Verify instruction support and constraints against the installed toolchain;
  inspect generated code rather than assuming a high-level API uses the feature.
- Specialize tile shapes, layouts, register lifetimes, shared-memory/TMEM budgets,
  warp roles, pipeline depth, and work distribution for the actual model shapes
  and this GB300. Autoresearch these choices into code, not user tuning knobs.
  Optimize useful throughput, not occupancy or fusion depth in isolation.
- Target **zero register spills and no exposed pipeline bubbles** in the steady
  state. Use producer/consumer warp specialization, asynchronous pipelines,
  double/multi-buffering, and independent work to hide memory and execution
  latency. Overlap HBM and Grace-C2C access with compute, stage expert weights
  and KV data deliberately, and prevent shared-memory bank conflicts and
  avoidable serialization. Keep Grace CPU work off the critical path where
  possible; overlap necessary Engram gathers with independent GPU work.
- Treat spill-free/stall-free execution as an ideal to prove within a measured
  workload, not an unconditional promise. Track compiler register and spill
  reports, local-memory traffic, shared-memory usage, active warps, barrier/
  scoreboard stalls, Tensor Core utilization, and HBM/C2C traffic using generated
  code inspection and bounded profiling. Report the dominant remaining stalls
  and resource constraints; compiler reports alone do not prove stall freedom.
- Fusion must earn its place: reject changes that introduce spills, resource
  pressure, excess synchronization, or end-to-end regressions. If a split stage
  wins, keep the measured winner, record why, and research how to remove the
  limiting constraint rather than forcing a slower monolith.
- Persistent scheduling must remain deadlock-free under actual residency limits;
  do not rely on unscheduled blocks reaching a global barrier. Preserve dynamic
  batching, request cancellation, prefix caching, fairness, and prefill/decode
  progress. A megakernel that only wins on a fixed synthetic batch is not done.

## Implementation principles

- Keep orchestration and serving in Rust, compute-heavy GPU paths in native
  SM103 CUDA, and CPU work appropriate to Grace. Avoid Python/GIL dependencies
  on the inference hot path.
- Use `ds-arena::BumpArena` and `ds-cuda::PinnedArena` for step metadata, gather
  staging, KV tables, and request formatting. Reuse buffers and reset arenas in
  O(1); avoid per-token heap churn.
- Keep model-specific tokenization, prompt formatting, cache semantics, and output
  parsing explicit. For DeepSeek, write the native prompt tokens directly rather
  than adding a Jinja interpreter. Share infrastructure only where it is useful.
- Preserve native precision and the supported context's native behavior under
  the quality/context contract above. No additional weight, activation, or KV
  quantization; no quality-reducing approximations, pruning, or skipped model
  computation for benchmark wins.
- Validate unsafe Rust, pointer lifetimes, alignment, CUDA synchronization, and
  Grace/UVA access. Correctness and memory safety are gates, not secondary metrics.
- Keep changes focused. Preserve unrelated work and experiment receipts. Do not
  rename every crate merely to match the repository name.

## Autoresearch discipline

For each experiment:

1. **Hypothesis:** identify the bottleneck, proposed change, primary metric, and
   expected trade-offs. Establish a baseline before editing.
2. **Controlled change:** test one idea at a time; record the revision/diff,
   model snapshot, workload, generation settings, concurrency, cache state,
   engine mode, and relevant hardware/service state.
3. **Correctness gate:** run relevant unit, kernel/reference, tokenizer, and API
   checks. Include real-weight/output validation for changes to model execution,
   and long-context/quality checks for changes affecting precision, attention,
   KV storage, or scheduling. Unmeasured quality or full-context behavior remains
   unvalidated; do not treat missing evidence as a pass.
4. **Bounded measurement:** use the capped cycle below. Compare like-for-like
   workloads; distinguish warm/cold cache, prefill/decode, and draft/verified tokens.
5. **Decision:** retain supported improvements, revert regressions, and document
   inconclusive results or negative findings. Recheck noisy wins before claiming
   them. Do not silently change the benchmark to make a change win.

Mark unavailable or unrun measurements as **not measured**, with a reason. Never
substitute mock/probe TPS for full-model TPS, a kernel speedup for end-to-end
speedup, or a smoke test for an agent benchmark score. Do not present targets as
implemented or validated features.

### Hard five-minute cycle cap

**Every test and benchmark cycle must run through
`./scripts/run_test_cycle.sh` and remain capped at 300 seconds.** Do not bypass
the cap by invoking tests directly or raising the budget. Split larger evaluations
into separately recorded bounded cycles.

Each cycle must print structured results and persist:

- `results/cycle-<YYYYMMDD-HHMMSS>.json`
- `results/latest.md`

Record:

- Build, unit-test, and CUDA-kernel pass/fail/not-run status.
- Single-stream TTFT, ITL, decode TPS, and end-to-end TPS.
- Concurrent aggregate and per-stream TPS, latency, and tested concurrencies.
- Relevant SM103 kernel bandwidth/latency, including HBM versus Grace-C2C.
- For kernel experiments: fusion coverage, launch/synchronization overhead,
  registers, spill/local-memory traffic, on-chip memory budgets, and dominant
  measured stall reasons. Explicitly mark unavailable profiling counters.
- Free HBM and live GPU/service state.
- Native/supported context length, precision, and quality-validation status;
  reserved KV bytes, usable KV token capacity at the model's native cache layout,
  tested request concurrency/context lengths, prefix-cache allowance, and runtime
  safety headroom. Distinguish a budget estimate from validated full-context use.
- Correctness outcomes, mode, workload/configuration, elapsed time, and any
  timeout, skipped stage, or missing measurement.

If a build, failure, or timeout prevents later stages, say so explicitly; an old
`results/latest.md` is not evidence for the new change. If the runner does not
capture a required outcome, report the gap rather than inventing a result.

## Serving contract

Providers should support real coding-agent use through the **OpenAI Responses
API**, preserving existing clients:

- `POST /v1/responses`: streaming SSE and non-streaming JSON.
- `GET /v1/models` and `GET /health`.
- Instructions, string/item-list input, messages, reasoning items, function calls,
  function-call outputs, tools/tool choice, reasoning effort, output limits, stop
  sequences, temperature, and top-p.
- Real-time lifecycle events: `response.created`, `response.in_progress`,
  output-item added/done, reasoning-summary-text delta/done, output-text delta/done,
  function-call-arguments delta/done, and `response.completed`; preserve
  `[DONE]` handling and clean cancellation on client disconnect.
- Paged KV storage, automatic shared-prefix reuse with `cached_tokens` reporting,
  reference-counted sharing, bounded eviction, continuous batching, and chunked
  prefill. Do not allow long prefills to block all active decodes.

These are requirements, not a blanket validation claim. Document provider-specific
gaps. `/v1/chat/completions` compatibility is not required.

The CLI must keep automatic healthy-localhost reuse and explicit local loading.
An explicit unavailable `--url` must fail, not silently allocate a local model.
Session-owned Pi bridges must close on exit without stopping reused servers.

## Current DeepSeek provider notes

Checkpoint: **475.24 GiB**, 48 safetensors shards, 96,085 tensors.

Required provider path: `./models/deepseek-4.1-flash-1017` (symlink).
See [README.md](README.md#models-symlinks-only) for the link setup. The symlink
target is storage location, not a configurable inference parameter.

This is the load-time tiering plan, not a guarantee of current free capacity.
The single source of truth for these numbers is the code named in the last
column; see [docs/knowledge/memory-and-expert-residency.md](docs/knowledge/memory-and-expert-residency.md).

| Component | Native format | Approximate placement/budget | Code |
| --- | --- | --- | --- |
| Embeddings, head, attention, shared experts, HC, norms, DSpark dense | BF16 / FP8 block-32 UE8M0 / F32 | 8.2 GiB HBM3e | `ds-config` `ds41`, `ds-engine` `load_*_hbm` |
| Hot routed experts | MXFP4 E2M1 + E8M0 scales | 231.1 GiB HBM3e; 330/384 per layer (`18,800,640 B`/expert) | `hw::DEFAULT_HOT_EXPERTS_PER_LAYER` |
| Cold routed experts | MXFP4 + E8M0 scales | 37.8 GiB Grace UVA; 54/384 per layer, plus the LFU shadow slab | `ds-engine` `load_layer_slabs` |
| DSpark-5 MTP experts | MXFP4 + E8M0 scales | up to 7.2 GiB HBM3e for 128/128; count planned from free HBM at load (1.5 GiB reserved) | `DsparkState::load` |
| KV (4 compressed MLA source layers + 4 index owners) | BF16 / `u16` in ATS-coherent Grace UVA | 3.12 GiB per 1,048,576-token request (2.50 GiB `compress_kv` + 0.62 GiB `index_k`); 16 slots ≈ 50 GiB virtual; only the first 8,192 tokens/slot (~400 MiB) are GPU-first-touched into HBM3e | `ScratchBuffers::alloc` |
| Scratch, activations, logits, window ring | BF16 / F32 | a few GiB `DeviceBuf` HBM, inside the 215 GiB preflight floor | `ScratchBuffers::alloc` |

Expert residency is **dynamic**: the 330/384 split is only the load-time plan. A
runtime `expert_ptr_table` indirection is patched by the compute engine
(`ds_patch_expert_tables`) so HBM and Grace slots can trade places between steps
without copying weights. Do not read the counts above as a fixed residency.

Preserve these model-specific requirements:

- Native MXFP4 routed experts, FP8 block-32 dense/Engram weights, and BF16/FP32
  norms/router/HC/embeddings/head.
- Direct DeepSeek-V4.1 prompt tokens; incremental `<think>...</think>` reasoning
  and DSML calls/invoke/parameter parsing, including tool-result round trips.
- Sliding window 128 plus compressed MLA sources at layers 2, 8, 14, and 20,
  with prefix-cached paged KV semantics.
- Grace CPU Engram lookup, dynamic expert residency, and DSpark-5 draft/verify
  as optimization targets. Speculation must preserve target-model correctness.
- `/v1/models` identifiers `current` and
  `deepseek-ai/DeepSeek-V4.1-Flash-1017`.

## Roadmap: making this a world-competitive agentic inference server

The current GB300 SM103 engine (`main@ba0e021`) achieves strong single-stream
greedy decode (`~425–434 tok/s` with DSpark-5 at 1M context), concurrent decode
(`~572 tok/s` at C=16), **`7,228 tok/s` cold prefill** (`7.70×` over initial
939 tok/s via `M=8192` + `M=1024` strips + native Blackwell `tcgen05` `UTCQMMA`/TMEM
MXFP4 MoE + `WindowBlock` `99.85%` partial-prefix reuse), OpenAI `/v1/responses` +
`/v1/chat/completions` + vLLM-compatible `/metrics`, and `ds exec`/`ds serve --reload`/
`ds pi` ergonomics. Closing the remaining gap to a world-competitive coding-agent
server requires work in seven concrete areas:

1. **Push large-chunk Tensor Core prefill from `7.2k → 12k–20k+ tok/s`:**
   - Campaign `#469` raised cold prefill `938.59 → 7,227.89 tok/s` (`63.2k` prompt
     `68.2s → 8.62s`), proving Grace-C2C cold-expert transfer is now `>98%` hidden
     at `M=8192`. `nsys` profiling on `0365ce4` identified the remaining GPU sinks:
     `tcgen05` HBM MoE (`48.9%`), L2..39 `sparse_mla_tc_fused_kernel` (`14.8%`),
     and cold 4-expert MoE launches (`13.6%`, 3,968 tiny launches).
   - Next concrete wins: benchmark ready branches `exp/2045` (0-spill 32-key
     3-stage FlashMLA + 2-pass Indexer radix) and `exp/2051` (fused `hc_post_ffn`
     + next-layer `hc_pre_norm` + single-pass `MXFP8` quant, `-33.75 MiB` HBM),
     batch 16–32 staged cold experts per `tcgen05` launch, and build a verified
     warp-specialized 3–4 stage `tcgen05` v3 MoE kernel.
2. **Non-greedy and batched DSpark-5 speculative decoding:**
   - DSpark-5 currently activates only at `B = 1` with `temperature == 0.0`.
     Interactive coding agents commonly sample at `temperature = 0.6–1.0`
     (leaving `vllm:spec_decode_num_drafts_total == 0` in live traffic) and run
     concurrently (`B = 2..16`).
   - Implement exact distribution-preserving rejection sampling for
     `temperature > 0` / `top_p < 1` and batched multi-stream DSpark
     draft/verify (`B = 2..4+`) without regressing C=8–16 throughput.
3. **Zero-copy radix/paged prefix sharing, post-decode caching, and higher concurrency:**
   - Arbitrary even-aligned partial-prefix reuse (`128`-token `Arc<WindowBlock>`s,
     64 snapshots / 16 GiB Grace UVA cap) is validated at **`99.85%` cached**
     (`37.8×` TTFT speedup) in `scripts/bench_prefill.sh` and should be gated
     via `evals/cache_eval.py --strict-gaps`.
   - Add post-decode turn snapshotting for tool-call continuations (avoiding
     re-prefill of the prior turn's assistant + tool-call tokens), radix-tree /
     zero-copy page-table sharing of `compress_kv`/`index_k` across active
     slots (eliminating D2H+H2D snapshot copies at 50k–1M contexts), and scale
     `max_num_seqs` beyond 16 concurrent agents (lifting the `B <= 16` megakernel
     cap and fixing the sole 8 B static spill in `ffn_router_hc_megakernel_16`).
4. **True persistent SM103 megakernel and automated `ncu`/`nsys` profiling:**
   - Move beyond whole-step CUDA Graphs (`B=1..16`) toward warp-specialized,
     spill-free fused SM103 stages (`tcgen05`/TMEM, TMA async pipelines, fused
     norm/router/MoE epilogues), fix `scripts/sm103_static_audit.ts`'s `mma.sync`/
     `ldmatrix`/`BAR` blind spots, and automate `ncu`/`nsys` stall, register,
     spill, and HBM/C2C bandwidth counters into cycle receipts.
5. **Fast restarts without sacrificing Engram RAM residency:**
   - Gate `drop_non_engram_page_cache()` on Grace `MemAvailable` pressure so
     warm restarts reuse the Linux page cache when RAM is plentiful without
     inducing Engram NVMe faults, validate the load-time 330/384 hot-expert prior
     against real agent frequencies, and cache selected `cuBLASLt` algorithms on
     disk so `B=1..16` startup skips 32-iteration micro-autotuning (`~39s → ~8s`).
6. **Explicit state machines, structured outputs, and production observability:**
   - `crates/ds-engine/src/{kv_block,lane}.rs` are already explicit
     `State`/`Event`/`Effect`/`step`/`perform` machines; finish refactoring
     `stream_response_sse` (`crates/ds-server/src/lib.rs`) and `StreamPrinter`
     (`crates/ds-cli/src/ui.rs`) to match.
   - Add zero-overhead grammar/JSON-schema constrained decoding (`text.format` /
     `response_format`), full `tool_choice` (`"required"` and named-function
     forcing), and wire `127.0.0.1:8001/metrics` into host `otel-collector`
     scraping for continuous observability visibility.
7. **Validated long-context (500k–1M) and agentic benchmark gates:**
   - Gate releases on full `200/200` `ds_mmlu_pro_200` parity vs reference,
     `evals/cache_eval.py --strict-gaps`, multi-turn tool-use / Terminal-Bench
     runs (re-run now that 63k prefill takes `8.6s` instead of `68.2s`), and
     real-weight needle/reasoning retrieval validated across 500k–1,048,576
     tokens (1M KV allocation, Layer-20 filtering at 24k, and 63k needles are
     verified; end-to-end 500k–1M output quality remains unvalidated).

## Workspace and commands

See [README.md](README.md#workspace) for the crate map. Keep model-specific
requirements close to a future provider when introducing one; keep this file
focused on repository-wide rules and the current implementation.

```bash
# Bounded build, tests, and benchmarks.
./scripts/run_test_cycle.sh

# Build only.
cargo build --release --workspace

# API development; local tokenizer files are still required.
./target/release/ds serve --engine mock --port 8080

# Real full-model serving: only after checking capacity and obtaining any
# required operator approval. The launcher must enforce the fixed GB300 guard.
./target/release/ds serve --engine gb300 --port 8000
```

Documentation-only changes do not require loading weights or running GPU
benchmarks. Verify paths, flags, and links against the workspace, and state what
was and was not tested.
