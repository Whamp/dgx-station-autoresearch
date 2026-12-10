# gargantua-autoresearch

Rust inference for DeepSeek-V4.1-Flash-1017 Project Maya GGUFs on Will's four
RTX 3090s (`gargantua`, formerly `server60`), built using the hardware-specialized
autoresearch methodology from Tobi's `dgx-station-autoresearch`. The target is
lower single-stream decode latency than Maya and higher throughput at two and
four concurrent requests, with the same checkpoint and full per-request KV capacity.

Check GPU ownership and Maya gateway traffic before using the rig. Run comparison
servers on an isolated loopback port during idle windows. Use a temporary,
read-only Maya profile and stop the comparison server after each run.

## Current decode performance

The native GGUF engine promotes frequently routed backbone experts into GPU
memory during decode. On Mix-128G, the following measurements come from the
same four RTX 3090s with four 1M-token slots reserved. C=1 is decode tokens/s.
C=2 and C=4 are aggregate end-to-end tokens/s across concurrent requests.

| Workload | Static placement | Live placement |
| --- | ---: | ---: |
| C=1 short code, plain | 43.66 | 47.71 |
| C=1 short code, greedy DSpark | 73.94 | 78.12 |
| C=1 reasoning and code, greedy DSpark | 57.22 | 60.89 |
| C=2 distinct coding requests, sampled DSpark | 57.46 | 64.85 |
| C=4 counting, greedy DSpark | 76.52 | 84.24 |

In the preceding Maya study, short code reached 54.74 tok/s plain and
88.80 tok/s with DSpark. See the [latest cycle receipt](results/latest.md)
for TTFT, long-context quality, counter definitions, and the remaining gap.
Start the engine with `DS_GGUF_LIVE_EXPERTS=0` to reproduce static placement.
The [expert residency guide](docs/knowledge/memory-and-expert-residency.md)
describes the memory trade-off and per-GPU metrics.

## Cycle 23 comparison with Project Maya (historical)

This table is a Cycle 23 snapshot. Later matched DSpark runs favor this engine
on both checkpoints. See the
[drafted single-user results](docs/knowledge/project-maya-decode.md#drafted-single-user-results).

The live baseline uses the same Mix-128G GGUFs on four PCIe Gen4 ×16 links.
C is the number of concurrent requests. With drafting disabled, the target
model generates one token per decode step. DSpark proposes several tokens for
the target to verify together.

| Mix-128G workload | Project Maya | Four-3090 engine |
| --- | ---: | ---: |
| One request, short code, plain decode | 55.03 tok/s | 42.56 tok/s |
| One request, DSpark, greedy short code / reasoning | 81.99 / 67.98 tok/s | 73.81 / 57.02 tok/s (K=5) |
| One request, DSpark, reasoning with default sampling | 67.87 tok/s | 44.18 tok/s |
| Two / four greedy requests, DSpark, aggregate end to end | 63.95 / 65.90 tok/s | 63.83 / 75.84 tok/s (K=5) |
| Two sampled requests, distinct prompts, aggregate end to end | 54.59 tok/s | 56.81 tok/s |
| Two sampled requests, repeated prompts, aggregate end to end | 66.42 tok/s | 54.99 tok/s |
| One request, DSpark, 16K / 131K cold prefill to first output | 1,755 / 2,141 input tok/s | 2,064 / 2,401 input tok/s |
| One request, DSpark, greedy decode after 16K / 131K | 44.24 / 52.39 tok/s | 42.16 / 43.49 tok/s |

Cycle 23 repeated the greedy short-code, reasoning and counting workloads on
this engine after interleaving the six routed experts' gate/up work. Short
code is the median of three prompts. Cycle 22 measured Maya using the same
client on an isolated local port and supplied the unseeded sampling comparisons.
The long-context and plain Maya baselines come from the December 3 run on the
same rig. Only Maya reported cached input on the repeated sampled pairs.

Four simultaneous requests each retrieved a different ledger entry from a
shared 1,048,572-token prompt with four output tokens allowed. The default
four slots then reserved 12.50 GiB of unrounded BF16 KV payload; the
packed reference format now reserves 3.48 GiB. See the
[cycle receipt](results/latest.md) for prefix reuse, latency, run-to-run
variation and test scope. Earlier cycles used different workloads or
hardware states.

### Rolling prefill, q8_1 trials, and the EAR@10 audit

Each GPU stage holds a 1,152-row sliding-window ring at the default 1,024-row
stage size. During prefill it copies completed 128-token prefix blocks to
pinned host memory before it reuses the ring. The standard chunk-major run
processes up to 16 chunks per forward pass. Set `DS_GGUF_PREFILL_CHUNKS` to
`32`, `64`, or `128` for longer uninterrupted runs. These settings reserve
more pinned host memory. Mixed prefill and decode still uses at most 1,024
prefill rows per scheduler turn.

Native BF16/FP32 is the reference and default. `DS_GGUF_Q8_ACT=1` enables
q8_1 INT8 Tensor Core prefill and DP4A decode/verification for supported
backbone projections. The teacher-forced benchmark can isolate prefill and decode.
The LM head, router, compressed MLA, and draft model keep native precision.

With an approved GPU window, run the teacher-forced benchmarks:

```bash
DS_DRAFTER=none ./scripts/run_test_cycle.sh --command \
  ./target/release/ds-bench --mode rig --ear10 prefill
DS_DRAFTER=none ./scripts/run_test_cycle.sh --command \
  ./target/release/ds-bench --mode rig --ear10 decode
DS_DRAFTER=none ./scripts/run_test_cycle.sh --command \
  ./target/release/ds-bench --mode rig --ear10 verify
```

Use `--ear10-domain` to run one of the Rust, Python, math, technical, or
4K needle cases in a separate cycle. The JSON report contains per-position
metrics and aggregate EAR@10, full-vocabulary EAR, KL divergence, and top-token
agreement. The benchmark exits with status 1 if a candidate mean EAR@10 falls
below 0.98. The measured q8_1 results are in the
[retired experiments](docs/knowledge/retired-experiments.md). Earlier Cycle 9B–12
drafter and prefill measurements are in
[early GGUF cycles](docs/knowledge/early-gguf-cycles.md).

## Hardware

One x86_64 Linux host with an AMD Ryzen Threadripper PRO 3945WX (12 cores,
24 threads, Zen 2, 64 MiB L3, AVX2/FMA/F16C), 128 GB DDR4 (~123 GiB usable,
zero swap), and 1.9 TiB NVMe at `/mnt/models-2tb`. The four Ampere RTX 3090s
each have 24,576 MiB (24 GiB) GDDR6X, ~936 GB/s of device memory bandwidth,
and a 230 W power cap. The PCIe Gen4 NODE topology has one NUMA node and P2P
enabled across all six pairs. There is no NVLink or coherent GPU-to-host link.

| GPU | UUID | PCIe address | Link and measured bandwidth |
| --- | --- | --- | --- |
| 0 | `GPU-b7d91730-fe96-db79-403e-14436f8d5a4e` | `0000:01:00.0` | ×16, ~26.2 GB/s |
| 1 | `GPU-6cf42ade-786c-ff00-0b29-9a57c8bea017` | `0000:2B:00.0` | ×16, ~26.3 GB/s |
| 2 | `GPU-ba35e12d-1d29-2ad5-6c00-c08697b8639d` | `0000:41:00.0` | ×16, ~26.3 GB/s |
| 3 | `GPU-4ac7d064-93e5-eca1-73b7-1062935863e8` | `0000:61:00.0` | ×16, ~26.2 GB/s |

The backbone places ten consecutive layers on each GPU. DSpark and DFly2
place their three draft layers on GPUs 0–2. GPU 3 owns the backbone LM head,
the DSpark seed projection, and DFly2 correction.

Build with Rust 1.100.0 (edition 2024, `-C target-cpu=znver2`) and CUDA 12.4.
The compiler is `/usr/bin/nvcc -gencode=arch=compute_86,code=sm_86`. CUDA headers
are in `/usr/include` and cuBLASLt is
`/usr/lib/x86_64-linux-gnu/libcublasLt.so.12`.

## Memory and KV budget

```text
                 Gargantua placement plan
+-----------------------------------------------------------+
| GPU VRAM: 96 GiB gross in four separate 24 GiB budgets     |
| [GPU 0: 24] [GPU 1: 24] [GPU 2: 24] [GPU 3: 24]           |
| Resident layers/experts + hot KV + scratch + headroom     |
+--------------------------+--------------------------------+
       PCIe P2P between GPUs | PCIe DMA to/from pinned RAM
+--------------------------+--------------------------------+
| DDR4: ~123 GiB Linux usable, shared with the live system  |
| Cold weights + staged/overflow KV + bounded Engram cache  |
| + pinned transfer buffers + OS/runtime headroom           |
+--------------------------+--------------------------------+
                            | NVMe reads via host
+--------------------------+--------------------------------+
| 1.9 TiB NVMe: Maya model GGUFs and auxiliary data          |
| Engram-Q6_K: 151 GiB, backed by storage                    |
+-----------------------------------------------------------+

Packed compressed MLA payload (default) at 890 bytes/token
             per slot    4 independent slots     8 independent slots
  512K       ~0.43 GiB          1.74 GiB                3.48 GiB
  1M         ~0.87 GiB          3.48 GiB                6.95 GiB
DS_GGUF_KV_FORMAT=bf16 uses 3.125 KiB/token: 12.5 GiB for 4 x 1M
```

The payload figures are derived before metadata, window state, and scratch.
Exact 16-token prefix pages can share capacity across streams. Budget each GPU
and pinned-host buffers separately. Neither GGUF set fits wholly in VRAM.
Reserve KV, activation and staging scratch, runtime overhead, and safety
headroom before assigning resident weights. The default four slots each hold
1,048,576 tokens. Their 3.48 GiB packed payload uses 2.81 GiB of pinned
DDR4 for compressed rows and 0.66 GiB of GPU index storage. On the four-GPU
pipeline the DDR4 part is pinned only as far as admitted requests reach, in
32 MiB chunks; `DS_GGUF_EAGER_KV=1` pins all of it at load. The host-only
index setting keeps the entire payload in DDR4. Eight slots reserve
6.95 GiB of payload. The `bf16` toggle needs 12.50 GiB for four slots.
Compressed rows hold FP4 codes with E4M3 scales, and index keys hold FP4
codes with power-of-two scales, as in DeepSeek-V4.1's reference. See
[memory and expert residency](docs/knowledge/memory-and-expert-residency.md).

## Models: symlinks only

Run from the repository root. Point `./models/deepseek-4.1-flash-1017` at the
installed checkpoint directory. Choose one command for a new link.

```bash
mkdir -p models
# Mix-128G
ln -s /mnt/models-2tb/Maya-data/models/DeepSeek-V4.1-Flash-1017-abliterated-GGUF/Mix-128G models/deepseek-4.1-flash-1017
# Maya-S
ln -s /mnt/models-2tb/Maya-data/models/DeepSeek-V4.1-Flash-1017-GGUF/Maya-S models/deepseek-4.1-flash-1017
```

To switch an existing link, first verify that the entry is a symlink, then
replace the link. The provider resolves its checkpoint through that entry and
uses the installed Maya layout for auxiliary data. The loader uses the
`maya-ds4/tensors.txt` companion-pack manifest where present. Otherwise it
reads the GGUF shards in the linked directory. Model directories and their
contents stay outside Git. Missing, broken, or incompatible checkpoints fail
clearly. The CLI rejects `--model-dir`.

| DeepSeek variant | Model GGUFs | Auxiliary data |
| --- | --- | --- |
| Mix-128G | 107 GiB, IQ1_S/IQ1_M/IQ2_XXS/Q4_K/Q5_K/Q6_K/Q8_0/BF16/F32 | Sibling 151 GiB `Engram-Q6_K`, 7.5 GiB `dspark.bin` (MXFP4/Q8_0), 926 MiB `vision.bin` |
| Maya-S | 166 GiB, IQ2_XXS/IQ2_S/IQ3_XXS/IQ3_S/Q8_0/Q6_K/BF16/F32 | 151 GiB `Engram-Q6_K`, `dspark.bin`, `vision.bin` |

Preserve the exact checkpoint quant types, native BF16/FP32 activation
precision, and the reference KV rounding (FP4 compressed rows and index
keys, FP8-rounded window). Keep the model's positional encoding, sliding window,
and compressed MLA attention semantics intact. Scope is exclusively Project
Maya's `DeepSeek-V4.1-Flash-1017` GGUFs (`Mix-128G` and `Maya-S`).

### Speculative drafter

`DS_DRAFTER=dspark` selects the checkpoint's DSpark weights. Rig serving
defaults to DSpark when the weights are available. In Cycle 9B it decoded
the 16K Mix-128G fixture and both Maya-S Fibonacci fixtures faster than
DFly2. `DS_DRAFTER=none` selects
autoregressive decoding. Set `DS_DRAFTER=dfly2` to select DFly2 in an
approved GPU window.

The native DSpark verifier defaults to five greedy proposals and pipelines
consecutive target rows across the four GPUs. Set `DS_DSPARK_GREEDY_K=4` for
four proposals. Verification can stop a greedy block at its first rejection
and process two greedy streams together. Sampled single-stream requests use
the native rejection sampler on two proposals, then the remaining three if
both passed. Set `DS_GGUF_PIPELINE_VERIFY=0` and `DS_DSPARK_GREEDY_K=5` to
compare the earlier dense verifier at five proposals. Exact-reference mode
also selects the dense verifier.

On Mix-128G, single-stream greedy DSpark can also propose five tokens from
the prompt when the last eight generated tokens match earlier code. It searches
the last 8,192 prompt tokens. The target verifies each proposal, including the
first token after a changed line. Set `DS_DSPARK_PROMPT_LOOKUP=0` to measure
ordinary DSpark. [Greedy verification proof](specs/tensorlean/PromptLookup.lean)

DFly2 requires `./models/deepseek-4.1-flash-dfly2` to be a directory symlink
containing `DeepSeek-V4.1-Flash-DFly2-MXFP4-Q8_0.gguf`. Its three layers
run on GPUs 0, 2, and 3. It reads the target's existing KV and index picks,
so prefix restores use the same target cache and replay the final prompt row.
The scheduler uses single-stream DFly2 speculation and the existing batched
target path when several streams are ready to decode. The AngelSpec gate
requires layer-0 operations and synthetic correction steps below 0.25%
RMS with identical inputs, the full chain below 3.0% RMS, and all five
greedy proposal IDs to match. See the
[Cycle 9B comparison](docs/knowledge/early-gguf-cycles.md#cycle-9b-drafter-comparison).

## Build and use

While Project Maya is live, keep checks to CPU/mock and static compilation.
Use `--engine rig` or `--engine probe` only when all four RTX 3090s are idle.

```bash
just build
just verify-specs     # CPU model checking, requires everystate on PATH
just test             # CPU tests and trace conformance
./scripts/run_model_path_cycle.sh
./scripts/run_test_cycle.sh --mode mock
./target/release/ds serve --engine mock --port 8080
./target/release/ds query --url http://127.0.0.1:8080 "Write a Rust ring buffer"
```

Mock serving still needs the model's tokenizer metadata. Only use GPU modes
in an operator-approved window with verified free VRAM on each GPU.

```bash
./scripts/run_test_cycle.sh --mode probe
./scripts/run_test_cycle.sh --mode rig
./target/release/ds serve --engine rig --port 8002
```

`ds serve` reserves `--max-num-seqs` KV slots (default 4, at most 8) of
`--max-context` tokens each: `256k`, `512k`, or `1m` (default). Smaller
total KV (slots × context) lets Maya-S keep more movable experts in pinned
host RAM.

`--engine probe` is for layer-level diagnostics. Use `--engine mock` for
protocol work and `--engine rig` for full-model execution. `query`, `chat`,
`exec`, and `pi` reuse a healthy local server. They can load a local engine
when no healthy server is available. While Maya is live, use an explicit
mock endpoint or explicitly select mock local execution. An unreachable
explicit `--url` fails. A session-owned Pi bridge closes when Pi exits.

### HTTP API

- `POST /v1/responses` for SSE and non-streaming JSON, including reasoning
  items and function-call round trips.
- `GET /v1/models` for `current` and `deepseek-ai/DeepSeek-V4.1-Flash-1017`,
  `GET /health` for readiness, and `GET /metrics` for serving metrics.
- `POST /v1/chat/completions` for compatibility clients.

### Thinking budget (off by default)

`ds serve --thinking-budget <tokens>` caps each turn's reasoning the way
Project Maya does. After the budget, the reasoning ends after the next
sentence or line end, and never more than 512 tokens later. The engine then
writes `</think>`, and the model goes on to its answer or tool call. If the
output limit is 1,024 tokens or fewer, the engine lowers the budget instead,
so the answer keeps room. The rule follows Maya's `lowered_think_budget` and
`think_boundary` in `serve/server.py`.

A request can set `thinking_token_budget` on `/v1/responses` or
`/v1/chat/completions`. This is the top-level field that vLLM uses and that
Pi's chat-completions provider sends. A value of `0` or more replaces the
server's budget for that request, and `-1` turns the cap off. With no flag
and no field, decoding is unchanged. The OpenAI Responses API has only
`reasoning.effort`, and Pi's Responses provider sends only that and
`max_output_tokens`, so a Pi session on `/v1/responses` uses the server
flag. `usage.output_tokens_details.reasoning_tokens` reports the reasoning
tokens. With `RUST_LOG=ds_engine::scheduler=info`, the server log records each turn that the budget closed.

The cap works with DSpark, DFly2, and lookup verification. A speculative step
stops at the token that decides the close, and `</think>` replaces the token
of the next one-token step, before the engine writes that token to the KV
cache.

The budget is a token cap. It is separate from `reasoning.effort`, which the
prompt renderer writes as DeepSeek's `Reasoning Effort: N` line. Use effort
first to shorten reasoning. A hard cap changes the task, not only its length.
Another engine on two RTX 3090s reported that a 512-token cap closed the
reasoning where asked but passed none of its agent tasks, and a 2,048-token cap
passed two of three
([reasoning-effort mapping note](https://github.com/lxe/inference-optimization/blob/main/techniques/serving-system/reasoning-effort-mapping-and-prompt-parity.md)).
This engine has not measured the quality cost of a cap.

Report context and cached tokens from the engine's actual capacity and
prefix reuse. Include expected generation in the context check and expose
the stopping reason when the request reaches its allowance.

## Verification and benchmarks

The [formal suite](specs/README.md) checks 27 configurations across 22
protocol modules, including 4 liveness checks, and 44 broken mutations. `just test-conform` checks
Rust traces against the specs. Run all test and benchmark cycles through
`./scripts/run_test_cycle.sh`, capped at 300 seconds. Use `just bench [url]`
or `just bench-pi [url]` to exercise an already running `ds serve`. Other
recipes are listed by `just --list`. The three-turn coding benchmark runs at
C=1, C=2 and C=4. For a matched single-width comparison, run
`./scripts/run_test_cycle.sh --command python3 scripts/bench_coding.py --url URL --model ID --concurrency 2 --salt matched --greedy`
once on each fresh server. Receipts include the prompt salt, API model, per-turn
cache use, latency and per-stream and aggregate throughput.

Check revision, checkpoint, and workload before citing
`results/cycle-<YYYYMMDD-HHMMSS>.json` or `results/latest.md`. See the
[receipt guide](docs/knowledge/benchmarking-and-receipts.md) and
[SM86 static audit](docs/knowledge/sm86-kernels-and-audit.md).

## Workspace

| Crate | Responsibility |
| --- | --- |
| `ds-arena` | Allocation arenas and reusable buffers |
| `ds-config` | Fixed rig and model contracts |
| `ds-weights` | Checkpoint loading and weight residency |
| `ds-engram` | CPU Engram lookup and staging |
| `ds-cuda` | Native kernels, device guards, and pinned memory |
| `ds-engine` | Scheduling, KV cache, and model execution |
| `ds-frontend` | Tokenization, prompt formatting, and output parsing |
| `ds-server` | HTTP and SSE serving |
| `ds-cli` | `ds` CLI and coding-agent integration |
| `ds-bench` | Benchmarks and cycle receipts |

The [knowledge index](docs/knowledge/README.md) links the design notes and
historical research.
