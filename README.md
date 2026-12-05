# server60-autoresearch

Rust inference for DeepSeek-V4.1-Flash-1017 Project Maya GGUFs on Will's four
RTX 3090s (`gargantua`, formerly `server60`). The target is lower single-stream
decode latency than Maya and higher throughput at two and four concurrent
requests, with the same checkpoint and full per-request KV capacity.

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
88.80 tok/s with DSpark. See the [Cycle 25 measurements](results/latest.md)
for TTFT, long-context quality, counter definitions, and the remaining gap.
Start the engine with `DS_GGUF_LIVE_EXPERTS=0` to reproduce static placement.
The [expert residency guide](docs/knowledge/memory-and-expert-residency.md)
describes the memory trade-off and per-GPU metrics.

## Project Maya and Cycle 23 baselines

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
four slots reserve 12.50 GiB of native BF16 KV payload. See the
[cycle receipt](results/latest.md) for prefix reuse, latency, run-to-run
variation and test scope. Earlier cycles below used different workloads
or hardware states.

### Cycle 9B drafter comparison

All modes used the same release binary, Responses SSE, greedy decoding, and
reasoning disabled. Mix-128G used eight 1M slots. Maya-S used one 1M slot.

| Checkpoint and fixture | AR=1 tok/s | DSpark K=4 tok/s | DFly2 B=6 tok/s |
| --- | ---: | ---: | ---: |
| Mix-128G Fibonacci 96 | 36.09 | 36.53 | 39.96 |
| Mix-128G Fibonacci 208 | 33.95 | 32.91 | 30.15 |
| Mix-128G Counting 64 | 33.89 | 29.33 | 30.46 |
| Mix-128G 16,384-token generation | 33.01 | 23.54 | 16.60 |
| Maya-S Fibonacci 96 | 6.49 | 16.00 | 15.45 |
| Maya-S Fibonacci 208 | 11.24 | 14.59 | 13.48 |
| Maya-S 4,096-token generation | 14.40 | 12.29 | 9.52 |
| Maya-S 16,384-token generation | 14.62 | 7.58 | 9.64 |

At 16K, DSpark accepted 75/144 proposals (52.1%). DFly2 accepted 68/220
(30.9%). All three modes returned `47` cold and from 16,383 cached prompt
tokens. DFly2 reused the target KV and index picks with zero drafter KV
seeding. On non-abliterated Maya-S at 16K, DSpark accepted 64/120 proposals
(53.3%) and DFly2 accepted 62/170 (36.5%). The DSpark measurement includes
a 5.18 s single-token fallback. TTFT, ITL, acceptance, kernel timings, and
memory measurements are in the [Cycle 9B receipt](results/cycle10-evidence/cycle9b.md).

### Cycle 10 Mix-128G kernel and serving results

Cycle 10 stages packed GGUF blocks cooperatively and uses exact BF16
tensor-core fragments with FP32 scales. The runs use four RTX 3090s,
[11, 8, 11, 10] layers, and eight 1M-token KV slots. Cold-expert
prefill defaults to mapped host weights. DS_GGUF_PREFILL_DMA=1 enables
the experimental transfer-bank path.

| Measure | Cycle 8 or 9B | Cycle 10 | Project Maya reference |
| --- | ---: | ---: | ---: |
| Cold prefill, 4K | 379.15 tok/s | 420.73 tok/s | 1,821 tok/s at 131K |
| Cold prefill, 16K | 373.80 tok/s | 404.55 tok/s | 1,821 tok/s at 131K |
| GPU 1 resident MoE, 1,024 rows | 43.90 ms/layer | 44.61 ms/layer | — |
| Fibonacci 96, AR=1 | 36.09 tok/s | 36.20 tok/s | ~37.9 tok/s |
| Fibonacci 96, DSpark K=4 | 36.53 tok/s | 38.09 tok/s | ~48.1 tok/s at 131K |
| Fibonacci 96, DFly2 B=6 | 39.96 tok/s | 38.68 tok/s | — |

The Project Maya figures use the reference workloads in the baseline table.
On the matched 669b896 control, native prefill was 132.34 and
135.85 tok/s at 4K and 16K. Every cold and restored retrieval
through 16K returned 47. The worst real-weight FP32 relative RMS was
3.43e-07. The [Cycle 10 receipt](results/cycle10-evidence/cycle10.md) includes the
projection sweep, TTFT, target verification, concurrency, and parity.

### Cycle 11 Mix-128G prefill on four Gen4 ×16 links

The backbone now uses ten layers per GPU. Native BF16 cold prefill
reached **491.04 tok/s at 4K** and **475.33 tok/s at 16K**. Cold and
restored retrieval returned 47 at 1,317, 4,096, 16,384, and 32,768
tokens. Project Maya's 1,821 tok/s reference uses a 131K prompt.

The dense FP16 cuBLASLt trial reached 587.72 tok/s at 4K and failed
the serial-versus-pipeline logit gate. The default uses native BF16
and 1,024-row stages. `DS_EXACT_FP32_PREFILL=1` selects the exact
path when testing FP16 options. `DS_GGUF_PREFILL_STAGE_ROWS=adaptive`
enables 1,024–4,096 rows for benchmarks. See the
[Cycle 11 receipt](results/cycle11-evidence/cycle11.md) for parity, concurrency, and
the kernel results.


### Cycle 12 Mix-128G prefill experiments

The four-GPU pipeline now finishes transferring a stage’s previous output
before it receives new input into the same buffers. The prefill trials use
packed native GGUF slabs in one or two device banks per GPU. CUDA events
order each DMA copy and keep the bank live until the routed experts finish.

| Run and measure | 4,096 tokens | 16,384 tokens | 32,768 tokens |
| --- | ---: | ---: | ---: |
| Cycle 11 native engine prefill | 491.04 tok/s | 475.33 tok/s | 420.56 tok/s |
| Cycle 12 mapped control, input tokens divided by SSE TTFT | 478.57 tok/s | 467.13 tok/s | 417.96 tok/s |
| Cycle 12 one bank and four-chunk waves, input tokens divided by SSE TTFT | 441.23 tok/s | 496.99 tok/s | 451.72 tok/s |
| Cycle 12 one-bank wave, engine diagnostic | 463.24 tok/s | 501.46 tok/s | 451.47 tok/s |
| Cycle 12 16-chunk mapped pipeline, input tokens divided by SSE TTFT | 443.17 tok/s | 625.20 tok/s | 588.42 tok/s |

The wave returned 47 cold and restored at all four lengths through 32K
and matched mapped serial logits at 16K. It improved the tested long
prefills by 6–8% and reduced Fibonacci 96 decode from 36.57 to 31.96 tok/s.
Project Maya's **1,821 tok/s** engine reference uses a 131K prompt. The Cycle 12
runs are shorter and use separate API and engine timings. The default uses
native BF16 with mapped cold experts. Opt into slab trials with
`DS_GGUF_PREFILL_COLD_BANKS=1` or `2`. Use
`DS_GGUF_PREFILL_WAVE_CHUNKS=4` for the long-prompt layer-major schedule.
The fastest native long-prompt trial used `DS_GGUF_PREFILL_CHUNKS=16`
with fixed 1,024-row stages and chunk-major execution. The wider batch
reserved more sliding-window memory and reduced Fibonacci 96 decode to
33.78 tok/s.
See the [Cycle 12 receipt](results/cycle12.md) for parity, serving, and
the decode cost of reserving the banks.

### Cycle 13 rolling prefill and q8_1 trials

Each GPU stage holds a 1,152-row sliding-window ring at the default 1,024-row
stage size. During prefill it copies completed 128-token prefix blocks to
pinned host memory before it reuses the ring. The standard chunk-major run
processes up to 16 chunks per forward pass. Set `DS_GGUF_PREFILL_CHUNKS` to
`32`, `64`, or `128` for longer uninterrupted runs. These settings reserve
more pinned host memory. Mixed prefill and decode still uses at most 1,024
prefill rows per scheduler turn.

Native BF16/FP32 is the reference and default. `DS_GGUF_Q8_ACT=1` enables
q8_1 INT8 Tensor Core prefill and DP4A decode/verification for supported
backbone projections. Override either phase with `DS_GGUF_Q8_PREFILL` or
`DS_GGUF_Q8_DECODE`. Set `DS_GGUF_Q8_ATTENTION`, `DS_GGUF_Q8_SHARED`, or
`DS_GGUF_Q8_ROUTED` to `0` to retain native arithmetic for that group.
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
below 0.98. See the [Cycle 13 receipt](results/latest.md) for measured results.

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
                 server60 placement plan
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

Native BF16 compressed MLA payload at 3.125 KiB/token
             per slot    4 independent slots     8 independent slots
  512K       ~1.56 GiB          6.25 GiB                12.5 GiB
  1M          3.125 GiB        12.5  GiB                25.0 GiB
```

The payload figures are derived before metadata, window state, and scratch.
Exact 16-token prefix pages can share capacity across streams. Budget each GPU
and pinned-host buffers separately. Neither GGUF set fits wholly in VRAM.
Reserve KV, activation and staging scratch, runtime overhead, and safety
headroom before assigning resident weights. The default four slots each hold
1,048,576 tokens. Their 12.50 GiB BF16 payload uses 10.00 GiB of pinned
DDR4 and 2.50 GiB of GPU index storage. Prefix transfers reuse 0.625 GiB
of pinned host scratch. The host-only index setting keeps the entire
12.50 GiB payload in DDR4. Eight slots reserve 25.00 GiB of payload. See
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

Preserve the exact checkpoint quant types and native BF16/FP32 KV and
activation precision. Keep the model's positional encoding, sliding window,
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
greedy proposal IDs to match. See the [Cycle 9B receipt](results/latest.md).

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

Report context and cached tokens from the engine's actual capacity and
prefix reuse. Include expected generation in the context check and expose
the stopping reason when the request reaches its allowance.

## Verification and benchmarks

The [formal suite](specs/README.md) checks 24 configurations across 19
protocol modules, including 4 liveness checks, and 36 broken mutations. `just test-conform` checks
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
