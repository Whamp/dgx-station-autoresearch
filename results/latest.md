# Autoresearch Cycle 12 on server60

The 16-chunk mapped pipeline reached **625.20 tok/s at 16K** and
**588.42 tok/s at 32K** by input tokens divided by first-token latency.
These were gains of 34% and 41% over the matched mapped control. The
1,200–1,800 tok/s target remains unmet.

The tested checkpoint was DeepSeek-V4.1-Flash-1017 Mix-128G at base revision
`1defe15`, with the Cycle 12 working-tree changes. The rig had four RTX 3090s
in the fixed UUID order, each at PCIe Gen4 ×16 under load. Project Maya was
inactive. All runs used the 300-second runner. The published SSE workloads
ran with the application trace disabled. Separate in-process scheduler
diagnostics timed snapshots and steady decode ticks.

## Pipeline correctness

The destination originally queued its incoming P2P copy before the downstream
GPU had finished reading the destination's previous output. The previous
barrier protected its next compute launch, so an incoming copy could still
overwrite unread data. Record copies downstream to upstream so the outgoing
transfer's completion protects the incoming write as well.

- The old two-bank 4K run differed by 14.093870163 logits despite succeeding
  on simpler retrieval. [Parity failure](cycle12-evidence/parity-slab.log)
- The old layer-major run returned 3 on the 16K retrieval fixture. A
  single-wave 4K parity check missed the overwrite because it did not reuse
  the handoff buffers. [Rejected wave](cycle12-evidence/wave-1.log)
- With the corrected copy order, the two-bank 4K and one-bank layer-major
  16K runs both reported 0.000000000 maximum logit error versus mapped
  serial execution. [Two-bank parity](cycle12-evidence/parity-slab-qualified.log) ·
  [Wave parity](cycle12-evidence/parity-wave-qualified-16k.log)
- Dense FP16 serial and pipelined execution also reported 0.000000000
  at 4K after the copy-order fix. [FP16 parity](cycle12-evidence/parity-fp16.log)
- The native BF16 and dense FP16 serial logits differed by **3.014101505**
  at most, with **13.05% relative RMS**. Both selected token 2491. The
  default uses native BF16 because the FP16 trial changed the logits even
  after passing the pipeline check. [Native reference](cycle12-evidence/parity-native.log) ·
  [FP16 result](cycle12-evidence/parity-fp16.log)
- All 19 formal configurations passed. All 22 broken mutations were caught,
  including an incoming P2P overwrite and cold slab bank reuse before
  consumption. [Formal checks](cycle12-evidence/formal-fixed.log)

## Residency and kernel findings

Cold weights already occupied one packed pinned host allocation per layer.
One DMA copy stages the entire slab. A distinct copy stream can overlap
attention and shared FFN work. CUDA events order writes before routed MoE
and order reuse after its final read. A layer-major wave reuses the slab for
four 1,024-row chunks and keeps their residual state in device memory. This
uses more device memory than the proposed pinned-host residuals and avoids
copying that state over PCIe on every layer.

The first staging build copied full slabs for prompts as short as 16 rows.
On the wave run, 25-token concurrent requests had TTFTs of 1.2 to 10.4
seconds. The final code stages full 1,024-row chunks. Small prefill and
decode use the mapped expert tables.

Both one and two banks removed mapped cold jobs from the live routed phase.
That phase still took about 46–47 ms per layer on the first 1,024-row
profiles, compared with 50–59 ms on the matched mapped control. The earlier
16–17 ms result came from evenly routed synthetic IQ1_S weights. It did
not establish a 38–44 ms live PCIe cost. The initial one- and two-bank trials used 598 to 1,128 MiB per bank.
The qualified wave with DSpark used up to 1,488 MiB per bank. Pinned H2D measured about
26.3 GB/s per card in the probe. That gives about 24–45 ms for the initial
banks and up to 59 ms for the largest DSpark bank before contention. [Probe receipt](cycle12-evidence/probe/latest.md)

The skewed synthetic MoE sweep found 21.57–22.78 ms at the current minimum
of four tensor routes and 110.63–113.68 ms at 12 or 16 routes. The variant
split larger sparse groups to respect the eight-route sparse kernel limit.
These values are kernel-probe timings. [Threshold sweep](cycle12-evidence/threshold-sweep.log)

The production CUDA compile reported zero spills in 1,045 GGUF entries and
seven DFly2 entries. Stock routed MMA instantiations used 40–96 registers
per thread. Limiting them to at most 64 registers produced nonzero spill
loads and stores in 11 instantiations. [Audit](cycle12-evidence/ptxas-final.log) ·
[Register-limited trial](cycle12-evidence/moe-bounds-ptxas.log)

A prototype that compacted the active tensor jobs compiled without spills.
On GPUs 0 and 1 its median gain over the corresponding uncompacted probe
was at most 0.54% across three repeats. The production kernel
uses the existing job scan. [Compaction sweep](cycle12-evidence/compact-sweep.log)

At 1,024 rows the FP16 dense probe was 1.36–2.94 times as fast as native
across seven formats on GPU 0. On clean SSE the FP16 trial reached 572.07
tok/s at 4K, 557.22 at 16K, and 494.13 at 32K by input tokens divided by
TTFT. The native logit comparison governed the default. [FP16 probe](cycle12-evidence/probe-fp16.log)
· [FP16 retrieval](cycle12-evidence/dense-fp16.log)

## Wider chunk-major pipeline

Keeping 16 chunks in one forward pass with mapped cold experts reached
**625.20** and **588.42** input tokens per second to the first SSE token
at 16K and 32K. The matched mapped control reached 467.13 and 417.96.
All four lengths returned 47 cold and restored. The wider pipeline
reserved a larger sliding-window ring, reduced C=1 Fibonacci 96 decode
from 36.57 to 33.78 tok/s, and took longer at 4K. Its 16K maximum logit error was 0.000000000.
It is opt-in using `DS_GGUF_PREFILL_CHUNKS=16` with fixed 1,024-row
stages and chunk-major execution. [Wider pipeline](cycle12-evidence/wide-pipeline.log) ·
[Wider pipeline parity](cycle12-evidence/parity-wide.log)

## Long generation

With two banks and the corrected handoff, the 16,384-token coherence
fixture produced 112 output tokens. It started with 47 and explained how
to locate the correct ledger entry. Cold first-token latency was 33.56 s.
The one-bank wave reached 32.92 s and dense FP16 reached 29.90 s on the
same fixture. Both also generated 112 tokens starting with 47.
[Two banks](cycle12-evidence/staged-generation/generation-cold.json) ·
[One-bank wave](cycle12-evidence/wave-generation/generation-cold.json) ·
[Dense FP16](cycle12-evidence/fp16-generation/generation-cold.json)

## Context capacity

Eight slots each reserved 1,048,576 tokens including the generation
allowance. The shared pinned native BF16 compressed MLA and index payload
uses 3,200 bytes per token, for 25.00 GiB across 8,388,608 reserved tokens.
The scheduler accounts for this budget in 524,288 logical pages of 16 tokens.
The runner restores exact pinned snapshots into its fixed per-slot buffers.
Its snapshot cache allows 64 entries and up to 16 GiB of accounted memory.
Partial-window history is capped at 131,072 tokens per snapshot. The warm
retrieval fixtures restored all but one token in each request. Full 512K and 1M quality, mixed long-prefix
generation beyond 32K, hardware stall counters, and live Maya numbers were
not measured in this cycle. The historical Maya reference remains 1,821
engine tok/s at 131K.

## Verification

The native GPU probe completed in 6.51 seconds. The full workspace passed
159 tests with seven ignored. The standalone CUDA suite passed 19 tests
with two ignored. This includes the Rust trace-conformance tests for the
prefill handoff and slab banks. The Rust scanner reported zero errors and
no diagnostics on changed lines. Repository-wide formatting retains
baseline differences. The requested test recipes ran directly because
`just` was unavailable. [Workspace](cycle12-evidence/workspace-final.log) · [CUDA](cycle12-evidence/cuda-tests.log) ·
[Static scan](cycle12-evidence/aislop-final.json)

The untraced AR=1 and DSpark K=4 servers cancelled a stream after its first
delta. Their surviving and replacement streams reached 48 tokens each.
The concise Fibonacci completion passed `fib(10) == 55` with drafting off,
DSpark K=4, and DFly2 B=6. Stochastic counting used temperature 0.7 and
top-p 0.9. [AR=1](cycle12-evidence/wave-qualified) · [DSpark](cycle12-evidence/dspark-qualified) ·
[DFly2](cycle12-evidence/dfly2-qualified)

## Final state

All test servers exited cleanly. GPUs 0–3 used **1, 1, 17, and 1 MiB**,
with zero compute applications. Project Maya was inactive. The symlink
resolved to Mix-128G. [GPU inventory](cycle12-evidence/gpu-final.csv) ·
[Checkpoint link](cycle12-evidence/model-final.txt) · [Build identity](cycle12-evidence/build-identity.txt)

[Throughput chart](cycle12-evidence/prefill-comparison.png) · [Reproduction commands](cycle12-evidence/qualify-final.sh) ·
[Final parity and serving commands](cycle12-evidence/final-probes.sh)

## Clean Responses SSE retrieval

Rate is input tokens divided by first-token latency. It includes serving and snapshot work that precedes the first SSE token.

| Mode | Input tokens | Tokens / TTFT s | Cold TTFT ms | Restored TTFT ms | Cached tokens | Cold / restored |
| --- | --- | --- | --- | --- | --- | --- |
| Cycle 12 mapped control | 1,317 | 272.17 | 4838.87 | 48.04 | 1,316 | 47 / 47 |
| Cycle 12 mapped control | 4,096 | 478.57 | 8558.85 | 50.08 | 4,095 | 47 / 47 |
| Cycle 12 mapped control | 16,384 | 467.13 | 35073.86 | 74.40 | 16,383 | 47 / 47 |
| Cycle 12 mapped control | 32,768 | 417.96 | 78400.53 | 92.34 | 32,767 | 47 / 47 |
| Two banks before handoff fix | 1,317 | 284.29 | 4632.64 | 50.15 | 1,316 | 47 / 47 |
| Two banks before handoff fix | 4,096 | 497.18 | 8238.46 | 52.44 | 4,095 | 47 / 47 |
| Two banks before handoff fix | 16,384 | 487.52 | 33607.09 | 67.00 | 16,383 | 47 / 47 |
| Two banks before handoff fix | 32,768 | 440.27 | 74426.89 | 105.42 | 32,767 | 47 / 47 |
| Two banks, corrected handoff | 1,317 | 283.95 | 4638.07 | 49.53 | 1,316 | 47 / 47 |
| Two banks, corrected handoff | 4,096 | 471.42 | 8688.61 | 52.69 | 4,095 | 47 / 47 |
| Two banks, corrected handoff | 16,384 | 480.43 | 34102.76 | 67.54 | 16,383 | 47 / 47 |
| Two banks, corrected handoff | 32,768 | 438.52 | 74723.66 | 91.51 | 32,767 | 47 / 47 |
| One bank before handoff fix | 1,317 | 269.18 | 4892.61 | 47.78 | 1,316 | 47 / 47 |
| One bank before handoff fix | 4,096 | 486.04 | 8427.25 | 51.18 | 4,095 | 47 / 47 |
| One bank before handoff fix | 16,384 | 478.94 | 34208.86 | 66.07 | 16,383 | 47 / 47 |
| One bank before handoff fix | 32,768 | 432.42 | 75778.01 | 98.44 | 32,767 | 47 / 47 |
| Wave before handoff fix (rejected) | 1,317 | 236.96 | 5557.99 | 102.14 | 1,316 | 47 / 47 |
| Wave before handoff fix (rejected) | 4,096 | 453.10 | 9039.96 | 98.75 | 4,095 | 47 / 47 |
| One-bank wave, staging at 16 rows | 1,317 | 239.15 | 5506.93 | 91.28 | 1,316 | 47 / 47 |
| One-bank wave, staging at 16 rows | 4,096 | 452.64 | 9049.16 | 94.13 | 4,095 | 47 / 47 |
| One-bank wave, staging at 16 rows | 16,384 | 491.46 | 33337.65 | 113.91 | 16,383 | 47 / 47 |
| One-bank wave, staging at 16 rows | 32,768 | 450.06 | 72807.65 | 134.35 | 32,767 | 47 / 47 |
| One-bank wave, staging at 1,024 rows | 1,317 | 248.69 | 5295.76 | 92.11 | 1,316 | 47 / 47 |
| One-bank wave, staging at 1,024 rows | 4,096 | 441.23 | 9283.14 | 104.00 | 4,095 | 47 / 47 |
| One-bank wave, staging at 1,024 rows | 16,384 | 496.99 | 32966.25 | 110.24 | 16,383 | 47 / 47 |
| One-bank wave, staging at 1,024 rows | 32,768 | 451.72 | 72540.35 | 147.03 | 32,767 | 47 / 47 |
| Dense FP16 trial | 1,317 | 321.48 | 4096.63 | 48.20 | 1,316 | 47 / 47 |
| Dense FP16 trial | 4,096 | 572.07 | 7160.00 | 49.83 | 4,095 | 47 / 47 |
| Dense FP16 trial | 16,384 | 557.22 | 29403.03 | 69.70 | 16,383 | 47 / 47 |
| Dense FP16 trial | 32,768 | 494.13 | 66314.91 | 102.83 | 32,767 | 47 / 47 |
| 16 chunks, mapped experts | 1,317 | 245.39 | 5366.97 | 89.09 | 1,316 | 47 / 47 |
| 16 chunks, mapped experts | 4,096 | 443.17 | 9242.49 | 88.76 | 4,095 | 47 / 47 |
| 16 chunks, mapped experts | 16,384 | 625.20 | 26206.13 | 109.81 | 16,383 | 47 / 47 |
| 16 chunks, mapped experts | 32,768 | 588.42 | 55688.13 | 139.13 | 32,767 | 47 / 47 |

## 1,024-row live routed MoE

| Mode | GPU | Layers | Route plan ms | Sparse ms | Tensor ms | Cold phase ms | Mean cold jobs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Cycle 12 mapped control | 0 | 10 | 0.265 | 6.530 | 58.990 | 0.001 | 8.500 |
| Cycle 12 mapped control | 1 | 10 | 0.293 | 7.507 | 51.278 | 0.002 | 9.000 |
| Cycle 12 mapped control | 2 | 10 | 0.259 | 9.239 | 54.643 | 0.002 | 9.900 |
| Cycle 12 mapped control | 3 | 10 | 0.265 | 8.942 | 50.223 | 0.001 | 9.000 |
| Two banks before handoff fix | 0 | 10 | 0.318 | 5.084 | 46.535 | 0.002 | 0.000 |
| Two banks before handoff fix | 1 | 10 | 0.343 | 5.175 | 46.769 | 0.002 | 0.000 |
| Two banks before handoff fix | 2 | 10 | 0.353 | 7.523 | 46.774 | 0.002 | 0.000 |
| Two banks before handoff fix | 3 | 10 | 0.291 | 7.110 | 46.902 | 0.002 | 0.000 |
| Two banks, corrected handoff | 0 | 10 | 0.271 | 5.069 | 46.277 | 0.002 | 0.000 |
| Two banks, corrected handoff | 1 | 10 | 0.278 | 5.207 | 46.998 | 0.002 | 0.000 |
| Two banks, corrected handoff | 2 | 10 | 0.282 | 7.649 | 46.577 | 0.002 | 0.000 |
| Two banks, corrected handoff | 3 | 10 | 0.297 | 7.015 | 46.776 | 0.002 | 0.000 |
| One bank before handoff fix | 0 | 10 | 0.278 | 4.787 | 46.211 | 0.002 | 0.000 |
| One bank before handoff fix | 1 | 10 | 0.282 | 5.136 | 46.160 | 0.002 | 0.000 |
| One bank before handoff fix | 2 | 10 | 0.295 | 6.284 | 46.619 | 0.002 | 0.000 |
| One bank before handoff fix | 3 | 10 | 0.253 | 6.202 | 45.842 | 0.002 | 0.000 |
| Wave before handoff fix (rejected) | 0 | 10 | 0.298 | 4.711 | 45.419 | 0.002 | 0.000 |
| Wave before handoff fix (rejected) | 1 | 10 | 0.300 | 5.109 | 45.721 | 0.002 | 0.000 |
| Wave before handoff fix (rejected) | 2 | 10 | 0.298 | 6.212 | 45.929 | 0.002 | 0.000 |
| Wave before handoff fix (rejected) | 3 | 10 | 0.303 | 6.260 | 49.298 | 0.002 | 0.000 |
| One-bank wave, staging at 16 rows | 0 | 10 | 0.280 | 4.692 | 45.373 | 0.002 | 0.000 |
| One-bank wave, staging at 16 rows | 1 | 10 | 0.283 | 5.120 | 45.740 | 0.002 | 0.000 |
| One-bank wave, staging at 16 rows | 2 | 10 | 0.367 | 6.241 | 46.048 | 0.002 | 0.000 |
| One-bank wave, staging at 16 rows | 3 | 10 | 0.294 | 6.223 | 48.928 | 0.002 | 0.000 |
| One-bank wave, staging at 1,024 rows | 0 | 10 | 0.302 | 4.697 | 45.367 | 0.002 | 0.000 |
| One-bank wave, staging at 1,024 rows | 1 | 10 | 0.259 | 5.131 | 45.815 | 0.002 | 0.000 |
| One-bank wave, staging at 1,024 rows | 2 | 10 | 0.261 | 6.176 | 45.908 | 0.002 | 0.000 |
| One-bank wave, staging at 1,024 rows | 3 | 10 | 0.261 | 6.203 | 48.778 | 0.002 | 0.000 |
| Dense FP16 trial | 0 | 10 | 0.270 | 6.905 | 59.710 | 0.002 | 8.300 |
| Dense FP16 trial | 1 | 10 | 0.260 | 8.029 | 51.461 | 0.001 | 8.500 |
| Dense FP16 trial | 2 | 10 | 0.333 | 9.221 | 54.462 | 0.001 | 9.700 |
| Dense FP16 trial | 3 | 10 | 0.293 | 9.918 | 50.487 | 0.002 | 8.600 |

## C=1 decode fixtures

| Mode | Fixture | Output tokens | Decode tok/s | SSE median ITL ms | TTFT ms |
| --- | --- | --- | --- | --- | --- |
| Cycle 12 mapped control | Fibonacci 96 | 96 | 36.57 | 27.18 | 346.41 |
| Cycle 12 mapped control | Fibonacci 208 | 208 | 34.14 | 28.74 | 350.82 |
| Cycle 12 mapped control | Counting 64 | 64 | 35.49 | 27.91 | 314.37 |
| Cycle 12 mapped control | Stochastic counting 64 | 64 | 36.37 | 27.45 | 309.46 |
| Two banks before handoff fix | Fibonacci 96 | 96 | 32.92 | 30.14 | 981.80 |
| Two banks before handoff fix | Fibonacci 208 | 208 | 29.20 | 32.08 | 982.59 |
| Two banks before handoff fix | Counting 64 | 64 | 30.27 | 32.77 | 976.64 |
| Two banks, corrected handoff | Fibonacci 96 | 96 | 32.39 | 30.63 | 543.44 |
| Two banks, corrected handoff | Fibonacci 208 | 208 | 30.36 | 32.19 | 394.81 |
| Two banks, corrected handoff | Counting 64 | 64 | 31.12 | 31.86 | 350.42 |
| One bank before handoff fix | Fibonacci 96 | 96 | 34.58 | 28.80 | 1075.73 |
| One bank before handoff fix | Fibonacci 208 | 208 | 32.46 | 30.01 | 1080.60 |
| One bank before handoff fix | Counting 64 | 64 | 34.30 | 28.98 | 1052.50 |
| One-bank wave, staging at 16 rows | Fibonacci 96 | 96 | 31.97 | 30.90 | 1267.75 |
| One-bank wave, staging at 16 rows | Fibonacci 208 | 208 | 30.06 | 32.63 | 1273.71 |
| One-bank wave, staging at 16 rows | Counting 64 | 64 | 30.99 | 32.06 | 1244.86 |
| One-bank wave, staging at 16 rows | Stochastic counting 64 | 64 | 31.80 | 31.43 | 1243.09 |
| One-bank wave, staging at 1,024 rows | Fibonacci 96 | 96 | 31.96 | 30.98 | 398.44 |
| One-bank wave, staging at 1,024 rows | Fibonacci 208 | 208 | 29.80 | 32.94 | 404.33 |
| One-bank wave, staging at 1,024 rows | Counting 64 | 64 | 30.42 | 32.21 | 355.50 |
| One-bank wave, staging at 1,024 rows | Stochastic counting 64 | 64 | 31.20 | 31.91 | 355.08 |
| One-bank wave, DSpark K=4 | Fibonacci 96 | 96 | 34.65 | 0.02 | 494.89 |
| One-bank wave, DSpark K=4 | Fibonacci 208 | 208 | 29.66 | 0.03 | 500.85 |
| One-bank wave, DSpark K=4 | Counting 64 | 64 | 26.47 | 0.03 | 434.55 |
| One-bank wave, DSpark K=4 | Stochastic counting 64 | 64 | 38.01 | 0.02 | 438.41 |
| One-bank wave, DFly2 B=6 | Fibonacci 96 | 96 | 33.40 | 0.03 | 652.53 |
| One-bank wave, DFly2 B=6 | Fibonacci 208 | 208 | 26.59 | 0.04 | 497.51 |
| One-bank wave, DFly2 B=6 | Counting 64 | 64 | 27.05 | 0.03 | 429.31 |
| One-bank wave, DFly2 B=6 | Stochastic counting 64 | 64 | 36.22 | 0.02 | 425.54 |
| 16 chunks, mapped experts | Fibonacci 96 | 96 | 33.78 | 29.57 | 503.36 |
| 16 chunks, mapped experts | Fibonacci 208 | 208 | 31.69 | 30.61 | 371.76 |
| 16 chunks, mapped experts | Counting 64 | 64 | 33.29 | 30.09 | 332.10 |

## Concurrent decode with 64 output tokens per stream

Aggregate rates and stream latencies are from the untraced SSE run. Steady rates and tick durations are from the scheduler diagnostic run.

| Mode | C | Aggregate tok/s | Steady tok/s | Tick p50 ms | Per-stream tok/s / TTFT ms |
| --- | --- | --- | --- | --- | --- |
| AR=1 | 4 | 69.55 | 102.87 | 9.51 | 25.7 / 1530 · 22.5 / 1129 · 18.2 / 355 · 20.0 / 739 |
| AR=1 | 8 | 71.03 | 120.66 | 16.13 | 13.7 / 2808 · 9.6 / 350 · 10.5 / 1120 · 15.0 / 3253 · 11.7 / 1922 · 10.0 / 729 · 11.0 / 1516 · 12.6 / 2368 |
| DSpark K=4 | 4 | 51.50 | 74.67 | 12.96 | 15.0 / 999 · 18.8 / 1971 · 16.6 / 1478 · 13.4 / 437 |
| DSpark K=4 | 8 | 55.35 | 92.13 | 21.16 | 8.6 / 1956 · 7.9 / 988 · 9.8 / 2983 · 10.6 / 3527 · 7.5 / 434 · 9.2 / 2457 · 8.2 / 1460 · 11.5 / 4075 |

## In-process scheduler timings

| Input tokens | Engine tok/s | Snapshot save ms | Snapshot restore ms |
| --- | --- | --- | --- |
| 1,317 | 261.20 | 400.62 | 63.51 |
| 4,096 | 463.24 | 452.42 | 56.82 |
| 16,384 | 501.46 | 532.21 | 58.54 |
| 32,768 | 451.47 | 683.22 | 61.33 |

## Loaded memory and server shutdown

| Mode | GPU 0 MiB used / free | GPU 1 | GPU 2 | GPU 3 | Minimum available host GiB | Server exit |
| --- | --- | --- | --- | --- | --- | --- |
| Cycle 12 mapped control | 23664 / 514 | 23664 / 514 | 23652 / 526 | 23658 / 520 | 63.87 | 0 |
| Two banks before handoff fix | 23650 / 528 | 23644 / 534 | 23684 / 494 | 23664 / 514 | 56.81 | 0 |
| Two banks, corrected handoff | 23654 / 524 | 23648 / 530 | 23688 / 490 | 23668 / 510 | 57.71 | 0 |
| One bank before handoff fix | 23670 / 508 | 23686 / 492 | 23668 / 510 | 23670 / 508 | 60.49 | 0 |
| Wave before handoff fix (rejected) | 23674 / 504 | 23686 / 492 | 23704 / 474 | 23706 / 472 | 54.17 | 0 |
| One-bank wave, staging at 16 rows | 23682 / 496 | 23696 / 482 | 23714 / 464 | 23716 / 462 | 51.51 | 0 |
| One-bank wave, staging at 1,024 rows | 23682 / 496 | 23696 / 482 | 23714 / 464 | 23716 / 462 | 51.65 | 0 |
| One-bank wave, DSpark K=4 | 23702 / 476 | 23720 / 458 | 23732 / 446 | 23730 / 448 | 47.49 | 0 |
| One-bank wave, DFly2 B=6 | 23684 / 494 | 23700 / 478 | 23714 / 464 | 23720 / 458 | 48.43 | 0 |
| Dense FP16 trial | 23654 / 524 | 23656 / 522 | 23650 / 528 | 23650 / 528 | 64.96 | 0 |
| 16 chunks, mapped experts | 23654 / 524 | 23656 / 522 | 23658 / 520 | 23654 / 524 | 57.06 | 0 |

## Routed expert placement

| Mode | Static VRAM experts | Packed cold weights in pinned host GiB | Reserved bank MiB across GPUs 0–3 |
| --- | --- | --- | --- |
| Cycle 12 mapped control | 12,424 | 19.40 | 0 / 0 / 0 / 0 |
| Two banks before handoff fix | 11,373 | 26.31 | 1596 / 1344 / 2256 / 1868 |
| Two banks, corrected handoff | 11,373 | 26.31 | 1596 / 1344 / 2256 / 1868 |
| One bank before handoff fix | 11,968 | 22.40 | 712 / 598 / 1002 / 832 |
| Wave before handoff fix (rejected) | 11,182 | 27.55 | 842 / 728 / 1136 / 964 |
| One-bank wave, staging at 16 rows | 11,182 | 27.55 | 842 / 728 / 1136 / 964 |
| One-bank wave, staging at 1,024 rows | 11,182 | 27.55 | 842 / 728 / 1136 / 964 |
| One-bank wave, DSpark K=4 | 9,756 | 36.89 | 1162 / 1002 / 1488 / 978 |
| One-bank wave, DFly2 B=6 | 9,884 | 36.05 | 1126 / 1002 / 1410 / 1000 |
| Dense FP16 trial | 12,421 | 19.42 | 0 / 0 / 0 / 0 |
| 16 chunks, mapped experts | 11,847 | 23.18 | 0 / 0 / 0 / 0 |

## BF16 and FP16 serial logits

| max_absolute | relative_rms | native_top1 | fp16_top1 |
| --- | --- | --- | --- |
| 3.014101505279541 | 0.13049194978936035 | 2491 | 2491 |
