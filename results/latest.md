# Cycle 10 · Native SM 8.6 prefill and target verification

Mix-128G cold prefill rose from **132.34 to 420.73 tok/s at 4K** and
from **135.85 to 404.55 tok/s at 16K**. The matched 1,024-row
profile put GPU 1 resident MoE at **44.61 ms/layer**, from
**43.92 ms/layer**. All cold and restored retrievals returned 47. The previous default with
DMA reached 381.53 and 377.18 tok/s on these fixtures.

Base revision 669b896 and the Cycle 10 worktree ran on server60 with four
RTX 3090s, fixed [11, 8, 11, 10] layer placement, and GPU 1 at PCIe Gen4 ×8.
The checkpoint was DeepSeek-V4.1-Flash-1017 abliterated Mix-128G.
The matched long-prefill control and the final candidate use mapped
cold-expert weights. Live tests used loopback Responses SSE, reasoning disabled, and seed 42 on single
requests. Sampling was greedy or T=0.7, p=0.9 as labeled.

[Hypothesis](cycle10-evidence/hypothesis.md) · [Checkpoint files](cycle10-evidence/checkpoint-files.txt)
· [Binary hashes](cycle10-evidence/binary.sha256) · [Source hashes](cycle10-evidence/source.sha256)
· [Metrics JSON](cycle10-evidence/metrics.json).
All tests and benchmarks ran through the 300-second cycle runner.

## Kernel probes

Base → Cycle 10 on GPU 0 with warm synthetic weights, N=2,304 and K=5,120.
The separate precision gate used real weights.

| Format | M=64 (µs) | M=256 (µs) | M=1024 (µs) |
| --- | --- | --- | --- |
| IQ1_S | 130.3 → 108.7 | 313.4 → 144.6 | 1,376.4 → 512.2 |
| IQ1_M | 184.3 → 113.5 | 501.9 → 175.5 | 1,997.0 → 603.7 |
| IQ2_XXS | 158.2 → 137.9 | 312.6 → 243.6 | 1,147.1 → 803.1 |
| Q4_K | 175.5 → 166.4 | 402.7 → 264.3 | 1,418.0 → 821.0 |
| Q5_K | 189.3 → 188.9 | 473.2 → 271.3 | 2,136.1 → 1,073.2 |
| Q6_K | 288.9 → 251.8 | 665.1 → 263.9 | 2,800.0 → 1,044.7 |
| Q8_0 | 155.2 → 152.5 | 250.0 → 243.8 | 883.1 → 869.6 |

| Format | M=1 (µs) | M=2 (µs) | M=4 (µs) | M=5 (µs) | M=6 (µs) | M=8 (µs) |
| --- | --- | --- | --- | --- | --- | --- |
| IQ1_S | 12.5 → 12.5 | 26.6 → 26.6 | 32.4 → 28.5 | 32.5 → 28.7 | 32.6 → 28.9 | 33.3 → 29.4 |
| IQ1_M | 15.3 → 15.7 | 27.1 → 27.7 | 42.9 → 35.1 | 50.9 → 35.2 | 50.0 → 35.4 | 51.2 → 35.6 |
| IQ2_XXS | 16.8 → 17.2 | 28.4 → 29.1 | 43.5 → 44.2 | 53.0 → 43.9 | 60.7 → 44.0 | 56.0 → 44.4 |
| Q4_K | 21.1 → 21.1 | 44.0 → 44.1 | 50.7 → 51.3 | 51.1 → 51.4 | 51.4 → 51.8 | 52.6 → 52.9 |
| Q5_K | 21.6 → 21.6 | 45.8 → 45.9 | 57.3 → 57.5 | 80.6 → 68.4 | 76.4 → 76.5 | 67.5 → 67.6 |
| Q6_K | 20.9 → 21.0 | 32.9 → 32.9 | 47.8 → 47.9 | 57.5 → 57.6 | 65.4 → 65.5 | 65.3 → 65.7 |
| Q8_0 | 20.8 → 20.9 | 30.7 → 30.8 | 46.0 → 46.4 | 55.6 → 56.1 | 63.0 → 63.4 | 63.9 → 64.1 |

[Base probe](cycle10-evidence/baseline-probe.log) · [Cycle 10 probe](cycle10-evidence/final-probe.log)
· [Forced MMA sweep](cycle10-evidence/final-forced-probe.log).

The selected paths stage packed blocks with warp-cooperative loads. IQ1
uses exact BF16 grid values and aligned matrix loads for both MMA
operands in prefill. Large IQ1 dense prefill uses eight warps. Q4_K and
Q5_K use the direct weight path for narrow dense batches. Small-batch IQ1
and IQ2_XXS use staged weights at four rows and up. Grouped wo_a uses a
16-token staged Q5_K MMA tile at 16–32 rows, then a 32-token tile.
The default MoE path loads packed expert weights from GPU memory or
mapped host memory. The staged transfer-bank path remains opt-in
with DS_GGUF_PREFILL_DMA=1 and uses the direct weight kernels.

| Kernel | Threads per block | Registers per thread | Shared memory per block |
| --- | ---: | ---: | ---: |
| IQ1_S dense prefill, eight warps | 256 | 72 | 18,944 B |
| IQ1_S routed gate/up, four warps | 128 | 80 | 13,632 B |
| IQ2_XXS routed down, four warps | 128 | 60 | 9,280 B |

At eight groups, K=4,096, and rank 1,024, grouped Q5_K wo_a took
215.77 µs at 16 rows, compared with 349.69 µs for the earlier fallback.
[Grouped projection probe](cycle10-evidence/grouped-qualified-probe.log).

Double-buffered activation copies increased several kernel times. Packed
BF16 conversion and matrix staging on other weight formats lacked a
consistent gain. The routed verify probe favored MMA when six experts
handled nearly every row. With sparse routes, the scalar grouped path
usually won, so verify keeps that path. The pair-per-warp gate/up
prototype saved 768 B per block and lowered the 16-route gate/up time
from 2.774 to 2.520 ms. At four routes it took 2.475 ms, from 2.185 ms.
Eight separate warps took 2.630 ms at 16 routes with 23,040 B of shared
memory. The production 16-route kernel uses four separate warps.

[Sync layout](cycle10-evidence/layout-sync-ordered.log)
· [Async layout](cycle10-evidence/layout-async-only-ordered.log)
· [Grouped Q5_K](cycle10-evidence/grouped-qualified-probe.log)
· [Routed verify scalar](cycle10-evidence/spec-moe-scalar.log)
· [Routed verify MMA](cycle10-evidence/spec-moe-packed.log)
· [Gate/up](cycle10-evidence/paired-gate-up.log).

## Cold and restored Mix-128G retrieval

Cold throughput counts native prefill rows divided by scheduler prefill
time. TTFT measures the first SSE text delta. Save and restore are
scheduler spans. The cache repeat uses the same prompt.

| Prompt tokens | Build | Cold tok/s | Cold TTFT ms | Restored TTFT ms | Save ms | Restore ms | Cached tokens | Cold / restored |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1,317 | 669b896 | 105.19 | 12,665.49 | 52.14 | 107.46 | 16.53 | 1,316 | 47 / 47 |
| 1,317 | Cycle 10 | 251.58 | 5,378.15 | 50.73 | 96.32 | 16.16 | 1,316 | 47 / 47 |
| 4,096 | 669b896 | 132.34 | 31,084.83 | 51.01 | 103.83 | 14.25 | 4,095 | 47 / 47 |
| 4,096 | Cycle 10 | 420.73 | 9,887.27 | 51.56 | 114.53 | 16.50 | 4,095 | 47 / 47 |
| 16,384 | 669b896 | 135.85 | 120,771.51 | 65.62 | 117.60 | 17.47 | 16,383 | 47 / 47 |
| 16,384 | Cycle 10 | 404.55 | 40,670.58 | 66.04 | 114.45 | 17.97 | 16,383 | 47 / 47 |

The same Cycle 10 retrieval fixtures were repeated with the scheduler
trace disabled.

| Prompt tokens | Cold TTFT ms | Restored TTFT ms |
| --- | --- | --- |
| 1,317 | 5,385.38 | 50.76 |
| 4,096 | 9,951.48 | 52.75 |
| 16,384 | 40,812.81 | 68.69 |

The isolated MoE profile runs one 1,024-row stage serially on the same
calibration prompt before and after. Time is the mean per layer.
In the mapped-weight run, the reported tensor MoE phase includes mapped
experts on GPUs 0, 2, and 3. GPU 1 uses resident weights in both runs.

| GPU | Layers | Route plan ms | Sparse ms | Resident ms | Cold path ms |
| --- | --- | --- | --- | --- | --- |
| 0 | 11 | 0.31 → 0.27 | 7.81 → 6.65 | 47.91 → 62.41 | 7.47 → 0.00 |
| 1 | 8 | 0.29 → 0.26 | 4.69 → 4.24 | 43.92 → 44.61 | 0.00 → 0.00 |
| 2 | 11 | 0.31 → 0.26 | 11.91 → 10.53 | 55.42 → 54.87 | 8.51 → 0.00 |
| 3 | 10 | 0.34 → 0.26 | 9.19 → 8.28 | 51.04 → 49.11 | 2.86 → 0.00 |

[Base mapped-weight serving](cycle10-evidence/baseline-mapped-ar1.log)
· [Base default DMA serving](cycle10-evidence/baseline-ar1.log)
· [Cycle 10 serving](cycle10-evidence/final-ar1.log)
· [Base MoE profile](cycle10-evidence/baseline-moe-profile/serve.log)
· [Cycle 10 MoE profile](cycle10-evidence/final-moe-profile/serve.log).

## Decode and concurrency

Decode throughput, SSE ITL and TTFT come from runs with scheduler
tracing disabled. Draft and verify phase medians come from the
matched scheduler records.

| Mode | Fixture | Output tokens | Decode tok/s | SSE ITL p50 ms | TTFT ms | Draft p50 ms | Verify p50 ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| AR=1 | Fibonacci 96 | 96 | 36.20 | 27.57 | 381.38 | not measured | not measured |
| AR=1 | Fibonacci 208 | 208 | 34.13 | 28.64 | 383.48 | not measured | not measured |
| AR=1 | Counting 64 | 64 | 34.52 | 28.87 | 336.67 | not measured | not measured |
| AR=1 | Stochastic counting 64 | 64 | 35.34 | 27.95 | 335.70 | not measured | not measured |
| DSpark K=4 | Fibonacci 96 | 96 | 38.09 | 0.03 | 457.80 | 9.91 | 109.00 |
| DSpark K=4 | Fibonacci 208 | 208 | 32.45 | 0.03 | 464.04 | 9.97 | 113.64 |
| DSpark K=4 | Counting 64 | 64 | 29.03 | 0.02 | 395.78 | 9.86 | 109.10 |
| DSpark K=4 | Stochastic counting 64 | 64 | 42.55 | 0.02 | 394.13 | 9.57 | 126.69 |
| DSpark K=5 | Fibonacci 96 | 96 | 39.17 | 0.02 | 456.59 | 10.09 | 124.08 |
| DSpark K=5 | Fibonacci 208 | 208 | 32.96 | 0.03 | 459.71 | 10.17 | 130.02 |
| DSpark K=5 | Counting 64 | 64 | 27.66 | 0.03 | 391.54 | 10.18 | 123.49 |
| DFly2 B=6 | Fibonacci 96 | 96 | 38.68 | 0.03 | 458.25 | 14.39 | 120.14 |
| DFly2 B=6 | Fibonacci 208 | 208 | 31.76 | 0.03 | 458.52 | 14.55 | 127.36 |
| DFly2 B=6 | Counting 64 | 64 | 30.76 | 0.02 | 393.22 | 14.34 | 125.16 |
| DFly2 B=6 | Stochastic counting 64 | 64 | 41.65 | 0.01 | 391.26 | 14.22 | 123.36 |

The eager per-GPU decode profile uses a warmup request and sums the
four stage measurements. Serving used the engine's own timing and
scheduler records.

| Target rows | Total ms | Dense attention, norms and mHC ms | Routed MoE ms |
| --- | --- | --- | --- |
| 1 | 30.71 | 11.61 | 9.90 |
| 5 | 101.32 | 28.60 | 60.43 |
| 6 | 116.81 | 30.71 | 71.70 |

Each stream generated 64 tokens. Steady throughput uses ticks when all
streams can decode and the scheduler has no pending prefill.

| Mode | C | Aggregate decode tok/s | Steady tok/s | Tick p50 ms | Per stream decode tok/s / TTFT ms |
| --- | --- | --- | --- | --- | --- |
| 669b896 AR=1 | 4 | 62.43 | 101.56 | 9.41 | 21.0 / 1,467.5<br>16.2 / 474.2<br>18.4 / 983.9<br>24.9 / 1,984.3 |
| 669b896 AR=1 | 8 | 62.51 | not measured | not measured | 10.7 / 2,499.8<br>11.7 / 3,058.0<br>8.8 / 979.1<br>14.4 / 4,163.2<br>10.0 / 2,004.1<br>9.3 / 1,485.6<br>12.9 / 3,598.8<br>8.4 / 472.7 |
| Cycle 10 AR=1 | 4 | 69.66 | 100.74 | 9.58 | 19.9 / 691.1<br>18.2 / 334.2<br>25.1 / 1,441.5<br>22.1 / 1,062.6 |
| Cycle 10 AR=1 | 8 | 70.88 | 115.13 | 17.09 | 9.9 / 683.5<br>9.6 / 330.1<br>10.9 / 1,429.7<br>10.4 / 1,053.5<br>12.3 / 2,233.2<br>11.5 / 1,818.4<br>13.3 / 2,654.6<br>14.4 / 3,078.8 |
| Cycle 10 DSpark K=4 | 4 | 53.42 | 76.11 | 12.75 | 16.9 / 1,350.9<br>19.0 / 1,800.8<br>15.4 / 904.2<br>13.9 / 397.0 |
| Cycle 10 DSpark K=4 | 8 | 57.00 | 91.81 | 21.23 | 10.6 / 3,244.1<br>8.1 / 902.6<br>11.5 / 3,753.8<br>9.3 / 2,258.5<br>8.8 / 1,791.0<br>8.4 / 1,336.6<br>9.9 / 2,737.8<br>7.7 / 400.3 |

The SSE runs below used scheduler tracing disabled.

| Mode | C | Aggregate decode tok/s | Per-stream decode tok/s | Per-stream TTFT ms |
| --- | --- | --- | --- | --- |
| AR=1 | 4 | 69.63 | 18.2, 19.9, 22.1, 25.0 | 336.1, 691.3, 1,060.1, 1,439.1 |
| AR=1 | 8 | 71.06 | 9.6, 10.0, 10.4, 11.6, 10.9, 12.3, 14.5, 13.3 | 331.7, 686.6, 1,053.7, 1,819.9, 1,432.4, 2,221.7, 3,073.3, 2,650.3 |
| DSpark K=4 | 4 | 53.46 | 14.0, 19.0, 16.9, 15.4 | 393.3, 1,795.7, 1,341.9, 900.6 |
| DSpark K=4 | 8 | 56.92 | 8.4, 7.7, 8.1, 10.6, 11.4, 8.8, 9.3, 9.9 | 1,348.9, 391.6, 905.4, 3,239.4, 3,742.4, 1,797.8, 2,257.2, 2,744.0 |

[AR=1](cycle10-evidence/final-ar1.log) · [DSpark K=4](cycle10-evidence/final-dspark.log)
· [DSpark K=5](cycle10-evidence/final-dspark-k5.log) · [DFly2](cycle10-evidence/final-dfly2.log).
[Clean AR=1](cycle10-evidence/clean-ar1.log) · [Clean K=4](cycle10-evidence/clean-dspark/c1.json)
· [Clean K=5](cycle10-evidence/clean-dspark-k5/c1.json) · [Clean DFly2](cycle10-evidence/clean-dfly2/c1.json).

## Memory and correctness

The runtime reserved **25.00 GiB native BF16 KV** across eight slots of
1,048,576 tokens each, with 16-token prefix pages. The profile below
shows actual loaded headroom. Host available memory includes reclaimable
cache.

| Mode | GPU 0 used/free MiB | GPU 1 | GPU 2 | GPU 3 | Minimum host available GiB |
| --- | --- | --- | --- | --- | --- |
| AR=1 | 23,658/520 | 22,684/1,494 | 23,662/516 | 23,666/512 | 59.97 |
| DSpark K=4 | 23,672/506 | 22,704/1,474 | 23,666/512 | 23,676/502 | 53.49 |
| DSpark K=5 | 23,666/512 | 22,696/1,482 | 23,658/520 | 23,670/508 | 53.77 |
| DFly2 B=6 | 23,662/516 | 22,696/1,482 | 23,656/522 | 23,666/512 | 53.72 |

- Maximum real-weight FP32 relative RMS was **3.43e-07** across seven
  formats and 11 batch sizes. The test forces small-batch MMA and compares
  with independent single-row native FP32 projections.
  [Projection parity](cycle10-evidence/final-real-parity.log).
- **158** workspace tests passed with **7** ignored. All **19**
  CUDA unit tests passed. All **17** formal configurations and **20** broken
  mutations passed. [Workspace](cycle10-evidence/final-workspace.log)
  · [CUDA](cycle10-evidence/final-cuda-tests.log) · [Formal](cycle10-evidence/final-formal.log).
- The GGUF and DFly2 compiler reports show zero spill stores and loads.
  [Compiler audit](cycle10-evidence/final-ptxas-audit.txt).
- The Rust static scan reported zero errors and no findings on the edited
  lines. [Static scan](cycle10-evidence/qualified-aislop.log).
- The cancellation fixture received a delta, disconnected, and finished a
  concurrent survivor and its replacement at 48 tokens each. A separate
  concise Fibonacci prompt under the 96-token cap and the 208-token
  fixtures executed fib(10) == 55. [Cancellation](cycle10-evidence/final-ar1/live-cancellation.json)
  · [Fibonacci 96 check](cycle10-evidence/final-ar1/fibonacci-96-smoke-check.json).
- **Not measured** in Cycle 10 are 512K and 1M retrieval, multi-turn tool
  quality, 131K prefill, and hardware stall counters. The live fixtures
  exercised contexts through 16,384 tokens.

### Serial and pipelined 4K logit parity

| Build and configuration | Maximum absolute difference | Gate | Receipt |
| --- | --- | --- | --- |
| Cycle 8 historical debug test | 0.000000000 | passed | [Log](cycle10-evidence/../cycle8-evidence/four-stage-logits.log) |
| 669b896 exact release control | 0.000000000 | passed | [Log](cycle10-evidence/base-669b896-logit.log) |
| Pre-Cycle-10 release binary | 10.625781059 | failed | [Log](cycle10-evidence/baseline-logit-same-checkpoint.log) |
| First candidate, debug | 3.267667532 | failed | [Log](cycle10-evidence/dma-regression/final-serial-pipelined.log) |
| First candidate, release | 2.780743122 | failed | [Log](cycle10-evidence/candidate-logit-release.log) |
| First candidate, expert DMA disabled | 0.000000000 | passed | [Log](cycle10-evidence/candidate-logit-no-dma.log) |
| Original MoE kernel, DMA on | 1.436721802 | failed | [Log](cycle10-evidence/repaired-serial-pipelined.log) |
| Cycle 10 default, mapped weights | 0.000000000 | passed | [Log](cycle10-evidence/qualified-serial-pipelined.log) |

The logit check uses the same 4,096-token fixture and requires maximum
absolute difference below 0.001 in the existing test. The Cycle 10
research target is below 0.0001. The first candidate failed with
cold-expert DMA enabled. Restoring the original MoE arithmetic
alone also failed. The final default uses mapped cold-expert weights.
The DMA-enabled timings remain experimental.

All final serving processes exited with status zero. The mapped baseline
finished its requests and wrote its timing data before the cycle reached
its deadline during shutdown. The passive check then found all four GPUs
idle. All four cards returned to **1 MiB used and zero compute applications**
after the final run. Project Maya stayed
stopped. [Final GPU state](cycle10-evidence/gpu-final.csv).

## Project Maya and Cycle 9B

Project Maya's historical Mix-128G references are about 37.9 tok/s
without draft, 48.1 tok/s with DSpark at 131K, and 1,821 prefill tok/s
at 131K. The 63.4 tok/s calibration figure uses a separate workload.
Cycle 8 reached 379.15 and 373.80 cold prefill tok/s at 4K and 16K.
The Cycle 9B Mix-128G Fibonacci 96 figures were 36.09 AR=1,
36.53 DSpark K=4, and 39.96 DFly2 B=6. These Maya values are historical
references. [Cycle 9B receipt](cycle10-evidence/cycle9b.md).
