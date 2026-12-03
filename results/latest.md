# Autoresearch Cycle 15 on server60

Cycle 15 parallelizes the six single-token MoE down projections, then reduces them in the original FP32 order. The IQ1 gate/up kernel for five- and six-row batches now reads each BF16 input fragment once when multiple rows select the same resident expert. Both changes passed isolated output comparisons and improved real Mix-128G decode. The final release has the same five optimized SM 8.6 instruction sequences as the serving trial. [Instruction comparison](cycle15-evidence/decode-sass-comparison.txt)

All trials used the `b6c965c` baseline or its Cycle 15 working tree, the fixed four RTX 3090 UUIDs, CUDA 12.4, Nsight Systems 2026.5.2.323 and Nsight Compute 2026.4.0.0. The checkpoint was the installed DeepSeek-V4.1-Flash-1017 abliterated Mix-128G. The final default uses exact checkpoint GGUF weights, native BF16 inputs and KV, and FP32 accumulation. [Checkpoint manifest](cycle15-evidence/checkpoint.txt) · [GPU identities and PCIe limits](cycle15-evidence/gpu-capabilities.csv)


## Decode

| Mode | Cycle 14 tok/s | Cycle 15 tok/s | Change | Cycle 15 median SSE ITL | Maya historical target |
| --- | ---: | ---: | ---: | ---: | ---: |
| AR=1 | 37.74 | 38.91 | +3.1% | 25.33 ms | 37.9 tok/s |
| DSpark K=4 | 41.04 | 42.84 | +4.4% | 0.037 ms | 48.1 tok/s |
| DSpark K=5 | 43.14 | 44.95 | +4.2% | 0.030 ms | 48.1 tok/s |

The AR result uses five untraced 96-token Fibonacci requests on each build. The base median ITL was 26.34 ms. The candidate's first request took 8,191.83 ms to the first token versus 508.33 ms for the base. The next four candidate requests had TTFT of 329.66–331.64 ms. A separate repeat on the final build showed 8,371.26 ms at the client. The request trace places 7.87 s before scheduler admission and 490.35 ms between admission and first token. The source of the admission delay remains unresolved. This time is outside the decode window used for the token rate. [Request trace](cycle15-evidence/native-serving/requests.jsonl) · [Scheduler trace](cycle15-evidence/native-serving/steps.jsonl)

DSpark uses the same 96-token test and sampling settings as the Cycle 14 receipt. K=5 kept the same 18 verify steps and 78 accepted proposals. Mean reported verification latency fell from 112.29 to 108.21 ms. K=4 measured 96.27 ms per verify. SSE ITL includes deltas emitted in the same speculative burst. Maya's historical DSpark target is from 131K. The decode table compares local short requests to that numerical target. [AR base](cycle15-evidence/c14-ar-untraced/c1-median.json) · [AR candidate](cycle15-evidence/ar-down-untraced/c1-median.json) · [DSpark K=4](cycle15-evidence/dspark-4/serve.log) · [DSpark K=5](cycle15-evidence/dspark-5/serve.log)


## Nsight Systems

The timed windows include traced kernels and copies but exclude model load. The decode windows run from the first to last SSE delta. Times for kernel groups and copies are summed across GPUs. Per-GPU activity is a union of intervals. Graph-level C=1 timings are in the audit. The node traces below resolve every kernel inside each graph.

| Profile | GPU 0 active | GPU 1 | GPU 2 | GPU 3 | All GPUs idle | P2P sum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cycle 14 16K cold | 74.66% | 76.36% | 79.92% | 73.61% | 388.11 ms | 138.32 ms |
| Async prefill trial 16K cold | 75.24% | 77.00% | 80.05% | 73.83% | 358.20 ms | 139.61 ms |
| AR=1 Cycle 14 | 24.73% | 24.65% | 24.21% | 25.01% | 18.48 ms | 0.80 ms |
| AR=1 Cycle 15 | 25.28% | 24.48% | 23.71% | 25.33% | 15.48 ms | 0.80 ms |
| DSpark K=4 Cycle 14, graph | 24.79% | 26.60% | 26.94% | 21.40% | 9.32 ms | 1.92 ms |
| DSpark K=4 Cycle 15, node | 23.75% | 27.24% | 26.45% | 22.22% | 5.68 ms | 1.03 ms |
| DSpark K=5 Cycle 14 | 25.24% | 25.84% | 26.96% | 21.48% | 6.85 ms | 0.97 ms |
| DSpark K=5 Cycle 15 | 24.10% | 26.51% | 27.23% | 21.75% | 5.88 ms | 0.97 ms |

The traced 48-token AR down projection fell from 211.72 to 168.26 summed kernel ms across 1,880 launches. In the K=5 trace, grouped MoE fell from 700.33 to 648.32 summed ms across 774 launches. The baseline used CUDA graphs throughout steady decode. Its AR graph launch calls used 32.49 summed CPU ms across 95 token intervals, while the four GPUs were simultaneously idle for only 17.73 ms. K=4 and K=5 graph launch calls used 13.01 and 11.74 ms. The logs include kernel launch, queue, and synchronization data. [Baseline audit](cycle15-evidence/baseline-audit.md) · [AR nodes](cycle15-evidence/ar-down-node.timeline.json) · [K=4 nodes](cycle15-evidence/c15-ds4-node.timeline.json) · [K=5 nodes](cycle15-evidence/verify-gate-up-ds5.timeline.json)

The 16K cold base trace attributes 21.23 summed GPU seconds to routed MMA, 12.28 to sparse MLA, 10.54 to dense GGUF MMA, 9.94 to HC mixes, and 2.58 to sparse routed GEMV. The forward peer handoffs occupied 108.72 summed ms, including 37.11 ms with no GPU kernel active. Prefix snapshots issued 1,270 128 KiB device-to-host copies taking 9.10 ms and 10 full-ring copies taking 0.67 ms. Only 0.57 ms of the 128 KiB copy time had no GPU kernel active. The overlap totals describe the traced transfers directly. The first 4K request accumulated 35.57 ms of Engram waits on GPU 0. The later 16K request accumulated 0.09 ms with an already exercised Engram cache. Both had zero cached prompt tokens. [Top 20 by request](cycle15-evidence/c14-ar.timeline.json) · [CUDA kernel report](cycle15-evidence/c14-ar-stats_cuda_gpu_kern_sum.csv) · [Transfers](cycle15-evidence/c14-ar-stats_cuda_gpu_mem_time_sum.csv) · [Copy overlap](cycle15-evidence/c14-prefill-copy-overlap.csv) · [CUDA API](cycle15-evidence/c14-ar-stats_cuda_api_sum.csv)


## Nsight Compute

These are medians from targeted standalone captures. Nsight Compute left the GPU clocks and caches uncontrolled. Tensor and DRAM percentages use Nsight's sustained peak rates. Occupancy is achieved active warps. Stalls are percentages of active warp cycles. GPU kernel timings in this table differ from serving throughput.

| CUDA kernel | ms | Tensor % | DRAM % | L1 % | L2 % | Occupancy % | Largest measured stalls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| IQ1_S 32-route gate/up, resident | 9.3764 | 19.81 | 11.88 | 67.13 | 72.05 | 33.14 | long scoreboard 43.24% / wait 17.97% / short scoreboard 11.40% |
| IQ1_S 32-route gate/up, mapped | 134.7878 | 1.37 | 0.06 | 37.05 | 76.18 | 33.23 | long scoreboard 75.90% / barrier 19.64% / wait 1.12% |
| IQ1_S 32-route down, resident | 3.0816 | 32.64 | 27.81 | 48.26 | 76.98 | 49.31 | long scoreboard 41.40% / wait 15.94% / short scoreboard 10.40% |
| IQ1_S 32-route down, mapped | 51.4039 | 1.80 | 0.45 | 38.47 | 76.23 | 49.80 | long scoreboard 71.56% / barrier 25.65% / wait 0.77% |
| Gate/up, rejected async activation trial | 8.7199 | 23.03 | 12.87 | 36.71 | 84.34 | 33.07 | wait 29.36% / long scoreboard 27.07% / short scoreboard 15.31% |
| Down, rejected async activation trial | 3.3248 | 30.15 | 26.17 | 37.30 | 80.58 | 49.45 | wait 25.99% / long scoreboard 25.80% / short scoreboard 16.13% |
| 64-head BF16 sparse MLA | 20.7482 | 2.86 | 0.73 | 21.59 | 28.80 | 33.04 | long scoreboard 47.60% / barrier 44.34% / lg throttle 1.87% |
| Sparse MLA, rejected L1 bypass | 37.0192 | 1.51 | 0.41 | 19.54 | 26.74 | 32.54 | barrier 55.74% / long scoreboard 32.21% / lg throttle 6.43% |
| Q8_0 BF16 MMA, M=1024 | 2.0101 | 14.63 | 33.60 | 68.64 | 77.40 | 54.38 | mio throttle 33.61% / long scoreboard 24.41% / lg throttle 14.11% |
| Q6_K BF16 MMA, M=1024 | 1.6217 | 18.32 | 16.33 | 54.83 | 82.24 | 31.36 | long scoreboard 32.57% / wait 13.96% / short scoreboard 5.09% |
| Q5_K BF16 MMA, M=1024 | 2.1344 | 13.96 | 6.33 | 19.50 | 90.42 | 31.23 | long scoreboard 41.54% / wait 15.81% / short scoreboard 10.38% |
| Q4_K BF16 MMA, M=1024 | 1.4792 | 20.12 | 5.87 | 16.79 | 93.27 | 41.35 | long scoreboard 32.39% / wait 16.08% / short scoreboard 12.41% |
| Q8_0 opt-in INT8 MMA, M=1024 | 2.7248 | 5.47 | 5.18 | 80.35 | 92.86 | 44.17 | long scoreboard 65.42% / wait 13.49% / short scoreboard 3.08% |
| Q8_0 GEMV, M=1 | 0.0414 | 0.00 | 64.15 | 92.00 | 7.41 | 87.70 | long scoreboard 70.07% / wait 4.59% / short scoreboard 3.39% |
| Q8_0 tiled GEMV, M=5 | 0.0908 | 0.00 | 29.41 | 57.28 | 45.85 | 76.34 | long scoreboard 23.81% / mio throttle 18.98% / barrier 15.20% |
| Q8_0 tiled GEMV, M=6 | 0.1032 | 0.00 | 25.99 | 54.29 | 53.00 | 64.20 | long scoreboard 25.02% / mio throttle 18.41% / barrier 16.05% |
| AR down, resident, Cycle 14 | 0.0785 | 0.00 | 22.18 | 92.10 | 22.08 | 67.94 | long scoreboard 60.08% / short scoreboard 9.73% / wait 9.10% |
| AR down, resident, Cycle 15 | 0.0618 | 0.00 | 28.22 | 92.49 | 18.28 | 92.74 | long scoreboard 50.30% / short scoreboard 9.91% / wait 8.40% |
| AR down, one mapped expert, Cycle 14 | 0.2427 | 0.00 | 6.14 | 92.17 | 21.55 | 68.09 | long scoreboard 88.77% / short scoreboard 2.58% / wait 2.57% |
| AR down, one mapped expert, Cycle 15 | 0.2044 | 0.00 | 7.30 | 92.50 | 18.76 | 96.87 | barrier 67.22% / long scoreboard 25.03% / wait 2.25% |
| Verify gate/up, M=5, Cycle 14 | 0.5056 | 0.00 | 14.19 | 95.93 | 17.94 | 40.59 | long scoreboard 56.89% / wait 14.58% / short scoreboard 5.41% |
| Verify gate/up, M=5, Cycle 15 | 0.4580 | 0.00 | 15.78 | 94.25 | 19.56 | 40.52 | long scoreboard 58.28% / wait 10.01% / short scoreboard 6.99% |
| Verify gate/up, M=6, Cycle 14 | 0.5992 | 0.00 | 13.68 | 96.03 | 19.51 | 40.67 | long scoreboard 58.74% / wait 14.07% / short scoreboard 5.44% |
| Verify gate/up, M=6, Cycle 15 | 0.5439 | 0.00 | 15.17 | 94.31 | 22.01 | 40.57 | long scoreboard 58.98% / wait 9.66% / short scoreboard 6.75% |

The full-size resident and mapped IQ1_S fixtures have 192 experts with 32 routes each. Mapped gate/up read 1.92 GB over PCIe for 0.885 GB of packed weights, or 2.17×. The mapped down kernel read 0.965 GB for 0.442 GB, or 2.18×. The six-route IQ1_S AR down kernel moves 202.04 to 257.04 GB/s of DRAM data in the resident fixture, 21.6% to 27.5% of the 936 GB/s nominal device bandwidth. The Q8_0 M=1 GEMV measured 583.85 GB/s, or 62.4% of nominal. [Raw and median counters](cycle15-evidence/ncu-summary.csv) · [Gate/up roofline](cycle15-evidence/c14-gate-roofline.ncu-repz) · [Sparse MLA roofline](cycle15-evidence/c14-mla-roofline.ncu-repz)

Cycles 10–12 share the sampled kernel arithmetic at the benchmarked sizes. The Cycle 10 and 13 spot checks, exact figures, and replay limits are in the baseline audit. The larger matched Q8_0 projection measured 2.725 ms with q8_1 over 2.010 ms with BF16. The aggregate counters indicate exposed load latency and low Tensor Core activity. They leave the individual load contribution unresolved. [Earlier-cycle audit](cycle15-evidence/baseline-audit.md#earlier-cycles)


## Prefill trials

The BF16 async activation trial shortened the resident IQ1_S gate/up kernel and reduced long-scoreboard stalls. The full MoE probe and 16K serving trace were slightly slower. Bypassing L1 for 64-head MLA increased the unprofiled fixture median from 20.463 to 34.016 ms. A full cold-expert bank per GPU copied 347.82 GB H2D at 16K and fell to 985.71 tok/s, versus 1,034.99 tok/s on the matched mapped control. The final build keeps Cycle 14 prefill. [Trial decisions](cycle15-evidence/hypotheses.md) · [Async activation trace](cycle15-evidence/async-ar.timeline.json) · [Cold banks](cycle15-evidence/c14-cold-bank.timeline.json) · [MLA comparison](cycle15-evidence/mla-policy-comparison.log)

## Cold prefill and exact retrieval

The ledger fixture is greedy with a five-token limit. Cold rates divide input tokens by client TTFT. The restored response reused every prompt token except the final token in each case.

| Input tokens | Cycle 14 tok/s | Cycle 15 tok/s | Cold TTFT ms | Restored TTFT ms | Cached tokens | Answers |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1,317 | 397.53 | 398.16 | 3307.68 | 35.82 | 1,316 | 47 / 47 |
| 4,096 | 663.24 | 662.08 | 6186.57 | 39.82 | 4,095 | 47 / 47 |
| 16,384 | 1045.94 | 1039.55 | 15760.68 | 54.41 | 16,383 | 47 / 47 |
| 32,768 | 896.75 | 893.95 | 36655.47 | 79.19 | 32,767 | 47 / 47 |
| 65,536 | 845.40 | 876.71 | 74751.91 | 140.33 | 65,535 | 47 / 47 |
| 131,072 | 744.50 | 744.90 | 175958.23 | 240.29 | 131,071 | 47 / 47 |

[Native serving](cycle15-evidence/native-serving.log) · [64K and 16K generation](cycle15-evidence/long-64k.log) · [131K serving](cycle15-evidence/long-131k-confirmed.log)

The engine reserved 25.00 GiB of mapped host BF16 KV for eight slots of 1,048,576 tokens. Capacity includes generation and is equivalent to 524,288 logical pages of 16 tokens. Pinned host prefix snapshots have a 16 GiB cap and capture up to 131,072 prefix tokens. Reported free VRAM after the AR serving sweep was 520, 516, 516, and 516 MiB by GPU. The maximum configured context was reserved, and end-to-end retrieval quality was exercised through 131,072 tokens. [Startup and memory](cycle15-evidence/native-serving/serve.log)


## Concurrent decode

| C | Aggregate decode tok/s | Aggregate E2E tok/s | Steady decode tok/s | Median stream tok/s | Median SSE ITL ms | Median TTFT ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 83.41 | 77.14 | 123.91 | 25.45 | 31.52 | 777.53 |
| 8 | 82.44 | 79.86 | 135.66 | 13.06 | 57.99 | 1441.24 |

Steady rate counts only ticks with all streams ready to decode and no prefill rows ready. Cycle 14 measured 120.07 and 136.19 tok/s at C=4 and C=8 respectively. [C=4 streams](cycle15-evidence/native-serving/c4-sustained.json) · [C=8 streams](cycle15-evidence/native-serving/c8-sustained.json)

## Quality and checks

| Gate | Result |
| --- | --- |
| Teacher-forced prefill, 640 positions | EAR@10 1.000000, top-1 agreement 100%, mean KL 0.000000 |
| Teacher-forced decode, 640 positions | EAR@10 1.000000, top-1 agreement 100%, mean KL 0.000000 |
| 4K serial versus rolling prefill | Maximum absolute logit difference 0.000000000 |
| Fibonacci, stochastic sampling, SSE cancellation | Fibonacci returned 55. Sampling, survivor and replacement requests passed. |
| 16K generation | All 112 output tokens emitted and retrieval returned 47. |
| Compiler resources | No register spills in 1,139 GGUF, seven DFly2, or 26 attention entries. The new direct down kernels use 38–39 registers per thread. The grouped IQ1_S and IQ1_M gate/up kernels use 94 and 115. |
| Workspace unit and integration tests | 161 passed with seven ignored. Two separately selected real-weight CUDA tests passed. |
| Formal verification | All 19 configurations passed, including four liveness checks. All 24 broken mutations were caught. |

[Prefill EAR](cycle15-evidence/ear-prefill/ear10-20261203-070351.json) · [Decode EAR](cycle15-evidence/ear-decode/ear10-20261203-070541.json) · [4K parity](cycle15-evidence/parity.log) · [SSE cancellation](cycle15-evidence/native-serving/live-cancellation.json) · [16K generation](cycle15-evidence/long-64k/generation-cold.json) · [Compiler audit](cycle15-evidence/kernel-resources-final.txt) · [Workspace](cycle15-evidence/workspace.log) · [Real weights](cycle15-evidence/cuda-real.log) · [Formal](cycle15-evidence/formal.log)

The first 131K server completed both requests and shut down normally after the terminal session stopped supervising the parent cycle runner. A supervised 131K rerun passed in 278 seconds of its 300-second cap. The 64K runner completed successfully in 224 seconds. Editing the local evidence wrapper interrupted its post-run snapshot, so no separate 64K GPU-after CSV was captured. [131K cycle receipt](cycle-20261203-071400.json) · [64K cycle receipt](cycle-20261203-070006.json) · [First 131K server shutdown](cycle15-evidence/long-131k/shutdown.json)

## Handback

Mock and rig cycles passed. The rig retry completed in 213 seconds of its 300-second cap and verified both generated programs. Transfer probes measured 26.26–26.27 GB/s pinned H2D, 24.47–26.09 GB/s pinned D2H, and 26.05–26.27 GB/s directional P2P. The first rig attempt reached the Ruby quality check without Ruby on its PATH. The successful retry used the already-installed Ruby 3.3.8 runtime. [Mock receipt](cycle-20261203-071038.json) · [Rig receipt](cycle-20261203-072040.json) · [Ruby quality check and rig metrics](cycle15-evidence/rig-confirmed.log)

All four GPUs reported 0% utilization and no CUDA compute processes at handback. The Cycle 15 source changes are uncommitted. Raw profiling, benchmark, and check evidence is ignored by Git under `results/cycle15-evidence/`. [Final GPU inventory](cycle15-evidence/gpu-final.csv) · [Final binary and source hashes](cycle15-evidence/final.sha256)
