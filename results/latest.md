# Autoresearch Cycle 16 on server60

Cycle 16 stages the visible, exact compressed BF16 KV in one reusable device buffer per GPU for rolling prefill. The first two devices reserve 64 MiB each and the last two reserve 128 MiB each. This covers 131,072 positions at the checkpoint's compression ratios. Mapped host KV remains the source of truth for indexer reads, decode, prefix restoration, and chunks that exceed the buffer. Attention reads the copy on the same stream. Local KV publication and the upstream handoff already order its input. The reserved model capacity is 25.00 GiB, eight slots of 1,048,576 tokens including generation. This is 524,288 logical pages of 16 tokens. Pinned prefix snapshots have a 16 GiB cap. The final eight-slot serving sweep loaded 12,568 resident experts and reported 382–456 MiB free per GPU after C=8. The 131K run retained 12,567 resident experts and reported 396–462 MiB free after the benchmark. The 64K configuration used 64 prefill chunks and placed the same 12,559 experts as its Cycle 15 control. Cycle 15 had observed 12,567 and 12,568 residents on different starts. The mapped and initial device-KV Nsight runs both placed 12,550 experts.

All trials used the fixed four RTX 3090 UUIDs, CUDA 12.4, and the abliterated DeepSeek-V4.1-Flash-1017 Mix-128G checkpoint. The comparison starts at revision `7c1b93c`. The copy path can be disabled with `DS_GGUF_PREFILL_KV_DEVICE=0`. [Hypotheses and decisions](cycle16-evidence/hypotheses.md) · [Checkpoint manifest](cycle15-evidence/checkpoint.txt)

## Cold and restored prefill

| Input tokens | Cycle 15 tok/s | Cycle 16 tok/s | Cold TTFT ms | Restored TTFT ms | Cached tokens | Answers cold / restored |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 1,317 | 398.16 | 465.44 | 2829.58 | 37.88 | 1,316 | 47 / 47 |
| 4,096 | 662.08 | 775.74 | 5280.13 | 37.85 | 4,095 | 47 / 47 |
| 16,384 | 1,039.55 | 1,274.26 | 12857.63 | 55.96 | 16,383 | 47 / 47 |
| 32,768 | 893.95 | 1,062.45 | 30842.06 | 88.51 | 32,767 | 47 / 47 |
| 65,536 | 876.71 | 1,025.70 | 63894.02 | 143.37 | 65,535 | 47 / 47 |
| 131,072 | 744.90 | 859.56 | 152488.09 | 233.39 | 131,071 | 47 / 47 |

Cold rates use input tokens divided by client TTFT on the greedy ledger fixture. The expected answer is 47. The restored requests used the same prompt and a five-token output limit. [Native serving](cycle16-evidence/native-final.log) · [Host and device memory](cycle16-evidence/native-final/warm-memory.json) · [64K serving](cycle16-evidence/64k.log) · [131K serving](cycle16-evidence/131k.log)

## Nsight Systems

| 16K cold window | Mapped KV | Device KV | Device KV + narrow DMA trial | Device KV + 32-route DMA |
| --- | ---: | ---: | ---: | ---: |
| Request wall time, s | 15.86 | 13.09 | 27.11 | 14.95 |
| GPU 0 / 1 / 2 / 3 active, % | 74.66 / 76.36 / 79.92 / 73.61 | 75.64 / 73.58 / 77.37 / 70.49 | 79.06 / 78.78 / 82.70 / 78.69 | 61.77 / 65.32 / 69.90 / 65.39 |
| All GPUs idle within the request, ms | 388.11 | 396.22 | 442.84 | 383.21 |
| Sparse MLA, summed GPU s | 12.283 | 1.035 | 1.232 | 1.078 |
| Routed MMA, summed GPU s | 21.233 | 22.112 | 67.715 | 21.826 |
| Routed MMA launches | 1,280 | 1,280 | 8,666 | 8,666 |
| Dense GGUF MMA, summed GPU s | 10.536 | 11.057 | 12.360 | 11.347 |
| HC-mix dot/square, summed GPU s | 9.939 | 0.322 | 0.378 | 0.319 |
| Sliding-window scatter, summed GPU s | 2.440 | 2.488 | 1.174 | 1.142 |
| H2D, GB | 0.403 | 4.538 | 31.020 | 31.020 |

Kernel times sum across all four GPUs and can overlap. The H2D totals use source and destination memory kinds because Nsight labels some pinned-host transfers to GPUs 1–3 as peer copies. The trace identifies P2P activations through `cudaMemcpyPeerAsync`. [Mapped trace](cycle15-evidence/c14-ar.timeline.json) · [Device trace](cycle16-evidence/kv-device.timeline.json) · [Narrow DMA trace](cycle16-evidence/kv-dma.timeline.json) · [32-route DMA trace](cycle16-evidence/kv-wide-dma.timeline.json) · [Copies by memory kind](cycle16-evidence/pcie-timeline.csv)

The slow HC-mix launches on the mapped run totaled 9.716 s. 9.684 s overlapped another kernel on the same GPU, chiefly sparse MLA. Across all HC-mix launches, 94.5 ms had no other same-GPU kernel active. The slow sliding-window scatter launches spent 2.435 of 2.440 summed seconds overlapping dense projections. The scatter writes consecutive BF16 pairs into a device allocation. The compressed KV append actually writes mapped memory and spent 16.35 summed ms in the mapped 16K run. This evidence supports keeping the scatter and HC arithmetic. [Same-GPU overlap](cycle16-evidence/hc-overlap-base.csv) · [Overlap with device KV](cycle16-evidence/hc-overlap-device.csv)

The existing opt-in routed-only double-buffer DMA copied 26.48 GB of expert weights beyond the same KV and Engram traffic. It switched off the 32-route kernel, synchronized to read route descriptors on the host, and launched separate kernels per staged expert. The 32-route variant retains the same packed-weight kernel and route partition for resident and staged experts. On matched serving it improved the opt-in DMA path from 605 to 1,098 tok/s. The mapped expert default measured 1,255 tok/s. Both DMA trials transferred 31.020 GB total H2D. In the mixed 192-expert fixture, mapped weights took 43.28 ms, narrow DMA took 75.74 ms, and 32-route DMA took 23.33 ms. The mapped and 32-route DMA fixture output digests matched in all three repeats. [Serving log](cycle16-evidence/kv-wide-dma.log) · [Fixture runs](cycle16-evidence/wide-dma)

## Nsight Compute

Measured three sampled launches per variant on the same isolated 1,024-row, 64-head MLA fixture. Only compressed KV placement changed, using the same CUDA binary, inputs, and indices. The kernel counters exclude the serving-time PCIe copy.

| Counter | Mapped BF16 | Device BF16 |
| --- | ---: | ---: |
| Kernel duration, ms | 20.912 | 1.511 |
| Tensor pipe activity, % elapsed peak | 2.90 | 39.23 |
| DRAM throughput, % elapsed peak | 0.73 | 20.38 |
| Achieved warp occupancy, % | 32.90 | 32.77 |
| Long scoreboard, % active warp cycles | 29.66 | 11.54 |
| Barrier, % active warp cycles | 59.65 | 12.76 |
| Short scoreboard, % active warp cycles | 0.70 | 10.10 |
| L1 sector hit, % | 21.48 | 21.58 |
| PCIe reads, bytes | 603,979,776 | 0 |

The mapped MoE PCIe amplification in the Cycle 15 full-width fixture was 2.17× for gate/up and 2.18× for down. This cycle's staged copy total describes the serving workload. Kernel-level PCIe amplification across the same real routes was not measured. In the matched synthetic mixed gate fixture, 48 mapped experts held 221,184,000 bytes across gate/up. The mapped kernel read 483,345,408 PCIe bytes, or 2.19×. A sampled 32-route staged expert kernel read zero PCIe bytes after the bulk copy. Each selected expert's DMA copies the packed matrices once. [Mixed mapped counters](cycle16-evidence/wide-dma/mapped-gate.csv) · [Staged counters](cycle16-evidence/wide-dma/staged-gate.csv) · [Mapped NCU counters](cycle16-evidence/base-mla-mapped.ncu.csv) · [Device NCU counters](cycle16-evidence/base-mla-device.ncu.csv) · [Cycle 15 MoE counters](cycle15-evidence/ncu-summary.csv)

## Decode and admission

| Mode | Cycle 15 tok/s | Cycle 16 tok/s | Median SSE ITL ms | First TTFT ms |
| --- | ---: | ---: | ---: | ---: |
| AR=1 | 38.91 | 38.70 | 25.659 | 491.83 |
| DSpark K=4 | 42.84 | 43.28 | 0.032 | 623.24 |
| DSpark K=5 | 44.95 | 45.52 | 0.025 | 620.09 |

The wider verify grid preserved every fixture digest and produced no repeatable median gain. The six-row specialization reduced IQ1_S gate/up register use from 94 to 83 and down from 76 to 58. It preserved every fixture digest and is enabled by default. `DS_GGUF_VERIFY_SIX_ROWS=0` selects the eight-row control. Both DSpark results remain below 48.1 tok/s.

| Distinct-route IQ1_S fixture | Duration µs, before / after | DRAM % | Warp occupancy % | Long scoreboard % |
| --- | ---: | ---: | ---: | ---: |
| M=5 gate/up | 558.46 / 559.26 | 27.47 / 27.43 | 40.49 / 40.57 | 56.55 / 56.70 |
| M=5 down | 315.46 / 282.94 | 25.00 / 27.86 | 47.45 / 63.35 | 45.15 / 40.35 |
| M=6 gate/up | 679.26 / 681.31 | 27.20 / 27.11 | 40.44 / 40.52 | 56.62 / 56.89 |
| M=6 down | 375.71 / 337.31 | 25.08 / 27.91 | 47.51 / 63.41 | 45.21 / 40.45 |

Tensor pipe activity and barrier stalls were zero in these four grouped GEMV kernels. [K=4 trace](cycle16-evidence/dspark-4/steps.jsonl) · [K=5 trace](cycle16-evidence/dspark-5/steps.jsonl) · [Compiler resources](cycle16-evidence/ptxas-verify.log) · [M=6 eight-row down counters](cycle16-evidence/verify-m6-down-0.ncu.csv) · [M=6 six-row down counters](cycle16-evidence/verify-m6-down-1.ncu.csv)

The initial plain Cycle 15 rerun reproduced a 9.009 s HTTP-to-admission gap and 9.477 s client TTFT. A second startup of the exact same binary under syscall tracing measured a 13.9 ms admission gap and 666 ms client TTFT. The instrumented Cycle 16 startup measured 3.7 ms before admission and 516 ms client TTFT. JSON parsing, prompt formatting and tokenization took 3.0 ms combined in that run. The baseline also ran without the delay, so its cause is unresolved. The API trace now starts at HTTP arrival, so `ttft_ms` and `e2e_ms` include request preparation and queueing. [Baseline request](cycle16-evidence/admission-base/requests.jsonl) · [Syscall-traced baseline](cycle16-evidence/admission-syscalls/steps.jsonl) · [Instrumented run](cycle16-evidence/native-sweep/serve.log). The final default build admitted the first request in about 4 ms and sent its first SSE token in 492 ms. [Final request trace](cycle16-evidence/native-final/requests.jsonl). Native B=1 warmup completed before readiness. The delayed baseline spent 468 ms in prefill after admission. CUDA and Engram prefill work came after the observed gap.

| Concurrent AR streams | Aggregate decode tok/s | Aggregate E2E tok/s | Steady GPU decode tok/s |
| --- | ---: | ---: | ---: |
| 4 | 83.77 | 77.43 | 124.98 |
| 8 | 82.38 | 79.81 | 136.71 |

[Concurrency and request metrics](cycle16-evidence/metrics.json)

## Quality and handback

| Gate | Result |
| --- | --- |
| Native teacher-forced EAR@10 | Prefill, decode and verification each scored 1.000000 across 640 positions. |
| 4K serial versus rolling | All 31 captured prefix blocks matched and maximum absolute logit difference was 0.000000000. |
| 4K mapped serial versus 32-route DMA rolling | All 31 captured prefix blocks matched and maximum absolute logit difference was 0.000000000. |
| Fibonacci, stochastic sampling, SSE cancellation | Fibonacci returned 55. Sampling, survivor and replacement requests passed. |
| 16K generation | 112 output tokens emitted. The response began with 47. |
| Compiler resources | No spills in 1,144 GGUF, seven DFly2 and 26 attention kernel entries. |
| Workspace tests, one test thread | 162 passed and seven were ignored. |
| Real-weight CUDA tests | Both tests passed. |
| Formal | 20 configurations passed, including four liveness configurations. The checker caught all 26 broken mutations. The Rust trace conformed. |
| Mock | Passed. |
| Rig | Passed in 192 seconds of the 300-second cap. Fibonacci and Ruby execution checks passed. |

[EAR prefill](cycle16-evidence/ear-prefill) · [EAR decode](cycle16-evidence/ear-decode) · [EAR verify](cycle16-evidence/ear-verify) · [Mapped parity](cycle16-evidence/parity.log) · [DMA parity](cycle16-evidence/parity-wide.log) · [16K generation](cycle16-evidence/64k/generation-cold.json) · [Workspace](cycle16-evidence/workspace.log) · [CUDA tests](cycle16-evidence/cuda-real.log) · [Formal](cycle16-evidence/formal.log) · [Mock](cycle16-evidence/mock.log) · [Rig](cycle16-evidence/rig.log) · [Rig receipt](cycle-20261203-081521.json) · [GPU handback](cycle16-evidence/gpu-final.csv)

All timed tests and benchmarks used a runner cap of 300 seconds. The changes are uncommitted. Git ignores the raw evidence.

The first workspace and rig attempts inherited the benchmark logging filter. Scheduler output reached two CLI stdout assertions. Both suites passed with default logging. `git diff --check` passed. Workspace rustfmt reports existing formatting differences. [Initial workspace run](cycle16-evidence/workspace-scheduler-log-contamination.log) · [Formatting output](cycle16-evidence/rustfmt.log)

A CPU-profiled rerun of the baseline admitted the first matched request in about 10 ms and sent the first token in 495 ms. Both profiled baseline runs admitted the first request within 14 ms. [CPU samples](cycle16-evidence/admission-perf/samples.txt) · [Requests](cycle16-evidence/admission-perf/requests.jsonl)

The 131K repeat measured 856.29 tok/s and completed in 265 seconds. A 132,688-token extension reused 131,068 tokens and returned 47 with 5421.05 ms TTFT. Its uncached prefill crossed the device buffer limit. [Request](cycle16-evidence/131k-repeat/retrieval-131072-mapped-tail.json) · [Cycle receipt](cycle-20261203-082336.json)

All four GPUs reported zero utilization and no CUDA compute processes at handback. [GPU inventory](cycle16-evidence/gpu-final.csv)
