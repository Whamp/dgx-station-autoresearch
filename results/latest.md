# Autoresearch Cycle 14 on server60

Cycle 14 shares each sparse MLA KV tile across 64 heads, reuses routed-expert weight fragments across 32 routes, and copies each Engram input into device workspace once. The host publishes Engram readiness per rolling chunk. One-token grouped output projections stage their full activation row and preserve the original FP32 reduction order.

Base revision `c7d19a7` with the Cycle 14 working tree. All live runs used Mix-128G with native BF16 activations and KV, FP32 accumulation, and the four fixed RTX 3090 UUIDs. Project Maya was idle. Native KV reservation was 25.00 GiB across eight 1,048,576-token slots and 524,288 logical pages of 16 tokens. The KV and index payload is in mapped DDR4. The device sliding window uses a 1,152-row ring per slot and layer for 1,024-row stages. Pinned host prefix snapshots have a 16 GiB cap and capture at most 131,072 prefix tokens. The AR=1 serving sweep loaded 12,568 device experts and 2,792 mapped host experts using 18.46 GiB. The four GPUs had 512, 516, 516, 518 MiB free after serving. The 64K run had at least 53.1 GiB host memory available. The checkpoint remains selected through the existing symlink.

## Cold prefill and retrieval

Rate is input tokens divided by SSE TTFT. The ledger fixture is greedy, allows five output tokens, and runs at C=1 with no drafter.

| Context | Cycle 13 tok/s | Cycle 14 tok/s | Cycle 13 cold TTFT ms | Cycle 14 cold TTFT ms | Restored TTFT ms | Restored tokens | Cold / restored |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1,317 | 277.60 | 397.53 | 4744.24 | 3312.92 | 37.82 | 1,316 | 47 / 47 |
| 4,096 | 489.98 | 663.24 | 8359.46 | 6175.74 | 41.65 | 4,095 | 47 / 47 |
| 16,384 | 677.19 | 1045.94 | 24194.23 | 15664.41 | 61.75 | 16,383 | 47 / 47 |
| 32,768 | 619.34 | 896.75 | 52907.80 | 36540.69 | 76.57 | 32,767 | 47 / 47 |
| 65,536 | 642.57 | 845.40 | 101989.67 | 77520.85 | 127.57 | 65,535 | 47 / 47 |
| 131,072 | not measured | 744.50 | not measured | 176052.80 | 239.75 | 131,071 | 47 / 47 |

The default 16-chunk 131K run completed after the optional 128-chunk configuration exhausted the cycle cap. [long-131k.log](cycle14-evidence/long-131k.log)

[long-131k-default.log](cycle14-evidence/long-131k-default.log) · [long-64k.log](cycle14-evidence/long-64k.log) · [native-serving.log](cycle14-evidence/native-serving.log)

## Decode and concurrency

C=1 AR=1 median was **37.56 tok/s** across 5 matched 96-token Fibonacci requests. Median SSE ITL was 26.37 ms. The first request had 624.30 ms TTFT. Cycle 13 reported 37.09 tok/s. Maya's historical C=1 AR=1 result was 37.9 tok/s.

| Mode | C | Aggregate decode tok/s | Aggregate end-to-end tok/s | Steady decode tok/s | Median stream tok/s | Median SSE ITL ms | Median TTFT ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AR=1 | 4 | 82.15 | 76.13 | 120.07 | 24.97 | 32.30 | 772.13 |
| AR=1 | 8 | 82.14 | 79.59 | 136.19 | 13.03 | 58.08 | 1436.72 |
| DSpark K=4 | 1 | 41.04 | 32.52 | — | 41.04 | 0.02 | 636.98 |
| DSpark K=5 | 1 | 43.14 | 35.04 | — | 43.14 | 0.03 | 537.52 |

Steady rates include only traced engine ticks with all streams ready to decode and no prefill rows ready. Speculative SSE ITL includes deltas emitted within one accepted burst.

[native-serving.log](cycle14-evidence/native-serving.log) · [decode-final-untraced.log](cycle14-evidence/decode-final-untraced.log) · [dspark-4.log](cycle14-evidence/dspark-4.log) · [dspark-5.log](cycle14-evidence/dspark-5.log)

## Rolling prefill profile

CUDA event timings for the first 1,024 rows of the same 16K ledger prompt. Values are the Cycle 13 kernel and scheduling reference / Cycle 14 candidate in milliseconds. Shared FFN overlaps the main stream.

| GPU | Total | Dense, norms and HC | Sparse MLA | Shared FFN | Routed MoE | Engram wait |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1369.11 / 738.46 | 305.17 / 150.74 | 137.08 / 84.27 | 36.10 / 38.91 | 619.62 / 395.93 | 270.41 / 67.83 |
| 1 | 1129.25 / 692.63 | 317.47 / 144.46 | 172.30 / 104.27 | 36.55 / 38.31 | 602.06 / 404.82 | 0.01 / 0.01 |
| 2 | 1068.08 / 769.56 | 124.04 / 128.74 | 268.48 / 155.86 | 36.47 / 38.23 | 638.28 / 445.96 | 0.00 / 0.00 |
| 3 | 1047.26 / 748.06 | 118.81 / 122.56 | 266.62 / 155.65 | 35.91 / 37.59 | 625.15 / 431.51 | 0.00 / 0.00 |

GPUs 0 and 1 own the Engram projections. The device copy lowered their combined projection and gate time from 184–198 ms to about 20–21 ms. Layers 0 and 1 use sliding-window-only attention. Layers 2–19 use compressed KV at ratio 2, while layers 20–39 use ratio 1 and reach the 512-entry compressed shortlist sooner. Indexer scoring and top-k took under 2 ms per GPU for this first chunk.

The Engram-only A/B on the combined candidate reduced the first GPU 0 wait from 450.291 to 67.834 ms and 16K TTFT from 16,319.28 to 15,972.41 ms. 32K TTFT moved from 36,409.48 to 36,477.38 ms in those two single runs.

[rolling-baseline-retry.log](cycle14-evidence/rolling-baseline-retry.log) · [chunk-control.log](cycle14-evidence/chunk-control.log) · [chunk-prefetch.log](cycle14-evidence/chunk-prefetch.log)

## Quality, tests, and handback

- Native teacher-forced EAR@10 was 1.000000 on 640 prefill positions and 1.000000 on 640 decode positions. Both had full top-1 agreement. [ear-tail-retry](cycle14-evidence/ear-tail-retry/summary.json) · [ear-decode-retry](cycle14-evidence/ear-decode-retry/summary.json)
- Serial versus rolling 4K parity, with exact captured prefix blocks. `4096-token serial vs four-stage prefill max absolute logit error = 0.000000000` [parity-final-summary.log](cycle14-evidence/parity-final-summary.log)
- Fibonacci returned 55. Stochastic generation and SSE cancellation with a replacement request passed. The 16K generation case emitted 112 tokens. [native-serving.log](cycle14-evidence/native-serving.log) · [long-64k.log](cycle14-evidence/long-64k.log)
- Workspace tests passed, including the CUDA suite and the Engram trace conformance check. The two real-weight CUDA tests and the formal suite passed. Formal verification checked 19 configurations and caught 24 mutations. [workspace-final-summary.log](cycle14-evidence/workspace-final-summary.log) · [cuda-real-weights-summary.log](cycle14-evidence/cuda-real-weights-summary.log) · [formal-final.log](cycle14-evidence/formal-final.log)
- Mock and rig cycles passed. The rig rerun used the default logging filter after the profiling filter affected stdout-sensitive CLI tests. The native CUDA build had zero compiler spills across 1,134 GGUF, seven DFly2, and 26 attention entries. [Mock receipt](cycle-20261203-054327.json) · [Rig receipt](cycle-20261203-060436.json) · [Compiler summary](cycle14-evidence/kernel-resources.txt)
- Rig pinned H2D measured 26.26–26.27 GB/s. Directional P2P measured 26.17–26.27 GB/s. [Rig receipt](cycle-20261203-060436.json)
- The 1,500 tok/s lower prefill target and the 37.9 tok/s Maya AR=1 target remain open. The full 1M slot size was reserved. Retrieval quality is measured at the context lengths above.
- All four GPUs were idle at handback. [Final inventory](cycle14-evidence/gpu-final.csv)

The dense and shared staged-cuBLASLt candidate, the original 32-route grouping, the packed decode projection, and the four-stage MLA gather were rejected. [Hypotheses and trial decisions](cycle14-evidence/hypotheses.md)

The native reference sets `DS_MLA_PREFILL_SHARE_ALL_HEADS`, `DS_GGUF_MOE_32_ROUTES`, `DS_GGUF_ENGRAM_DEVICE_INPUT`, `DS_GGUF_CHUNK_ENGRAM`, and `DS_GGUF_M1_GROUPED_FULL_STAGE` to 0. The default enables these settings. `ds-bench --ear10-write-native-logits` and `--ear10-read-native-logits` save and compare the same teacher-forced rows. [Serving commands](cycle14-evidence/qualify.sh)
