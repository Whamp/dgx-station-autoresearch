# Autoresearch Cycle 18 on server60

The default GGUF engine stages BF16 weights for prefill batches of at least 256 rows and selects routed experts with at least 64 routes. Short batches follow the packed reference. The final default reached **1,905.20 tok/s at 16K** over three matched cold prompts, up 45.5% from 1,309.34 tok/s in Cycle 17. The reordered C=1 trial reached **40.66 tok/s**, up from 38.79 tok/s.

The rig's long-form Ruby check found a generation regression with the 64-row prefill policy and with the reordered single-row Q5_K path. Each reproduced independently under DSpark. The single-row reorder stays opt-in. The combined DSpark verify trial shortened verification and lowered token acceptance. The reordered multi-row verify kernels remain opt-in. The final default reached 43.58 tok/s at K=4 and 45.82 at K=5, below Maya's 48.1 tok/s. Cold 131K reached 1,060.44 tok/s, below Maya's historical 1,821 tok/s.

Runs used control revision `c45906d` and the installed DeepSeek-V4.1-Flash-1017-abliterated Mix-128G GGUFs, CUDA 12.4, and the fixed server60 GPU order. Project Maya was stopped during the approved window. [Checkpoint inventory](cycle18-evidence/checkpoint-inventory.json) · [Evidence index](cycle18-evidence/run-index.md) · [Hypotheses](cycle18-evidence/hypotheses.md) · [Cycle 17 receipt](cycle18-evidence/cycle17.md)

## Cold and restored prefill

| Input tokens | Cycle 17 tok/s | Cycle 18 default tok/s | Cold TTFT ms | Restored TTFT ms | Cached tokens | Cold / restored |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 1,317 | 476.79 | 625.44 | 2,105.71 | 36.29 | 1,316 | 47 / 47 |
| 4,096 | 800.18 | 1,243.38 | 3,294.24 | 40.76 | 4,095 | 47 / 47 |
| 16,384 | 1,308.95 | 1,897.25 | 8,635.67 | 59.60 | 16,383 | 47 / 47 |
| 32,768 | 1,088.57 | 1,401.51 | 23,380.58 | 84.89 | 32,767 | 47 / 47 |
| 65,536 | 1,051.03 | 1,285.73 | 50,971.88 | 126.56 | 65,535 | 47 / 47 |
| 131,072 | 870.64 | 1,060.44 | 123,601.36 | 261.45 | 131,071 | 47 / 47 |

Cold throughput divides input tokens by client TTFT. The mapped-tail fallback returned 47 at 132,688 input tokens and reused 131,068 tokens. Its first token arrived in 4,426.73 ms. The 64K cycle used 64 prefill chunks as in Cycle 17. [Serving sweep](cycle18-evidence/bulk-default-sweep.log) · [64K](cycle18-evidence/bulk-default-64k.log) · [131K and mapped tail](cycle18-evidence/bulk-default-131k.log)

| Cold 16K screening configuration | tok/s | Cold TTFT ms | Device experts |
| --- | ---: | ---: | ---: |
| Exact control | 1,295.20 | 12,649.79 | 12,567 |
| Dense BF16 | 1,417.97 | 11,554.53 | 12,567 |
| Dense BF16 + routed cutoff 16 | 1,660.26 | 9,868.33 | 12,567 |
| Dense BF16 + routed cutoff 24 | 1,729.98 | 9,470.63 | 12,566 |
| Dense BF16 + routed cutoff 32 | 1,808.18 | 9,061.04 | 12,567 |
| Dense BF16 + routed cutoff 48 | 1,874.82 | 8,738.98 | 12,566 |
| Dense BF16 + routed cutoff 64 | 1,889.97 | 8,668.94 | 12,568 |

The two leading cutoffs were less than 1% apart in the screen. Their three-request medians were 1,913.64 tok/s at 48 routes and 1,930.55 at 64. Every cold and restored screening request returned 47. The subsequent 64-route trial repeated at 1,908.20 tok/s. The final default's rates were 1,550.09, 1,905.20, and 1,907.97 tok/s. The final repeat shared the CPU with the workspace test build. [Screen measurements](cycle18-evidence/screen-metrics.json) · [Cutoff 48 repeat](cycle18-evidence/repeat-routed-48/prefill-median.json) · [Cutoff 64 repeat](cycle18-evidence/repeat-routed-64/prefill-median.json) · [Trial repeat](cycle18-evidence/candidate-repeat-16k/prefill-median.json) · [Final default repeat](cycle18-evidence/bulk-default-repeat-16k/prefill-median.json)

The 32-chunk layout experiment measured 1,427.14 tok/s for cold 32K retrieval, compared with 1,317.13 tok/s for the 64-row trial in the default layout. Both cold and restored requests returned 47. [32-chunk run](cycle18-evidence/tuned-32k.log)

## Decode and concurrency

| Mode, five matched 96-token requests | Cycle 17 tok/s | Cycle 18 default tok/s | Median SSE ITL ms | First TTFT ms | Cycle 18 reordered trial tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| C=1 AR=1 | 38.79 | 38.95 | 25.514 | 5182.22 | 40.66 |
| C=1 DSpark K=4 | 43.49 | 43.58 | 0.029 | 569.55 | 43.09 |
| C=1 DSpark K=5 | 45.75 | 45.82 | 0.030 | 609.18 | 44.90 |

The K=4 verify median moved from 94.68 to 89.98 ms while emissions per step fell from 4.372 to 4.263. At K=5, verify moved from 106.39 to 101.57 ms while emissions fell from 5.052 to 4.871. The isolated grouped projection trial returned Fibonacci correctly and reached 42.32 tok/s at K=5. Median draft time stayed near 10 ms. SSE delivers accepted tokens in bursts. [K=4 trial](cycle18-evidence/candidate-k4/steps.jsonl) · [K=5 trial](cycle18-evidence/candidate-k5/steps.jsonl) · [Default K=4](cycle18-evidence/bulk-default-k4/c1-median.json) · [Default K=5](cycle18-evidence/bulk-default-k5/c1-median.json) · [Isolated grouped projection](cycle18-evidence/grouped-only-k5/c1-median.json)

The first default AR request waited about 4.70 seconds for admission, then spent 468 ms in prefill. The median client TTFT across the four subsequent requests was 332.20 ms. [Request trace](cycle18-evidence/bulk-default-sweep/requests.jsonl) · [Engine trace](cycle18-evidence/bulk-default-sweep/steps.jsonl)

| Concurrent AR streams | Aggregate decode tok/s | Aggregate E2E tok/s | Steady GPU decode tok/s | Per-stream decode tok/s | TTFT range ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 | 83.50 | 77.21 | 124.18 | 21.82–30.89 | 296.31–1274.15 |
| 8 | 82.01 | 79.43 | 135.78 | 11.04–17.05 | 297.81–2747.52 |

Cycle 17 steady throughput was 123.91 at C=4 and 135.96 at C=8. Steady decode counts steps with all streams ready and an empty prefill queue. Aggregate decode covers the interval from the earliest first delta to the latest final delta. [Default per-stream measures](cycle18-evidence/bulk-default-concurrency.json) · [Trial per-stream measures](cycle18-evidence/serving-metrics.json)

## Quality and capacity

The checkpoint's router selects six experts out of 384 per token. The audit records and replays all six IDs and weights for every layer and position. The 640 positions in each row use the same teacher tokens for both modes. The final default prefill scored **0.999554 fixed-router** and **0.993338 free-router**. The trial scores cover the 64-row prefill policy and the experimental decode and verify kernels. [Final prefill audit](cycle18-evidence/bulk-default-prefill-both.log)

| Scope | Default fixed EAR@10 mean | Default free EAR@10 mean | Free median | Free p5 | Free minimum | Free full-vocab EAR | Free KL | Free Top-1 | Free Top-5 overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prefill | 0.999554 | 0.993338 | 1.000000 | 0.998291 | 0.492965 | 0.991726 | 0.007182 | 99.53% | 96.31% |
| Decode | 0.999344 | 0.992181 | 1.000000 | 0.941340 | 0.824904 | 0.991210 | 0.002358 | 99.06% | 98.87% |
| Verify | 0.999353 | 0.992672 | 1.000000 | 0.950157 | 0.844040 | 0.991735 | 0.002177 | 99.06% | 99.06% |
| Verify-six | 0.999376 | 0.992233 | 1.000000 | 0.942195 | 0.819374 | 0.991241 | 0.002249 | 99.06% | 98.72% |

| Trial scope | Fixed EAR@10 mean | Free EAR@10 mean | Free median | Free p5 | Free minimum | Free full-vocab EAR | Free KL | Free Top-1 | Free Top-5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prefill | 0.997551 | 0.976809 | 0.991518 | 0.914048 | 0.492965 | 0.973566 | 0.010781 | 97.03% | 92.41% |
| Decode | 0.997571 | 0.979108 | 0.987949 | 0.926952 | 0.761407 | 0.977080 | 0.004749 | 97.03% | 95.78% |
| Verify, five rows | 0.997472 | 0.976309 | 0.985294 | 0.924205 | 0.805091 | 0.973796 | 0.005509 | 96.56% | 94.69% |
| Verify, six rows | 0.997540 | 0.975700 | 0.986525 | 0.913205 | 0.805091 | 0.973222 | 0.005851 | 96.72% | 95.25% |

The [aggregate metrics](cycle18-evidence/metrics.json) include the same diagnostic columns for fixed routing. The exact prefill, AR decode, and five-row verify files match the saved native references byte for byte. [Reference checksums](cycle18-evidence/reference-bit-parity.sha256)

The final default build matched all 31 captured prefix blocks at 4K. Serial and rolling prefill had a maximum logit difference of **0.000000000**. With every Cycle 18 fast-path flag set, `DS_GGUF_EXACT_REF=1` reproduced the saved prefill logits with zero maximum absolute difference in both routing modes. [Default parity](cycle18-evidence/parity-bulk-default.log) · [Exact flag audit](cycle18-evidence/exact-mask-prefill-both.log)

The 64-row prefill policy and single-row Q5_K reorder independently exhausted the rig's 2,048-token Ruby Game of Life budget without returning a code block. With the exact reference toggle, the same check returned 44 lines of Ruby and passed the execution oracle. The prompt is below the revised 256-row default cutoff. The final default also returned the valid 44-line script in 2,014 tokens and passed the full rig cycle in 260 seconds. [Initial rig failure](cycle18-evidence/rig.log) · [Prefill isolation](cycle18-evidence/ruby-prefill-only.log) · [Decode isolation](cycle18-evidence/ruby-decode-only.log) · [Exact control](cycle18-evidence/ruby-exact.log) · [Final rig receipt](cycle18-evidence/receipts/cycle-20261203-141759.json)

Fibonacci returned 55. The 16K generation fixture returned 47 and continued through its 112-token limit. Stochastic sampling, cancellation with a surviving and replacement request, and both turns of the tool-call fixture passed. [Generation](cycle18-evidence/bulk-default-64k/generation-cold.json) · [Cancellation](cycle18-evidence/bulk-default-sweep/live-cancellation.json) · [Tool result](cycle18-evidence/bulk-default-sweep/tool-second-turn.json)

The engine reserved 25.00 GiB of native BF16 compressed KV and index payload for eight 1,048,576-token slots, including generation allowance. This gives 8,388,608 token positions in 524,288 logical 16-token pages. The device prefill mirrors reserve 64, 64, 128, and 128 MiB. The pinned prefix snapshot cap is 16 GiB. The final 131K boot placed 12,566 experts in VRAM and 2,794 in mapped host memory. The C=8 serving sweep ended with 454, 452, 394, and 388 MiB free on the GPUs and 63.49 GiB host memory available. The longest tested retrieval prompt was 132,688 tokens. Retrieval quality at 512K and 1M remains unmeasured. [KV reservation and placement](cycle18-evidence/bulk-default-131k/serve.log) · [Warm memory](cycle18-evidence/bulk-default-sweep/warm-memory.json)

At 1,024 rows, six routes per token across 384 experts give a mean of 16 routes per expert. The 64-route cutoff selects the busiest experts. Two adjacent 22.5 MiB views in the existing allocation hold gate and up weights for one FP32-accumulating GEMM. The down projection reuses a view on the same stream. Compact inputs and activations feed the Tensor Cores, and the existing ordered route reduction consumes FP32 partials. Experts below the cutoff continue in the batched packed kernels. Same-stream staging avoided a new scratch handoff protocol. One small route-descriptor transfer per layer carries up to 1.5 KiB of data.

## Reproducing the audit

Use `DS_GGUF_EXACT_REF=1` with `ds-bench --mode rig --ear10 <scope> --ear10-write-native-logits <logits> --ear10-fixed-router <routes>` to capture the reference. Use the same scope and paths with `--ear10-read-native-logits <logits> --ear10-fixed-router <routes> --ear10-free-router` to report both scores for the candidate. The measured scopes were `prefill`, `decode`, `verify`, and `verify-six`. The [audit runner](cycle18-evidence/ear.sh) wraps these commands in the bounded cycle script.

Set `DS_GGUF_BF16_DENSE=1` and `DS_GGUF_BF16_EXPERT_MIN_ROUTES=64` to reproduce the 64-row prefill trial. `DS_GGUF_REORDERED_DECODE=1` selects the single-row trial. The verify trial used `DS_GGUF_REORDERED_VERIFY=1`, `DS_GGUF_REORDERED_MOE_VERIFY=1`, and `DS_GGUF_REORDERED_GROUPED_VERIFY=1`. The exact-reference toggle takes precedence.

## Nsight Systems

| Matched 16K cold request | Exact control | Dense BF16 | Dense BF16 + routed cutoff 64 |
| --- | ---: | ---: | ---: |
| Request wall time, s | 13.118 | 11.088 | 8.979 |
| GPU 0 / 1 / 2 / 3 active, % | 75.83 / 71.78 / 75.06 / 68.39 | 72.03 / 69.98 / 73.23 / 65.94 | 63.28 / 68.76 / 75.81 / 68.94 |
| Any GPU active, % | 96.45 | 94.49 | 93.50 |
| Routed packed MMA, GPU s | 22.300 | 22.116 | 6.891 |
| Routed sparse packed kernels, GPU s | 2.891 | 2.815 | 2.467 |
| Dense packed MMA, GPU s | 9.777 | 0.686 | 0.684 |
| BF16 dequantization, GPU s | 0 | 0.481 | 5.787 |
| cuBLASLt GEMMs, GPU s | 0.052 | 2.225 | 5.362 |
| Routed gather, SwiGLU, and scatter, GPU s | 0 | 0 | 0.767 |
| Sparse MLA, GPU s | 1.070 | 1.051 | 1.072 |
| Explicit pinned H2D, GB | 0.772 | 0.772 | 0.772 |
| Explicit D2H, GB | 0.179 | 0.179 | 0.180 |

The kernel times sum over four GPUs. Dense-only profiling attributes approximately 3.34 GPU seconds to the new dense work and remaining packed dense kernels after subtracting the 0.052-second control cuBLASLt subtotal. The control spent 9.78 GPU seconds in packed dense MMA. The joined prefill path spent approximately 18.57 GPU seconds on routed work, including BF16 staging, GEMMs, and compaction. The control spent 25.19 GPU seconds across its packed routed kernels. The routed descriptor transfers added 983,040 D2H bytes across the request. Mapped weight reads occur inside the GPU kernels. [Exact trace](cycle18-evidence/control-nsys.timeline.json) · [Dense trace](cycle18-evidence/dense-nsys.timeline.json) · [Combined trace](cycle18-evidence/candidate-nsys.timeline.json) · [Kernel grouping](cycle18-evidence/profile-breakdown.json)

## Nsight Compute and DSpark draft

The 128-route prefill sample uses a real Layer 10 IQ1_S expert. The six-row verify sample uses the resident IQ1_S fixture. Counters below are medians of the kernels captured in Nsight. [Raw NCU metrics](cycle18-evidence/ncu-summary.json)

| Kernel sample | Duration µs | DRAM % | Warp occupancy % | Long scoreboard % |
| --- | ---: | ---: | ---: | ---: |
| Exact packed prefill gate and up | 746.56 | 2.50 | 47.62 | 60.12 |
| Exact packed prefill down | 301.09 | 3.58 | 62.81 | 43.94 |
| Single-pass expert dequantization | 98.72 | 28.76 | 85.07 | 24.80 |
| BF16 expert cuBLASLt GEMM | 56.94 | 75.53 | 8.33 | 18.18 |
| Exact six-row verify gate and up | 570.43 | 14.45 | 40.79 | 65.84 |
| Reordered six-row verify gate and up | 567.10 | 14.54 | 40.80 | 65.49 |
| Exact six-row verify down | 299.04 | 14.58 | 64.13 | 51.24 |
| Reordered six-row verify down | 337.90 | 12.92 | 64.35 | 54.78 |

The matched draft windows in the K=5 Nsight traces had median durations of 10.04 ms on Cycle 17 and 10.24 ms with the verify trial. The trial's per-step GPU time included 5.36 ms in draft routed experts, 2.30 ms in the vocabulary projection, and 1.88 ms in other tiled GEMVs. These are six warm steps, aligned using the final Markov kernel and the scheduler's measured draft duration. [Draft timings and attribution](cycle18-evidence/draft-profile.json) · [K=5 timeline](cycle18-evidence/candidate-k5-nsys.timeline.json)

The compiler reported zero register spills in 1,173 GGUF, seven DFly2, and 26 attention kernel entries for the default build. [Compiler report](cycle18-evidence/bulk-default-spills.txt)

## Regression checks

- Workspace tests with one thread and default logging passed. There were 163 passes and seven ignored tests. Both real-weight CUDA tests passed when selected explicitly. [Workspace](cycle18-evidence/workspace-bulk-default.log) · [Real CUDA](cycle18-evidence/cuda-real-bulk-default.log)
- The formal suite passed all 21 configurations, including four liveness configurations, and caught all 28 broken mutations. The CPU and formal recipes ran directly because the rig lacks `just`. [Formal log](cycle18-evidence/formal.log)
- `git diff --check` passed. Workspace rustfmt reports pre-existing formatting differences. The final Aislop report had zero errors and 50 warnings. None were located on modified lines. The dependency audit tool `cargo-audit` was unavailable. [Formatting](cycle18-evidence/rustfmt.log) · [Aislop report](cycle18-evidence/aislop-bulk-default.json)
- A malformed environment assignment prevented the first exact-control trace from starting. The corrected Nsight run completed. Editing the benchmark helper to enable 131K placement logs triggered a shell parse error after the bounded 64K run had written its successful receipt. The 131K run used the validated helper. [Exact-control retry](cycle18-evidence/control-nsys.log) · [64K cycle status](cycle18-evidence/bulk-default-64k-exit.txt)
- The final mock cycle passed. Project Maya stayed stopped, and all four GPUs reported 0% utilization with an empty CUDA compute process list at handback. [Mock log](cycle18-evidence/mock-bulk-default.log) · [Handback GPU state](cycle18-evidence/handback-gpu-state.txt)
