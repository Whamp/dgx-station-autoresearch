# Autoresearch Cycle 17 on server60

The final build runs native Q5_K dense prefill and two checkpoint-specific
Q4_K projection shapes with eight warps per block. At 16K it reached
1,308.95 tok/s, up 2.72% from Cycle 16. At 32K it reached 1,088.57 tok/s,
up 2.46%. DSpark K=5 reached 45.75 tok/s. Both the 1,500–2,000 tok/s
prefill target and the 48.1 tok/s Maya DSpark target remain open.

All runs used revision `05b9822` as the control, the fixed four RTX 3090
UUIDs, CUDA 12.4 and the abliterated DeepSeek-V4.1-Flash-1017 Mix-128G
checkpoint. Project Maya was stopped during the approved GPU window.
The final workspace keeps the dense tile changes and opt-in GPU expert
staging. Set `DS_GGUF_DENSE_EIGHT_WARPS=0` and
`DS_GGUF_EXPERT_GPU_STAGE=0` for the original native kernel dispatch.
[Hypotheses and decisions](cycle17-evidence/hypotheses.md)
· [Checkpoint manifest](cycle15-evidence/checkpoint.txt)
· [Raw measurements](cycle17-evidence/final-metrics.json)

## Cold and restored prefill

| Input tokens | Cycle 16 tok/s | Cycle 17 tok/s | Cold TTFT ms | Restored TTFT ms | Cached tokens | Cold / restored |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 1,317 | 465.44 | 476.79 | 2,762.23 | 48.39 | 1,316 | 47 / 47 |
| 4,096 | 775.74 | 800.18 | 5,118.87 | 37.43 | 4,095 | 47 / 47 |
| 16,384 | 1,274.26 | 1,308.95 | 12,516.87 | 57.22 | 16,383 | 47 / 47 |
| 32,768 | 1,062.45 | 1,088.57 | 30,101.92 | 79.39 | 32,767 | 47 / 47 |
| 65,536 | 1,025.70 | 1,051.03 | 62,353.96 | 140.86 | 65,535 | 47 / 47 |
| 131,072 | 859.56 | 870.64 | 150,547.51 | 236.83 | 131,071 | 47 / 47 |

The final build repeated three matched cold 16K prompts after profiling
and compilation finished. Its median was 1,309.34 tok/s versus
1,273.49 tok/s for the Cycle 16 control, a 2.81% gain. Every prompt
returned 47. [Final repeat](cycle17-evidence/final-repeat/prefill-median.json)
· [Matched control](cycle17-evidence/base-repeat/prefill-median.json)

Cold throughput divides the input size by client TTFT. These runs used
greedy sampling, the matched ledger fixture and a five-token output
limit. The 64K run used 64 prefill chunks, matching Cycle 16. A
132,688-token extension returned 47 after reusing 131,068 tokens. Its
uncached suffix crossed into mapped KV and returned its first token in
5,353.45 ms. The 131K cycle completed in 257 seconds.
[Serving sweep](cycle17-evidence/final-sweep.log)
· [64K run](cycle17-evidence/final-64k.log)
· [131K run](cycle17-evidence/final-131k.log)
· [Mapped tail](cycle17-evidence/final-131k/retrieval-131072-mapped-tail.json)

## Decode and concurrency

| Mode, five matched 96-token requests | Cycle 16 tok/s | Cycle 17 tok/s | Median SSE ITL ms | First TTFT ms |
| --- | ---: | ---: | ---: | ---: |
| C=1 AR=1 | 38.70 | 38.79 | 25.526 | 500.30 |
| C=1 DSpark K=4 | 43.28 | 43.49 | 0.031 | 558.39 |
| C=1 DSpark K=5 | 45.52 | 45.75 | 0.026 | 869.16 |

AR=1 exceeded Maya's 37.9 tok/s reference. DSpark releases several
accepted tokens at once, which accounts for the submillisecond SSE ITL
medians. The final K=4 scheduler trace measured 9.95 ms median drafting
and 94.68 ms verification. K=5 measured 9.97 ms and 106.39 ms. The
matched Cycle 16 traces measured 9.94/95.28 ms for K=4 and
10.05/106.31 ms for K=5. [K=4 final steps](cycle17-evidence/final-k4/steps.jsonl)
· [K=5 final steps](cycle17-evidence/final-k5/steps.jsonl)
· [K=4 Nsight](cycle17-evidence/dspark-k4-base.timeline.json)
· [K=5 Nsight](cycle17-evidence/dspark-k5-base.timeline.json)

| Concurrent AR streams | Aggregate decode tok/s | Aggregate E2E tok/s | Steady GPU decode tok/s | Per-stream decode tok/s |
| --- | ---: | ---: | ---: | ---: |
| 4 | 83.33 | 77.11 | 123.91 | 21.80–30.77 |
| 8 | 82.41 | 79.81 | 135.96 | 11.09–17.10 |

Aggregate decode uses the shared interval from earliest first delta to
latest final delta. Steady GPU decode counts steps where every stream is
ready and the prefill queue is empty. Per-stream TTFT and decode rates
are in the raw results. [Concurrency measures](cycle17-evidence/metrics.json)

## Nsight Systems

| Matched 16K cold window | Cycle 16 control | GPU staging | GPU staging + Q5_K | Final default |
| --- | ---: | ---: | ---: | ---: |
| Request wall time, s | 13.248 | 13.138 | 12.843 | 13.335 |
| GPU 0 / 1 / 2 / 3 active, % | 76.19 / 73.96 / 76.55 / 70.29 | 68.35 / 70.92 / 76.13 / 70.29 | 68.11 / 70.80 / 76.11 / 70.46 | 73.16 / 70.67 / 73.46 / 67.32 |
| Any GPU active, % | 96.79 | 96.77 | 96.74 | 93.36 |
| All GPUs idle, ms | 425.20 | 424.33 | 418.13 | 885.31 |
| Routed MMA, summed GPU s | 22.316 | 19.379 | 19.416 | 22.293 |
| Routed MMA launches | 1,280 | 1,280 | 1,280 | 1,280 |
| Cold copy, summed GPU s | 0 | 0.841 | 0.844 | 0 |
| Cold copy launches | 0 | 600 | 600 | 0 |
| Dense GGUF MMA, summed GPU s | 11.072 | 11.222 | 10.293 | 9.741 |
| Sparse MLA, summed GPU s | 1.037 | 1.058 | 1.067 | 1.038 |
| Pinned H2D GB | 4.538 | 4.538 | 4.538 | 4.538 |

Kernel durations sum across the four GPUs and can overlap. Nsight's H2D
row counts explicit memory copies by source and destination memory
kind. GPU cold staging reads mapped weights inside a CUDA kernel.
The final dense kernel time fell 12%, while the profiled request spent
more time with all GPUs idle and took 87 ms longer than its control.
The unprofiled sweep gives the client throughput in the first table.
[Cycle 16 control](cycle17-evidence/base-16k.timeline.json)
· [GPU staging](cycle17-evidence/gpu-stage-16k.timeline.json)
· [Staging plus Q5_K](cycle17-evidence/gpu-stage-q5-16k.timeline.json)
· [Final default](cycle17-evidence/final-16k.timeline.json)
· [Transfer breakdown](cycle17-evidence/pcie-prefill.csv)

## Nsight Compute

| Sampled kernel | Duration µs | Tensor % | DRAM % | Warp occupancy % | Long scoreboard % | Barrier % | PCIe read B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q5_K dense, four warps | 2,131.07 | 13.98 | 6.34 | 31.14 | 41.55 | 2.68 | 0 |
| Q5_K dense, eight warps | 1,753.25 | 16.97 | 5.89 | 46.65 | 32.36 | 4.07 | 512 |
| IQ1_S resident gate/up, 32 routes | 9,969.82 | 20.23 | 11.18 | 33.17 | 42.26 | 4.44 | 0 |
| IQ1_S resident gate/up, shorter-lived dots | 10,180.32 | 19.74 | 10.97 | 33.13 | 43.53 | 4.32 | 512 |
| M=6 verify gate/up, original | 681.31 | 0 | 27.11 | 40.52 | 56.89 | 0 | 0 |
| M=6 verify gate/up, one-route only | 563.58 | 0 | 32.95 | 79.94 | 39.70 | 0 | 0 |
| M=6 Q5_K GEMV, 1,024-wide K tile | 125.60 | 0 | 14.39 | 64.24 | 9.79 | 21.18 | 0 |
| M=6 Q5_K GEMV, 2,048-wide K tile | 124.96 | 0 | 14.52 | 44.54 | 14.15 | 8.02 | 0 |
| Packed GPU copy, six mapped experts | 2,015.14 | 0 | 2.24 | 93.29 | 93.52 | 0 | 46,656,000 |
| Mixed gate/up, mapped | 13,438.34 | 15.36 | 8.22 | 33.22 | 51.49 | 8.88 | 60,201,472 |
| Mixed gate/up, after staging | 9,841.63 | 20.35 | 11.42 | 33.16 | 41.88 | 4.52 | 0 |
| Real expert M=128 packed gate/up | 729.98 | 5.72 | 2.59 | 47.18 | 60.26 | 6.02 | 0 |
| Real expert M=128 BF16 dequantization | 83.10 | 0 | 34.31 | 86.01 | 26.61 | 0 | 0 |
| Real expert M=128 cuBLASLt gate or up GEMM | 54.30 | 38.97 | 54.48 | 8.33 | 1.34 | 0.86 | 0 |

The one-route verify counter uses the distinct-expert fixture. The mixed
gate/up rows use the same six mapped experts as the packed-copy counter.
The resident BF16 rows use layer 10 expert 0 with synthetic activations.
[Initial counters](cycle17-evidence/counters-first.csv)
· [Exact kernel counters](cycle17-evidence/counters-exact.csv)
· [Real expert counters](cycle17-evidence/counters-real-busy.csv)
· [Verify control counter](cycle16-evidence/verify-m6-gate-1.ncu.csv)

## Dense projection experiments

| BF16 weight staging trial | Prefill EAR@10 | Positions | Decision |
| --- | ---: | ---: | --- |
| All available dense quant formats, one term | 0.974640 | 640 | Rejected |
| Q4_K only, one term | 0.976312 | 640 | Rejected |
| Q5_K only, one term | 0.973764 | 640 | Rejected |
| Q4_K and Q5_K, two terms in one GEMM | 0.974677 | 640 | Rejected |
| Q8_0 or Q6_K, one term | 1.000000 each | 640 each | Inactive controls |

Mix-128G has no Q8_0 backbone tensors. Its Q6_K output head writes FP32
and did not use the staged BF16-output path. The single- and two-term
candidates never reached the 0.99 gate in active formats. Decode and
verification EAR for those rejected candidates were not measured.
[EAR runs](cycle17-evidence/ear.sh) · [Checkpoint tensor inventory](cycle17-evidence/tensor-formats.tsv)
· [Trial patches](cycle17-evidence/first-kernel-trials.patch)

The kept path changes the CUDA block from four to eight warps for eligible
native Q5_K rows and two Q4_K projection shapes. Weight unpacking, tensor
fragments, quant scales and FP32 accumulation stay the same. The
checkpoint-shaped fixtures matched output digests in every pair.
[Shape fixture runs](cycle17-evidence/shape-fixtures.sh)

| Projection shape at M=1,024 | Four warps, ms | Eight warps, ms |
| --- | ---: | ---: |
| Q4_K query, N=32,768 and K=1,280 | 3.985 | 3.696 |
| Q4_K output, N=5,120 and K=8,192 | 3.466 | 3.278 |
| Q5_K query and KV, N=1,792 and K=5,120 | 0.917 | 0.742 |
| Q5_K shared gate/up, N=4,608 and K=5,120 | 2.437 | 1.880 |
| Q5_K shared down, N=5,120 and K=2,304 | 1.152 | 1.026 |

The Q4_K fixture with N=4,096 and K=5,120 slowed from 1.532 to 1.615 ms and keeps four
warps. Q6_K slowed from 1.656 to 1.744 ms in the same fixture. Q8_0
improved from 2.091 to 1.398 ms in isolation. Q8_0 remains opt-in because
the Mix-128G serving runs did not exercise it.
[Fixture runs](cycle17-evidence/exact-fixtures.sh)

## GPU cold-expert staging

Set `DS_GGUF_EXPERT_GPU_STAGE=1` to try device-side staging in the 32-route
path. Route bucketing ranks the active mapped experts by route count.
One CUDA kernel copies up to eight or nine experts into the existing
64 MiB scratch allocation and patches a device table. Both MMA
projections read that table on the same stream. Other experts continue
to use their existing pointers. The path adds no host route-plan copy or
wait and allocates no additional VRAM.

The mixed 192-expert fixture had 48 mapped experts. The median fell from
43.56 to 38.79 ms with matching output digests. In a separate six-mapped-expert
fixture, the GPU copy read 46,656,000 PCIe bytes for 41,472,000 bytes of
packed weights, or 1.125×. The gate/up kernel read 60,201,472 PCIe bytes
without staging and zero after the copy. Its original gate/up packed
payload was 27,648,000 bytes, or 2.18× amplification. Selected experts
copy each packed matrix once. Whole-serving PCIe amplification was not
measured. [Fixture pairs](cycle17-evidence/fixtures.sh) · [Counters](cycle17-evidence/counters-first.csv)

Three matched unprofiled 16K prompts measured a 1,284.83 tok/s median
with staging and 1,273.49 tok/s with the control. The first prompt in
the staging run was slower than its control, while the next two were
about 1% faster. Keep the path opt-in.
[Control rates](cycle17-evidence/base-repeat/prefill-median.json) · [Staged rates](cycle17-evidence/stage-repeat/prefill-median.json)

## Routed and verify experiments

All exact fixture output digests matched. Shortening the live MMA dot
accumulators left resident IQ1_S gate/up occupancy around 33% and made
the fixture slower. A separate-warp verify gate/up kernel was 21–51%
slower across the six M=5/6 fixtures.

The one-route verify gate/up kernel reduced IQ1_S from 83 to 48 registers.
M=6 distinct gate/up dropped from 681.31 to 563.58 µs. Real K=5 reached
45.20 tok/s alone and 45.27 tok/s with a 2,048-wide dense GEMV K tile.
Both were below the 45.52 tok/s Cycle 16 run and the 48.1 Maya target.
AR=1 with grouped mapped routes reached 36.25 tok/s on the full model.
The existing decode dispatches remain the defaults.
[K=5 one-route](cycle17-evidence/dspark-k5-one-route/c1-median.json)
· [K=5 with wider K](cycle17-evidence/dspark-k5-exact/c1-median.json)
· [Grouped AR=1](cycle17-evidence/ar-grouped-serving/c1-median.json)

The resident cuBLASLt fixture loaded an IQ1_S expert directly from layer
10 of Mix-128G and used deterministic synthetic BF16 activations.
Single-pass BF16 staging plus cuBLASLt took 0.361, 0.398 and 0.445 ms at
64, 128 and 256 routes. The packed MMA control took 0.572, 1.226 and
2.126 ms. Relative L2 output error was about 0.00407. This isolated
experiment did not measure model EAR or serving throughput and did not
change the routed serving path.
[64 routes](cycle17-evidence/real-busy-expert-64.log)
· [128 routes](cycle17-evidence/real-busy-expert-128.log)
· [256 routes](cycle17-evidence/real-busy-expert-256.log)

## Quality and capacity

| Gate | Result |
| --- | --- |
| Final native EAR@10 | 1.000000 for prefill, AR decode and M=6 verification. Each phase scored 640 positions against saved exact logits. |
| Opt-in staging EAR@10 | 1.000000 for all 640 prefill positions with GPU staging and the Q5_K tile. |
| 4K serial versus rolling with GPU staging | All 31 captured prefix blocks matched. Maximum absolute logit difference was 0.000000000. |
| Long retrieval | Both cold and restored responses returned 47 at all six lengths. The 132,688-token mapped-tail request also returned 47. |
| 16K generation | The response began with 47 and continued coherently through the 112-token limit. |
| Application checks | Fibonacci returned 55. Stochastic sampling, SSE cancellation, survivor and replacement requests passed. The two-turn tool fixture returned 47 and reused 7,990 prompt tokens on its second turn. |
| Compiler resources | Zero register spills in 1,154 GGUF, seven DFly2 and 26 attention kernel entries. |

The model reserved 25.00 GiB of mapped pinned BF16 compressed KV and
index payload. Eight slots each admit up to 1,048,576 tokens including
generation, or 8,388,608 unique token positions and 524,288 logical
16-token pages. Pinned prefix snapshots have a 16 GiB cap. The device
prefill mirrors reserve 64 / 64 / 128 / 128 MiB across the four GPUs.
The final C=8 sweep reported 456 / 452 / 388 / 388 MiB of free device
memory and 63.46 GiB host memory available. The matching Nsight control
and staging-plus-Q5_K runs each placed 12,550 experts in device memory
and 2,810 in mapped host memory. The longest context tested for
retrieval was 132,688 tokens. Retrieval at 512K and 1M was not measured.

[Final EAR](cycle17-evidence/final-metrics.json)
· [Opt-in staging EAR](cycle17-evidence/gpu-stage-q5-prefill.log)
· [4K parity](cycle17-evidence/parity.log)
· [16K generation](cycle17-evidence/final-64k/generation-cold.json)
· [Tool round trip](cycle17-evidence/final-sweep/tool-second-turn.json)
· [Warm memory](cycle17-evidence/final-sweep/warm-memory.json)
· [Compiler resources](cycle17-evidence/kernel-resources-final.txt)

## Regression checks

- Workspace tests with one test thread and default logging passed with 163 passed and seven ignored. The new Rust trace matched the cold staging spec. [Workspace log](cycle17-evidence/workspace.log)
- Both real-weight CUDA tests passed. [CUDA log](cycle17-evidence/cuda-real.log)
- Formal verification passed 21 configurations, including four liveness configurations, and caught all 28 broken mutations. Both Justfile test recipes ran directly because `just` was unavailable. [Formal log](cycle17-evidence/final-formal.log) · [Release CPU tests](cycle17-evidence/final-release-cpu.log)
- Mock and rig cycles passed. The rig took 186 seconds and ran both Fibonacci and long-form Ruby execution checks. [Mock log](cycle17-evidence/mock.log) · [Rig log](cycle17-evidence/rig.log) · [Rig receipt](cycle-20261203-094725.json)
- `git diff --check` passed. Workspace rustfmt reports pre-existing formatting differences. Aislop reported no errors and 38 findings in existing code. [Formatting output](cycle17-evidence/rustfmt.log) · [Aislop report](cycle17-evidence/aislop-final.json)

Reproduce the saved reference comparison with:

```bash
DS_GGUF_DENSE_EIGHT_WARPS=0 DS_GGUF_EXPERT_GPU_STAGE=0 \
  bash results/cycle17-evidence/ear.sh exact-control prefill decode verify
```

## Handback

All four GPUs reported 0% utilization and no CUDA compute processes.
Their free memory readings were 24,176 / 24,176 / 24,160 / 24,176 MiB.
All timed test and benchmark cycles used the repository runner with a
300-second cap. The source changes are uncommitted, and Git ignores the
raw evidence directory.
[Final GPU inventory](cycle17-evidence/gpu-final.csv)
· [Compute process check](cycle17-evidence/gpu-final-compute.csv)
· [Cycle receipts](cycle17-evidence/cycles)
