# Autoresearch Cycle 19 — device index keys and vectorized BF16 dequantization

On server60 with Mix-128G, the final 128-chunk build reached **2,394 tok/s at 131,072 tokens**. Cycle 18 measured 1,060 tok/s on the same retrieval fixture. The recorded Project Maya reference is 1,821 tok/s. DSpark K=5 reached 45.94 tok/s against Maya’s 48.1 tok/s target. Cold and restored requests returned 47. A 132,688-token extension reused 131,068 tokens and returned 47 from the mapped fallback.

## What changed

- Each prefill stage mirrors one causal BF16 index-key prefix in VRAM. The mirror takes 16 MiB on GPU 0 and 1 and 32 MiB on GPU 2 and 3. Allocation comes from the existing runtime reserve after expert placement. The mapped host copy remains authoritative. The same stream reads the mirrored keys after the producer has published them. A stage wave reuses the same compressed KV or key view across layers when the source and chunk match. The mapped path serves mixed slots, the serial path, and chunks that extend past 131,072 tokens.
- IQ and aligned Q4_K/Q5_K dequantization emit 16 bytes of BF16 per lane. The IQ1_S, IQ1_M, and IQ2_XXS variants coalesce packed loads and use pairwise BF16 conversion. The original scalar path handles unaligned buffers.
- Each stage owns a pinned destination for hot-expert route descriptors. The CPU still waits for valid descriptors before submitting the expert GEMMs.
- Native GGUF uses the Engram worker's pinned buffers. The 128-chunk run reclaimed about 16 GiB of available host memory after dropping unused legacy embedding allocations. The rolling configuration kept the same device allocation sizes and retained the 1,024-row mixed-traffic limit.

## 32K Nsight Systems comparison

| Metric | Cycle 18 baseline | Cycle 19 |
| --- | ---: | ---: |
| Cold prefill, tok/s | 1,378.41 | 2,243.45 |
| Full cold request, s | 23.801 | 14.634 |
| Indexer scoring, summed GPU s | 14.707 | 0.505 |
| BF16 dequantization, summed GPU s | 11.331 | 5.100 |
| Packed routed MMA, summed GPU s | 12.932 | 13.055 |
| Host-to-device transfers, GiB | 2.438 | 1.019 |
| GPU 0 active | 49.2% | 65.1% |
| GPU 1 active | 50.8% | 72.6% |
| GPU 2 active | 82.9% | 79.0% |
| GPU 3 active | 76.3% | 68.3% |
| Route-descriptor D2H calls | 1,280 | 1,280 |
| Summed CPU time inside the route-descriptor memcpy calls | 58.221 s | 0.010 s |

Both traces used eight native KV slots, C=1, cold 32,768-token inputs, five maximum generated tokens, greedy sampling, and a 64-route cutoff. The Cycle 19 capture served a cold 16K request before the cold 32K request. The CUDA stream synchronization still accounts for the host wait after the pinned copy. [Trace attribution](cycle19-evidence/trace-attribution.json)

## Routed cutoff and side-stream trials

All cutoff runs use the matched 16,384-token cold and restored retrieval fixture. The 48-route result was within 0.4% of 64. Keep the qualified 64-route default.

| Minimum routes | Cold tok/s | Cold / restored |
| ---: | ---: | --- |
| 16 | 2,028.40 | 47 / 47 |
| 24 | 2,077.19 | 47 / 47 |
| 32 | 2,094.87 | 47 / 47 |
| 48 | 2,127.54 | 47 / 47 |
| 64 | 2,120.85 | 47 / 47 |

An isolated resident expert probe placed the next expert's gate/up dequantization on a second stream. Across 32, 48, 64 and 128 routes, a 48-expert batch took 1.0–4.1% longer despite identical output bits. Keep same-stream staging. [Overlap probe](cycle19-evidence/overlap.log)

## 16K trace and Ampere kernel counters

The 16K traces put indexer scoring at 0.603 versus 0.142 summed GPU-seconds and BF16 dequantization at 5.810 versus 2.579. The baseline repeat had 9.73 s with all four GPUs idle, so the unprofiled 1,905 tok/s Cycle 18 result and the 2,121 tok/s 64-route sweep are the wall-clock comparison. [Trace attribution](cycle19-evidence/trace-attribution.json)

An RTX 3090 profile of the Layer 10 IQ1_S expert measured 35.23 µs median and 79.75% peak sustained DRAM throughput across three launches. The previous cycle measured 98.72 µs and 28.76% on the same expert shape. In the direct same-buffer check, the vector path took 35.41 µs and the scalar path took 85.39 µs. Q4_K, Q5_K, IQ1_S, IQ1_M and IQ2_XXS matched scalar BF16 output bit for bit. The aligned IQ1_S SASS contains a 128-bit store and paired BF16 conversions. The final compiler report has zero spills across 1,185 GGUF, seven DFly2 and 26 attention kernel entries. [Real IQ1_S Nsight Compute CSV](cycle19-evidence/candidate-iq1-real.ncu.csv) · [SASS](cycle19-evidence/iq1-s-dequant.sass) · [Compiler resources](cycle19-evidence/ptxas-final.log)

## Decode trials

Five matched 96-token SSE requests measured 45.67 tok/s for the Cycle 19 control and 45.98 tok/s with the fused MXFP4 draft gate/up trial. Median draft time moved from 9.96 to 9.51 ms. Both emitted 5.052 tokens per speculative step. The final build measured 45.94 tok/s at K=5, below Maya's 48.1 target. The fused kernel shares BF16 activation loads and preserves the per-projection FP32 FMA and shuffle order. The exact reference toggle selects the original draft path.

The three-route IQ verify trial reached 44.38 tok/s in serving. The six-route split gate/up trial reached 41.20 tok/s despite using 62–64 registers and zero spills. Its resident fixture raised gate occupancy from 40.8% to 65.1%, with 13.95% DRAM versus 14.26% on the control. The experiment with up to four mapped experts staged per layer reached 45.86 tok/s. The final source retains the original target verify dispatch. [Serving controls](cycle19-evidence/control-k5.log) · [Draft-only trial](cycle19-evidence/fused-draft-k5.log) · [Split verify](cycle19-evidence/split-six-k5.log) · [Staged verify](cycle19-evidence/cold-verify-k5.log)

The synthetic five-row MXFP4 profile cut the draft gate/up median from about 690 to 614 µs and raised DRAM throughput from 14.4% to 16.2%. The six-row target fixture and both draft fixtures had identical FP32 output digests before and after the trials. [Draft counters and digests](cycle19-evidence/ncu-verify-and-draft.log) · [Split verify counters](cycle19-evidence/split-six-trial1.ncu.csv)

## Serving and capacity

| Input tokens | Layout | Cold tok/s | Cold TTFT | Restored TTFT | Cold / restored |
| ---: | --- | ---: | ---: | ---: | --- |
| 1,317 | default | 692.18 | 1,902.69 ms | 36.14 ms | 47 / 47 |
| 4,096 | default | 1,392.99 | 2,940.43 ms | 39.51 ms | 47 / 47 |
| 16,384 | default | 2,166.74 | 7,561.59 ms | 59.40 ms | 47 / 47 |
| 32,768 | default | 2,253.34 | 14,541.97 ms | 76.36 ms | 47 / 47 |
| 65,536 | 64 chunks | 2,471.45 | 26,517.20 ms | 126.52 ms | 47 / 47 |
| 131,072 | default | 2,182.46 | 60,056.88 ms | 236.14 ms | 47 / 47 |
| 131,072 | 128 chunks | 2,393.54 | 54,760.65 ms | 238.44 ms | 47 / 47 |

The clean 128-chunk prefill reached 2,393.54 tok/s, 31.4% above the recorded Maya rate. The default layout reached 2,182.46 tok/s. The rolling runs measured 2,351.14 during the earlier optimized build and 2,083.22 during a repeat with compiler jobs active. The final run restored 131,071 input tokens. The mapped-tail extension restored 131,068 tokens and returned 47 after 4,179 ms to first token. [Clean rolling run](cycle19-evidence/final-131k-clean.log) · [Default layout run](cycle19-evidence/final-131k-default.log)

The clean 131K process reserved 25.00 GiB of mapped native BF16 KV for eight slots of 1,048,576 tokens each and placed 12,568 backbone experts in VRAM. It had 432 / 432 / 354 / 354 MiB free across the four GPUs after the workload. The key mirrors consume 96 MiB aggregate from the existing runtime reserve. Retrieval quality was exercised through 132,688 tokens. [Cold and restored workload log](cycle19-evidence/final-131k-clean.log) · [Weight and KV allocation log](cycle19-evidence/final-131k-clean-api/serve.log)

| Decode mode | Median tok/s | Median SSE ITL | First TTFT | Median TTFT after first request |
| --- | ---: | ---: | ---: | ---: |
| AR=1 | 38.96 | 25.52 ms | 551.59 ms | 330.68 ms |
| DSpark K=4 | 43.56 | 0.030 ms | 1,774.83 ms | 386.44 ms |
| DSpark K=5 | 45.94 | 0.027 ms | 5,479.66 ms | 385.43 ms |

Each decode rate is the median of five 96-token requests. DSpark emits bursts and its median SSE ITL includes gaps within a burst. The K=5 verify and draft medians were 106.41 and 9.54 ms, respectively. [Native AR=1 serving](cycle19-evidence/final-serving.log) · [K=4](cycle19-evidence/final-k4.log) · [K=5](cycle19-evidence/final-k5.log)

The C=4 and C=8 mixed prefill/decode bursts yielded 83.59 and 81.97 aggregate SSE decode tok/s. During fully active decode, the engine reached 124.33 and 135.83 aggregate tok/s. Individual stream rates ranged 21.86–30.87 and 11.03–17.06 tok/s, respectively. [Per-stream throughput, TTFT and ITL](cycle19-evidence/final-concurrency.json)

## Numerical and serving checks

| EAR scope | Positions per router mode | Fixed-router mean EAR@10 | Free-router mean EAR@10 |
| --- | ---: | ---: | ---: |
| [prefill](cycle19-evidence/final-ear-prefill-api/ear10-20261203-160702.json) | 640 | 0.999554 | 0.993338 |
| [decode](cycle19-evidence/final-ear-decode-api/ear10-20261203-160908.json) | 640 | 0.999344 | 0.992181 |
| [verify](cycle19-evidence/final-ear-verify-api/ear10-20261203-161136.json) | 640 | 0.999353 | 0.992672 |
| [verify-six](cycle19-evidence/final-ear-verify-six-api/ear10-20261203-161355.json) | 640 | 0.999376 | 0.992233 |

All four per-position EAR receipts are byte-for-byte identical to the Cycle 18 receipts. The comparisons use the saved `DS_GGUF_EXACT_REF=1` logits and fixed router trace with the same teacher inputs and checkpoint.

Fibonacci returned 55. The 112-token generation on the 16K fixture, stochastic sampling, SSE disconnect/replacement and two-turn tool round trip passed. The second tool turn reused 7,990 input tokens and returned 47. [Serving qualification](cycle19-evidence/final-serving.log) · [64K and 112-token generation](cycle19-evidence/final-64k.log)

The direct prefill audit against the Cycle 18 default build scored EAR@10 **1.000000**, zero maximum absolute logit error, and identical top-1 and top-5 rankings on all 640 positions. The 4,096-token serial and rolling runs had zero maximum logit error and matched all 31 captured prefix blocks, including the rolling sequence in a separate slot. [Direct Cycle 18 comparison](cycle19-evidence/final-ear-vs-cycle18.log) · [Serial and rolling parity](cycle19-evidence/final-parity.log)

| Check | Outcome |
| --- | --- |
| Workspace tests with default logging and one test thread | 163 passed, seven ignored by default |
| Real-weight CUDA tests | Two passed |
| Formal models | 21 configurations and 28 expected mutation failures |
| Bounded mock cycle | Passed |
| Bounded rig cycle | Passed, including Ruby Game of Life |


The rig run executed the generated Ruby script and verified both generations of the 100×100 Game of Life fixture. The response contained 2,014 tokens and the three grids contained 5,012, 2,758 and 2,487 live cells. Measured peer bandwidth across the GPU pairs was approximately 26.2 GB/s. All four GPUs reported 0% utilization with no compute processes at handback. [Workspace test log](cycle19-evidence/final-workspace.log) · [Real-weight CUDA log](cycle19-evidence/final-cuda.log) · [Formal checks](cycle19-evidence/formal-final.log) · [Mock cycle](cycle19-evidence/final-mock.log) · [Rig receipt](cycle19-evidence/rig-run-receipt.md) · [GPU handback state](cycle19-evidence/handback-gpu-state.txt)

The final diff passed the whitespace check. The Rust formatter also flagged existing formatting in the base revision. The final static scan reported no errors or diagnostics on modified lines. [Static scan](cycle19-evidence/aislop-final.json)

## Reproduction

All rig runs use the checkpoint linked at `models/deepseek-4.1-flash-1017`, public Responses API fixtures, and the fixed server60 GPU UUID order. The base revision is `4d18929`. The command receipts record the candidate binary, exact environment, status and passive GPU measurements. The 131K maximum-throughput run used `DS_GGUF_PREFILL_CHUNKS=128`. Set `DS_GGUF_PREFILL_INDEX_KEYS_DEVICE=0` to restore mapped-key scoring for comparisons. Every test and benchmark cycle used the 300-second cap.

[Throughput comparison](cycle19-evidence/performance.html) · [Candidate binary checksums](cycle19-evidence/final-binaries.sha256)
