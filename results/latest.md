# Autoresearch Cycle 13 on server60

The rolling BF16 pipeline is the default for fixed 1,024-row stages. Its device
ring holds 1,152 rows per slot and layer. It publishes completed prefix blocks to
pinned host memory before the next chunk reuses those rows. The default issues
16 chunks per forward pass. A 128-chunk setting supports one uninterrupted 131,072-row
pass. Mixed prefill and decode keeps the 1,024-row scheduler limit.

The q8_1 candidate remains opt-in because its EAR@10 fell below 0.98. The reference
uses native BF16/FP32, with matching weights, tokenizer, KV precision, and teacher tokens.
The LM head and sensitive F32 projections stay native in both modes.

Base revision `9c3c390` plus the Cycle 13 working tree. All real-model runs used
DeepSeek-V4.1-Flash-1017 Mix-128G on the four fixed RTX 3090 UUIDs. Project Maya was
inactive. The historical Maya measures were 37.9 tok/s AR=1, 48.1 tok/s DSpark at
131K, and 1,821 prefill tok/s at 131K. The Cycle 13 measurements below use shorter prompts.

## Context and cold prefill

Rate is input tokens divided by SSE TTFT. Each timing is a single cold/restored
ledger fixture with temperature 0, top-p 1, no drafter and five output tokens allowed.

| Path | Input tokens | Cold tok/s | Cold TTFT ms | Restored TTFT ms | Restored tokens | Answer |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Rolling BF16 | 1,317 | 277.60 | 4744.24 | 37.91 | 1,316 | 47 / 47 |
| First q8_1 trial | 1,317 | 307.12 | 4288.18 | 85.16 | 1,316 | 47 / 47 |
| Rolling BF16 | 4,096 | 489.98 | 8359.46 | 40.70 | 4,095 | 47 / 47 |
| First q8_1 trial | 4,096 | 559.66 | 7318.67 | 87.52 | 4,095 | 47 / 47 |
| Rolling BF16 | 16,384 | 677.19 | 24194.23 | 59.21 | 16,383 | 47 / 47 |
| First q8_1 trial | 16,384 | 773.32 | 21186.71 | 104.12 | 16,383 | 47 / 47 |
| Rolling BF16 | 32,768 | 619.34 | 52907.80 | 82.86 | 32,767 | 47 / 47 |
| First q8_1 trial | 32,768 | 686.83 | 47709.30 | 131.37 | 32,767 | 47 / 47 |
| Rolling BF16, 64 chunks | 65,536 | 642.57 | 101989.67 | 128.44 | 65,535 | 47 / 47 |

The Cycle 12 fixed-ring 16-chunk trial reached 625.20 tok/s at 16K and 588.42
tok/s at 32K. Rolling AR=1 loaded 12,567 device experts and 2,793 mapped host experts.
The previous AR=1 reference held 12,424 device experts. The live reservation remained
25.00 GiB across eight 1,048,576-token slots. The native MLA payload is 3,200 bytes per
token and the scheduler accounts for it as 524,288 logical pages of 16 tokens.
The largest proven retrieval case is in the table. Full-context retrieval quality remains
unmeasured. Calibration changes the activation operands and leaves this capacity intact.

[Rolling BF16](cycle13-evidence/rolling-native.log) · [First q8_1 trial](cycle13-evidence/rolling-q8.log)

At 16 chunks, loaded GPU free memory was 528, 526, 526 and 526 MiB by the
passive `nvidia-smi` observation. Mapped host experts used 18.46 GiB.
The 64-chunk run loaded 12,560 device experts
and 2,800 mapped experts. Its additional staging is in host memory.

## Decode and generation

| Mode | C | Decode tok/s | Aggregate end-to-end tok/s | Median stream tok/s | Median stream SSE ITL ms | TTFT ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rolling BF16 AR=1 | 1 | 37.09 | 33.00 | 37.09 | 26.81 | 347.08 |
| First q8_1 AR=1 | 1 | 25.26 | 22.78 | 25.26 | 39.56 | 452.79 |
| Optimized q8_1 AR=1 | 1 | 29.56 | 26.86 | 29.56 | 33.72 | 359.48 |
| Optimized q8_1 AR=1 | 4 | 67.69 | 63.18 | 20.34 | 40.72 | 873.14 |
| Optimized q8_1 AR=1 | 8 | 68.68 | 66.82 | 10.76 | 72.53 | 1604.76 |
| q8_1 DSpark K=4 | 1 | 27.80 | 24.78 | 27.80 | 0.03 | 456.26 |
| q8_1 DSpark K=5 | 1 | 26.04 | 23.40 | 26.04 | 0.03 | 454.70 |

| Active streams | Fully occupied decode steps | Steady tok/s | Median step ms |
| ---: | ---: | ---: | ---: |
| 4 | 238 | 96.31 | 10.15 |
| 8 | 220 | 109.22 | 17.93 |

Steady decode uses fully occupied engine ticks from the traced run.
[Trace](cycle13-evidence/steady-q8/steps.jsonl)

C=1 uses the matched Fibonacci request with a 96-token limit. Concurrent runs
issue distinct counting requests with 64-token limits. Decode rate excludes TTFT.
Median stream statistics describe the individual requests in each batch. Speculative SSE
ITL includes gaps within one burst of accepted tokens. The target verify step profile
below measures the GPU time for those batches.

- Rolling BF16 exercised `fib(10) == 55`, SSE cancellation with survivor and replacement. [Run log](cycle13-evidence/rolling-native.log)
- First q8_1 trial exercised `fib(10) == 55`, SSE cancellation with survivor and replacement, stochastic generation at temperature 0.7 and top-p 0.9. [Run log](cycle13-evidence/rolling-q8.log)
- Optimized q8_1 AR=1 exercised `fib(10) == 55`, SSE cancellation with survivor and replacement, stochastic generation at temperature 0.7 and top-p 0.9. [Run log](cycle13-evidence/ar1-q8.log)
- q8_1 DSpark K=4 exercised `fib(10) == 55`, stochastic generation at temperature 0.7 and top-p 0.9. [Run log](cycle13-evidence/dspark-4-q8.log)
- q8_1 DSpark K=5 exercised `fib(10) == 55`, stochastic generation at temperature 0.7 and top-p 0.9. [Run log](cycle13-evidence/dspark-5-q8.log)
- DSpark K=4 took 144.33 ms across four stage totals for one profiled M=5 target verify step. [Profile](cycle13-evidence/dspark-4-q8/serve.log)
- DSpark K=5 took 167.48 ms across four stage totals for one profiled M=6 target verify step. [Profile](cycle13-evidence/dspark-5-q8/serve.log)
- The ledger explanation generated 112 tokens after a
  16,384-token prompt, with a TTFT of
  24.84 seconds. [Generation](cycle13-evidence/long-native/generation-cold.json)

## Teacher-forced quality

Every full calibration contains 640 positions across Rust, Python, math, technical
prose and the 4K ledger prompt. Prefill-only uses native decode. Full q8_1 uses DP4A
decode. Both modes select the same kernels for prefill. Top-5 reports mean set overlap.
EAR@10 renormalizes each distribution on the reference's top ten token IDs.

| Scope | Candidate | Mean EAR@10 | Median | p5 | Min | Full EAR | KL | Top-1 | Top-5 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prefill, first trial | prefill only | 0.970425 | 0.986434 | 0.898970 | 0.405447 | 0.966840 | 0.015546 | 0.967187 | 0.920937 |
| Prefill, native attention | prefill only | 0.974202 | 0.990420 | 0.903883 | 0.427142 | 0.970542 | 0.011537 | 0.967187 | 0.924375 |
| Prefill, optimized | prefill only | 0.972768 | 0.991309 | 0.902888 | 0.379814 | 0.969470 | 0.012874 | 0.964063 | 0.930625 |
| Prefill, native routed MoE | prefill only | 0.973113 | 0.987756 | 0.898850 | 0.669797 | 0.969892 | 0.010428 | 0.960938 | 0.925937 |
| Decode M=1 | prefill only | 0.972646 | 0.980410 | 0.915427 | 0.726185 | 0.969383 | 0.007664 | 0.967187 | 0.940625 |
| Decode M=1 | full q8 | 0.970966 | 0.979277 | 0.912334 | 0.760008 | 0.967787 | 0.008087 | 0.959375 | 0.938125 |
| Verify M=5 | prefill only | 0.972100 | 0.981127 | 0.909907 | 0.714672 | 0.969145 | 0.007867 | 0.965625 | 0.943437 |
| Verify M=5 | full q8 | 0.971185 | 0.981671 | 0.914283 | 0.666153 | 0.968045 | 0.008331 | 0.962500 | 0.937188 |

[Prefill, first trial](cycle13-evidence/ear-prefill-first/ear10-20261203-040608.json) · [Prefill, native attention](cycle13-evidence/ear-prefill-native-attention/ear10-20261203-040840.json) · [Prefill, optimized](cycle13-evidence/ear-prefill-final/ear10-20261203-042926.json) · [Prefill, native routed MoE](cycle13-evidence/ear-prefill-native-routed/ear10-20261203-043151.json) · [Decode M=1](cycle13-evidence/ear-decode/ear10-20261203-041137.json) · [Verify M=5](cycle13-evidence/ear-verify/ear10-20261203-041509.json)

## Verification and kernel resources

- Four-stage vs serial 4K, native: max absolute logit error 0.000000000. It matched 31 exact captured blocks. [Parity](cycle13-evidence/parity-native.log)
- Four-stage vs serial 4K, q8: max absolute logit error 0.000000000. It matched 31 exact captured blocks. [Parity](cycle13-evidence/parity-q8.log)
- The production CUDA build reported zero spills in 1,126 GGUF entries and seven DFly2
  entries. The q8 quantizer uses 15 registers, q8 dense kernels 36–107, and q8 expert kernels
  39–101. Fourteen unrelated legacy kernel entries still have spills.
  [Compiler audit](cycle13-evidence/ptxas-final.log) · [INT8 and DP4A instructions](cycle13-evidence/q8-iq1s.sass.log)
- The live 1,024-row q8_1 MoE profile took 35.93–40.41 ms per layer
  across the four stages, averaged within each GPU. Cycle 12 measured 46.2–46.9 ms
  per layer with native BF16 and fully staged experts. [Profile](cycle13-evidence/ar1-q8/serve.log)
- [TLA+ suite](cycle13-evidence/formal-final.log)
- [CUDA suite](cycle13-evidence/cuda-final.log)
- [Workspace suite](cycle13-evidence/workspace-final.log)
- [Mock cycle](cycle13-evidence/mock-final.log)
- [Rig cycle](cycle13-evidence/rig-final.log)
- [Static scan](cycle13-evidence/aislop-final.log)
- [Clippy](cycle13-evidence/clippy.log)
- [Workspace formatting baseline](cycle13-evidence/fmt.log)

The matched GPU 0 kernel sweep uses a synthetic expert projection
with M=1,024, N=2,304 and K=5,120. INT8 timings include activation quantization.

| Format | Native BF16 µs | q8_1 INT8 µs | Native / q8_1 |
| --- | ---: | ---: | ---: |
| IQ1_S | 511.53 | 1067.32 | 0.48× |
| IQ1_M | 623.74 | 1128.93 | 0.55× |
| IQ2_XXS | 826.32 | 1081.19 | 0.76× |
| Q4_K | 812.70 | 1377.08 | 0.59× |
| Q5_K | 1071.71 | 1786.81 | 0.60× |
| Q6_K | 1058.87 | 1273.64 | 0.83× |
| Q8_0 | 852.60 | 1839.92 | 0.46× |

Pinned host to device transfers measured 26.25–26.27 GB/s.

Peer to peer transfers measured 26.09–26.27 GB/s.

[Rig cycle JSON](cycle-20261203-044316.json)

The rig rerun passed the Python and Ruby coherence checks and the
three API concurrency cases. The first run reached the Ruby check without
a Ruby runtime. The rerun used a temporary local Ruby 3.3.8.
[Runtime](cycle13-evidence/ruby-runtime.txt) · [First run](cycle13-evidence/rig-missing-ruby.log)

Serving cycle exit codes are in the [run status](cycle13-evidence/serving-status.txt).

## Final state

The symlink targets the installed Mix-128G model. GPU state and compute applications
were checked after the cycles. [Final GPU inventory](cycle13-evidence/gpu-final.csv)

[Baseline and hypotheses](cycle13-evidence/hypotheses.md) · [Precision commands](cycle13-evidence/verify-precision.sh) · [Serving commands](cycle13-evidence/verify-serving.sh)
