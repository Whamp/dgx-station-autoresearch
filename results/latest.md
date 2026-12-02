# Autoresearch Cycle 9B on server60

**DSpark K=4 remains the default.** It led the two drafters on the 16K
Mix-128G generation fixture and both Maya-S Fibonacci fixtures. AR=1 led
every long-generation comparison. Each mode passed exact retrieval at
every tested length, including 16K on both checkpoints.

Cycle 9B used four RTX 3090s with native SM 8.6 kernels and layer
placement 11/8/11/10. All timed modes used the same release binary
(`db5cb12ac82233b9ebfe698c4010b2373d6019ca8f32684bc845f7273b2cdee4`),
built from `af626ab6369f5c302b3ab5f37c55687008db9a59` and the Cycles
1–9 worktree. The trace-only parity change came after the binary was frozen.
[Installed GGUF manifest](cycle9b-evidence/checkpoint-files.txt).
[Cycle 8 baseline](cycle9-evidence/cycle8-baseline.md).

Timed requests used Responses SSE, greedy temperature 0, top-p 1, and
reasoning disabled. Decode rate spans the first through last visible SSE
delta and excludes the first output token from the numerator. TTFT includes
admission and prefill. Median SSE inter-token latency reflects burst delivery
during speculation. Acceptance uses four attempted proposals per DSpark
step and five per DFly2 step. Mean emitted tokens per decode step includes
single-token fallbacks and excludes the first token emitted at prefill.
OS page cache was uncontrolled.

## Mix-128G short decode

| Mode | Fixture | Output tokens | Decode tok/s | SSE ITL p50 (ms) | TTFT (ms) | Draft / verify p50 (ms) | Accepted / proposed | Emitted / step |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AR=1 | Fibonacci 96 | 96 | 36.09 | 27.57 | 570.44 | — | — | 1.00 |
| AR=1 | Fibonacci 208 | 208 | 33.95 | 28.91 | 403.45 | — | — | 1.00 |
| AR=1 | Counting 64 | 64 | 33.89 | 29.41 | 359.67 | — | — | 1.00 |
| DSpark K=4 | Fibonacci 96 | 96 | 36.53 | 0.02 | 5414.64 | 10.00 / 107.52 | 73/88 (83.0%) | 4.32 |
| DSpark K=4 | Fibonacci 208 | 208 | 32.91 | 0.03 | 459.56 | 10.05 / 113.47 | 156/204 (76.5%) | 4.06 |
| DSpark K=4 | Counting 64 | 64 | 29.33 | 0.02 | 406.54 | 9.93 / 107.46 | 45/72 (62.5%) | 3.50 |
| DFly2 B=6 | Fibonacci 96 | 96 | 39.96 | 0.02 | 652.39 | 14.78 / 120.09 | 77/85 (90.6%) | 5.28 |
| DFly2 B=6 | Fibonacci 208 | 208 | 30.15 | 0.03 | 455.30 | 14.67 / 129.19 | 159/240 (66.2%) | 4.31 |
| DFly2 B=6 | Counting 64 | 64 | 30.46 | 0.03 | 406.47 | 14.34 / 125.22 | 49/75 (65.3%) | 4.20 |

The three modes matched exact text on the short prompts. The Fibonacci
208 code passed `fib(10) == 55` and four additional values in all modes.
The first AR=1 run completed the short prompts, then the fixture generator
failed to parse the Maya tokenizer descriptor. A separate successful AR=1
cycle used the Cycle 8 tokenizer for the 16K prompts. Its repeated short
rates were 29.21, 34.21, and 34.08 tok/s. A static-analysis compile
overlapped its short run and the start of prefill. The table uses the
original short run. The DSpark Fibonacci 96 first-request TTFT had a 5.41 s
startup outlier. Both observations remain in the raw traces.

## Mix-128G 16,384-token generation

| Mode | Output tokens | Decode tok/s | SSE ITL p50 (ms) | TTFT (ms) | Draft / verify p50 (ms) | Accepted / proposed | Emitted / step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AR=1 | 112 | 33.01 | 30.23 | 43364.60 | — | — | 1.00 |
| DSpark K=4 | 112 | 23.54 | 0.03 | 43785.82 | 10.00 / 121.24 | 75/144 (52.1%) | 3.08 |
| DFly2 B=6 | 112 | 16.60 | 0.03 | 43438.96 | 15.26 / 136.73 | 68/220 (30.9%) | 2.52 |

Each answer started with `47` and used the ledger facts. The three greedy
continuations diverged after the shared opening. DFly2 used the target's
compressed KV and index picks, with lower acceptance than DSpark on this
prompt.

## Mix-128G 16,384-token exact retrieval

| Mode | Cold / restored answer | Cached prompt tokens | Cold / restored TTFT (ms) | Cold prefill (tok/s) |
| --- | --- | ---: | ---: | ---: |
| AR=1 | 47 / 47 | 16,383 | 43720.96 / 74.21 | 375.93 |
| DSpark K=4 | 47 / 47 | 16,383 | 43882.95 / 84.83 | 374.74 |
| DFly2 B=6 | 47 / 47 | 16,383 | 43814.47 / 81.90 | 375.32 |

DFly2 replayed the final prompt row after restoring the shared target
cache. Drafter KV seed time was **0.00 ms**. The trace shows 20.47 ms
for target prefix restore. The single visible text delta on each
retrieval cannot establish a decode rate or median ITL.

## DFly2 sampling and concurrency on Mix-128G

The 0.7 temperature, 0.9 top-p, seed-42 request completed 64 output tokens
without a server error. It counted from 1 through 22, accepted 53/55
proposals over 11 verification steps, and decoded at 41.56 tok/s.
Mean emitted tokens per step was 5.73. Draft and verify medians were
14.27 ms and 123.28 ms.

| Streams | Aggregate decode tok/s | Aggregate end-to-end tok/s | Steady tok/s | Tick p50 (ms) | Per-stream decode tok/s |
| ---: | ---: | ---: | ---: | ---: | --- |
| 4 | 55.32 | 51.44 | 81.44 | 11.83 | 15.00, 20.21, 17.87, 16.12 |
| 8 | 58.55 | 56.79 | 97.99 | 19.77 | 8.35, 11.17, 12.13, 9.74, 9.17, 10.37, 8.71, 8.21 |

All twelve streams returned 64 tokens and passed the counting sequence
checks. Steady throughput covers ticks with all streams decoding. The
server uses batched target decoding during overlapping streams and DFly2
for a single eligible stream. Both concurrency batches reserved eight
slots at 1,048,576 tokens each, for 8,388,608 tokens and 25.00 GiB of pinned
native BF16 KV and index payload. The allocation supports these configured
limits. Live prompt quality was exercised up to 16,384 tokens.

| Streams | GPU 0 used/free (MiB) | GPU 1 | GPU 2 | GPU 3 | Host used/available (GiB) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 23664/514 | 22700/1478 | 23658/520 | 23674/504 | 71.36/52.28 |
| 8 | 23666/512 | 22702/1476 | 23660/518 | 23676/502 | 71.47/52.16 |

Host use is `MemTotal - MemAvailable`. Other per-mode residency and
per-stream TTFT are in the [raw metrics](cycle9b-evidence/metrics.json).

## Maya-S short decode and 4,096-token generation

Maya-S is the non-abliterated checkpoint. Every mode used one 1,048,576-token
slot and reserved 3.125 GiB of pinned BF16 KV and index data. Both Fibonacci
fixtures returned matching text across all modes and passed the five-value
execution check, including `fib(10) == 55`. AR=1 had a 6.07 s decode step
on Fibonacci 96. The measured throughput includes that stall.

| Mode | Fixture | Output tokens | Decode tok/s | SSE ITL p50 (ms) | TTFT (ms) | Draft / verify p50 (ms) | Accepted / proposed | Emitted / step |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AR=1 | Fibonacci 96 | 96 | 6.49 | 98.27 | 880.18 | — | — | 1.00 |
| AR=1 | Fibonacci 208 | 208 | 11.24 | 90.39 | 841.18 | — | — | 1.00 |
| AR=1 | 4K generation | 96 | 14.40 | 69.90 | 13937.50 | — | — | 1.00 |
| DSpark K=4 | Fibonacci 96 | 96 | 16.00 | 0.02 | 931.97 | 9.14 / 272.18 | 74/88 (84.1%) | 4.32 |
| DSpark K=4 | Fibonacci 208 | 208 | 14.59 | 0.03 | 908.69 | 9.57 / 252.97 | 153/216 (70.8%) | 3.83 |
| DSpark K=4 | 4K generation | 96 | 12.29 | 0.03 | 13970.64 | 9.31 / 230.86 | 63/128 (49.2%) | 2.97 |
| DFly2 B=6 | Fibonacci 96 | 96 | 15.45 | 0.02 | 928.31 | 14.79 / 305.17 | 75/95 (78.9%) | 4.75 |
| DFly2 B=6 | Fibonacci 208 | 208 | 13.48 | 0.03 | 902.62 | 15.03 / 283.02 | 157/255 (61.6%) | 4.06 |
| DFly2 B=6 | 4K generation | 96 | 9.52 | 0.03 | 14009.75 | 15.57 / 256.95 | 59/180 (32.8%) | 2.64 |

| Mode | Cold / restored answer | Cached prompt tokens | Cold / restored TTFT (ms) | Cold prefill (tok/s) |
| --- | --- | ---: | ---: | ---: |
| AR=1 | 47 / 47 | 4,095 | 13844.78 / 75.92 | 298.46 |
| DSpark K=4 | 47 / 47 | 4,095 | 13910.24 / 83.69 | 297.02 |
| DFly2 B=6 | 47 / 47 | 4,095 | 13954.24 / 83.37 | 296.06 |

All three 4K generation replies used the correct value. DSpark and DFly2
produced the same text. AR=1 produced a different continuation.

| Mode | GPU 0 used/free (MiB) | GPU 1 | GPU 2 | GPU 3 | Host used/available (GiB) | Lowest available (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AR=1 | 23654/524 | 23706/472 | 23660/518 | 23668/510 | 99.48/24.16 | 24.13 |
| DSpark K=4 | 23656/522 | 23714/464 | 23658/520 | 23680/498 | 107.59/16.05 | 16.02 |
| DFly2 B=6 | 23654/524 | 23714/464 | 23670/508 | 23672/506 | 107.46/16.17 | 16.04 |

The host reported zero swap and at least 113.6 GiB available before each
4K load. The 100 ms watchdog used an 8 GiB abort threshold. Actual cold
expert slabs occupied 77.88, 86.12, and 85.52 GiB of pinned host RAM in
the three modes. The loader initialized an empty prefix snapshot vector.
It applies a 16 GiB cap when saving snapshots as requests arrive.

## Maya-S 16,384-token generation and shared-prefix retrieval

Each cycle ran one cold 16K generation request and one same-length
retrieval request with a different suffix. Every retrieval returned
`47` from 16,328 shared prompt tokens. The distinct-suffix retrieval
TTFT was 1292.85 ms for AR=1, 1390.03 ms for DSpark, and 1375.95 ms for
DFly2. Separating the 4K and 16K evaluations kept each run within the
300-second cap. Lowest available host RAM was 24.53, 16.03, and 16.52 GiB.

| Mode | Output tokens | Decode tok/s | SSE ITL p50 (ms) | TTFT (ms) | Draft / verify p50 (ms) | Accepted / proposed | Emitted / step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AR=1 | 96 | 14.62 | 68.44 | 55098.87 | — | — | 1.00 |
| DSpark K=4 | 96 | 7.58 | 0.03 | 52163.32 | 9.74 / 235.58 | 64/120 (53.3%) | 3.06 |
| DFly2 B=6 | 96 | 9.64 | 0.03 | 52363.88 | 15.51 / 276.16 | 62/170 (36.5%) | 2.79 |

The three generation replies used `47` and produced different greedy
continuations. The DSpark run includes a 5.18 s single-token fallback on
its final token. Its median verify time reflects the speculative steps.

## DFly2 latency and default selection

On Mix-128G, median draft time was 14.34–15.26 ms in the
greedy fixtures. Twelve warmed replays on the real 923-token target
trace measured 14.81 ms median end to end across the draft graphs.
The stage medians were 2.79 ms on GPU 0, 2.62 ms on GPU 2, 2.54 ms on
GPU 3, and 6.92 ms for the correction graph and LM head on GPU 3.
This trace times the existing synchronization points with context
keys already gathered. The synthetic replay measured 18.83 ms median.
Both CUPTI attempts initialized but emitted no kernel activity records,
so per-kernel device timings and hardware counters remain unmeasured.
[Real trace and stage timings](cycle9b-evidence/trace-target-final.log).
[Synthetic trace and stage timings](cycle9b-evidence/trace-synthetic-final.log).

DSpark used less total decode time across the four Mix-128G fixtures.
DFly2 led on Mix-128G Fibonacci 96 and on the Maya-S 16K comparison
between drafters, which included the DSpark fallback stall. Set
`DS_DRAFTER=dfly2` to select DFly2. The four warmed graphs replayed as
intended. The timing evidence supports retaining the measured kernels.

## Parity and verification

The AngelSpec gate checks same-input layer-0 operations and the five
synthetic correction steps below 0.25% relative RMS. It checks every
full-chain activation and logit comparison below 3.0% on the synthetic
and real traces. The actual native argmax, saved proposal, and oracle
argmax must agree at every proposal slot.

| Check | Synthetic trace | Real Mix-128G trace |
| --- | ---: | ---: |
| Largest layer-0 same-input RMS | 0.0232% | 0.0249% |
| Largest correction RMS with the same backbone output | 0.1088% | 0.4838% |
| Largest full-chain RMS | 2.7512% | 1.6645% |
| Exact greedy proposal IDs | 5/5 | 5/5 |

The real same-input correction replay still runs the entire nested
correction graph. Three of its five replays exceeded 0.25%. The
0.25% correction gate applies to the synthetic qualification fixture.
The real trace reproduced the expected five proposal IDs. Each proposal's
top-five set matched. Two IDs swapped rank within one set. The maximum
absolute difference for a matching top-five ID was 0.1121 logits.
[Synthetic oracle](cycle9b-evidence/parity-synthetic-gate.log).
[Real Mix-128G oracle](cycle9b-evidence/parity-target-gate.log).

- Workspace tests passed 158, with seven ignored. Both ignored real-weight
  DFly2 trace fixtures ran as separate cycles and passed. [Workspace](cycle9b-evidence/workspace-handback.log).
  [Synthetic trace](cycle9b-evidence/trace-synthetic-final.log). [Real trace](cycle9b-evidence/trace-target-final.log).
  A final synthetic replay after the test-only lint cleanup produced identical
  proposal IDs and binary logits. [Final synthetic replay](cycle9b-evidence/trace-synthetic-handback.log).
- CUDA unit tests passed 19, with two ignored. All 17 formal configurations
  and 20 broken mutations passed. [CUDA](cycle9b-evidence/cuda-tests.log). [Formal specs](cycle9b-evidence/formal.log).
- The seven DFly2 SM 8.6 kernels in the dedicated translation unit compiled
  with zero spill stores or loads. The release report contains 14 legacy
  spill-reporting functions. [DFly2 ptxas](cycle9b-evidence/ptxas.log).
- Clippy completed with warnings from the broader codebase. The scoped
  static analysis reported three size warnings and zero errors.
  The parity harness and draft stage remain grouped around the trace flow.
  Ruff, ty and targeted Rust formatting passed. [Clippy](cycle9b-evidence/clippy-handback.log).
  [Scope and diagnostics](cycle9b-evidence/aislop-final.json).

## Clean handback

Every serving process exited with status zero. The target symlink was
restored after each Maya-S run and resolves to Mix-128G. All four RTX 3090s
show 1 MiB used and zero compute applications. Project Maya stayed stopped
throughout. [Final GPU state](cycle9b-evidence/gpu-final.csv).
[Final checkpoint link](cycle9b-evidence/model-symlink-final.txt).
[Final host memory](cycle9b-evidence/host-final.txt).
