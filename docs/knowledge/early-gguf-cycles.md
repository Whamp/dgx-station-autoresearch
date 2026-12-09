# Early GGUF cycles (9B–12)

These are the first Mix-128G and Maya-S measurements on Gargantua's four RTX
3090s. The setup differed from today's: eight 1M-token KV slots, and in Cycle 10
an [11, 8, 11, 10] layer split instead of ten layers per GPU. The figures are
superseded. Use them only to understand how the current defaults were chosen.
Current results are in [results/latest.md](../../results/latest.md). The receipts
for these cycles lived in local files that were never committed.

## Cycle 9B drafter comparison

All modes used the same release binary, Responses SSE, greedy decoding, and
reasoning disabled. Mix-128G used eight 1M slots. Maya-S used one 1M slot.

| Checkpoint and fixture | AR=1 tok/s | DSpark K=4 tok/s | DFly2 B=6 tok/s |
| --- | ---: | ---: | ---: |
| Mix-128G Fibonacci 96 | 36.09 | 36.53 | 39.96 |
| Mix-128G Fibonacci 208 | 33.95 | 32.91 | 30.15 |
| Mix-128G Counting 64 | 33.89 | 29.33 | 30.46 |
| Mix-128G 16,384-token generation | 33.01 | 23.54 | 16.60 |
| Maya-S Fibonacci 96 | 6.49 | 16.00 | 15.45 |
| Maya-S Fibonacci 208 | 11.24 | 14.59 | 13.48 |
| Maya-S 4,096-token generation | 14.40 | 12.29 | 9.52 |
| Maya-S 16,384-token generation | 14.62 | 7.58 | 9.64 |

At 16K, DSpark accepted 75/144 proposals (52.1%). DFly2 accepted 68/220
(30.9%). All three modes returned `47` cold and from 16,383 cached prompt
tokens. DFly2 reused the target KV and index picks with zero drafter KV
seeding. On non-abliterated Maya-S at 16K, DSpark accepted 64/120 proposals
(53.3%) and DFly2 accepted 62/170 (36.5%). The DSpark measurement includes
a 5.18 s single-token fallback. TTFT, ITL, acceptance, kernel timings, and
memory measurements were in a Cycle 9B receipt that was never committed.

## Cycle 10 Mix-128G kernel and serving results

Cycle 10 stages packed GGUF blocks cooperatively and uses exact BF16
tensor-core fragments with FP32 scales. The runs use four RTX 3090s,
[11, 8, 11, 10] layers, and eight 1M-token KV slots. Cold-expert
prefill defaults to mapped host weights. DS_GGUF_PREFILL_DMA=1 enables
the experimental transfer-bank path.

| Measure | Cycle 8 or 9B | Cycle 10 | Project Maya reference |
| --- | ---: | ---: | ---: |
| Cold prefill, 4K | 379.15 tok/s | 420.73 tok/s | 1,821 tok/s at 131K |
| Cold prefill, 16K | 373.80 tok/s | 404.55 tok/s | 1,821 tok/s at 131K |
| GPU 1 resident MoE, 1,024 rows | 43.90 ms/layer | 44.61 ms/layer | — |
| Fibonacci 96, AR=1 | 36.09 tok/s | 36.20 tok/s | ~37.9 tok/s |
| Fibonacci 96, DSpark K=4 | 36.53 tok/s | 38.09 tok/s | ~48.1 tok/s at 131K |
| Fibonacci 96, DFly2 B=6 | 39.96 tok/s | 38.68 tok/s | — |

The Project Maya figures use the reference workloads in the baseline table.
On the matched 669b896 control, native prefill was 132.34 and
135.85 tok/s at 4K and 16K. Every cold and restored retrieval
through 16K returned 47. The worst real-weight FP32 relative RMS was
3.43e-07. The Cycle 10 receipt with the projection sweep, TTFT, target verification,
concurrency, and parity was never committed.

## Cycle 11 Mix-128G prefill on four Gen4 ×16 links

The backbone now uses ten layers per GPU. Native BF16 cold prefill
reached **491.04 tok/s at 4K** and **475.33 tok/s at 16K**. Cold and
restored retrieval returned 47 at 1,317, 4,096, 16,384, and 32,768
tokens. Project Maya's 1,821 tok/s reference uses a 131K prompt.

The dense FP16 cuBLASLt trial reached 587.72 tok/s at 4K and failed
the serial-versus-pipeline logit gate. The default uses native BF16
and 1,024-row stages. See the [retired experiments](retired-experiments.md) for the FP16 results. `DS_GGUF_PREFILL_STAGE_ROWS=adaptive`
enables 1,024–4,096 rows for benchmarks. The Cycle 11 receipt was never committed.


## Cycle 12 Mix-128G prefill experiments

The four-GPU pipeline now finishes transferring a stage’s previous output
before it receives new input into the same buffers. The prefill trials use
packed native GGUF slabs in one or two device banks per GPU. CUDA events
order each DMA copy and keep the bank live until the routed experts finish.

| Run and measure | 4,096 tokens | 16,384 tokens | 32,768 tokens |
| --- | ---: | ---: | ---: |
| Cycle 11 native engine prefill | 491.04 tok/s | 475.33 tok/s | 420.56 tok/s |
| Cycle 12 mapped control, input tokens divided by SSE TTFT | 478.57 tok/s | 467.13 tok/s | 417.96 tok/s |
| Cycle 12 one bank and four-chunk waves, input tokens divided by SSE TTFT | 441.23 tok/s | 496.99 tok/s | 451.72 tok/s |
| Cycle 12 one-bank wave, engine diagnostic | 463.24 tok/s | 501.46 tok/s | 451.47 tok/s |
| Cycle 12 16-chunk mapped pipeline, input tokens divided by SSE TTFT | 443.17 tok/s | 625.20 tok/s | 588.42 tok/s |

The wave returned 47 cold and restored at all four lengths through 32K
and matched mapped serial logits at 16K. It improved the tested long
prefills by 6–8% and reduced Fibonacci 96 decode from 36.57 to 31.96 tok/s.
Project Maya's **1,821 tok/s** engine reference uses a 131K prompt. The Cycle 12
runs are shorter and use separate API and engine timings. The default uses
native BF16 with mapped cold experts. Opt into slab trials with
`DS_GGUF_PREFILL_COLD_BANKS=1` or `2`. Use
`DS_GGUF_PREFILL_WAVE_CHUNKS=4` for the long-prompt layer-major schedule.
The fastest native long-prompt trial used `DS_GGUF_PREFILL_CHUNKS=16`
with fixed 1,024-row stages and chunk-major execution. The wider batch
reserved more sliding-window memory and reduced Fibonacci 96 decode to
33.78 tok/s.
The Cycle 12 receipt was never committed.
