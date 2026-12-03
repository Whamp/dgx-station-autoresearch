# Cycle 11 · Balanced Gen4 ×16 placement and dense prefill

Mix-128G native BF16 reached **491.04 prefill tok/s at 4K** and **475.33
at 16K**. Cycle 10 measured 420.73 at 4K and 404.55 at 16K on the previous
PCIe topology. A native repeat reached 420.56 tok/s at 32K. Project Maya's historical
1,821 tok/s result uses a 131K prompt. The Cycle 11 throughput target
of 1,200–2,000 tok/s remains unmet.

The reseated Cycle 10 binary ran the 4K and 16K cold requests in
9.42 and 38.55 seconds to first text. The balanced native control
reached 491.04 and 475.33 engine tok/s at 8.47 and 34.66 seconds to
first text. The dense FP16 trial then reached 7.10 and 29.33 seconds.
[Reseated baseline](cycle11-evidence/base-mix-ar1) ·
[Balanced native control](cycle11-evidence/placement-ar1) ·
[Dense-only trial](cycle11-evidence/dense-only).

Cycle 11 uses ten backbone layers per GPU and places draft layers on
GPUs 0–2. GPU 3 owns the backbone LM head, DSpark's seed projection,
and DFly2 correction. DSpark has a second native LM-head allocation
on GPU 2 for its local draft projection. The transfer probe measured
26.20–26.27 GB/s H2D and 26.11–26.27 GB/s on all 12 directed peer
paths. The balanced native control held 12,423 backbone experts
in VRAM, versus 12,290 on the reseated Cycle 10 control.
[PCIe probe](cycle11-evidence/base-probe.log) ·
[Placement logs](cycle11-evidence/placement-ar1/serve.log).

The dense FP16 cuBLASLt trial reached 587.72, 561.94, and 478.13
tok/s at 4K, 16K, and 32K. It returned 47 in every cold and restored
retrieval. The proposed model default then failed the 4K serial-versus-
pipeline logit gate with a max absolute difference of 0.106730938.
The production default uses native BF16. `DS_EXACT_FP32_PREFILL=1`
selects the exact path when testing FP16 options.
[Dense default parity failure](cycle11-evidence/parity-model.log) ·
[Archived dense default prototype](cycle11-evidence/dense-default-experiment.patch).

The default stage size stays at 1,024 rows. At 4,096-row capacity the
adaptive layout held 11,145 resident experts, 1,277 fewer than the
matched native repeat. It reached 426.56 and 393.32 tok/s at 16K and
32K. It remains available through `DS_GGUF_PREFILL_STAGE_ROWS=adaptive`.
[Adaptive native](cycle11-evidence/native-adaptive/serve.log).

The native routed kernel stays selected. On GPU 1, with all test weights
resident at 1,024 rows, native BF16 took 16.671 ms and the best fused
FP16 variant took 43.831 ms. At 64 routes per expert, native BF16 took
69.826 ms and FP16 cuBLASLt took 169.110 ms. The adaptive fused FP16
trial also returned 5 on the cold 16K retrieval with DMA disabled.
The trial stopped at that gate. The earlier fixed-size fused trial
returned 47 at all four lengths and generated 112 tokens coherently
at 16K. Its throughput was lower than the native control. [First fused trial](cycle11-evidence/half-ar1) ·
[Adaptive fused failure](cycle11-evidence/reuse-adaptive/retrieval-16384-cold.json) ·
[Archived kernel and test patch](cycle11-evidence/fused-fp16-experiment.patch).

Prefill uses mapped host weights for cold experts. The double-buffered
DMA trial failed the 4K logit gate with a max absolute difference of
17.544345856. A live DMA timing comparison was not measured after the
failed gate. [DMA parity](cycle11-evidence/parity-dma.log).

All live tests used loopback Responses SSE, seed 42, and the
DeepSeek-V4.1-Flash-1017 GGUF identified in each receipt. Tests used
greedy generation unless labeled T=0.7, p=0.9. Engine tok/s counts
prefill rows divided by prefill stage time. TTFT measures the first
text delta. Save and restore timings come from scheduler traces.
The clean serving repeat disables scheduler tracing. Every cycle ran
through the 300-second runner. [Hypothesis and decisions](cycle11-evidence/hypothesis.md) ·
[Checkpoint files](cycle11-evidence/checkpoint-files.txt) ·
[Binary hashes](cycle11-evidence/binary.sha256) ·
[Source hashes](cycle11-evidence/final-source.sha256) ·
[Metrics JSON](cycle11-evidence/metrics.json).

## Cold and restored retrieval

| Mode | Input tokens | Engine tok/s | Cold TTFT ms | Restored TTFT ms | Save ms | Restore ms | Cached tokens | Cold / restored |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Balanced native control | 1,317 | 276.53 | 4,901.09 | 45.97 | 92.71 | 14.15 | 1,316 | 47 / 47 |
| Balanced native control | 4,096 | 491.04 | 8,472.57 | 48.50 | 97.90 | 15.40 | 4,095 | 47 / 47 |
| Balanced native control | 16,384 | 475.33 | 34,664.30 | 68.05 | 134.04 | 18.22 | 16,383 | 47 / 47 |
| Balanced native repeat | 1,317 | 273.15 | 4,947.94 | 51.65 | 94.61 | 14.00 | 1,316 | 47 / 47 |
| Balanced native repeat | 4,096 | 486.97 | 8,551.77 | 51.64 | 106.95 | 14.96 | 4,095 | 47 / 47 |
| Balanced native repeat | 16,384 | 471.11 | 34,956.20 | 75.89 | 127.85 | 20.06 | 16,383 | 47 / 47 |
| Balanced native repeat | 32,768 | 420.56 | 78,134.73 | 86.39 | 141.32 | 21.78 | 32,767 | 47 / 47 |
| Final native, traces disabled | 1,317 | — | 8,716.00 | 49.98 | — | — | 1,316 | 47 / 47 |
| Final native, traces disabled | 4,096 | — | 8,648.68 | 48.83 | — | — | 4,095 | 47 / 47 |
| Final native, traces disabled | 16,384 | — | 35,495.24 | 74.55 | — | — | 16,383 | 47 / 47 |
| Final native, traces disabled | 32,768 | — | 78,788.39 | 95.62 | — | — | 32,767 | 47 / 47 |
| Fixed 2,048 | 4,096 | 341.89 | 12,227.28 | 64.70 | 183.81 | 30.75 | 4,095 | 47 / 47 |
| Fixed 2,048 | 16,384 | 470.58 | 35,110.37 | 91.02 | 237.34 | 36.55 | 16,383 | 47 / 47 |
| Fixed 2,048 | 32,768 | 421.78 | 78,006.66 | 102.14 | 235.01 | 33.48 | 32,767 | 47 / 47 |
| Adaptive native | 1,317 | 255.35 | 5,584.67 | 88.62 | 396.04 | 54.96 | 1,316 | 47 / 47 |
| Adaptive native | 4,096 | 436.02 | 9,810.12 | 93.83 | 378.87 | 56.29 | 4,095 | 47 / 47 |
| Adaptive native | 16,384 | 426.56 | 38,988.06 | 113.96 | 520.92 | 63.53 | 16,383 | 47 / 47 |
| Adaptive native | 32,768 | 393.32 | 83,916.70 | 138.77 | 542.16 | 60.92 | 32,767 | 47 / 47 |
| Dense FP16 | 1,317 | 315.05 | 4,308.66 | 48.86 | 96.63 | 15.31 | 1,316 | 47 / 47 |
| Dense FP16 | 4,096 | 587.72 | 7,103.90 | 53.63 | 100.07 | 15.32 | 4,095 | 47 / 47 |
| Dense FP16 | 16,384 | 561.94 | 29,329.99 | 72.75 | 118.95 | 20.01 | 16,383 | 47 / 47 |
| Dense FP16 | 32,768 | 478.13 | 68,767.45 | 99.67 | 157.45 | 21.53 | 32,767 | 47 / 47 |
| Fused FP16 first trial | 1,317 | 204.58 | 6,578.01 | 48.91 | 99.16 | 15.48 | 1,316 | 47 / 47 |
| Fused FP16 first trial | 4,096 | 426.95 | 9,728.02 | 49.69 | 100.15 | 15.38 | 4,095 | 47 / 47 |
| Fused FP16 first trial | 16,384 | 398.20 | 41,312.28 | 73.26 | 115.39 | 20.11 | 16,383 | 47 / 47 |
| Fused FP16 first trial | 32,768 | 339.58 | 96,710.52 | 100.71 | 147.72 | 21.17 | 32,767 | 47 / 47 |
| Adaptive fused FP16 | 1,317 | 143.98 | 9,590.31 | 100.01 | 411.84 | 63.18 | 1,316 | 47 / 47 |
| Adaptive fused FP16 | 4,096 | 256.37 | 16,377.72 | 96.91 | 363.33 | 59.11 | 4,095 | 47 / 47 |
| Adaptive fused FP16 | 16,384 | 257.19 | 64,204.17 | — | 443.70 | — | — | 5 / — |
| Maya-S AR=1 | 4,096 | 199.52 | 20,723.39 | 77.45 | 112.86 | 17.30 | 4,095 | 47 / 47 |

## Dense projection probe in µs, native BF16 / FP16 cuBLASLt

| GGUF format | M=64 | M=256 | M=1,024 | M=4,096 |
| --- | --- | --- | --- | --- |
| IQ1_S | 111.65 / 145.02 | 173.85 / 165.78 | 519.54 / 350.50 | 1938.36 / 1116.01 |
| IQ1_M | 135.05 / 169.77 | 210.34 / 190.69 | 631.23 / 389.17 | 2395.20 / 1121.76 |
| IQ2_XXS | 162.01 / 172.90 | 255.73 / 190.72 | 812.82 / 380.79 | 3265.94 / 1165.41 |
| Q4_K | 157.05 / 129.88 | 262.85 / 186.26 | 813.33 / 365.92 | 3446.25 / 1096.81 |
| Q5_K | 193.22 / 129.00 | 276.02 / 179.76 | 1088.76 / 370.44 | 4358.78 / 1140.81 |
| Q6_K | 247.55 / 111.41 | 265.92 / 167.58 | 1036.55 / 364.80 | 4142.58 / 1147.31 |
| Q8_0 | 152.12 / 132.29 | 242.90 / 186.13 | 869.35 / 365.78 | 4040.65 / 1090.95 |

## Resident routed MoE probe in ms per layer

| GPU | Rows | Rows per expert | Native BF16 | Fused FP16 | Fused FP16 with activation reuse | FP16 expert cuBLASLt |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 1,024 | 16 | 16.326 | 46.965 | 45.912 | 166.000 |
| 0 | 2,048 | 32 | 36.222 | 50.394 | 49.690 | 166.513 |
| 0 | 4,096 | 64 | 78.560 | 95.624 | 93.382 | 170.612 |
| 1 | 1,024 | 16 | 16.671 | 44.866 | 43.831 | 164.126 |
| 1 | 2,048 | 32 | 34.718 | 48.479 | 47.558 | 164.739 |
| 1 | 4,096 | 64 | 69.826 | 91.744 | 89.754 | 169.110 |

## Live 1,024-row MoE profile in ms per layer

The tensor phase includes resident and mapped experts when DMA is disabled.

| Mode | GPU | Layers | Route plan | Sparse | Tensor phase | DMA phase |
| --- | --- | --- | --- | --- | --- | --- |
| Balanced native repeat | 0 | 10 | 0.293 | 6.684 | 60.987 | 0.002 |
| Balanced native repeat | 1 | 10 | 0.288 | 7.751 | 51.536 | 0.002 |
| Balanced native repeat | 2 | 10 | 0.287 | 9.374 | 55.467 | 0.002 |
| Balanced native repeat | 3 | 10 | 0.257 | 9.162 | 51.089 | 0.002 |
| Adaptive native | 0 | 10 | 0.327 | 8.335 | 70.572 | 0.002 |
| Adaptive native | 1 | 10 | 0.286 | 9.240 | 59.866 | 0.001 |
| Adaptive native | 2 | 10 | 0.293 | 11.720 | 62.412 | 0.002 |
| Adaptive native | 3 | 10 | 0.267 | 11.010 | 64.859 | 0.002 |
| Dense FP16 | 0 | 10 | 0.273 | 6.945 | 60.616 | 0.002 |
| Dense FP16 | 1 | 10 | 0.332 | 8.071 | 51.194 | 0.002 |
| Dense FP16 | 2 | 10 | 0.287 | 9.096 | 54.757 | 0.002 |
| Dense FP16 | 3 | 10 | 0.287 | 9.962 | 49.517 | 0.002 |
| Adaptive fused FP16 | 0 | 10 | 0.055 | 6.835 | 169.790 | 0.001 |
| Adaptive fused FP16 | 1 | 10 | 0.049 | 7.899 | 132.262 | 0.002 |
| Adaptive fused FP16 | 2 | 10 | 0.054 | 9.818 | 153.817 | 0.002 |
| Adaptive fused FP16 | 3 | 10 | 0.051 | 9.568 | 149.260 | 0.001 |

## C=1 decode through Responses SSE

| Mode | Fixture | Tokens | Decode tok/s | SSE ITL p50 ms | TTFT ms |
| --- | --- | --- | --- | --- | --- |
| AR=1 | Fibonacci 96 | 96 | 36.21 | 27.37 | 348.00 |
| AR=1 | Fibonacci 208 | 208 | 33.83 | 28.93 | 352.84 |
| AR=1 | Counting 64 | 64 | 35.38 | 27.77 | 316.62 |
| AR=1 | Stochastic counting 64 | 64 | 35.69 | 27.95 | 315.61 |
| DSpark K=4 | Fibonacci 96 | 96 | 40.46 | 0.03 | 407.60 |
| DSpark K=4 | Fibonacci 208 | 208 | 33.20 | 0.03 | 413.39 |
| DSpark K=4 | Counting 64 | 64 | 27.49 | 0.13 | 370.33 |
| DSpark K=4 | Stochastic counting 64 | 64 | 39.67 | 0.12 | 365.41 |
| DSpark K=5 | Fibonacci 96 | 96 | 42.01 | 0.02 | 11,316.93 |
| DSpark K=5 | Fibonacci 208 | 208 | 34.69 | 0.03 | 412.93 |
| DSpark K=5 | Counting 64 | 64 | 29.07 | 0.03 | 362.21 |
| DFly2 B=6 | Fibonacci 96 | 96 | 38.53 | 0.03 | 751.57 |
| DFly2 B=6 | Fibonacci 208 | 208 | 30.32 | 0.03 | 406.19 |
| DFly2 B=6 | Counting 64 | 64 | 30.91 | 0.03 | 359.52 |
| DFly2 B=6 | Stochastic counting 64 | 64 | 41.99 | 0.02 | 355.53 |
| Final AR=1, traces disabled | Fibonacci 96 | 96 | 35.56 | 27.94 | 352.08 |
| Final AR=1, traces disabled | Fibonacci 208 | 208 | 33.41 | 29.26 | 356.17 |
| Final AR=1, traces disabled | Counting 64 | 64 | 34.64 | 28.62 | 320.13 |
| Final DSpark K=4, traces disabled | Fibonacci 96 | 96 | 40.25 | 0.03 | 416.18 |
| Final DSpark K=4, traces disabled | Fibonacci 208 | 208 | 34.15 | 0.04 | 419.65 |
| Final DSpark K=4, traces disabled | Counting 64 | 64 | 30.33 | 0.03 | 368.28 |
| Final DSpark K=4, traces disabled | Stochastic counting 64 | 64 | 44.62 | 0.02 | 363.82 |
| Final AR=1 follow-up | Stochastic counting 64 | 64 | 36.18 | 27.50 | 442.73 |

## Loaded memory headroom

Each GPU column reports used and free MiB. Host available RAM includes reclaimable cache.

| Mode | GPU 0 | GPU 1 | GPU 2 | GPU 3 | Host available GiB |
| --- | --- | --- | --- | --- | --- |
| AR=1 | 23,658 / 520 | 23,662 / 516 | 23,662 / 516 | 23,656 / 522 | 63.80 |
| DSpark K=4 | 23,670 / 508 | 23,670 / 508 | 23,670 / 508 | 23,662 / 516 | 57.71 |
| DSpark K=5 | 23,664 / 514 | 23,662 / 516 | 23,660 / 518 | 23,660 / 518 | 59.52 |
| DFly2 | 23,658 / 520 | 23,658 / 520 | 23,658 / 520 | 23,660 / 518 | 59.55 |
| Adaptive native | 23,656 / 522 | 23,650 / 528 | 23,654 / 524 | 23,658 / 520 | 51.01 |
| Maya-S | 23,662 / 516 | 23,662 / 516 | 23,668 / 510 | 23,656 / 522 | 30.04 |

## Concurrent decode

Each stream generated 64 tokens. Steady ticks include only periods with every stream ready to decode and no prefill queued.

| Mode | C | Aggregate tok/s | Steady tok/s | Tick p50 ms | Per-stream tok/s / TTFT ms |
| --- | --- | --- | --- | --- | --- |
| AR=1 | 4 | 78.89 | 117.93 | 8.24 | 20.6 / 316.4<br>29.3 / 1,358.7<br>25.5 / 1,004.9<br>22.7 / 656.1 |
| AR=1 | 8 | 79.56 | 134.05 | 14.64 | 14.1 / 2,103.5<br>11.7 / 997.3<br>15.3 / 2,501.4<br>10.7 / 311.5<br>13.1 / 1,710.8<br>16.8 / 2,900.1<br>12.3 / 1,348.9<br>11.2 / 650.0 |
| DSpark K=4 | 4 | 62.21 | 91.16 | 10.64 | 20.1 / 1,236.2<br>16.2 / 365.9<br>22.7 / 1,646.5<br>18.1 / 842.1 |
| DSpark K=4 | 8 | 66.25 | 109.60 | 18.04 | 13.7 / 3,382.2<br>11.7 / 2,480.6<br>12.6 / 2,930.1<br>10.3 / 1,625.9<br>10.9 / 2,038.8<br>8.9 / 355.9<br>9.4 / 818.1<br>9.8 / 1,220.6 |
| AR=1, traces disabled | 4 | 78.35 | — | — | 25.5 / 1,026.7<br>29.3 / 1,386.8<br>22.6 / 665.3<br>20.5 / 317.8 |
| AR=1, traces disabled | 8 | 79.57 | — | — | 12.3 / 1,354.7<br>16.9 / 2,911.8<br>13.1 / 1,717.5<br>11.7 / 1,001.0<br>15.4 / 2,513.3<br>11.2 / 652.1<br>14.1 / 2,114.3<br>10.7 / 315.3 |
| DSpark K=4, traces disabled | 4 | 62.02 | — | — | 20.0 / 1,243.5<br>22.7 / 1,655.6<br>18.0 / 838.9<br>16.1 / 364.7 |
| DSpark K=4, traces disabled | 8 | 65.12 | — | — | 9.2 / 835.2<br>10.7 / 2,070.8<br>13.5 / 3,451.3<br>10.1 / 1,651.5<br>11.5 / 2,522.9<br>8.8 / 362.2<br>9.6 / 1,236.7<br>12.4 / 2,989.0 |

## Numerical and formal checks

- Dense FP16 model default trial had a maximum 4K logit difference of **0.106730938**. The 0.001 gate failed. [Log](cycle11-evidence/parity-model.log).
- Native BF16, exact override had a maximum 4K logit difference of **0.000000000**. The 0.001 gate passed. [Log](cycle11-evidence/parity-exact.log).
- Archived fused FP16 trial at 4K had a maximum 4K logit difference of **13.387892723**. The 0.001 gate failed. [Log](cycle11-evidence/parity-half.log).
- Native BF16 with cold-expert DMA had a maximum 4K logit difference of **17.544345856**. The 0.001 gate failed. [Log](cycle11-evidence/parity-dma.log).
- Real-weight FP32 projection parity passed across seven formats and 11 batch sizes. The maximum relative RMS error was **3.43e-07**. [Projection parity](cycle11-evidence/real-projection-parity.log).
- **158** workspace tests passed with **7** ignored. All **19** CUDA unit tests passed. The separate dense and fused tests recovered the native result for a BF16 input of 131,072. [Workspace](cycle11-evidence/workspace.log) · [CUDA](cycle11-evidence/cuda-tests.log) · [Dense overflow](cycle11-evidence/dense-overflow.log) · [Fused overflow](cycle11-evidence/half-overflow.log).
- All **17** formal configurations and **20** broken mutations passed. The compiler reported zero spill loads and stores for both audited CUDA files. [Formal checks](cycle11-evidence/formal.log) · [Compiler audit](cycle11-evidence/final-ptxas-audit.txt).
- The archived fused kernel used 71–116 registers per thread for gate/up and 43–56 for down. Shared memory was 25,728 and 15,648 bytes per block. [Prototype compiler audit](cycle11-evidence/reuse-ptxas-audit.txt).
- The final Rust static scan reported zero errors and no findings on changed lines. [Static scan](cycle11-evidence/aislop-restored.json).
- The workspace formatting check reports existing differences on the baseline. [Baseline formatting report](cycle11-evidence/fmt-before.log).

## Serving and capacity

The Mix-128G runtime reserved **25.00 GiB of native BF16 KV** for eight slots of 1,048,576 tokens, for 8,388,608 reserved tokens. Prefix pages hold 16 tokens and can share exact matches. The longest exercised prompt was 32,768 tokens. Full-context retrieval at 512K and 1M, 131K prefill, and hardware stall counters were **not measured**.

The final native AR=1 cancellation fixture disconnected after one text delta. The survivor and replacement each reached 48 generated tokens. [Cancellation](cycle11-evidence/shipping-ar1/live-cancellation.json).

The native AR=1 cancellation fixture disconnected after one text delta. The survivor and replacement each reached 48 generated tokens. [Cancellation](cycle11-evidence/native-default/live-cancellation.json).

The DSpark K=4 cancellation fixture disconnected after one text delta. The survivor and replacement each reached 48 generated tokens. [Cancellation](cycle11-evidence/dspark-k4/live-cancellation.json).

The final native 16K prompt generated 112 tokens starting with 47. [Generation receipt](cycle11-evidence/shipping-ar1-follow-up/generation-cold.json).

The first fused FP16 trial 16K prompt generated 112 tokens starting with 47. [Generation receipt](cycle11-evidence/half-ar1/generation-cold.json).

The one-slot non-abliterated Maya-S sanity check returned 47 cold and 47 restored at 4K. Cold TTFT was 20.72 s. The concise Fibonacci request decoded at 11.53 tok/s. [Maya-S receipt](cycle11-evidence/maya-s).

The final native server exited with status zero after all four retrieval sizes and the cancellation and C=1 checks. The run was stopped before its deadline during the 16K generation request. The remaining quality and concurrency checks used a shorter cycle. [Shutdown](cycle11-evidence/shipping-ar1/shutdown.json).

The first fused trial did not capture a shutdown receipt after its fixture outputs. The next passive inventory showed all four GPUs idle. The other completed serving receipts include the server exit status.

The final passive inventory found 1, 1, 17, 1 MiB used on GPUs 0–3 and zero compute applications. The checkpoint link resolves to Mix-128G. [GPU inventory](cycle11-evidence/gpu-final.csv) · [Checkpoint link](cycle11-evidence/model-final.txt).
