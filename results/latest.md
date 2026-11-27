# deepseek-scratch Test & Benchmark Cycle Results

- **Mode**: `Probe` | **Elapsed**: `2.12s` / `250s` cap (timed_out=`false`)
- **GB300 HBM3e**: `4.96 GiB` free / `249.50 GiB` total

## SM103 Kernel Microbenchmarks

| Kernel | Tier | Avg Latency (us) | Effective BW (GB/s) |
|--------|------|-----------------:|--------------------:|
| `mxfp4_expert_w1 (1x2304x5120)` | HBM3e | 14.0 | 448.9 |
| `mxfp4_expert_w1 (1x2304x5120)` | Grace-C2C-UVA | 28.5 | 220.4 |
| `fp8_block32_wq_b (1x32768x1280)` | HBM3e | 38.9 | 1079.9 |
| `sparse_mla_attn (B=1, H=64, D=512, topk=640)` | HBM3e | 502.6 | - |

## Real DeepSeek-V4.1-Flash-1017 Layer-0 GPU Probe (40-Layer Projection)

| Batch | Layer-0 (ms) | Projected 40L (ms) | Proj TPS/stream | Proj Agg TPS |
|------:|-------------:|-------------------:|----------------:|-------------:|
| 1 | 1.561 | 62.42 | 16.0 | 16.0 |
| 4 | 2.706 | 108.24 | 9.2 | 37.0 |
| 8 | 4.256 | 170.24 | 5.9 | 47.0 |

## OpenAI Responses API (`/v1/responses`) Agentic Coding Workload

| Concurrency | OK | Output Toks | Cached Prompt Toks | Mean TTFT (ms) | P95 TTFT (ms) | Per-Stream TPS | Aggregate TPS | Tools | Reasoning |
|------------:|---:|------------:|-------------------:|---------------:|--------------:|---------------:|--------------:|------:|----------:|
| C=1 | 1/1 | 64 | 0 | 4.1 | 4.1 | 619.1 | 618.9 | 0 | 1 |
| C=4 | 4/4 | 144 | 7216 | 17.4 | 9.0 | 356.0 | 1023.5 | 2 | 4 |
| C=8 | 8/8 | 288 | 14912 | 19.0 | 43.8 | 246.6 | 1447.0 | 4 | 8 |
| C=16 | 16/16 | 576 | 29824 | 22.9 | 45.8 | 153.9 | 1820.9 | 8 | 16 |
| C=24 | 24/24 | 864 | 44864 | 29.6 | 47.4 | 110.7 | 1982.7 | 12 | 24 |

