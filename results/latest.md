# deepseek-scratch Test & Benchmark Cycle Results

- **Mode**: `Probe` | **Elapsed**: `9.57s` / `120s` cap (timed_out=`false`)
- **GB300 HBM3e**: `246.37 GiB` free / `249.50 GiB` total

## SM103 Kernel Microbenchmarks

| Kernel | Tier | Avg Latency (us) | Effective BW (GB/s) |
|--------|------|-----------------:|--------------------:|
| `mxfp4_expert_w1 (1x2304x5120)` | HBM3e | 5.1 | 1223.5 |
| `mxfp4_expert_w1 (1x2304x5120)` | Grace-C2C-UVA | 22.8 | 275.3 |
| `fp8_block32_wq_b (1x32768x1280)` | HBM3e | 9.4 | 4514.6 |
| `sparse_mla_attn (B=1, H=64, D=512, topk=640)` | HBM3e | 43.0 | - |

## Real DeepSeek-V4.1-Flash-1017 Layer-0 GPU Probe (40-Layer Projection)

| Batch | Layer-0 (ms) | Projected 40L (ms) | Proj TPS/stream | Proj Agg TPS |
|------:|-------------:|-------------------:|----------------:|-------------:|
| 1 | 0.107 | 4.28 | 233.7 | 233.7 |
| 4 | 0.171 | 6.85 | 146.0 | 584.1 |
| 6 | 0.206 | 8.23 | 121.5 | 728.8 |
| 8 | 0.257 | 10.29 | 97.2 | 777.7 |
| 16 | 0.388 | 15.51 | 64.5 | 1031.4 |

