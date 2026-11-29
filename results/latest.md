# deepseek-scratch Test & Benchmark Cycle Results

- **Mode**: `Gb300` (`engine_mode=gb300_full`, `is_real_model=true`) | **Elapsed**: `108.00s` (bench `52.47s`) / `300s` cap (timed_out=`false`, exit=`0`)
- **GB300 HBM3e**: `248.81 GiB` free / `249.50 GiB` total (cudaMemGetInfo (GB300 ATS))
- **Revision**: `fc2ecd9` (dirty=`true`, model_snapshot=`1bae0e1088993b9b82de08f59de5be5a34e42170`)
- **Stages**: build=`pass`, unit_tests=`pass`, cuda_kernels=`pass`, benchmark=`pass`
- **Live Services**: `vllm-current.service=inactive` (modified=`false`)

- **Output Coherence Check (Python AST + Exec)**: `PASS` (lines=8, reasoning=true, stdout=`55`)
- **Longform Output Check (Ruby 100x100 Game of Life, 2 steps verified)**: `PASS` (lines=37, output_tokens=Some(1201), reasoning=true, alive=Some([4993, 2824, 2584]), err=None)

## Validation, Precision, Context & KV Capacity

- **Native Precision**: `NOT VALIDATED` — Numerical parity against reference model not validated in this cycle.
- **Full Context**: `NOT VALIDATED` (checkpoint native_context_length=`1048576`, tested=`[]`)
- **Output Quality**: `NOT VALIDATED` — Short smoke/coherence check does not validate full output quality, long-context retrieval, or multi-turn tool use.
- **KV Capacity**: `BUDGETED (demand-paged ATS Grace-C2C UVA; full-1M runtime NOT YET VALIDATED)` — Supported context=1048576 tokens/req across 16 slots (16777216 total tokens) in native BF16 ATS Grace UVA (3.12 GiB/1M-req, 0 HBM); full-1M execution not yet validated in this cycle.
- **Kernel Profiling**: `NOT MEASURED` — SM103 compiler register/spill reports and hardware stall counters not collected in this cycle.

## SM103 Kernel Microbenchmarks

| Kernel | Tier | Avg Latency (us) | Effective BW (GB/s) |
|--------|------|-----------------:|--------------------:|
| `mxfp4_expert_w1 (1x2304x5120)` | HBM3e | 5.5 | 1150.2 |
| `mxfp4_expert_w1 (1x2304x5120)` | Grace-C2C-UVA | 21.8 | 288.1 |
| `fp8_block32_wq_b (1x32768x1280)` | HBM3e | 9.0 | 4706.8 |
| `sparse_mla_attn (B=1, H=64, D=512, topk=640)` | HBM3e | 8.1 | not measured |

## OpenAI Responses API (`/v1/responses`) Agentic Coding Workload

| Concurrency | OK | Output Toks | Cached Toks | Mean TTFT (ms) | P95 TTFT (ms) | Mean ITL (ms) | Mean Decode TPS | Agg Decode TPS | Per-Stream E2E TPS | Agg E2E TPS | Tools | Reasoning |
|------------:|---:|------------:|------------:|---------------:|--------------:|--------------:|----------------:|---------------:|-------------------:|------------:|------:|----------:|
| C=1 | 1/1 | 64 | 0 | 1839.1 | 1839.1 | 2.35 | 425.6 | 425.6 | 32.2 | 32.2 | 0 | 1 |
| C=4 | 4/4 | 256 | 5495 | 1749.2 | 2393.2 | 6.40 | 158.4 | 92.1 | 56.6 | 91.2 | 0 | 4 |
| C=8 | 8/8 | 512 | 14962 | 247.8 | 436.4 | 11.21 | 89.8 | 528.0 | 67.5 | 496.3 | 0 | 8 |
| C=16 | 16/16 | 1024 | 29939 | 471.1 | 1175.2 | 16.72 | 61.8 | 572.1 | 42.7 | 565.7 | 0 | 16 |

