# Retired GGUF inference experiments

Measurements used the Mix-128G checkpoint on four RTX 3090s. Each entry
identifies the last revision with the runtime selector. The local experiment
directory names refer to the original benchmark runs on Gargantua (then named
server60).

| Experiment and hypothesis | Measured result and decision | Recovery revision |
| --- | --- | --- |
| Dense FP16 cuBLASLt prefill (`DS_FP16_PREFILL`). Staging the inputs and weights in FP16 could reduce projection time. | Cycle 12 measured 1.36–2.94× faster isolated projections on GPU 0. At 4K the maximum difference from native logits was 3.0141 with 13.05% relative RMS error, even after the pipeline handoff was corrected. Retain the native BF16/FP32 implementation. | `6287935` |
| FP16 routed experts (`DS_EXACT_FP16_PREFILL`, `DS_FP16_EXPERT_PREFILL`). A fused tile could use FP16 when every operand was representable. A separate cuBLASLt path could amortize weight conversion for busy experts. | In cycle 11, native BF16 took 16.671 ms versus 43.831 ms for the best fused variant on GPU 1 at 1,024 rows. At 64 routes per expert, native took 69.826 ms versus 169.110 ms with FP16 cuBLASLt. Remove both trials and their `DS_EXACT_FP32_PREFILL` fallback switch. The production exact-reference mode still selects the reference arithmetic. | `6287935` |
| Selective q8_1 activations. Quantizing individual projection groups or only prefill might preserve more of the native logits. | Cycle 13 measured prefill EAR@10 of 0.972768 with all three groups, 0.974202 with native attention, and 0.973113 with native routed experts. The prefill-only decode audit scored 0.972646 versus 0.970966 with full q8_1 over 640 positions. Keep full q8_1 as an explicit precision experiment. The teacher-forced benchmark still isolates the phases. Retire `DS_GGUF_Q8_PREFILL`, `DS_GGUF_Q8_DECODE`, `DS_GGUF_Q8_ATTENTION`, `DS_GGUF_Q8_SHARED`, and `DS_GGUF_Q8_ROUTED`. | `6287935` |
| Single-row Q5_K reordered decode and BF16 prefill on short prompts. Reordering subblock sums and lowering the BF16 cutoff to 64 rows could reduce projection time. | In cycle 18, each trial independently exhausted the 2,048-token Ruby Game of Life budget without producing a code block. The production policy returned 44 lines of executable Ruby in 2,014 tokens. Retire `DS_GGUF_REORDERED_DECODE`, `DS_GGUF_BF16_DENSE`, and `DS_GGUF_BF16_EXPERT_MIN_ROUTES`. Keep the original single-row accumulation order and the 256-row BF16 cutoff. | `6287935` |

The original measurements are in `results/cycle11-evidence/cycle11.md`,
`results/cycle12.md`, the `ear-*.log` files under `results/cycle13-evidence`,
and `results/cycle19-evidence/cycle18.md`. Those local files were never
committed and are no longer in the rig checkout.

## Fixed kernel choices

The following overrides are recoverable in `6287935`. Their shipping choices
now follow the checkpoint, row count, and precision mode directly.

- IQ3 parallel down projection and staging a missing expert both remain active
  on their qualified Maya-S shapes. This retires `DS_GGUF_IQ3_PARALLEL_DOWN`
  and `DS_GGUF_IQ3_STAGE_EXPERTS`. The single-miss trial improved warm coding
  from 21.62 to 22.77 tok/s. The exact reference selects the original kernels.
  [Maya-S comparison](../../results/cycle47-mayas-single-miss.json)
- The exact warp sum, staged small-batch K projection, full-row grouped
  staging, and packed single-row GEMV retain their former default shape checks.
  This retires `DS_GGUF_EXACT_WARP_K_GEMV`, `DS_GGUF_SMALL_BATCH_K_MMA`,
  `DS_SMALL_BATCH_MMA`, `DS_GGUF_M1_GROUPED_FULL_STAGE`, and `DS_GGUF_M1_PACKED`.
- Five- and six-row expert verification, fused DSpark gate/up, and Engram
  prefetch during drafting retain their production choices. This retires
  `DS_GGUF_VERIFY_SIX_ROWS`, `DS_GGUF_DSPARK_FUSED_GATE_UP`, and
  `DS_PREFETCH_DSPARK_ENGRAM`.
- Eight-warp prefill remains limited to the Q5_K and selected Q4_K shapes.
  In cycle 17, eight warps reduced Q5_K shared gate/up from 2.437 to 1.880 ms.
  General Q4_K slowed from 1.532 to 1.615 ms and keeps four warps. The
  32-route MoE tile retains its original row-count and format checks. This
  retires `DS_GGUF_DENSE_EIGHT_WARPS` and `DS_GGUF_MOE_32_ROUTES`.

## Remaining controls

| Controls | Why they remain |
| --- | --- |
| `DS_DRAFTER`, `DS_DISABLE_DSPARK` | Choose the installed drafter or plain decode. The second name supports existing deployments and the greedy pipeline parity fixture. |
| `DS_DSPARK_GREEDY_K`, `DS_DSPARK_PROMPT_LOOKUP`, `DS_GGUF_PAIR_VERIFY`, `DS_GGUF_PIPELINE_VERIFY` | Set proposal length, isolate verified prompt lookup on edits, and compare paired or pipelined verification against the scalar target. |
| `DS_GGUF_EXACT_REF`, `DS_GGUF_Q8_ACT` | Capture the numerical reference or explicitly opt into the supported activation-precision experiment. |
| `DS_GGUF_REORDERED_VERIFY`, `DS_GGUF_REORDERED_GROUPED_VERIFY`, `DS_GGUF_REORDERED_MOE_VERIFY` | Isolate changed reduction order in dense projections, grouped projections and routed experts against the same target. The compiled six-row expert specialization also supplies the TensorLean numerical replay. |
| `DS_PROFILE_STEP`, `DS_PROFILE_PREFILL`, `DS_PROFILE_ENGRAM` | Record GPU timings and expert residency during decode, verification or prefill. `DS_PROFILE_PREFILL=all` times every segment and layer of every non-warmup prefill (`DS_PROFILE_PART` lines). `DS_PROFILE_ENGRAM=1` prints per-segment Engram gather time and page faults. |
| `DS_GGUF_PREFILL_PARITY_FIXTURE`, `DS_GGUF_PREFILL_PARITY_LOGITS` | Provide the installed input and optional logits destination for the real-weight serial/pipelined prefill test. |
| `DS_GGUF_PIPELINE_PREFILL`, `DS_GGUF_PREFILL_CHUNKS`, `DS_GGUF_PREFILL_STAGE_ROWS`, `DS_GGUF_PREFILL_WAVE_CHUNKS` | Reproduce the serial control and change the size and ordering of prefill work when measuring interactive latency or validating buffer reuse. |
| `DS_GGUF_PREFILL_COLD_BANKS`, `DS_GGUF_PREFILL_DMA`, `DS_GGUF_EXPERT_GPU_STAGE` | Compare mapped expert reads, host-staged transfers and device-side copies. The cold-slab conformance tests cover one and two banks. |
| `DS_GGUF_GLOBAL_KNAPSACK`, `DS_DSPARK_EXPERT_WEIGHT`, `DS_GGUF_LIVE_EXPERTS` | Control initial placement of target and draft weights and isolate live expert rotation from static placement when measuring checkpoint residency. |
| `DS_GGUF_DEVICE_INDEX_KEYS`, `DS_GGUF_PREFILL_INDEX_KEYS_DEVICE`, `DS_GGUF_PREFILL_KV_DEVICE` | Run with host or device storage for the decode index or prefill mirrors. These choices change per-GPU headroom available for weights and KV. |
| `DS_GGUF_GATHER_VALUES`, `DS_GGUF_PEER_ROWS`, `DS_GGUF_SHARD_HEAD` | Measure selected-value transfers, peer attention rows and sharded vocabulary projection independently across the PCIe links. |
| `DS_GGUF_CHUNK_ENGRAM`, `DS_GGUF_ENGRAM_DEVICE_INPUT` | Isolate publication of chunk readiness and device-side Engram inputs when profiling overlap or replaying prefill handoffs. |
| `DS_GGUF_PREFILL_MMA`, `DS_GGUF_MOE_MMA`, `DS_MLA_PREFILL_SHARE_ALL_HEADS` | Select dense or expert matrix instructions and the shared-head attention prefill kernel independently in cold-prefill profiles. |
| `DS_HOST`, `DS_BASE_URL`, `DS_PI_BIN` | Connect the Pi client to its local bridge, select a server, or locate the Pi executable. |

The standalone CLI tests also use `DS_TEST_PI_*` in their fake Pi process
and verify that the obsolete `DS_MODEL_DIR` cannot override checkpoint selection.
