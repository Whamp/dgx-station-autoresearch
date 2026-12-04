# Cycle 21 · Four RTX 3090s, Mix-128G

Four simultaneous requests with drafting disabled delivered **87.73 aggregate output tokens/s**, against **70.71** on Project Maya. The preceding engine already delivered 88.16 on that workload. This cycle improved single-stream DSpark from **48.05 to 52.43 tokens/s** on short code and from **24.11 to 32.51** on reasoning plus code. Maya still leads both single-stream comparisons.

## Matched serving results

C=1 measures decode after the first output delta. C=2 and C=4 measure total output tokens divided by elapsed wall time for the entire group, including prefill and queueing. The candidate DSpark figures are medians across three independent server starts. Each short-code result is itself the median of three 96-token generations. Other engine and Maya rows come from one sweep per setting.

| Engine and draft mode | C=1 short code | C=1 reasoning plus code | C=2 counting | C=4 counting |
| --- | ---: | ---: | ---: | ---: |
| Previous engine, plain | 42.79 | 43.13 | 61.30 | 88.16 |
| Cycle 21, plain | 42.65 | 42.73 | 60.62 | **87.73** |
| Project Maya, plain | 55.03 | 53.33 | 55.27 | 70.71 |
| Previous engine, DSpark | 48.05 | 24.11 | 52.55 | 75.51 |
| Cycle 21, DSpark K=5 | **52.43** | **32.51** | 52.54 | 74.76 |
| Project Maya, DSpark | 83.03 | 68.40 | 63.49 | 65.50 |

The three C=4 DSpark runs delivered **31.58, 74.86, and 74.76** aggregate tokens/s. One stream in the first run dropped to 9.05 tokens/s. Each follow-up ran four streams at 21.29–27.46 tokens/s. The source of the slow run remains unresolved. Plain C=4 delivered 24.16–33.03 tokens/s per stream with first tokens at 342–1,475 ms. At C=2, the plain streams delivered 34.20 and 38.84 tokens/s. DSpark delivered 30.00 and 33.76 in the first C=2 run.

The first sweep's median short-code time to first output was 348 ms plain and 376 ms with DSpark. Mean time per decoded token, calculated from the median throughput in the table, was 23.45 ms plain and 19.07 ms with DSpark. Median gaps between text deltas were about 23.35 ms plain and 0.032 ms with DSpark, which emits accepted tokens in bursts. The reasoning workload requested 256 tokens with high reasoning effort and reached its output limit. The full Fibonacci and tool tests below check completed output separately.

The rebuilt formatter repeated the plain sweep at 42.59 / 42.96 tokens/s for the two C=1 workloads and 61.32 / 87.67 aggregate tokens/s at C=2/C=4. With five proposals the corresponding figures were 52.12 / 32.46 and 52.68 / 74.67. The server's default four-proposal DSpark setting delivered 49.85 / 30.15 and 52.19 / 74.95. At 16K and 131K its decode speeds were 21.73 and 21.06 tokens/s. Five proposals helped short single-stream decoding. The default stays at four given the mixed long and concurrent results.

## Cold long prompts

Each matched request had zero cached input tokens. Prefill here means input tokens divided by time to first output, including HTTP and first-token overhead. Each long prompt requested up to 128 generated tokens and asked for the ledger value and an explanation. Every result began with the correct value, 47.

| Engine | 16,411 input tokens/s | First output (s) | Decode tokens/s | 131,099 input tokens/s | First output (s) | Decode tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cycle 21, plain | 2,172 | 7.55 | 38.10 | 2,512 | 52.20 | 33.61 |
| Previous engine, DSpark | 2,087 | 7.86 | 20.81 | 2,428 | 54.00 | 17.12 |
| Cycle 21, DSpark K=5 | 2,074 | 7.91 | 21.54 | 2,412 | 54.35 | 22.42 |
| Project Maya, DSpark | 1,755 | 9.35 | 44.24 | 2,141 | 61.23 | 52.39 |

Maya and the candidate each produced 57 tokens at 16K. At 131K, Maya produced 57 tokens and the candidate produced 80. The candidate accepted 34 proposals across 23 verification steps at 16K and 52 across 28 steps at 131K. Verification averaged 104 and 117 ms per step respectively. On the short code prompts it averaged 84–85 ms and delivered 4.75–5.05 output tokens per step. Drafting slowed this engine on both long prompts and on the reasoning workload.

Maya's server log provides a lead for the next experiment. On the 256-token reasoning prompt it kept 170 proposed tokens and generated the response in 3.73 s. The candidate kept 172 and spent 7.81 s decoding. Its 83 speculative steps averaged 85 ms verifying and 9 ms drafting. The similar accepted counts point to the cost of each verification step as a priority. Acceptance rate alone cannot account for the time gap.

## Capacity and residency

The default server allocated **13,421,772,800 bytes** of pinned native BF16 compressed MLA KV for four independent slots. Each slot allows **1,048,576 tokens including generation**. That is a 12.50 GiB payload with 4,194,304 unique token positions across the four slots. The allocator uses 16-token pages. Host prefix snapshots have a separate 16 GiB and 64-entry ceiling. Partial-prefix history covers the first 1,024 blocks of 128 tokens plus the trailing window. An exact saved prefix can extend beyond that history. Explicit eight-slot serving remains available.

On a separate cold 163,842-token ledger request with drafting disabled, the engine returned exactly `47` in 88.39 seconds to first output. Its repeat reused 163,841 tokens and returned `47` in 337 ms to first output. This exercises prefill beyond the 131,072-token GPU KV mirror. A subsequent 393,192-token request exposed an allocation failure in the 4 MiB prompt-formatting arena before tokenization. The corrected formatter tries an exact-size arena reservation and can continue on the host heap. The shorter throughput sweeps preceded the formatter fix.

On the repaired server, a series of independently capped requests extended a shared ledger to the full context boundary. Four clients then submitted distinct final questions at each boundary. All eight answers were correct. They returned two tokens each.

| Input tokens per request | Generation allowance | Exact-repeat cached tokens | Exact-repeat TTFT | C=4 cached tokens per request | C=4 TTFT range |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 524,282 | 6 | 524,281 | 1.44 s | 524,272–524,281 | 1.35–6.64 s |
| 1,048,572 | 4 | 1,048,571 | 2.68 s | 1,048,562 | 6.69–15.52 s |

The largest prompt was 5.50 MiB before formatting. The four-request answers were 47, 50, 55 and 59. The input stayed intact at both boundaries. These runs qualify growing and reused prefixes. Cold 1M prefill, four unrelated fully populated 1M histories, and long-form reasoning at 1M remain unmeasured. A separate 1,048,582-token input received HTTP 400 `context_length_exceeded`, and the four-slot server remained healthy. The original boundary driver incorrectly expected the API to reject a requested output maximum greater than the four remaining tokens. The API caps that maximum, which accounts for the failed supplemental assertion in the original repeat receipt.

In the DSpark tool run, warm free device memory was 204, 204, 122, and 128 MiB in UUID order. Minimum host memory available was 66.70 GiB. The startup placement kept 2,886, 2,945, 2,918, and 3,069 of 3,840 backbone experts per GPU resident in the corresponding GPU's VRAM. Host-mapped expert storage, device totals, reservation strings and server health are in the JSON receipt.

## Accuracy and implementation

| Logit comparison against the saved exact reference | Positions | Fixed-router mean EAR@10 | Free-router mean EAR@10 |
| --- | ---: | ---: | ---: |
| Prefill | 640 | 0.999554 | 0.993338 |
| Decode, one row | 640 | 0.999344 | 0.992181 |
| Verify, five rows | 640 | 0.997446 | 0.977534 |
| Verify, six rows | 640 | 0.997489 | 0.976711 |

All four passed the 0.99 fixed-router and 0.97 free-router gates. Verification scores decreased from the preceding cycle's 0.992672 and 0.992233 free-router means. With `DS_GGUF_EXACT_REF=1`, fresh five- and six-row logits and router traces were byte-for-byte identical to the four saved Cycle 18 files.

- **Kernels.** Reuse IQ1 table loads across verification rows, pack token indices for fused expert projections, increase route work available to small batches, and stage eligible Q4_K/Q5_K blocks for four through eight rows. Set `DS_GGUF_SMALL_BATCH_K_MMA=0` to select the preceding K-quant dispatch or `DS_GGUF_EXACT_REF=1` for the complete reference mode. The experimental Q8 activation path slowed short-code decode to about 35 tokens/s and increased verification time to about 126 ms. It was discarded. The measured runs used `DS_GGUF_Q8_ACT=0`. The sm_86 compiler reported zero register spills in all 1,211 GGUF kernel entries.
- **Serving quality.** Generated Python Fibonacci passed at 0, 1, 2, 10, and 20. A two-turn tool exchange called the requested function with the correct inventory item, consumed its result and returned 47. The second turn reused 7,990 of 8,098 input tokens.
- **Validation.** 22 CUDA tests passed, including both real-weight tests. 142 tests passed in the final non-CUDA workspace run (two ignored and five rig-only tests filtered). The commands, skipped test scope and receipt identifiers are in the JSON. All 21 formal configurations passed and the checker detected all 28 broken mutations. Maya-S performance was not rerun this cycle.
- **Tooling.** Cargo Clippy completed on the changed Rust crates. The change scan reported five existing file or function size warnings. The workspace has pre-existing rustfmt differences and the installed scan lacks cargo-audit.
- **Placement experiment.** Replaying five saved router traces using each prompt to rank experts raised the modeled continuation hit rate from 91.57% to 96.18%. Across 153,600 expert selections this reduced distinct cold weights touched per six-row step from 45.78 to 27.74 GiB in total, at the cost of 16.25 GiB of promotions. On the retrieval sample alone, promotions cost 8.40 GiB and avoided only 0.58 GiB. The production engine keeps its startup placement. Transfer volume and online speed for this proposed policy remain unmeasured.

All four GPUs were idle at handback. Device memory in use was 1, 1, 17 and 1 MiB, with no compute processes.

## Reproduce

These results use Mix-128G on `gargantua` with four PCIe Gen4 ×16 links. Maya's reference rows are the saved December 3 isolated live runs on the same rig. This cycle reran the candidate using the same prompt bytes, `matched-v1` salt, greedy sampling, output limits and Responses SSE client. Set `DS_GGUF_PREFILL_CHUNKS=128` and use `DS_DRAFTER=none` for plain or `DS_DRAFTER=dspark DS_DSPARK_GREEDY_K=5` for drafting. Every measured request set ran through the 300-second cycle wrapper. The JSON identifies the base revision and measured binaries. The wrapper marks external commands generically; real-weight evidence includes the server's RigFull health, model placement, usage and output.

[Machine-readable measurements and receipts](cycle21-qualification.json) · [Exact HTTP driver and prompt fixtures](cycle21-matched-workload.zip) · [Reproduction commands](../docs/knowledge/benchmarking-and-receipts.md)
