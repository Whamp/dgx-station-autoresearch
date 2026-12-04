# Cycle 22 · Single- and two-request DSpark verification

On four RTX 3090s with the Mix-128G checkpoint, greedy C=1 short-code decode rose from **52.12 to 72.03 tok/s** and reasoning from **32.46 to 56.07 tok/s**. Two concurrent counting requests rose from **52.68 to 63.05 aggregate tok/s**. These headline candidate figures are the medians of four matched server starts at K=5, including a run with the shipped default.

## Greedy serving

C=1 counts generated tokens after the first streamed delta. C=2 and C=4 count all output tokens over the cohort wall time, including prefill and queueing. Each short-code figure is the median of three 96-token Fibonacci prompts. The high-effort reasoning request has a 256-token limit. Each concurrent request generates 96 tokens.

| Engine | C=1 short code | C=1 reasoning | C=2 aggregate | C=4 aggregate |
| --- | ---: | ---: | ---: | ---: |
| Cycle 21 final, K=5 | 52.12 | 32.46 | 52.68 | 74.67 |
| Cycle 22, K=5 | 71.79 | 55.85 | 63.12 | 74.60 |
| Cycle 22, K=5 repeat | 72.17 | 56.24 | 62.93 | 74.81 |
| Cycle 22, K=5 split sampler | 72.54 | 56.23 | 63.16 | 75.41 |
| Shipped default, no K override | 71.89 | 55.91 | 62.98 | 75.52 |
| Default rig launch, no inference overrides | 72.57 | 56.35 | 63.49 | 75.69 |
| Cycle 22, K=4 | 69.35 | 56.73 | 61.40 | 75.61 |
| Live Project Maya | 81.99 | 67.98 | 63.95 | 65.90 |

On the first K=5 sweep, short-code TTFT was 375 ms and reasoning TTFT was 531 ms. The corresponding mean decode intervals were 13.93 ms and 17.91 ms per token. Median SSE gaps were 0.032 ms and 0.044 ms because DSpark emits accepted tokens in bursts. At C=2 the individual streams delivered 37.38 and 42.67 tok/s. At C=4 they ranged from 21.26 to 27.27. The JSON includes each stream's first-token latency and the corresponding Maya measurements. On the shipped default, the reasoning request accepted 170 of 425 proposals in 85 speculative steps (40%). Drafting averaged 9.92 ms and target verification 43.73 ms per step. On the first short-code prompt, 77 of 95 proposals were accepted (81%).

## Sampled C=1

The default Responses request omits temperature and top-p. Both default to 1.0. The second setting requests temperature 0.7 and top-p 0.9. Each number is the median of three 128-token high-effort reasoning runs. Seeded trials used 29, 73, and 29. Maya rejects a Responses seed, so the direct cross-engine comparison uses unseeded requests. These are decode measurements on a separate LRU-cache prompt. The earlier verifier used Cycle 21's dense six-row stochastic path.

| Engine | API defaults, tok/s | Temperature 0.7, top-p 0.9, tok/s |
| --- | ---: | ---: |
| Earlier dense verifier | 31.05 | 30.52 |
| Pipelined whole-block verifier, seeded | 37.88 | 39.68 |
| Cycle 22 split verifier, seeded | 43.64 | 44.31 |
| Cycle 22 split verifier, unseeded | 44.18 | 41.87 |
| Live Project Maya, unseeded | 67.87 | 68.22 |

The two pipelined samplers produced identical complete output content in all six seeded comparisons. All sampled requests reached the requested 128-token cap. Repeated C=1 Maya prompts reused up to 47 of 48 input tokens. The candidate reported zero cached input tokens. Timing excludes the first output token.

## Two sampled reasoning requests

Each pair requests a concurrent queue and a memoization decorator at the API sampling defaults. The median aggregate includes prefill, queueing and generation over three pairs. Per-stream decode rates exclude the first output token. The engine uses ordinary concurrent decoding for these sampled requests.

| Engine | Aggregate tok/s | Individual stream tok/s | Median TTFT (ms) | Cached input tokens per stream |
| --- | ---: | ---: | ---: | ---: |
| Four-3090 engine | 54.99 | 31.20–34.95 | 731 | 0–0 |
| Live Project Maya | 66.42 | 28.67–35.89 | 84 | 0–45 |

On the first pair, both engines reported zero cached tokens and delivered 54.99 and 48.67 aggregate tok/s respectively. In the next comparison, a fresh server handled three different pairs of coding prompts. Each stream generated 128 tokens at the API defaults. The candidate used its normal rig inference defaults.

| Distinct prompt pairs | Aggregate tok/s | Individual stream tok/s | Median TTFT (ms) | Cached input tokens per stream |
| --- | ---: | ---: | ---: | ---: |
| Four-3090 engine | 56.81 | 31.31–36.23 | 726 | 0–0 |
| Live Project Maya | 54.59 | 28.15–38.71 | 837 | 0–0 |

## Prefill memory trade-off

A 256-row prefill stage with four chunks put more experts on the GPUs. On a single run it delivered 73.16 tok/s on short code and 64.81 aggregate tok/s at C=2. Cold 16K decode reached 49.13 tok/s, but time to first output rose from 7.98 to 22.13 seconds. The engine keeps the 1,024-row default.

## Cold context

All long requests had zero cached tokens and retrieved ledger value 47. Prefill is input tokens divided by time to first output. The same client measured all engines.

| Engine | 16K prefill tok/s | TTFT (s) | Decode tok/s | Output tokens | 131K prefill tok/s | TTFT (s) | Decode tok/s | Output tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cycle 21, K=5 | 2,074 | 7.91 | 21.54 | 57 | 2,412 | 54.35 | 22.42 | 80 |
| Cycle 22, K=5 | 2,056 | 7.98 | 41.75 | 59 | 2,333 | 56.19 | 43.18 | 57 |
| Cycle 22, K=4 | 2,096 | 7.83 | 41.35 | 59 | 2,417 | 54.24 | 39.17 | 57 |
| Project Maya, December 3 | 1,755 | 9.35 | 44.24 | 57 | 2,141 | 61.23 | 52.39 | 57 |

Four slots still reserve **13,421,772,800 bytes** of native BF16 compressed KV, or **1,048,576 tokens per request including generation**. The host prefix cache retains its separate 16 GiB budget and 16-token pages. This cycle exercised cold 16,411- and 131,099-token retrieval and multi-turn prefix reuse. [Cycle 21](cycle21-qualification.json) measured shared-prefix lookups at the 512K and 1M boundaries. Four unrelated fully populated 1M histories remain unmeasured.

## Verifier and accuracy

Known target inputs move through the four GPU stages in causal order. A greedy single-stream verifier joins work already launched at the first mismatch, EOS or output limit, then discards the rest of that speculative block. An eligible greedy pair verifies both streams during the same pass. Other concurrent work uses the independent decode scheduler. The head GPU saves the draft features for one batched KV update before the next draft. For positive-temperature C=1 requests, the native rejection sampler tests the first two proposals when three FP32 target rows are available. If both pass, it discards the unused bonus, keeps the two accepted tokens, and tests the three remaining proposals using their original acceptance uniforms and tail uniform. Within each matched workload the checkpoint, KV layout, target weight precision and sampling parameters were held fixed.

| Teacher-forced target comparison | Positions | Fixed-router mean EAR@10 | Free-router mean EAR@10 |
| --- | ---: | ---: | ---: |
| verify | 640 | 0.997493 | 0.978204 |
| verify-six | 640 | 0.997585 | 0.978092 |

The thresholds are 0.99 with fixed routes and 0.97 with the router free. The teacher audit reads the same saved FP32 rows as the sampled verifier. The six-row exact-mode target logits and router trace were byte-identical to the saved reference.

Generated Fibonacci passed the executable checks. A two-turn tool call requested the correct inventory item, consumed its result and returned 47, reusing 7,990 of 8,098 input tokens. The complete 49-token counting and 257-token reasoning outputs matched across paired and serial requests. The receipt includes hashes for each response. The formal suite checked all 21 configurations and caught 29 mutations, including a pair that tries to verify with a stale draft seed.

## Reproduction and scope

The [greedy workload](cycle21-matched-workload.zip) uses the `matched-v1` prompts on a freshly started rig server with four slots, `DS_DRAFTER=dspark`, `DS_GGUF_PREFILL_CHUNKS=128`, and `DS_GGUF_Q8_ACT=0`. The shipped native verifier defaults to five greedy proposals. Set `DS_DSPARK_GREEDY_K=4` to reproduce the four-proposal comparison. Set `DS_GGUF_PIPELINE_VERIFY=0` for the preceding dense verifier or `DS_GGUF_EXACT_REF=1` for the reference kernels and execution path. Extract the [sampled and paired clients](cycle22-sampling-workload.zip) at the repository root and pass the isolated server URL and a fresh output JSON path. The sampled client takes the model ID as an optional third argument.

The fresh Maya runs used an isolated read-only Mix-128G profile on port 18099. The long Maya rows use the December 3 measurements on this same rig. Plain decode on the final build delivered 42.56 tok/s on short code and 42.82 on reasoning, versus Maya's December 3 measurements of 55.03 and 53.33. Plain C=2 and C=4 measured 61.21 and 87.84 aggregate tok/s. The [machine-readable receipt](cycle22-qualification.json) includes raw serving measurements, device snapshots, artifact hashes, and bounded-cycle outcomes. The release workspace suite passed 142 tests and the CUDA suite passed 22.

## Maya-S

The larger Maya-S checkpoint loaded with four full-context slots using the normal rig defaults. A previous load with the 128-chunk prefill setting exceeded its 205-second startup budget. Host available memory reached a minimum of 12.9 GiB. The following matched greedy runs use the same client. Maya’s December 3 Maya-S baseline used its own saved serving profile.

| Maya-S engine | C=1 short code | C=1 reasoning | C=2 aggregate | C=4 aggregate |
| --- | ---: | ---: | ---: | ---: |
| Cycle 22 | 24.48 | 20.83 | 5.03 | 34.77 |
| Project Maya, December 3 | 15.30 | 10.89 | 16.63 | 29.36 |

The first sweep's C=2 result includes a 35.75 s wait for the second request's first token. Both streams then decoded at approximately 39 tok/s. A fresh four-slot server repeated the same pair three times and delivered 31.60, 32.48, 32.46 aggregate tok/s. The pairs' first-token latencies in seconds were 0.92 / 1.94, 0.88 / 1.89, 0.88 / 1.89. The 35.75-second delay did not recur. Its cause remains unverified. Numerical EAR and long-context retrieval in this cycle used Mix-128G. The Maya-S sweep measured short serving and allocation.
