# How Project Maya decodes on four RTX 3090s

Cycle 24 compares Maya v1.1.85 (`e89b9bcc`) with our engine (`9b96c85`) on the same installed Mix-128G checkpoint. Each Maya comparison starts a new process from the same expert profile. Changing one feature at a time shows which features matter on this machine. The two engines have different KV precision and reasoning behavior, so a cross-engine timing alone cannot explain the difference.

Cycle 25 implemented live expert placement for native GGUF decode and measured its effect on prefill, C=1 and C=2. [Implementation and qualification](../../results/cycle25-qualification.json)

## What Maya does during decode

**It adapts expert placement while serving.** The profile ranks the initial experts and seeds heat counts equivalent to 512 selections per layer. Maya increments counts for routed experts and multiplies them by 0.9 every 256 fed positions. It can replace the least-used resident expert when a recently used nonresident expert's count exceeds 1.25 times the resident's count plus one. A worker copies the native weights into a spare slot. Between verification windows, the engine publishes the completed copy and reuses the evicted expert's slot. At most eight swaps are in flight across the engine. With the default DSpark split, the startup log assigned 5,129 experts to a 12-thread CPU lane and copied 36.2 GB of their weights into RAM. Our GPU kernels can instead read cold expert weights directly from mapped host memory. The previous cycle's single-miss profile exposed the cost of that path. [Maya placement](https://github.com/mw00/project-maya/blob/e89b9bcce3948c933ac330e9511f708fba5c43be/src/ds4/ds4_model.cu#L12756) · [Profile initialization](https://github.com/mw00/project-maya/blob/e89b9bcce3948c933ac330e9511f708fba5c43be/src/ds4/ds4_model.cu#L8203) · [Our kernel profile](../../results/cycle23-qualification.json)

**It asks the target to verify a variable number of draft tokens.** The checkpoint contains `mtp.2.confidence_head.proj.weight`, a 5,376-element BF16 vector (10,752 bytes). Maya applies it to 5,120 draft hidden features and the preceding token's 256 Markov embedding features, then takes a sigmoid. By default both the next confidence and the running product must reach 0.5. The draft head can stop early, and the target processes the chosen window. A trusted match against the prompt or generated suffix can also propose tokens directly. At positive temperature Maya normally proposes the draft argmax and applies target rejection sampling with a point proposal. Our engine samples from its draft distribution and retains the draft logits for rejection. Our single-stream path selects a fixed maximum of five proposals and already stops greedy verification after a mismatch. Its loader reads the Markov weights and omits the confidence vector. [Maya confidence calculation](https://github.com/mw00/project-maya/blob/e89b9bcce3948c933ac330e9511f708fba5c43be/src/ds4/ds4_kernels.cu#L2860) · [Window selection and suffix lookup](https://github.com/mw00/project-maya/blob/e89b9bcce3948c933ac330e9511f708fba5c43be/src/ds4/ds4_main.cpp#L423) · [Target verification](https://github.com/mw00/project-maya/blob/e89b9bcce3948c933ac330e9511f708fba5c43be/src/ds4/ds4_model.cu#L18151) · [Our draft loader and decode path](../../crates/ds-engine/src/model.rs)

**It specializes for the number of active requests.** With four slots reserved and only one request ready, Maya takes its single-request decode path. With several ready requests it budgets verification rows among them. The live DSpark profile requested tensor parallelism of two. On this GGUF, the 2,304-wide expert feed-forward layer cannot split across two GPUs in 256-value blocks, so Maya used layer parallelism. Its default split put 8, 11, 11 and 10 backbone layers on GPUs 0–3 and the three draft layers on GPU 0. Plain Maya used ten backbone layers per GPU. Our DSpark configuration puts ten backbone layers on each GPU and one draft layer on each of GPUs 0–2. [Maya scheduler](https://github.com/mw00/project-maya/blob/e89b9bcce3948c933ac330e9511f708fba5c43be/src/ds4/ds4_main.cpp#L2448)

## Measurements

C=1 values are median decode tokens/s over three repetitions of each prompt. The second default start is shown separately to expose run-to-run variation.

| Configuration (four slots) | Greedy short code | Greedy reasoning + code | Sampled reasoning + code |
| --- | ---: | ---: | ---: |
| Maya DSpark, 512K per slot | 88.80 | 72.65 | 65.12 |
| Maya DSpark, independent repeat | 89.76 | 68.18 | 67.66 |
| Maya DSpark, static expert placement | 73.80 | 57.84 | 51.08 |
| Maya DSpark, both confidence cutoffs disabled | 81.48 | 54.98 | 51.47 |
| Maya DSpark, draft layers on GPUs 0–2 | 88.99 | 69.31 | 67.21 |
| Maya DSpark, 1M per slot | 86.60 | 71.58 | 62.74 |
| Our DSpark, 1M per slot | 74.27 | 57.79 | 42.73 |
| Maya plain, 512K per slot | 54.74 | 52.79 | 53.09 |
| Maya plain, static expert placement | 46.65 | 45.10 | 43.77 |
| Our plain, 1M per slot | 42.98 | 43.38 | 42.81 |

With the default 512K DSpark profile, the greedy reasoning expert hit rate was 98.83%. With fixed placement it was 87.29%. The static run started with 40 more resident backbone experts because it could use the promotion slots. Its prompt reuse was identical. The short-code responses matched byte for byte across default and static Maya, and our engine, in both plain and DSpark modes. Some greedy reasoning responses differed across repeats.

With confidence cuts, Maya kept 454 of 557 DSpark proposals over the three greedy reasoning requests. With both cuts disabled it kept 476 of 993. Verification forward time per reported drafter call went from 34.8 to 56.0 ms. The drafter itself went from 3.9 to 4.3 ms. Suffix lookup stayed enabled in both cases. These engine counters cover a busy interval with one request and exclude the target sampler. A suffix-only verification can contribute to the numerator without a drafter call.

Spreading the draft layers changed both their transfer paths and the expert allocation on each GPU. Short code tracked the default. The two reasoning results moved in different directions. Doubling the Maya context reservation changed greedy short-prompt decode far less than turning off expert promotions or confidence cuts. The 1M test exercised the allocation on short prompts.

Short-prompt reuse also explains a first-token latency difference. On the repeated Fibonacci prompt Maya reused 33 of 34 tokens, with median TTFT 26 ms and mean token interval 11.3 ms (median across runs). Our engine reported zero cached tokens, median TTFT 368 ms, and mean token interval 13.5 ms. Its scheduler only targets prefix snapshots for prompts of 65 tokens or more. All three prompts here fall below that threshold. Improving this path would reduce warm TTFT. The C=1 decode column excludes TTFT. [Our prefix selection](../../crates/ds-engine/src/scheduler.rs)

| DSpark, C=2 | Aggregate end-to-end tok/s | Per-stream decode tok/s | Per-stream TTFT (ms) |
| --- | ---: | --- | --- |
| Maya 512K | 72.79 | 41.68 / 49.48 | 340.51 / 699.97 |
| Maya 1M | 68.62 | 39.42 / 46.5 | 359.1 / 727.19 |
| Our engine 1M | 64.31 | 38.08 / 43.46 | 362.03 / 795.16 |

Each C=2 result is one pair. The study measured the feature toggles at C=1 only.

On a warm Maya server, four more requests used the original thinking budget, then unlimited thinking twice, then the original budget. With the original budget, Maya spent 128 of the 256 output tokens on reasoning and decoded at 76.87 and 75.27 tok/s. With the limit lifted, it spent all 256 tokens on reasoning and decoded at 67.52 and 63.19 tok/s. Our three runs also spent all 256 tokens reasoning, with a median of 57.79 tok/s. The reasoning text differed between engines.

## Which changes to test in our engine

The engine already implements live promotion for its earlier MXFP4 execution path. It tracks expert use, copies weights asynchronously, and publishes new pointers after the copy completes. The four-3090 GGUF loader builds a separate table from the startup profile. Plain GGUF decode and DSpark verification return through GGUF-specific functions before reaching the MXFP4 swap calls. The existing protocol provides a starting point for adding live promotion to the GGUF path. [Engine dispatch and swap implementation](../../crates/ds-engine/src/model.rs) · [Hot-swap specification](../../specs/ExpertHotSwap.tla)

1. **Port live expert promotion to the four-GPU GGUF path.** Compare the heat rule measured in Maya and the earlier eight-slot least-recently-used policy against static placement, keeping our four BF16 slots. Measure expert hit rate, promotion bytes, exposed transfer time and C=1/C=2 serving speed for both plain decode and DSpark.
2. **Use the checkpoint’s confidence head to size the greedy verification window.** Start with the two 0.5 cutoffs and keep target verification. Log proposals verified and accepted, forward time, and greedy token parity. For sampled decoding, evaluate proposal truncation against the exact target distribution before enabling it. A rule that consults a sampled proposal when deciding its own eligibility can change that distribution.
3. **Defer changing the GPU split.** This test gave mixed results, and a different split changes how many experts fit on each GPU.

A replay on our own 640 saved target positions compared both policies under the same weight budget. On DSpark placement, the heat rule kept a 97.69% hit rate while requiring 12.0 MiB of uploads per token. The eight-slot LRU reached 98.19% and required 29.0 MiB. That bandwidth difference makes the heat rule the first live candidate. The heat rule used one spare slot per layer and allowed up to eight moves per token across the engine. Both models assume each copy completes by the next token. The figures count logical uploads. PCIe overlap, speculative rows, and serving speed require a live implementation.

| Placement used in replay | Static miss rate | Eight-slot LRU miss rate | Heat miss rate | LRU upload (MiB/token) | Heat upload (MiB/token) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Plain | 5.61% | 0.96% | 1.36% | 15.5 | 7.3 |
| DSpark | 8.44% | 1.81% | 2.31% | 29.0 | 12.0 |

## How to interpret the comparison

The three C=1 requests were iterative Fibonacci (greedy, 96 tokens), a TTL cache implementation (greedy, high reasoning, 256 tokens), and a cache implementation at each server's sampling defaults (high reasoning, 128 tokens, unseeded). Each fresh server received the same three prompts in order, three times. The first pass started with cold conversation state and the other two could reuse it. C=1 decode measures tokens after the first streamed content delta over time through HTTP completion. The receipt gives time to first token and derived mean inter-token interval separately. C=2 used two concurrent counting requests of 96 tokens each, after the C=1 requests. Aggregate throughput includes queueing and prefill. Per-stream C=2 decode spans first through last content delta.

Both engines allocated four slots. Maya stores compressed MLA KV in FP4 with E4M3 scales, its index keys in FP4 with power-of-two scales, and the sliding window in FP8. Its low-bit expert kernels normally quantize activations to Q8_K. Our engine reserves 12.50 GiB of native BF16 compressed KV for four 1,048,576-token slots. Equal token limits still leave different VRAM budgets for expert weights. Maya also closes reasoning at 127 or 63 tokens on these short high-effort requests, reserving the rest for an answer. Identical prompts and output counts do not ensure identical reasoning traces or expert routes. Standalone prefill speed, full-context retrieval, numerical parity, and C=4 throughput were outside this study. [Maya KV layout](https://github.com/mw00/project-maya/blob/e89b9bcce3948c933ac330e9511f708fba5c43be/src/ds4/ds4_model.cu#L5233) · [Expert activation conversion](https://github.com/mw00/project-maya/blob/e89b9bcce3948c933ac330e9511f708fba5c43be/src/ds4/ds4_gguf.cu#L343) · [Maya thinking budget](https://github.com/mw00/project-maya/blob/e89b9bcce3948c933ac330e9511f708fba5c43be/serve/server.py#L4706)

All serving runs used the isolated loopback port 18099 and finished within the 300-second cycle cap. The Maya server read a temporary config and used `--profile-readonly`. Maya maintains a separate VRAM calibration file, `vram-late.txt`, which it updated during the early runs. The replay client seeds temporary calibration files from the installed pack. The [measurement receipt](../../results/cycle24-maya-study.json) includes individual timings, output hashes, engine counters and binary checksums. The [replay bundle](../../results/cycle24-maya-workload.zip) contains the prompts and run commands.

## Drafted single-user results

Both engines used DSpark on the same four RTX 3090s. Rates are generated
tokens per second after the first token. Each pair compares the same GGUF and
workload. The Maya-S and Mix-128G runs were separate.

| Checkpoint and workload | This engine | Project Maya |
| --- | ---: | ---: |
| Mix-128G Fibonacci | 79.90 | 77.23 |
| Mix-128G reasoning plus code | 61.04 | 56.41 |
| Maya-S Fibonacci | 36.82 | 18.55 |
| Maya-S reasoning plus code | 32.28 | 16.84 |
| Maya-S 131K retrieval and explanation | 26.95 | 17.02 |

Mix-128G's short decode leads were 3.5% and 8.2%. The release with the
first-token stall fix measured 80.05 and 60.99 tok/s on those same native
workloads. Use these as regression checks during maintenance.
[Four-slot comparison](../../results/cycle55-shared-cache-budget.json) ·
[Release after the latency fix](../../results/cycle56-first-token.json)

On Maya-S the cold 131K request took 121.95 seconds to its first token here
and 70.40 seconds on Project Maya. The faster native decode rate applies once
that prefill finishes. This leaves a measured target for improving long coding
sessions. [Maya-S comparison](../../results/cycle42-mayas-head-to-head.json)
