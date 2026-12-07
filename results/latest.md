# Four RTX 3090s against Project Maya

Preserve the measured drafted C=1 leads on short workloads. Compare DSpark or prompt lookup on
short code, reasoning plus code, and repository edits. Keep undrafted C=1 as
a reference and track C=2/C=4 throughput, first-token latency, quality, and
four independent 1M-token slots alongside each drafted result.

Measured on server60 with four RTX 3090s. The four-slot model and KV measurements below used native source `6c5bb4faaee4`. Mix-128G used four native BF16 KV slots, each with a 1,048,576-token limit. Both engines ran alone on private ports with the same installed GGUF. [Final rig run and workload](cycle55-shared-cache-budget.json)

## Where Maya-S spends cold prefill time

The four-slot DSpark release took **123.01 s to first token** on the uncached
131,099-token ledger explanation. An eight-second Nsight capture during
prefill recorded 7.46 s of GPU activity from first event to last. Across four
GPUs, the routed expert matrix kernel accounted for **58.6%** of summed kernel
time. The IQ2_XXS gate/up projection alone used 5.42 GPU-seconds and the
IQ3_XXS down projection used 3.74, out of 18.07 across all kernels.
The profiled request returned the same 63 tokens as the release benchmark.

Explicit copies ran without an overlapping kernel for less than 0.4% of the
interval on each GPU. Mapped host weight reads occur inside kernels. The next
comparison is the IQ2_XXS gate/up projection with the same expert routes and
resident versus mapped weights. This sample measures the native engine.
[Kernel timings and per-GPU activity](cycle58-mayas-prefill.json) · [Replay commands](cycle58-mayas-prefill-workload.zip)

## Cleanup measurements

The baseline used the release executable from `7804c4b`. Both checkpoints used
four slots and the same synthetic coding and reasoning prompts. Each short
counting rate includes the time to first token. The 131K explanation uses
DSpark. The capacity ledger uses plain decode and four independent slot states
with a shared prefix. All four clients reserved and generated 256 tokens each
from 1,048,277 input tokens.

| Workload | Release before cleanup | Release after cleanup |
| --- | ---: | ---: |
| Mix-128G DSpark Fibonacci decode, tok/s | 79.83 | 79.54 |
| Mix-128G DSpark reasoning plus code decode, tok/s | 61.26 | 60.96 |
| Mix-128G DSpark C=2 counting, aggregate tok/s | 68.90 | 69.12 |
| Mix-128G DSpark C=4 counting, aggregate tok/s | 86.29 | 86.48 |
| Mix-128G DSpark 131K cold time to first token, s | 62.53 | 62.36 |
| Mix-128G DSpark 131K cold decode, tok/s | 48.26 | 48.27 |
| Mix-128G DSpark 131K reused time to first token, s | 0.26 | 0.33 |
| Mix-128G DSpark 131K reused decode, tok/s | 50.95 | 50.80 |
| Maya-S DSpark Fibonacci decode, tok/s | 37.91 | 38.79 |
| Maya-S DSpark reasoning plus code decode, tok/s | 30.94 | 30.99 |
| Maya-S DSpark C=2 counting, aggregate tok/s | 37.47 | 37.47 |
| Maya-S DSpark C=4 counting, aggregate tok/s | 43.40 | 43.17 |
| Maya-S DSpark 131K cold time to first token, s | 121.64 | 123.01 |
| Maya-S DSpark 131K cold decode, tok/s | 26.94 | 27.00 |
| Maya-S DSpark 131K reused time to first token, s | 0.32 | 0.30 |
| Maya-S DSpark 131K reused decode, tok/s | 27.21 | 27.27 |
| Mix-128G DSpark warm repository edit, tok/s | 87.53 | 87.35 |
| Mix-128G plain 131K repeated first token, s | 0.26 | 0.28 |
| Mix-128G plain 524K repeated first token, s | 1.21 | 1.19 |
| Mix-128G plain 1M repeated first token, s | 2.47 | 2.49 |
| Mix-128G plain four near-1M streams, aggregate tok/s | 60.75 | 60.01 |

Of 178 comparisons, 177 matched exactly, including all 144 complete counting
outputs, the four near-limit streams and the short and 131K drafted responses.
One concurrent repository edit had a Markdown fence only on the baseline.
All eight edits returned identical Python source. Two more runs controlled
client arrival order, first forward and then reversed. All 16 complete edit
responses matched byte for byte across releases in those runs. Each checkpoint reproduced all 640
per-position numerical records with both fixed and free routing. Mix-128G
scored 0.999344/0.992181 and Maya-S scored 0.999429/0.994758. The release also
passed 156 workspace tests, 22 CUDA tests including the real-weight cases,
25 protocol configurations and 38 broken mutations.

The first 131K Mix-128G cache hit took 261 ms before and 330 ms after cleanup.
A separate server restart on each release repeated the same cached request six
times. The medians were 284 and 268 ms, respectively. All twelve responses
reused 131,098 tokens and matched the original full output.

TensorLean checked the compiled gate, paired gate and grouped verify kernels.
The GPU reproduced the numerical witnesses and the bounded-input checks.
The routed replay placed all 8,957,952 checked values inside the proved bound.

[Measurements and output checks](cycle57-cleanup.json) · [Replay clients, raw timings, output hashes and numerical reports](cycle57-cleanup-workload.zip)

## Concurrent first-token latency

The same Maya-S two-client counting workload reproduced the stall twice on
`b8f7e4b`. The later first token arrived at 22.61 and 16.22 s.
Both requests had already reached the server. Linux tried to allocate a
transparent huge page on the HTTP worker's first write into a prompt-formatting
arena. A CPU profile caught the worker in direct memory compaction, beneath
`ArenaString::push_str`. On the patched Maya-S process, both clients received
headers within 1.30 ms and a first token within 1.68 s.

The release uses base pages for pooled HTTP request buffers. Each row below uses
three sets of new prompts and three immediate repeats on a freshly started
server. The values are the **slowest client** in each condition, in seconds.

| Checkpoint and drafter | C=2 new | C=2 repeated | C=4 new | C=4 repeated |
| --- | ---: | ---: | ---: | ---: |
| Mix-128G plain | 0.745 | 0.021 | 1.517 | 0.079 |
| Mix-128G DSpark | 0.809 | 0.066 | 1.622 | 0.126 |
| Maya-S plain | 1.635 | 0.035 | 3.324 | 0.134 |
| Maya-S DSpark | 1.900 | 0.100 | 3.847 | 0.205 |

All 144 patched matrix requests completed. The two undrafted A/B comparisons
matched 72/72 complete output hashes. The regression test checks the
actual Linux page policy on both preallocated and overflow request buffers.
The original 14.70, 30.37 and 35.75 s observations predate the worker profiles.
[Timings, output checks and kernel stacks](cycle56-first-token.json) ·
[Replay clients and raw measurements](cycle56-workload.zip)

### Drafted single-user reference after the latency fix

| Checkpoint | Fibonacci median, tok/s | Reasoning plus code, tok/s |
| --- | ---: | ---: |
| Mix-128G with DSpark | 80.05 | 60.99 |
| Maya-S with DSpark | 37.93 | 30.99 |

On Mix-128G the warm single-client repository edit decoded at 87.48 tok/s. Across C=1, C=2 and C=4, 8/8 edits matched the expected Python syntax tree.

## Long histories with different suffixes

Retained allocation-based charging for shared BF16 KV and index chunks. The same deep ledger edit that previously produced no first token by the 285-second command deadline returned 47 after 111.61 s. All four first reads recovered 917,444 of 1,048,260 input tokens and returned the four expected codes in 111.61–112.43 s. Each changed fact was 128 filler records before the final question. Opening the four saved branches together in reverse order reused 1,048,252 of 1,048,277 tokens per request and returned 77, 67, 57 and 47. The device scheduler sampled four actual decode rows at once. The batch generated 1,024 tokens in 16.82 s (60.89 aggregate tok/s), with at least 57.9 GiB of host RAM available in the health samples. These branches share their initial ledger. The earlier four entirely unrelated million-token histories are documented separately in cycle41. First use of a deep edit still rereads the suffix after the most recent restorable checkpoint.

| Near-million-token edit | Answer | Input tokens | Cached tokens | Time to first token, s |
| --- | ---: | ---: | ---: | ---: |
| First read, code 47 | 47 | 1,048,260 | 917,444 | 111.61 |
| First read, code 57 | 57 | 1,048,260 | 917,444 | 111.99 |
| First read, code 67 | 67 | 1,048,260 | 917,444 | 112.13 |
| First read, code 77 | 77 | 1,048,260 | 917,444 | 112.43 |
| Four clients together, code 77 | 77 | 1,048,277 | 1,048,252 | 6.32 |
| Four clients together, code 67 | 67 | 1,048,277 | 1,048,252 | 7.25 |
| Four clients together, code 57 | 57 | 1,048,277 | 1,048,252 | 4.13 |
| Four clients together, code 47 | 47 | 1,048,277 | 1,048,252 | 5.45 |

The four simultaneous clients reserved 256 output tokens apiece and produced 1024 tokens in 16.82 seconds. Health samples observed 4 rows in one batched decode. Native mean EAR@10 on the same 640 positions was 0.999344 fixed-router and 0.992181 free-router. [Texts, timelines, cache usage and logits](cycle55-shared-cache-budget.json)

| Four-slot Mix comparison | Latest plain | Maya plain | Latest DSpark | Maya DSpark |
| --- | ---: | ---: | ---: | ---: |
| Fibonacci C=1 decode, tok/s | 50.81 | 54.41 | 79.90 | 77.23 |
| Reasoning and code C=1 decode, tok/s | 49.94 | 49.29 | 61.04 | 56.41 |
| C=2 counting aggregate, tok/s | 64.05 | 53.04 | 68.67 | 59.01 |
| C=4 counting aggregate, tok/s | 23.21 | 68.82 | 85.38 | 61.55 |

The first undrafted four-client counting run measured 23.21 tok/s, with a 14.70 s first-token delay on one client. A fresh server repeated the same trial at 89.57 tok/s. Immediate reuse of all four prompts yielded 133.57. Four new prompts yielded 88.84. Cycle 56 reproduced the symptom on Maya-S and traced it to direct memory compaction on the HTTP worker. The original Mix run lacked a worker profile.

## Prefill chunk size on the four-slot Mix server

Retained an 8,192-token opening turn for four-slot Mix requests with at least 32,768 uncached tokens to process. Later turns use the original 16,384-token limit. Limiting every turn to 8,192 reduced isolated 131K throughput by 11–12 percent. Limiting only the opening turn reached 2,192 tok/s plain and 2,091 with DSpark on the same isolated prompt. On the release build the early short client reached its first token in 3.55 s plain and 3.78 s drafted, alongside 61.66 s and 64.87 s for the cold long client. Live Maya took 4.28/4.26 s for the short client and 65.45/69.53 s for the long client. With the later arrival, the opening-turn candidate took 5.67 s plain versus Maya’s 5.19 s and 6.67 s drafted versus 8.14 s. Both engines returned 42 and 47. A different near-million-token edit, made 128 filler records before the question, reached the native test deadline before the first answer. The steps after that timeout were unmeasured in this cycle.

The short and long columns give both observed times to first token for each client. Each short request arrived one second into the long request. [Full A/B, isolated prefill and correctness checks](cycle54-prefill-quantum.json)

| Mode | 16K short, s | 8K short, s | 16K long, s | 8K long, s | Maya short / long, s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Plain | 6.40 / 6.38 | 3.52 / 3.38 | 61.24 / 60.14 | 68.43 / 68.36 | 4.28 / 65.45 |
| DSpark | 6.85 / 6.74 | 3.79 / 3.56 | 63.71 / 63.21 | 72.20 / 71.43 | 4.26 / 69.53 |

| Opening chunk only | Short at 1 s, first / repeat | Long at 1 s, first / repeat | Short at 13 s, native / Maya | Isolated 131K prefill, tok/s |
| --- | ---: | ---: | ---: | ---: |
| Plain | 3.54 / 3.39 | 61.05 / 61.22 | 5.67 / 5.19 | 2192.43 |
| DSpark | 3.83 / 3.69 | 64.79 / 64.84 | 6.67 / 8.14 | 2090.70 |

The release uses the smaller opening only when at least 32,768 uncached rows remain on the normal four-slot Mix configuration. The release measurements below use that exact binary.

| Release | Short during cold 131K, s | Long first token, s | Cold 16K first token, s | Cold 29K edit first token, s | Warm C=1 edit decode, tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Plain | 3.55 | 61.66 | 7.78 | 21.60 | 42.75 |
| DSpark | 3.78 | 64.87 | 8.07 | 24.23 | 87.56 |

| Matched decode and counting | Release plain | Maya plain | Release DSpark | Maya DSpark |
| --- | ---: | ---: | ---: | ---: |
| Fibonacci C=1, decode tok/s | 50.62 | 54.41 | 79.25 | 77.23 |
| Reasoning and code C=1, decode tok/s | 49.51 | 49.29 | 60.83 | 56.41 |
| Two counting sessions, aggregate tok/s | 63.68 | 53.04 | 68.40 | 59.01 |
| Four counting sessions, aggregate tok/s | 89.59 | 68.82 | 85.41 | 61.55 |

The release answered 44, 45, 46 and 47 on four 1,048,572-token branches, each with four tokens reserved for generation. The scheduler observed two running together during these short answers. A request over the limit received HTTP 400. A separate edit about 1,280 tokens before the end of a near-million-token prompt produced no answer before the 285-second command deadline. [Admission, output and timeout records](cycle54-prefill-quantum.json)


The final no-drafter Fibonacci trace captured 20 output intervals after two warm runs. The leading kernels by summed GPU duration were `gguf_staged_gemv_kernel` (180.7 ms), `gguf_moe_w13_kernel` (73.8 ms), `gguf_reordered_k_gemv` (60.6 ms). GPU work on different cards can overlap. (The raw Nsight workload archive `cycle54-workload.zip` was scrubbed from history because `.nsys-rep` files capture the shell environment.)

## Fair scheduling before the opening-chunk change

The native scheduler at `d1ebe2ff9871` gives short pending prompts a turn between long prefill chunks. A short arithmetic request arrived one second into another client's cold 131K prompt. A separate model checker and a Rust trace cover the choice between short and long work. [Matched trials, answers, full coding sessions and protocol checks](cycle53-interactive-prefill.json)

| Short request time to first token, s | Previous native | Fair scheduling, first | Fair scheduling, repeat | Live Maya |
| --- | ---: | ---: | ---: | ---: |
| Plain | 59.20 | 6.40 | 6.38 | 4.28 |
| DSpark | 62.36 | 6.85 | 6.74 | 4.26 |

Retained the alternating selector. Undrafted short-client time to first token fell from 59.20 s to 6.40 and 6.38 s; DSpark fell from 62.36 s to 6.85 and 6.74 s. The cold long client reached its first token in 60.14–61.24 s plain and 63.21–63.71 s drafted. Live Maya took 4.28/4.26 s for the short client and 65.45/69.53 s for the long client. Both native modes returned 42 and 47, passed all eight exact-repository edits and the tool-result check, and completed the three-turn C=1/C=2/C=4 sessions. The four independent plain slots restored their own values in both reorderings. Both mixed comparisons ran without a build in progress. A lower-priority CPU compile overlapped the plain matched short benchmark and part of its repository test, so the previous isolated run remains the throughput baseline for those workloads.

The detailed throughput and capacity tables below record the full run on the preceding binary. The alternating scheduler was also exercised on the matched C=1/C=2/C=4 workloads, a cold 131K prompt, repository edits, tool calls and three-turn coding in both modes.

## Mix-128G on the normal entry

| Workload | Native plain | Maya plain | Native DSpark | Maya DSpark |
| --- | ---: | ---: | ---: | ---: |
| Fibonacci, C=1 decode tok/s | 48.93 | 54.41 | 77.25 | 77.23 |
| Reasoning and code, C=1 decode tok/s | 51.21 | 49.29 | 62.47 | 56.41 |
| Two counting streams, aggregate tok/s | 62.58 | 53.04 | 62.53 | 59.01 |
| Four counting streams, aggregate tok/s | 89.99 | 68.82 | 85.17 | 61.55 |

Decode rate excludes time to first token. Aggregate throughput includes queueing and prompt processing. Maya used its installed precision and cache implementation. Our target retains native BF16 KV and FP32 accumulation. The historical Maya records of 55.0 plain, 83.0 short drafted code and 68.4 drafted reasoning were on earlier runs.

| Cold 131K retrieval and explanation | Native plain | Maya plain | Native DSpark | Maya DSpark |
| --- | ---: | ---: | ---: | ---: |
| Prefill through first token, tok/s | 2191.75 | 2290.07 | 2083.65 | 2147.05 |
| Time to first token, s | 59.81 | 57.25 | 62.92 | 61.06 |
| Decode, tok/s | 42.56 | 46.62 | 53.30 | 55.23 |
| Generated tokens | 57.00 | 56.00 | 57.00 | 50.00 |

## Real repository edit

The prompt contains five files from this repository and asks for a one-line timeout change. A Python syntax-tree comparison checks the complete returned function. Timings include the HTTP path. The [A/B/B/A study](cycle51-prompt-lookup.json) used 128 prefill chunks and returned the same scalar text with and without prompt lookup. The [normal CLI run](cycle48-serving.json) uses its default allocation.

| DSpark workload | Native 128 chunks | Native normal entry | Live Maya | Maya after a tool turn |
| --- | ---: | ---: | ---: | ---: |
| First edit, TTFT (s) | 22.99 | 24.21 | 19.04 | 1.67 |
| Second edit, TTFT (s) | 0.49 | 0.49 | 1.75 | 1.65 |
| Second edit, mean ITL (ms) | 11.70 | 11.64 | 11.75 | 11.43 |
| Second edit, C=1 decode tok/s | 85.49 | 85.89 | 85.09 | 87.52 |
| Two edits, aggregate tok/s | 69.85 | 70.00 | 12.07 | 47.31 |
| Four edits, aggregate tok/s | 87.43 | 85.84 | 12.08 | 12.20 |

Maya’s first two-client edit reused 29,170 tokens for one client and reread the whole prompt for its sibling. After the tool turn, both clients reused 29,170 tokens. On both four-client attempts, two clients reread the entire repository. Native prefix reuse and true per-stream measurements are in the linked results.

## Maya-S, cache capacity and quality

On Maya-S, undrafted warm C=1 coding reached **26.45 tok/s** with seven movable experts per large layer. At 131K, native DSpark generated **26.95 tok/s** versus live Maya DSpark’s **17.02**, with cold TTFT of **121.95 s** versus **70.40 s**. Short Fibonacci measured **36.82** versus **18.55 tok/s** and reasoning plus code **32.28** versus **16.84**. Maya won the repeated C=2 counting benchmark (116.11 aggregate on its third pass versus 65.30 natively). The native staged DSpark server completed the 16K/131K retrieval and tool workloads with at least 5.96 GiB of host RAM available. [Full Maya-S comparison](cycle42-mayas-head-to-head.json) · [Measured cache policy](cycle52-mayas-live-experts.json)

The Mix-128G rig returned the four distinct values 47, 57, 67 and 77 from four separate 1,048,572-token inputs, allowing four output tokens per request. Those short answers did not overlap all four decode streams at the limit. The scheduler did observe four independent streams running together at 983,009 tokens (27.19 aggregate tok/s). Maya-S independently retrieved 47 from one 1,048,572-token input, with 917,444 tokens cached. [Four Mix histories and admission limits](cycle41-four-histories.json) · [Maya-S capacity and output checks](cycle47-mayas-single-miss.json)

At 1,047,960 Mix input tokens and high reasoning effort, the engine retrieved 47, subtracted eight and answered **39**. With 1,047,970 input tokens it generated `return 47 - reserved`, which returned **47, 39, 26 and 0** for the four test arguments. The earlier low-effort subtraction returned the retrieved value of 47. These remain individual quality cases. Native Maya-S produced mean EAR@10 **0.999429** with fixed expert choices and **0.994758** with free routing over all 640 scored positions. The combined scorer emitted its full result before its process-cleanup timeout. [Reasoning, code and numerical results](cycle42-mayas-head-to-head.json)

## Experiment decisions

- Keep immutable 512 KiB chunks for host copies of long BF16 compressed keys and values. Each reused chunk must compare equal word for word. Admission and eviction still charge the complete logical snapshot. At 524K the first C=1/C=2/C=4 branches fell from 2.64/4.01/7.21 to 1.79/2.65/4.08 seconds. Repeated branches fell from 2.80/4.16/7.17 to 1.69/2.43/3.99 seconds. A typical save reused 1,673,527,296 bytes. The live Maya C=1 branches took 275.74 and 280.71 seconds. Its first C=2 and C=4 batches exhausted the bounded cycle, and later repeats of those widths were not measured. [Cycle 44](cycle44-prefix-branches.json)
- Keep one-miss staging for Maya-S scalar IQ3 routing. Warm C1 coding 21.62 to 22.77 tok/s, Fibonacci 18.42 to 19.03, reasoning 20.82 to 21.84, cold-prompt 16K decode 18.10 to 18.78 and 131K decode 17.73 to 18.37. The first short request ran slower after loading (4.75 vs 20.66). One C2 client waited 30.37 s at first use; repeated C2/C4 reached 49.74–52.10 and 91.67–95.93 aggregate. Larger first-token outliers occurred in both arms. The isolated CUDA check was bit-identical, and measured fixed/free EAR@10 on all 640 positions were 0.999429/0.994758. Both local numeric gates passed before the audit command hit its cleanup timeout. Keep the original exact-reference mode. [Cycle 47](cycle47-mayas-single-miss.json)
- Keep the five-row DSpark proposal. The trained head returns accurate probabilities, but at 0.50 cutoff the 131K answer fell from 53.20 to 40.64 tokens/s. At 0.25 it fell from 52.90 to 49.88 for the same 57 tokens. The lower cutoff gave 59.04 versus 58.69 warm coding and 70.35 versus 71.01 reasoning. There was no repeatable gain across the priority workloads that paid for the additional device projection and shorter windows. Both experiments returned all 28 greedy controls identically on each measured startup. [Cycle 49](cycle49-confidence.json)
- Device-owned BF16 indices have one temporary host transfer range per compressor, sized for one entire history. The canonical GPU indices retain disjoint ranges for all four slots. The host-only mode still stores each slot independently. Saving synchronizes before copying each result into the snapshot. Restoring waits before the next reuse. [Cycle 50](cycle50-index-staging.json)
- Use eight rotation slots, including the DMA spare, on the large layers of undrafted Maya-S with the default four device-owned BF16 index slots. Four extra movable experts per qualifying layer use 1.64 GiB more pinned backing than the four-slot policy. The host index change saves 1.875 GiB. The aggregate measured route hit fraction rose from 79.33% to 84.78% and GPU uploads increased from 2.10 to 4.39 GiB through the matched short/retrieval suite. Warm coding rose from 22.81 to 26.45 tok/s, and short reasoning from 21.88 to 24.34. Warm C2 aggregate medians rose from 51.27 to 58.86 and C4 from 94.95 to 104.45 tok/s. Cold 131K decode was nearly unchanged (18.38 to 18.45); TTFT fell from 115.23 to 112.60 s. Keep the smaller allocation for draft or host-only index configurations and the exact reference. [Cycle 52](cycle52-mayas-live-experts.json)

## Three-turn coding sessions

Each session requested a Rust implementation, a revision, and tests. Each server received the same generated repository prefix and generation settings, with a 96-token output cap per turn. Follow-up inputs include the actual preceding reply from that engine. These are workload timings. The separate repository edit above has a syntax-tree correctness check. [Per-session tokens, TTFT, ITL and cache hits](cycle48-serving.json)

| Aggregate end-to-end tok/s | Native plain | Maya plain | Native DSpark | Maya DSpark |
| --- | ---: | ---: | ---: | ---: |
| C=1 | 19.12 | 19.89 | 20.26 | 21.23 |
| C=2 | 31.92 | 20.30 | 29.12 | 20.99 |
| C=4 | 44.93 | 23.09 | 42.88 | 22.88 |
| Invalid tool calls at the 96-token cap | 0 | 11 | 0 | 7 |

## Interactive request during another client’s cold 131K prefill

The short client first warmed a small arithmetic prompt, then sent it again one second after the long request body was sent. The timings below are seconds to the first output on the short client. Each mode has one observed overlap. [Timelines, cache use and returned text](cycle48-serving.json)

| Short answer TTFT (s) | Native plain | Maya plain | Native DSpark | Maya DSpark |
| --- | ---: | ---: | ---: | ---: |
| Alone, warm | 0.00 | 0.03 | 0.00 | 0.03 |
| During 131K prefill | 59.20 | 4.28 | 62.36 | 4.26 |

## Shared 524K history

One server per arm, the same 524K ledger, and a different final question per client. Wall time includes all requests in the batch. Both native arms used 128 prefill chunks and disabled vocabulary sharding to isolate the snapshot implementation. The live Maya comparison used its installed Mix profile with four slots and tensor parallelism of two. [Per-stream timings and completed answers](cycle44-prefix-branches.json)

| Batch wall time (s) | Native original | Native shared chunks | Live Maya |
| --- | ---: | ---: | ---: |
| First C=1 | 2.64 | 1.79 | 275.74 |
| First C=2 | 4.01 | 2.65 | cycle timed out |
| First C=4 | 7.21 | 4.08 | cycle timed out |
| Repeated C=1 | 2.80 | 1.69 | 280.71 |
| Repeated C=2 | 4.16 | 2.43 | not measured |
| Repeated C=4 | 7.17 | 3.99 | not measured |
| C=4 with explanations | 9.10 | 5.84 | not measured |

The live Maya extension to 655,342 tokens reached the 300-second cycle cap. Its near-one-million-token arithmetic could not be measured on this sequence. At 131K, it returned 39 for the subtraction with high reasoning effort and 8 with reasoning disabled.

The shipping binary also served 4 branches of one 1,048,572-token history with four tokens of generation room per request. It returned 44, 45, 46, 47. The least reused prefix had 1,048,562 tokens. The scheduler observed at most 2 running during these short answers. The separate over-limit request received HTTP 400. [Release capacity results](cycle48-serving.json)

Four independent 16K histories went through 2 changes of slot order. The scheduler observed four running decoders, each request reused 16,376–16,390 tokens, and 2 of 2 batches returned every expected number. [Slot replay](cycle50-index-staging.json)

The shipping Mix-128G build scored mean EAR@10 0.999344 with fixed routing and 0.992181 with free routing. [Numerical results and raw stream data](cycle48-serving.json)

---

# Cycle 33 · Exact attention selection on long-context decode

On the same four RTX 3090s, changing only the attention selector improved repeated 131K decode from 38.62 to 39.77 tokens/s. Cold decode rose from 37.37 to 38.22 tokens/s. Short decode measured 50.19 and 50.13 tokens/s. Both builds returned 47 on all four ledger requests and generated 57 tokens each. Live Project Maya reached 46.62 tokens/s on the cold 131K workload.

The new kernel scans scores in 2,048-position tiles. It retains the highest-scoring entries and preserves the original position order, including ties. The production kernel matched a CPU oracle for 21 cases through 1,048,576 scores. In the pinned TensorLean environment, Lean checked the packed count bounds, radix rank update and stable compaction arithmetic. The [release receipt](cycle33-attention-selection.json) and [workload](cycle33-workload.zip) include the comparison and replay.

Nsight Systems also captured the private Maya backend on the same rig. In its 20-delta short trace, the dense matrix-vector kernels took 138.8 ms in total. Its routed gate/up and down kernels took 39.7 and 27.5 ms. At 131K, sparse attention rose from 13.2 to 57.1 ms. These are sums of kernel durations across streams. Maya's routed decode uses Q8_K activations. The native engine retains BF16 activations and FP32 accumulation.

# Cycle 32 · Short prompt reuse and long-context attention

A repeated 48-token coding request reached its first token in 1.28 ms versus 25.37 ms on live Project Maya. Both servers used Mix-128G, four slots and a 1,048,576-token context. The native engine saves the unsampled FP32 logits and the populated KV rows for complete undrafted text prompts of 16–64 tokens. A separate paired run measured 418.83 → 1.18 ms median on six repeats. All 15 paired responses matched the original engine, including changed prompts and different random seeds. The cold prompt took 440 → 436 ms.

| Undrafted serving | This engine | Project Maya |
| --- | ---: | ---: |
| C=1 short decode, tokens/s | 50.09 | 53.03 |
| C=1 mean inter-token interval, ms | 19.96 | 18.86 |
| C=2 aggregate, first / repeated batch, tokens/s | 67.31 / 89.47 | 56.26 / 69.96 |
| C=4 aggregate, first / repeated batch, tokens/s | 103.49 / 133.61 | 77.99 / 91.68 |
| 16K cold prefill / decode, tokens/s | 2,129 / 38.90 | 1,829 / 44.18 |
| 131K cold prefill / decode, tokens/s | 2,456 / 37.64 | 2,290 / 46.62 |

| DSpark serving | This engine | Project Maya |
| --- | ---: | ---: |
| C=1 short code, median tokens/s | 78.17 | 77.00 |
| C=1 reasoning and code, tokens/s | 61.18 | 57.06 |
| C=2 / C=4 counting, aggregate tokens/s | 56.68 / 83.83 | 60.01 / 63.00 |
| 16K cold prefill / decode, tokens/s | 2,035 / 42.48 | 1,737 / 43.55 |
| 131K cold prefill / decode, tokens/s | 2,340 / 49.61 | 2,147 / 55.23 |

The attention index uses 2.50 GiB on its three GPU owners before expert placement. Its keys remain BF16. Host memory still reserves 12.50 GiB for the compressed payload and index staging across the four full slots. In isolation, device indexing raised median repeated 131K decode from 35.91 to 38.52 tokens/s. Moving another 4 GiB of compressed values onto GPU 2 regressed it to 33.84 tokens/s. DS_GGUF_DEVICE_INDEX_KEYS=0 selects the previous host index.

The 640-position decode audit scored 0.999344 fixed-router and 0.992181 free-router EAR@10. All long ledger requests returned 47. The two-turn tool request selected the correct function and returned 47 after receiving its result. The Rust suite, 23 protocol configurations and 32 broken mutations passed. This cycle exercised lengths through 131,099 tokens. The four-slot reservation is a memory measurement.

The [measurement receipt](cycle32-serving.json) contains per-stream timings, cold TTFT, the conditions for each comparison and the measured limits. The [reproduction archive](cycle32-workload.zip) contains the request drivers, raw replies, profiles and checks. The short DSpark lead is small enough for run-to-run variation to reverse it.

# Cycle 31 · Faster C=1 IQ1_S decode on four RTX 3090s

The final kernel shares two native GGUF blocks in each warp shuffle. In a running Mix-128G server it won all 16 paired coding and reasoning comparisons. Median C=1 decode rose from 49.81 to 50.84 tok/s. The median within-pair gain was 2.24% (95% paired bootstrap interval 1.83–2.52%). Every paired response matched. C=2 aggregate throughput moved from 63.59 to 64.22 tok/s on the paired workload.

| Separate private servers, undrafted Mix-128G | Release | Project Maya |
| --- | ---: | ---: |
| C=1 decode, tok/s | 51.65 | 53.26 |
| C=1 inter-token latency, ms | 19.36 | 18.78 |
| C=1 time to first token, ms | 419.9 | 25.5 |
| C=2 aggregate incl. first token, tok/s | 68.95 | 63.29 |
| C=4 aggregate incl. first token, tok/s | 86.56 | 85.17 |

The C=1 comparison used five repeated 48-token coding prompts with 128 output tokens. Maya reused 47 prompt tokens. The release reused zero. Separate C=2 and C=4 numbers use two request batches at each concurrency. Per-stream rates, both Maya runs and the full timing data are in the [receipt](cycle31-resident-decode.json).

Both engines retrieved the ledger value 47 from cold prompts. At 16,411 tokens, prefill ran at 2,163 tok/s for the release and 1,832 for Maya. At 131,099 tokens those rates were 2,498 and 2,294. Release and Maya decode rates were 40.91 and 44.44 tok/s at 16K, and 35.95 and 46.78 at 131K. These are single retrievals. Maya's C=4 batches ranged from 78.30 to 92.04 aggregate tok/s, so the C=4 comparison does not establish a winner.

The release reserved four 1,048,576-token BF16 KV slots (12.50 GiB payload). Decode matched all 2,985,984 captured BF16 words in each memory layout. The fixed-router and free-router decode EAR@10 scores passed their gates. Full-context generation and speculative decoding were not measured in this cycle. [Kernel and TensorLean checks](../docs/knowledge/sm86-kernels-and-audit.md#c1-iq1_s-weight-reads-on-the-four-rtx-3090s) · [Reproduction workload](cycle31-workload.zip)

# Cycle 30 · Real routed IQ1_S accuracy and C=1 expert placement

The wider TensorLean error bound covered all 2,985,984 channel inputs captured across six requests and every Mix-128G IQ1_S layer. The prior bound covered 58.6%. The rebuilt C=1 kernel reproduced every captured BF16 word with both GPU-resident and mixed host/GPU weights. The six-row verifier differed from C=1 in two cells. Both kernels stayed within 0.052579 of the independent reference. The proof allows 0.316 after BF16 storage under its stated input bounds. [Proof, scope and replay](../docs/knowledge/sm86-kernels-and-audit.md#routed-mix-128g-numerical-replay)

Live placement served 98.45% of 81,648 expert reads from VRAM across six 64-token requests. In a graph microbenchmark, selecting staged weights for two or more host-backed experts cut the two-miss gate/up time from 530 to 453 µs. That selection increased the all-resident time from 132 to 144 µs. All six experts were resident on 91.2% of the measured layer calls. We kept the existing serving path. Cycle 25 contains the latest end-to-end speed comparison. [Cycle 30 receipt](cycle30-routed-numerics.json) · [Reproduction workload](cycle30-workload.zip)

# Cycle 29 · Bounded error for native IQ1_S gate/up arithmetic

TensorLean proves a forward absolute error bound for both FP32 accumulation orders. At width 5,120 and SwiGLU limit 10, assume every BF16 activation has magnitude at most 192 and each gate and up sum of absolute products is at most 32. The FP32 output is within 0.05 of the exact real reference, and the stored BF16 is within 0.45. The projection-only bounds also cover larger sums. The theorem assumes the kernel selected the correct operands and routes.

All 2,304 channels of one routed expert in a live Mix-128G request met those conditions. The RTX 3090's largest BF16 error was 0.0016642. Replaying the saved activation in the C=1 and M=6 kernels reproduced the live output bits for that route. [Proof and replay instructions](../docs/knowledge/sm86-kernels-and-audit.md#bounded-fp32-and-bf16-error-for-iq1_s-gateup) · [Receipt](cycle29-bounded-numerics.json)

# Cycle 28 · A finite-input counterexample for both IQ1_S gate/up kernels

TensorLean and the RTX 3090 disprove an unconditional finite numerical error bound. Two finite BF16 activations with cancelling projections produce an exact zero. With the model's clamp of 10, the device stored BF16 NaN in all 13,824 C=1 cells and all 82,944 six-token verification cells. TensorLean traces the cause to FP32 overflow and a subsequent multiplication of negative infinity by zero.

A separate input bounded by one also distinguishes the arithmetic orders on installed Mix-128G weights. At layer 0, expert 0, channel 0, ordered C=1 decode returned zero and reordered six-row verification returned the reference BF16 value `0x9e7c`. Both matched the reference with the cancelling pair removed. Serving performance and generation quality were not measured. [Receipt](cycle28-numerics.json) · [Proofs and device replay](../docs/knowledge/sm86-kernels-and-audit.md#numerical-counterexample-on-sm86)

# Cycle 27 · Whole-entry TensorLean checks for IQ1_S decode and verification

TensorLean translated the complete 1,123-instruction C=1 decode entry and the 3,506-instruction grouped verification entry. Lean checked the lane guards and the arithmetic feeding all 14 output store sites. Four deliberate changes to store guards or addresses failed their checks.

Both kernels executed from entry through return at the model width of 5,120. The last output tile produced the expected four decode cells and 24 six-token verification cells under ideal arithmetic. These are synthetic inputs. Arbitrary-input dot-product equivalence, schedule-independent safety and hardware error bounds remain open. Cycle 25 contains the most recent serving measurements. [Receipt](cycle27-whole-kernels.json) · [Proof scope and replay](../docs/knowledge/sm86-kernels-and-audit.md#verify-the-whole-iq1_s-kernel-entries)

# Cycle 26 · TensorLean verification of compiled SM86 expert kernels

TensorLean checked five finite contracts against CUDA 12.4.131 output in 144 seconds on the CPU. The IQ1_S dot matched the ternary codebook for all 4,096 lookup vectors on an exactly representable eight-element input. The suite also covered block-to-expert routing, codebook indices, token rows during grouped verification, and the complete six-expert reduction entry on boundary cases. All five deliberately broken variants translated and failed their contracts. [Verification receipt](cycle-20261204-125708.json) · [Coverage and replay](../docs/knowledge/sm86-kernels-and-audit.md#check-the-compiled-expert-kernels-with-tensorlean)

At the end of Cycle 26, whole-entry verification of both IQ1_S kernels was open. The frontend stopped at `cvta.global.u64`. This cycle measured correctness only. Cycle 25 below contains the most recent serving measurements.

# Cycle 25 · Live GGUF expert placement on four RTX 3090s

On Mix-128G, live expert placement increased single-request short-code decode from 43.66 to 47.71 tok/s plain and from 73.94 to 78.12 tok/s with greedy DSpark. Project Maya still leads C=1. The preceding same-rig study measured 54.74 tok/s plain and 88.80 tok/s with DSpark on short code. Its greedy reasoning speed depended on the thinking budget. Two unlimited-thinking runs delivered 67.52 and 63.19 tok/s. [Maya study and controls](cycle24-maya-study.json)

## Seeded C=1 and C=2 coding

| Placement | C=1 plain | C=1 greedy DSpark | C=1 sampled DSpark | C=2 plain | C=2 greedy DSpark | C=2 sampled DSpark |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Static | 43.19 | 51.89 | 44.27 | 64.10 | 38.48 | 57.46 |
| Live, separate route copy | 48.36 | 57.77 | 48.79 | 66.58 | 40.19 | 61.38 |
| Live, router writes IDs | 48.98 | 58.25 | 49.07 | 67.30 | 40.58 | 63.08 |
| Live, prefill also reads GPU copies (default) | 49.71 | 58.03 | 49.32 | 68.40 | 41.20 | 64.85 |

C=1 gives median decode tokens/s over three 128-token LRU-cache requests with high reasoning effort and seed 29. C=2 gives median aggregate end-to-end tokens/s over two pairs of distinct 128-token coding prompts. Each placement and draft setting started a fresh server. DSpark labels identify the server setting. The scheduler uses batched target decode while multiple requests are ready and can resume drafting when one remains. The [receipt](cycle25-qualification.json) includes per-stream C=2 throughput, latency, token counts and output hashes.

| C=1 coding metric | Plain | Greedy DSpark | Sampled DSpark |
| --- | ---: | ---: | ---: |
| Static median TTFT (ms) | 424.75 | 462.46 | 463.23 |
| Static mean inter-token time (ms), median response | 23.16 | 19.27 | 22.59 |
| Live median TTFT (ms) | 424.03 | 457.91 | 457.14 |
| Live mean inter-token time (ms), median response | 20.12 | 17.23 | 20.28 |

## Matched greedy workload

| Placement | C=1 short code | C=1 reasoning + code | C=2 counting aggregate | C=4 counting aggregate |
| --- | ---: | ---: | ---: | ---: |
| Static, plain | 43.66 | 43.26 | 62.55 | 89.42 |
| Live, plain | 47.71 | 47.64 | 64.32 | 90.52 |
| Static, DSpark | 73.94 | 57.22 | 64.29 | 76.52 |
| Live, DSpark | 78.12 | 60.89 | 68.41 | 84.24 |

C=1 counts decode tokens/s. C=2 and C=4 count end-to-end tokens/s. Maya's preceding isolated C=2 DSpark counting measurement was 72.79 aggregate tok/s.

## Memory, transfers and quality

Plain served 99.20% of 483,600 observed backbone routes from VRAM, committed 707 promotions and queued 4.65 GiB of uploads. DSpark served 98.63% of 989,280 observed backbone routes from VRAM, committed 923 promotions and queued 6.06 GiB of uploads. These totals include speculative rows that the target evaluated and later rejected. All 40 layers used live placement. With DSpark the pinned expert backing grew from 23.25 to 27.45 GiB. Every Mix-128G server reserved 13,421,772,800 bytes of native BF16 KV for four requests of 1,048,576 tokens including generation.

The shipped build matched 21 of 21 full seeded C=1 and C=2 response texts against static placement. The two intermediate builds matched 19/21 (separate route copy) and 21/21 (router mirror). An additional static/live A/B on the exact same router-mirror executable with the second request submitted 50 ms later matched all ten texts. During a concurrent pair the scheduler can alternate between a single ready request and batched decode.

Decode fixed-router and free-router EAR@10 were 0.999344 and 0.992181, respectively, over 640 positions. Prefill fixed-router and free-router EAR@10 were 0.999554 and 0.993338, respectively, over 640 positions. The original and mirrored SM86 routers each used 99 registers, 48 shared bytes and zero spills. The workspace suite passed 145 tests. All 22 CUDA tests, 22 formal configurations and 30 negative mutations passed.


## Cold long-context retrieval

| Input | Placement | TTFT (s) | Effective prefill (tok/s) | Decode (tok/s) |
| ---: | --- | ---: | ---: | ---: |
| 16,411 | Static (Cycle 23) | 7.95 | 2,064 | 42.16 |
| 16,411 | Live, fixed prefill table | 8.33 | 1,970 | 46.01 |
| 16,411 | Live, published prefill table | 7.89 | 2,080 | 45.95 |
| 131,099 | Static (Cycle 23) | 54.60 | 2,401 | 43.49 |
| 131,099 | Live, fixed prefill table | 58.02 | 2,260 | 48.31 |
| 131,099 | Live, published prefill table | 53.73 | 2,440 | 48.36 |


All six requests retrieved ledger value 47 with zero cached input tokens. Effective prefill is input tokens divided by time to first output. The new 131K run recovered the initial prefill regression and kept the decode gain. Its layer allocations are identical under the final host-memory cap. The earlier 512K/1M retrieval checks were not repeated.

## Maya-S

The larger checkpoint served C=1 short code and reasoning at 29.01 and 23.86 tok/s with greedy DSpark. The three short-code responses delivered 29.01, 29.98, 2.94 tok/s. The slow response took about 32 seconds to decode. Its cause remains open. C=2 and C=4 counting delivered 25.15 and 38.32 aggregate tok/s. Three more C=2 pairs delivered 36.58, 37.61, 38.22 tok/s. Four native 1M slots were reserved. Minimum available host memory was 11.0 GiB. The cache served 82.23% of observed expert routes from VRAM and published 358 promotions. The initial 16-slot cache missed its startup deadline. The default allows four live slots per layer with at least 1 GiB of existing cold backing. Numerical EAR and long retrieval used Mix-128G.

The [replay bundle](cycle25-workload.zip) contains clients, fixtures and bounded commands for the four-GPU rig. The [qualification receipt](cycle25-qualification.json) contains per-request timings, hashes, placement counters and device allocations.

---

# Cycle 24 · How Project Maya achieves its decode speed

On four RTX 3090s, live expert promotion raised Maya's median greedy short-code decode from 46.65 to 54.74 tok/s plain and from 73.80 to 88.80 tok/s with DSpark. Its checkpoint-based confidence cutoffs raised greedy reasoning with DSpark from 54.98 to 72.65 tok/s. These are controlled measurements within Maya. Our serving implementation in this cycle is the Cycle 23 binary.

The [study](../docs/knowledge/project-maya-decode.md) compares the two engines at C=1 and C=2 and explains which mechanisms could transfer to native BF16 serving. The [receipt](cycle24-maya-study.json) includes individual timings, token hashes, per-GPU startup allocations, and the route replay. The [workload](cycle24-maya-workload.zip) reproduces the experiments.

---

# Cycle 23 · C=1 decode profiling on four RTX 3090s

Interleaving work across six selected IQ1_S experts raised matched greedy C=1 decode from 72.52 to 73.81 tokens/s on short code and from 56.15 to 57.02 on reasoning. The high-effort seeded C=1 workload improved on two fresh starts in both greedy and sampled modes. C=2 remained close to its previous throughput. The engine still trails Project Maya at C=1.

## Real serving on Mix-128G

| Build | C=1 plain | C=1 greedy DSpark | C=1 sampled DSpark | C=2 greedy aggregate | C=2 sampled aggregate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cycle 22 baseline | 42.70 | 51.09 | 43.74 | 38.12 | 56.60 |
| Two-block unroll | 41.51 | 49.37 | 42.29 | 37.12 | 54.74 |
| Interleaved experts | 43.12 | 51.83 | 44.24 | 37.95 | 56.63 |
| Interleaved experts, fresh start | 42.76 | 51.87 | 44.31 | 38.34 | 57.36 |
| Cycle 22 baseline, fresh start | 42.61 | 51.16 | 43.63 | 38.07 | 56.57 |

C=1 gives median decode tokens/s over three 128-token high-effort LRU-cache requests with seed 29. C=2 includes first-token latency and queueing, with two repetitions of the same pair of 128-token coding requests. Each build and drafter setting started its own server. C=2 used the normal four-slot scheduler. The [receipt](cycle23-qualification.json) includes each response's output hash, token usage, TTFT, per-stream decode rate, derived mean inter-token interval, cold/hot expert placement and allocated KV. The long-context results use cold input tokens divided by time to first output as the effective prefill rate. The earlier matched Maya workloads follow below.

## Matched Maya workload

| Build | Short code, C=1 | Reasoning + code, C=1 | Counting, C=2 aggregate | Counting, C=4 aggregate |
| --- | ---: | ---: | ---: | ---: |
| Cycle 22 baseline | 72.52 | 56.15 | 63.42 | 75.42 |
| Interleaved experts | 73.81 | 57.02 | 63.83 | 75.84 |
| Project Maya, preceding cycle | 81.99 | 67.98 | 63.95 | 65.90 |

Both engine builds used greedy DSpark and normal deployment defaults. Maya's row comes from the previous isolated head-to-head on the same machine and prompts. The first two columns are decode tokens/s. Counting includes queue and prefill time. The C=2 reasoning pair and the counting pair are different workloads.

All 22 CUDA tests passed. Over 640 teacher-forced decode positions, fixed-router EAR@10 was 0.999344 and free-router EAR@10 was 0.992181. All 34 seeded responses across two starts of the interleaved build matched the original in text and output length. At 16K and 131K, a fresh server retrieved ledger value 47 with zero cached tokens. The long-context run used the same 128-chunk prefill setting and inputs as the previous head-to-head.

| Cold input tokens | TTFT (s) | Effective prefill (tok/s) | Decode (tok/s) | Output tokens |
| ---: | ---: | ---: | ---: | ---: |
| 16,411 | 7.95 | 2,064 | 42.16 | 59 |
| 131,099 | 54.60 | 2,401 | 43.49 | 57 |

## Measured bottlenecks

| Cycle 22 baseline, traced | Decode wall (ms) | IQ1_S gate/up, summed across GPUs (ms) | Only peer copies active (ms) | All four GPUs idle (ms) |
| --- | ---: | ---: | ---: | ---: |
| Plain | 3011.95 | 700.86 | 2.17 | 42.53 |
| Greedy DSpark | 2591.92 | 1276.62 | 4.16 | 107.51 |
| Sampled DSpark | 3063.16 | 1540.85 | 5.09 | 142.16 |

The gate/up projection ranked first in all three modes, at 22–23% of summed kernel time after rounding. GPU times can overlap. In the greedy and sampled verifier, 38.62 ms of host Engram receive time per request coincided with only 1.97 and 2.03 ms of fully idle GPU time. In plain decode the GPU flag wait ran alone for 11.41 ms across 127 token intervals.

The six-expert Nsight Compute fixture uses the production gate/up kernel and synthetic IQ1_S blocks. All six experts resident averaged 94.72 µs on the shipped kernel. Moving one expert to mapped host memory raised this to 543.61 µs, with 6.44 MB of PCIe reads per profiled launch. Unrolling two weight blocks raised register usage from 48 to 52 and the all-resident mean to 97.12 µs. Interleaving experts across channel tiles measured 98.78 µs resident and 448.50 µs with one mapped expert. All variants had zero register spills and the same fixture output digest.

In the real traces, gate/up launches longer than 300 µs accounted for 35–38% of gate/up time. Individual real launches were not tagged with their expert placement. The verifier joined concurrent stages after each wave. The median gap between the first and last stage to finish was 1.64 ms greedy and 1.55 ms sampled. When all four stages ran together, GPU 0 or 1 finished last in 94 of 98 greedy waves and 127 of 134 sampled waves. Work on other GPUs overlapped those gaps.

I also replayed the exact router IDs from 640 saved teacher-forced continuation positions in five domains against this cycle's per-layer placement. The Mix-128G metadata confirms every expert within a given layer takes the same number of bytes. Reserving the eight lowest-ranked resident expert slots in each layer for least-recently-used replacement preserves the weight and KV budgets. In the offline replay, plain placement misses fell from 8,615 to 1,479 of 153,600 selections (5.61% to 0.96%). DSpark placement misses fell from 12,962 to 2,781 (8.44% to 1.81%). Uploading native weights on each such miss would move 15.5 and 29.0 MiB per teacher token respectively across the four GPUs. These are single-history target routes on a different workload. Speculative rows, concurrent requests, transfer completion and graph synchronization need a live test.

I recommend testing an eight-slot, per-layer expert cache on the live four-GPU pipeline. Use the existing VRAM weight allocation, measure promotion bytes and exposed transfer time, and compare the same C=1 and C=2 prompts with static placement. GPUs 0 and 1 are the first places to inspect.

The [replay archive](cycle23-profiling-workload.zip) contains the client, profiler commands, SQL analysis and isolated experiment patches. The [machine-readable receipt](cycle23-qualification.json) contains the raw measurements and checksums. All serving runs used native BF16 KV, with 13,421,772,800 bytes allocated for four slots of 1,048,576 tokens each including generation.

---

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
