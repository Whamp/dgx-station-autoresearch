# Agent coding eval results

Newest first. Score is hidden tests passed. Wall time is from the start of an agent session to its final reply.

## 2026-12-10: full 9-task Pi eval at C=4 on Maya-S, combined build (`9106b5a`)

Receipt: [`runs/2026-12-10-c4-bundle9-maya-s-9106b5a.json`](runs/2026-12-10-c4-bundle9-maya-s-9106b5a.json). `run_pack.py --pack bundle9 --concurrency 4 --url http://127.0.0.1:8002`, Pi provider `server60-ds`, thinking `high` (effort 75, unchanged by the effort-level change), temperature 1.0. Server: `ds serve --engine rig --max-num-seqs 8 --max-context 256k`, Maya-S, DSpark loaded, packed KV, no other clients.

| Run | Hidden tests | Wall | Task-min | Requests | Output tokens | Cache % | Mean task tok/s | Aggregate tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Maya-S `9106b5a`, C=4 | 215/215 | 17.4 min | 67.6 | 81 | 69,777 | 96.3% | 17.2 | 67.0 |
| Mix-128G `9305661`, C=4 (2026-12-07) | 215/215 | 50.0 min | 182.6 | — | 356,699 | 97.6% | 32.6 | 118.8 |

- Every task passed. This is the first full Pi eval on Maya-S, so there is no same-checkpoint baseline.
- The Mix-128G row is context, not a comparison. Maya-S wrote about one fifth as many output tokens for the same tasks, so it finished about three times sooner even though it decodes each token more slowly.
- The per-task rate (17.2 tok/s) includes long single-request reasoning turns that ran beside three other agents, so it sits below the sweep's C=4 per-stream rate (23–25 tok/s).
- No watchdog kills, no server errors.

## 2026-12-10: combined build after the six-agent wave, against the 2026-12-09 sweep (`9106b5a`)

Receipt: [`runs/2026-12-10-maya-s-combined-build-sweep.json`](runs/2026-12-10-maya-s-combined-build-sweep.json). Same driver and prompts as the [2026-12-09 context sweep](#2026-12-09-context-sweep-c12468-at-256k512k1m-dspark-on-and-off-5a3c978) at `5a3c978`, Maya-S, DSpark loaded, fresh server per configuration, each phase inside `./scripts/run_test_cycle.sh`. The build has every change from 2026-12-09 and 2026-12-10: plain-text tool-call recovery, the optional thinking budget (off), Maya's reasoning-effort levels, `O_DIRECT` NVMe snapshot writes, the BF16 Engram projection, on-demand host KV pinning and packed reference-precision KV.

Aggregate decode tok/s and median time to first token:

| Workload | 256K × 8 before | 256K × 8 now | 1M × 4 before | 1M × 4 now |
|---|---|---|---|---|
| C=1 short code (96 out) | 61.5 · 0.82 s | 64.3 · 0.87 s | 54.9 · 0.87 s | 63.8 · 0.88 s |
| C=1 reasoning (256 out) | 49.4 · 1.18 s | 47.0 · 1.23 s | 5.8 · 1.23 s | 49.0 · 1.18 s |
| C=1 cold 22K agent turn | 49.2 · 5.1 s | 53.3 · 5.0 s | 47.3 · 28.9 s | 48.5 · 5.1 s |
| C=1 warm agent turn | 49.1 · 0.12 s | 55.5 · 0.10 s | 49.5 · 29.1 s | 54.4 · 0.10 s |
| C=2 agent | 58.2 · 0.26 s | 58.1 · 0.25 s | 17.1 · 46.7 s | 58.1 · 0.17 s |
| C=4 agent | 92.1 · 0.44 s | 94.1 · 0.43 s | 13.2 · 81.9 s | 91.7 · 0.32 s |
| C=6 agent | 101.2 · 0.57 s | 101.6 · 0.54 s | — | — |
| C=8 agent | 120.8 · 0.75 s | 122.0 · 0.71 s | — | — |
| C=4 short counting, waves 2–6 on a fresh server | 66.5 (one wave) | 68.2–70.0 | 65.4 (one wave) | 68.8–69.6 |
| C=1 cold 16K | 38.8 · 9.9 s | 41.1 · 10.2 s | — | — |
| C=1 cold 131K retrieval | 41.1 · 72 s, answer 47 | 39.3 · 87 s, answer 47 | 40.5 · 72 s, answer 47 | 41.7 · 77 s, answer 47 |

Findings:

- At 256K × 8, every workload matches or beats the baseline within run-to-run noise. Warm C=1 agent turns are 13% faster.
- 1M × 4 is fixed for agent work. Concurrent agent turns ran at 13–17 tok/s with 47–82 s to first token, because pinned KV left too little RAM for the prefix cache. They now run at the 256K speed with 0.2–0.3 s to first token.
- The first C=4 short wave after a server starts is slow: 43.7 and 23.4 tok/s in the sweep, and 26.6 and 7.2 tok/s on the repeat servers. The next five waves run at 68–70 tok/s at both contexts. This is the first decode step without drafting that serves several rows. The decode-breakdown agent saw the same one-time stall (first plain decode step 19 s). It is a warm-up cost, not a regression. The cause is not yet found.
- The 131K prompt took 87 s to first token at 256K against 72 s before. Each is one sample; not repeated.
- Memory: at 256K × 8, host RAM available at boot is 17.0 GiB and pinned KV 0.13 GiB; at the end of the sweep 6.0 GiB and 1.03 GiB. At 1M × 4, 14.8 GiB at boot. Expert VRAM hit rate is 84.6% at 256K and 81.9% at 1M.
- Not measured: Mix-128G, DSpark off, 512K, 1M × 8.

## 2026-12-10: reference KV precision stored as packed FP4, now the default (`658f335`, default in `fd7e078`)

Receipt: [`runs/2026-12-10-maya-s-reference-kv-format.json`](runs/2026-12-10-maya-s-reference-kv-format.json). Same driver and prompts as the 2026-12-09 context sweep, each phase inside `./scripts/run_test_cycle.sh`, Maya-S, DSpark loaded. BF16 and packed ran on the same binary.

The engine now rounds compressed KV rows and index keys as DeepSeek-V4.1's reference does and stores the FP4 codes and scales: 288 bytes per KV row and 68 bytes per index key. The window is rounded to FP8 values but still stored in BF16. `DS_GGUF_KV_FORMAT=bf16` keeps the old unrounded state.

**Quality.** Fixed-router EAR@10 is 0.9926 (gate 0.99) and end-to-end EAR@10 is 0.9747 (gate 0.97) over 640 decode positions. On the exact path, packed and rounded-BF16 logits are identical. Both prefix-restore bit-exact tests pass (RAM and NVMe). The 131K ledger prompt at 1M × 4 answered 47 in both packed runs. A C=1 `bench_coding` turn made three valid tool calls and continued from their results.

**Memory.** KV costs 890 bytes per token instead of 3,200. At 1M × 4 the measured reservation fell from 13.50 GiB to 3.74 GiB: 8.1 GiB less pinned host RAM and 2.6 GiB less GPU memory. The loader placed 762 more experts in GPU memory. Host RAM available at boot rose from 5.3 to 13.0 GB at 1M × 4 and from 10.8 to 16.4 GB at 256K × 8.

| Configuration | BF16 | Packed |
|---|---|---|
| 256K × 8, C=1 agent turns (tok/s) | 51.0 / 49.2 / 57.2 | 50.3 / 50.9 / 55.0 |
| 256K × 8, C=4 / C=8 agent aggregate (tok/s) | 94.6 / 117.9 | 96.5 / 118.7 |
| 256K × 8, repeat: C=4 / C=8 agent aggregate | 93.7 / 121.4 | 94.6 / 116.5 |
| 1M × 4, C=1 short code (tok/s) | 51.0 / 54.8 / 52.0 | 54.1 / 62.3 / 61.1 |
| 1M × 4, C=4 short count (tok/s) | 15.6 | 67.0 |
| 1M × 4, 131K retrieval | did not finish in 285 s | 47, TTFT 74 s |
| 512K × 8, C=4 / C=8 agent aggregate | 86.7 / 101.4 (rev `1a2f927`) | 94.5 / 122.5 |
| 1M × 8 | does not fit (~25 GiB pinned KV) | boots; C=8 agent 109.4 tok/s |

Findings:

- The packed format passes every gate, so it is the default. The 256K speeds match within run-to-run noise. At 1M it is faster because BF16 leaves too little host RAM.
- 1M × 8 now fits.
- After the 131K prompt at 1M × 4, a pre-existing NVMe-tier stall appears. The 5.5 GB 131K snapshot stays in RAM. When RAM later falls below the 6 GiB reserve, the next snapshot save moves it to NVMe inside the engine step at about 17 MB/s. One turn waited 173 s for its first token. BF16 at 1M is slow in the same phases for another reason: it writes every snapshot to disk. The row format does not cause this. The NVMe tier needs a follow-up.
- Not measured: Mix-128G, FP8 storage of the window ring, DFly2 with packed rows (it requires `bf16`), a clean C=4 short-count repeat series, and prompts longer than 131K.
- Later check against the hosted DeepSeek model (quantization-quality canary, external EAR@10): packed KV scores slightly lower on 8 of 9 samples. Maya-S on one build (`0e7c2c9`): 0.9372 packed vs 0.9398 `bf16` over 2 × 8K and 1 × 32K samples, with 9 of 384 top-1 flips against 4. Mix-128G: 0.8802 packed on `b4388ab` vs 0.8835 `bf16` on `38c40db`, 5 of 6 samples lower; the two builds differ, so this pair is not a clean comparison. The loss is small (about 0.003) and inside the canary tolerance of 0.03, but it is consistent.

## 2026-12-10: host KV pinned on demand (`feat/on-demand-kv-host-pinning`)

Receipt: [`runs/2026-12-10-maya-s-kv-host-pinning.json`](runs/2026-12-10-maya-s-kv-host-pinning.json). Design and register-latency measurements: [Host KV pinned on demand](../../docs/knowledge/memory-and-expert-residency.md#host-kv-pinned-on-demand).

Each slot's compressed KV in host RAM used to be pinned for the full context at load: 5 GiB at 8 × 256K, 10 GiB at 8 × 512K, and 20 GiB at 8 × 1M, which did not fit. It is now pinned in 32 MiB chunks as admitted requests need it. Same driver, prompts and sampling as the sweeps below, DSpark on, a fresh server per configuration, each phase inside `./scripts/run_test_cycle.sh`.

**Parity.** The RAM and NVMe post-decode snapshot tests pass bit for bit with on-demand and with eager pinning, with the same numbers as the NVMe-tier receipt. The scheduler prefix-cache parity test also passes.

**Agent turns**, aggregate decode tok/s (per-stream median) · median TTFT. "Before" for 512K and 1M is the NVMe-tier receipt (`1a2f927`), where 1M allowed only 4 slots.

| Context × slots | C | Before | On-demand pinning |
|---|---|---|---|
| 256K × 8 (`main` rerun) | 1 | 48.1 (47.6) · 0.11 s | 52.9 (54.0) · 0.12 s |
| 256K × 8 | 2 | 57.2 (29.1) · 0.25 s | 56.2 (28.8) · 0.29 s |
| 256K × 8 | 4 | 91.8 (23.6) · 0.48 s | 94.7 (24.2) · 0.45 s |
| 256K × 8 | 6 | 80.5 (15.4) · 0.66 s | 97.8 (16.8) · 0.57 s |
| 256K × 8 | 8 | 110.5 (14.7) · 1.52 s | 123.7 (16.0) · 0.91 s |
| 512K × 8 | 1 | 50.1 (50.1) · 0.27 s | 47.1 (46.0) · 0.12 s |
| 512K × 8 | 2 | 57.4 (29.2) · 0.30 s | 52.3 (27.4) · 0.27 s |
| 512K × 8 | 4 | 86.7 (22.4) · 0.74 s | 88.3 (22.5) · 0.45 s |
| 512K × 8 | 6 | 86.9 (14.9) · 1.00 s | 91.2 (15.6) · 0.64 s |
| 512K × 8 | 8 | 101.4 (13.2) · 1.4 s | 102.9 (13.3) · 0.87 s |
| 1M × 4 → 1M × 6 | 1 | 49.3 (49.3) · 0.30 s | 47.9 (49.5) · 0.12 s |
| 1M × 4 → 1M × 6 | 2 | 54.7 (28.3) · 0.32 s | 49.1 (25.0) · 0.20 s |
| 1M × 4 → 1M × 6 | 4 | 85.8 (22.0) · 0.78 s | 82.0 (21.0) · 0.40 s |
| 1M × 6 | 6 | not possible (host RAM) | 80.1 (13.7) · 0.58 s |
| 1M × 8 | 1–8 | not possible (host RAM) | failed: GPU out of memory in 22K prefill |

Pinned KV stayed at 1.0 GiB in every agent run (0.75 GiB with 6 slots). Available RAM after the agent phases was 9.7 GiB at 256K (`main`: 6.0), 10.6 GiB at 512K (before: 5.3), and 10.2 GiB at 1M × 6 (1M × 4 before: 4.3). An eager-pinning run of the branch at 256K (`DS_GGUF_EAGER_KV=1`, registered 4 KiB pages) matched `main`'s `cudaHostAlloc` buffers: C=4 94.6, C=8 120.3 tok/s. Short-prompt decode was unchanged (C=1 fib median 61.0 branch vs 61.8 `main` at 256K).

Findings:

- At 256K, the daily configuration, decode and TTFT match `main` within noise. `main` had one slow C=6 wave and one slow C=8 wave, so do not read the C=6 and C=8 gaps as a speed-up.
- At 512K the prefix cache now fits in RAM again. TTFT at C=4 to C=8 fell by about 40% with unchanged decode.
- 1M now fits 6 slots, and every agent wave there completed, 100% cached.
- 1M × 8 loads, but its 22K prefills run out of GPU memory. Host RAM is not the limit. The GPU index keys grow with slots × context (7.5 GiB at 8 × 1M), and each GPU is left with about 0.4 GiB free. After the error the CUDA context stays broken, and `/health` keeps saying ok. At 1M × 6, a burst of six requests without `max_output_tokens` right after load also hit GPU out-of-memory errors. A second burst completed, with two requests waiting until idle slots were released.
- A request without `max_output_tokens` reserves its whole slot. At 1M that pins 2.5 GiB in about 1.6 s, and every running stream stalls for that time, once per slot.

Not measured: 1M × 4 on the branch, the Pi agent eval, 131K retrieval quality (the arithmetic is unchanged and the parity tests are bit-exact), and NVMe spill counts.

## 2026-12-10: write NVMe prefix spills with O_DIRECT; C=8 at the RAM reserve +13%

Receipt: [`runs/2026-12-09-maya-s-decode-breakdown/receipt-phase2-odirect.json`](runs/2026-12-09-maya-s-decode-breakdown/receipt-phase2-odirect.json). Baseline: the decode breakdown below, which found prefix snapshot saves to be the largest end-to-end decode cost.

**Cause.** When host RAM reaches the 6 GiB prefix reserve, the engine moves older snapshots and new window blocks to NVMe. Those writes were buffered. Every page a buffered write puts in the page cache must first be reclaimed, and on this host almost all memory is pinned. One 918 MB spill took 26.7 s (34 MB/s). During it, the engine thread used 27.4 s of kernel time and no user time, and the kernel's direct-reclaim counter rose about 300 per second. Every active stream waited. `malloc_trim` took only 4.6 ms.

**Change.** `PrefixDisk::write` now opens each spill file a second time with `O_DIRECT` and copies the parts through a 4 MiB page-aligned staging buffer. It pads the last page and then cuts the file back to its exact length. If a file system refuses `O_DIRECT`, the old buffered write runs. Stored bytes and file layout are unchanged. A `dd` check showed that direct writes leave almost nothing in the page cache on both the btrfs model drive and the home drive.

**Result.** The same 918 MB spill now takes 0.37 s. A 5.6 MB window-block file takes 2–4 ms instead of 70–220 ms. A back-to-back comparison ran both servers in one GPU window with the same waves (aggregate decode tok/s):

| | Baseline (`703a77e`) | O_DIRECT |
|---|---|---|
| C=1 | 53.0, 55.5 | 53.0, 55.5 |
| C=4 | 92.0, 96.0 | 93.8, 95.8 |
| C=8, six waves | 118.0, 120.4, 87.6, 109.5, 108.6, 108.8 | 122.5, 115.4, 117.5, 115.1, 118.7, 116.1 |
| C=8 waves 3–6 (cache at the reserve) | mean 103.6, slowest stream 11.2 | mean 116.8, slowest stream 15.0 |
| Time in 66 snapshot saves | 16.7 s, longest 6.0 s | 5.8 s, longest 0.5 s |

The baseline's stalls vary with memory state: earlier sessions saw single saves of 12–33 s, and one C=8 wave fell to 36 tok/s.

**Gates.** The four-GPU NVMe parity test (`rig_post_decode_snapshot_from_nvme_matches_fresh_prefill_logits_bit_exact`) passes on the new build. The prefix unit tests pass, including a new one that crosses a staging flush and a padded last page. Clippy is clean. Workspace CPU tests pass except one Mix-128G checkpoint test, which needs the `models/` link on Mix-128G.

**Still open.** A move of a 1 GB snapshot still blocks the engine for about 0.4 s on this drive, or about 1.8 s on the btrfs model drive. Moving spills to a background thread would remove that. Restores from disk still use buffered reads. A separate first-use stall also remains: the first plain one-row decode step of a server run took 19.1 s, mostly kernel time, with no reclaim and no spill. Its cause is not established. Not measured: Mix-128G, 512K and 1M, and DSpark off.

## 2026-12-09: where Maya-S decode time goes at C=1/4/8 (`703a77e`, measurement only)

Receipt: [`runs/2026-12-09-maya-s-decode-breakdown/receipt-phase1.json`](runs/2026-12-09-maya-s-decode-breakdown/receipt-phase1.json). Scripts are in the same folder. Setup: Maya-S, `--max-context 256k --max-num-seqs 8`, DSpark on, the 22K Pi cuts from the context sweep, temperature 1.0, 384 output tokens, every wave inside `./scripts/run_test_cycle.sh`, port 18103, no other GPU users.

**Clean waves** (two sessions, no profiler). Aggregate decode tok/s, per-stream median in brackets.

| C | Session 3 | Session 4 |
|---|---|---|
| 1 | 53.1, 55.7 | 53.0, 55.5 |
| 4 | 92.0 (23.5), 96.7 (24.8) | 93.0 (23.8), 93.2 (24.0) |
| 8 | 56.5 (13.5), 88.6 (13.4) | 116.9 (15.1), 36.2 (14.4; slowest stream 4.6) |

**The largest end-to-end cost is the post-decode prefix snapshot, not a kernel.** Each 22K snapshot holds about 1.04 GB of host RAM, mostly 128-token window blocks. After about 30 saves, available RAM reaches the 6 GiB prefix reserve. Each later save then blocks the engine thread for 12–33 s, while it moves older snapshots to NVMe and writes the new one there. In session 4 these saves took 36.6% of the traced engine time, and the second C=8 wave fell from 116.9 to 36.2 tok/s. The debug log shows `window_drain_us` of 32.8 s, 12.2 s, 7.2 s and 18.7 s. During the stalls, the engine thread stayed in the running state, the kernel's direct-reclaim stall counter (`allocstall`) rose about 300 per second, and dirty pages grew only about 10 MB/s. The C=8 regression against the context sweep (120.8 tok/s) comes from these stalls. Not established: whether the time is spent in kernel reclaim or in user space, because `perf` and root tracing are not available.

**Kernel time per layer pass, C=1 with DSpark** (Nsight Systems, all streams, µs). The PCIe stage copy runs on a side stream while the VRAM experts compute.

| GPU | Dense Q8_0 | PCIe stage copy | VRAM experts | Cold experts | Attention | HC/norm | Router | Passes with a copy | Exposed PCIe wait, mean (median) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 282 | 274 | 177 | 54 | 52 | 51 | 11 | 59% | 229 (10) |
| 1 | 277 | 276 | 165 | 55 | 52 | 51 | 11 | 57% | 232 (10) |
| 2 | 258 | 171 | 166 | 38 | 60 | 51 | 11 | 49% | 143 (9) |
| 3 | 357 | 270 | 168 | 50 | 54 | 51 | 10 | 50% | 229 (10) |

At C=8 (two-row microbatches, tail of a wave) 81–95% of passes copy a cold expert. The copy takes 870–1,130 µs, the exposed wait averages 455–785 µs, and the VRAM experts take 273–295 µs. At C=8 the VRAM expert compute is therefore hidden behind PCIe on most passes. Step trace p50: one C=4 step (four one-row microbatches) 10.0 ms, one C=8 step 15.6 ms, one C=1 DSpark verify step (6 rows) 58.3 ms.

**Kernel efficiency** (GPU 0, VRAM-resident experts, L2 defeated; `ncu` single launch).

| Kernel | Rows | µs | Weight GB/s (of 936) | Notes |
|---|---|---|---|---|
| IQ2_XXS w13 + IQ3_XXS w2, 6 experts | 1 | 159.5 | 399 | w13: DRAM 39%, issue 66%, LSU pipe 77%, occupancy 59%, 8.7 instructions per weight |
| same | 2 | 315.4 | 403 | w13 DRAM 42%, w2 DRAM 60% |
| grouped IQ kernel | 3 / 4 / 6 | 892 / 1,048 / 1,632 | 214 / 243 / 234 | used for 3–8 rows |
| IQ2_S w13 + IQ3_S w2 (layer 1) | 1 / 2 | 161 / 356 | 470 / 425 | |
| Q8_0 `attn_q_b` | 1 / 2 | 53.4 / 62.5 | 835 / 713 | DRAM 91% at 1 row |
| Q8_0 `attn_output_b` | 1 / 2 | 58.0 / 56.6 | 768 / 788 | |
| Q8_0 shared expert, `attn_q_a` | 1 | 18.2, 17.9, 12.8 | 687, 701, 543 | |

The IQ expert kernels are limited by instruction issue and the load/store pipe (warp shuffles and codebook loads), not by DRAM. The static SASS audit finds no spills in the Maya-S decode kernels. Dense Q8_0 is already near the bandwidth limit.

**What this means for optimization.** Faster VRAM expert kernels help only on passes without a cold-expert copy: about 45% of C=1 passes and 5–19% of C=8 passes. A bit-exact cut in instructions per weight could save about 20–40 µs on such a pass. Larger gains (tensor-core MMA on the codebook values) change summation order and need the EAR gate. The PCIe-side costs are larger at C≥4. Possible next steps: prefetch layer L+1's cold experts from layer L's router input (exact, but needs a hit-rate measurement and ring protocol changes); more VRAM for experts; and expert de-duplication across the six DSpark verify rows (external note `moe/unique-expert-dedup-token-grouping.md` measured 20.9 distinct experts for 36 routes).

Not measured: a DSpark-off C=1 breakdown, a C=4 Nsight trace (the window missed the wave), indexer host-KV reads and Engram wait as separate numbers, clean per-GPU pipeline bubbles, and Mix-128G.

## 2026-12-09: Maya-S Engram cost breakdown and a faster Engram projection in prefill (`14cecd5`, `868fc32`)

Receipt: [`runs/2026-12-09-maya-s-engram-profile.json`](runs/2026-12-09-maya-s-engram-profile.json). Scripts: [`runs/2026-12-09-maya-s-engram-profile/`](runs/2026-12-09-maya-s-engram-profile/). Settings: `gargantua`, Maya-S, `--max-context 256k --max-num-seqs 8`, DSpark on, temperature 0. The page cache was dropped before every server boot. Prompts were salted so `cached_tokens` was 0. Every phase ran through `./scripts/run_test_cycle.sh --command` under the exclusive GPU lock.

**Engram is not a prefill or decode bottleneck.** The Engram worker gathers each 1,024-token segment of both tables on its own thread while the GPUs work. On the first cold 22K prompt after a page-cache drop, it read 3.2 GB from NVMe (807K reads, 788K major page faults) and took about 125 ms per segment per table. GPU 0 needs about 980 ms per segment, so the worker stays ahead. GPU 0 waited for Engram rows for 36 ms in total (0.13% of the 28.25 s TTFT). A second 22K prompt with the same rows already mapped ran 0.16 s faster. Hashing costs 0.28 ms per segment on one thread. In decode, one gather takes 0.4 ms at C=1 and 0.7 ms at C=8, and GPU 0 waits about 0.14 ms per 1-row step. With about 6 GiB of RAM free, 42% (C=1) to 72% (C=8) of decode rows still came from NVMe, but they stay mostly overlapped.

**Where GPU 0's 982 ms per segment goes (22K, steady state).** Routed MoE is 89% of GPU 0's time. Layers 0–3 spend 96–117 ms each in routed MoE, against about 70–77 ms on GPU 1's layers. Layer 0 costs 105 ms (100 ms routed MoE). Its larger first-segment cost (188 ms) is a one-time 85 ms dense step on the first request after boot. Layer 1 costs 147 ms: 117 ms routed MoE, 25 ms Engram projection (`engram.wkv` plus the gate), and 0.01 ms Engram wait. At 131K the ledger prompt is repetitive, and GPU 2 is the slowest stage (454 ms) instead of GPU 0 (370 ms).

**Kept: Engram `wkv` projection on the dense BF16 path (`868fc32`).** It was the only dense prefill projection still on the exact tiled kernel. It now uses the same approved BF16-weight cuBLASLt path as the others from 256 rows. `DS_GGUF_EXACT_REF=1` still selects the exact kernel.

| | Base `14cecd5` | Candidate `868fc32` |
|---|---|---|
| Engram projection per segment, layers 1 and 14 | 25.0 ms | 4.6 ms |
| GPU 0 / GPU 1 steady stage per segment | 982 / 815 ms | 957 / 794 ms |
| Cold 22K TTFT, unprofiled (page-cache cold, then warm) | 28.24 s, 28.00 s | 27.68 s, 27.42 s |
| Cold 22K TTFT, profiled | 28.25 s, 28.09 s | 27.84 s, 27.60 s |
| Prefill-scope EAR@10 vs exact reference, fixed / free router | 0.998031 / 0.983838 | 0.997987 / 0.982478 |

- Quality: both gates pass (fixed `>= 0.99`, free `>= 0.97`). Only the needle prompt changes, because the other calibration prompts stay below 256 rows. Needle free-router EAR@10 fell from `0.972015` to `0.965214`; the 640-position mean passes. The 131K ledger retrieval still answers 47. **The change is not bit-exact by default.**
- Unexplained slowdown, both binaries: on each server the third 22K request (base 93.3 s, candidate 31.8 s) and the 131K request (base timed out at 285 s, candidate 274 s, against 92 s in the profiled baseline run) ran far slower. NVMe traffic was normal in those windows, so it is not Engram. The cause is not established.
- **Not measured:** decode with the candidate (the change only affects prefill rows `>= 256`), Mix-128G, decode- and verify-scope EAR, a clean cold 131K A/B.

**Ranked options for the remaining GPU 0 gap**, none built:
1. Routed MoE on GPU 0. It is about 85 ms per segment over GPU 1, from more VRAM misses on layers 0–3. Cold-expert placement or VRAM budget across GPUs is the main lever.
2. Layer split. Moving layer 9 to GPU 1 and layer 19 to GPU 2 would balance 22K (about 9% faster steady stage), but GPU 2 is already the slowest stage at 131K. The ten-layers-per-GPU split is part of the hardware contract.
3. Engram host side (prefetching the next batch's rows, `MADV_WILLNEED` queue depth, deduplicating rows per chunk as in dsx's [engram-prefill-chunk-dedup-and-prefetch](https://github.com/lxe/inference-optimization) note, or `O_DIRECT`): at most 36 ms per cold 22K prompt here, so not worth the complexity now. It would matter only if GPU 0 became about 4× faster per segment.

## 2026-12-09: the server recovers tool calls the model wrote as plain text (branch `fix/recover-plain-text-tool-calls`)

In the runs below, DeepSeek-V4.1 three times wrote a tool call as plain text instead of a `<｜DSML｜ calls>` block. The server returned no function call, so Pi took the reply as a final answer: two agent sessions ended on turn 1, and one 19,072-token replay reply was wasted. Each slip used a different made-up format:

| Where | What the model wrote |
|---|---|
| Maya, C=1, `cron_next` turn 1 (107 tokens) | `<read>` with a `<path>` child, then `<bash>` with a `<command>` child, then a stray `</read>` |
| Native, C=2, `cron_next` turn 1 (227 tokens) | `<bash_k2_INPUT>` around three JSON strings such as `"{\"tool\":\"bash\",…,\"arguments\":{\"command\":…}"`, each missing its outer `}`, which follows the string |
| Maya chat replay, `cron_next` cut (19,072 tokens) | `<tool call:write path="…">` and a file, stray closers, a paragraph of reasoning, then a corrected `<tool call:write …>` and a run of junk closing tags |

The prompt does not cause the slips. The rendered tools section matches the template embedded in the Maya-S GGUF, and Maya's chat path, which sends identical prompt tokens, slips the same way. Two of the three slips came on turn 1 after 0 and 9 reasoning tokens.

Fix: the output parser now turns such text into function calls on `/v1/responses` (SSE and JSON) and `/v1/chat/completions`. It acts only when the opening tag is alone on a line of visible text outside a code fence, names a declared tool, is closed, and ends the reply (only stray tag lines may follow), and when every argument is a declared parameter and every required one is present. Text from such a line is held back until the reply ends, then sent either as calls or as the original text, never both. `specs/DsmlParser.tla` models the hold, and the new `DsmlParserBrokenLeak.cfg` mutation shows that streaming held text breaks `HeldTextNotDuplicated`.

Evidence (CPU only): all three real replies recover, at every split point and one character at a time. They give `read` + `bash`, three `bash` calls, and the final corrected `write` (6,362 bytes of content, with the abandoned attempt kept as text). Eleven look-alike replies stay text byte for byte: fenced examples, an unclosed fence, prose after a call, inline mentions, undeclared tools, unknown or missing parameters, an unclosed call cut off at the token limit, and text after the opening tag. Reasoning is never recovered. Server tests stream the Maya reply through the Responses SSE and JSON paths and the chat JSON path. They check event order: the message text first, then two `function_call` items, then `response.completed` (`finish_reason: "tool_calls"` on chat).

**Not measured:** the slip rate in live agent sessions after the fix. Slips came in about 1 of 32 to 48 replies, too rare for one bounded cycle. No real-weight run was made for this change.

## 2026-12-09: lookup drafting at C=4 and C=8 — simulated on recorded agent traffic, not built (`3f2dfd6`)

Receipt: [`runs/2026-12-09-lookup-sim-c4-c8.json`](runs/2026-12-09-lookup-sim-c4-c8.json). Tools: `crates/ds-bench/src/bin/lookup_sim.rs`, `evals/agent_coding/replay/lookup_sim_export.py`, `evals/agent_coding/replay/lookup_sim_gain.py`.

**Question.** At C≥4 the engine does plain decode. Would prompt and decoded-output lookup drafts (no draft model) raise C=4 and C=8 agent throughput by at least about 10%? **No, so the C≥4 path was not built.**

**Method.** The simulator replays 638 recorded assistant turns (45 Pi sessions: nine tasks, seven runs, `thinking=high`, temperature 1.0, sampled on Mix-128G). It renders each request with the engine's template and tokenizer: its 1,778,813 output tokens match the server-reported count to 0.02%. It then applies the scheduler's own lookup rule (`ds_engine::prompt_lookup`, eight-token anchor, own output searched first, then the last 32K prompt tokens). Because outputs are real samples, the common prefix of a draft and the recorded output estimates what exact one-hot rejection sampling accepts. Cross-check: the 2026-12-07 C=2 run measured 2.68 accepted tokens per firing; the simulator predicts 2.66.

**Where lookup helps**, five-token drafts (per-region rows for 8, 12 and 16 tokens are in the receipt):

| Output region | Share of tokens | Firings per 1K tokens | Accepted per firing | Decode steps saved |
|---|---:|---:|---:|---:|
| Reasoning | 84.4% | 24 | 1.89 | 4.6% |
| `write` arguments | 6.6% | 91 | 3.02 | 27.3% |
| `bash` arguments | 6.1% | 124 | 4.06 | 50.2% |
| `edit` arguments | 1.7% | 106 | 3.65 | 38.6% |
| Visible text | 0.6% | 21 | 3.98 | 8.4% |
| `read` arguments | 0.4% | 151 | 3.90 | 57.6% |
| **All** | 100% | 37 | 2.66 | **9.7%** |

Longer drafts barely help: decode steps saved are 9.7%, 10.2%, 10.5% and 10.6% for 5, 8, 12 and 16 tokens, while verify rows per firing grow with the draft.

**C=4 and C=8 estimate.** Measured Maya-S 256K plain agent steps take 40.1 ms at C=4 and 61.5 ms at C=8. An extra verify row costs 1.7 ms at the very least: that is the measured C=1 six-row verify cost (6.81 ms per extra row) spread over the four pipelined GPUs. A plain decode row costs 5.36 ms (C=4 → C=8). Decode-only gain, which bounds end-to-end gain from above:

| Draft | C | Free rows | 1.7 ms/row | 5.36 ms/row | Row cost for +10% |
|---|---:|---:|---:|---:|---:|
| 5 | 4 | +10.7% | +7.0% | −0.1% | 0.33 ms |
| 5 | 8 | +10.7% | +6.0% | −3.0% | 0.25 ms |
| 16 | 4 | +11.8% | +3.6% | −10.6% | 0.35 ms |
| 16 | 8 | +11.8% | +1.3% | −15.7% | 0.27 ms |

Drafting only inside tool-call arguments cuts the extra rows but caps the gain at +6.1% to +6.9%. A workload without reasoning would gain far more: +35% to +40% at 1.7 ms per row, and +10.6% at C=4 with five-token drafts even at the plain-row cost. Agents that run with thinking off are therefore the case where C≥4 lookup could pay.

**Not measured:** the real cost of mixed lookup verify rows inside a C=4 or C=8 batch (no verify path exists beyond C=2), acceptance on Maya-S samples, and end-to-end throughput with lookup at C≥4.

## 2026-12-09: NVMe tier for prefix snapshots fixes 512K and 1M with DSpark (`1a2f927`)

Receipt: [`runs/2026-12-09-maya-s-nvme-prefix-tier.json`](runs/2026-12-09-maya-s-nvme-prefix-tier.json). Baseline: the context sweep below.

With DSpark loaded at 512K or 1M, host RAM sat below the 6 GiB reserve, so the prefix cache stored nothing and every agent turn prefilled 22K tokens from scratch. The engine now writes those snapshots and window blocks to `./cache/prefix-snapshots/` on the NVMe drive, as Project Maya does. Same driver, prompts and sampling as the sweep (temperature 1.0, 384 output tokens), each phase inside `./scripts/run_test_cycle.sh`.

**Parity.** Both four-GPU bit-exact tests pass. With the disk tier forced on, the snapshot holds under 2 MiB of RAM and every window block is on disk. The logits match the RAM run exactly: live vs cached 0.0; cached vs fresh 2.674656391 (exact restore) and 4.564389706 (partial restore) in both runs; predicted token 671 in every case.

**Agent turns**, aggregate decode tok/s, per-stream median in brackets, then median TTFT.

| Context | C | DSpark, before | DSpark + NVMe tier | Plain (no DSpark) |
|---|---|---|---|---|
| 512K | 1 | 44.5 (44.5) · 27.9 s | 50.1 (50.1) · 0.27 s | 31.8 (31.8) · 0.11 s |
| 512K | 2 | 17.2 (18.4) · 47.4 s | 57.4 (29.2) · 0.30 s | 53.5 (26.9) · 0.25 s |
| 512K | 4 | 13.5 (6.4) · 79.3 s | 86.7 (22.4) · 0.74 s | 93.9 (24.0) · 0.43 s |
| 512K | 6 | did not finish | 86.9 (14.9) · 1.00 s | 95.5 (16.3) · 0.54 s |
| 512K | 8 | did not finish | 101.4 (13.2) · 1.4 s | 118.6 (15.3) · 0.84 s |
| 1M | 1 | 49.5 (49.5) · 29.1 s | 49.3 (49.3) · 0.30 s | 31.9 (31.9) · 0.11 s |
| 1M | 2 | 17.1 (19.3) · 46.7 s | 54.7 (28.3) · 0.32 s | 53.3 (26.9) · 0.17 s |
| 1M | 4 | 13.2 (6.3) · 81.9 s | 85.8 (22.0) · 0.78 s | 92.0 (23.4) · 0.32 s |

All agent waves with the NVMe tier were 93–100% cached. The first cold 22K prompt still takes about 29.5 s; repeats now take 4.7–5.9 s instead of about 28 s. At the end of the runs the spill folder held 587 files (4.4 GB) at 512K and 244 files (2.5 GB) at 1M, while available RAM stayed at 3.7–5.3 GiB.

Findings:

- The collapse is gone. 512K C=4 went from 13.5 to 86.7 tok/s and TTFT from 79 s to 0.74 s. 512K C=6 and C=8 now finish. 1M C=4 went from 13.2 to 85.8 tok/s.
- DSpark still wins only at C=1 (50 vs 32 tok/s). At C=2 it ties. At C≥4 the DSpark server is 7–15% slower than the plain one, because it does not draft there and its loaded state costs RAM.
- 1M is still limited to 4 slots. Pinned KV for 8 × 1M needs about 25 GiB that the host does not have. Not measured: 1M with 6 or 8 slots.

## 2026-12-09: context sweep, C=1/2/4/6/8 at 256K/512K/1M, DSpark on and off (`5a3c978`)

Receipt: [`runs/2026-12-09-maya-s-context-sweep.json`](runs/2026-12-09-maya-s-context-sweep.json); driver: [`runs/2026-12-09-maya-s-context-sweep.py`](runs/2026-12-09-maya-s-context-sweep.py).

Each configuration ran on a fresh `ds serve --engine rig` with no other clients. DSpark on is the default; off is `DS_DRAFTER=none`. 256K and 512K used 8 slots. 1M used 4 slots, because 8 slots at 1M needs about 25 GiB of pinned KV and the host is about 4 GiB short with no swap. Sampling was temperature 1.0, top_p 0.95, unseeded. Each phase ran inside `./scripts/run_test_cycle.sh` (300 s cap). The method follows Neon's Cycle 21 regimen: matched prompts, medians, and aggregate decode over the shared decode span. "Drafted share" is the part of the output that came from DSpark verify steps; near 0 means the engine did plain decode.

**Agent turns** (Pi coding-agent transcript cuts, about 22K tokens, 13 tools, reasoning high, 384 output tokens per stream; C=1 has 3 runs, C≥2 has 2 waves). Aggregate decode tok/s, per-stream median in brackets, then median TTFT.

| Context | C | DSpark on: tok/s (per stream) · TTFT | DSpark off | Drafted share (on) |
|---|---|---|---|---|
| 256k | 1 | 49.1 (49.1) · 0.12 s | 31.7 (31.7) · 0.11 s | 1.00 |
| 256k | 2 | 58.2 (29.6) · 0.26 s | 58.0 (29.2) · 0.25 s | 0.50 |
| 256k | 4 | 92.1 (23.6) · 0.44 s | 99.8 (25.5) · 0.42 s | 0.00 |
| 256k | 6 | 101.2 (17.4) · 0.57 s | 106.3 (18.2) · 0.56 s | 0.00 |
| 256k | 8 | 120.8 (15.6) · 0.75 s | 130.0 (16.7) · 0.76 s | 0.00 |
| 512k | 1 | 44.5 (44.5) · 27.9 s | 31.8 (31.8) · 0.11 s | 1.00 |
| 512k | 2 | 17.2 (18.4) · 47.4 s | 53.5 (26.9) · 0.25 s | 1.00 |
| 512k | 4 | 13.5 (6.4) · 79.3 s | 93.9 (24.0) · 0.43 s | 0.02 |
| 512k | 6 | not finished (cycle cap; no prefix cache) | 95.5 (16.3) · 0.54 s | — |
| 512k | 8 | not finished (cycle cap; no prefix cache) | 118.6 (15.3) · 0.84 s | — |
| 1m | 1 | 49.5 (49.5) · 29.1 s | 31.9 (31.9) · 0.11 s | 1.00 |
| 1m | 2 | 17.1 (19.3) · 46.7 s | 53.3 (26.9) · 0.17 s | 1.00 |
| 1m | 4 | 13.2 (6.3) · 81.9 s | 92.0 (23.4) · 0.32 s | 0.02 |
| 1m | 6 | not possible (host RAM) | not possible (host RAM) | — |
| 1m | 8 | not possible (host RAM) | not possible (host RAM) | — |

**Short prompts** (all cold; C=1 fib is a ~42-token prompt with 96 output tokens, 3 runs; reasoning is 63 tokens in and 256 reasoning tokens out; C=2..8 are ~43-token counting prompts with 96 output tokens each).

| Context | C=1 fib (96 out) | C=1 reasoning (256 out) | C=2 | C=4 | C=6 | C=8 |
|---|---|---|---|---|---|---|
| 256k on | 61.5 (61.5) | 49.4 (49.4) | 76.2 (50.0) | 66.5 (22.0) | 71.1 (16.5) | 74.2 (13.3) |
| 256k off | 34.9 (34.9) | 32.9 (32.9) | 57.0 (33.1) | 70.3 (22.8) | 75.7 (17.2) | 78.2 (13.6) |
| 512k on | 58.0 (58.0) | 49.5 (49.5) | 75.3 (48.9) | 66.3 (22.1) | 70.2 (16.4) | 73.1 (13.2) |
| 512k off | 30.4 (30.4) | 31.3 (31.3) | 56.3 (32.6) | 69.4 (22.6) | 73.7 (16.8) | 77.0 (13.5) |
| 1m on | 54.9 (54.9) | 5.8 (5.8) | 74.1 (48.6) | 65.4 (21.9) | n/a | n/a |
| 1m off | 29.6 (29.6) | 30.9 (30.9) | 55.2 (32.1) | 68.6 (22.4) | n/a | n/a |

**Cold long prompts** (C=1, 128 output tokens). All six 131K runs answered 47, the right answer.

| Context | 16K cold: TTFT · decode on / off | 131K cold: TTFT · decode on / off |
|---|---|---|
| 256k | 10.0 s · 38.8 / 29.0 | 71.9 s · 41.1 / 29.1 |
| 512k | 10.0 s · 43.9 / 27.2 | 72.3 s · 41.4 / 27.8 |
| 1m | 10.0 s · 47.5 / 27.4 | 72.4 s · 40.5 / 32.2 |

Findings:

- DSpark makes one stream 1.5–1.8× faster at every context length.
- At C=2 DSpark still drafts on short prompts (+32%). On agent prompts it drafts about half the time and the result is a tie.
- At C≥4 the engine does not draft. The server with DSpark loaded is 4–8% slower there than the plain server.
- At 512K and 1M, loading DSpark leaves 4.3–5.4 GiB of host RAM. That is below the 6 GiB `PREFIX_HOST_HEADROOM` in `crates/ds-engine/src/model/prefix_budget.rs`, so the prefix cache stores nothing. Every agent turn then pays a ~28 s cold prefill, and concurrent turns queue behind each other (C=4 TTFT up to 126 s). The 512K DSpark C=6 and C=8 agent waves did not finish inside the cycle cap. The plain server keeps 6–16 GiB free and caches normally.
- One 1M DSpark reasoning run ran at 5.8 tok/s with 4.9 GiB host RAM free. Every other 1M DSpark C=1 run ran at 47–55 tok/s. It is a single sample; the cause is not established.

## 2026-12-09: Maya-S Wave 3 wrap-up — prefill layer-skip study (negative), strict lint sweep, decode-ring TLA+ spec (`f608ad8`)

Same host and settings as the Wave 3 entry below: `gargantua` (4× RTX 3090), `--max-context 256k --max-num-seqs 8`, 22K real-Pi `cron_next` cut, greedy, DSpark-5 on. Every run went through `./scripts/run_test_cycle.sh` (300 s cap) and the shared GPU `flock`.

- **Prefill layer skip, not built (negative).** Layers 21–39 write only sliding-window KV, so a prefill could in theory skip their work for early prompt segments. It cannot help: the 4-GPU prefill pipeline runs as fast as its slowest GPU, and that is GPU 0 (layers 0–9). Steady-state stage time per segment: GPU 0 `977 ms`, GPU 1 `828 ms`, GPU 2 `713 ms`, GPU 3 `792 ms`. GPU 0 is slow because layer 0 costs about `100 ms` (`268 ms` on the first segment), the Engram layer 1 costs `166 ms`, and its layers miss VRAM more often. Cold TTFT for the 22K prompt is `28.1 s`. Moving work off GPU 0 so it matches GPU 1 would cut cold TTFT by about 15%; this is the recommended next prefill experiment.
- **Strict lint sweep, kept.** The workspace now builds with the BeautifulRust lint set (pedantic, cast lints, `undocumented_unsafe_blocks`, `multiple_unsafe_ops_per_block`, `missing_docs`, `print_stderr` and others) at zero warnings: `cargo clippy --release --workspace --all-targets -- -D warnings` went from 5,655 warnings to 0, and `just test` now runs it. Every unsafe block has a SAFETY comment. Narrowing casts go through small per-crate `nums` helpers. About 60 files changed.
  - Gates: CPU tests pass except `ds-weights mix_128g_maps_real_pack_and_fits_weight_budget`, which also fails before the sweep (it needs the Mix-128G checkpoint; `models` points at Maya-S). `ds-cuda` GPU tests 25/25 (2 ignored). TLA+ suite passes.
  - Quality: EAR@10 over 640 decode positions against `DS_GGUF_EXACT_REF=1` is unchanged (needle `0.997123` fixed / `0.970732` free; rust `0.998954` / `0.990899`).
  - Speed, linted against pre-lint, C=1 three runs: decode `57.14 / 57.12 / 55.43` vs `56.84 / 56.99 / 55.31` tok/s, TTFT `121 / 115 / 114` vs `115 / 109 / 116` ms, cold TTFT `28.12` vs `28.14` s. C=4: per-stream `25.0` vs `23.5` tok/s (one pre-lint stream ran at `19.5`; treat as noise, not a lint win). **C=8: not measured** (boot took 184–187 s, so the wave did not fit the 300 s cap).
- **Fixed: `/v1/responses` hang on an unknown message role.** An input message with a role other than `system`, `developer`, `user` or `assistant` (for example `tool`) made prompt rendering loop forever. The server now returns HTTP 400 `invalid_value` naming the item and pointing to `function_call_output`. Covered by `responses_rejects_unsupported_message_role`.
- **Finding: fixed-router EAR@10 is not bit-stable run to run.** The same binary scores rust fixed-router `0.998954` usually and `0.998870` sometimes. Free-router and needle scores are bit-stable. The likely cause is that background expert promotion changes the order of floating-point sums. Compare fixed-router EAR with a small tolerance, or run it twice.
- **Decode-ring TLA+ spec, added.** `specs/GgufDecodeRing.tla` models the per-layer cold-expert reuse ring: hits, misses that take an unused least-recently-used slot, the shared staging buffer, the direct host read, and the `start_ev` / `done_ev` ordering between the main and stage streams. It proves that cold-expert compute only reads slots holding its own expert and that ring metadata never goes stale (370,157 states). Three broken variants are caught: staging without waiting for `start_ev` (overwrites a slot the previous step still reads), compute without waiting for `done_ev`, and a miss that evicts a slot used in the same step. Suite: 26 configurations, 41 broken mutations. No Rust trace test: the plan runs inside a CUDA kernel.
- **Decode-ring Lean proof, added.** [`specs/tensorlean/DecodeRing.lean`](../../specs/tensorlean/DecodeRing.lean) models the plan and copy kernels' loops and proves, for any slot count, buffer capacity and cold-expert list: every staged pointer reads its own expert after the copy, ring metadata and distinct owners carry over to the next step, hits stay in place and are never copied, the victim is least recently used among free slots, copy destinations are distinct (so the 16 copy CTAs can interleave freely), and every IQ2/IQ3 format pair fits a slot. A mutation without the used-this-step mask is proved to read the wrong expert. `specs/tensorlean/verify.sh --decode-ring`; `--serving` now runs eight proofs, all passing.
- **Possible bugs reported by the lint agents, not fixed or confirmed.** Each is an unchecked caller assumption rather than an observed failure: `DeviceBuf::copy_from_host` async copy from a pinned source whose lifetime the caller must keep; `CudaGraphExec::launch` buffer lifetimes and a leak when capture fails; `alloc_slice_zeroed` soundness for non-zeroable types; unchecked sizes in `write_inputs`, `GgufEngramWorker::gather`, `main_hidden` rows, `record_dspark_seed_rows`, the DSpark at-least-5-rows assumption, and `load_layer_slabs` staging capacity. A reported overflow in `ds_dspark_stash_draft_meta` was checked and is not a bug: `meta` has 32 entries and the stash writes at most entries 12–23.

Receipt: [`runs/2026-12-09-maya-s-wave3-wrapup.json`](runs/2026-12-09-maya-s-wave3-wrapup.json).

## 2026-12-09: Maya-S Wave 3 — 2-row grouped IQ2/IQ3 decode kernel and per-layer cold-expert reuse ring (`4e0deb4` → ring)

Maya-S only (all fast paths gated on `head.dtype == Q8_0` and IQ expert formats; `Mix-128G` paths untouched). Benchmark: `gargantua` (4× RTX 3090), `--max-context 256k --max-num-seqs 8`, 22K real-Pi `cron_next` cut, greedy, DSpark-5 on. GPU time was shared with another session through one `flock`; every run went through `./scripts/run_test_cycle.sh` (300 s cap).

- **Where C=1 time goes.** Drafted verify sends each draft token through the 4-GPU pipeline as a 1-row microbatch. A layer with all experts in VRAM costs about `160 µs`; one cold expert fetched over PCIe raises it to about `610 µs`. VRAM hit rates are `81–89%` per GPU, so cold-expert misses dominate. Engram gathers (`~0.6 ms`/job) are not a bottleneck.
- **W3.1 (`4e0deb4`), kept:** zero-spill 2-row grouped `IQ2`/`IQ3` decode kernel with hoisted BF16 LUTs. End to end against Wave 2: C=1 flat (`47.7 → 47.8` tok/s decode, temperature 1.0), C=4 `~89 → ~91–92` agg, C=8 `115.8 → 117.5–118.1` agg.
- **W3.2, rejected:** two-phase cold staging. Kernel A/B (mean of 3, µs): `M1c1 614 → 579`, `M6c7 4433 → 4348`, but the drafted-verify case `M6c3` regressed `1593 → 1700`, so it was not committed.
- **Decode reuse ring, kept:** each backbone layer gets 8 VRAM slots that hold the most recently staged cold experts. A 1-block plan kernel maps each cold expert to a hit (no copy), a least-recently-used slot not used by this step, the shared staging buffer, or a direct PCIe read. A 16-CTA kernel then copies only the misses. The rings take about `1 GiB` per GPU and are reserved before expert placement, so they never take memory from KV. Kernel test: repeated `M=1` cold expert `615.7 → 205.1 µs` (`3.0×`), bitwise identical to the no-ring path over 8 steps.
- **End-to-end per drafted step (draft + verify, from the scheduler's DSpark stats, 6 samples):** W3.1 `62.1 ms`, 4 slots `59.9 ms`, **8 slots `59.4 ms` (−4.4%)**. Tokens per second also moved with acceptance (`3.14 → 3.38` tokens/step, `~50.4 → ~56.8` tok/s decode); only the per-step cost is attributed to the ring.
- **Concurrency on the final build (greedy, 192 tokens, 100% prefix cache):** C=4 `91.76` agg (`24.55`/stream), C=8 `122.68` agg (`16.50`/stream). The W3.1 C=4/C=8 run in the same session was anomalous (C=4 `24.8` agg; C=8 skipped for time), so there is no matched same-session C=8 comparison; against the earlier W3.1 runs (`117.5–118.1`) C=8 is about `+4%`.
- **Maya-S 640-position `EAR@10` gate (final build vs `DS_GGUF_EXACT_REF=1`, decode, 5 domains × 128):** Fixed-router **`0.997771`** (`>= 0.99` PASS; rust `0.998954`, python `0.998578`, math `0.997605`, technical `0.996595`, needle `0.997123`). Free-router **`0.982306`** (`>= 0.97` PASS; `0.990899` / `0.989323` / `0.983877` / `0.976699` / `0.970732`). Matches Wave 2 (`0.997767` / `0.983183`).
- **Verification:** `25/25` `ds-cuda` tests (2 ignored) including the new ring bit-exact test, `125/125` `ds-engine`/`ds-server`/`ds-cli` tests, `25/25` TLA+ specs + `38/38` mutation checks.
- **Not measured / gaps:** `Mix-128G` zero-regression run (both changes are gated off for Mix-128G); temperature-1.0 Pi-cut table for the final build; no TLA+ model of the ring (it is ordered by CUDA stream events within one GPU, not a cross-thread protocol).
- Raw receipt: `runs/2026-12-09-maya-s-wave3-ring.json`.

## 2026-12-08: Maya-S Wave 2 — configurable `256k|512k|1m` context, shared-FFN overlap, and overlapped cold-expert PCIe staging (`b98b286` → `08b88c9`)

Additive Maya-S Wave 2 fast paths (default `--max-context` remains `1m`, all `Mix-128G` paths untouched). Benchmark: `gargantua` (4× RTX 3090 `sm_86`, 96 GiB VRAM + 123 GiB RAM, 0 swap), 22K real-Pi session cuts (`semver`, `cron_next`, `json_patch`, `expr_eval`), `max_output_tokens=384`, `temperature=1.0`, `top_p=0.95`, streaming SSE `/v1/responses`:

- **Configurable `--max-context 256k|512k|1m` (`b98b286`):** Preserves exact native YaRN (`theta=160000, orig=65536, factor=16.0`) and sliding-window (`theta=10000`) RoPE frequencies while sizing KV, index, and score buffers to the selected context window, reporting `max_model_len` / `max_context_tokens` in `/v1/models` and `/health`, rejecting over-context requests cleanly, and scaling Maya-S movable live-expert slots (`16`/layer on `256K × 8` and `512K × 4`, `8`/layer on `512K × 8` and `1M × 4`). Unlocks `C=6` and `C=8` on Maya-S with **`10.0 GiB` host RAM available** at `256K × 8` (`6.5 GiB` at `512K × 8`).
- **Lever A — `rows = 1..=8` cold staging + shared-FFN overlap (`7cc1eca`):** Fixed `rows = 3, 7, 8` bypassing `stage_iq3_decode_experts_fast` (which had slowed `C=6` `3+3` microbatches) and overlapped `shared_w13 + swiglu + shared_w2` on `aux_stream` with cold staging and routed MoE on `stream` during Maya-S decode (`+3.4%–8.8%` across `C=1..C=8`).
- **Lever C — Overlapped cold-expert PCIe staging vs. VRAM-resident MoE compute (`08b88c9`):** Added `ds_gguf_moe_routed_decode_overlapped` using a dedicated `cold_stage_stream` (16 CTAs saturating PCIe Gen4 x16 at `25.8 GB/s`) while 66 SMs compute VRAM-resident experts on `stream`, then running only cold groups (`groups_cold = min(routes, 8)`) after event join. RTX 3090 microbenchmark: **`1.77×`** faster on `M=6 cold=3` (`3,272 → 1,846 µs`, hiding 97% of PCIe transfer, `0.00e0` bit-for-bit exact), **`1.58×`** on `M=3 cold=2` (`0.00e0`), **`1.52×`** on `M=4 cold=3` (`0.00e0`), **`1.22×`** on `M=1 cold=1` (`1.49e-8`). End-to-end gain on `256K × 8`: `+9.4%` `C=1`, `+5.7%` `C=4`, `+16.0%` `C=6`, `+10.5%` `C=8`.
- **Rejected negative findings (measured on `256K × 8`):** `DS_GGUF_PREFILL_STAGE_ROWS=2048` only cut cold 22K TTFT by `1.35s` (`26.31 → 24.96s`) while costing `1.6 GiB` RAM and `4–6%` decode TPS; `DS_GGUF_PAIR_VERIFY=0` regressed `C=2` by `-9.8%` (`58.74 → 53.01 agg`); `DS_GGUF_SHARD_HEAD=1` regressed `C=8` by `-6.9%` (`115.60 → 107.61 agg`) from `215 MiB`/GPU VRAM taken from hot experts.

| Wave (22K Pi cuts, 100% warm cache) | Wave 0 (`420f7bc`, `1M×4`) | Wave 1 (`0c68953`, `1M×4`) | **Wave 2 (`08b88c9`, `1M×4`)** | **Wave 2 (`08b88c9`, `512K×8`)** | **Wave 2 (`08b88c9`, `256K×8`)** | Total Gain (`256K×8` vs Wave 0) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `C1_cold_semver` TTFT | 62.09 s | 26.76 s | 26.78 s | 26.69 s | **26.37 s** (`838 tok/s`) | **2.35× faster (-35.7 s)** |
| `C1_warm_cron` decode | 37.20/s | 41.78/s | **44.62/s** | 28.33/s* | **51.96/s** (`51.32` E2E) | **+39.7%** |
| `C1_warm_patch` decode | 30.98/s | 44.37/s | 37.72/s* | 39.29/s | **54.43/s** (`53.62` E2E) | **+75.7%** |
| `C2_warm_pair1` agg | 36.60 | 46.19 | **52.08** | **59.16** (`57.64` E2E) | **59.08** (`55.59` E2E) | **+61.4%** |
| `C4_warm_all4` agg (`E2E`) | 70.08 (`68.36`) | 80.46 (`78.49`) | **82.96** (`80.75`) | **86.78** (`84.46`) | **96.93** (`94.30`) | **+38.3%** |
| `C6_warm_6` agg (`E2E`) | N/A | N/A | N/A | **87.69** (`85.35`) | **109.46** (`105.98`) | **NEW (`18.24/s`)** |
| `C8_warm_8` agg (`E2E`) | N/A | N/A | N/A | **115.33** (`111.18`) | **127.77** (`123.02`) | **+82.3% vs Wave 0 peak** |
| Host RAM available (post-run) | ~6.4 GiB | 6.4 GiB | 6.5 GiB | 6.5 GiB | **10.0 GiB** | **+3.6 GiB headroom** |

*\*Single-stream `temperature=1.0` DSpark acceptance variance on a single 384-token draw.*

- **Maya-S 640-position `EAR@10` numerical quality gate (`08b88c9` vs `DS_GGUF_EXACT_REF=1`, `decode`, 5 domains):** Fixed-router **`0.997767`** (`>= 0.99` PASS), Free-router **`0.983183`** (`>= 0.97` PASS).
- **`Mix-128G` zero-regression check (`08b88c9`, default `1m` context, `--max-num-seqs 8`):** `C1_cold_semver` `19.78s` TTFT / `95.04 tok/s`, `C1_warm_cron` `64.5 ms` TTFT / `93.37 tok/s`, `C4_warm_all4` `169.50 agg` (`165.46` E2E), `C8_warm_8` `243.56 agg` (`30.44/s`, `231.73` E2E) — zero regression.
- **Verification:** `24/24` `ds-cuda` tests (including overlapped parity/speedup across `M=1..6` and overflow `cold=7`), `13/13` `ds-server` tests, `37/37` `ds-cli` tests, `ds-engine` context-window bounds test, `25/25` TLA+ specs + `38/38` mutation checks (`./scripts/verify_specs.sh`).
- Raw receipt: `runs/2026-12-08-maya-s-wave2-08b88c9.json`.

## 2026-12-08: Maya-S (`DeepSeek-V4.1-Flash-1017-GGUF/Maya-S`, 166 GiB) autoresearch fast-path sweep (`420f7bc` → `0c68953`)

Additive Maya-S fast paths gated strictly on Maya-S tensor formats (`Q8_0` dense/`lm_head`, `IQ2_XXS`/`IQ2_S`/`IQ3_XXS`/`IQ3_S` routed MoE) and `head.dtype == Q8_0`, preserving all `Mix-128G` paths untouched. Benchmark: `gargantua` (4× RTX 3090 `sm_86`, 96 GiB VRAM + 123 GiB RAM, 0 swap), 22K real-Pi session cuts (`semver`, `cron_next`, `json_patch`, `expr_eval`), `--max-num-seqs 4` (`4 × 1M` KV slots, DSpark-5 on), `max_output_tokens=384`, `temperature=1.0`, `top_p=0.95`, streaming SSE `/v1/responses`:

- **Exp M1 (`5c72bf5`):** Added compile-time exact BF16 LUTs (`iq2s_bf16_lut`, `iq3xxs_bf16_lut`, `iq3s_bf16_lut`), extended 2-row `IQ2_XXS`/`IQ2_S`/`IQ3_XXS`/`IQ3_S` MoE decode kernels (`0` spills), and replaced `stage_iq3_decode_experts` with 82-CTA cooperative `stage_iq3_decode_experts_fast` (`3 µs` zero-miss exit, `25.8 GB/s` PCIe, multiplicity-prioritized staging for `M ∈ {1, 2, 4, 5, 6}`). `0/30,720` diffs vs `DS_GGUF_EXACT_REF=1`.
- **Exp M2 (`906fc99`):** Extended `ldmatrix` BF16-LUT tiles, zero-LUT `mma_quant_scales`, coalesced `decode_iq_grid`, and 32-row `wide` MMA (`Tiles=4`) to `IQ2_S`/`IQ3_XXS`/`IQ3_S` (`0` spills across all 8 new `Tiles=4` instantiations). Cut cold 22K TTFT `62.09s → 48.42s`.
- **Exp M3b (`0d791ed`):** Enabled `8` movable live-expert slots/layer on Maya-S (`max_batch <= 4`, `head.dtype == Q8_0`, `dfly2.is_none()`), raising VRAM hit rate `78.1% → 81.9%` while keeping `8.8 GiB` RAM available after boot (`6.4 GiB` after `C=4`, `100.0%` prefix cache hit). (`12` slots tripped the `6 GiB` prefix headroom guard and was reverted.)
- **Exp M4 (`0a9dee9`):** Added `0`-spill `gguf_q8_0_m1_kernel` (`0`-ULP exact, `799 µs` / `96.7%` DRAM peak on `lm_head`, fixes `wo_b k=16384` `1.51×` and grouped `wo_a` `1.37×`) and 8-warp `K_tile=256` coalesced BF16 Tensor Core `gguf_q8_0_tc_gemv_kernel` for `M ∈ [2, 8]` (`868 µs` / `89.7%` DRAM peak on `lm_head` at `M=6`, `1.42×–2.43×` across all Maya-S `Q8_0` shapes).
- **Exp M5 (`0c68953`):** Extended `launch_moe_mma_prefill` overlap DMA so all cold expert groups (including `1–3` route sparse groups and split tails) transfer once over async PCIe DMA (`aux_stream`) instead of falling back to zero-copy PCIe reads in `launch_sparse`, and auto-enabled `prefill_dma` (`0` extra VRAM) on Maya-S. Cut cold 22K TTFT `48.31s → 26.76s` (`826 tok/s`, **`2.32×` faster** than baseline).
- **Reverted negative finding (Exp M6):** Extending `six_row_verify` (`GroupRows=6` fused `w1`/`w3`) to `IQ2`/`IQ3` used `92–94` registers (halving warp occupancy on memory-bound cold+hot experts) and slightly regressed `C=4` (`80.46 → 78.70 tok/s`); cleanly reverted to `0c68953`.

| Wave | C | Baseline (`420f7bc`) | After M3b (`0d791ed`) | **Final M4+M5 (`0c68953`)** | Gain vs `420f7bc` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `C1_cold_semver` TTFT | 1 | 62.09 s (`356 tok/s`) | 48.31 s (`457 tok/s`) | **26.76 s (`826 tok/s`)** | **2.32× faster (-35.3 s)** |
| `C1_cold_semver` decode | 1 | 45.67 tok/s | 49.59 tok/s | **52.39 tok/s** | **+14.7%** |
| `C1_warm_cron` (100% cache) | 1 | 37.20 tok/s | 40.36 tok/s | **41.78 tok/s** (107 ms TTFT) | **+12.3%** |
| `C1_warm_patch` (100% cache) | 1 | 30.98 tok/s | 33.71 tok/s | **44.37 tok/s** (127 ms TTFT) | **+43.2%** |
| `C2_warm_pair1` (100% cache) | 2 | 18.30/s (36.60 agg) | 24.90/s (49.81 agg) | **23.10/s (46.19 agg)** | **+26.2%** |
| `C2_warm_pair2` (100% cache) | 2 | 17.68/s (35.37 agg) | 23.53/s (47.06 agg) | **25.11/s (50.22 agg)** | **+42.0%** |
| `C4_warm_all4` (100% cache) | 4 | 17.52/s (70.08 agg, 68.36 E2E) | 19.67/s (78.68 agg) | **20.11/s (80.46 agg, 78.49 E2E)** | **+14.8%** |

- **Maya-S 640-position `EAR@10` numerical quality gate (`0c68953` vs `DS_GGUF_EXACT_REF=1`, 5 domains):** Fixed-router **`0.997773`** (`>= 0.99` PASS; median `0.998468`, p5 `0.992959`, `top1 = 99.69%`, `KL = 4.02e-5`), Free-router **`0.982806`** (`>= 0.97` PASS; median `0.990697`, `top1 = 98.28%`, `KL = 2.90e-3`).
- **`Mix-128G` zero-regression check (`0c68953`, `--max-num-seqs 8`):** Boot `73.1s`, `C1_cold_semver` `19.73s` TTFT / `95.39 tok/s` dec, `C1_warm_cron` `62.8 ms` TTFT / `93.65 tok/s` dec, `C4_warm_all4` `168.67 agg` (`42.17/s`), `C8_warm_8` `242.85 agg` (`30.36/s`, `233.28` E2E) — zero regression vs `66ac478`.
- **Verification:** `23/23` `ds-cuda` tests, `37/37` `ds-cli` tests (`15` unit + `22` standalone), `25/25` TLA+ specs + `38/38` mutation checks (`./scripts/verify_specs.sh`).
- Raw receipt: `runs/2026-12-08-maya-s-autoresearch-0c68953.json`.

## 2026-12-08: Matched head-to-head `C=1` through `C=8` (22K real-Pi cuts) — Project Maya `1.1.85` (`--parallel 8`) vs Native `ds` (`66ac478`)

Back-to-back on `gargantua` (4× RTX 3090, Mix-128G GGUF, one server at a time on port `18099`, full GPU idle check between runs), exact same 22K real-Pi session cuts (`cron_next`, `expr_eval`, `json_patch`, `semver`), `max_output_tokens=384`, `temperature=1.0`, `top_p=0.95`, streaming SSE `/v1/responses`:
- **Project Maya `1.1.85`**: `maya-ds4-abl-512-p4.json` with `--parallel 8 --profile-readonly` (`8` slots × `512K` context, `--dspark on`, `5.32 GB` extra VRAM allocated to KV/rings across 7 extra slots; `boot = 63.0s`).
- **Native `ds` `66ac478`**: `./target/release/ds serve --max-num-seqs 8` (`8` slots × `1,048,576` context, DSpark on; `boot = 81.1s`).

| Wave | C | Maya `1.1.85` (`p8`, 512K) Cache / TTFT | Maya Decode / Stream (`Agg Dec`) | Maya Agg E2E | Native `ds` `66ac478` (`p8`, 1M) Cache / TTFT | Native Decode / Stream (`Agg Dec`) | Native Agg E2E | Speedup (Dec / E2E) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `C1_cold_semver` | 1 | 0.0% / **16.60s** | 60.61 (`60.6`) | 14.39 | 0.0% / 19.89s | **93.90** (`93.9`) | **16.02** | **1.55×** / **1.11×** |
| `C1_warm_cron` | 1 | 93.3% / 2,787 ms | 70.34 (`70.3`) | 44.35 | **100.0% / 80.8 ms** | **90.12** (`90.1`) | **88.65** | **1.28×** / **2.00×** |
| `C1_warm_patch` | 1 | 92.8% / 2,956 ms | 64.02 (`64.0`) | 39.73 | **100.0% / 87.3 ms** | **89.96** (`90.0`) | **88.37** | **1.41×** / **2.22×** |
| `C2_warm_pair1` | 2 | 93.1% / 4,299 ms | 32.11 (`64.2`) | 43.93 | **100.0% / 115.7 ms** | **69.45** (`138.9`)* | **87.03*** | **2.16×** / **1.98×** |
| `C2_warm_pair2` | 2 | 94.2% / 3,900 ms | 32.83 (`65.7`) | 45.65 | **100.0% / 126.4 ms** | **76.31** (`152.6`)* | **92.49*** | **2.32×** / **2.03×** |
| `C4_warm_all4` | 4 | 93.6% / 7,096 ms | 16.88 (`67.5`) | 48.63 | **100.0% / 205.4 ms** | **42.57** (`170.3`) | **164.71** | **2.52×** / **3.39×** |
| `C6_warm_6` | 6 | 97.8% / 1,680 ms | 12.54 (`75.3`) | 65.52 | **100.0% / 268.2 ms** | **34.61** (`207.6`) | **200.56** | **2.76×** / **3.06×** |
| `C8_warm_8` | 8 | 97.7% / 2,453 ms | 9.40 (`75.2`) | 65.70 | **100.0% / 401.1 ms** | **30.20** (`241.6`) | **230.61** | **3.21×** / **3.51×** |

- **Aggregate decode scaling (`C=1 → C=8`):** Project Maya `1.1.85` at `--parallel 8` flattens at **`64–75 tok/s`** aggregate decode across `C=1..8` (`9.4 tok/s/stream` at `C=8`), whereas Native `ds` scales from **`90.0 → 241.6 tok/s`** aggregate decode (**`30.2 tok/s/stream`** at `C=8`, **`3.21×` faster decode / `3.51×` faster aggregate E2E**), while holding **`1M` context × 8 slots** (2× Maya's `512K`).
- **Warm TTFT & prefix cache:** Native `ds` hits **`100.0%`** prefix cache with **`81–401 ms`** warm TTFT across `C=1..8` vs Maya's **`92.8%–97.8%`** (`1,680–7,096 ms` warm TTFT — **6×–35×** faster TTFT on native).
- **Cold 22K prefill:** Project Maya's cold 22K TTFT (`16.60s`) beat Native `ds` (`19.89s`, `1.20×`), while Native `ds` decoded `1.55×` faster (`93.90` vs `60.61 tok/s`) and finished the full cold+384 request at higher E2E TPS (`16.02` vs `14.39`).
- *Note on `C=2`: in both `ds` pairs one stream stopped early at EOS (`111` and `98` tokens vs `384`); even on the fully overlapped shorter stream alone, `ds` sustained `69.7` and `76.9 tok/s` with paired `M=2` DSpark-5.
- **640-position `EAR@10` numerical quality gate (`DS_GGUF_EXACT_REF=1` vs. shipping `f0c902e`, 5 domains):** Fixed-router **`0.997486`** (`>= 0.99` PASS; `top1 = 99.53%`, `KL = 5.05e-5`), Free-router **`0.977795`** (`>= 0.97` PASS; `top1 = 97.34%`). Verified `gguf_kquant_diag4_mma_kernel` (`Q4_K`/`Q5_K`, `SplitK`, `wo_a`) already uses exact integer nibbles (`128 + q`) with FP32 post-MMA scaling (`2.47e-7` relative RMS vs. FP64, 5.2× closer to FP64 than naive FP32's `1.29e-6`); testing unbiased `HADD2(-128)` gave indistinguishable `EAR@10` (`0.997514` fixed / `0.976728` free) at `+8` registers and `-1.1%` speed at `C=4`/`C=6`, so we retained the leaner 48-register `bias128` kernel.
- Raw receipt: `runs/2026-12-08-h2h-c1-c8-maya-p8-vs-ds-66ac478.json`.

## 2026-12-08: Full 9-task real-Pi `bundle9` at C=8 + `C=1..8` 22K Pi-cut sweep — 2-row streaming IQ1/IQ2 MoE (VRAM + PCIe cold), 92%-DRAM `Q6_K` `lm_head`, and 1024-thread register-cached TopK (`e78d6a3`)

Same rig (`gargantua`, 4× RTX 3090), Mix-128G GGUF, and Pi harness (`thinking=high`, `temperature=1.0`), rebuilt at `e78d6a3` (`441bdf0` + `b68aa06` + `e78d6a3`):
- **Bit-exact 2-row streaming `IQ1_S`/`IQ1_M`/`IQ2_XXS` routed MoE decode kernels** (`441bdf0`): adds `gguf_moe_w13_iq1_2row_kernel<IQ1_S|IQ1_M>` (2-row-per-warp software-pipelined `ld.global.cs`, `first_route` swizzling, per-device `MaxL1`, `REG: 64`) and `gguf_moe_w2_decode_iq_2row_kernel<IQ1_S|IQ1_M|IQ2_XXS>` (192-thread 6-warp full-row-prefetched `ld.global.cs`, `REG: 56`, 4 KiB `iq2xxs_bf16_lut` + 128B `ksigns_iq2xs`), 0-ULP bit-exact to `typed_expert_dot` / `accumulate_iq_grid`.
- **Barrier-free `Q6_K` `lm_head` GEMV + 1024-thread register-cached candidate TopK** (`b68aa06`): adds `gguf_q6k_fast_gemv` (`M ∈ {1, 2, 5, 6}`, 0-ULP bit-exact, `832 GB/s` / `92.2%` DRAM peak on `ncu`, `1.26×` at `M=2`, `1.34×` at `M=6`, zero spills) and rewrites `indexer_topk_radix8_candidates_kernel` to 1024-thread register-cached `r_keys[16]` 11/11/10-bit radix (`103.5 → 44.6 µs`, `2.32×`, `0/1280` diffs).
- **2-row software-pipelined `IQ1` `w13` fast path for PCIe-mapped cold experts** (`e78d6a3`): removes the `expert.is_vram` guard in `gguf_moe_w13_iq1_2row_kernel` so PCIe-mapped cold experts use the same 2-row `ld.global.cs` pipeline (`1.42×–1.55×` faster across 1–6 cold experts per layer, 0-ULP bit-exact `COLD_WARM=True` / `WARM_WARM=True`).

### Controlled 22K real-Pi cut sweep (`384` out, `T=1.0`, `100%` warm cache, `--max-num-seqs 8`)

| Wave | Baseline (`1dc7ddc`) | `942cb1e` | `441bdf0` (Exp 14) | `b68aa06` (Exp 15) | **`e78d6a3` (Exp 17)** | Gain vs `1dc7ddc` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `C=1` warm (`cron_next`) | 71.66 tok/s | 86.66 tok/s | — | 85.71 tok/s | **88.84 tok/s** (`90.12` @4) | **+24.0%** |
| `C=1` warm (`json_patch`) | 72.92 tok/s | 83.22 tok/s | — | 85.59 tok/s | **87.76 tok/s** (`91.67` @4) | **+20.4%** |
| `C=4` warm (`all 4`) | 130.04 agg (33.45/s) | 154.50 agg (39.79/s) | 157.32 agg (40.53/s) | 159.96 agg (41.31/s) | **164.28 agg (42.31/s)** | **+26.3%** |
| `C=6` warm | 143.18 agg (24.56/s) | 182.37 agg (31.52/s) | 191.13 agg (33.03/s) | 192.03 agg (33.17/s) | **201.51 agg (34.95/s)** | **+40.7%** |
| `C=8` warm | 162.82 agg (21.18/s) | 217.29 agg (28.32/s) | 225.70 agg (29.54/s) | 232.38 agg (30.12/s) | **234.00 agg (30.61/s)** | **+43.7%** |

### Full 9-task `bundle9` scoreboard (all 9 tasks, heaviest-first order, 215 hidden tests)

| Run | Concurrency | Hidden tests | Wall time | Task-min | Output tokens | Cache % | Mean task tok/s | Sustained agg tok/s | Watchdog / OOM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Maya `1.1.85` | C=2 | 213/215 | 150.7 min | 257.3 | 531,825 | 98.0% | 34.5 | 58.8 | 1 OOM |
| Native `00f7408` | C=2 | 215/215 | 93.8 min | 177.4 | 370,689 | 98.0% | 34.8 | 65.9 | 1 OOM |
| Native `9305661` (C=4) | C=4 | 215/215 | 50.0 min | 182.6 | 356,699 | 97.6% | 32.6 | 118.8 | 0 |
| Native `9305661` (C=6) | C=6 | 215/215 | 44.0 min | 228.2 | 333,453 | 97.8% | 24.4 | 126.3 | 0 |
| Native `942cb1e` (C=8) | C=8 | 215/215 | 36.8 min | 205.6 | 352,681 | 97.6% | 28.6 | 159.8 | 0 |
| **Native `e78d6a3` (C=8)** | **C=8** | **215/215** | **37.1 min** | **187.1** | **359,316** | **98.3%** | **32.0** | **161.3** | **1 fuzz child** |

### Per-task breakdown (`e78d6a3` C=8)

| Task | Score | Min | Reqs | Out tok | Cache % | Tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `json_patch` | 38/38 | 36.8 | 18 | 86,485 | 98.8% | 39.2 |
| `cron_next` | 47/47 | 34.9 | 25 | 75,861 | 99.3% | 36.2 |
| `expr_eval` | 53/53 | 31.2 | 17 | 58,678 | 97.6% | 31.3 |
| `semver` | 23/23 | 18.9 | 11 | 31,150 | 97.4% | 27.5 |
| `csv_fix` | 12/12 | 19.0 | 12 | 31,539 | 95.2% | 27.7 |
| `ttl_lru` | 12/12 | 19.6 | 16 | 32,895 | 98.8% | 28.0 |
| `shop_pricing` | 10/10 | 17.4 | 13 | 28,833 | 97.9% | 27.6 |
| `wordfreq` | 8/8 | 6.2 | 13 | 8,672 | 97.6% | 23.1 |
| `intervals` | 12/12 | 3.1 | 5 | 5,203 | 94.7% | 28.2 |
| **Total** | **215/215** | **37.1 wall (187.1 task-min)** | **130** | **359,316** | **98.3%** | **32.0 (161.3 agg)** |

- **215/215 hidden tests passed (`100%`), `187.1 task-min` (`-9.0%` vs `942cb1e`'s `205.6 task-min`), and `+11.9%` higher mean task throughput (`32.0` vs `28.6 tok/s`) despite generating `+6,635` more output tokens (`359,316` vs `352,681`) and `98.3%` prefix cache reuse (`4.74M / 4.83M` input tokens).**
- Wall time (`37.1 min` vs `36.8 min`) was bounded by `json_patch` randomly generating `+27%` more tokens (`86,485` vs `68,156`), running at **`39.2 tok/s`** vs `31.5 tok/s` on `942cb1e` (`+24.4%`).
- `>3K out` (`37` requests): **`36.6 tok/s` mean (`27.1–91.8`)** vs `31.3 tok/s` (`24.0–45.9`) on `942cb1e` (**`+16.9%`**).
- Watchdog terminated 1 runaway Python fuzz child (`expr_eval`, `age=121s>120s`); `expr_eval` still passed `53/53` with zero server impact.
- Raw receipt: `runs/2026-12-08-c8-bundle9-native-e78d6a3.json`.

## 2026-12-07: Full 9-task real-Pi `bundle9` at C=8 + `C=1..8` 22K Pi-cut sweep — GPU 3 index mirror, local GPU 3 head, and diagonal BF16 Tensor Core `Q4_K`/`Q5_K` MMA (`942cb1e`)

Same rig (`gargantua`, 4× RTX 3090), Mix-128G GGUF, and Pi harness (`thinking=high`, `temperature=1.0`), rebuilt at `942cb1e` (`ec7138e` + `cb76b1c` + `942cb1e`):
- **GPU 3 local mirror of `device_index_keys[3]`** (`ec7138e`): eliminates 42–53× PCIe P2P slowdown (`1,979 µs → ~37 µs`) in Layers 32/36 `indexer_score_tc_32x128_candidates_kernel` on GPU 3, reclaiming GPU 3's 256 MiB prefill index mirror and mirroring Layer 20 writes + prefix-cache restores bit-exactly.
- **Local GPU 3 `lm_head` projection during active peer waves** (`cb76b1c`): keeps `HeadShards` on GPU 3 whenever peer stages `0..2` are concurrently executing, removing `~730 µs` peer-backbone contention while preserving 4-way `HeadShards` when peers are idle (`C=1`).
- **4-row × 4-K-chunk diagonal BF16 Tensor Core MMA kernel (`gguf_kquant_diag4_mma_kernel`)** (`942cb1e`): replaces FP32 compute-bound `Q4_K`/`Q5_K` `M=1..2` dense projections with 32B-coalesced `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` (plus 4-way SplitK for narrow shapes `n <= 2048`), lifting dense throughput across all 7 projections from `392 → 636 GB/s` (`1.62×` at `M=2`, `1.28×` at `M=1`, zero spills).

### Controlled 22K real-Pi cut sweep (`384` out, `T=1.0`, `100%` warm cache)

| Wave | Baseline (`1dc7ddc`) | `cb76b1c` (+ index mirror & local head) | **`942cb1e` (+ Diag4 BF16 MMA)** | Gain vs `1dc7ddc` |
| --- | ---: | ---: | ---: | ---: |
| `C=1` warm (`cron_next`) | 71.66 tok/s | 75.84 tok/s | **86.66 tok/s** | **+20.9%** |
| `C=1` warm (`json_patch`) | 72.92 tok/s | 79.40 tok/s | **83.22 tok/s** | **+14.1%** |
| `C=4` warm (`all 4`) | 130.04 agg (33.45/s) | 141.88 agg (36.18/s) | **154.50 agg (39.79/s)** | **+18.8%** |
| `C=6` warm | 143.18 agg (24.56/s) | 157.11 agg (27.26/s) | **182.37 agg (31.52/s)** | **+27.4%** |
| `C=8` warm | 162.82 agg (21.18/s) | 189.79 agg (24.71/s) | **217.29 agg (28.32/s)** | **+33.5%** |

### Full 9-task `bundle9` scoreboard (all 9 tasks, heaviest-first order, 215 hidden tests)

| Run | Concurrency | Hidden tests | Wall time | Output tokens | Cache % | Mean task tok/s | Sustained agg tok/s | Watchdog / OOM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Maya `1.1.85` | C=2 | 213/215 | 150.7 min | 531,825 | 98.0% | 34.5 | 58.8 | 1 OOM |
| Native `00f7408` | C=2 | 215/215 | 93.8 min | 370,689 | 98.0% | 34.8 | 65.9 | 1 OOM |
| Native `9305661` (C=4) | C=4 | 215/215 | 50.0 min | 356,699 | 97.6% | 32.6 | 118.8 | 0 |
| Native `9305661` (C=6) | C=6 | 215/215 | 44.0 min | 333,453 | 97.8% | 24.4 | 126.3 | 0 |
| **Native `942cb1e` (C=8)** | **C=8** | **215/215** | **36.8 min** | **352,681** | **97.6%** | **28.6** | **159.8** | **0** |

### Per-task breakdown (`942cb1e` C=8)

| Task | Score | Min | Reqs | Out tok | Cache % | Tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `json_patch` | 38/38 | 36.1 | 16 | 68,156 | 94.1% | 31.5 |
| `cron_next` | 47/47 | 36.4 | 16 | 69,504 | 96.9% | 31.8 |
| `expr_eval` | 53/53 | 34.5 | 16 | 63,700 | 98.8% | 30.7 |
| `semver` | 23/23 | 26.3 | 22 | 42,708 | 99.1% | 27.1 |
| `csv_fix` | 12/12 | 18.7 | 13 | 27,794 | 98.7% | 24.8 |
| `ttl_lru` | 12/12 | 10.4 | 10 | 14,924 | 97.5% | 24.0 |
| `shop_pricing` | 10/10 | 23.2 | 17 | 36,215 | 98.4% | 26.0 |
| `wordfreq` | 8/8 | 10.9 | 11 | 15,477 | 96.5% | 23.8 |
| `intervals` | 12/12 | 9.1 | 8 | 14,203 | 96.8% | 26.0 |
| **Total** | **215/215** | **36.8 wall (205.6 task-min)** | **129** | **352,681** | **97.6%** | **28.6 (159.8 agg)** |

- **`36.8 min` wall time (`4.10×` faster than Maya `1.1.85`, `+26.5%` sustained aggregate throughput over `9305661` C=6) with 215/215 hidden tests passed and zero watchdog kills.**
- `>3K out` (`35` requests): `31.3 tok/s` mean (`24.0–45.9`). Largest mixed prefills under 7 active decodes: `15,675` uncached at `53.3K` ctx + `82` out in `14.83s`; `11,730` uncached at `67.2K` ctx + `93` out in `12.27s`.
- Raw receipt: `runs/2026-12-07-c8-bundle9-native-942cb1e.json`.

## 2026-12-07: Full 9-task real-Pi bundle head-to-head (C=4 vs C=6) — VRAM-mirrored `<=1024` prefill + 8K pipelined mixed prefill (`9305661`)

Same rig (`gargantua`, 4× RTX 3090), Mix-128G GGUF, and Pi harness (`thinking=high`, `temperature=1.0`), rebuilt at `9305661`:
- **VRAM KV mirroring for single-segment prefills (`32..=1,024` tokens)** in `pipeline.rs`: previously `prefill_chunk = None` skipped `prefill_index_keys` and `prefill_compressed_kv` VRAM mirrors for every chunk `<= 1,024` tokens, forcing repeated host PCIe KV reads across all 40 layers.
- **8,192-row pipelined mixed prefill** in `prefill.rs`: raised `scheduled_prefill_chunk(has_decode = true)` from `1,024` (serialized 1-GPU segment, `~139–144 tok/s`) to `8,192` (`8 × 1,024` segments pipelined across all 4 GPUs), cutting mixed `1,424`-token prefill from **`10.22s → 2.80s` (`3.65×`)** and mixed `22,410`-token cold prefill at C=4 from **`~150s → 20.36s` (`1,101 tok/s`, `~7.5×`)**.

### Full 9-task `bundle9` head-to-head scoreboard (all 9 tasks, heaviest-first LPT order, 215 hidden tests)

| Run | Concurrency | Hidden tests | Wall time | Output tokens | Cache % | Mean task tok/s | Sustained agg tok/s | Watchdog / OOM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Maya `1.1.85` | C=2 | 213/215 | 150.7 min | 531,825 | 98.0% | 34.5 | 58.8 | 1 OOM |
| Native `931686b` | C=2 | 215/215 | 143.0 min | 433,337 | 92.0% | 26.4 | 50.5 | 1 retry |
| Native `00f7408` | C=2 | 215/215 | 93.8 min | 370,689 | 98.0% | 34.8 | 65.9 | 1 OOM |
| **Native `9305661` (C=4)** | **C=4** | **215/215** | **50.0 min** | **356,699** | **97.6%** | **32.6** | **118.8** | **0** |
| **Native `9305661` (C=6)** | **C=6** | **215/215** | **44.0 min** | **333,453** | **97.8%** | **24.4** | **126.3** | **0** |

### Per-task breakdown (`9305661` C=4 vs C=6)

| Task | C=4 score | C=4 min | C=4 out tok | C=4 tok/s | C=4 cache | C=6 score | C=6 min | C=6 out tok | C=6 tok/s | C=6 cache |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `json_patch` | 38/38 | 33.0 | 61,695 | 31.2 | 98.5% | 38/38 | 42.5 | 64,367 | 25.2 | 97.2% |
| `cron_next` | 47/47 | 28.7 | 53,762 | 31.3 | 95.2% | 47/47 | 43.7 | 68,993 | 26.3 | 98.5% |
| `expr_eval` | 53/53 | 45.9 | 86,721 | 31.5 | 97.8% | 53/53 | 42.2 | 63,691 | 25.1 | 97.6% |
| `semver` | 23/23 | 15.2 | 27,959 | 30.7 | 96.8% | 23/23 | 30.0 | 40,378 | 22.4 | 97.6% |
| `csv_fix` | 12/12 | 9.8 | 18,752 | 31.7 | 97.7% | 12/12 | 26.9 | 36,166 | 22.4 | 98.1% |
| `ttl_lru` | 12/12 | 15.3 | 28,331 | 30.9 | 98.6% | 12/12 | 10.8 | 14,234 | 21.9 | 97.7% |
| `shop_pricing` | 10/10 | 12.6 | 23,125 | 30.7 | 97.6% | 10/10 | 9.2 | 12,251 | 22.1 | 96.5% |
| `wordfreq` | 8/8 | 16.8 | 45,317 | 45.0 | 98.2% | 8/8 | 15.9 | 23,434 | 24.6 | 98.5% |
| `intervals` | 12/12 | 5.5 | 11,037 | 33.7 | 98.0% | 12/12 | 6.9 | 9,939 | 24.1 | 97.3% |
| **Total** | **215/215** | **50.0 wall** | **356,699** | **32.6 (118.8 agg)** | **97.6%** | **215/215** | **44.0 wall** | **333,453** | **24.4 (126.3 agg)** | **97.8%** |

- **C=6 beat C=4 on sustained aggregate throughput (`126.3` vs `118.8 tok/s`, `+6.3%`) and wall time (`44.0` vs `50.0 min`) with zero prefix-cache thrashing (`97.8%` vs `97.6%`).** Starting the three heaviest tasks first (`json_patch`, `cron_next`, `expr_eval`) kept all three finishing within 90s of each other (`42.2m / 42.5m / 43.7m`), while 6 slots absorbed Pi tool/pytest slack so all 4 GPUs stayed saturated.
- **Mixed prefill cliff eliminated in live runs:** `10,058` uncached tokens at `86.2K` context (C=4) + `277` output tokens completed in `18.6s`; `8,120` uncached tokens at `32.1K` context (C=6) + `107` output tokens completed in `11.9s` (vs `101.1s` for `14.6K` uncached pre-fix).
- Raw receipts: `runs/2026-12-07-c4-bundle9-native-9305661.json` and `runs/2026-12-07-c6-bundle9-native-9305661.json`.

## 2026-12-07: Tier-1 real-Pi replay + C=8 22K + Tier-2 Pack B (C=2) — windowed C=2 re-probing and deferred batched DSpark seeding (`69a7b69`)

Same rig (`gargantua`, 4× RTX 3090), Mix-128G GGUF, and Pi harness (`thinking=high`, `temperature=1.0`), rebuilt at `69a7b69` (`35eab23` + `69a7b69`):
- **Sliding-window C=2 `PairDraftWindow` with `</think>` wake-up and periodic re-probe** (`35eab23`): replaces frozen lifetime acceptance counters with a 6-step sliding window, `128 → 256` AR-token cooldown backoff, 2-step lightweight mini-probes, and immediate fresh 6-step wake-up on `</think>`.
- **Deferred batched DSpark KV seeding in `run_gguf_decode_microbatches`** (`69a7b69`): removes per-token `record_dspark_seed_rows` (88 MB/token `main_proj`/`wkv` reads + mid-wave 4-GPU cross-device barrier before `HeadShards`) across C=2..8, buffering up to 256 rows in `main_hidden` for one batched flush.

### Tier 1: Fixed-budget real-Pi 22K-token session cut replay (`tier1_bench.py`, `max_output_tokens=1024`) + C=8 22K

| Wave | C | Cuts | Cache % | Mean TTFT (ms) | `69a7b69` Decode TPS | Prior `f041c01` Decode TPS | Agg E2E TPS | Wall (s) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `C1_cold_semver` | 1 | `semver` | 0.0% | 18,393.2 | **69.33** | 69.21 | 30.87 | 33.17 |
| `C1_warm_cron` | 1 | `cron_next` | 100.0% | 74.5 | **71.66** | 71.50 | 71.35 | 14.35 |
| `C1_warm_patch` | 1 | `json_patch` | 100.0% | 82.8 | **72.92** | 72.83 | 72.55 | 14.11 |
| `C2_warm_pair1` | 2 | `cron_next`, `json_patch` | 100.0% | 117.8 | **60.16** | 60.93 | 72.71 | 16.16 |
| `C2_warm_pair2` | 2 | `expr_eval`, `semver` | 100.0% | 133.4 | **42.03** | 41.41 | **83.50** | 24.53 |
| `C4_warm_all4` | 4 | all 4 cuts | 100.0% | 198.9 | **36.10** | 35.39 | 112.54 | 27.99 |
| `C8_22K_warm_pi` | 8 | 2× all 4 cuts (`--max-num-seqs 8`, 384 out) | 100.0% | 420.4 | **21.21** | — | **163.54** | 18.78 |

- Raw Tier-1 receipt: `runs/2026-12-07-tier1-native-69a7b69.json` (`226.7s` total including `69.5s` boot).

### Tier 2: Pack B live Pi eval at C=2 (`cron_next`, `shop_pricing`, `ttl_lru`)

| Task | `69a7b69` score | `69a7b69` min | `69a7b69` out tok | `69a7b69` tok/s | `69a7b69` cache | Prior `00f7408` tok/s | Maya `1.1.85` tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cron_next` | 47/47 | 23.5 | 56,290 | **39.9** | 96.7% | 33.6 | 29.1 |
| `shop_pricing` | 10/10 | 8.5 | 19,680 | **38.5** | 94.4% | 32.6 | 31.2 |
| `ttl_lru` | 12/12 | 11.1 | 21,004 | 31.5 | 96.8% | 32.5 | 29.3 |
| **Pack B total** | **69/69** | **23.8 wall (43.2 task-min)** | **96,974** | **37.4 (67.8 agg)** | **96.3%** | — | — |

- Across the full 3-pack disjoint rotation (`Pack C` `73/73` + `Pack A` `73/73` + `Pack B` `69/69`), native `ds` passed **215/215 (100%) hidden tests** with `0` failures.
- Output tok/s per request (>3,000 tokens, all 10 requests): **42.0 tok/s** mean.
- Output tok/s per request (>3,000 tokens, concurrent C=2 99.4%–100.0% overlap, 9 requests): **39.1 tok/s** mean (**40.7 tok/s** across the 8 turns without a sibling 14.6K-token prefill; `ttl_lru` turn 1 ran at `26.2 tok/s` wall while interleaved with `cron_next`'s `14,569`-token uncached prefill). Shorter concurrent code turns reached **44.9–47.5 tok/s**.
- Solo tail (`cron_next`, `56,167` input / `100%` cached / `11,752` output): **67.7 tok/s** sustained.
- Watchdog kills: **0** (`43/43` requests clean).

Raw Pack B receipt: `runs/2026-12-07-c2-packb-native-69a7b69.json`.

## 2026-12-07: Tier-1 real-Pi replay + Tier-2 Pack A (C=2) — pipelined `B=2` DSpark drafting, C=2 prompt lookup, and coalesced `M=2` PCIe indexer (`f041c01`)

Same rig (`gargantua`, 4× RTX 3090), Mix-128G GGUF, and Pi harness (`thinking=high`, `temperature=1.0`), rebuilt at `f041c01`:
- **Pipelined `B=2` DSpark-5 drafting** across GPUs `0 → 1 → 2 → 3` with double-banked pinned inputs and `ev_prefill_received` backpressure (`draft_p50`: `~9.8 ms → 6.0–6.6 ms`, one final sync).
- **Per-stream C=2 prompt & decoded-output lookup** with exact one-hot rejection (`0.0 ms` draft when both hit, `~4.8 ms` when one hits; up to `150 tok/s` agg / `75 tok/s/stream` on verbatim copies).
- **Coalesced SMEM `M=2` indexer fix** in `ds_norm_rope.cu` (`n_tokens == 2` now routes through `indexer_score_tc_32x128_kernel` and `indexer_score_tc_32x128_candidates_kernel` instead of falling back to uncoalesced 16-byte direct `__ldg` PCIe reads when two slots differ), cutting 22K `M=2` verification `verify_p50` from **`111.1 ms → 69.5 ms`** (`-37.5%`, marginal wave cost `21.7 ms → 11.3 ms/wave`) and lowering `pair_draft_pays` break-even from `50%` to `40%`.

### Tier 1: Fixed-budget real-Pi 22K-token session cut replay (`tier1_bench.py`, `max_output_tokens=1024`)

| Wave | C | Cuts | Cache % | Mean TTFT (ms) | `f041c01` Decode TPS | Prior `5d4f5ad` Decode TPS | Agg E2E TPS | Wall (s) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `C1_cold_semver` | 1 | `semver` | 0.0% | 18,427.3 | **69.21** | 68.81 | 30.82 | 33.23 |
| `C1_warm_cron` | 1 | `cron_next` | 100.0% | 77.0 | **71.50** | 71.30 | 71.18 | 14.39 |
| `C1_warm_patch` | 1 | `json_patch` | 100.0% | 80.6 | **72.83** | 72.89 | 72.48 | 14.13 |
| `C2_warm_pair1` | 2 | `cron_next`, `json_patch` | 100.0% | 131.7 | **60.93** | 47.68 | 73.73 | 15.94 |
| `C2_warm_pair2` | 2 | `expr_eval`, `semver` | 100.0% | 126.2 | **41.41** | 41.28 | 82.30 | 24.88 |
| `C4_warm_all4` | 4 | all 4 cuts | 100.0% | 210.8 | **35.39** | 32.95 | 110.35 | 28.55 |

- `C2_warm` mean per-stream decode jumped from **44.48 → 51.17 tok/s/stream (+15.0%)**; inside `C2_warm_pair1`, fully concurrent 22K `cron_next` jumped from **33.34 → 57.30 tok/s (+71.9%)**.
- Raw Tier-1 receipt: `runs/2026-12-07-tier1-native-f041c01.json` (`228.0s` total including `69.8s` boot).

### Tier 2: Pack A live Pi eval at C=2 (`json_patch`, `intervals`, `semver`)

| Task | `f041c01` score | `f041c01` min | `f041c01` out tok | `f041c01` tok/s | `f041c01` cache | Prior `00f7408` tok/s | Maya `1.1.85` tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `intervals` | 12/12 | 6.7 | 15,056 | **37.5** | 97.8% | 35.3 | 29.3 |
| `semver` | 23/23 | 20.4 | 50,019 | **40.9** | 98.6% | 35.4 | 31.9 |
| `json_patch` | 38/38 | 36.7 | 105,183 | **47.7** | 98.0% | 34.0 | 29.9 |
| **Pack A total** | **73/73** | **37.0 wall (63.8 task-min)** | **170,258** | **44.5 (76.6 agg)** | **98.2%** | — | — |

- Output tok/s per request (>3,000 tokens, all 16 requests): **48.6 tok/s** mean (vs **42.6** on `5d4f5ad`, **36.8** on `00f7408`, **34.7** on Maya `1.1.85`).
- Output tok/s per request (>3,000 tokens, concurrent C=2 99.4%–100.0% overlap, 12 requests up to 61.2K ctx): **41.5 tok/s** mean (vs **38.8** on `5d4f5ad` **[+7.0%]**, **35.7** on `00f7408` **[+16.2%]**, **29.9** on Maya `1.1.85` **[+38.8%]**).
- Pure solo tail (`json_patch`, 94.1K–112.8K input / 99%–100% cached / 25,422 output across 3 turns): **73.2 tok/s** mean (**71.6 / 74.9 / 73.0 tok/s**).
- Watchdog kills: **0** (`42/42` requests clean).

Raw Pack A receipt: `runs/2026-12-07-c2-packa-native-f041c01.json`.

## 2026-12-07: Tier-1 real-Pi replay + Tier-2 Pack C (C=2) — stochastic early-abort, SM86 `Q4_K`/`Q5_K`/`MXFP4`/`M=2`, and C=2 paired `M=2` DSpark-5 (`5d4f5ad`)

Same rig (`gargantua`, 4× RTX 3090), Mix-128G GGUF, and Pi harness (`thinking=high`, `temperature=1.0`), rebuilt at `5d4f5ad` (`7b2f253`..`5d4f5ad`: row-by-row exact stochastic early abort, SM86 vectorized `MXFP4` DSpark MoE + staged `Q6_K` head, `Q4_K`/`Q5_K` bias-128 `M=1` and `M=2` GEMVs, direct `M=2` `IQ` MoE decode, and exact stochastic + greedy C=2 paired `M=2` DSpark-5 speculation).

### Tier 1: Fixed-budget real-Pi 22K-token session cut replay (`tier1_bench.py`, `max_output_tokens=1024`)

| Wave | C | Cuts | Cache % | Mean TTFT (ms) | Mean Decode TPS | Mean E2E TPS | Agg E2E TPS | Wall (s) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `C1_cold_semver` | 1 | `semver` | 0.0% | 18,206.2 | 68.81 | 30.96 | 30.96 | 33.08 |
| `C1_warm_cron` | 1 | `cron_next` | 100.0% | 73.4 | **71.30** | 71.01 | 71.01 | 14.42 |
| `C1_warm_patch` | 1 | `json_patch` | 100.0% | 81.7 | **72.89** | 72.54 | 72.53 | 14.12 |
| `C2_warm_pair1` | 2 | `cron_next`, `json_patch` | 100.0% | 127.3 | **47.68** | 47.07 | 70.85 | 16.58 |
| `C2_warm_pair2` | 2 | `expr_eval`, `semver` | 100.0% | 133.7 | **41.28** | 41.10 | 82.05 | 24.96 |
| `C4_warm_all4` | 4 | all 4 cuts | 100.0% | 226.1 | **32.95** | 32.75 | **130.28** | 31.44 |

Raw Tier-1 receipt: `runs/2026-12-07-tier1-native-5d4f5ad.json` (`234.3s` total including `73.1s` boot).

### Tier 2: Pack C live Pi eval at C=2 (`expr_eval`, `wordfreq`, `csv_fix`)

| Task | `5d4f5ad` score | `5d4f5ad` min | `5d4f5ad` out tok | `5d4f5ad` tok/s | `5d4f5ad` cache | Prior `00f7408` tok/s | Maya `1.1.85` tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wordfreq` | 8/8 | 6.7 | 14,639 | **36.6** | 97.6% | 33.0 | 30.8 |
| `csv_fix` | 12/12 | 14.7 | 31,022 | **35.2** | 97.6% | 33.6 | 28.2 |
| `expr_eval` | 53/53 | 27.8 | 64,091 | **38.4** | 94.7% | 42.1 | 48.5 |
| **Pack C total** | **73/73** | **28.1 wall (49.2 task-min)** | **109,752** | **37.2** | **95.9%** | — | — |

- Output tok/s per request (>3,000 tokens, all 8 requests): **42.6 tok/s** mean (vs **36.8** on `00f7408`, **34.7** on Maya `1.1.85`).
- Output tok/s per request (>3,000 tokens, concurrent C=2 ≥50% overlap, 7 requests): **38.8 tok/s** mean (vs **35.7** on `00f7408` **[+8.7%]**, **29.9** on Maya `1.1.85` **[+29.8%]**).
- Solo tail (`expr_eval`, `60,765` input / `58,936` cached / `19,414` output): **69.0 tok/s** sustained (vs **50.2 tok/s** on `00f7408` **[+37.5%]**).
- Watchdog note: `run_pack.py`'s runaway-child watchdog killed one unconstrained Python fuzz script in `expr_eval` at `121s` (`pid 273480`); `expr_eval` recovered cleanly without touching `ds` or Pi and passed `53/53` hidden tests. That `2.0 min` is included in `expr_eval`'s `27.8 min` above.

Raw Pack C receipt: `runs/2026-12-07-c2-packc-native-5d4f5ad.json`.

## 2026-12-07: two agents at a time (C=2), nine tasks — post-decode caching + non-greedy prompt lookup (`00f7408`)

Same rig (`gargantua`, 4× RTX 3090), Mix-128G GGUF, Pi harness (`thinking=high`, `temperature=1.0`), and exact nine-task C=2 schedule as the 2026-12-06 run below, rebuilt at `00f7408` with **post-decode KV prefix caching + decode-time `WindowBlock` capture** (`9a13033`) and **exact one-hot non-greedy prompt and decoded-output lookup** (`00f7408`).

| Task | Native `00f7408` score | `00f7408` min | `00f7408` out tok | `00f7408` tok/s | `00f7408` cache | Prior native `931686b` tok/s | Maya `1.1.85` tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ttl_lru` | 12/12 | 12.6 | 24,568 | 32.5 | 95.2% | 23.4 | 29.3 |
| `csv_fix` | 12/12 | 18.0 | 36,321 | 33.6 | 98.0% | 26.3 | 28.2 |
| `intervals` | 12/12 | 5.0 | 10,664 | 35.3 | 99.5% | 22.8 | 29.3 |
| `shop_pricing` | 10/10 | 6.6 | 12,823 | 32.6 | 99.0% | 28.2 | 31.2 |
| `wordfreq` | 8/8 | 9.2 | 18,209 | 33.0 | 98.8% | 24.8 | 30.8 |
| `semver` | 23/23 | 16.6 | 35,391 | 35.4 | 99.3% | 34.9 | 31.9 |
| `cron_next` | 47/47 | 43.9 | 88,502 | 33.6 | 94.1% | 26.7 | 29.1 |
| `json_patch` | 38/38 | 43.6 | 88,927 | 34.0 | 99.0% | 25.6 | 29.9 |
| `expr_eval` | 53/53 | 21.9 | 55,284 | 42.1 | 99.6% | 24.4 | 48.5 |
| **Total** | **215/215** | **93.8 active wall (177.4 task-min)** | **370,689** | **34.8** | **98.0%** | **26.4** | **34.5** |

"tok/s" is a task's output tokens divided by its minutes, so it includes prompt processing and tool time.

| Serving counters | Native `931686b` | Maya `1.1.85` | **Native `00f7408`** |
| --- | ---: | ---: | ---: |
| Hidden tests passed | 215/215 | 213/215 | **215/215** |
| Active wall time (min) | 143.0 | 150.7 | **93.8** |
| Requests | 116 | 139 | **119** |
| Input tokens (cached) | 5.18M (92.0%) | 8.45M (98.0%) | **5.21M (98.0%)** |
| Output tokens | 433,337 | 531,825 | **370,689** |
| Largest single output | 36,372 | 33,122 | **37,031** |
| Output tok/s per request, outputs over 3,000 tokens (all) | 28.7 | 34.7 | **36.8** |
| Output tok/s per request, outputs over 3,000 tokens (concurrent C=2 only) | 28.1 | 29.9 | **35.7** |

Post-decode prefix caching closed the entire cache-hit gap with Project Maya (**92.0% → 98.0%**, hitting **98.8%–99.6%** on six of the nine tasks). Under true two-agent concurrency (24 requests over 3,000 tokens overlapping another active agent for at least half their duration), per-stream throughput jumped from **28.1 tok/s** (`931686b`) to **35.7 tok/s** (**+27.0%**) — now **+19.4% faster per stream than Project Maya `1.1.85` (29.9 tok/s)**, with **215/215** hidden tests passed and **93.8 min** total wall time. During single-stream spans at `temperature = 1.0`, exact one-hot prompt and decoded-output lookup fired **516 times** (`1,384` accepted drafts, `2.68` mean accepted / `3.66` emitted tokens per step without running DSpark), helping `expr_eval`'s two solo tail requests sustain **50.2 tok/s** at 68K–77K cached tokens.

Notes:

- `expr_eval` passed all 26 of its own tests and all 53 hidden tests by `04:17:16 UTC` (21.9 min, 99.6% cache hit), then ran an unconstrained random fuzz script whose chained exponentiation grew Python (`pid 114355`) to 124.4 GiB anon-RSS and triggered the kernel OOM killer (killing idle `ds` at `04:33:38` and Python itself at `04:56:47`, matching Maya's identical `expr_eval` fuzz-script hang in C=1 below). The 39.5 minutes spent in the aborted fuzz command are excluded from `expr_eval`'s minutes, matching how Maya's C=1 run was scored.

Raw per-request data: `runs/2026-12-07-c2-native-00f7408.json`.

## 2026-12-06: two agents at a time (C=2), nine tasks

Same servers, GGUF, harness and sampling as the C=1 run below, with our engine rebuilt at `931686b` (including all three prompt fixes) and Project Maya 1.1.85 on `maya-ds4-abl-512-p4`. Both servers started with `ttl_lru` and `csv_fix` and launched the next task in order as each slot finished, keeping at most two agents running at once. Minutes are exact Pi session times from first prompt to final reply.

| Task | Native score | Native min | Native output tokens | Native tok/s | Maya score | Maya min | Maya output tokens | Maya tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ttl_lru` | 12/12 | 9.7 | 13,666 | 23.4 | 12/12 | 39.4 | 69,206 | 29.3 |
| `csv_fix` | 12/12 | 20.9 | 33,083 | 26.3 | 12/12 | 13.5 | 22,804 | 28.2 |
| `intervals` | 12/12 | 4.8 | 6,626 | 22.8 | 12/12 | 7.9 | 13,917 | 29.3 |
| `shop_pricing` | 10/10 | 12.1 | 20,509 | 28.2 | 10/10 | 15.6 | 29,138 | 31.2 |
| `wordfreq` | 8/8 | 17.8 | 26,501 | 24.8 | 8/8 | 25.6 | 47,254 | 30.8 |
| `semver` | 23/23 | 19.0 | 39,796 | 34.9 | 23/23 | 9.8 | 18,734 | 31.9 |
| `cron_next` | 47/47 | 96.4 | 154,269 | 26.7 | 47/47 | 36.9 | 64,316 | 29.1 |
| `json_patch` | 38/38 | 45.9 | 70,618 | 25.6 | 36/38 | 44.6 | 79,999 | 29.9 |
| `expr_eval` | 53/53 | 46.6 | 68,269 | 24.4 | 53/53 | 64.1 | 186,457 | 48.5 |
| **Total** | **215/215** | **143.0 active wall (273.3 task-min)** | **433,337** | **26.4** | **213/215** | **150.7 wall (257.3 task-min)** | **531,825** | **34.5** |

"tok/s" is a task's output tokens divided by its minutes, so it includes prompt processing and tool time.

| Serving counters | Native | Maya |
| --- | ---: | ---: |
| Requests | 116 | 139 |
| Input tokens (cached) | 5.18M (92.0%) | 8.45M (98.0%) |
| Output tokens | 433,337 | 531,825 |
| Largest single output | 36,372 | 33,122 |
| Output tok/s per request, outputs over 3,000 tokens (all) | 28.7 | 34.7 |
| Output tok/s per request, outputs over 3,000 tokens (concurrent C=2 only) | 28.1 | 29.9 |

Native passed every hidden test (**215/215**); Maya passed **213/215**, missing two `json_patch` edge cases (`test_rfc_examples`, `test_move_same_path_and_copy`). Under true two-agent concurrency (requests over 3,000 tokens overlapping another active agent for at least half their duration), per-stream decode speed was close: **28.1 tok/s** on native vs **29.9 tok/s** on Maya (~6% gap). Maya's unweighted 9-task average (`34.7 tok/s`) is pulled up by a 43-minute solo tail on `expr_eval` (`134,905` tokens at `57.8 tok/s` after `json_patch` finished).

The main end-to-end difference at C=2 is prefix-cache reuse after decode. Our engine cached **92.0%** of input tokens against Maya's **98.0%**, because `ds-rig` currently caches only the prefilled prompt prefix and not the tokens generated during decode. After a long reply (e.g. `in=22,412`, `out=16,930`), the next turn (`in=39,384`) hit only `22,411` cached tokens and spent 116 s re-prefilling its own output; adding post-decode KV caching is the clearest single win for multi-turn coding throughput on the rig.

Notes:

- Native ran in two bursts (tasks 1–6 in 46.1 min, then tasks 7–9 in 96.9 min; 143.0 min active wall time) because the orchestrator hit a provider rate limit between `semver` and `cron_next`.
- Native's first `cron_next` attempt ended on turn 1 after 227 tokens because the model wrote tool-call tags (`<bash_k2_INPUT>`) as plain text; the table uses the retry, matching how Maya's identical turn-1 failure was handled in C=1.
- Maya enforces a 32,768-token thinking budget per turn (observed closing `expr_eval`'s final long thought at 32,780 tokens); native has no thinking cap (largest single reply 36,372 tokens).

Raw per-request data: `runs/2026-12-06-c2-native-931686b.json` and `runs/2026-12-06-c2-maya-1.1.85.json`.

## 2026-12-06: same agent prompt, many replies (is the token gap the engine?)

The one-agent run below left a question: Maya's agents wrote 1.8× as many tokens. To separate the engine from chance, four real agent sessions from that run were cut just before their first long reply, the first implementation turn, and each cut was sent 4 times to each server, 4 requests at a time. Cuts: `cron_next` and `expr_eval` from native sessions, `json_patch` and `semver` from Maya sessions (`replay/cut.py` rebuilds Pi's request from the Pi session file). Native: `931686b` (with the three prompt fixes below). Maya 1.1.85 by two routes: its chat path, whose prompt tokens are identical to native's (checked id by id), and its Responses path, which Pi uses and which adds `"type": "function"` to each tool definition (78 tokens).

| Cut | Native mean output tokens | Maya chat mean | Maya Responses mean |
| --- | ---: | ---: | ---: |
| `cron_next` | 20,294 | 20,066 | 23,237 |
| `json_patch` | 25,281 | 21,749 | 25,033 |
| `expr_eval` | 11,853 | 12,861 | 8,853 |
| `semver` | 6,886 | 12,359 | 10,266 |
| **All 16 replies** | **16,078** | **16,759** | **16,847** |

The engines write the same amount on the same prompt: native minus Maya chat is −680 tokens a reply, p = 0.81 (permutation test within cuts); the Responses-path tool format makes no difference either (p = 0.97). Single replies to one prompt ranged from 129 to 36,853 tokens. The token gap in the one-agent run is therefore chance in how the sessions unfolded, not the engine. One Maya chat reply (1 of 32 Maya replies, 0 of 16 native) wrote its tool call as plain text instead of DSML. With four requests generating together, native generated 30.9 tok/s per reply against Maya's 17.7–18.9 (replies over 3,000 tokens; time includes reading the 22K-token prompt).

Prompt fixes found while checking that both engines see the same tokens (each now matches DeepSeek's reference encoder and Maya's chat path): tool-definition keys kept in the client's order (`0505ad5`); a kept turn with no reasoning written as `<think></think>`, and a reasoning item with both content and summary written once (`b9dc244`); control-token text inside request data encoded as plain text (`931686b`).

Raw replies: `runs/2026-12-06-cut-replay.jsonl`.

## 2026-12-05: one agent at a time (C=1), nine tasks

Same servers, GGUF, harness and sampling as the four-agent run below, plus the three harder tasks (`cron_next`, `json_patch`, `expr_eval`). Each engine ran the nine tasks one after another, so only one agent used the server at a time. Minutes are exact T3 run times, from the run's start to its completion.

- Native engine: the `8bb3242` release binary. It sorted tool-definition keys alphabetically, unlike DeepSeek's reference encoder; `0505ad5` fixed that after this run (about 0.1% of the prompt; see below).
- Project Maya 1.1.85: `maya-ds4-abl-512-p4`.

| Task | Native score | Native min | Native output tokens | Native tok/s | Maya score | Maya min | Maya output tokens | Maya tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ttl_lru` | 12/12 | 9.8 | 25,518 | 43.6 | 12/12 | 11.6 | 36,006 | 51.6 |
| `csv_fix` | 12/12 | 11.1 | 30,710 | 46.2 | 12/12 | 7.3 | 23,675 | 54.3 |
| `intervals` | 12/12 | 2.1 | 5,870 | 46.1 | 12/12 | 1.9 | 5,580 | 49.2 |
| `shop_pricing` | 10/10 | 9.6 | 26,861 | 46.8 | 10/10 | 4.9 | 15,544 | 52.8 |
| `wordfreq` | 8/8 | 7.1 | 19,561 | 45.9 | 8/8 | 4.5 | 14,526 | 53.3 |
| `semver` | 23/23 | 13.8 | 38,836 | 46.9 | 23/23 | 17.4 | 59,214 | 56.8 |
| `cron_next` | 47/47 | 12.6 | 37,658 | 49.7 | 47/47 | 47.3 | 159,717 | 56.3 |
| `json_patch` | 38/38 | 20.6 | 61,002 | 49.5 | 38/38 | 34.1 | 116,661 | 57.0 |
| `expr_eval` | 53/53 | 22.2 | 62,694 | 47.0 | 53/53 | 35.8 | 115,555 | 53.8 |
| **Total** | **215/215** | **108.8** | **308,710** | **47.3** | **215/215** | **164.8** | **546,478** | **55.3** |

"tok/s" is a task's output tokens divided by its minutes, so it includes prompt processing and tool time.

| Serving counters | Native | Maya |
| --- | ---: | ---: |
| Requests | 141 | 127 |
| Input tokens (cached) | 5.89M (94.4%) | 6.62M (97.8%) |
| Output tokens | 308,710 | 546,478 |
| Largest single output | 21,705 | 35,092 |
| Output tok/s per request, outputs over 3,000 tokens | 49.2 | 56.0 |

Both engines passed every hidden test again. At one agent, Maya generated about 14% faster per request (56.0 against 49.2 tok/s), with DSpark on for both. Our engine still finished the suite in 108.8 minutes against 164.8, because Maya's agents wrote 1.8× as many tokens, mostly on `cron_next`, `json_patch` and `expr_eval`. In the four-agent run the opposite happened: our engine's agents wrote 39% more. With one sampled run per task, a single long detour can change a task's tokens by two to four times, so the token difference is not attributed to either engine yet.

Notes:

- Maya's first `cron_next` session ended after 107 tokens: the model wrote tool-call tags as plain text and Pi ended the session. The table uses the retry.
- Maya's `expr_eval` agent ran a fuzz script that evaluated chained powers such as `4 ** 4 ** 4 ** 4` with Python's `eval`. It never finished, and Pi gives commands no time limit. The script was stopped after 215.8 minutes, and that time is removed from the task's minutes.
- Prompt check: a captured Pi request rendered by both engines differed by 22 of 21,150 tokens. Our engine sorted tool-definition keys (fixed in `0505ad5`), and it turns control-token text inside messages, such as a literal `<think>`, into control tokens, where Maya keeps it as text.
- Pi under T3 loads this repository's `AGENTS.md` into every agent's prompt (about 9,000 tokens), on both engines.

Raw per-request data: `runs/2026-12-05-c1-native-8bb3242.json` and `runs/2026-12-05-c1-maya-1.1.85.json`.

## 2026-12-05: native 4×3090 engine against Project Maya

Both servers ran Mix-128G (DeepSeek-V4.1-Flash-1017) on gargantua's four RTX 3090s, one at a time with nothing else on the GPUs. Harness: one T3 Code `pi` child per task at thinking `high`, default sampling (temperature 1.0). Schedule: four tasks started together (`ttl_lru`, `csv_fix`, `intervals`, `shop_pricing`), and `wordfreq` then `semver` started as earlier tasks finished, so at most four ran at once.

- Native engine: `ds serve --engine rig` at `8bb3242`, four 1M-token KV slots, DSpark on. Pi model `server60-ds/deepseek-ai/DeepSeek-V4.1-Flash-1017`.
- Project Maya 1.1.85: config `maya-ds4-abl-512-p4` (512K × 4, DSpark on), through the profile gateway. Pi model `maya/maya/DeepSeek-v4.1-flash-512k`.

| Task | Native score | Native min | Maya score | Maya min |
| --- | ---: | ---: | ---: | ---: |
| `ttl_lru` | 12/12 | 50.6 | 12/12 | 18.5 |
| `csv_fix` | 12/12 | 49.2 | 12/12 | 32.8 |
| `intervals` | 12/12 | 14.7 | 12/12 | 12.4 |
| `shop_pricing` | 10/10 | 32.6 | 10/10 | 35.0 |
| `wordfreq` | 8/8 | 13.2 | 8/8 | 15.0 |
| `semver` | 23/23 | 34.4 | 23/23 | 21.2 |
| **Total** | **77/77** | **62.5 wall** | **77/77** | **39.7 wall** |

| Serving counters | Native | Maya |
| --- | ---: | ---: |
| Requests | 96 | 72 |
| Input tokens (cached) | 3.78M (93.4%) | 2.40M (95.7%) |
| Output tokens | 222,817 | 160,578 |
| Largest single output | 19,906 | 17,448 |
| Output tok/s per request, outputs over 3,000 tokens | 21.6 | 21.3 |

Both engines passed every hidden test, so this suite did not separate them on quality: every task was solved by both. Per-request generation speed under four-agent load was the same. Maya finished 37% sooner because its agents made 25% fewer requests and generated 28% fewer tokens; most of the gap is `ttl_lru` (50.6 against 18.5 minutes). With one sampled run per task, that difference in agent behaviour is not attributable to either engine. The native counters include about one minute of work from two sessions that were cancelled and restarted to keep concurrency at four.

