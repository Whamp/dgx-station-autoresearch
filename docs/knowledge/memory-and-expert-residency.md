# Memory and expert residency on Gargantua

The four RTX 3090s provide 24 GiB each. The operating system has ~123 GiB
usable DDR4 and zero swap. Engram backing lives on the 1.9 TiB NVMe mount
at `/mnt/models-2tb`. The sizes below describe checkpoint data or derived
budgets. Report actual per-tier residency for every measured run.

| Data | Size | Placement to evaluate |
| --- | --- | --- |
| DeepSeek Mix-128G model GGUFs | 107 GiB | Layer and expert residency across four GPUs and DDR4 |
| DeepSeek Maya-S model GGUFs | 166 GiB | Same tiers, with more weights staged from DDR4 |
| Engram-Q6_K | 151 GiB | NVMe backing, bounded CPU cache, and reusable host staging |
| Mix-128G draft and vision | 7.5 GiB draft and 926 MiB vision | Budget optional assets separately |
| Compressed MLA KV | 890 bytes per token (3.125 KiB with `bf16`) | Native packed FP4 paged KV, with a measured device and pinned DDR4 split |
| Runtime | Measure per device and on host | Reserve activations, scratch, staging buffers, cache metadata, runtime overhead, and safety headroom before weight placement |

The HTTP server and local CLI format typical prompts in a reusable 4 MiB
arena. When a prompt outgrows its arena, its UTF-8 buffer moves to the
host heap for the rest of that request. Tokenization and the model's
input-plus-generation limit then apply to the complete prompt.

Inspect per-device headroom with passive `nvidia-smi`. A single aggregate can
hide a full device. Check Maya gateway traffic and device ownership before
starting an isolated run in an approved idle window.

## Placement and bandwidth

PCIe peer-to-peer is available on all six pairs on the single NUMA node.
All four GPUs use Gen4 ×16. The Cycle 11 transfer probe measured
26.20–26.27 GB/s host to device and 26.11–26.27 GB/s on the 12 directed
peer paths. Concurrent DMA, peer traffic, and the effective rate inside
a model step need separate measurements. Each GPU runs ten consecutive
backbone layers.

Keep hot expert weights near their compute. Stage cold rows through reusable
pinned DDR4 buffers and overlap copies with independent GPU work. Keep each
staging bank live until its consumer completes. The Zen 2 host can use
AVX2/FMA/F16C for quantized unpacking. Avoid `pdep` in the IQ1_S and IQ2 hot
paths. Measure CPU Engram lookup, cold NVMe reads, host cache hits, and DMA
separately to identify the critical path.

Maya-S exceeds 96 GiB VRAM by 70 GiB before any KV or scratch reservation.
Mix-128G exceeds it by 11 GiB under the same optimistic assumption. Both
are lower bounds on weights outside VRAM. Actual device headroom and
resident draft and vision bytes raise the amount needed off device. Engram
alone exceeds Linux-usable DDR4. Keep its cache bounded so that other host
allocations and the live system have room.

## Live placement during GGUF decode

The loader uses checkpoint routing counts to place the initial weights. During
decode and speculative verification the router also records the experts it
actually selects. For a partially resident backbone layer whose experts share
one native layout, the loader reserves up to 16 of its lowest-ranked local
expert slots. At 1 GiB or more of cold backing, the limit is four slots.
Undrafted Maya-S with four device-indexed KV slots raises this limit to eight.
One slot stays free for uploads. The other slots start with their original weights. All selected experts retain a pinned host copy. Fully resident layers
and layers with incompatible formats keep their startup placement.

A low-priority stream copies all three matrices into the free slot. After the
copy completes and the stage finishes reading its previous mapping, the
scheduler updates two descriptors on the compute stream. The evicted slot
becomes the next free slot. A stage starts at most two uploads per wave, with
at most one in flight per layer. The default prefill reads the published GPU
table and takes a matching snapshot for CPU-dispatched expert GEMMs. The
mapping stays fixed until prefill finishes. Optional slab-staged prefill uses
its own descriptor table. The cache uses the existing expert VRAM budget.
Its pinned host copies and descriptor tables add memory overhead.

`DS_GGUF_LIVE_EXPERTS=0` selects the static control at launch. The per-GPU
`ds_gguf_expert_*` counters at `/metrics` report observed routes, VRAM hits,
completed promotions, and uploaded weight bytes. Divide hits by routes for the
observed backbone decode and verification hit rate. A rejected speculative row
still counts if the target evaluated it.

The eight-slot Maya-S policy lets seven experts change during serving. Its
extra pinned backing costs 1.64 GiB across the rig. Reusing one BF16 index
transfer buffer saved 1.875 GiB on the same host. [Measured placement and
serving results](../../results/cycle52-mayas-live-experts.json)

## KV capacity

Each token adds 2.5 compressed rows across the four source layers. In the
default packed format each row is 288 bytes of FP4 KV codes and E4M3 scales
plus a 68-byte FP4 index key with power-of-two scales: 890 bytes per token,
or 13.9 KiB per 16-token page, before metadata. This is DeepSeek-V4.1's
reference rounding, stored as codes. `DS_GGUF_KV_FORMAT=bf16` stores the
unrounded values at 3,200 bytes per token (50 KiB per page). The 128-token
window is rounded to FP8 values and stored in BF16 in both formats.

| Tokens per request including generation | One slot | Four slots (default) | Eight slots (explicit) | Four slots, `bf16` |
| --- | ---: | ---: | ---: | ---: |
| 524,288 | 0.43 GiB | 1.74 GiB | 3.48 GiB | 6.25 GiB |
| 1,048,576 | 0.87 GiB | 3.48 GiB | 6.95 GiB | 12.5 GiB |

Measured on Maya-S, the four 1M slots reserve 3.74 GiB in total: 2.98 GiB of pinned row storage, 0.17 GiB of pinned index staging, and 0.93 GiB of GPU index keys including the mirror. The `bf16` toggle reserves 13.50 GiB for the same slots. Eight 1M slots reserve 7.48 GiB and now fit. [Receipt](../../evals/agent_coding/runs/2026-12-10-maya-s-reference-kv-format.json)

Size scratch, window state, metadata, prefix cache, and runtime headroom
in addition to this payload. With reference-counted sharing, exact matching
prefix pages count once across streams. Verify reuse on different tails
and after tool-call continuations. Report unique token capacity, actual
allocated bytes, tested simultaneous requests, and context lengths.
Admission must reject excess input explicitly and preserve required KV
for admitted requests. Run retrieval and reasoning checks with generation
headroom at both 512K and 1M.


## Prefix snapshots on the 128 GB rig

The four active KV slots reserve 3.48 GiB of packed compressed payload (12.50 GiB with the `bf16` toggle). On the four-GPU pipeline the host part of that payload is pinned only as requests use it; see [Host KV pinned on demand](#host-kv-pinned-on-demand). A second host cache stores prefix snapshots for reuse after a request releases its slot. The engine budgets that cache separately at 16 GiB.

Before saving optional 128-token window blocks, the engine reserves 6 GiB of Linux available memory, the pending window copies, and the estimated bytes of the complete snapshot. When the snapshot cache reaches its byte limit, it releases historical window blocks from older entries first. Exact tail-window and compressed state can still serve a repeat or a nearby suffix. An earlier branch can reuse only the contiguous window coverage that remains. When there is too little host memory for even the complete snapshot, the snapshot goes to the NVMe tier described below. Without that tier, the active request finishes and a later request recomputes the prompt.

On the 166 GiB Maya-S checkpoint, the original cache crossed the private test's 5 GiB host cutoff during a 131K request. With the host budget, the same four-slot server returned the ledger value 47 at 16,411 and 131,099 input tokens. Minimum available memory measured 5.84 GiB. [Hardware receipt](../../results/cycle38-host-prefix.json)

When two saved continuations have matching compressed KV or index data, their
host snapshots share the equal 512 KiB chunks. The comparison checks every BF16
word, including its sign and payload bits. A partial restoration reads only the
requested rows. The 16 GiB host cache budget charges each shared KV or index allocation once.
Evicting one snapshot keeps that allocation charged while another still owns it.
Private data and optional sliding-window copies retain their conservative charges.
The engine still checks available Linux RAM before allocating a snapshot. Four first-use
branches of one 524K prefix finished in 4.08 seconds, down from 7.21 seconds
with independent copies. [Branch measurements](../../results/cycle44-prefix-branches.json)

Four cached Mix branches with distinct audit codes also decoded together at
1,048,277 input tokens per request, with 256 output tokens reserved apiece.
The earlier first-use test of a deep edit timed out. Charging shared memory
once retained a 917,444-token restart point, and the first edit then answered
in 111.61 seconds. [Deep edits and concurrent replay](../../results/cycle55-shared-cache-budget.json)

### NVMe tier for prefix snapshots

The 2026-12-09 context sweep showed the 6 GiB reserve switching the cache off. With DSpark loaded at 512K or 1M, Linux reported only 4.3–5.4 GiB available, so the engine saved no snapshot and captured no window block. Every 22K-token agent turn then prefilled from token 0 in about 28 seconds, and four concurrent turns waited up to 126 seconds for a first token. [Sweep receipt](../../evals/agent_coding/runs/2026-12-09-maya-s-context-sweep.json)

The engine now follows Project Maya's pattern and writes this state to the repository's NVMe drive instead of dropping it. The tier lives in `crates/ds-engine/src/model/prefix_disk.rs`:

- When RAM above the reserve cannot take a snapshot, the engine writes its tail rings and compressed KV rows to `./cache/prefix-snapshots/` straight from pinned memory. It also moves the snapshot's window blocks to disk.
- When RAM is short, window blocks drain from the pinned bounce banks straight into files.
- Under memory pressure, the oldest RAM snapshots move to disk instead of being dropped. The engine stops once the moved bytes cover the shortfall.
- A restore reads back only the rows it needs, so the restored bytes are the same as from RAM. A read failure turns the restore into a cold prefill.
- A file is removed when its last owner drops. The engine empties the folder at startup.
- The files may hold 128 GiB, and every write leaves 64 GiB free on the drive.
- Writes use `O_DIRECT` through a 4 MiB page-aligned staging buffer. Buffered writes had to take page cache from a host that is almost all pinned memory, so the kernel reclaimed every page synchronously: one 918 MB spill took 26.7 s, against 0.37 s with `O_DIRECT`. [O_DIRECT receipt](../../evals/agent_coding/runs/2026-12-09-maya-s-decode-breakdown/receipt-phase2-odirect.json)

Status: CPU unit tests cover byte-exact round trips, chunk sharing, block sharing and file lifetime. The four-GPU parity test with the disk tier forced on (`rig_post_decode_snapshot_from_nvme_matches_fresh_prefill_logits_bit_exact`) passes and gives the same logits as the RAM tier, bit for bit. A rerun of the 512K and 1M DSpark agent sweep shows every wave 93–100% cached: 512K C=4 rose from 13.5 to 86.7 tok/s with TTFT 0.74 s instead of 79 s, 512K C=6 and C=8 now finish, and 1M C=4 rose from 13.2 to 85.8 tok/s. [NVMe tier receipt](../../evals/agent_coding/runs/2026-12-09-maya-s-nvme-prefix-tier.json)

### Host KV pinned on demand

Before this change, each slot pinned the host part of its compressed KV for the full context at load. That is 2.5 KiB per token per slot: 5 GiB for 8 × 256K, 10 GiB for 8 × 512K and 20 GiB for 8 × 1M. The agents use about 22K tokens each, so almost all of it sat idle. It also pushed the prefix cache onto NVMe at 512K and made 8 × 1M impossible.

The engine now pins it as requests need it. The code is `crates/ds-cuda/src/kv_host.rs` and `crates/ds-engine/src/model/kv_host.rs`:

- `SlotPinnedHostBuf` reserves the whole slot-major range with one `mmap(MAP_NORESERVE)`, so unused pages hold no RAM. It pins 32 MiB chunks from the start of each slot with `cudaHostRegister(Portable | Mapped)` and checks that the GPU address equals the host address, so kernels keep the old `slot * slot_len` layout. A release unregisters the chunks and returns the pages with `MADV_DONTNEED`.
- At admission the scheduler reserves the slot's rows for prompt + `max_output_tokens` + 64 speculative tokens. A slot keeps rows it pinned for an earlier, longer request. When RAM would drop below a 3 GiB reserve, the engine first releases idle slots (after a sync on all four GPUs), then spills and drops prefix snapshots. If that is still not enough, the request waits behind running work, or fails with a clear error when nothing is running. Input is never truncated.
- Every GPU pass checks its rows first and pins any missing chunk, so a GPU never reads an unpinned page. Post-decode snapshots are copied before the next admission can release a slot. The TLA+ spec `specs/KvHostPin.tla` checks both rules, with two broken variants and a trace from the real admission code.
- Load fails early when the RAM left after weights cannot hold one full-context request plus the 3 GiB reserve.
- `DS_GGUF_EAGER_KV=1` pins everything at load. Probe and single-device paths always pin everything.
- `kv_host_pinned_gib` on `/health`, `ds_kv_host_pinned_bytes` on `/metrics`, and "Pinned slot KV" and "Released idle slot KV" log lines (at `RUST_LOG=info`) show the pinned amount.

**Why 4 KiB pages, not huge pages.** The external note `offload-memory/hugepage-pinned-host-arena.md` recommends registering 2 MiB transparent huge pages and warns about reclaim stalls. Measured here with a 32 MiB chunk:

| Condition | Huge pages | 4 KiB pages |
|---|---|---|
| Idle host, register | 3.0 ms | 15.5 ms |
| Page cache filling RAM (105 or 113 GiB held), register median | 33–36 ms | 13.3 ms |
| Same, p90 / max | 123–129 / 230–298 ms | 15 / 19 ms |
| GPU random 1 KiB row gather | 26.25 GB/s | 26.24 GB/s (`cudaHostAlloc`: 26.26) |

The GPUs read both at the same speed because this host has no IOMMU translation cost, so the note's bandwidth gain does not apply. Under the normal serving state (Maya-S in page cache, RAM nearly full) huge pages register slower and stall up to 0.3 s while the kernel compacts memory. The buffer therefore asks for 4 KiB pages (`MADV_NOHUGEPAGE`). Unregistering takes 0.8 ms per chunk and `MADV_DONTNEED` 4.8 ms per GiB. In the server, a 22K request's first use of a slot pins 4 chunks (128 MiB) in 75–87 ms. A second note the task named, `kv-cache/elastic-kv-shared-with-expert-cache.md`, is not in the reference clone and was not used.

**Measured** (Maya-S, DSpark on, agent sweep driver, `8c6b8b9`):

- Parity: the RAM and NVMe post-decode snapshot tests and the scheduler prefix-cache parity test pass bit for bit, with on-demand and with eager pinning.
- 256K × 8: decode and TTFT match `main` within noise. Pinned KV is 1.0 GiB instead of 5.0 GiB, and available RAM after the sweep is 9.7 GiB instead of 6.0 GiB.
- 512K × 8: pinned KV 1.0 GiB instead of 10 GiB. Available RAM stays at 10.6–16 GiB instead of 3.7–5.3 GiB. Agent TTFT drops from 0.74 to 0.45 s at C=4 and from 1.4 to 0.87 s at C=8. Decode is unchanged.
- 1M × 6 (new): every agent wave completes, 100% cached; C=4 82.0 tok/s at 0.40 s TTFT, C=6 80.1 tok/s at 0.58 s.
- Full-slot reservations at 1M × 6: six concurrent requests without `max_output_tokens` each reserve 2.5 GiB. Pinning one takes 1.5–1.7 s on the scheduler thread, which stalls every running stream once per slot. Releasing idle slots took 0.4–1.5 s. In the second wave all six completed: four ran while two waited, idle slots were released, and pinned KV peaked at 10 GiB with 4.5 GiB of RAM still available. In the first wave, right after load, all six failed with GPU out-of-memory errors in decode graph capture and the embedding kernel.
- 1M × 8 (new): it loads and serves short prompts. In two of three runs, the first cold 22K prefill after the short-prompt phase failed with `CUDA error in sparse_mla_attn_rope_dual: out of memory`. The CUDA context then stayed broken, so every later request failed in about 4 s while `/health` still said ok. Host RAM was not the limit (11 GiB available). At 8 × 1M the GPU index keys take 7.5 GiB, and each GPU has about 0.4 GiB free after load, below the 768 MiB prefill reserve. Fixing this belongs to the GPU budget and live-expert placement.
- VRAM cost of mapped host memory: 2 MiB per GiB on every GPU, the same for registered 4 KiB pages, registered huge pages and `cudaHostAlloc`. On-demand pinning therefore never uses more VRAM than eager pinning. It does pay that cost after experts are placed: up to 20 MiB per GPU at 1M × 4 and 40 MiB at 1M × 8.

[Receipt](../../evals/agent_coding/runs/2026-12-10-maya-s-kv-host-pinning.json)

### Open work at 512K, 1M and high concurrency

The sweep points to missing optimizations, not a hard memory limit. In order of measured impact:

1. **NVMe prefix tier** (above): implemented and measured.
2. **Reserve KV as it is used** (below): implemented and measured. 8 × 1M now fits host RAM, but 22K prefills at 8 × 1M run out of GPU memory; see the next section.
3. **Cold experts read in place.** About 70 GiB of cold experts are pinned in RAM. Maya reads them from the GGUF through the page cache and the SSD, with an optional store of whole hot experts that shrinks when RAM runs low (`--ssd-cache`). Decode speed under that layout needs measurement before adoption.
4. **Drafting at C ≥ 4.** At four or more streams the engine does not draft, and loading DSpark costs 4–8% throughput and several GiB of RAM there. Batched drafting beyond two streams, or not loading the drafter when only high concurrency is served, are the candidates.
