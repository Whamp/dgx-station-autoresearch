# Memory and expert residency on server60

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
| Compressed MLA KV | 3.125 KiB per token | Native BF16 paged KV, with a measured device and pinned DDR4 split |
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

## KV capacity

Each 16-token page carries 50 KiB of native BF16 compressed MLA payload
before metadata. Keep the 128-token local window and the compressed source
layers and index state at native precision.

| Tokens per request including generation | One slot | Four slots (default) | Eight slots (explicit) |
| --- | ---: | ---: | ---: |
| 524,288 | 1.5625 GiB | 6.25 GiB | 12.5 GiB |
| 1,048,576 | 3.125 GiB | 12.5 GiB | 25 GiB |

Size scratch, window state, metadata, prefix cache, and runtime headroom
in addition to this payload. With reference-counted sharing, exact matching
prefix pages count once across streams. Verify reuse on different tails
and after tool-call continuations. Report unique token capacity, actual
allocated bytes, tested simultaneous requests, and context lengths.
Admission must reject excess input explicitly and preserve required KV
for admitted requests. Run retrieval and reasoning checks with generation
headroom at both 512K and 1M.
