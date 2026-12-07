# Knowledge notes

Start with the repository's [hardware and operating contract](../../AGENTS.md)
and [setup and baseline](../../README.md).

| Note | Contents |
| --- | --- |
| [DeepSeek V4.1 architecture](deepseek-v41-architecture.md) | Model shape, compressed MLA, Engram, DSpark-5, and indexer. Historical implementation details reflect the original engine. |
| [Memory and expert residency](memory-and-expert-residency.md) | server60 VRAM, pinned DDR4, NVMe Engram, and native KV capacity planning |
| [SM86 kernels and static audit](sm86-kernels-and-audit.md) | Ampere instructions, compiler resources, and CPU-only SASS audit |
| [Hawkeye hardware-aware kernel optimization](hawkeye-hardware-aware-kernel-opt.md) | 10-strategy SM86 optimization taxonomy, counter-driven NCU/SASS loop, and reusable kernel-pool discipline |
| [How Project Maya decodes](project-maya-decode.md) | Controlled four-GPU measurements of expert placement, draft confidence, and context allocation |
| [Benchmarking and receipts](benchmarking-and-receipts.md) | Maya comparisons, bounded cycles, and what each mode measures |
| [Retired GGUF experiments](retired-experiments.md) | Measured results, recovery revisions and the runtime controls used for current comparisons |
| [Autoresearch history](autoresearch-history.md) | Historical experiments on the original platform |

Tie measurements to a receipt, revision, checkpoint, and workload. Label
arithmetic over measured or documented inputs as derived. Whole-model speed,
layer probes, and mock API behavior each need their own evidence.
