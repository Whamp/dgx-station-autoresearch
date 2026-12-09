# Knowledge notes

Start with the repository's [hardware and operating contract](../../AGENTS.md)
and [setup and baseline](../../README.md).

| Note | Contents |
| --- | --- |
| [DeepSeek V4.1 architecture](deepseek-v41-architecture.md) | Model shape, compressed MLA, Engram, DSpark-5, and indexer. Some implementation notes predate the GGUF port. |
| [Memory and expert residency](memory-and-expert-residency.md) | Gargantua VRAM, pinned DDR4, NVMe Engram, and native KV capacity planning |
| [SM86 kernels and static audit](sm86-kernels-and-audit.md) | Ampere instructions, compiler resources, and CPU-only SASS audit |
| [Hawkeye hardware-aware kernel optimization](hawkeye-hardware-aware-kernel-opt.md) | 10-strategy SM86 optimization taxonomy, counter-driven NCU/SASS loop, and reusable kernel-pool discipline |
| [How Project Maya decodes](project-maya-decode.md) | Controlled four-GPU measurements of expert placement, draft confidence, and context allocation |
| [Benchmarking and receipts](benchmarking-and-receipts.md) | Maya comparisons, bounded cycles, and what each mode measures |
| [Early GGUF cycles](early-gguf-cycles.md) | Superseded Cycle 9B–12 drafter, kernel, and prefill measurements with eight slots |
| [External log-probability reference](external-logprob-reference.md) | Hosted providers that return top-20 log probabilities for V4.1-Flash-1017, request settings, and the measured EAR@10 noise floor |
| [Measuring quantization quality loss](quant-quality-measurement.md) | Design for a per-build broken-build guard and a powered quality-loss measurement against the original model |
| [Retired GGUF experiments](retired-experiments.md) | Measured results, recovery revisions and the runtime controls used for current comparisons |
| [Autoresearch gains by commit](../autoresearch-gains/README.md) | Charts of Mix-128G decode, prefill, concurrency, and agent-suite gains on the 4× RTX 3090 rig, from `669b896` to `66ac478` |
| [DGX Station autoresearch history](archive/dgx-station/autoresearch-history.md) | Archived upstream GB300 experiments. Different hardware and checkpoint; numbers do not apply here |

Tie measurements to a receipt, revision, checkpoint, and workload. Label
arithmetic over measured or documented inputs as derived. Whole-model speed,
layer probes, and mock API behavior each need their own evidence.
