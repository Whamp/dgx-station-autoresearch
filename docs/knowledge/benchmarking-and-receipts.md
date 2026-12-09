# Benchmarking and receipts on Gargantua

Use `./scripts/run_test_cycle.sh` for every test or benchmark cycle. The
runner accepts an integer `MAX_CYCLE_SECONDS` of 1–300, budgets time for
receipt publication, and runs the build, model checks, tests, and
benchmark within that cycle. `--command` also bounds CPU checks and
external endpoint benchmarks.

The runner fixes device visibility to the four RTX 3090 UUIDs and sets
`CUDA_HOME=/usr`. It passively observes per-GPU free, used, and total GiB,
aggregate VRAM, and visible Project Maya process names. The aggregate may
include driver-reserved memory that the free and used fields exclude.
Verify per-device capacity before a GPU run. If Maya is live, use CPU/mock
and static compiler checks. GPU modes require an operator-approved window.

## Modes

| Runner mode | Work | Evidence |
| --- | --- | --- |
| `--mode mock` (default) | Build and run CPU tests, then exercise the mock engine | Protocol and scheduling behavior. GPU tests are skipped. |
| `--mode probe` | GPU tests and layer/kernel probes after preflight | Kernel correctness and layer timing. |
| `--mode rig` | GPU tests and full-model benchmark after preflight | Full-model throughput, latency, and measured behavior at tested settings. |
| `--command` | Run a specific bounded command | Use the command's outputs for its measured results. The generic receipt records execution status. |

## Match Project Maya

Use the [baseline table](../../README.md#project-maya-baseline-vs-target-goals)
to select the reference profile. Match the exact GGUF set, draft mode, target
context, prompt and output tokens, sampling settings, cache state, and
concurrency. Alternate baseline and candidate runs when the operator has
approved GPU use. Keep 131k-context and calibration results separate.
Exercise C=1, C=2, and C=4 with long shared repository prefixes and
multi-turn tool exchanges. Include both mixed prefill/decode and cold prefill.

The [Cycle 21 matched workload](../../results/cycle21-matched-workload.zip)
contains the HTTP client and the exact text of both long prompts. Extract it
from the repository root. Run against a freshly started comparison server
for each engine and draft setting. Use its advertised model ID. The DSpark
engine measurements use four slots, five greedy proposals, and
`DS_GGUF_PREFILL_CHUNKS=128`. Each long request must report zero cached tokens.
Run the client with the isolated engine listening on port 18098.

```bash
unzip -n results/cycle21-matched-workload.zip
./scripts/run_test_cycle.sh --command python3 results/maya-head2head/bench_h2h.py \
  --url http://127.0.0.1:18098 --model current --salt matched-v1 \
  --out results/matched-repeat.json
```

For a matched greedy DSpark comparison use `DS_DRAFTER=dspark` and
`DS_DSPARK_GREEDY_K=5`. Set `DS_GGUF_PIPELINE_VERIFY=0` on a separate
server start to measure the earlier target verifier with the same weights and
slots. `DS_GGUF_EXACT_REF=1` selects the reference kernels and verifier.
Report the requested temperature. Omitting it from a Responses request selects
temperature 1.0. Compare sampled runs at the same temperature, top-p, seed,
and output limit. Maya's Responses endpoint rejects `seed`. For a live Maya
comparison use the unseeded client on both engines and record cached tokens.

Extract `results/cycle22-sampling-workload.zip` from the repository root. Run
`sampling.py URL OUTPUT MODEL --unseeded` in the cycle wrapper for sampled C=1.
Use `sampled-pair.py URL OUTPUT MODEL --distinct` for three different C=2
coding workloads. Both clients are under `results/cycle22-evidence/`.

For the capacity test, start with the archive extracted and the rig idle.
Run `python3 results/cycle21-evidence/extend-context.py` from the repository
root. It starts its own four-slot plain server, extends the same ledger in
separately capped requests, saves each result under
`results/cycle21-evidence/context-extensions/`, and stops the server. At the
512K and 1M boundaries it repeats the lookup and submits four concurrent
questions with different suffixes. Use a fresh output directory when
preserving an earlier trial. The full series spans multiple 300-second cycles.

Report TTFT, per-stream ITL and decode TPS, end-to-end TPS, and aggregate
decode TPS. Compute aggregate decode TPS over the shared wall-clock decode
span from the earliest first decode to the latest final decode. The mean
of per-stream decode TPS measures a different quantity. Leave usage or
timings missing when the endpoint or observed chunks cannot establish them.

Gate output quality against the same Maya GGUFs. Check real-weight numerical
parity, native KV precision, 512K and 1M retrieval and reasoning, exact
prefix reuse with different tails, and multi-turn tool results. Track cache
state and draft acceptance. An API smoke test covers API behavior. A
synthetic coding prompt sweep gives serving metrics. A completed agent trial
gives a task result.

## Read a receipt

- Find `results/cycle-<YYYYMMDD-HHMMSS>.json` and its `results/latest.md`
  summary. Match the timestamp, revision, checkpoint, and workload before
  citing results. A timeout or blocked stage gets a fallback receipt.
- Check each build, test, kernel, and benchmark status. Look for timeouts
  and stages skipped after a failure. A successful `--command` receipt only
  supplies the command status when the command has no detailed cycle output.
- Check `hardware.gpus`, `hardware.aggregate_vram_gib`, and
  `service_state.project_maya_processes`. These are passive observations.
  A snapshot before launch does not establish memory while a model is loaded.
- For KV, record reserved bytes, usable tokens, contexts tested, concurrency,
  prefix-cache allowance, and safety headroom. Keep measured values and
  estimates distinct. For kernels, include compiler registers and spills,
  static and dynamic shared memory, measured stalls, P2P and host DMA,
  device bandwidth, and per-stage timing where available.
- Mark unavailable values **not measured** and explain why. Historical saves
  remain useful as experiment records for the hardware and run they document.
