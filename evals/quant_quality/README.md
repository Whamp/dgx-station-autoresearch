# Quantization quality: Layer 1 at depth

These tools measure how far a GGUF checkpoint's next-token distribution is
from DeepSeek's original weights after a long real context. The design is in
[quant-quality-measurement.md](../../docs/knowledge/quant-quality-measurement.md).

## Steps

1. Build the reference. This sends private Pi transcripts to DeepSeek
   through OpenRouter (owner decision, 2026-12-09) and costs about $0.11 for
   13 sessions at three depths. Run it under the credential proxy:

   ```bash
   agent-vault-run python3 -I evals/quant_quality/build_depth_reference.py \
       --out /mnt/models-2tb/quant-quality-data/layer1
   ```

   The tool picks 13 sessions by a fixed hash order, at most three per
   project, all long enough for 128K. It renders each as plain text, removes
   common secret formats, cuts it at about 7K, 30K and 120K tokens, and
   appends a fixed request for a status report. It recuts until DeepSeek's
   prompt count lands within 90–102% of the target. The output files hold
   transcript text: keep them out of Git.

2. Split each reference so that one cycle stays under 300 seconds, then
   score it under the shared GPU lock:

   ```bash
   flock /home/will/tmp/rig-gpu.lock env DS_DRAFTER=none \
     ./scripts/run_test_cycle.sh --command ./target/release/ds-bench \
     --mode rig --ear10 prefill --ear10-external <reference-part.json>
   git checkout -- results/latest.md
   ```

   Samples per cycle that fit: Mix-128G, all 13 at 8K, 7 at 32K and 2 at
   128K. Maya-S, 4 at 8K, 2 at 32K and none at 128K.

   Each cycle also writes `results/ear10-external-<stamp>-detail.json`. For
   every scored position it holds the checkpoint's log probability for each
   of DeepSeek's alternatives, the checkpoint's own ten most likely tokens
   as text, and the checkpoint's entropy. It spells out reply text, so keep
   it out of Git. The main report holds DeepSeek's reply only as token IDs.

3. Summarize:

   ```bash
   python3 -I evals/quant_quality/summarize_depth.py results/ear10-external-*.json
   ```

## Layer 2a canary

The canary re-scores six Mix-128G samples or three Maya-S samples in one
cycle and compares them with frozen known-good scores. Build the reference
files once (they hold transcript text), then run one cycle with the
checkpoint selected:

```bash
python3 -I evals/quant_quality/canary.py build \
    --layer1 /mnt/models-2tb/quant-quality-data/layer1 \
    --out /mnt/models-2tb/quant-quality-data/layer2a
flock /home/will/tmp/rig-gpu.lock env DS_DRAFTER=none \
  ./scripts/run_test_cycle.sh --command ./target/release/ds-bench \
  --mode rig --ear10 prefill \
  --ear10-external /mnt/models-2tb/quant-quality-data/layer2a/canary-reference-Mix-128G.json
git checkout -- results/latest.md
python3 -I evals/quant_quality/canary.py check results/ear10-external-<stamp>.json
```

`check` exits 1 when the build is broken. It prints "identical",
"changed, within the precision tolerance" or "BROKEN" for each checkpoint.
Keep the sample order: Maya-S scores depend on what ran earlier in the same
process. Refreeze with `canary.py freeze <reports>` only from canary runs of
a build you have accepted.

[layer1-depth-manifest-20261209.json](layer1-depth-manifest-20261209.json)
lists the sessions, cuts, prompt token counts and reference file hashes
behind the 2026-12-09 results.
