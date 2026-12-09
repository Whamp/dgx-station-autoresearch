# External log-probability reference for EAR@10

This note names a hosted provider whose log probabilities can serve as an
external EAR@10 reference for `DeepSeek-V4.1-Flash-1017`. Measured on
2026-12-08 through OpenRouter (`deepseek/deepseek-v4.1-flash-1017`).

## Recommendation

Use **DeepSeek's first-party API** (OpenRouter provider `deepseek`, or
`api.deepseek.com` with model `deepseek-flash`, which DeepSeek's changelog
maps to V4.1-Flash-1017). Use **Parasail FP8** (`parasail/fp8`) as a
cross-check.

- DeepSeek serves the original checkpoint: FP8 block-scaled weights with FP4
  routed experts (`quant_method: fp8`, `expert_dtype: fp4` in the
  Hugging Face config). Our GGUFs are requantized from that checkpoint.
- It returns 20 alternatives per position (`top_logprobs: 20`). EAR@10 in
  `crates/ds-bench/src/ear.rs` needs only the reference's top 10.
- It accepts an assistant prefill and continues from it. This allows forcing a
  chosen continuation. Together's prefill produced unrelated text.

## Request settings

- Chat completions, `logprobs: true`, `top_logprobs: 20`,
  `reasoning: {enabled: false}`, no system message. This gives the same
  `BOS User prompt Assistant </think>` sequence that `ear.rs` builds.
- Set `temperature: 1` and `top_p: 1`. **DeepSeek applies temperature to
  the returned log probabilities.** At `temperature: 0` the chosen token has
  0 and every alternative has -9999.
- With OpenRouter, pin the host: `provider: {order: ["deepseek"],
  allow_fallbacks: false, require_parameters: true}`. Do not send `seed`:
  with `require_parameters` it removes DeepSeek and Together.
- OpenRouter's `/completions` route does not forward `prompt` to DeepSeek
  or Together. Use chat. DeepSeek's own beta `/completions` returns
  `logprobs` up to 20 but cannot combine them with `echo`, so it cannot
  score prompt tokens.

## Measured agreement

Prompt: one Rust coding request, non-thinking, 24 to 64 generated tokens.
EAR@10 uses the `ear.rs` formula on the top-20 lists, compared only at
positions where both runs had produced the same tokens so far.

| Comparison | Positions | Mean EAR@10 | Min |
| --- | --- | --- | --- |
| DeepSeek vs DeepSeek, three repeat runs | 62–64 | 0.996–0.9975 | 0.898 |
| Parasail FP8 vs DeepSeek | 24, 31 | 0.9976, 0.9986 | 0.973 |
| Together vs DeepSeek | 24 | 0.995 | 0.938 |
| Baidu FP8 vs DeepSeek | 24 | 0.993 | 0.949 |
| Nebius FP4 vs DeepSeek | 24 | 0.991 | 0.895 |
| Cohere FP8 vs DeepSeek | 9 | 0.971 | 0.788 |
| Google Vertex vs DeepSeek | 9 | 0.509 | 0.000 |

Fireworks rejects `top_logprobs` above 5, which is too few for EAR@10.
Returned values move in steps of about 0.125, which suggests BF16 logits, and
repeat runs differ. **The noise floor of this reference is a mean EAR@10 of
about 0.996.** Single positions can fall to about 0.9.

## What this reference measures

The repository's gates compare the engine with its own exact BF16/FP32 path
on the same GGUF. A hosted reference measures something else: the total error
of GGUF requantization plus engine numerics against the original weights. Use
it for end-to-end quality, not for the fixed-router 0.99 kernel gate. Report
the reference provider, date, and noise floor with each result.

## Running it

`ds-bench --ear10-external <reference.json>` teacher-forces the engine on
the provider's sampled tokens and scores each of 128 positions per sample.
It needs the same GPU window as the other EAR modes:

```bash
DS_DRAFTER=none ./scripts/run_test_cycle.sh --command ./target/release/ds-bench \
  --mode rig --ear10 decode \
  --ear10-external results/ear10-external-reference-deepseek-20261208.json
```

- The reference file holds each sample's user text, the provider's prompt
  token count, and each sampled position's token bytes with its top-20
  alternatives. The bench rejects a sample whose prompt encodes to a
  different token count here.
- Token bytes map to IDs through the byte-level vocabulary. The DeepSeek API
  spells the end-of-sentence alternative `<｜｜end▁of▁sentence｜｜>` and the
  thinking markers `<｜begin▁of▁thinking｜>` and `<｜end▁of▁thinking｜>`; the
  bench aliases them to `<｜end▁of▁sentence｜>`, `<think>` and `</think>`.
  The thinking aliases are inferred: the vocabulary has no other token they
  could name.
- The engine row at position p predicts token p + 1. The bench scores rows
  from the last prompt row onward.
- Full-vocabulary EAR and KL divergence are **not measured** because the
  reference returns 20 alternatives.
- The cycle script rewrites `results/latest.md` with a fallback receipt
  for `--command` runs. Restore it with `git checkout -- results/latest.md`.

## Results, 2026-12-08

Reference: `results/ear10-external-reference-deepseek-20261208.json`. Five
DeepSeek API samples (rust, python, math, technical, and a 4,241-token
needle prompt), `temperature: 1`, 128 scored positions each. Revision
`420f7bc` plus this bench mode, `DS_DRAFTER=none`, default serving kernels.

| Checkpoint | Scope | Mean EAR@10 | Median | p5 | Top-1 agreement | Top-5 overlap |
| --- | --- | --- | --- | --- | --- | --- |
| Mix-128G, abliterated (served) | decode | 0.8453 | 0.9485 | 0.394 | 84.7% | 72.5% |
| Mix-128G, abliterated (served) | prefill | 0.8435 | 0.9463 | 0.406 | 84.4% | 72.0% |
| Mix-128G, abliterated (served) | verify (5 rows) | 0.8453 | 0.9485 | 0.394 | 84.7% | 72.5% |
| Maya-S, original weights | decode | 0.9263 | 0.9845 | 0.694 | 91.1% | 85.5% |

The DeepSeek self-agreement floor is about 0.996. Python scored highest and
the technical prose prompt lowest on both checkpoints (Mix-128G 0.889 and
0.786; Maya-S 0.963 and 0.887).

The three Mix-128G scopes agree within 0.002, and the native fixed-router
gate on the same build scores 0.999. So the gap to DeepSeek comes from the
checkpoint, not from the decode, prefill or verify kernels. Maya-S closes
about half of the gap. Maya-S differs from Mix-128G in both quantization
size and abliteration, so this run does not separate those two causes. The
first Maya-S cycle hit the 285-second command limit while loading from a
cold page cache; the retry finished in 223 seconds.

Per-position reports are `results/ear10-external-20261208-051840.json`
(Mix decode), `-052036` (Mix prefill), `-052209` (Mix verify) and
`-052915` (Maya-S decode). Git ignores `results/`, so the reference and
these reports are force-added like the other cycle receipts.
