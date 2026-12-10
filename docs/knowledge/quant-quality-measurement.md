# Measuring quantization quality loss

Status: design, 2026-12-08. No layer is built yet. Every number marked
**derived** is arithmetic over measured or documented inputs. Every number
marked **assumed** must be replaced by the pilot in [Pilot plan](#pilot-plan)
before it is used for a decision.

This note designs a check for the two Maya GGUF checkpoints, `Mix-128G` and
`Maya-S`, on gargantua. The check answers two questions:

1. **Is this build broken?** A fast guard that runs on every build.
2. **How much quality does the checkpoint lose against the original model?**
   A slower, statistically powered measurement that runs occasionally.

## Facts that shape the design

These facts come from the repository, the model files, and public sources.
Each one changes the design.

1. **The EAR@10 gate measures the kernels; a separate EAR@10 run measures
   the checkpoint, but only at short context.** The gate in
   [`crates/ds-bench/src/ear.rs`](../../crates/ds-bench/src/ear.rs) compares
   the fast kernels with this engine's exact-math mode
   (`DS_GGUF_EXACT_REF=1`) on the *same* quantized weights. It cannot see
   what quantization removed. The newer `ds-bench --ear10-external` mode
   ([external log-probability reference](external-logprob-reference.md),
   commit `e85c4ed`) compares the engine with DeepSeek's own API, which
   serves the original weights. On 2026-12-08 it measured, over 640
   positions on five prompts of at most 4,241 tokens:

   | Checkpoint | Mean EAR@10 | Top-1 agreement |
   | --- | ---: | ---: |
   | DeepSeek against itself (noise floor) | about 0.996 | — |
   | Maya-S | 0.926 | 91.1% |
   | Mix-128G (abliterated) | 0.845 | 84.7% |

   Decode, prefill and verify gave the same Mix-128G score within 0.002, so
   the gap comes from the checkpoint, not the kernels. What is still
   missing is divergence past 4K tokens, and any measure of task accuracy.
   Layer 1 extends the first; Layers 2 and 3 supply the second.
2. **The original model is the native FP8/MXFP4 release, not BF16.** The
   official checkpoint has 552B parameters, 16B active, and is 475 GiB.
   Routed experts are MXFP4 (E2M1, UE8M0 scales). Other weights are FP8
   block-32. Embedding and LM head are BF16
   ([architecture note](deepseek-v41-architecture.md)). A BF16 copy is a
   lossless upcast of these values. It is twice the size and computes the
   same function. A "BF16 reference" therefore adds cost and no accuracy.
   What matters is that the reference serves the native weights unchanged.
3. **The original model does not fit on gargantua.** 475 GiB is more than
   the 96 GiB of VRAM plus about 123 GiB of usable RAM. The reference must run
   on a hosted API or on rented GPUs. (A layer-by-layer prefill from NVMe is
   possible in principle, but needs new native FP8 and Engram code paths.)
4. **Mix-128G is abliterated.** Its files live under
   `DeepSeek-V4.1-Flash-1017-abliterated-GGUF/`. A refusal direction was
   removed from the weights before quantization. A Mix-128G comparison
   measures quantization *and* abliteration together. Maya-S is not
   abliterated, so it measures quantization alone.
5. **DeepSeek's API returns log probabilities only for generated tokens.**
   It gives at most 20 alternatives per *generated* token and cannot score
   prompt tokens. The working method, already built in
   `--ear10-external`, is to let DeepSeek sample a continuation with its
   top-20 lists at `temperature: 1`, then teacher-force those tokens through
   the engine. DeepSeek applies temperature to the returned values, so
   other temperatures distort them. Only top-20 values exist, so full KL
   divergence cannot be measured; EAR@10, top-1 agreement and a top-20
   truncated KL can. Prices are $0.30 per million input tokens, $1.20 per million output
   tokens, and a 98% discount on cached input (Artificial Analysis listing,
   read 2026-12-08).
6. **Your Pi history has few very long sessions.** Of 1,278 sessions in
   `~/.pi/agent/sessions`, the largest prompt per session falls into these
   buckets:

   | Largest prompt | All sessions | Sessions with a DeepSeek turn |
   | --- | ---: | ---: |
   | under 8K | 155 | 14 |
   | 8K–32K | 335 | 30 |
   | 32K–128K | 471 | 63 |
   | 128K–512K | 313 | 15 |
   | 512K or more | 4 | 4 |

   Most assistant turns come from other models (GPT, Claude, GLM). Those
   turns are valid text to score, but they are not text DeepSeek would
   write. The 512K bucket has only four real sessions.
7. **The agent coding eval is at its ceiling.** Mix-128G passed 215 of 215
   hidden tests at C=1, C=2, C=4, C=6 and C=8
   ([runs](../../evals/agent_coding/runs/)). A suite at 100% cannot measure a
   small loss. It is a good broken-build guard, which is a different job.
8. **The requested item filter contradicts itself.** An item with a 30–70%
   pass rate *must* change result between reruns. A rule that drops "items
   that flip between reruns" would drop the whole 30–70% band. This design
   uses a different rule: drop items whose *grader* gives different grades to
   the same answer, and drop items that do not separate stronger models from
   weaker ones. See [Layer 2b](#layer-2b-quality-loss-measurement).
9. **Several tests at 90% confidence raise the false-alarm rate.** Four
   independent one-sided tests at 10% each give a 34% chance that at least
   one fires on a good build. This design combines the quality-loss tests
   into one weighted score and tests that score once.

## Statistical frame

**What is measured.** "Loss" is the reference pass rate minus the candidate
pass rate on the same items, under the same harness, prompts and sampling
settings. Both arms use DeepSeek's recommended sampling settings, because
that is how the model is served.

**Confidence and power.** "Detect a 5-point loss with 90% confidence" is read
as a one-sided test at α = 0.10 (z = 1.2816). The test is one-sided because
only losses matter. Power, the chance of catching a real 5-point loss, is
0.8 (decision 2). The tables also show power 0.5 and 0.9 for comparison.

**McNemar's test (one sample per model per item).** With discordance rate ψ
(the share of items where exactly one model passes) and loss δ, the number
of paired items is (Connor, 1987):

    n = [ z_α·√ψ + z_β·√(ψ − δ²) ]² / δ²

For δ = 0.05, one-sided α = 0.10 (**derived**):

| ψ | power 0.5 | power 0.8 | power 0.9 |
| ---: | ---: | ---: | ---: |
| 0.20 | 131 | 359 | 522 |
| 0.30 | 197 | 539 | 785 |
| 0.40 | 263 | 719 | 1,048 |
| 0.45 | 296 | 810 | 1,179 |
| 0.50 | 328 | 900 | 1,311 |

ψ is not free to choose. If items are kept at 30–70% reference pass rate,
two *identical* models already disagree on 2p(1−p) of single samples, which
is 0.42–0.50. With reference pass rates spread evenly over the band and a
5-point loss, ψ = 0.473 (**derived**). The pilot measures the real ψ. Until
then the row ψ = 0.45 is the planning value.

**A better estimator: many reference samples, few candidate samples.** The
reference is fixed, so its per-item pass rate p̂ᵢ can be measured once with
k samples and frozen. Each check then samples the candidate m times per item
and tests the mean of dᵢ = p̂ᵢ − q̂ᵢ. The variance per item is

    σ² = p(1−p)/k + q(1−q)/m + τ²

where τ² is real item-to-item variation in the loss. With the band average
p(1−p) = 0.237 and τ² = 0, n = (z_α + z_β)²·σ²/δ² gives (**derived**):

| reference samples k | candidate samples m | power 0.5 | power 0.8 | power 0.9 |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 1 | 187 | 512 | 746 |
| 10 | 1 | 171 | 469 | 684 |
| 10 | 2 | 93 | 256 | 373 |
| 10 | 3 | 67 | 185 | 269 |

Candidate generations are n·m. With k = 10 and m = 1, a check needs 469
candidate generations at power 0.8. Raising k is a one-time cost. Raising m
is paid on every check. m = 1 gives the fewest candidate generations.

**Why item selection helps.** In a two-parameter item response model, a
uniform loss of ability moves the pass rate most on items near 50%. Items
that every model passes or fails barely move. So a 5-point loss on the full
benchmark is a larger loss on the 30–70% band. Call the ratio r. The pilot
fits r from the reference's per-item rates and the public per-item data of
other models. The required n falls by r²:

| r (band loss ÷ full-benchmark loss) | n at power 0.8 | n at power 0.9 |
| ---: | ---: | ---: |
| 1.0 (conservative: 5 points on band items) | 469 | 684 |
| 1.5 | 209 | 304 |
| 2.0 | 117 | 171 |

(k = 10, m = 1, **derived**; r is **assumed** until the pilot.)

**The pool may be too small.** HLE-Diamond has 1,000 items. If the reference
scores about 20%, only some of them fall in the 30–70% band. Terminal-Bench
4.1 has 66 tasks. If the pool has fewer band items than n, the options are
m > 1, more benchmarks, or accepting a larger detectable loss. The pilot
reports the band size per benchmark.

## Layer 1: divergence on real traces

**Purpose.** This is the long-context extension of EAR@10, but against the
original model. It needs no generation and no grader.

**Method.**

1. Select transcripts from `~/.pi/agent/sessions`. Prefer sessions with
   DeepSeek turns. Take all four sessions of 512K or more, twelve sessions of
   128K–512K, and sixteen shorter sessions. Long transcripts also supply
   short-depth positions, but their openings are all similar (system prompt
   and `AGENTS.md`), so the short sessions add variety.
2. Scan each transcript for secrets before any of it leaves gargantua.
3. Score sampled positions: 256 per transcript, stratified by depth (under
   8K, 8K–32K, 32K–128K, 128K–512K, 512K and more) and by token role
   (reasoning, answer text, tool call, tool output).
4. At each position, record KL(reference ‖ candidate), top-1 agreement, and
   the log probability of the actual next token. Report the perplexity ratio
   as exp(mean candidate NLL − mean reference NLL).
5. Freeze the reference results as a file. Only the candidate runs again.

**Two uses, two kinds of threshold.**

- *Build-to-build.* Teacher-forced prefill is deterministic for a fixed
  build, so there is no sampling noise. Any change shows. The threshold is a
  tolerance, set from the spread between known-good builds. (The EAR@10
  receipts show that accepted kernel changes moved free-router EAR@10
  between 0.978 and 0.995, so a zero tolerance would fire on good builds.)
- *Quantized against original.* The population mean KL needs a confidence
  interval. Positions inside one transcript are correlated, so the unit is
  the transcript, and the interval comes from a bootstrap over transcripts.
  The number of transcripts per depth bucket is
  n_T = ((z_α + z_β)·s_T / Δ)², where s_T is the transcript-to-transcript
  standard deviation of the per-transcript mean and Δ is the change to
  detect. Layer 3 gives the link from Δ to task accuracy.

**First measured spread (short context only).** In the 2026-12-08
`--ear10-external` run, the mean EAR@10 of the five prompts had a standard
deviation of 0.040 on Mix-128G and 0.027 on Maya-S. The per-prompt
difference between the checkpoints (0.059 to 0.101, mean 0.081) had a
standard deviation of 0.017. At one-sided α = 0.10 and power 0.8
(**derived**; five prompts give only a rough standard deviation):

| Question | s | Δ = 0.02 | Δ = 0.01 | Δ = 0.005 |
| --- | ---: | ---: | ---: | ---: |
| Mix-128G against the original, absolute level | 0.040 | 18 | 72 | 289 |
| Maya-S against the original, absolute level | 0.027 | 8 | 33 | 131 |
| Two builds or checkpoints on the same prompts, paired | 0.017 | 3 | 13 | 50 |

So about 13 prompts per depth bucket detect a paired change of 0.01 EAR@10,
and about 33–72 prompts per bucket pin the absolute level to ±0.01.

**First depth results (2026-12-09).** Thirteen real Pi sessions from nine
projects, each rendered as plain text, cut at about 7K, 30K and 120K tokens
and followed by a fixed request for a status report. DeepSeek (OpenRouter,
host pinned) wrote 160 tokens after each cut; the engine was scored on the
first 128, prefill scope, `DS_DRAFTER=none`. The same 13 sessions appear at
every depth. The bench's tokenizer matched DeepSeek's prompt token count on
all 39 prompts. References cost $0.11.
[Manifest](../../evals/quant_quality/layer1-depth-manifest-20261209.json),
[how to run it](../../evals/quant_quality/README.md).

| Checkpoint | Depth | Mean EAR@10 | Top-1 agreement | SD across sessions | Sessions for ±0.01 |
| --- | --- | ---: | ---: | ---: | ---: |
| Maya-S | 8K | 0.928 | 91.6% | 0.020 | 19 |
| Maya-S | 32K | 0.954 | 94.4% | 0.011 | 6 |
| Maya-S | 128K | **not measured** | | | |
| Mix-128G (abliterated) | 8K | 0.850 | 83.9% | 0.042 | 80 |
| Mix-128G (abliterated) | 32K | 0.901 | 89.8% | 0.025 | 28 |
| Mix-128G (abliterated) | 128K | 0.902 | 89.4% | 0.015 | 11 |

Paired by session, Mix-128G scores 0.078 below Maya-S at 8K (SD 0.025) and
0.053 below at 32K (SD 0.017); 14–29 sessions detect a paired change of
0.01.

EAR@10 rises from 8K to 32K on both checkpoints. This is not a depth gain.
The status reports after a longer context are more predictable: the
reference's mean top-20 entropy falls from 0.55 nats at 8K to 0.34 at 32K
and 0.34 at 128K, and agreement is easier on confident tokens. Two readings
control for this:

- 32K and 128K have the same reference entropy, and Mix-128G scores the same
  at both (0.901 and 0.902). On these sessions, going from 32K to 128K costs
  Mix-128G nothing measurable.
- The disagreement ratio, (1 − EAR@10) of Mix-128G over that of Maya-S, is
  2.1 at 8K and 2.15 at 32K. Mix-128G disagrees with the original model about
  twice as often as Maya-S at both depths.

Compare checkpoints and builds at the same depth and on the same sessions.
Do not read a change across depths as a long-context effect unless the
reference entropy is matched.

**What the 300-second cycle cap allows.** Each cycle loads the model again:
about 60 seconds for Mix-128G and 130–200 seconds for Maya-S, whose 166 GiB
does not fit in the page cache. A 120K prompt takes about 87 seconds of
prefill on Mix-128G and about twice that on Maya-S. So Mix-128G fits two
128K samples per cycle, Maya-S fits none, and neither checkpoint fits a 512K
sample. Measuring Maya-S at 128K and either checkpoint at 512K needs either an
exception to the cap for these runs or a scorer that keeps the model loaded
across samples. Both are **not built**.

The bench used to prefill one segment at a time through all four GPUs, at
about 480 tokens per second. It now sends the unscored prefix through the
pipelined prefill and keeps segment-at-a-time prefill only for the scored
tail. The scores were identical to every printed digit on the same samples,
and a 30K sample dropped from 62 to 21 seconds.

**Getting reference values.** Decision 1 chose the first route, through
OpenRouter. The other two stay here as alternatives:

| Route | Coverage | Privacy | Cost (**assumed**) |
| --- | --- | --- | --- |
| DeepSeek API, sampled continuation (`--ear10-external`, built): send a transcript cut at depth D as the prompt, let DeepSeek generate 128–160 tokens with top-20 lists, teacher-force them locally | The generated tokens at depth D, top-20 only; the transcript itself is context, not scored | Transcripts go to DeepSeek | Small: a 128K prompt costs about $0.04 uncached and generation is negligible |
| Rented 8-GPU node with vLLM or SGLang and prompt log probabilities | Every position, including the transcript's own tokens, full or top-k distribution | Transcripts stay on hardware you rent | About 3 node-hours, including a 511 GB download |
| Gargantua, layer by layer from NVMe | Every position | Local | Large engineering cost: native FP8 and MXFP4 paths and the full Engram |

The first route needs only a depth-cut prompt builder on top of the existing
bench. It scores what the model writes after a long real context, which is
the case that matters for agent work. Top-20 KL is a lower bound on full KL.
It is still sensitive to the large changes a broken build causes.

**Limit.** Only four real sessions reach 512K. The 512K bucket needs
synthetic extension (real sessions joined with repository files) or an
honest "four transcripts" label on its interval.

### Which tokens disagree (2026-12-10)

`ds-bench --ear10-external` now also writes a detail file with the
checkpoint's own token choices. All Layer 1 samples were re-scored at
`23de3f4`. The numbers below use the 26 samples at 8K and 32K: 3,328 scored
positions for each checkpoint.

| DeepSeek's probability for its top token | Positions | Mix-128G top token differs | Maya-S top token differs |
| --- | ---: | ---: | ---: |
| Under 50% | 324 | 56.5% | 40.1% |
| 50–80% | 737 | 30.0% | 13.8% |
| 80–95% | 471 | 4.7% | 0.4% |
| 95% or more | 1,796 | 0.7% | 0.0% |

(Measured at `9767aec`.) Disagreements sit where DeepSeek itself is unsure:
the first token of a reply, Markdown heading levels, and choices between
common words. Numbers almost never differ (Mix-128G 0 of 149, Maya-S 1 of
149).

When a checkpoint's top token differs, it is one of DeepSeek's own
alternatives:

| The checkpoint's top token is DeepSeek's | Mix-128G (435 cases) | Maya-S (233 cases) |
| --- | ---: | ---: |
| 2nd choice | 69.9% | 80.7% |
| 3rd to 5th choice | 26.9% | 17.6% |
| 6th to 20th choice | 3.2% | 1.7% |
| Outside the top 20 | 0 | 0 |

Mix-128G gives 80% or more to a token that differs from DeepSeek's top token
at 23 positions (0.7%). Maya-S never does.

Two cheap output corrections were tested on this data and both fail:

- **Temperature.** Rescaling the checkpoint's log probabilities changes
  EAR@10 by at most 0.002 for Mix-128G (0.875 to 0.877 at T = 0.9) and by
  nothing for Maya-S.
- **A fixed offset per token.** Fitted on 12 sessions and scored on the
  13th, for all 13 folds. Mix-128G moves from 0.8750 to 0.8793, which is 3%
  of its lost overlap. Maya-S moves from 0.9418 to 0.9424, which is 1%. The
  fit finds the expected habits (it raises `##` and `###` and lowers `The`
  at the start of a reply), but they explain almost none of the loss.

So the quantization error depends on the context. No fixed output
adjustment recovers it. A trained correction that reads the hidden state
could, but it would change the served distribution on purpose, so it needs
the owner's approval. All 26 samples ask for the same kind of reply, which
should favor a fixed correction; it still fails.

The analysis scripts and detail files are in
`/mnt/models-2tb/quant-quality-data/analysis/` and `detail-run/`, outside
Git, because the detail files spell out reply text.

## Layer 2a: broken-build guard

**Purpose.** Catch a broken build in minutes. A failure means "broken", not
"slightly worse".

**Contents.**

1. A teacher-forced KL canary: three frozen transcripts (8K, 32K, 128K)
   compared with frozen reference values from Layer 1. This needs about 170K
   prefill tokens and no generation. It is the most sensitive part of the
   guard.
2. 24 short tasks that the reference passes in every one of 25 tries
   (600 trials in total), run k = 3 times each: 72 trials.
3. Two long-context retrieval items at 128K: a needle fact and a two-turn
   tool round trip, run three times each.

**Canary, built 2026-12-09.** [canary.py](../../evals/quant_quality/canary.py)
re-scores fixed Layer 1 samples in one cycle per checkpoint and compares each
position's EAR@10 with
[canary-frozen.json](../../evals/quant_quality/canary-frozen.json), which
was frozen from canary runs at `9767aec`. Mix-128G uses three sessions at
8K, two at 32K and one at 128K, and the cycle takes 217 s. Maya-S uses two
at 8K and one at 32K, because its model load takes 130–200 s. The build is
**broken** if the mean EAR@10 drops by 0.03 or more, or if any one sample
drops by 0.06 or more. Approved precision changes must keep EAR@10 at or
above 0.97 against the exact build, so they can move these scores by up to
about 0.03. A whole quantization step, Maya-S to Mix-128G on the same
samples, moves them by 0.05 to 0.08. Detection of an injected fault is
**not measured** yet: the engine has no switch for one.

Measured facts behind the rule:

- Teacher-forced scores repeat exactly on the same build. Two Maya-S runs at
  `e08f810` gave the same mean to six digits.
- Mix-128G gives the same values in any sample order, and `e08f810`
  reproduces `9767aec` exactly.
- Maya-S values depend on what the engine processed earlier in the same
  process. At `9767aec`, one 32K sample scored 0.9521 when it ran first and
  0.9533 after two 8K samples. Maya-S does not fit in GPU memory, so the set
  of experts already on the GPUs changes with history. The likely cause is
  that cold and resident experts round differently (**inferred**). The
  canary therefore always runs its samples in one fixed order in a fresh
  process, and its frozen values come from canary runs, not from Layer 1.
- At `0e7c2c9` (2026-12-10), the Mix-128G canary **failed**: the 128K sample
  stopped with `CUDA error in copy causal prefill KV view to device: code=1`,
  with the packed and the BF16 KV format, 3 of 3 runs. The 8K and 32K
  samples completed. The cause was one `cudaMemcpy` that spanned two
  32 MiB host registrations once the KV view passed about 120K tokens.
  `b4388ab` fixes it, and the canary completes there. Serving long prompts
  was probably affected too. This is the first real fault the canary caught.
- The packed KV default lowers agreement with the hosted DeepSeek model a
  little on both checkpoints. Maya-S at `0e7c2c9`, same build: mean EAR@10
  0.9372 packed against 0.9398 with `DS_GGUF_KV_FORMAT=bf16`, lower on all
  three samples. Mix-128G: 0.8802 packed at `b4388ab` against 0.8835 with
  BF16 KV at `38c40db`, lower on five of six samples. The Mix-128G pair is
  from two builds, so a same-build Mix-128G comparison is **not measured**.
  Both drops are far inside the canary tolerance. AGENTS.md defines the
  packed format as DeepSeek's reference KV precision; these numbers do not
  show that the hosted model matches it more closely.
- The Maya-S Wave 3 decode changes (`cccb17d`, `4e0deb4`) changed Maya-S
  teacher-forced scores: up to 0.14 at single positions and 6 of 384 top-1
  choices, with no change in the mean (+0.0004 drop). The canary reports
  this as "changed, within the precision tolerance".

**Why plain pass^k fails as a rule.** If every item has a true pass rate q,
all 72 trials pass with probability q⁷². To keep false alarms under 5%,
q must be at least 0.99915. Proving that needs thousands of reference trials
per item. Instead, the rule counts failures:

- Fail the build if 3 or more of the 72 trials fail.
- 600 reference trials with no failure bound the pooled failure rate f at
  0.5% (95% confidence, **derived**).

| Case | f (pooled per-trial failure rate) | P(3 or more failures in 72) |
| --- | ---: | ---: |
| False alarm on a good build | 0.2% | 0.04% |
| False alarm on a good build | 0.5% | 0.6% |
| False alarm on a good build | 1.0% | 3.6% |
| Detection of a broken build | 5% | 70% |
| Detection of a broken build | 10% | 98% |
| Detection of a broken build | 20% | 100% |

(**derived**, binomial.) The guard catches a build whose pass rate on easy
tasks falls by 10 points or more. Smaller losses belong to Layer 2b.

**Candidate tasks.** The agent coding tasks (215/215 today), the
`ds_python_fib` and `ds_ruby_gol` checks, short arithmetic and fact items,
and Harbor tasks built from Pi traces (see
[Building new tasks](#building-new-tasks)).

## Layer 2b: quality-loss measurement

**Item pools.**

| Capability | Source | Grader | Runnable here |
| --- | --- | --- | --- |
| Reasoning and knowledge | HLE-Diamond, split into its 500 reasoning and 500 knowledge items | Answer matcher; open answers need a judge model | The full HLE set is on Hugging Face behind a gate (a token is present on gargantua). I did not find the published Diamond item list. Artificial Analysis lists HLE-Diamond as not private. **To verify.** |
| Agentic terminal work | Terminal-Bench 4.1 (66 tasks, plus a 63-task CPU-only set) | Isolated verifier containers | Yes, with Docker and Harbor |
| Coding after the model's training cutoff | A rolling coding set | Hidden tests | **To choose** |
| Long-context retrieval | OpenAI MRCR, RULER, NoLiMa | MRCR uses a continuous match ratio; RULER and NoLiMa use exact match | Yes. MRCR and RULER reach 1M tokens. |

A continuous score such as the MRCR match ratio has lower variance per item
than pass or fail, so it needs fewer items.

**Selection.**

1. Sample every candidate item k = 10 times on the reference. Record the
   pass rate p̂ᵢ.
2. Keep items with 0.3 ≤ p̂ᵢ ≤ 0.7.
3. Regrade one saved answer per item twice. Drop items where the grader
   disagrees with itself. This applies the "flips between reruns" rule to
   the grader, where it makes sense.
4. Fit a two-parameter item response model on public per-item data from
   other models (for example the Terminal-Bench leaderboard trial files on
   Hugging Face), plus the reference and both checkpoints. Drop items with
   low discrimination: their result does not track model strength. Rank the
   rest by Fisher information at the reference's ability.
5. Freeze the selected list. Tuning runs never reuse it as a final measure.

**Test.** Score the candidate m times per item. Report:

- flips in each direction (reference passes and candidate fails, and the
  reverse), from paired single samples;
- McNemar's exact test on those flips;
- the paired mean difference p̂ − q̂ with a bootstrap confidence interval over
  items;
- the result per capability, as description only;
- one weighted score, with the capability weights in decision 4, tested once at
  α = 0.10. This is the number that decides.

**Size.** n = 117 to 469 items at power 0.8, depending on r (see
[Statistical frame](#statistical-frame)).

## Layer 3: end-to-end agent work

**Purpose.** Check that Layers 1 and 2 predict real agent work.

**Contents.** The agent coding suite and Terminal-Bench 4.1. The Pi harness,
its version, prompts and thinking level stay fixed across every compared run.

**Sensitivity.** Terminal-Bench 4.1 with 66 tasks and three runs per arm
detects a loss of about 8–10 points at power 0.8 (**derived**, assuming an
average per-task p(1−p) of 0.15–0.20). It cannot detect 5 points at a
reasonable cost. The agent coding suite is at its ceiling (fact 7), so it
detects only large failures.

**Do Layers 1 and 2 predict Layer 3?** Two checkpoints give two points, which
cannot show a relationship. The broken variants in
[Validating the whole check](#validating-the-whole-check) come in graded
doses, which adds points. Plot Layer 3 loss against Layer 1 KL and against
Layer 2b loss across all builds. Report the rank correlation with its
interval. With six to eight points, only a strong relationship will show.

## Building new tasks

Build Harbor tasks from Pi sessions with the eval-factory rules
(`~/fleet/skills/sources/vtrivedy/skills/eval-factory/SKILL.md`):

1. **The reference solution passes.** Every task has `solution/solve.sh`.
   Harbor's `oracle` agent must score 1.0.
2. **Doing nothing scores 0.** Harbor's `nop` agent must score 0.0.
3. **The verifier is isolated from the solver.** Use a separate verifier
   container, run tests as `nobody`, and use no network.
4. **Verifier outages are separate from solver failures.** A bad solver
   output writes reward 0.0. A judge error, a missing test file or a
   verifier timeout exits non-zero with no reward file. Harbor then reports
   an infrastructure failure, which the analysis counts and excludes.
5. **Tuning runs stay separate from measurement runs.** Calibration runs use
   their own seeds and labels. The frozen task list and the final runs are
   recorded separately.

Good sources are sessions where a DeepSeek turn made a verifiable change:
a test went from failing to passing, or a command produced a checkable file.
Cut the session at the point before the change, and use the later state as
the hidden check. Scan for secrets and private names before a task leaves
gargantua.

## Validating the whole check

**Broken variants (test-only, behind a Cargo feature that release builds do
not compile).** Each comes in graded doses so the results also give the
Layer 3 correlation points.

| Variant | What it breaks | Expected first detector |
| --- | --- | --- |
| Lower-bit experts: requantize 10%, 30%, 100% of routed experts to IQ1_S | Gradual quantization loss | Layer 1, then Layer 2b |
| One corrupted layer: noise in one attention output projection | A hard fault | Layer 2a KL canary |
| Router change: drop the sixth expert | Skipped computation | Layer 1 |
| RoPE or YaRN offset that only matters past 64K | A long-context fault | Layer 1 at 128K and 512K |
| KV cache rounded to FP8 | Lossy KV | Layer 1 at long depth, then MRCR |

Each variant must be flagged by at least one layer. The report lists which
layer flagged it first and at what cost.

**False alarms.** Two null comparisons:

1. Candidate against itself with a different seed. This is the null that
   matters for build checks. It costs one extra candidate run.
2. Reference against itself with a different seed. This checks that the
   frozen reference values are stable.

Each nominal test has a 10% false-alarm rate by design. A few reruns cannot
measure a 10% rate precisely. A permutation test can: with m ≥ 2 candidate
samples per item, swapping labels gives the null distribution without new
generations. The report gives the observed false alarms and the permutation
rate.

**Comparison with Artificial Analysis.** Artificial Analysis reports
DeepSeek V4.1 Flash 1017 at Intelligence Index 32 (max effort), 29 (high)
and 19 (no reasoning). It ran HLE-Diamond once per item with an answer
matcher, including the 272 image items. It ran Terminal-Bench 4.1 three
times per task with the `mini-swe-agent` harness. Expected sources of a gap:

- reasoning effort (max against high);
- harness (`mini-swe-agent` against Pi);
- the answer matcher or judge model;
- image items, if this check leaves them out;
- the output token limit (Artificial Analysis uses the model's maximum).

To separate the harness effect, run the reference once through
`mini-swe-agent` on Terminal-Bench 4.1 and compare with the Pi run.
Per-benchmark scores for 1017 were not on the model page I read. **Not yet
retrieved.**

## Report for each layer

Throughput inputs, all measured at `08b88c9` on 22K Pi cuts with DSpark,
aggregate decode tokens per second: Mix-128G 93.4 (C=1), 169.5 (C=4), 243.6
(C=8); Maya-S 52.0, 96.9, 127.8 (C=8 needs the 256K context setting).
Prefill at 131K: Mix-128G about 2,100 tokens per second, Maya-S about 1,080.
Long reasoning outputs and 512K prefill may run slower. The pilot replaces
these inputs.

| Layer | Tokens per check | Mix-128G C=1 / C=4 / C=8 | Maya-S C=1 / C=4 / C=8 | Smallest detectable loss | False alarms |
| --- | --- | --- | --- | --- | --- |
| 1, full | 4.5M prefill, no output | 36 min at every C (prefill does not gain from concurrency) | 70 min | Build-to-build: any change past the tolerance. Against original: ±0.01 EAR@10 with 33–72 prompts per bucket (short-context spread) | Build-to-build: none from sampling; tolerance set from good builds |
| 1, canary | 170K prefill | about 1 min | about 3 min | as above | as above |
| 2a guard | 108K output, 430K prefill | 23 / 14 / 11 min | 41 / 25 / 20 min | 10-point drop on easy tasks, caught 98% of the time | 0.04%–3.6% (f = 0.2%–1%) |
| 2b, r = 2, power 0.8 | 117 items × 8K output = 0.94M (**assumed** 8K per item) | 2.8 / 1.5 / 1.1 h | 5.0 / 2.7 / 2.0 h | 5 points | 10% by design, one test |
| 2b, r = 1, power 0.8 | 469 items × 8K = 3.75M | 11.2 / 6.2 / 4.3 h | 20 / 10.8 / 8.2 h | 5 points | 10% |
| 3, agent coding | 355K output, 4.3–4.8M input (97% cached) | 109 / 50 / 37 min (measured) | not measured | ceiling: large failures only | not measured |
| 3, Terminal-Bench 4.1, 3 runs | not measured | not measured | not measured | about 8–10 points | 10% |

## Benchmarks this check cannot run

| Benchmark | Why not | Replacement |
| --- | --- | --- |
| FrontierCode-AA 2.0 | Private task set (Cognition and Artificial Analysis) | Pi-trace Harbor tasks, Terminal-Bench 4.1, a rolling coding set |
| AA-Omniscience v1.1 | Private | HLE-Diamond knowledge partition |
| CritPt v2 hard subset | Private | HLE-Diamond reasoning partition; Terminal-Bench-Science 0.1 is public |
| AA-Briefcase, GDP.pdf, AutomationBench-AA | Artificial Analysis harnesses and judges | None planned; outside the stated capabilities |
| AA-LCR | Removed from the index | MRCR, RULER, NoLiMa |
| HLE-Diamond image items | Left out by decision 6; a separate analysis | Text-only items, reported as such |

## Pilot plan

The pilot measures ψ, r, s_T, the band size per benchmark, tokens per item
and real throughput. Nothing above is final until it runs.

1. **Local (about 3–5 GPU hours in an idle-GPU window).** Mix-128G
   against itself (two seeds) and against Maya-S on a 300-item candidate
   pool. This measures the candidate-against-itself ψ, tokens per item and
   throughput.
2. **Layer 1 at depth.** Done at 8K, 32K and 128K for Mix-128G and at 8K
   and 32K for Maya-S (see [First depth results](#layer-1-divergence-on-real-traces)).
   Maya-S at 128K and both checkpoints at 512K wait on the cycle-cap
   question above.
3. **Reference.** k = 10 samples per pool item on the chosen reference.
   Layer 1 reference values on the selected transcripts. This fixes ψ, r,
   s_T and the band size, and therefore n.
4. **Freeze.** Write the item list, reference values and thresholds to a
   versioned manifest. Measurement runs never change it.

## Decisions

The owner decided these on 2026-12-09.

1. **Reference.** DeepSeek's first-party weights through OpenRouter
   (`deepseek/deepseek-v4.1-flash-1017`, pinned to provider `deepseek`
   with fallbacks off). No second provider. Private Pi transcripts may go to
   it. The pilot has a spend limit of about $50.
2. **Power.** 0.8 at one-sided α = 0.10, so about 470 items per build at
   r = 1.
3. **Time limits.** The per-build guard (Layer 2a plus the Layer 1 canary)
   takes at most 30 minutes. A full quality-loss measurement takes 8 to 14
   hours per checkpoint. It runs rarely, so it may use the whole range.
4. **Capability weights.** The owner's main uses are running the computer
   through a terminal, coding, and sound technical advice. Weights:
   terminal and tool use 0.35 (Terminal-Bench 4.1 and Pi-trace tasks),
   knowledge and technical judgment 0.25, coding 0.20, reasoning 0.10,
   long-context retrieval 0.10. Layer 1 measures long context separately at
   every depth, so its small weight here does not hide a long-context loss.
   The HLE-Diamond knowledge partition tests rare academic facts, not
   technical advice. Technical judgment also needs items built from Pi
   sessions where the owner asked for advice, graded with a rubric. Those
   items are **not built yet**.
5. **Grader.** A cloud model on an included subscription, never the model
   under test. The owner has Claude, Gemini, Kimi K3.1 Pro, GLM-5.4 and
   Grok 4.7. Use an exact answer matcher first and the judge only where the
   matcher cannot decide. The judge is Claude Sonnet 5.5 through the
   `claude` command-line tool: it can be scripted and pinned to one
   version, and the Claude plan does not end. Check it once against Kimi
   K3.1 Pro on 100 graded answers and report the agreement rate. The Z.ai
   plan ends on 2027-01-01, so GLM is not used for a grader that must stay
   fixed.
6. **Image questions.** Left out of this check. The vision tower is not
   quantized: all 266 tensors in `vision/vision.bin` are BF16 copied from
   the original checkpoint, and the abliterated and original folders hold
   byte-identical files. Image questions still pass through the quantized
   language model, so a later, separate analysis can measure them.
7. **Location.** `evals/`, beside `evals/agent_coding/` and the
   `ds-bench --ear10-external` mode.
8. **Abliteration.** Report Mix-128G as served, with abliteration and
   quantization together. The local Maya folder for the original weights
   holds only Maya-S, so a non-abliterated Mix-128G is not on disk.
