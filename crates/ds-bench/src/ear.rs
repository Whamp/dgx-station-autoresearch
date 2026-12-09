use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use clap::ValueEnum;
use ds_engine::{
    RigModelRunner,
    model::{GgufActivationMode, GgufRouterAudit},
};
use ds_frontend::{
    DeepSeekTokenizer,
    template::{ASSISTANT_TOKEN, BOS_TOKEN, THINK_END, USER_TOKEN},
};
use ds_weights::GgufWeightStore;
use serde::Serialize;

use crate::nums::{count_f64, whole_index};

const SCORED_TOKENS: usize = 128;
const DOMAINS: [&str; 5] = ["rust", "python", "math", "technical", "needle"];

#[derive(Clone, Copy, Debug, Serialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Scope {
    Prefill,
    Decode,
    Verify,
    VerifySix,
}

impl Scope {
    pub(crate) fn decode_width(self) -> usize {
        match self {
            Self::Verify => 5,
            Self::VerifySix => 6,
            _ => 1,
        }
    }
}

#[derive(Clone, Copy, Serialize)]
struct Metrics {
    ear10: f64,
    ear: f64,
    kl: f64,
    top1_agreement: bool,
    top5_overlap: f64,
    max_abs_logit_diff: f64,
}

#[derive(Serialize)]
struct ScoredPosition {
    domain: &'static str,
    position: usize,
    token: u32,
    #[serde(flatten)]
    metrics: Metrics,
}

#[derive(Serialize)]
struct Summary {
    positions: usize,
    ear10_mean: f64,
    ear10_median: f64,
    ear10_p5: f64,
    ear10_min: f64,
    full_vocab_ear_mean: f64,
    kl_mean: f64,
    top1_agreement: f64,
    top5_agreement: f64,
    max_abs_logit_diff: f64,
}

#[derive(Serialize)]
struct Evaluation {
    candidate: &'static str,
    summary: Summary,
    positions: Vec<ScoredPosition>,
}

/// Native score rows can be transferred between runs with different kernel settings.
#[derive(Clone, Copy)]
pub(crate) enum NativeLogits<'a> {
    Write(&'a Path),
    Read(&'a Path),
}

#[derive(Clone, Copy)]
pub(crate) enum NativeRouter<'a> {
    Legacy,
    Free,
    Fixed(&'a Path),
    Both(&'a Path),
}

impl NativeRouter<'_> {
    fn gate(self) -> f64 {
        match self {
            Self::Legacy => 0.999,
            Self::Free => 0.97,
            Self::Fixed(_) | Self::Both(_) => 0.99,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Legacy => "native_bf16_fp32",
            Self::Free => "free_router",
            Self::Fixed(_) | Self::Both(_) => "fixed_router",
        }
    }
}

#[expect(
    clippy::print_stdout,
    reason = "the summary line is part of the benchmark's output contract"
)]
fn native_report(
    scope: Scope,
    checkpoint: &Path,
    routing: NativeRouter<'_>,
    positions: &[ScoredPosition],
    expected: usize,
) -> Result<(bool, serde_json::Value)> {
    ensure!(
        positions.len() == expected,
        "incomplete native EAR comparison"
    );
    let summary = summarize(positions);
    let gate = routing.gate();
    println!(
        "{} {scope:?} mean EAR@10 {:.6} over {} positions",
        routing.label(),
        summary.ear10_mean,
        summary.positions
    );
    Ok((
        summary.ear10_mean >= gate,
        serde_json::json!({
            "scope": scope,
            "checkpoint": checkpoint,
            "reference": "saved_native_logits",
            "candidate": routing.label(),
            "gate_minimum": gate,
            "summary": summary,
            "positions": positions,
        }),
    ))
}

enum NativeLogitFile {
    Write(BufWriter<File>),
    Read(BufReader<File>),
}

impl NativeLogitFile {
    fn open(mode: NativeLogits<'_>, header: &serde_json::Value) -> Result<Self> {
        match mode {
            NativeLogits::Write(path) => {
                let mut output = BufWriter::new(File::create_new(path)?);
                writeln!(output, "{header}")?;
                Ok(Self::Write(output))
            }
            NativeLogits::Read(path) => {
                let mut input = BufReader::new(File::open(path)?);
                let mut line = String::new();
                input.read_line(&mut line)?;
                ensure!(
                    serde_json::from_str::<serde_json::Value>(&line)? == *header,
                    "native EAR reference checkpoint, scope, or teacher tokens differ"
                );
                Ok(Self::Read(input))
            }
        }
    }

    fn score_row(
        &mut self,
        candidate: &[f32],
        bytes: &mut [u8],
        reference: &mut [f32],
    ) -> Result<Option<Metrics>> {
        match self {
            Self::Write(output) => {
                for (bytes, value) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(candidate) {
                    *bytes = value.to_le_bytes();
                }
                output.write_all(bytes)?;
                Ok(None)
            }
            Self::Read(input) => {
                input.read_exact(bytes)?;
                for (value, bytes) in reference.iter_mut().zip(bytes.as_chunks::<4>().0) {
                    *value = f32::from_le_bytes(*bytes);
                }
                Ok(Some(compare(reference, candidate)?))
            }
        }
    }

    #[expect(
        clippy::print_stderr,
        reason = "per-domain progress lines are part of the benchmark's output contract"
    )]
    fn evaluate(
        &mut self,
        runner: &mut RigModelRunner,
        samples: &[(&'static str, Vec<u32>, usize)],
        scope: Scope,
        mut router: Option<&mut Self>,
        deadline: Instant,
    ) -> Result<Vec<ScoredPosition>> {
        let vocab = ds_config::ds41::VOCAB_SIZE;
        let mut bytes = vec![0; vocab * size_of::<f32>()];
        let mut reference = vec![0.0; vocab];
        let mut positions = Vec::new();
        for (domain, tokens, prompt_len) in samples {
            ensure!(
                Instant::now() < deadline,
                "native EAR reached its time limit"
            );
            let prefill_len = if matches!(scope, Scope::Prefill) {
                tokens.len()
            } else {
                *prompt_len
            };
            let first_scored = tokens.len() - SCORED_TOKENS;
            let record_row = |position, row: &[f32]| {
                ensure!(row.len() == vocab, "unexpected native logit row width");
                if let Some(metrics) = self.score_row(row, &mut bytes, &mut reference)? {
                    positions.push(ScoredPosition {
                        domain,
                        position,
                        token: tokens[position],
                        metrics,
                    });
                }
                Ok(())
            };
            if let Some(file) = router.as_deref_mut() {
                let trace = match file {
                    Self::Write(_) => GgufRouterAudit::capture(tokens.len())?,
                    Self::Read(input) => GgufRouterAudit::read(tokens.len(), input)?,
                };
                let trace = runner.evaluate_gguf_router_audit(
                    tokens,
                    prefill_len,
                    first_scored,
                    scope.decode_width(),
                    trace,
                    record_row,
                )?;
                if let Self::Write(output) = file {
                    trace.write(output)?;
                }
            } else {
                runner.evaluate_gguf_teacher_forced(
                    tokens,
                    prefill_len,
                    first_scored,
                    scope.decode_width(),
                    GgufActivationMode::default(),
                    record_row,
                )?;
            }
            eprintln!("Native EAR {scope:?} {domain} completed");
        }
        self.finish()?;
        if let Some(file) = router {
            file.finish()?;
        }
        Ok(positions)
    }

    fn finish(&mut self) -> Result<()> {
        match self {
            Self::Write(output) => output.flush()?,
            Self::Read(input) => ensure!(input.fill_buf()?.is_empty(), "extra native EAR scores"),
        }
        Ok(())
    }
}

pub(crate) fn top_tokens(logits: &[f32]) -> [usize; 10] {
    let mut indices = [usize::MAX; 10];
    for (idx, &logit) in logits.iter().enumerate() {
        if indices[9] != usize::MAX && logit <= logits[indices[9]] {
            continue;
        }
        let rank = indices.partition_point(|&prior| prior != usize::MAX && logits[prior] >= logit);
        indices.copy_within(rank..9, rank + 1);
        indices[rank] = idx;
    }
    indices
}

struct SoftmaxNormalizer {
    peak: f64,
    log_sum: f64,
}

impl SoftmaxNormalizer {
    fn new(logits: impl Iterator<Item = f32> + Clone) -> Self {
        let peak = f64::from(logits.clone().fold(f32::NEG_INFINITY, f32::max));
        let log_sum = logits
            .map(|logit| (f64::from(logit) - peak).exp())
            .sum::<f64>()
            .ln();
        Self { peak, log_sum }
    }

    fn log_probability(&self, logit: f32) -> f64 {
        f64::from(logit) - self.peak - self.log_sum
    }
}

fn compare(reference: &[f32], candidate: &[f32]) -> Result<Metrics> {
    ensure!(
        reference.len() >= 10
            && reference.len() == candidate.len()
            && reference
                .iter()
                .chain(candidate)
                .all(|value| value.is_finite()),
        "EAR requires finite and equal-length logits for at least ten tokens"
    );
    let reference_top = top_tokens(reference);
    let candidate_top = top_tokens(candidate);
    let reference_top_log_z = SoftmaxNormalizer::new(reference_top.iter().map(|&i| reference[i]));
    let candidate_top_log_z = SoftmaxNormalizer::new(reference_top.iter().map(|&i| candidate[i]));
    let reference_log_z = SoftmaxNormalizer::new(reference.iter().copied());
    let candidate_log_z = SoftmaxNormalizer::new(candidate.iter().copied());
    let ear10 = reference_top
        .iter()
        .map(|&i| {
            let p = reference_top_log_z.log_probability(reference[i]);
            let q = candidate_top_log_z.log_probability(candidate[i]);
            p.min(q).exp()
        })
        .sum::<f64>();
    let (mut ear, mut kl, mut max_abs_logit_diff) = (0.0, 0.0, 0.0_f64);
    for (&reference, &candidate) in reference.iter().zip(candidate) {
        let p = reference_log_z.log_probability(reference);
        let q = candidate_log_z.log_probability(candidate);
        ear += p.min(q).exp();
        kl += p.exp() * (p - q);
        max_abs_logit_diff =
            max_abs_logit_diff.max((f64::from(reference) - f64::from(candidate)).abs());
    }
    Ok(Metrics {
        ear10: ear10.min(1.0),
        ear: ear.min(1.0),
        kl: kl.max(0.0),
        top1_agreement: reference_top[0] == candidate_top[0],
        top5_overlap: count_f64(
            reference_top[..5]
                .iter()
                .filter(|id| candidate_top[..5].contains(id))
                .count(),
        ) / 5.0,
        max_abs_logit_diff,
    })
}

fn summarize(positions: &[ScoredPosition]) -> Summary {
    let mut ear10: Vec<_> = positions.iter().map(|p| p.metrics.ear10).collect();
    ear10.sort_by(f64::total_cmp);
    let quantile = |fraction: f64| {
        let index = fraction * count_f64(ear10.len() - 1);
        let lower = whole_index(index.floor());
        let fraction = index.fract();
        ear10[lower] * (1.0 - fraction) + ear10[whole_index(index.ceil())] * fraction
    };
    let n = count_f64(positions.len());
    Summary {
        positions: positions.len(),
        ear10_mean: ear10.iter().sum::<f64>() / n,
        ear10_median: quantile(0.5),
        ear10_p5: quantile(0.05),
        ear10_min: ear10[0],
        full_vocab_ear_mean: positions.iter().map(|p| p.metrics.ear).sum::<f64>() / n,
        kl_mean: positions.iter().map(|p| p.metrics.kl).sum::<f64>() / n,
        top1_agreement: count_f64(
            positions
                .iter()
                .filter(|p| p.metrics.top1_agreement)
                .count(),
        ) / n,
        top5_agreement: positions
            .iter()
            .map(|p| p.metrics.top5_overlap)
            .sum::<f64>()
            / n,
        max_abs_logit_diff: positions
            .iter()
            .map(|p| p.metrics.max_abs_logit_diff)
            .fold(0.0, f64::max),
    }
}

fn calibration(tokenizer: &DeepSeekTokenizer, domain: &str) -> Result<(Vec<u32>, usize)> {
    let (prompt, completion) = match domain {
        "rust" => (
            "Implement a bounded queue with a fixed number of slots. Explain how ownership moves through the queue and how the tests cover wraparound.",
            include_str!("ear_corpus/rust.txt"),
        ),
        "python" => (
            "Write a streaming Python function that aggregates time-aligned measurements. Explain how it handles gaps and multiple channels.",
            include_str!("ear_corpus/python.txt"),
        ),
        "math" => (
            "Count length-eight binary strings with exactly three ones and no adjacent ones. Give a general derivation and check its boundary cases.",
            include_str!("ear_corpus/math.txt"),
        ),
        "technical" => (
            "Explain how an SSD controller performs an atomic metadata update after a power interruption. Describe one failure mode and a reproducing test.",
            include_str!("ear_corpus/technical.txt"),
        ),
        "needle" => ("", include_str!("ear_corpus/needle.txt")),
        _ => anyhow::bail!("unknown EAR domain {domain:?}"),
    };
    let mut tokens = if domain == "needle" {
        let filler = (0..512).fold(String::new(), |mut filler, i| {
            use std::fmt::Write as _;
            let _ = writeln!(
                filler,
                "Ledger sector {i} records routine inventory and a periodic calibration check."
            );
            filler
        });
        let mut tokens = tokenizer.encode(&format!("{BOS_TOKEN}{USER_TOKEN}{filler}"))?;
        let tail = tokenizer.encode(&format!(
            "\nThe active ledger assigns the audit code 47 to the violet coupler.\n\
             An archived ledger assigns the inactive coupler 3. Which code is active?\
             {ASSISTANT_TOKEN}{THINK_END}"
        ))?;
        tokens.truncate(4096 - tail.len());
        tokens.extend(tail);
        tokens
    } else {
        tokenizer.encode(&format!(
            "{BOS_TOKEN}{USER_TOKEN}{prompt}{ASSISTANT_TOKEN}{THINK_END}"
        ))?
    };
    let prompt_len = tokens.len();
    let continuation = tokenizer.encode(completion.trim_end())?;
    ensure!(
        continuation.len() >= SCORED_TOKENS,
        "EAR domain {domain} needs {SCORED_TOKENS} teacher tokens"
    );
    tokens.extend_from_slice(&continuation[..SCORED_TOKENS]);
    Ok((tokens, prompt_len))
}

#[expect(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "progress and result lines are part of the benchmark's output contract"
)]
#[expect(
    clippy::too_many_lines,
    reason = "loads the model, scores every candidate in order, then writes one report"
)]
pub(crate) fn run(
    scope: Scope,
    domain: Option<&str>,
    native_logits: Option<NativeLogits<'_>>,
    native_router: NativeRouter<'_>,
    results_dir: &Path,
    stamp: &str,
    deadline: Instant,
) -> Result<u8> {
    ensure!(
        domain.is_none_or(|name| DOMAINS.contains(&name)),
        "unknown EAR domain {domain:?}"
    );
    let model_dir = ds_config::require_model_dir()?;
    let store = Arc::new(GgufWeightStore::open(
        &model_dir,
        ds_config::hw::DEFAULT_HOT_EXPERTS_PER_LAYER,
    )?);
    let tokenizer = DeepSeekTokenizer::from_model_dir(&model_dir)?;
    let mut samples = Vec::new();
    for domain in DOMAINS
        .into_iter()
        .filter(|name| domain.is_none_or(|selected| selected == *name))
    {
        let (mut tokens, prompt_len) = calibration(&tokenizer, domain)?;
        if matches!(scope, Scope::Prefill) && domain == "needle" {
            tokens.truncate(prompt_len);
        }
        samples.push((domain, tokens, prompt_len));
    }
    let header = serde_json::json!({
        "version": 1,
        "checkpoint": model_dir.canonicalize()?,
        "scope": scope,
        "samples": samples,
        "vocab_size": ds_config::ds41::VOCAB_SIZE,
    });
    let both_reader = match (&native_logits, native_router) {
        (Some(NativeLogits::Read(path)), NativeRouter::Both(_)) => Some(*path),
        _ => None,
    };
    let mut router = match (native_router, &native_logits) {
        (NativeRouter::Fixed(path) | NativeRouter::Both(path), Some(mode)) => {
            let mode = match mode {
                NativeLogits::Write(_) => {
                    ensure!(
                        std::env::var("DS_GGUF_EXACT_REF").as_deref() == Ok("1"),
                        "fixed-router capture requires DS_GGUF_EXACT_REF=1"
                    );
                    NativeLogits::Write(path)
                }
                NativeLogits::Read(_) => NativeLogits::Read(path),
            };
            let mut router_header = header.clone();
            router_header["format"] = "gguf_topk_router_trace".into();
            Some(NativeLogitFile::open(mode, &router_header)?)
        }
        _ => None,
    };
    let mut native_file = native_logits
        .map(|mode| NativeLogitFile::open(mode, &header))
        .transpose()?;
    let mut runner = RigModelRunner::load_full_with_engram(
        store,
        None,
        ds_config::hw::DEFAULT_CONCURRENT_SLOTS,
        |phase| eprintln!("{phase}"),
    )?;
    if let Some(file) = native_file.as_mut() {
        let positions = file.evaluate(&mut runner, &samples, scope, router.as_mut(), deadline)?;
        if matches!(file, NativeLogitFile::Write(_)) {
            return Ok(0);
        }
        let checkpoint = model_dir.canonicalize()?;
        let expected = samples.len() * SCORED_TOKENS;
        let (mut passed, mut report) =
            native_report(scope, &checkpoint, native_router, &positions, expected)?;
        if let Some(path) = both_reader {
            let mut file = NativeLogitFile::open(NativeLogits::Read(path), &header)?;
            let positions = file.evaluate(&mut runner, &samples, scope, None, deadline)?;
            let (free_passed, free_report) =
                native_report(scope, &checkpoint, NativeRouter::Free, &positions, expected)?;
            report["free_router"] = free_report;
            passed &= free_passed;
        }
        std::fs::create_dir_all(results_dir)?;
        std::fs::write(
            results_dir.join(format!("ear10-{stamp}.json")),
            serde_json::to_vec_pretty(&report)?,
        )?;
        return Ok(u8::from(!passed));
    }
    let candidates = [
        (
            "prefill_only",
            GgufActivationMode {
                prefill: true,
                decode: false,
            },
        ),
        (
            "full_q8",
            GgufActivationMode {
                prefill: true,
                decode: true,
            },
        ),
    ];
    let mut observations = [Vec::new(), Vec::new()];
    for (domain, tokens, prompt_len) in samples {
        ensure!(
            Instant::now() < deadline,
            "EAR benchmark reached its time limit before {domain}"
        );
        let first_scored = tokens.len() - SCORED_TOKENS;
        let prefill_len = if matches!(scope, Scope::Prefill) {
            tokens.len()
        } else {
            prompt_len
        };
        let mut reference = Vec::with_capacity(SCORED_TOKENS);
        runner
            .evaluate_gguf_teacher_forced(
                &tokens,
                prefill_len,
                first_scored,
                scope.decode_width(),
                GgufActivationMode::default(),
                |_, row| {
                    reference.push(row.to_vec());
                    Ok(())
                },
            )
            .with_context(|| format!("EAR reference for {domain}"))?;
        ensure!(
            reference.len() == SCORED_TOKENS,
            "incomplete EAR reference for {domain}"
        );
        for (index, (name, mode)) in candidates.iter().enumerate() {
            // Both candidate modes use identical kernels and KV in this scope.
            if index == 1 && matches!(scope, Scope::Prefill) {
                continue;
            }
            ensure!(
                Instant::now() < deadline,
                "EAR benchmark reached its time limit before {domain} {name}"
            );
            runner
                .evaluate_gguf_teacher_forced(
                    &tokens,
                    prefill_len,
                    first_scored,
                    scope.decode_width(),
                    *mode,
                    |position, row| {
                        observations[index].push(ScoredPosition {
                            domain,
                            position,
                            token: tokens[position],
                            metrics: compare(&reference[position - first_scored], row)?,
                        });
                        Ok(())
                    },
                )
                .with_context(|| format!("EAR candidate {name} for {domain}"))?;
        }
        eprintln!("EAR {scope:?} {domain} completed");
    }
    let evaluated: Vec<_> = candidates
        .iter()
        .zip(observations)
        .filter(|(_, positions)| !positions.is_empty())
        .map(|((candidate, _), positions)| Evaluation {
            candidate,
            summary: summarize(&positions),
            positions,
        })
        .collect();
    let report = serde_json::json!({
        "scope": scope,
        "checkpoint": model_dir.canonicalize()?,
        "reference": "native_bf16_fp32",
        "draft": "none",
        "cache": "cold",
        "q8_projections": {
            "attention": true,
            "shared": true,
            "routed": true,
        },
        "concurrency": 1,
        "gate_preferred": 0.99,
        "gate_minimum": 0.98,
        "full_q8_prefill_equals_prefill_only": matches!(scope, Scope::Prefill),
        "evaluations": evaluated,
    });
    std::fs::create_dir_all(results_dir)?;
    let path = results_dir.join(format!("ear10-{stamp}.json"));
    std::fs::write(&path, serde_json::to_vec_pretty(&report)?)?;
    for result in &evaluated {
        println!(
            "{} {scope:?} mean EAR@10 {:.6} over {} positions",
            result.candidate, result.summary.ear10_mean, result.summary.positions
        );
    }
    println!(
        "EAR per-position and aggregate metrics written to {}",
        path.display()
    );
    Ok(u8::from(
        evaluated
            .iter()
            .any(|result| result.summary.ear10_mean < 0.98),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ear10_renormalizes_on_the_references_top_ten() {
        let reference = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -20.0];
        let mut candidate = reference;
        candidate[10] = 10.0;
        let m = compare(&reference, &candidate).expect("equal-length rows compare");
        assert!((m.ear10 - 1.0).abs() < 1e-12);
        assert!(m.ear < 0.002);
        assert!(m.kl > 6.0);
        assert!(!m.top1_agreement);
        assert_eq!(m.top5_overlap, 0.8);
    }
}
