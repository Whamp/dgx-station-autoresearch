//! EAR@10 against a hosted provider's top-20 log probabilities.
//!
//! The reference file holds, per sample, the user prompt, the provider's prompt
//! token count and each sampled position's token bytes with its top-20
//! alternatives. The engine is teacher-forced on the provider's sampled path.
//! See `docs/knowledge/external-logprob-reference.md`.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use ds_engine::{RigModelRunner, model::GgufActivationMode};
use ds_frontend::{
    DeepSeekTokenizer,
    template::{ASSISTANT_TOKEN, BOS_TOKEN, THINK_END, USER_TOKEN},
};
use ds_weights::GgufWeightStore;
use serde::{Deserialize, Serialize};

use crate::nums::{count_f64, id_usize, whole_index};

use crate::ear::{Scope, top_tokens};

const SCORED_TOKENS: usize = 128;
const TOP: usize = 10;
/// Providers report tokens outside their returned set as -9999.
const MISSING_LOGPROB: f64 = -9000.0;
/// The `DeepSeek` API spells some special tokens differently from the GGUF vocabulary:
/// end-of-sentence with doubled bars, and the thinking markers by name. The thinking
/// spellings are inferred: the vocabulary has no other token they could be.
const TOKEN_ALIASES: [(&str, &str); 3] = [
    ("<｜｜end▁of▁sentence｜｜>", "<｜end▁of▁sentence｜>"),
    ("<｜begin▁of▁thinking｜>", "<think>"),
    ("<｜end▁of▁thinking｜>", "</think>"),
];

#[derive(Deserialize)]
struct Reference {
    provider: String,
    model: String,
    collected: String,
    settings: serde_json::Value,
    samples: Vec<Sample>,
}

#[derive(Deserialize)]
struct Sample {
    domain: String,
    user: String,
    prompt_tokens: usize,
    positions: Vec<ReferencePosition>,
}

#[derive(Deserialize)]
struct ReferencePosition {
    bytes: Vec<u8>,
    top: Vec<Alternative>,
}

#[derive(Deserialize)]
struct Alternative {
    bytes: Vec<u8>,
    logprob: f64,
}

#[derive(Serialize)]
struct Scored<'a> {
    domain: &'a str,
    position: usize,
    token: u32,
    ear10: f64,
    top1_agreement: bool,
    top5_overlap: f64,
}

/// One scored position in full, for the detail file.
#[derive(Serialize)]
struct Detail<'a> {
    domain: &'a str,
    position: usize,
    /// The reference's alternatives, most likely first: token ID, reference log
    /// probability, and the candidate's log probability over the whole vocabulary.
    reference: Vec<(u32, f64, f64)>,
    /// The candidate's ten most likely tokens: ID, text and log probability.
    candidate: Vec<(u32, String, f64)>,
    /// Entropy of the candidate's whole-vocabulary distribution, in nats.
    candidate_entropy: f64,
}

#[derive(Serialize)]
struct Summary {
    positions: usize,
    ear10_mean: f64,
    ear10_median: f64,
    ear10_p5: f64,
    ear10_min: f64,
    top1_agreement: f64,
    top5_agreement: f64,
}

/// GPT-2 byte-level alphabet: printable bytes map to themselves, the rest to U+0100 onward.
fn byte_level_chars() -> HashMap<char, u8> {
    let printable = |b: u8| matches!(b, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF);
    let mut shifted = 0;
    (0..=u8::MAX)
        .map(|byte| {
            if printable(byte) {
                (char::from(byte), byte)
            } else {
                shifted += 1;
                (
                    char::from_u32(255 + shifted).expect("valid shifted char"),
                    byte,
                )
            }
        })
        .collect()
}

/// Map each vocabulary entry's raw bytes to its ID, preferring ordinary BPE tokens.
fn token_ids_by_bytes(tokenizer: &DeepSeekTokenizer) -> HashMap<Vec<u8>, u32> {
    let chars = byte_level_chars();
    let added: HashSet<u32> = tokenizer
        .inner()
        .get_added_tokens_decoder()
        .keys()
        .copied()
        .collect();
    let mut vocab: Vec<_> = tokenizer.inner().get_vocab(true).into_iter().collect();
    vocab.sort_by_key(|&(_, id)| (added.contains(&id), id));
    let mut index = HashMap::with_capacity(vocab.len());
    for (text, id) in vocab {
        let bytes = if added.contains(&id) {
            None
        } else {
            text.chars().map(|c| chars.get(&c).copied()).collect()
        };
        index
            .entry(bytes.unwrap_or_else(|| text.into_bytes()))
            .or_insert(id);
    }
    index
}

fn log_sum_exp(values: impl Iterator<Item = f64> + Clone) -> f64 {
    let peak = values.clone().fold(f64::NEG_INFINITY, f64::max);
    peak + values.map(|v| (v - peak).exp()).sum::<f64>().ln()
}

/// Same EAR@10 as `ear::compare`: both sides renormalized over the reference's top ten.
fn score(reference: &[(u32, f64)], candidate: &[f32]) -> (f64, bool, f64) {
    let top = &reference[..TOP];
    let logit = |id: u32| f64::from(candidate[id_usize(id)]);
    let reference_z = log_sum_exp(top.iter().map(|&(_, lp)| lp));
    let candidate_z = log_sum_exp(top.iter().map(|&(id, _)| logit(id)));
    let ear10 = top
        .iter()
        .map(|&(id, lp)| (lp - reference_z).min(logit(id) - candidate_z).exp())
        .sum::<f64>()
        .min(1.0);
    let candidate_top = top_tokens(candidate);
    let top5 = count_f64(
        top[..5]
            .iter()
            .filter(|&&(id, _)| candidate_top[..5].contains(&id_usize(id)))
            .count(),
    ) / 5.0;
    (ear10, candidate_top[0] == id_usize(top[0].0), top5)
}

/// The candidate's whole-vocabulary distribution at one position.
struct CandidateDistribution {
    /// Each reference alternative: token ID, reference log probability, candidate log probability.
    alternatives: Vec<(u32, f64, f64)>,
    /// The candidate's ten most likely token IDs with their log probabilities.
    top: [(usize, f64); 10],
    /// Entropy in nats.
    entropy: f64,
}

fn candidate_distribution(reference: &[(u32, f64)], candidate: &[f32]) -> CandidateDistribution {
    let z = log_sum_exp(candidate.iter().map(|&logit| f64::from(logit)));
    let log_prob = |id: usize| f64::from(candidate[id]) - z;
    CandidateDistribution {
        alternatives: reference
            .iter()
            .map(|&(id, lp)| (id, lp, log_prob(id_usize(id))))
            .collect(),
        top: top_tokens(candidate).map(|id| (id, log_prob(id))),
        entropy: -(0..candidate.len())
            .map(|id| log_prob(id).exp() * log_prob(id))
            .sum::<f64>(),
    }
}

fn summarize<'a>(positions: impl Iterator<Item = &'a Scored<'a>>) -> Summary {
    let positions: Vec<_> = positions.collect();
    let mut ear10: Vec<_> = positions.iter().map(|p| p.ear10).collect();
    ear10.sort_by(f64::total_cmp);
    let n = count_f64(ear10.len());
    let quantile = |fraction: f64| {
        let index = fraction * count_f64(ear10.len() - 1);
        let lower = whole_index(index.floor());
        ear10[lower] * (1.0 - index.fract()) + ear10[whole_index(index.ceil())] * index.fract()
    };
    Summary {
        positions: ear10.len(),
        ear10_mean: ear10.iter().sum::<f64>() / n,
        ear10_median: quantile(0.5),
        ear10_p5: quantile(0.05),
        ear10_min: ear10[0],
        top1_agreement: count_f64(positions.iter().filter(|p| p.top1_agreement).count()) / n,
        top5_agreement: positions.iter().map(|p| p.top5_overlap).sum::<f64>() / n,
    }
}

#[expect(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "progress and result lines are part of the benchmark's output contract"
)]
#[expect(
    clippy::too_many_lines,
    reason = "loads the reference, scores every sample in order, then writes one report"
)]
pub(crate) fn run(
    scope: Scope,
    reference_path: &Path,
    results_dir: &Path,
    stamp: &str,
    deadline: Instant,
) -> Result<u8> {
    let reference: Reference = serde_json::from_slice(
        &std::fs::read(reference_path)
            .with_context(|| format!("read {}", reference_path.display()))?,
    )
    .context("parse external EAR reference")?;
    let model_dir = ds_config::require_model_dir()?;
    let tokenizer = DeepSeekTokenizer::from_model_dir(&model_dir)?;
    let ids = token_ids_by_bytes(&tokenizer);
    let lookup = |bytes: &[u8]| {
        let alias = TOKEN_ALIASES
            .iter()
            .find(|(spelled, _)| spelled.as_bytes() == bytes)
            .map(|(_, token)| token.as_bytes());
        ids.get(alias.unwrap_or(bytes)).copied().with_context(|| {
            format!(
                "reference token {:?} matches no vocabulary entry",
                String::from_utf8_lossy(bytes)
            )
        })
    };
    let mut samples = Vec::with_capacity(reference.samples.len());
    for sample in &reference.samples {
        let mut tokens = tokenizer.encode(&format!(
            "{BOS_TOKEN}{USER_TOKEN}{}{ASSISTANT_TOKEN}{THINK_END}",
            sample.user
        ))?;
        ensure!(
            tokens.len() == sample.prompt_tokens,
            "{} prompt encodes to {} tokens here but {} at the provider",
            sample.domain,
            tokens.len(),
            sample.prompt_tokens
        );
        ensure!(
            sample.positions.len() >= SCORED_TOKENS,
            "{} reference has {} positions, needs {SCORED_TOKENS}",
            sample.domain,
            sample.positions.len()
        );
        let prompt_len = tokens.len();
        let mut targets = Vec::with_capacity(SCORED_TOKENS);
        let mut tops = Vec::with_capacity(SCORED_TOKENS);
        for position in &sample.positions[..SCORED_TOKENS] {
            targets.push(lookup(&position.bytes)?);
            let mut top = position
                .top
                .iter()
                .filter(|a| a.logprob > MISSING_LOGPROB)
                .map(|a| Ok((lookup(&a.bytes)?, a.logprob)))
                .collect::<Result<Vec<_>>>()?;
            top.sort_by(|a, b| b.1.total_cmp(&a.1));
            ensure!(
                top.len() >= TOP,
                "{} reference position has only {} usable alternatives",
                sample.domain,
                top.len()
            );
            tops.push(top);
        }
        // The row at position p predicts token p + 1, so the last sampled token is never input.
        tokens.extend_from_slice(&targets[..SCORED_TOKENS - 1]);
        samples.push((sample.domain.as_str(), tokens, prompt_len, targets, tops));
    }

    let store = Arc::new(GgufWeightStore::open(
        &model_dir,
        ds_config::hw::DEFAULT_HOT_EXPERTS_PER_LAYER,
    )?);
    let mut runner = RigModelRunner::load_full_with_engram(
        store,
        None,
        ds_config::hw::DEFAULT_CONCURRENT_SLOTS,
        |phase| eprintln!("{phase}"),
    )?;
    let mut positions = Vec::with_capacity(samples.len() * SCORED_TOKENS);
    let mut details = Vec::with_capacity(samples.len() * SCORED_TOKENS);
    for (domain, tokens, prompt_len, targets, tops) in &samples {
        ensure!(
            Instant::now() < deadline,
            "external EAR reached its time limit before {domain}"
        );
        let prefill_len = if matches!(scope, Scope::Prefill) {
            tokens.len()
        } else {
            *prompt_len
        };
        runner
            .evaluate_gguf_teacher_forced(
                tokens,
                prefill_len,
                *prompt_len - 1,
                scope.decode_width(),
                GgufActivationMode::default(),
                |position, row| {
                    let index = position + 1 - prompt_len;
                    let (ear10, top1_agreement, top5_overlap) = score(&tops[index], row);
                    positions.push(Scored {
                        domain,
                        position: index,
                        token: targets[index],
                        ear10,
                        top1_agreement,
                        top5_overlap,
                    });
                    let candidate = candidate_distribution(&tops[index], row);
                    details.push(Detail {
                        domain,
                        position: index,
                        reference: candidate.alternatives,
                        candidate: candidate
                            .top
                            .into_iter()
                            .map(|(id, lp)| {
                                let id = u32::try_from(id)?;
                                Ok((id, tokenizer.decode_all(&[id], false)?, lp))
                            })
                            .collect::<Result<_>>()?,
                        candidate_entropy: candidate.entropy,
                    });
                    Ok(())
                },
            )
            .with_context(|| format!("external EAR {domain}"))?;
        eprintln!("External EAR {scope:?} {domain} completed");
    }
    ensure!(
        positions.len() == samples.len() * SCORED_TOKENS,
        "incomplete external EAR comparison"
    );
    let summary = summarize(positions.iter());
    let by_domain: serde_json::Map<_, _> = samples
        .iter()
        .map(|(domain, ..)| {
            let summary = summarize(positions.iter().filter(|p| p.domain == *domain));
            Ok(((*domain).to_owned(), serde_json::to_value(summary)?))
        })
        .collect::<Result<_>>()?;
    let report = serde_json::json!({
        "scope": scope,
        "checkpoint": model_dir.canonicalize()?,
        "reference": {
            "kind": "external_top20_logprobs",
            "file": reference_path,
            "provider": reference.provider,
            "model": reference.model,
            "collected": reference.collected,
            "settings": reference.settings,
        },
        "candidate": "default_serving_kernels",
        "draft": "none",
        "full_vocab_ear_and_kl": "not measured: the reference returns 20 alternatives",
        "summary": summary,
        "by_domain": by_domain,
        "positions": positions,
    });
    std::fs::create_dir_all(results_dir)?;
    let path = results_dir.join(format!("ear10-external-{stamp}.json"));
    std::fs::write(&path, serde_json::to_vec_pretty(&report)?)?;
    // The detail file spells out the candidate's own choices as text. Keep it out of Git.
    let detail_path = results_dir.join(format!("ear10-external-{stamp}-detail.json"));
    std::fs::write(&detail_path, serde_json::to_vec(&details)?)?;
    for (domain, value) in &by_domain {
        println!(
            "external {scope:?} {domain} mean EAR@10 {:.6} top1 {:.4}",
            value["ear10_mean"], value["top1_agreement"]
        );
    }
    println!(
        "external {scope:?} mean EAR@10 {:.6} over {} positions; report {}",
        summary.ear10_mean,
        summary.positions,
        path.display()
    );
    println!(
        "external {scope:?} per-position detail {}",
        detail_path.display()
    );
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_level_alphabet_is_a_bijection_matching_gpt2() {
        let chars = byte_level_chars();
        assert_eq!(chars.len(), 256);
        assert_eq!(chars.values().copied().collect::<HashSet<_>>().len(), 256);
        assert_eq!(chars[&'Ġ'], b' ');
        assert_eq!(chars[&'Ċ'], b'\n');
        assert_eq!(chars[&'a'], b'a');
    }

    #[test]
    fn candidate_distribution_reports_normalized_log_probabilities_and_entropy() {
        // Probabilities 1/2, 1/4, 1/8, 1/16 and eight of 1/128, shifted by a constant
        // that softmax must remove.
        let mut probabilities = vec![0.5_f32, 0.25, 0.125, 0.0625];
        probabilities.extend([1.0 / 128.0; 8]);
        let logits: Vec<f32> = probabilities.iter().map(|p| p.ln() + 3.0).collect();
        let reference = [(1_u32, -0.1), (0, -2.5)];
        let found = candidate_distribution(&reference, &logits);
        let near = |a: f64, b: f64| (a - b).abs() < 1e-5;
        let (alternatives, top) = (found.alternatives, found.top);
        assert_eq!((alternatives[0].0, alternatives[0].1), (1, -0.1));
        assert!(near(alternatives[0].2, 0.25_f64.ln()) && near(alternatives[1].2, 0.5_f64.ln()));
        assert_eq!((top[0].0, top[1].0), (0, 1));
        assert!(near(top[0].1, 0.5_f64.ln()) && near(top[1].1, 0.25_f64.ln()));
        // 1/2 + 2/4 + 3/8 + 4/16 + 8 * 7/128 = 2.0625 bits.
        assert!(near(found.entropy, 2.0625 * std::f64::consts::LN_2));
    }

    #[test]
    fn identical_distributions_score_one_and_disjoint_mass_scores_low() {
        let mut logits = vec![-30.0_f32; 32];
        let reference: Vec<_> = (0..20_u16)
            .map(|id| (u32::from(id), -f64::from(id) * 0.5))
            .collect();
        for id in 0..20_u16 {
            logits[usize::from(id)] = -f32::from(id) * 0.5;
        }
        let (ear10, top1, top5) = score(&reference, &logits);
        assert!((ear10 - 1.0).abs() < 1e-6 && top1 && (top5 - 1.0).abs() < f64::EPSILON);
        logits[0] = -20.0;
        let (ear10, top1, _) = score(&reference, &logits);
        assert!(ear10 < 0.8 && !top1);
    }
}
