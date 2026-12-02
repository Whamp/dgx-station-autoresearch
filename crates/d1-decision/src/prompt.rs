//! Exact Rust port of LiquidAI/d1-3B's `prompt.py` and `api.py`.
//!
//! Preserves exact prompt formatting, option alias assignment, single-token
//! readout groups, max-pooled option softmax, and typed `noul` / `choice` /
//! `score` response schemas.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use anyhow::{Context, Result, bail};
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use tokenizers::Tokenizer;

pub const IM_START: &str = "<|im_start|>";
pub const IM_END: &str = "<|im_end|>";
pub const BOS_TOKEN: &str = "<|startoftext|>";
pub const MAX_CONTEXT_TOKENS: usize = 32_768;

const YES_FORMS: [&str; 3] = ["yes", "Yes", "YES"];
const NO_FORMS: [&str; 3] = ["no", "No", "NO"];

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum QuestionSpec {
    Noul {
        instructions: String,
        #[serde(default)]
        criteria: Option<NoulCriteria>,
    },
    Choice {
        instructions: String,
        criteria: IndexMap<String, Option<String>>,
    },
    Score {
        instructions: String,
        criteria: Vec<String>,
    },
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct NoulCriteria {
    #[serde(rename = "true", default)]
    pub true_desc: Option<String>,
    #[serde(rename = "false", default)]
    pub false_desc: Option<String>,
}

impl QuestionSpec {
    pub fn validate(&self, name: &str) -> Result<()> {
        match self {
            QuestionSpec::Noul { instructions, .. } => {
                if instructions.trim().is_empty() {
                    bail!("question '{name}' has empty instructions");
                }
            }
            QuestionSpec::Choice {
                instructions,
                criteria,
            } => {
                if instructions.trim().is_empty() {
                    bail!("question '{name}' has empty instructions");
                }
                if criteria.is_empty() {
                    bail!("choice question '{name}' must have at least 1 option in criteria");
                }
            }
            QuestionSpec::Score {
                instructions,
                criteria,
            } => {
                if instructions.trim().is_empty() {
                    bail!("question '{name}' has empty instructions");
                }
                if !(2..=10).contains(&criteria.len()) {
                    bail!(
                        "score question '{name}' must have between 2 and 10 levels (got {})",
                        criteria.len()
                    );
                }
            }
        }
        Ok(())
    }
}

pub struct D1Tokenizer {
    inner: Tokenizer,
    bos: String,
}

impl D1Tokenizer {
    pub fn from_model_dir(model_dir: &Path) -> Result<Self> {
        let tok_path = model_dir.join("tokenizer.json");
        let inner = Tokenizer::from_file(&tok_path)
            .map_err(|e| anyhow::anyhow!("failed to load tokenizer {}: {e}", tok_path.display()))?;
        Ok(Self {
            inner,
            bos: BOS_TOKEN.to_string(),
        })
    }

    pub fn bos(&self) -> &str {
        &self.bos
    }

    pub fn encode_no_special(&self, text: &str) -> Result<Vec<i32>> {
        let enc = self
            .inner
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!("tokenizer encode failed: {e}"))?;
        Ok(enc.get_ids().iter().map(|&id| id as i32).collect())
    }

    fn single_token_ids(&self, texts: &[&str]) -> Result<Vec<usize>> {
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        for &t in texts {
            let ids = self.encode_no_special(t)?;
            if ids.len() == 1 {
                let id = ids[0] as usize;
                if seen.insert(id) {
                    out.push(id);
                }
            }
        }
        Ok(out)
    }

    /// Exact port of `prompt.py:option_codes`.
    pub fn option_codes(labels: &[String]) -> Vec<String> {
        let labs: Vec<String> = labels.iter().map(|s| s.trim().to_string()).collect();
        if !labs.is_empty()
            && labs
                .iter()
                .all(|k| k.chars().count() == 1 && k.chars().all(char::is_alphabetic))
        {
            return labs;
        }
        if labs.len() <= 26 {
            return (0..labs.len())
                .map(|i| ((b'A' + i as u8) as char).to_string())
                .collect();
        }
        (0..labs.len()).map(|i| format!("{i:02}")).collect()
    }

    /// Exact port of `prompt.py:aliases`.
    pub fn aliases(&self, labels: &[String]) -> Result<Vec<(String, usize)>> {
        let codes = Self::option_codes(labels);
        let mut used: HashSet<usize> = HashSet::new();
        let mut out: Vec<(String, usize)> = Vec::with_capacity(codes.len());

        let mut try_take = |raw: &str| -> Result<bool> {
            let ids = self.encode_no_special(raw)?;
            if ids.len() != 1 {
                return Ok(false);
            }
            let id = ids[0] as usize;
            if used.contains(&id) {
                return Ok(false);
            }
            used.insert(id);
            out.push((raw.to_string(), id));
            Ok(true)
        };

        let mut fallback_pool: Option<Vec<String>> = None;
        for code in &codes {
            if try_take(code)? {
                continue;
            }
            let pool = fallback_pool.get_or_insert_with(build_fallback_pool);
            let mut found = false;
            for cand in pool.iter() {
                if try_take(cand)? {
                    found = true;
                    break;
                }
            }
            if !found {
                bail!("no single-token alias left for {} options", codes.len());
            }
        }
        Ok(out)
    }

    /// Exact port of `prompt.py:readout_ids`.
    pub fn readout_ids(&self, q: &QuestionSpec) -> Result<Vec<Vec<usize>>> {
        match q {
            QuestionSpec::Noul { .. } => {
                let yes = self.single_token_ids(&YES_FORMS)?;
                let no = self.single_token_ids(&NO_FORMS)?;
                if yes.is_empty() || no.is_empty() {
                    bail!("tokenizer has no single-token yes/no");
                }
                Ok(vec![yes, no])
            }
            QuestionSpec::Score { criteria, .. } => {
                let mut groups = Vec::with_capacity(criteria.len());
                for i in 0..criteria.len() {
                    let s = i.to_string();
                    let g = self.single_token_ids(&[s.as_str()])?;
                    if g.is_empty() {
                        bail!("score with {} levels needs single-token digits", criteria.len());
                    }
                    groups.push(g);
                }
                Ok(groups)
            }
            QuestionSpec::Choice { criteria, .. } => {
                let labels: Vec<String> = criteria.keys().cloned().collect();
                let aliased = self.aliases(&labels)?;
                if aliased.is_empty() {
                    bail!("choice with no options");
                }
                let mut groups = Vec::with_capacity(aliased.len());
                for (code, tid) in aliased {
                    let spaced = format!(" {code}");
                    let extra = self.single_token_ids(&[spaced.as_str()])?;
                    let mut g = vec![tid];
                    for id in extra {
                        if id != tid {
                            g.push(id);
                        }
                    }
                    groups.push(g);
                }
                Ok(groups)
            }
        }
    }

    pub fn prefix_text(&self, state: &Option<Value>) -> Result<String> {
        let body = match state {
            None | Some(Value::Null) => String::new(),
            Some(v) => format!("{}\nQUESTION:\n", state_block(v)?),
        };
        Ok(format!("{}{IM_START}user\n{body}", self.bos))
    }

    pub fn suffix_text(&self, q: &QuestionSpec) -> Result<String> {
        let body = self.question_block(q)?;
        Ok(format!("{body}{IM_END}\n{IM_START}assistant\n"))
    }

    pub fn question_block(&self, q: &QuestionSpec) -> Result<String> {
        match q {
            QuestionSpec::Choice {
                instructions,
                criteria,
            } => {
                let labels: Vec<String> = criteria.keys().cloned().collect();
                let codes = self.aliases(&labels)?;
                let mut lines = Vec::with_capacity(labels.len());
                for (i, lab) in labels.iter().enumerate() {
                    let desc = criteria.get(lab).and_then(|o| o.as_deref());
                    let text = match desc {
                        Some(d) if !d.is_empty() => d.to_string(),
                        _ => lab.replace('_', " "),
                    };
                    lines.push(format!("{} {}", codes[i].0, text));
                }
                Ok(format!(
                    "{instructions}\n\nOptions:\n{}\n\nReply with the option code only.",
                    lines.join("\n")
                ))
            }
            QuestionSpec::Noul {
                instructions,
                criteria,
            } => {
                let extra = match criteria {
                    Some(c) => {
                        let t = c.true_desc.as_deref().unwrap_or("None");
                        let f = c.false_desc.as_deref().unwrap_or("None");
                        format!("\nYes: {t}\nNo: {f}")
                    }
                    None => String::new(),
                };
                Ok(format!("{instructions}{extra}\n\nReply with yes or no only."))
            }
            QuestionSpec::Score {
                instructions,
                criteria,
            } => {
                let legend: Vec<String> = criteria
                    .iter()
                    .enumerate()
                    .map(|(i, name)| format!("{i} {name}"))
                    .collect();
                Ok(format!(
                    "{instructions}\n\n{}\n\nReply with a single digit 0-{} only.",
                    legend.join("\n"),
                    criteria.len() - 1
                ))
            }
        }
    }
}

fn build_fallback_pool() -> Vec<String> {
    let mut pool = Vec::with_capacity(26 + 100 + 26 + 200 + 676);
    for c in b'A'..=b'Z' {
        pool.push((c as char).to_string());
    }
    for i in 0..100 {
        pool.push(format!("{i:02}"));
    }
    for c in b'a'..=b'z' {
        pool.push((c as char).to_string());
    }
    for i in 0..200 {
        pool.push(format!("#{i}"));
    }
    for a in b'A'..=b'Z' {
        for b in b'A'..=b'Z' {
            pool.push(format!("{}{}", a as char, b as char));
        }
    }
    pool
}

/// Exact port of `prompt.py:state_block` with `style = "json_only"`.
pub fn state_block(state: &Value) -> Result<String> {
    if let Some(s) = state.as_str() {
        return Ok(format!("{s}\n\n"));
    }
    let pretty = serde_json::to_string_pretty(state).context("serialize state JSON")?;
    Ok(format!("{pretty}\n\n"))
}

/// Compute calibrated option probabilities from full-vocabulary FP32 logits
/// using max-pooling over each option's token alias group followed by softmax.
pub fn readout_probs(logits: &[f32], groups: &[Vec<usize>]) -> Vec<f64> {
    let scores: Vec<f64> = groups
        .iter()
        .map(|g| {
            g.iter()
                .map(|&tid| f64::from(logits[tid]))
                .fold(f64::NEG_INFINITY, f64::max)
        })
        .collect();
    let max_s = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = scores.iter().map(|&s| (s - max_s).exp()).collect();
    let sum: f64 = exps.iter().sum();
    exps.into_iter().map(|e| e / sum).collect()
}

/// Exact port of `api.py:answer`.
pub fn format_answer(q: &QuestionSpec, probs: &[f64]) -> Value {
    match q {
        QuestionSpec::Noul { .. } => json!({
            "type": "noul",
            "noul": probs[0],
        }),
        QuestionSpec::Choice { criteria, .. } => {
            let names: Vec<&String> = criteria.keys().collect();
            let best = argmax_first(probs);
            let mut prob_map = Map::new();
            for (name, &p) in names.iter().zip(probs.iter()) {
                prob_map.insert((*name).clone(), json!(p));
            }
            json!({
                "type": "choice",
                "choice": names[best],
                "confidence": probs[best],
                "probabilities": Value::Object(prob_map),
            })
        }
        QuestionSpec::Score { criteria, .. } => {
            let best = argmax_first(probs);
            let expected: f64 = probs
                .iter()
                .enumerate()
                .map(|(i, &p)| (i as f64) * p)
                .sum();
            let mut prob_map = Map::new();
            let mut legend_map = Map::new();
            for (i, (&p, text)) in probs.iter().zip(criteria.iter()).enumerate() {
                prob_map.insert(i.to_string(), json!(p));
                legend_map.insert(i.to_string(), json!(text));
            }
            json!({
                "type": "score",
                "score": expected,
                "confidence": probs[best],
                "probabilities": Value::Object(prob_map),
                "legend": Value::Object(legend_map),
            })
        }
    }
}

fn argmax_first(xs: &[f64]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = f64::NEG_INFINITY;
    for (i, &v) in xs.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}

/// Prepared tokenized tree for one decision request (shared trunk + N question branches).
#[derive(Debug, Clone)]
pub struct PreparedDecision {
    pub question_names: Vec<String>,
    pub questions: Vec<QuestionSpec>,
    pub trunk_ids: Vec<i32>,
    pub branch_ids: Vec<Vec<i32>>,
    pub readout_groups: Vec<Vec<Vec<usize>>>,
    pub input_tokens: usize,
}

impl PreparedDecision {
    pub fn prepare(
        tok: &D1Tokenizer,
        state: &Option<Value>,
        questions: &IndexMap<String, QuestionSpec>,
    ) -> Result<Self> {
        if questions.is_empty() {
            bail!("questions must be a non-empty object");
        }
        for (name, q) in questions {
            q.validate(name)?;
        }

        let pref = tok.prefix_text(state)?;
        let trunk_ids = tok.encode_no_special(&pref)?;

        let mut question_names = Vec::with_capacity(questions.len());
        let mut q_specs = Vec::with_capacity(questions.len());
        let mut branch_ids = Vec::with_capacity(questions.len());
        let mut readout_groups = Vec::with_capacity(questions.len());
        let mut total_branch_tokens = 0usize;

        for (name, q) in questions {
            let suff = tok.suffix_text(q)?;
            let ids = tok.encode_no_special(&suff)?;
            if ids.is_empty() {
                bail!("question '{name}' tokenized to 0 tokens");
            }
            let max_single_len = trunk_ids.len() + ids.len();
            if max_single_len > MAX_CONTEXT_TOKENS {
                bail!(
                    "context_length_exceeded: question '{name}' requires {max_single_len} tokens (max {MAX_CONTEXT_TOKENS})"
                );
            }
            total_branch_tokens += ids.len();
            let groups = tok.readout_ids(q)?;
            question_names.push(name.clone());
            q_specs.push(q.clone());
            branch_ids.push(ids);
            readout_groups.push(groups);
        }

        let input_tokens = trunk_ids.len() + total_branch_tokens;
        if input_tokens > MAX_CONTEXT_TOKENS {
            bail!(
                "context_length_exceeded: packed request requires {input_tokens} tokens (max {MAX_CONTEXT_TOKENS})"
            );
        }

        Ok(Self {
            question_names,
            questions: q_specs,
            trunk_ids,
            branch_ids,
            readout_groups,
            input_tokens,
        })
    }
}

/// Tree metadata arrays passed to `SM120a` `ShortConv` and Attention kernels.
#[derive(Debug, Clone)]
pub struct TreeSchedule {
    pub trunk_len: usize,
    pub total_tokens: usize,
    pub token_ids: Vec<i32>,
    pub positions: Vec<i32>,
    pub prev1: Vec<i32>,
    pub prev2: Vec<i32>,
    pub branch_start: Vec<i32>,
    pub leaf_indices: Vec<i32>,
}

impl TreeSchedule {
    pub fn from_trunk_and_branches(trunk: &[i32], branches: &[Vec<i32>]) -> Self {
        let p = trunk.len();
        let total: usize = p + branches.iter().map(std::vec::Vec::len).sum::<usize>();
        let mut token_ids = Vec::with_capacity(total);
        let mut positions = Vec::with_capacity(total);
        let mut prev1 = Vec::with_capacity(total);
        let mut prev2 = Vec::with_capacity(total);
        let mut branch_start = Vec::with_capacity(total);
        let mut leaf_indices = Vec::with_capacity(branches.len());

        // Trunk tokens [0..p)
        for (i, &tid) in trunk.iter().enumerate() {
            token_ids.push(tid);
            positions.push(i as i32);
            prev1.push(if i >= 1 { (i - 1) as i32 } else { -1 });
            prev2.push(if i >= 2 { (i - 2) as i32 } else { -1 });
            branch_start.push(0);
        }

        // Branch tokens
        let mut cursor = p;
        for b in branches {
            let bs = cursor;
            for (off, &tid) in b.iter().enumerate() {
                let t = bs + off;
                token_ids.push(tid);
                positions.push((p + off) as i32);
                let p1 = if off >= 1 {
                    (t - 1) as i32
                } else if p >= 1 {
                    (p - 1) as i32
                } else {
                    -1
                };
                let p2 = if off >= 2 {
                    (t - 2) as i32
                } else if off == 1 {
                    if p >= 1 { (p - 1) as i32 } else { -1 }
                } else if p >= 2 {
                    (p - 2) as i32
                } else {
                    -1
                };
                prev1.push(p1);
                prev2.push(p2);
                branch_start.push(bs as i32);
                cursor += 1;
            }
            leaf_indices.push((cursor - 1) as i32);
        }

        Self {
            trunk_len: p,
            total_tokens: total,
            token_ids,
            positions,
            prev1,
            prev2,
            branch_start,
            leaf_indices,
        }
    }

    /// Pack multiple independent single-question rows with zero padding
    /// (sharing any common prefix tokens as the trunk).
    pub fn from_packed_rows(rows: &[Vec<i32>]) -> Self {
        if rows.len() == 1 {
            return Self::from_trunk_and_branches(&[], rows);
        }
        let min_len = rows.iter().map(std::vec::Vec::len).min().unwrap_or(0);
        let mut shared = 0usize;
        while shared + 1 < min_len {
            let first = rows[0][shared];
            if rows.iter().all(|r| r[shared] == first) {
                shared += 1;
            } else {
                break;
            }
        }
        let trunk = &rows[0][..shared];
        let branches: Vec<Vec<i32>> = rows.iter().map(|r| r[shared..].to_vec()).collect();
        Self::from_trunk_and_branches(trunk, &branches)
    }
}

/// Keep a tiny helper for deterministic mock probabilities in CPU unit tests.
pub fn uniform_probs(n: usize) -> Vec<f64> {
    let p = 1.0 / (n.max(1) as f64);
    vec![p; n]
}

#[expect(dead_code)]
pub fn _unused_map_guard(_: &HashMap<String, Value>) {}
