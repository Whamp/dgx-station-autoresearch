//! Offline simulator for prompt and decoded-output lookup drafting on recorded agent traffic.
//!
//! Input: sessions exported by `evals/agent_coding/replay/lookup_sim_export.py`. For every
//! recorded assistant turn the simulator renders the request Pi sent with the engine's template,
//! tokenizes it with the checkpoint tokenizer, and cuts the turn's output tokens out of the next
//! rendered request. It then replays decoding token by token and applies the engine's lookup
//! rule (`ds_engine::prompt_lookup::continuation`) for each draft length.
//!
//! The recorded outputs were sampled at temperature 1.0. Under exact one-hot rejection sampling
//! the target accepts a drafted token with the target probability of that token, which is the
//! probability that an unconstrained sample equals it. So the length of the common prefix
//! between a draft and the recorded output estimates the accepted length. Each verify step
//! emits the accepted tokens plus one target sample.
//!
//! usage: `lookup_sim --sessions S.jsonl --summary OUT.json --detail DETAIL.jsonl`
//! (run from the repository root so the checkpoint link resolves).

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;

use anyhow::{Context, Result, ensure};
use clap::Parser;
use ds_arena::BumpArena;
use ds_config::ds41;
use ds_engine::prompt_lookup::{self, ANCHOR_TOKENS, LookupSource};
use ds_frontend::{
    DeepSeekTokenizer, ResponseInputItem, ResponsesInput, ResponsesRequest,
    render_deepseek_v41_prompt,
};
use serde::{Deserialize, Serialize};
use serde_json::json;

/// Draft lengths the simulator evaluates. Five is what the engine ships.
const DRAFT_LENGTHS: [usize; 4] = [5, 8, 12, 16];
const ARENA_BYTES: usize = 64 << 20;
const DSML_CALLS: &str = "<｜DSML｜ calls>";
const DSML_INVOKE: &str = "<｜DSML｜ invoke name=\"";

#[derive(Debug, Parser)]
#[command(about = "Replay recorded agent turns through the engine's lookup drafting rule")]
struct Args {
    /// Sessions exported by `lookup_sim_export.py`.
    #[arg(long)]
    sessions: PathBuf,
    /// Aggregate results as JSON.
    #[arg(long)]
    summary: PathBuf,
    /// One JSON line per turn with every lookup firing (for batch cost modeling).
    #[arg(long)]
    detail: PathBuf,
    /// Worker threads.
    #[arg(long, default_value_t = 12)]
    threads: usize,
}

#[derive(Debug, Deserialize)]
struct SessionRecord {
    run: String,
    task: String,
    request: ResponsesRequest,
    turn_starts: Vec<usize>,
    turn_ends: Vec<usize>,
}

/// One recorded assistant turn as the engine saw it.
#[derive(Debug)]
struct Turn {
    run: String,
    task: String,
    index: usize,
    prompt: Vec<u32>,
    output: Vec<u32>,
    regions: Vec<Region>,
}

/// What part of an assistant reply a token belongs to.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize)]
enum Region {
    Reasoning,
    Text,
    Tool(String),
}

impl Region {
    fn label(&self) -> String {
        match self {
            Self::Reasoning => "reasoning".into(),
            Self::Text => "text".into(),
            Self::Tool(name) => format!("tool:{name}"),
        }
    }
}

/// Counters for one draft length over a set of tokens.
#[derive(Debug, Default, Clone, Serialize)]
struct Tally {
    /// Output tokens (one plain decode step each).
    tokens: u64,
    /// Decode steps with lookup drafting.
    steps: u64,
    /// Steps where lookup proposed a draft.
    fires: u64,
    /// Drafted tokens the recorded output matched.
    accepted: u64,
    fires_decoded: u64,
    accepted_decoded: u64,
    fires_prompt: u64,
    accepted_prompt: u64,
    /// `accept_hist[a]`: fires whose first `a` tokens matched and token `a` did not.
    accept_hist: Vec<u64>,
}

impl Tally {
    fn add(&mut self, other: &Self) {
        self.tokens += other.tokens;
        self.steps += other.steps;
        self.fires += other.fires;
        self.accepted += other.accepted;
        self.fires_decoded += other.fires_decoded;
        self.accepted_decoded += other.accepted_decoded;
        self.fires_prompt += other.fires_prompt;
        self.accepted_prompt += other.accepted_prompt;
        if self.accept_hist.len() < other.accept_hist.len() {
            self.accept_hist.resize(other.accept_hist.len(), 0);
        }
        for (mine, theirs) in self.accept_hist.iter_mut().zip(&other.accept_hist) {
            *mine += theirs;
        }
    }
}

/// One lookup firing: output position, accepted draft tokens, and source.
#[derive(Debug, Clone, Copy, Serialize)]
struct Fire {
    at: u32,
    accepted: u8,
    prompt: bool,
}

#[derive(Debug, Default)]
struct TurnResult {
    by_region: BTreeMap<Region, Tally>,
    fires: Vec<Fire>,
}

fn render_tokens(
    tokenizer: &DeepSeekTokenizer,
    request: &ResponsesRequest,
    items: &[ResponseInputItem],
) -> Result<Vec<u32>> {
    let mut prefix = request.clone();
    prefix.input = ResponsesInput::Items(items.to_vec());
    let arena = BumpArena::new(ARENA_BYTES);
    let rendered = render_deepseek_v41_prompt(&prefix, &arena);
    tokenizer.encode_prompt(rendered.text.as_str(), &rendered.data)
}

/// Token index that holds byte `offset` of the decoded `output`.
fn token_at_byte(tokenizer: &DeepSeekTokenizer, output: &[u32], offset: usize) -> Result<usize> {
    let (mut lo, mut hi) = (0, output.len());
    while lo < hi {
        let mid = usize::midpoint(lo, hi);
        if tokenizer.decode_all(&output[..=mid], false)?.len() > offset {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    Ok(lo)
}

/// Label each output token as reasoning, visible text, or a tool call's DSML block.
fn label_regions(tokenizer: &DeepSeekTokenizer, output: &[u32]) -> Result<Vec<Region>> {
    let think_end = output
        .iter()
        .position(|&t| t == ds41::THINK_END_TOKEN_ID)
        .unwrap_or(0);
    let mut regions: Vec<Region> = (0..output.len())
        .map(|i| {
            if i <= think_end {
                Region::Reasoning
            } else {
                Region::Text
            }
        })
        .collect();
    let text = tokenizer.decode_all(output, false)?;
    let Some(calls) = text.find(DSML_CALLS) else {
        return Ok(regions);
    };
    let calls_token = token_at_byte(tokenizer, output, calls)?;
    let mut boundaries = vec![(calls_token, "dsml".to_string())];
    for (offset, _) in text[calls..].match_indices(DSML_INVOKE) {
        let name_start = calls + offset + DSML_INVOKE.len();
        let name_len = text[name_start..].find('"').unwrap_or(0);
        let name = text[name_start..name_start + name_len].to_string();
        boundaries.push((token_at_byte(tokenizer, output, calls + offset)?, name));
    }
    for (i, (start, name)) in boundaries.iter().enumerate() {
        let end = boundaries.get(i + 1).map_or(output.len(), |b| b.0);
        for region in regions.iter_mut().take(end).skip(*start) {
            *region = Region::Tool(name.clone());
        }
    }
    Ok(regions)
}

fn session_turns(tokenizer: &DeepSeekTokenizer, record: &SessionRecord) -> Result<Vec<Turn>> {
    let ResponsesInput::Items(items) = &record.request.input else {
        anyhow::bail!("{}/{}: input is not an item list", record.run, record.task);
    };
    let mut turns = Vec::new();
    for (index, (&start, &end)) in record.turn_starts.iter().zip(&record.turn_ends).enumerate() {
        let prompt = render_tokens(tokenizer, &record.request, &items[..start])?;
        let mut full = render_tokens(tokenizer, &record.request, &items[..end])?;
        ensure!(
            full.starts_with(&prompt),
            "{}/{} turn {index}: the prompt is not a token prefix of the next request",
            record.run,
            record.task
        );
        let after = full.split_off(prompt.len());
        let eos = after
            .iter()
            .position(|&t| t == ds41::EOS_TOKEN_ID)
            .context("assistant turn has no end-of-sentence token")?;
        let output = after[..=eos].to_vec();
        let regions = label_regions(tokenizer, &output)?;
        turns.push(Turn {
            run: record.run.clone(),
            task: record.task.clone(),
            index,
            prompt,
            output,
            regions,
        });
    }
    Ok(turns)
}

/// Replay one turn with `K`-token lookup drafts: every step emits the matched draft prefix
/// plus one target sample; steps without a draft emit one token.
fn simulate<const K: usize>(turn: &Turn) -> TurnResult {
    let out = &turn.output;
    let mut result = TurnResult::default();
    for region in &turn.regions {
        result.by_region.entry(region.clone()).or_default().tokens += 1;
    }
    let mut t = 0;
    while t < out.len() {
        let tally = result.by_region.entry(turn.regions[t].clone()).or_default();
        tally.steps += 1;
        let draft = (t >= ANCHOR_TOKENS)
            .then(|| {
                let recent: &[u32; ANCHOR_TOKENS] = out[t - ANCHOR_TOKENS..t].try_into().ok()?;
                prompt_lookup::continuation::<K>(&turn.prompt, &out[..t - 1], recent)
            })
            .flatten();
        let Some((draft, source)) = draft else {
            t += 1;
            continue;
        };
        let accepted = draft
            .iter()
            .zip(&out[t..])
            .take_while(|(d, o)| d == o)
            .count();
        // Drafts hold at most 16 tokens, so the count always fits.
        let accepted_u8 = u8::try_from(accepted).unwrap_or(u8::MAX);
        tally.fires += 1;
        tally.accepted += u64::from(accepted_u8);
        if tally.accept_hist.len() <= K {
            tally.accept_hist.resize(K + 1, 0);
        }
        tally.accept_hist[accepted] += 1;
        let from_prompt = source == LookupSource::Prompt;
        if from_prompt {
            tally.fires_prompt += 1;
            tally.accepted_prompt += u64::from(accepted_u8);
        } else {
            tally.fires_decoded += 1;
            tally.accepted_decoded += u64::from(accepted_u8);
        }
        result.fires.push(Fire {
            at: u32::try_from(t).unwrap_or(u32::MAX),
            accepted: accepted_u8,
            prompt: from_prompt,
        });
        t += (accepted + 1).min(out.len() - t);
    }
    result
}

fn simulate_k(turn: &Turn, k: usize) -> TurnResult {
    match k {
        5 => simulate::<5>(turn),
        8 => simulate::<8>(turn),
        12 => simulate::<12>(turn),
        16 => simulate::<16>(turn),
        _ => unreachable!("DRAFT_LENGTHS lists every supported length"),
    }
}

fn load_turns(args: &Args, tokenizer: &DeepSeekTokenizer) -> Result<Vec<Turn>> {
    let reader = BufReader::new(File::open(&args.sessions).context("open sessions")?);
    let records = reader
        .lines()
        .map(|line| Ok(serde_json::from_str::<SessionRecord>(&line?)?))
        .collect::<Result<Vec<_>>>()?;
    let chunks: Vec<&[SessionRecord]> = records
        .chunks(records.len().div_ceil(args.threads).max(1))
        .collect();
    let per_chunk = std::thread::scope(|scope| {
        let handles: Vec<_> = chunks
            .iter()
            .map(|chunk| {
                scope.spawn(move || {
                    chunk
                        .iter()
                        .map(|record| session_turns(tokenizer, record))
                        .collect::<Result<Vec<_>>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .map_err(|_| anyhow::anyhow!("render thread panicked"))?
            })
            .collect::<Result<Vec<_>>>()
    })?;
    Ok(per_chunk.into_iter().flatten().flatten().collect())
}

fn main() -> Result<()> {
    let args = Args::parse();
    let tokenizer = DeepSeekTokenizer::from_model_dir(ds_config::require_model_dir()?)?;
    let turns = load_turns(&args, &tokenizer)?;

    let mut detail = BufWriter::new(File::create(&args.detail).context("create detail file")?);
    let mut summary = serde_json::Map::new();
    let mut per_turn: Vec<BTreeMap<usize, Vec<Fire>>> = vec![BTreeMap::new(); turns.len()];
    for k in DRAFT_LENGTHS {
        let results: Vec<TurnResult> = std::thread::scope(|scope| {
            let handles: Vec<_> = turns
                .chunks(turns.len().div_ceil(args.threads).max(1))
                .map(|chunk| {
                    scope.spawn(move || chunk.iter().map(|t| simulate_k(t, k)).collect::<Vec<_>>())
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().unwrap_or_default())
                .collect()
        });
        ensure!(results.len() == turns.len(), "a simulation thread panicked");
        let mut overall = Tally::default();
        let mut by_region: BTreeMap<String, Tally> = BTreeMap::new();
        for (i, result) in results.into_iter().enumerate() {
            for (region, tally) in &result.by_region {
                overall.add(tally);
                by_region.entry(region.label()).or_default().add(tally);
            }
            per_turn[i].insert(k, result.fires);
        }
        summary.insert(
            k.to_string(),
            json!({"overall": overall, "by_region": by_region}),
        );
    }
    for (turn, fires) in turns.iter().zip(&per_turn) {
        let mut region_tokens: BTreeMap<String, usize> = BTreeMap::new();
        for region in &turn.regions {
            *region_tokens.entry(region.label()).or_default() += 1;
        }
        let fires: BTreeMap<String, Vec<[u32; 3]>> = fires
            .iter()
            .map(|(k, f)| {
                (
                    k.to_string(),
                    f.iter()
                        .map(|x| [x.at, u32::from(x.accepted), u32::from(x.prompt)])
                        .collect(),
                )
            })
            .collect();
        let line = json!({
            "run": turn.run, "task": turn.task, "turn": turn.index,
            "prompt_tokens": turn.prompt.len(), "output_tokens": turn.output.len(),
            "region_tokens": region_tokens, "fires": fires,
        });
        writeln!(detail, "{line}")?;
    }
    detail.flush()?;
    let report = json!({
        "sessions": args.sessions,
        "turns": turns.len(),
        "output_tokens": turns.iter().map(|t| t.output.len()).sum::<usize>(),
        "prompt_tail": prompt_lookup::PROMPT_TAIL,
        "decoded_tail": prompt_lookup::DECODED_TAIL,
        "anchor_tokens": ANCHOR_TOKENS,
        "by_draft_length": summary,
    });
    serde_json::to_writer_pretty(File::create(&args.summary)?, &report)?;
    let done = json!({"turns": turns.len(), "summary": args.summary});
    writeln!(std::io::stdout().lock(), "{done}")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn copy_turn(prompt: Vec<u32>, output: Vec<u32>) -> Turn {
        let regions = vec![Region::Tool("write".into()); output.len()];
        Turn {
            run: String::new(),
            task: String::new(),
            index: 0,
            prompt,
            output,
            regions,
        }
    }

    #[test]
    fn a_verbatim_copy_accepts_whole_drafts_and_stops_at_the_turn_end() {
        // The output copies the first 16 of 20 prompt tokens. Steps: eight plain steps build
        // the anchor; at position 8 the draft matches five tokens and the step emits six; at
        // position 14 the draft runs past the two remaining tokens, so the step emits two.
        let prompt: Vec<u32> = (1..=20).collect();
        let turn = copy_turn(prompt.clone(), prompt[..16].to_vec());
        let result = simulate::<5>(&turn);
        let tally = &result.by_region[&Region::Tool("write".into())];
        assert_eq!(
            (tally.tokens, tally.steps, tally.fires, tally.accepted),
            (16, 10, 2, 7)
        );
        assert_eq!((tally.fires_prompt, tally.fires_decoded), (2, 0));
        let fires: Vec<(u32, u8)> = result.fires.iter().map(|f| (f.at, f.accepted)).collect();
        assert_eq!(fires, vec![(8, 5), (14, 2)]);
    }

    #[test]
    fn a_rejected_draft_still_emits_one_target_token() {
        // Same prompt, but the output diverges right after the anchor.
        let prompt: Vec<u32> = (1..=20).collect();
        let mut output = prompt[..8].to_vec();
        output.extend([90, 91]);
        let result = simulate::<5>(&copy_turn(prompt, output));
        let tally = &result.by_region[&Region::Tool("write".into())];
        assert_eq!(
            (tally.tokens, tally.steps, tally.fires, tally.accepted),
            (10, 10, 1, 0)
        );
        assert_eq!(tally.accept_hist, vec![1, 0, 0, 0, 0, 0]);
    }
}
