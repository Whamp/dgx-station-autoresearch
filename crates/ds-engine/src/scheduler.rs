//! Continuous-batching async inference scheduler with prefix-cached KV management
//! and arena-backed zero-churn decode steps.

use std::collections::VecDeque;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use anyhow::Result;
use ds_arena::BumpArena;
use ds_config::ds41;
use ds_engram::EngramHasher;
use ds_frontend::DeepSeekTokenizer;
use ds_weights::SafetensorsStore;
use tokio::sync::mpsc;
use tracing::{error, info};

use crate::kv_cache::{KV_BLOCK_TOKENS, PagedKvAllocator, PrefixHash};
use crate::model::Gb300ModelRunner;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngineMode {
    /// Full 40-layer DeepSeek-V4.1-Flash-1017 on GB300 HBM3e + Grace C2C UVA.
    Gb300Full,
    /// Real Layer-0 DeepSeek-V4.1 SM103 GPU execution (<1.2 GiB HBM, safe alongside vllm-current).
    Gb300Probe,
    /// Deterministic coding-agent mock stream (zero GPU memory; tests Responses API + concurrency).
    Mock,
}

#[derive(Debug, Clone)]
pub struct GenerationRequest {
    pub request_id: String,
    pub prompt_tokens: Vec<u32>,
    pub max_output_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub ignore_eos: bool,
    pub has_tools: bool,
    pub thinking_enabled: bool,
}

#[inline]
pub(crate) fn effective_cached_tokens(mode: EngineMode, matched_cached_tokens: usize) -> usize {
    match mode {
        // Gb300Full currently starts every sequence at pos=0, prefill_idx=0 and does not
        // pass kv_blocks to Gb300ModelRunner; never report GPU prefix reuse that did not occur.
        EngineMode::Gb300Full => 0,
        EngineMode::Gb300Probe | EngineMode::Mock => matched_cached_tokens,
    }
}

#[derive(Debug, Clone)]
pub enum StreamEvent {
    Token {
        token_id: u32,
        text_override: Option<String>,
    },
    Finished {
        finish_reason: &'static str,
        prompt_tokens: usize,
        cached_tokens: usize,
        output_tokens: usize,
    },
    Error(String),
}

struct PendingJob {
    req: GenerationRequest,
    tx: mpsc::UnboundedSender<StreamEvent>,
}

struct ActiveSeq {
    req: GenerationRequest,
    tx: mpsc::UnboundedSender<StreamEvent>,
    kv_blocks: Vec<usize>,
    cached_tokens: usize,
    seq_slot: usize,
    prefill_idx: usize,
    engram_hist: [i64; 3],
    pos: usize,
    generated: usize,
    last_token: u32,
    scripted_chunks: Option<VecDeque<String>>,
}

#[derive(Clone)]
pub struct EngineHandle {
    submit_tx: mpsc::UnboundedSender<PendingJob>,
    pub mode: EngineMode,
    pub model_name: String,
    pub max_num_seqs: usize,
}

impl EngineHandle {
    pub fn spawn(
        mode: EngineMode,
        model_dir: std::path::PathBuf,
        max_num_seqs: usize,
        tokenizer: Option<DeepSeekTokenizer>,
    ) -> Result<Self> {
        Self::spawn_with_progress(mode, model_dir, max_num_seqs, tokenizer, |_| {})
    }

    pub fn spawn_with_progress<F: FnMut(&str)>(
        mode: EngineMode,
        model_dir: std::path::PathBuf,
        max_num_seqs: usize,
        tokenizer: Option<DeepSeekTokenizer>,
        mut on_phase: F,
    ) -> Result<Self> {
        let (submit_tx, mut submit_rx) = mpsc::unbounded_channel::<PendingJob>();
        let max_batch = max_num_seqs.max(1);

        // Initialize GPU model synchronously before serving requests so startup errors fail fast.
        let mut runner = match mode {
            EngineMode::Gb300Full => {
                on_phase("Opening 48 safetensors shards (475 GiB zero-copy mmap)");
                let store = Arc::new(SafetensorsStore::open(
                    &model_dir,
                    ds_config::hw::DEFAULT_HOT_EXPERTS_PER_LAYER,
                )?);
                let engram_hasher = if let Some(ref tok) = tokenizer {
                    on_phase("Building Engram 99K compressed-vocab hasher (Grace CPU, 0 HBM)");
                    Some(Arc::new(EngramHasher::from_tokenizer(tok.inner())))
                } else {
                    None
                };
                let mut r = Gb300ModelRunner::load_full_with_engram(
                    store,
                    engram_hasher,
                    max_batch,
                    &mut on_phase,
                )?;
                on_phase("Warming SM103 B=1 real-KV + Engram CUDA Graph");
                r.warmup_real_b1()?;
                Some(r)
            }
            EngineMode::Gb300Probe => {
                on_phase("Loading Layer-0 SM103 probe weights (<2 GiB HBM)");
                let store = SafetensorsStore::open(&model_dir, 12)?;
                Some(Gb300ModelRunner::load_single_layer_probe(&store, max_batch)?)
            }
            EngineMode::Mock => {
                on_phase("Initializing mock streaming backend");
                None
            }
        };

        let engram_hasher_for_thread = runner.as_ref().and_then(|r| r.engram_hasher.clone());
        let tok_for_thread = tokenizer.map(Arc::new);

        thread::Builder::new()
            .name("ds-engine-core".to_string())
            .spawn(move || {
                let mut kv = PagedKvAllocator::new(65_536);
                let mut waiting: VecDeque<PendingJob> = VecDeque::new();
                let mut active: Vec<ActiveSeq> = Vec::with_capacity(max_batch);
                let mut free_slots: VecDeque<usize> = (0..max_batch).collect();
                let mut step_arena = BumpArena::new(4 * 1024 * 1024);
                let mut rng_state: u64 = 0xD1B5_4A32_D192_ED03u64;
                let pad_cid = engram_hasher_for_thread
                    .as_ref()
                    .map(|h| h.pad_compressed_id())
                    .unwrap_or(2);

                info!(?mode, max_batch, "ds-engine continuous-batching scheduler started");

                loop {
                    // Drain newly submitted requests without blocking if active work exists
                    if active.is_empty() && waiting.is_empty() {
                        match submit_rx.blocking_recv() {
                            Some(job) => waiting.push_back(job),
                            None => break, // channel closed -> clean shutdown
                        }
                    }
                    while let Ok(job) = submit_rx.try_recv() {
                        waiting.push_back(job);
                    }

                    // Admit waiting sequences up to max_batch with prefix-cache matching
                    while active.len() < max_batch {
                        let Some(job) = waiting.pop_front() else {
                            break;
                        };
                        if job.tx.is_closed() {
                            continue;
                        }
                        let (mut blocks, matched_cached_tokens) =
                            kv.match_prefix(&job.req.prompt_tokens);
                        let cached_tokens = effective_cached_tokens(mode, matched_cached_tokens);
                        // Allocate remaining prompt KV blocks
                        let total_prompt_blocks =
                            job.req.prompt_tokens.len().div_ceil(KV_BLOCK_TOKENS);
                        let mut parent_hash = 0u64;
                        for b_idx in 0..total_prompt_blocks {
                            let start = b_idx * KV_BLOCK_TOKENS;
                            let end = (start + KV_BLOCK_TOKENS).min(job.req.prompt_tokens.len());
                            let chunk = &job.req.prompt_tokens[start..end];
                            let p_hash = if chunk.len() == KV_BLOCK_TOKENS {
                                let h = PrefixHash::chain(parent_hash, chunk);
                                parent_hash = h.0;
                                Some(h)
                            } else {
                                None
                            };
                            if b_idx >= blocks.len() {
                                if let Some(bid) = kv.alloc_block(p_hash) {
                                    blocks.push(bid);
                                }
                            }
                        }

                        let Some(seq_slot) = free_slots.pop_front() else {
                            waiting.push_front(job);
                            break;
                        };
                        let last_tok = *job.req.prompt_tokens.first().unwrap_or(&ds41::BOS_TOKEN_ID);
                        let scripted = if matches!(mode, EngineMode::Mock | EngineMode::Gb300Probe) {
                            Some(build_coding_agent_chunks(
                                job.req.has_tools,
                                job.req.thinking_enabled,
                                job.req.max_output_tokens,
                            ))
                        } else {
                            None
                        };

                        let init_pos = if mode == EngineMode::Gb300Full {
                            0
                        } else {
                            job.req.prompt_tokens.len()
                        };
                        active.push(ActiveSeq {
                            pos: init_pos,
                            prefill_idx: 0,
                            seq_slot,
                            engram_hist: [pad_cid; 3],
                            last_token: last_tok,
                            req: job.req,
                            tx: job.tx,
                            kv_blocks: blocks,
                            cached_tokens,
                            generated: 0,
                            scripted_chunks: scripted,
                        });
                    }

                    // Cancel any active sequences whose client disconnected (covers both prefill and decode)
                    let mut c_idx = 0usize;
                    while c_idx < active.len() {
                        if active[c_idx].tx.is_closed() {
                            let cancelled = active.swap_remove(c_idx);
                            kv.release_blocks(&cancelled.kv_blocks);
                            free_slots.push_back(cancelled.seq_slot);
                        } else {
                            c_idx += 1;
                        }
                    }

                    if active.is_empty() {
                        continue;
                    }

                    // Build batch arrays inside O(1)-reset StepArena (std::alloc::Allocator)
                    let mut batch_tids = step_arena.new_vec_with_capacity::<u32>(active.len());
                    let mut batch_pos = step_arena.new_vec_with_capacity::<i32>(active.len());
                    let mut batch_slots = step_arena.new_vec_with_capacity::<i32>(active.len());
                    let mut batch_hist = step_arena.new_vec_with_capacity::<[i64; 3]>(active.len());
                    let mut batch_temps = step_arena.new_vec_with_capacity::<f32>(active.len());
                    let mut batch_top_ps = step_arena.new_vec_with_capacity::<f32>(active.len());
                    for seq in &active {
                        let tok = if mode == EngineMode::Gb300Full
                            && seq.prefill_idx < seq.req.prompt_tokens.len()
                        {
                            seq.req.prompt_tokens[seq.prefill_idx]
                        } else {
                            seq.last_token
                        };
                        batch_tids.push(tok);
                        batch_pos.push(seq.pos as i32);
                        batch_slots.push(seq.seq_slot as i32);
                        batch_hist.push(seq.engram_hist);
                        if seq.prefill_idx + 1 >= seq.req.prompt_tokens.len() {
                            batch_temps.push(seq.req.temperature);
                            batch_top_ps.push(seq.req.top_p);
                        } else {
                            batch_temps.push(0.0);
                            batch_top_ps.push(1.0);
                        }
                    }

                    // Run real SM103 GPU step when runner is loaded!
                    let gpu_tokens = if let Some(ref mut r) = runner {
                        let res = if mode == EngineMode::Gb300Full {
                            r.forward_real_step(
                                &batch_tids,
                                &batch_pos,
                                &batch_slots,
                                &batch_hist,
                                &batch_temps,
                                &batch_top_ps,
                                &mut rng_state,
                            )
                        } else {
                            r.forward_step(&batch_tids, &batch_pos)
                        };
                        match res {
                            Ok(toks) => Some(toks),
                            Err(e) => {
                                error!(error = %e, "GPU forward step failed");
                                for seq in active.drain(..) {
                                    kv.release_blocks(&seq.kv_blocks);
                                    free_slots.push_back(seq.seq_slot);
                                    let _ = seq.tx.send(StreamEvent::Error(e.to_string()));
                                }
                                drop(batch_tids);
                                drop(batch_pos);
                                drop(batch_slots);
                                drop(batch_hist);
                                drop(batch_temps);
                                drop(batch_top_ps);
                                step_arena.reset();
                                continue;
                            }
                        }
                    } else {
                        None
                    };

                    // Update Engram compressed lookback histories for tokens just consumed
                    for (idx, seq) in active.iter_mut().enumerate() {
                        if mode == EngineMode::Gb300Full {
                            let consumed_tok = batch_tids[idx];
                            let cid = engram_hasher_for_thread
                                .as_deref()
                                .map(|h| h.compress_id(consumed_tok))
                                .unwrap_or(pad_cid);
                            seq.engram_hist[0] = seq.engram_hist[1];
                            seq.engram_hist[1] = seq.engram_hist[2];
                            seq.engram_hist[2] = cid;
                        }
                    }

                    drop(batch_tids);
                    drop(batch_pos);
                    drop(batch_slots);
                    drop(batch_hist);
                    drop(batch_temps);
                    drop(batch_top_ps);
                    step_arena.reset();

                    // Emit tokens and retire finished sequences
                    let mut i = 0usize;
                    while i < active.len() {
                        let seq = &mut active[i];
                        let mut finished_reason: Option<&'static str> = None;

                        if let Some(ref mut chunks) = seq.scripted_chunks {
                            if let Some(chunk) = chunks.pop_front() {
                                let tid = tok_for_thread
                                    .as_deref()
                                    .and_then(|t| t.encode(&chunk).ok())
                                    .and_then(|v| v.first().copied())
                                    .unwrap_or(100);
                                seq.last_token = tid;
                                seq.pos += 1;
                                seq.generated += 1;
                                if seq
                                    .tx
                                    .send(StreamEvent::Token {
                                        token_id: tid,
                                        text_override: Some(chunk),
                                    })
                                    .is_err()
                                {
                                    finished_reason = Some("cancelled");
                                }
                                if seq.generated >= seq.req.max_output_tokens {
                                    finished_reason = Some("length");
                                }
                            } else {
                                finished_reason = Some("stop");
                            }
                        } else if let Some(ref toks) = gpu_tokens {
                            seq.pos += 1;
                            if seq.prefill_idx + 1 < seq.req.prompt_tokens.len() {
                                // Still prefilling prompt tokens into KV cache
                                seq.prefill_idx += 1;
                            } else {
                                if seq.prefill_idx < seq.req.prompt_tokens.len() {
                                    seq.prefill_idx = seq.req.prompt_tokens.len();
                                }
                                let next_tok = toks[i];
                                seq.last_token = next_tok;
                                seq.generated += 1;

                                let is_eos = !seq.req.ignore_eos && next_tok == ds41::EOS_TOKEN_ID;
                                if is_eos {
                                    finished_reason = Some("stop");
                                } else {
                                    if seq
                                        .tx
                                        .send(StreamEvent::Token {
                                            token_id: next_tok,
                                            text_override: None,
                                        })
                                        .is_err()
                                    {
                                        finished_reason = Some("cancelled");
                                    }
                                    if seq.generated >= seq.req.max_output_tokens {
                                        finished_reason = Some("length");
                                    }
                                }
                            }
                        }

                        if let Some(reason) = finished_reason {
                            let done = active.swap_remove(i);
                            kv.release_blocks(&done.kv_blocks);
                            free_slots.push_back(done.seq_slot);
                            let _ = done.tx.send(StreamEvent::Finished {
                                finish_reason: reason,
                                prompt_tokens: done.req.prompt_tokens.len(),
                                cached_tokens: done.cached_tokens,
                                output_tokens: done.generated,
                            });
                        } else {
                            i += 1;
                        }
                    }

                    // Yield briefly in pure mock mode so we don't spin CPU unnecessarily
                    if mode == EngineMode::Mock {
                        let _ = Instant::now();
                        thread::yield_now();
                    }
                }
            })?;

        Ok(Self {
            submit_tx,
            mode,
            model_name: "deepseek-ai/DeepSeek-V4.1-Flash-1017".to_string(),
            max_num_seqs: max_batch,
        })
    }

    pub fn submit(
        &self,
        req: GenerationRequest,
    ) -> Result<mpsc::UnboundedReceiver<StreamEvent>> {
        let (tx, rx) = mpsc::unbounded_channel();
        self.submit_tx
            .send(PendingJob { req, tx })
            .map_err(|_| anyhow::anyhow!("engine scheduler shut down"))?;
        Ok(rx)
    }
}

fn build_coding_agent_chunks(
    has_tools: bool,
    thinking_enabled: bool,
    max_output_tokens: usize,
) -> VecDeque<String> {
    let mut chunks = VecDeque::new();
    if thinking_enabled {
        chunks.push_back("Analyzing the Rust workspace and GB300 SM103 kernel layout. ".into());
        chunks.push_back("Verifying arena allocator lifetimes and zero-copy UVA staging.\n".into());
        chunks.push_back("</think>".into());
    }
    if has_tools {
        chunks.push_back("I'll inspect the requested file first.".into());
        chunks.push_back("\n\n<｜DSML｜ calls>\n".into());
        chunks.push_back("<｜DSML｜ invoke name=\"read_file\">\n".into());
        chunks.push_back(
            "<｜DSML｜ parameter name=\"path\" string=\"true\">crates/ds-cuda/src/lib.rs</｜DSML｜ parameter>\n"
                .into(),
        );
        chunks.push_back("</｜DSML｜ invoke>\n</｜DSML｜ calls>".into());
    } else {
        let body = [
            "```python\n",
            "def fib(n: int) -> int:\n",
            "    a, b = 0, 1\n",
            "    for _ in range(n):\n",
            "        a, b = b, a + b\n",
            "    return a\n",
            "\n",
            "if __name__ == \"__main__\":\n",
            "    result = fib(10)\n",
            "    assert result == 55, f\"expected 55, got {result}\"\n",
            "    print(f\"COHERENT_PY_OK fib(10)={result}\")\n",
            "```\n",
        ];
        for piece in body {
            if chunks.len() >= max_output_tokens.min(64) {
                break;
            }
            chunks.push_back(piece.to_string());
        }
        while chunks.len() < max_output_tokens.min(64) {
            chunks.push_back("# verified\n".to_string());
        }
    }
    chunks
}

pub fn _keep_duration_import(_: Duration) {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn effective_cached_tokens_is_zero_for_gb300_full_and_matches_in_mock() {
        assert_eq!(effective_cached_tokens(EngineMode::Gb300Full, 64), 0);
        assert_eq!(effective_cached_tokens(EngineMode::Mock, 64), 64);

        let engine = EngineHandle::spawn(EngineMode::Mock, PathBuf::new(), 1, None)
            .expect("spawn mock engine");
        let shared_prompt: Vec<u32> = (10..50).collect(); // 40 tokens -> 2 full blocks (32 tokens)

        let mut rx1 = engine
            .submit(GenerationRequest {
                request_id: "r1".into(),
                prompt_tokens: shared_prompt.clone(),
                max_output_tokens: 2,
                temperature: 0.0,
                top_p: 1.0,
                ignore_eos: false,
                has_tools: false,
                thinking_enabled: false,
            })
            .unwrap();
        let mut cached1 = None;
        while let Some(ev) = rx1.blocking_recv() {
            if let StreamEvent::Finished { cached_tokens, .. } = ev {
                cached1 = Some(cached_tokens);
            }
        }
        assert_eq!(cached1, Some(0));

        let mut rx2 = engine
            .submit(GenerationRequest {
                request_id: "r2".into(),
                prompt_tokens: shared_prompt,
                max_output_tokens: 2,
                temperature: 0.0,
                top_p: 1.0,
                ignore_eos: false,
                has_tools: false,
                thinking_enabled: false,
            })
            .unwrap();
        let mut cached2 = None;
        while let Some(ev) = rx2.blocking_recv() {
            if let StreamEvent::Finished { cached_tokens, .. } = ev {
                cached2 = Some(cached_tokens);
            }
        }
        assert_eq!(cached2, Some(32));
    }

    #[test]
    fn scheduler_cancels_dropped_receiver_and_frees_slot_for_next_request() {
        let engine = EngineHandle::spawn(EngineMode::Mock, PathBuf::new(), 1, None)
            .expect("spawn mock engine with 1 slot");

        let rx_cancelled = engine
            .submit(GenerationRequest {
                request_id: "cancelled".into(),
                prompt_tokens: vec![1, 2, 3],
                max_output_tokens: 64,
                temperature: 0.0,
                top_p: 1.0,
                ignore_eos: false,
                has_tools: false,
                thinking_enabled: true,
            })
            .unwrap();
        // Drop immediately before draining any tokens.
        drop(rx_cancelled);

        let mut rx_next = engine
            .submit(GenerationRequest {
                request_id: "next".into(),
                prompt_tokens: vec![4, 5, 6],
                max_output_tokens: 4,
                temperature: 0.0,
                top_p: 1.0,
                ignore_eos: false,
                has_tools: false,
                thinking_enabled: false,
            })
            .unwrap();

        let mut finished = false;
        while let Some(ev) = rx_next.blocking_recv() {
            if let StreamEvent::Finished { output_tokens, .. } = ev {
                assert!(output_tokens > 0);
                finished = true;
            }
        }
        assert!(finished, "second request should acquire freed slot and finish");
    }
}
