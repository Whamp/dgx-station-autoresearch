//! Continuous-batching async inference scheduler with prefix-cached KV management
//! and arena-backed zero-churn decode steps.

use std::collections::VecDeque;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Result, ensure};
use ds_arena::BumpArena;
use ds_config::ds41;
use ds_engram::EngramHasher;
use ds_frontend::DeepSeekTokenizer;
use ds_weights::SafetensorsStore;
use tokio::sync::mpsc;
use tracing::{error, info};

use crate::kv_cache::{KV_BLOCK_TOKENS, PagedKvAllocator, PrefixHash};
use crate::model::{GB300_ACTUAL_MAX_CONTEXT_TOKENS, Gb300ModelRunner, MAX_RUNNER_TOKENS};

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

/// Native checkpoint context window (`config.json` `max_position_embeddings`),
/// reported separately from the temporary Stage 1 real-engine 8K buffer limit.
const NATIVE_CHECKPOINT_CONTEXT_TOKENS: usize = 1_048_576;

/// Returns the actual temporary per-request context bound (`prompt_tokens + max_output_tokens`)
/// enforced for `mode`, or `None` for `EngineMode::Mock` which allocates no GPU KV buffers.
#[inline]
pub fn actual_max_context_tokens(mode: EngineMode) -> Option<usize> {
    match mode {
        EngineMode::Gb300Full | EngineMode::Gb300Probe => Some(GB300_ACTUAL_MAX_CONTEXT_TOKENS),
        EngineMode::Mock => None,
    }
}

/// Overflow-safe admission check for `prompt_tokens + max_output_tokens` against the
/// actual temporary real-engine GPU capacity (`8_192` tokens). Preserves `Mock` mode
/// where no GPU KV buffers are allocated.
pub fn validate_admission_bounds(
    mode: EngineMode,
    prompt_tokens: usize,
    max_output_tokens: usize,
) -> std::result::Result<(), String> {
    let Some(max_ctx) = actual_max_context_tokens(mode) else {
        return Ok(());
    };
    match prompt_tokens.checked_add(max_output_tokens) {
        None => Err(format!(
            "context length overflow: prompt_tokens ({prompt_tokens}) + max_output_tokens ({max_output_tokens}) overflows usize; temporary real-engine limit is {max_ctx} tokens (native checkpoint context is {NATIVE_CHECKPOINT_CONTEXT_TOKENS}, not yet supported by current GB300 KV layout)"
        )),
        Some(total) if total > max_ctx => Err(format!(
            "context length exceeded: prompt_tokens ({prompt_tokens}) + max_output_tokens ({max_output_tokens}) = {total} exceeds temporary real-engine limit of {max_ctx} tokens (native checkpoint context is {NATIVE_CHECKPOINT_CONTEXT_TOKENS}, not yet supported by current GB300 KV layout)"
        )),
        Some(_) => Ok(()),
    }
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
    reserved_decode_blocks: usize,
    cached_tokens: usize,
    seq_slot: usize,
    prefill_idx: usize,
    engram_hist: [i64; 3],
    pos: usize,
    generated: usize,
    last_token: u32,
    scripted_chunks: Option<VecDeque<String>>,
}

struct EngineCore {
    submit_tx: Option<mpsc::UnboundedSender<PendingJob>>,
    join: Option<thread::JoinHandle<()>>,
}

impl Drop for EngineCore {
    fn drop(&mut self) {
        // Close the submission channel first so ds-engine-core exits its loop and drops
        // GPU/CUDA resources cleanly before process exit / libcudart atexit teardown.
        self.submit_tx.take();
        if let Some(handle) = self.join.take() {
            if handle.thread().id() != thread::current().id() {
                let _ = handle.join();
            }
        }
    }
}

#[derive(Clone)]
pub struct EngineHandle {
    core: Arc<EngineCore>,
    mode: EngineMode,
    pub model_name: String,
    pub max_num_seqs: usize,
}

impl EngineHandle {
    #[inline]
    pub fn mode(&self) -> EngineMode {
        self.mode
    }

    /// Spawns a zero-GPU mock worker whose immutable admission mode is `admission_mode`.
    /// Intended strictly for CPU-only HTTP/admission tests in downstream crates.
    #[doc(hidden)]
    pub fn spawn_mock_for_admission_test(
        admission_mode: EngineMode,
        max_num_seqs: usize,
    ) -> Result<Self> {
        let mut handle = Self::spawn(EngineMode::Mock, std::path::PathBuf::new(), max_num_seqs, None)?;
        handle.mode = admission_mode;
        Ok(handle)
    }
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
        if matches!(mode, EngineMode::Gb300Full | EngineMode::Gb300Probe) {
            ensure!(
                max_batch <= MAX_RUNNER_TOKENS,
                "real-engine max_num_seqs ({max_batch}) exceeds SM103 kernel bound ({MAX_RUNNER_TOKENS})"
            );
        }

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

        let join = thread::Builder::new()
            .name("ds-engine-core".to_string())
            .spawn(move || {
                let mut kv = PagedKvAllocator::new(65_536);
                let mut waiting: VecDeque<PendingJob> = VecDeque::new();
                let mut active: Vec<ActiveSeq> = Vec::with_capacity(max_batch);
                let mut free_slots: VecDeque<usize> = (0..max_batch).collect();
                let mut reserved_decode_blocks: usize = 0;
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

                    // Drop disconnected queued requests even while active batch is full
                    prune_cancelled_waiting(&mut waiting);

                    // Admit waiting sequences up to max_batch with prefix-cache matching
                    // and pool-exhaustion safety (reject impossible requests, defer transient OOM).
                    admit_waiting_sequences(
                        &mut waiting,
                        &mut active,
                        &mut kv,
                        &mut free_slots,
                        &mut reserved_decode_blocks,
                        max_batch,
                        mode,
                        pad_cid,
                    );

                    // Cancel any active sequences whose client disconnected (covers both prefill and decode)
                    prune_cancelled_active(
                        &mut active,
                        &mut kv,
                        &mut free_slots,
                        &mut reserved_decode_blocks,
                    );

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
                                    reserved_decode_blocks =
                                        reserved_decode_blocks.saturating_sub(seq.reserved_decode_blocks);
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

                    // Emit tokens and retire finished sequences in reverse index order so
                    // swap_remove never shifts an unprocessed sequence onto an earlier batch slot.
                    deliver_step_and_retire(
                        &mut active,
                        gpu_tokens.as_deref(),
                        tok_for_thread.as_deref(),
                        &mut kv,
                        &mut free_slots,
                        &mut reserved_decode_blocks,
                    );

                    // Yield briefly in pure mock mode so we don't spin CPU unnecessarily
                    if mode == EngineMode::Mock {
                        let _ = Instant::now();
                        thread::yield_now();
                    }
                }
            })?;

        Ok(Self {
            core: Arc::new(EngineCore {
                submit_tx: Some(submit_tx),
                join: Some(join),
            }),
            mode,
            model_name: "deepseek-ai/DeepSeek-V4.1-Flash-1017".to_string(),
            max_num_seqs: max_batch,
        })
    }

    pub fn validate_admission_bounds(
        &self,
        prompt_tokens: usize,
        max_output_tokens: usize,
    ) -> std::result::Result<(), String> {
        validate_admission_bounds(self.mode, prompt_tokens, max_output_tokens)
    }

    pub fn submit(
        &self,
        req: GenerationRequest,
    ) -> Result<mpsc::UnboundedReceiver<StreamEvent>> {
        if let Err(msg) =
            self.validate_admission_bounds(req.prompt_tokens.len(), req.max_output_tokens)
        {
            anyhow::bail!(msg);
        }
        let (tx, rx) = mpsc::unbounded_channel();
        self.core
            .submit_tx
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("engine scheduler shut down"))?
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

fn effective_output_budget(mode: EngineMode, req: &GenerationRequest) -> usize {
    match mode {
        EngineMode::Mock => {
            let scripted_len = build_coding_agent_chunks(
                req.has_tools,
                req.thinking_enabled,
                req.max_output_tokens,
            )
            .len();
            scripted_len.min(req.max_output_tokens)
        }
        EngineMode::Gb300Full | EngineMode::Gb300Probe => req.max_output_tokens,
    }
}

#[allow(clippy::too_many_arguments)]
fn admit_waiting_sequences(
    waiting: &mut VecDeque<PendingJob>,
    active: &mut Vec<ActiveSeq>,
    kv: &mut PagedKvAllocator,
    free_slots: &mut VecDeque<usize>,
    reserved_decode_blocks: &mut usize,
    max_batch: usize,
    mode: EngineMode,
    pad_cid: i64,
) {
    // Pass 1: Classify waiting jobs independently of slot/block availability so impossible
    // requests reject immediately and zero-output requests complete without scheduling a
    // decode row (preventing e.g. probe pos=8192 from failing a batch or HOL blocking).
    let mut ready = VecDeque::with_capacity(waiting.len());
    while let Some(job) = waiting.pop_front() {
        if job.tx.is_closed() {
            continue;
        }
        if let Err(msg) = validate_admission_bounds(
            mode,
            job.req.prompt_tokens.len(),
            job.req.max_output_tokens,
        ) {
            let _ = job.tx.send(StreamEvent::Error(msg));
            continue;
        }
        if job.req.max_output_tokens == 0 {
            let _ = job.tx.send(StreamEvent::Finished {
                finish_reason: "length",
                prompt_tokens: job.req.prompt_tokens.len(),
                cached_tokens: 0,
                output_tokens: 0,
            });
            continue;
        }
        let eff_out = effective_output_budget(mode, &job.req);
        let Some(total_tokens) = job.req.prompt_tokens.len().checked_add(eff_out) else {
            let _ = job.tx.send(StreamEvent::Error(format!(
                "context length overflow: prompt_tokens ({}) + max_output_tokens ({}) overflows usize",
                job.req.prompt_tokens.len(),
                eff_out
            )));
            continue;
        };
        let total_blocks = total_tokens.div_ceil(KV_BLOCK_TOKENS);
        if total_blocks > kv.num_blocks() {
            let _ = job.tx.send(StreamEvent::Error(format!(
                "KV cache capacity exceeded: request requires {total_blocks} blocks ({total_tokens} tokens) but pool has {} blocks ({} tokens)",
                kv.num_blocks(),
                kv.num_blocks().saturating_mul(KV_BLOCK_TOKENS)
            )));
            continue;
        }
        ready.push_back(job);
    }

    // Pass 2: Bounded admission pass over ready jobs; retain transiently deferred jobs
    // in FIFO order so smaller fitting requests behind a large deferred head can proceed.
    let mut deferred = VecDeque::new();
    while active.len() < max_batch {
        let Some(job) = ready.pop_front() else {
            break;
        };
        if job.tx.is_closed() {
            continue;
        }

        let eff_out = effective_output_budget(mode, &job.req);
        let total_tokens = job.req.prompt_tokens.len().saturating_add(eff_out);
        let total_prompt_blocks = job.req.prompt_tokens.len().div_ceil(KV_BLOCK_TOKENS);
        let total_blocks = total_tokens.div_ceil(KV_BLOCK_TOKENS);
        let decode_blocks_needed = total_blocks.saturating_sub(total_prompt_blocks);

        let (mut blocks, matched_cached_tokens) = kv.match_prefix(&job.req.prompt_tokens);
        let cached_tokens = effective_cached_tokens(mode, matched_cached_tokens);
        let prompt_new_blocks = total_prompt_blocks.saturating_sub(blocks.len());
        let total_new_blocks_needed = prompt_new_blocks.saturating_add(decode_blocks_needed);
        let available_free_blocks = kv.free_blocks().saturating_sub(*reserved_decode_blocks);

        if total_new_blocks_needed > available_free_blocks {
            kv.release_blocks(&blocks);
            if active.is_empty() {
                let _ = job.tx.send(StreamEvent::Error(format!(
                    "KV cache pool exhausted: request needs {total_new_blocks_needed} new blocks, only {available_free_blocks} available"
                )));
                continue;
            }
            deferred.push_back(job);
            continue;
        }

        // Allocate remaining prompt KV blocks; never silently drop alloc_block() == None.
        let mut parent_hash = 0u64;
        let mut alloc_failed = false;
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
                } else {
                    alloc_failed = true;
                    break;
                }
            }
        }
        if alloc_failed {
            kv.release_blocks(&blocks);
            if active.is_empty() {
                let _ = job
                    .tx
                    .send(StreamEvent::Error("KV cache pool exhausted during admission".to_string()));
                continue;
            }
            deferred.push_back(job);
            continue;
        }

        let Some(seq_slot) = free_slots.pop_front() else {
            kv.release_blocks(&blocks);
            deferred.push_back(job);
            break;
        };

        *reserved_decode_blocks += decode_blocks_needed;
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
            reserved_decode_blocks: decode_blocks_needed,
            cached_tokens,
            generated: 0,
            scripted_chunks: scripted,
        });
    }

    // Restore deferred jobs ahead of any unexamined ready jobs in FIFO order.
    while let Some(job) = ready.pop_front() {
        deferred.push_back(job);
    }
    *waiting = deferred;
}

fn prune_cancelled_waiting(waiting: &mut VecDeque<PendingJob>) {
    waiting.retain(|job| !job.tx.is_closed());
}

fn prune_cancelled_active(
    active: &mut Vec<ActiveSeq>,
    kv: &mut PagedKvAllocator,
    free_slots: &mut VecDeque<usize>,
    reserved_decode_blocks: &mut usize,
) {
    let mut i = 0usize;
    while i < active.len() {
        if active[i].tx.is_closed() {
            let cancelled = active.swap_remove(i);
            kv.release_blocks(&cancelled.kv_blocks);
            *reserved_decode_blocks =
                reserved_decode_blocks.saturating_sub(cancelled.reserved_decode_blocks);
            free_slots.push_back(cancelled.seq_slot);
        } else {
            i += 1;
        }
    }
}

fn deliver_step_and_retire(
    active: &mut Vec<ActiveSeq>,
    gpu_tokens: Option<&[u32]>,
    tokenizer: Option<&DeepSeekTokenizer>,
    kv: &mut PagedKvAllocator,
    free_slots: &mut VecDeque<usize>,
    reserved_decode_blocks: &mut usize,
) {
    for i in (0..active.len()).rev() {
        let seq = &mut active[i];
        let mut finished_reason: Option<&'static str> = None;
        let mut generated_token = false;

        if let Some(ref mut chunks) = seq.scripted_chunks {
            if let Some(chunk) = chunks.pop_front() {
                let tid = tokenizer
                    .and_then(|t| t.encode(&chunk).ok())
                    .and_then(|v| v.first().copied())
                    .unwrap_or(100);
                seq.last_token = tid;
                seq.pos += 1;
                seq.generated += 1;
                generated_token = true;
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
        } else if let Some(toks) = gpu_tokens {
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
                generated_token = true;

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

        // Decode-time KV block accounting: when a sequence will continue to a subsequent decode
        // step, ensure physical blocks cover `prompt_tokens.len() + generated`, drawing from
        // its admission reservation without silently dropping `alloc_block() == None`.
        let mut decode_oom = false;
        if generated_token && finished_reason.is_none() {
            let logical_tokens = seq.req.prompt_tokens.len().saturating_add(seq.generated);
            let needed_blocks = logical_tokens.div_ceil(KV_BLOCK_TOKENS);
            while seq.kv_blocks.len() < needed_blocks {
                if seq.reserved_decode_blocks > 0 {
                    seq.reserved_decode_blocks -= 1;
                    *reserved_decode_blocks = reserved_decode_blocks.saturating_sub(1);
                }
                if let Some(bid) = kv.alloc_block(None) {
                    seq.kv_blocks.push(bid);
                } else {
                    decode_oom = true;
                    break;
                }
            }
        }

        if decode_oom {
            let failed = active.swap_remove(i);
            kv.release_blocks(&failed.kv_blocks);
            *reserved_decode_blocks =
                reserved_decode_blocks.saturating_sub(failed.reserved_decode_blocks);
            free_slots.push_back(failed.seq_slot);
            let _ = failed
                .tx
                .send(StreamEvent::Error("KV cache pool exhausted during decode".to_string()));
        } else if let Some(reason) = finished_reason {
            let done = active.swap_remove(i);
            kv.release_blocks(&done.kv_blocks);
            *reserved_decode_blocks =
                reserved_decode_blocks.saturating_sub(done.reserved_decode_blocks);
            free_slots.push_back(done.seq_slot);
            let _ = done.tx.send(StreamEvent::Finished {
                finish_reason: reason,
                prompt_tokens: done.req.prompt_tokens.len(),
                cached_tokens: done.cached_tokens,
                output_tokens: done.generated,
            });
        }
    }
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
    fn scheduler_prunes_cancelled_waiting_and_active_reclaiming_slots_and_kv() {
        let mut kv = PagedKvAllocator::new(8);
        let mut free_slots: VecDeque<usize> = VecDeque::new(); // saturated (0 free slots)
        let mut waiting: VecDeque<PendingJob> = VecDeque::new();
        let mut reserved_decode_blocks = 1usize;

        // Active sequence currently in prefill (prefill_idx=0 of 4 prompt tokens) holding slot 0 and 2 KV blocks.
        let b0 = kv.alloc_block(None).unwrap();
        let b1 = kv.alloc_block(None).unwrap();
        assert_eq!(kv.free_blocks(), 6);
        let (active_tx, active_rx) = mpsc::unbounded_channel();
        let mut active = vec![ActiveSeq {
            req: GenerationRequest {
                request_id: "active-prefill".into(),
                prompt_tokens: vec![1, 2, 3, 4],
                max_output_tokens: 16,
                temperature: 0.0,
                top_p: 1.0,
                ignore_eos: false,
                has_tools: false,
                thinking_enabled: false,
            },
            tx: active_tx,
            kv_blocks: vec![b0, b1],
            reserved_decode_blocks: 1,
            cached_tokens: 0,
            seq_slot: 0,
            prefill_idx: 0,
            engram_hist: [2; 3],
            pos: 0,
            generated: 0,
            last_token: 1,
            scripted_chunks: None,
        }];

        // Queue two waiting requests while batch is saturated; drop the first waiting receiver.
        let (wait_drop_tx, wait_drop_rx) = mpsc::unbounded_channel();
        let (wait_live_tx, _wait_live_rx) = mpsc::unbounded_channel();
        waiting.push_back(PendingJob {
            req: GenerationRequest {
                request_id: "wait-dropped".into(),
                prompt_tokens: vec![10; 32],
                max_output_tokens: 8,
                temperature: 0.0,
                top_p: 1.0,
                ignore_eos: false,
                has_tools: false,
                thinking_enabled: false,
            },
            tx: wait_drop_tx,
        });
        waiting.push_back(PendingJob {
            req: GenerationRequest {
                request_id: "wait-live".into(),
                prompt_tokens: vec![20; 16],
                max_output_tokens: 8,
                temperature: 0.0,
                top_p: 1.0,
                ignore_eos: false,
                has_tools: false,
                thinking_enabled: false,
            },
            tx: wait_live_tx,
        });

        drop(wait_drop_rx);
        prune_cancelled_waiting(&mut waiting);
        assert_eq!(waiting.len(), 1);
        assert_eq!(waiting[0].req.request_id, "wait-live");

        // Now drop the active prefilling request and verify slot + KV blocks + reservations are reclaimed immediately.
        drop(active_rx);
        prune_cancelled_active(
            &mut active,
            &mut kv,
            &mut free_slots,
            &mut reserved_decode_blocks,
        );
        assert!(active.is_empty());
        assert_eq!(free_slots.into_iter().collect::<Vec<_>>(), vec![0]);
        assert_eq!(kv.free_blocks(), 8);
        assert_eq!(reserved_decode_blocks, 0);
    }

    #[test]
    fn deliver_step_and_retire_preserves_token_index_when_first_row_finishes() {
        let mut kv = PagedKvAllocator::new(8);
        let mut free_slots: VecDeque<usize> = VecDeque::new();
        let mut reserved_decode_blocks = 0usize;
        let (tx_a, mut rx_a) = mpsc::unbounded_channel();
        let (tx_b, mut rx_b) = mpsc::unbounded_channel();
        let ba = kv.alloc_block(None).unwrap();
        let bb = kv.alloc_block(None).unwrap();

        let mut active = vec![
            ActiveSeq {
                req: GenerationRequest {
                    request_id: "A".into(),
                    prompt_tokens: vec![10],
                    max_output_tokens: 1, // finishes on this step!
                    temperature: 0.0,
                    top_p: 1.0,
                    ignore_eos: false,
                    has_tools: false,
                    thinking_enabled: false,
                },
                tx: tx_a,
                kv_blocks: vec![ba],
                reserved_decode_blocks: 0,
                cached_tokens: 0,
                seq_slot: 0,
                prefill_idx: 0,
                engram_hist: [2; 3],
                pos: 0,
                generated: 0,
                last_token: 10,
                scripted_chunks: None,
            },
            ActiveSeq {
                req: GenerationRequest {
                    request_id: "B".into(),
                    prompt_tokens: vec![20],
                    max_output_tokens: 2, // continues after this step
                    temperature: 0.0,
                    top_p: 1.0,
                    ignore_eos: false,
                    has_tools: false,
                    thinking_enabled: false,
                },
                tx: tx_b,
                kv_blocks: vec![bb],
                reserved_decode_blocks: 0,
                cached_tokens: 0,
                seq_slot: 1,
                prefill_idx: 0,
                engram_hist: [2; 3],
                pos: 0,
                generated: 0,
                last_token: 20,
                scripted_chunks: None,
            },
        ];

        // Distinct sampled tokens: row 0 (A) -> 111, row 1 (B) -> 222.
        deliver_step_and_retire(
            &mut active,
            Some(&[111, 222]),
            None,
            &mut kv,
            &mut free_slots,
            &mut reserved_decode_blocks,
        );

        match rx_a.try_recv().unwrap() {
            StreamEvent::Token { token_id, .. } => assert_eq!(token_id, 111),
            other => panic!("expected token 111 for A, got {other:?}"),
        }
        assert!(matches!(rx_a.try_recv().unwrap(), StreamEvent::Finished { .. }));

        match rx_b.try_recv().unwrap() {
            StreamEvent::Token { token_id, .. } => {
                assert_eq!(token_id, 222, "B must receive its own token 222, not A's token 111")
            }
            other => panic!("expected token 222 for B, got {other:?}"),
        }
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].req.request_id, "B");
        assert_eq!(active[0].last_token, 222);
        assert_eq!(free_slots.into_iter().collect::<Vec<_>>(), vec![0]);
    }

    #[test]
    fn admission_bounds_enforce_8192_and_overflow_for_real_engines_and_preserve_mock() {
        for mode in [EngineMode::Gb300Full, EngineMode::Gb300Probe] {
            assert_eq!(actual_max_context_tokens(mode), Some(8_192));
            // Boundaries: 8191, 8192 allowed; 8193 rejected
            assert!(validate_admission_bounds(mode, 8_191, 0).is_ok());
            assert!(validate_admission_bounds(mode, 4_095, 4_096).is_ok());
            assert!(validate_admission_bounds(mode, 8_192, 0).is_ok());
            assert!(validate_admission_bounds(mode, 4_096, 4_096).is_ok());

            let err_8193 = validate_admission_bounds(mode, 8_193, 0).unwrap_err();
            assert!(err_8193.contains("8192"));
            assert!(err_8193.contains("1048576"));

            let err_gen = validate_admission_bounds(mode, 4_097, 4_096).unwrap_err();
            assert!(err_gen.contains("8193"));

            let err_ovf = validate_admission_bounds(mode, 16, usize::MAX).unwrap_err();
            assert!(err_ovf.contains("overflow"));
        }

        // Mock mode preserves unconstrained admission bounds (no GPU KV buffers).
        assert_eq!(actual_max_context_tokens(EngineMode::Mock), None);
        assert!(validate_admission_bounds(EngineMode::Mock, 10_000, 4_096).is_ok());
        assert!(validate_admission_bounds(EngineMode::Mock, 16, usize::MAX).is_ok());
    }

    #[test]
    fn allocator_exhaustion_defers_rejects_impossible_and_reclaims_decode_blocks() {
        // Pool with 4 blocks (64 tokens total), batch capacity 2.
        let mut kv = PagedKvAllocator::new(4);
        let mut free_slots: VecDeque<usize> = (0..2).collect();
        let mut waiting: VecDeque<PendingJob> = VecDeque::new();
        let mut active: Vec<ActiveSeq> = Vec::new();
        let mut reserved_decode_blocks = 0usize;

        let make_job = |id: &str, prompt_len: usize, max_out: usize| {
            let (tx, rx) = mpsc::unbounded_channel();
            (
                PendingJob {
                    req: GenerationRequest {
                        request_id: id.to_string(),
                        prompt_tokens: vec![7; prompt_len],
                        max_output_tokens: max_out,
                        temperature: 0.0,
                        top_p: 1.0,
                        ignore_eos: true,
                        has_tools: false,
                        thinking_enabled: false,
                    },
                    tx,
                },
                rx,
            )
        };

        // 1. Impossible request (needs 5 blocks > 4-block pool) must be rejected immediately
        // without deadlocking the queue.
        let (job_too_big, mut rx_too_big) = make_job("too-big", 65, 1);
        // 2. Request A: prompt=16 (1 block) + max_out=32 (2 decode blocks reserved) = 3 blocks total.
        let (job_a, mut rx_a) = make_job("A", 16, 32);
        // 3. Request B: prompt=16 (1 block) + max_out=16 (1 decode block reserved) = 2 blocks total.
        // Together A+B need 5 blocks > 4, so B must be deferred (not admitted with missing blocks!).
        let (job_b, mut rx_b) = make_job("B", 16, 16);

        waiting.push_back(job_too_big);
        waiting.push_back(job_a);
        waiting.push_back(job_b);

        admit_waiting_sequences(
            &mut waiting,
            &mut active,
            &mut kv,
            &mut free_slots,
            &mut reserved_decode_blocks,
            2,
            EngineMode::Gb300Full,
            2,
        );

        // too-big rejected immediately; A admitted (1 prompt block allocated, 2 reserved); B deferred.
        assert!(matches!(rx_too_big.try_recv().unwrap(), StreamEvent::Error(_)));
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].req.request_id, "A");
        assert_eq!(active[0].kv_blocks.len(), 1);
        assert_eq!(active[0].reserved_decode_blocks, 2);
        assert_eq!(reserved_decode_blocks, 2);
        assert_eq!(kv.free_blocks(), 3); // 1 allocated to A, 3 still free (2 reserved for A)
        assert_eq!(waiting.len(), 1);
        assert_eq!(waiting[0].req.request_id, "B");
        assert!(rx_b.try_recv().is_err(), "B must remain deferred, not errored");

        // Advance A through its 16-token prefill into decode step 1 (prompt_len=16 + generated=1 = 17 tokens -> 2 blocks).
        active[0].prefill_idx = 15;
        deliver_step_and_retire(
            &mut active,
            Some(&[42]),
            None,
            &mut kv,
            &mut free_slots,
            &mut reserved_decode_blocks,
        );
        assert!(matches!(rx_a.try_recv().unwrap(), StreamEvent::Token { token_id: 42, .. }));
        assert_eq!(active[0].kv_blocks.len(), 2, "decode step crossing block boundary allocates 2nd block");
        assert_eq!(active[0].reserved_decode_blocks, 1);
        assert_eq!(reserved_decode_blocks, 1);
        assert_eq!(kv.free_blocks(), 2);

        // Cancel A mid-decode: verify all allocated blocks, unused reservations, and slot reclaim,
        // allowing deferred B to be admitted cleanly.
        drop(rx_a);
        prune_cancelled_active(
            &mut active,
            &mut kv,
            &mut free_slots,
            &mut reserved_decode_blocks,
        );
        assert!(active.is_empty());
        assert_eq!(kv.free_blocks(), 4);
        assert_eq!(reserved_decode_blocks, 0);
        assert_eq!(free_slots.len(), 2);

        admit_waiting_sequences(
            &mut waiting,
            &mut active,
            &mut kv,
            &mut free_slots,
            &mut reserved_decode_blocks,
            2,
            EngineMode::Gb300Full,
            2,
        );
        assert!(waiting.is_empty());
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].req.request_id, "B");
        assert_eq!(active[0].kv_blocks.len(), 1);
        assert_eq!(active[0].reserved_decode_blocks, 1);
        assert_eq!(reserved_decode_blocks, 1);

        // Finish B early (EOS) and verify full reclaim.
        active[0].req.ignore_eos = false;
        active[0].prefill_idx = 15;
        deliver_step_and_retire(
            &mut active,
            Some(&[ds41::EOS_TOKEN_ID]),
            None,
            &mut kv,
            &mut free_slots,
            &mut reserved_decode_blocks,
        );
        assert!(matches!(rx_b.try_recv().unwrap(), StreamEvent::Finished { finish_reason: "stop", .. }));
        assert!(active.is_empty());
        assert_eq!(kv.free_blocks(), 4);
        assert_eq!(reserved_decode_blocks, 0);
        assert_eq!(free_slots.len(), 2);
    }

    #[test]
    fn decode_pool_exhaustion_emits_error_and_reclaims_instead_of_skipping_block() {
        // Pool with 1 block total; active seq holds that 1 block without decode reservation.
        let mut kv = PagedKvAllocator::new(1);
        let mut free_slots: VecDeque<usize> = VecDeque::new();
        let mut reserved_decode_blocks = 0usize;
        let b0 = kv.alloc_block(None).unwrap();
        assert_eq!(kv.free_blocks(), 0);

        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut active = vec![ActiveSeq {
            req: GenerationRequest {
                request_id: "oom-decode".into(),
                prompt_tokens: vec![5; 16],
                max_output_tokens: 4,
                temperature: 0.0,
                top_p: 1.0,
                ignore_eos: true,
                has_tools: false,
                thinking_enabled: false,
            },
            tx,
            kv_blocks: vec![b0],
            reserved_decode_blocks: 0,
            cached_tokens: 0,
            seq_slot: 0,
            prefill_idx: 15,
            engram_hist: [2; 3],
            pos: 15,
            generated: 0,
            last_token: 5,
            scripted_chunks: None,
        }];

        deliver_step_and_retire(
            &mut active,
            Some(&[99]),
            None,
            &mut kv,
            &mut free_slots,
            &mut reserved_decode_blocks,
        );

        assert!(matches!(rx.try_recv().unwrap(), StreamEvent::Token { token_id: 99, .. }));
        assert!(matches!(rx.try_recv().unwrap(), StreamEvent::Error(_)));
        assert!(active.is_empty());
        assert_eq!(kv.free_blocks(), 1);
        assert_eq!(free_slots.into_iter().collect::<Vec<_>>(), vec![0]);
    }

    #[test]
    fn zero_output_8192_probe_completes_without_scheduling_or_failing_live_peer() {
        let mut kv = PagedKvAllocator::new(600);
        let mut free_slots: VecDeque<usize> = (0..2).collect();
        let mut waiting: VecDeque<PendingJob> = VecDeque::new();
        let mut active: Vec<ActiveSeq> = Vec::new();
        let mut reserved_decode_blocks = 0usize;

        let (tx_zero, mut rx_zero) = mpsc::unbounded_channel();
        let (tx_peer, _rx_peer) = mpsc::unbounded_channel();
        waiting.push_back(PendingJob {
            req: GenerationRequest {
                request_id: "probe-8192-zero".into(),
                prompt_tokens: vec![3; 8_192],
                max_output_tokens: 0,
                temperature: 0.0,
                top_p: 1.0,
                ignore_eos: false,
                has_tools: false,
                thinking_enabled: false,
            },
            tx: tx_zero,
        });
        waiting.push_back(PendingJob {
            req: GenerationRequest {
                request_id: "live-peer".into(),
                prompt_tokens: vec![4; 32],
                max_output_tokens: 4,
                temperature: 0.0,
                top_p: 1.0,
                ignore_eos: false,
                has_tools: false,
                thinking_enabled: false,
            },
            tx: tx_peer,
        });

        admit_waiting_sequences(
            &mut waiting,
            &mut active,
            &mut kv,
            &mut free_slots,
            &mut reserved_decode_blocks,
            2,
            EngineMode::Gb300Probe,
            2,
        );

        assert!(matches!(
            rx_zero.try_recv().unwrap(),
            StreamEvent::Finished {
                finish_reason: "length",
                prompt_tokens: 8_192,
                output_tokens: 0,
                ..
            }
        ));
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].req.request_id, "live-peer");
        assert!(active[0].pos < GB300_ACTUAL_MAX_CONTEXT_TOKENS);
    }

    #[test]
    fn deferred_queue_head_does_not_block_impossible_rejection_or_smaller_fitting_job() {
        // Pool with 4 blocks (64 tokens), batch capacity 3.
        let mut kv = PagedKvAllocator::new(4);
        let mut free_slots: VecDeque<usize> = (0..3).collect();
        let mut waiting: VecDeque<PendingJob> = VecDeque::new();
        let mut active: Vec<ActiveSeq> = Vec::new();
        let mut reserved_decode_blocks = 0usize;

        let make_job = |id: &str, prompt_len: usize, max_out: usize| {
            let (tx, rx) = mpsc::unbounded_channel();
            (
                PendingJob {
                    req: GenerationRequest {
                        request_id: id.to_string(),
                        prompt_tokens: vec![9; prompt_len],
                        max_output_tokens: max_out,
                        temperature: 0.0,
                        top_p: 1.0,
                        ignore_eos: true,
                        has_tools: false,
                        thinking_enabled: false,
                    },
                    tx,
                },
                rx,
            )
        };

        // A holds 2 blocks (1 prompt + 1 decode), leaving 2 blocks free.
        let (job_a, _rx_a) = make_job("A", 16, 16);
        // B needs 3 blocks -> must be deferred (2 free < 3).
        let (job_b, mut rx_b) = make_job("B-deferred", 16, 32);
        // C needs 5 blocks (> 4 pool total) -> must be rejected immediately despite B ahead of it.
        let (job_c, mut rx_c) = make_job("C-impossible", 65, 1);
        // D needs 2 blocks -> fits in remaining 2 free blocks despite B deferred ahead of it!
        let (job_d, _rx_d) = make_job("D-small", 16, 16);

        waiting.push_back(job_a);
        waiting.push_back(job_b);
        waiting.push_back(job_c);
        waiting.push_back(job_d);

        admit_waiting_sequences(
            &mut waiting,
            &mut active,
            &mut kv,
            &mut free_slots,
            &mut reserved_decode_blocks,
            3,
            EngineMode::Gb300Full,
            2,
        );

        assert!(matches!(rx_c.try_recv().unwrap(), StreamEvent::Error(_)));
        assert!(rx_b.try_recv().is_err(), "B must remain deferred");
        assert_eq!(waiting.len(), 1);
        assert_eq!(waiting[0].req.request_id, "B-deferred");
        let active_ids: Vec<&str> = active.iter().map(|s| s.req.request_id.as_str()).collect();
        assert_eq!(active_ids, vec!["A", "D-small"]);
    }

    #[test]
    fn mock_submit_completes_with_usize_max_output_budget() {
        let engine = EngineHandle::spawn(EngineMode::Mock, PathBuf::new(), 1, None)
            .expect("spawn mock engine");
        let mut rx = engine
            .submit(GenerationRequest {
                request_id: "mock-max".into(),
                prompt_tokens: vec![1, 2, 3, 4],
                max_output_tokens: usize::MAX,
                temperature: 0.0,
                top_p: 1.0,
                ignore_eos: false,
                has_tools: false,
                thinking_enabled: false,
            })
            .expect("mock submit must accept usize::MAX");

        let mut finished = false;
        while let Some(ev) = rx.blocking_recv() {
            match ev {
                StreamEvent::Error(e) => panic!("mock must not error on usize::MAX: {e}"),
                StreamEvent::Finished { output_tokens, .. } => {
                    assert!(output_tokens > 0 && output_tokens <= 64);
                    finished = true;
                }
                StreamEvent::Token { .. } => {}
            }
        }
        assert!(finished);
    }
}
