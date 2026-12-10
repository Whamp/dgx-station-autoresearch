//! Continuous-batching async inference scheduler with prefix-cached KV management
//! and arena-backed zero-churn decode steps.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Result, ensure};
use ds_arena::BumpArena;
use ds_config::ds41;
use ds_engram::EngramHasher;
use ds_frontend::DeepSeekTokenizer;
use ds_weights::GgufWeightStore;
use tracing::{error, info};

/// Runtime-agnostic stats fanout built on `flume` (zero Tokio dependency).
#[derive(Clone, Default)]
struct StatsBus {
    subs: Arc<Mutex<Vec<flume::Sender<RequestStats>>>>,
}

impl StatsBus {
    fn subscribe(&self) -> flume::Receiver<RequestStats> {
        let (tx, rx) = flume::bounded(256);
        self.subs
            .lock()
            .expect("stats subscriber list lock poisoned")
            .push(tx);
        rx
    }

    fn send(&self, stats: &RequestStats) {
        let mut subs = self
            .subs
            .lock()
            .expect("stats subscriber list lock poisoned");
        subs.retain(|tx| match tx.try_send(stats.clone()) {
            Ok(()) | Err(flume::TrySendError::Full(_)) => true,
            Err(flume::TrySendError::Disconnected(_)) => false,
        });
    }
}

use crate::kv_cache::{KV_BLOCK_TOKENS, PagedKvAllocator, PrefixHash};
use crate::lane::{self, Lane, SeqPhase, seq_phase};
use crate::metrics::EngineMetrics;
use crate::model::{
    DsparkBatchItem, GgufDecodeRow, MAX_PREFIX_WIN_BLOCKS_PER_SNAP, MAX_RUNNER_TOKENS,
    PREFIX_WIN_BLOCK, RIG_ACTUAL_MAX_CONTEXT_TOKENS, RigModelRunner, WINDOW_RING_CAP,
    init_rng_state, prefill_block_has_dspark_seed,
};
use crate::prompt_lookup;
use crate::think_budget::{THINK_END_TEXT, ThinkingCap};

static NEXT_UNSEEDED_RNG: AtomicU64 = AtomicU64::new(0xD1B5_4A32_D192_ED03u64);

#[inline]
fn seed_sequence_rng(seed: Option<u64>) -> u64 {
    let mut fallback = if seed.is_none() {
        NEXT_UNSEEDED_RNG.fetch_add(0x9E37_79B9_7F4A_7C15, AtomicOrdering::Relaxed)
    } else {
        0
    };
    init_rng_state(seed, &mut fallback)
}

/// Which backend an engine runs.
#[expect(
    clippy::exhaustive_enums,
    reason = "closed set of engine backends; callers match on every mode"
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngineMode {
    /// Full 40-layer DeepSeek-V4.1-Flash-1017 on server60.
    RigFull,
    /// Real layer-0 execution for profiling during an idle GPU window.
    RigProbe,
    /// Deterministic coding-agent mock stream (zero GPU memory; tests Responses API + concurrency).
    Mock,
}

/// One generation request submitted to the engine.
#[derive(Debug, Clone)]
pub struct GenerationRequest {
    /// Caller-chosen request ID, echoed in stats.
    pub request_id: String,
    /// Prompt token IDs.
    pub prompt_tokens: Vec<u32>,
    /// Maximum tokens to generate.
    pub max_output_tokens: usize,
    /// Sampling temperature (`0` is greedy).
    pub temperature: f32,
    /// Top-p sampling threshold.
    pub top_p: f32,
    /// Sampling seed; `None` draws a fresh per-sequence seed.
    pub seed: Option<u64>,
    /// Keep generating after the end-of-sequence token.
    pub ignore_eos: bool,
    /// The request offers tools (selects the scripted tool-call reply in mock mode).
    pub has_tools: bool,
    /// Thinking mode is on (selects the scripted reasoning in mock mode).
    pub thinking_enabled: bool,
    /// Reasoning token budget for this turn, or `None` for no cap. It applies only when
    /// `thinking_enabled` is set; see [`crate::think_budget`] for how the reasoning closes.
    pub thinking_budget: Option<usize>,
    /// Prepared images referenced by the prompt.
    pub images: Vec<ds_frontend::PreparedImage>,
}

/// Native checkpoint context window (`config.json` `max_position_embeddings`).
/// Reported for diagnostics only; the enforced bound is
/// `RIG_ACTUAL_MAX_CONTEXT_TOKENS`, which now equals it. The retired Stage 1 8K
/// admission bound no longer exists anywhere in this crate.
const NATIVE_CHECKPOINT_CONTEXT_TOKENS: usize = 1_048_576;

/// Returns the enforced per-request context bound (`prompt_tokens + max_output_tokens`)
/// for `mode`, or `None` for `EngineMode::Mock` which allocates no GPU KV buffers.
#[inline]
pub fn actual_max_context_tokens(mode: EngineMode) -> Option<usize> {
    match mode {
        EngineMode::RigFull | EngineMode::RigProbe => Some(RIG_ACTUAL_MAX_CONTEXT_TOKENS),
        EngineMode::Mock => None,
    }
}

/// Output budget a request can still decode inside its KV window after its prompt.
///
/// This is the *only* output-length limit the real engines impose: the native checkpoint
/// context (`1_048_576` tokens) shared between prompt and generation. There is no smaller
/// default cap, model output ceiling, or per-endpoint budget anywhere in the workspace —
/// an omitted `max_output_tokens` means "all remaining context". `Mock` allocates no KV
/// buffers and its scripted completion is already bounded by the script, so it reports
/// `usize::MAX` (bounded completion, unbounded budget).
#[inline]
pub fn available_output_tokens(mode: EngineMode, prompt_tokens: usize) -> usize {
    match actual_max_context_tokens(mode) {
        Some(max_ctx) => max_ctx.saturating_sub(prompt_tokens),
        None => usize::MAX,
    }
}

/// Checks `prompt_tokens + max_output_tokens` against `max_ctx`; `None` accepts any size.
///
/// # Errors
///
/// Returns a client-facing message when the sum overflows or exceeds `max_ctx`.
pub fn validate_admission_bounds_for_limit(
    max_ctx: Option<usize>,
    prompt_tokens: usize,
    max_output_tokens: usize,
) -> std::result::Result<(), String> {
    let Some(max_ctx) = max_ctx else {
        return Ok(());
    };
    match prompt_tokens.checked_add(max_output_tokens) {
        None => Err(format!(
            "context length overflow: prompt_tokens ({prompt_tokens}) + max_output_tokens ({max_output_tokens}) overflows usize; real-engine limit is {max_ctx} tokens (native checkpoint context is {NATIVE_CHECKPOINT_CONTEXT_TOKENS})"
        )),
        Some(total) if total > max_ctx => Err(format!(
            "context length exceeded: prompt_tokens ({prompt_tokens}) + max_output_tokens ({max_output_tokens}) = {total} exceeds real-engine limit of {max_ctx} tokens (native checkpoint context is {NATIVE_CHECKPOINT_CONTEXT_TOKENS})"
        )),
        Some(_) => Ok(()),
    }
}

/// Overflow-safe admission check for `prompt_tokens + max_output_tokens` against the
/// server60 real-engine context capacity (`1_048_576` tokens, full native checkpoint context).
/// Preserves `Mock` mode where no GPU KV buffers are allocated.
///
/// # Errors
///
/// Returns a client-facing message when the request does not fit the context limit.
pub fn validate_admission_bounds(
    mode: EngineMode,
    prompt_tokens: usize,
    max_output_tokens: usize,
) -> std::result::Result<(), String> {
    validate_admission_bounds_for_limit(actual_max_context_tokens(mode), prompt_tokens, max_output_tokens)
}

#[inline]
pub(crate) fn effective_cached_tokens(mode: EngineMode, matched_cached_tokens: usize) -> usize {
    match cached_token_reporting(mode) {
        CachedTokenReporting::Withold => 0,
        CachedTokenReporting::Report => matched_cached_tokens,
    }
}

/// Whether a cache hit that the allocator matched may be *reported* to the client.
///
/// This is an explicit policy, not an invariant. Two facts conflict today and the
/// code cannot decide them by itself:
///
/// - `RigFull` does not pass `kv_blocks` into `RigModelRunner`, and the runner
///   starts each sequence at `pos = 0` / `prefill_idx = 0`, so prefill is recomputed
///   from the first token even when `match_prefix` matched blocks. Reporting the
///   matched count would then claim GPU prefix reuse that this path does not do.
///
/// Keep the reported token count at zero until admission can verify that the
/// full runner restored the corresponding KV state.
#[expect(
    clippy::exhaustive_enums,
    reason = "closed two-way reporting policy"
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CachedTokenReporting {
    /// Report the matched cached token count in API `usage`.
    Report,
    /// Report zero; never claim GPU prefix reuse that the runner did not perform.
    Withold,
}

/// Returns the cached-token reporting policy for `mode`.
#[inline]
pub fn cached_token_reporting(mode: EngineMode) -> CachedTokenReporting {
    match mode {
        EngineMode::RigFull => CachedTokenReporting::Withold,
        EngineMode::RigProbe | EngineMode::Mock => CachedTokenReporting::Report,
    }
}

/// Event streamed to the submitter of one request.
#[expect(
    clippy::exhaustive_enums,
    reason = "closed set of stream events; the server matches on every event"
)]
#[derive(Debug, Clone)]
pub enum StreamEvent {
    /// Emitted before the first token when prompt cache hit stats are known early, so stop-sequence
    /// truncation still reports exact `prompt_tokens` and `cached_tokens` in API `usage`.
    PromptStats {
        /// Prompt tokens of the request.
        prompt_tokens: usize,
        /// Prompt tokens served from the prefix cache.
        cached_tokens: usize,
    },
    /// One generated token.
    Token {
        /// Generated token ID.
        token_id: u32,
        /// Text to emit instead of decoding `token_id` (used by the scripted mock engine).
        text_override: Option<String>,
    },
    /// The request finished.
    Finished {
        /// Finish reason, such as `"stop"` or `"length"`.
        finish_reason: &'static str,
        /// Prompt tokens of the request.
        prompt_tokens: usize,
        /// Prompt tokens served from the prefix cache.
        cached_tokens: usize,
        /// Generated tokens.
        output_tokens: usize,
    },
    /// The request failed with this message.
    Error(String),
}

/// Per-request completion and DSpark-5 speculative decoding telemetry emitted by the engine.
#[derive(Debug, Clone)]
pub struct RequestStats {
    /// Request ID from the `GenerationRequest`.
    pub request_id: String,
    /// Prompt tokens of the request.
    pub prompt_tokens: usize,
    /// Prompt tokens served from the prefix cache.
    pub cached_tokens: usize,
    /// Generated tokens.
    pub output_tokens: usize,
    /// Finish reason, such as `"stop"` or `"length"`.
    pub finish_reason: &'static str,
    /// Wall time of the request in milliseconds.
    pub elapsed_ms: f64,
    /// `DSpark` speculation steps run.
    pub dspark_steps: usize,
    /// Draft tokens accepted.
    pub dspark_accepted: usize,
    /// Tokens emitted per `DSpark` step (1.0 without speculation).
    pub avg_tok_per_step: f64,
    /// Average draft time per `DSpark` step in milliseconds.
    pub draft_ms: f64,
    /// Average verify time per `DSpark` step in milliseconds.
    pub verify_ms: f64,
    /// Average draft-seed time per `DSpark` step in milliseconds.
    pub seed_ms: f64,
}

struct PendingJob {
    req: GenerationRequest,
    tx: flume::Sender<StreamEvent>,
    queued_at: Instant,
}

struct ActiveSeq {
    req: GenerationRequest,
    tx: flume::Sender<StreamEvent>,
    kv_blocks: Vec<usize>,
    reserved_decode_blocks: usize,
    cached_tokens: usize,
    seq_slot: usize,
    prefill_idx: usize,
    engram_hist: [i64; 3],
    pos: usize,
    decoded_kv_tokens: Vec<u32>,
    kv_dirty_end: usize,
    captured_win_blocks: usize,
    generated: usize,
    last_token: u32,
    recent_output: [u32; 8],
    rng_state: u64,
    queued_at: Instant,
    started_at: Instant,
    first_token_at: Option<Instant>,
    last_token_at: Option<Instant>,
    prompt_stats_sent: bool,
    scripted_chunks: Option<VecDeque<String>>,
    encoded_images: Vec<crate::vision::EncodedImage>,
    /// The thinking budget's state while the request has one; `None` leaves decoding unchanged.
    think: Option<ThinkingCap>,
}

impl ActiveSeq {
    /// The most tokens the next decode step may emit: the output still allowed, clipped by
    /// the thinking budget so a forced `</think>` always lands on a one-token step.
    fn emit_limit(&self) -> usize {
        let left = self.req.max_output_tokens.saturating_sub(self.generated);
        self.think.as_ref().map_or(left, |cap| left.min(cap.emit_limit()))
    }

    /// Logs the thinking budget closing this sequence's reasoning.
    fn log_budget_close(&self) {
        if let Some(cap) = &self.think {
            info!(
                request_id = %self.req.request_id,
                reasoning_tokens = cap.reasoning_tokens(),
                "thinking budget reached: closed the reasoning with </think>"
            );
        }
    }
}

/// Lookup draft length the verify kernels accept (six rows: the current token and five drafts).
const LOOKUP_DRAFT_TOKENS: usize = 5;

/// A lookup draft for one decoding stream, or `None` when no earlier copy of its newest
/// output tokens has a complete continuation.
fn prompt_continuation(
    prompt: &[u32],
    decoded: &[u32],
    recent: &[u32; prompt_lookup::ANCHOR_TOKENS],
) -> Option<[u32; LOOKUP_DRAFT_TOKENS]> {
    prompt_lookup::continuation::<LOOKUP_DRAFT_TOKENS>(prompt, decoded, recent)
        .map(|(draft, _)| draft)
}

/// Completed decode state queued for post-decode prefix snapshot persistence once the
/// runner borrow ends (e.g. immediately after `run_gguf_decode_microbatches` drains).
#[derive(Debug, Clone, PartialEq, Eq)]
struct PostDecodeSnapshot {
    seq_slot: usize,
    tokens: Vec<u32>,
    engram_hist: [i64; 3],
    ring_written_end: usize,
    save_mtp: bool,
}

/// Record the exact tokens fed into GPU KV during a speculative decode step:
/// `tok_cur` plus every accepted draft (`emitted[..emitted.len() - 1]`).
/// The final emitted token was sampled from the last accepted row and has not
/// been fed into KV yet.
#[inline]
fn record_speculative_kv_tokens(
    decoded_kv_tokens: &mut Vec<u32>,
    tok_cur: u32,
    emitted: &[u32],
) {
    if emitted.is_empty() {
        return;
    }
    decoded_kv_tokens.push(tok_cur);
    decoded_kv_tokens.extend_from_slice(&emitted[..emitted.len() - 1]);
}

#[expect(
    clippy::too_many_arguments,
    clippy::fn_params_excessive_bools,
    reason = "pure helper taking the retired sequence fields directly for unit testing"
)]
fn build_post_decode_snapshot(
    reason: &'static str,
    seq_slot: usize,
    prompt_tokens: Vec<u32>,
    decoded_kv_tokens: &[u32],
    pos: usize,
    kv_dirty_end: usize,
    engram_hist: [i64; 3],
    has_images: bool,
    save_mtp: bool,
) -> Option<PostDecodeSnapshot> {
    if reason == "cancelled" || has_images {
        return None;
    }
    let prompt_len = prompt_tokens.len();
    if pos <= prompt_len || pos < 64 || prompt_len + decoded_kv_tokens.len() != pos {
        return None;
    }
    let mut tokens = prompt_tokens;
    tokens.extend_from_slice(decoded_kv_tokens);
    Some(PostDecodeSnapshot {
        seq_slot,
        tokens,
        engram_hist,
        ring_written_end: pos.max(kv_dirty_end),
        save_mtp,
    })
}

/// Whether `run_gguf_decode_microbatches` should briefly drain to capture two newly
/// completed 128-token `WindowBlock`s before the 256-token `DSpark` ring wraps over them.
#[inline]
fn pipeline_needs_window_capture(pos: usize, captured_win_blocks: usize) -> bool {
    if captured_win_blocks >= MAX_PREFIX_WIN_BLOCKS_PER_SNAP {
        return false;
    }
    let next_start = captured_win_blocks * PREFIX_WIN_BLOCK;
    pos >= next_start + 2 * PREFIX_WIN_BLOCK && next_start >= pos.saturating_sub(WINDOW_RING_CAP)
}

fn save_completed_decode_snapshot(
    r: &mut RigModelRunner,
    snap: &PostDecodeSnapshot,
    active_len: usize,
    waiting_len: usize,
) {
    let trace_t0 = if crate::trace_dump::is_trace_active() {
        Some(Instant::now())
    } else {
        None
    };
    let snap_len = snap.tokens.len();
    let _ = r.capture_decode_window_blocks(
        snap.seq_slot,
        snap_len,
        snap.ring_written_end,
        snap.save_mtp,
    );
    let _ = r.save_post_decode_snapshot(
        snap.seq_slot,
        &snap.tokens,
        snap.engram_hist,
        snap.save_mtp,
        snap.ring_written_end,
    );
    if let Some(t0) = trace_t0 {
        crate::trace_dump::record_engine_step(&crate::trace_dump::StepTraceEvent {
            dur_us: crate::nums::total_u64(t0.elapsed().as_micros()),
            kind: "prefix_save_decode",
            active: active_len,
            waiting: waiting_len,
            decode_ready: 0,
            prefill_ready: 0,
            batch: snap_len,
            pos_max: snap_len,
            prompt_tokens: snap_len,
            cached_tokens: 0,
            temps: Vec::new(),
            dspark_synced: usize::from(snap.save_mtp),
            dspark_emitted: 0,
            dspark_accepted: 0,
            dspark_skip_reason: None,
            draft_us: 0,
            verify_us: 0,
            rig_vram_free_mib: None,
        });
    }
}

struct EngineCore {
    submit_tx: Option<flume::Sender<PendingJob>>,
    stats_tx: StatsBus,
    metrics: Arc<EngineMetrics>,
    join: Option<thread::JoinHandle<()>>,
}

impl Drop for EngineCore {
    fn drop(&mut self) {
        // Close the submission channel first so ds-engine-core exits its loop and drops
        // GPU/CUDA resources cleanly before process exit / libcudart atexit teardown.
        self.submit_tx.take();
        if let Some(handle) = self.join.take()
            && handle.thread().id() != thread::current().id() {
                let _ = handle.join();
            }
    }
}

/// Cloneable handle to the engine's scheduler thread.
#[derive(Clone)]
pub struct EngineHandle {
    core: Arc<EngineCore>,
    mode: EngineMode,
    /// Model ID reported by the API.
    pub model_name: String,
    /// Maximum concurrent sequences.
    pub max_num_seqs: usize,
    /// Per-request context window (prompt plus output) of the real engines.
    pub max_context_tokens: usize,
}

impl std::fmt::Debug for EngineHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EngineHandle")
            .field("mode", &self.mode)
            .field("model_name", &self.model_name)
            .field("max_num_seqs", &self.max_num_seqs)
            .field("max_context_tokens", &self.max_context_tokens)
            .finish_non_exhaustive()
    }
}

impl EngineHandle {
    /// Returns the engine's admission mode.
    #[inline]
    pub fn mode(&self) -> EngineMode {
        self.mode
    }

    /// Configured per-request context window for this engine, or `None` for `EngineMode::Mock`.
    #[inline]
    pub fn actual_max_context_tokens(&self) -> Option<usize> {
        match self.mode {
            EngineMode::RigFull | EngineMode::RigProbe => Some(self.max_context_tokens),
            EngineMode::Mock => None,
        }
    }

    /// Remaining output token capacity in this engine's context window after `prompt_tokens`.
    #[inline]
    pub fn available_output_tokens(&self, prompt_tokens: usize) -> usize {
        match self.actual_max_context_tokens() {
            Some(max_ctx) => max_ctx.saturating_sub(prompt_tokens),
            None => usize::MAX,
        }
    }

    /// Subscribes to per-request completion stats (bounded; slow subscribers miss stats).
    pub fn subscribe_stats(&self) -> flume::Receiver<RequestStats> {
        self.core.stats_tx.subscribe()
    }

    /// Returns the shared metrics store.
    pub fn metrics(&self) -> Arc<EngineMetrics> {
        Arc::clone(&self.core.metrics)
    }

    /// Spawns a zero-GPU mock worker whose immutable admission mode is `admission_mode`.
    /// Intended strictly for CPU-only HTTP/admission tests in downstream crates.
    ///
    /// # Errors
    ///
    /// Returns an error when the mock engine thread cannot start.
    #[doc(hidden)]
    pub fn spawn_mock_for_admission_test(
        admission_mode: EngineMode,
        max_num_seqs: usize,
    ) -> Result<Self> {
        let mut handle = Self::spawn(EngineMode::Mock, std::path::PathBuf::new(), max_num_seqs, None)?;
        handle.mode = admission_mode;
        Ok(handle)
    }

    /// Starts the engine in `mode` with the full native context window.
    ///
    /// # Errors
    ///
    /// See [`Self::spawn_with_context_and_progress`].
    pub fn spawn(
        mode: EngineMode,
        model_dir: std::path::PathBuf,
        max_num_seqs: usize,
        tokenizer: Option<DeepSeekTokenizer>,
    ) -> Result<Self> {
        Self::spawn_with_progress(mode, model_dir, max_num_seqs, tokenizer, |_| {})
    }

    /// Starts the engine like [`Self::spawn`], reporting load phases to `on_phase`.
    ///
    /// # Errors
    ///
    /// See [`Self::spawn_with_context_and_progress`].
    pub fn spawn_with_progress<F: FnMut(&str)>(
        mode: EngineMode,
        model_dir: std::path::PathBuf,
        max_num_seqs: usize,
        tokenizer: Option<DeepSeekTokenizer>,
        on_phase: F,
    ) -> Result<Self> {
        Self::spawn_with_context_and_progress(
            mode,
            model_dir,
            max_num_seqs,
            RIG_ACTUAL_MAX_CONTEXT_TOKENS,
            tokenizer,
            on_phase,
        )
    }

    /// Loads the model for `mode`, then starts the scheduler thread and the stall watchdog.
    ///
    /// # Errors
    ///
    /// Returns an error when the context window is invalid, `max_num_seqs` exceeds the rig
    /// limit, model loading or warmup fails, or the scheduler thread cannot start.
    ///
    /// # Panics
    ///
    /// This call does not panic. The scheduler thread it starts panics if an internal
    /// scheduler invariant breaks (a selected prefill or decode slot is no longer active).
    #[expect(
        clippy::too_many_lines,
        reason = "the continuous-batching scheduler loop; splitting it is a scheduler refactor \
                  beyond this lint pass"
    )]
    #[expect(
        clippy::needless_pass_by_value,
        reason = "public signature shared with ds-server and ds-cli callers"
    )]
    pub fn spawn_with_context_and_progress<F: FnMut(&str)>(
        mode: EngineMode,
        model_dir: std::path::PathBuf,
        max_num_seqs: usize,
        max_context_tokens: usize,
        tokenizer: Option<DeepSeekTokenizer>,
        mut on_phase: F,
    ) -> Result<Self> {
        let max_context_tokens = super::model::validate_context_window(max_context_tokens)?;
        let (submit_tx, submit_rx) = flume::unbounded::<PendingJob>();
        let stats_tx = StatsBus::default();
        let stats_tx_thread = stats_tx.clone();
        let metrics = Arc::new(EngineMetrics::new());
        let metrics_thread = Arc::clone(&metrics);
        let max_batch = max_num_seqs.max(1);
        metrics.set_max_slots(max_batch);
        if matches!(mode, EngineMode::RigFull | EngineMode::RigProbe) {
            ensure!(
                max_batch <= ds_config::hw::MAX_CONCURRENT_SLOTS,
                "real-engine max_num_seqs ({max_batch}) exceeds the rig limit ({})",
                ds_config::hw::MAX_CONCURRENT_SLOTS
            );
        }

        // Initialize GPU model synchronously before serving requests so startup errors fail fast.
        let mut runner = match mode {
            EngineMode::RigFull => {
                on_phase("Opening Project Maya GGUF tensors");
                let store = Arc::new(GgufWeightStore::open(
                    &model_dir,
                    ds_config::hw::DEFAULT_HOT_EXPERTS_PER_LAYER,
                )?);
                on_phase("Reading the Project Maya Engram vocabulary map");
                let engram_hasher = Some(Arc::new(EngramHasher::from_model_dir(&model_dir)?));
                let mut r = RigModelRunner::load_full_with_engram_and_context(
                    store,
                    engram_hasher,
                    max_batch,
                    max_context_tokens,
                    &mut on_phase,
                )?;
                on_phase("Warming rig decode");
                r.warmup_real_b1()?;
                Some(r)
            }
            EngineMode::RigProbe => {
                on_phase("Loading layer 0 probe weights");
                let store = GgufWeightStore::open(&model_dir, 12)?;
                Some(RigModelRunner::load_single_layer_probe(&store, max_batch)?)
            }
            EngineMode::Mock => {
                on_phase("Initializing mock streaming backend");
                None
            }
        };

        if let Some(ref mut r) = runner {
            r.set_metrics(Arc::clone(&metrics_thread));
        }

        // Background stall watchdog and passive VRAM sampling (zero CUDA calls; exits via Weak drop).
        if matches!(mode, EngineMode::RigFull | EngineMode::RigProbe) {
            let weak_metrics = Arc::downgrade(&metrics);
            let _ = thread::Builder::new()
                .name("ds-watchdog".to_string())
                .spawn(move || {
                    let mut last_alert_seq = 0u64;
                    while let Some(m) = weak_metrics.upgrade() {
                        m.refresh_rig_vram();
                        let snap = m.flight_snapshot();
                        let vram_mib = snap.rig_vram_free_bytes.map(|b| crate::nums::wide_f64(b) / (1024.0 * 1024.0));
                        let ram_gib = snap.host_ram_available_bytes.map(|b| crate::nums::wide_f64(b) / (1024.0 * 1024.0 * 1024.0));
                        if snap.inflight_ms > 60_000 && snap.step_seq != last_alert_seq {
                            last_alert_seq = snap.step_seq;
                            m.watchdog_stalls_total
                                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            tracing::error!(
                                phase = snap.phase.as_str(),
                                layer = ?snap.layer,
                                subop = snap.subop.as_str(),
                                batch = snap.batch,
                                step_seq = snap.step_seq,
                                inflight_ms = snap.inflight_ms,
                                running = snap.running,
                                waiting = snap.waiting,
                                rig_vram_free_mib = ?vram_mib,
                                host_ram_available_gib = ?ram_gib,
                                "WATCHDOG: ds-engine-core step stalled >60s"
                            );
                            if let Ok(mut f) = std::fs::OpenOptions::new()
                                .create(true)
                                .append(true)
                                .open("/tmp/ds-watchdog-stall.jsonl")
                            {
                                use std::io::Write as _;
                                let _ = writeln!(
                                    f,
                                    "{{\"phase\":\"{}\",\"layer\":{},\"subop\":\"{}\",\"batch\":{},\"step_seq\":{},\"inflight_ms\":{},\"running\":{},\"waiting\":{},\"rig_vram_free_bytes\":{}}}",
                                    snap.phase.as_str(),
                                    snap.layer.map_or_else(|| "null".into(), |l| l.to_string()),
                                    snap.subop.as_str(),
                                    snap.batch,
                                    snap.step_seq,
                                    snap.inflight_ms,
                                    snap.running,
                                    snap.waiting,
                                    snap.rig_vram_free_bytes.map_or_else(|| "null".into(), |b| b.to_string()),
                                );
                            }
                        }
                        drop(m);
                        thread::sleep(Duration::from_secs(5));
                    }
                });
        }

        let engram_hasher_for_thread = runner.as_ref().and_then(|r| r.engram_hasher.clone());
        let tok_for_thread = tokenizer.map(Arc::new);

        let join = thread::Builder::new()
            .name("ds-engine-core".to_string())
            .spawn(move || {
                let kv_blocks = max_batch.max(1)
                    * (max_context_tokens / KV_BLOCK_TOKENS);
                let mut kv = PagedKvAllocator::new(kv_blocks);
                let mut waiting: VecDeque<PendingJob> = VecDeque::new();
                let mut active: Vec<ActiveSeq> = Vec::with_capacity(max_batch);
                let mut free_slots: VecDeque<usize> = (0..max_batch).collect();
                let mut reserved_decode_blocks: usize = 0;
                let mut step_arena = BumpArena::new(4 * 1024 * 1024);
                let mut slot_dspark_synced = [false; MAX_RUNNER_TOKENS];
                let mut slot_dspark_steps = [0usize; MAX_RUNNER_TOKENS];
                let mut slot_dspark_accepted = [0usize; MAX_RUNNER_TOKENS];
                let mut slot_dspark_us = [[0u64; 3]; MAX_RUNNER_TOKENS];
                let mut slot_pair_window = [crate::lane::PairDraftWindow::new(); MAX_RUNNER_TOKENS];
                let mut lane_state = lane::State::new();
                let mut short_prefill_next = true;
                let pad_cid = engram_hasher_for_thread
                    .as_ref()
                    .map_or(2, |h| h.pad_compressed_id());

                info!(?mode, max_batch, "ds-engine continuous-batching scheduler started");

                loop {
                    let snaps = runner.as_ref().map_or(0, super::model::RigModelRunner::prefix_cache_len);
                    metrics_thread.update_scheduler_gauges(
                        active.len(),
                        waiting.len(),
                        kv.num_blocks().saturating_sub(kv.free_blocks()),
                        kv.num_blocks(),
                        snaps,
                    );
                    // Drain newly submitted requests without blocking if active work exists.
                    // When idle with deferred post-boot CUDA Graphs still queued, warm ONE graph
                    // per tick (immediately preempted if a request arrives in `submit_rx`!).
                    if active.is_empty() && waiting.is_empty() {
                        if let Ok(job) = submit_rx.try_recv() {
                            waiting.push_back(job);
                        } else if let Some(ref mut r) = runner {
                            if r.has_pending_idle_warmup() {
                                if let Err(e) = r.warmup_next_idle_task() {
                                    tracing::warn!(error = %e, "Post-boot idle warmup task failed");
                                }
                                continue;
                            }
                            match submit_rx.recv() {
                                Ok(job) => waiting.push_back(job),
                                Err(_) => break,
                            }
                        } else {
                            match submit_rx.recv() {
                                Ok(job) => waiting.push_back(job),
                                Err(_) => break, // channel closed -> clean shutdown
                            }
                        }
                    }
                    while let Ok(job) = submit_rx.try_recv() {
                        waiting.push_back(job);
                    }

                    // Drop disconnected queued requests even while active batch is full
                    prune_cancelled_waiting(&mut waiting);

                    // Admit waiting sequences up to max_batch with prefix-cache matching
                    // and pool-exhaustion safety (reject impossible requests, defer transient OOM).
                    let trace_admit_t0 = if crate::trace_dump::is_trace_active() && !waiting.is_empty() {
                        Some((Instant::now(), waiting.len()))
                    } else {
                        None
                    };
                    admit_waiting_sequences_with_limit(
                        &mut waiting,
                        &mut active,
                        &mut kv,
                        &mut free_slots,
                        &mut reserved_decode_blocks,
                        max_batch,
                        mode,
                        matches!(mode, EngineMode::RigFull | EngineMode::RigProbe)
                            .then_some(max_context_tokens),
                        pad_cid,
                        tok_for_thread.as_ref(),
                        runner.as_mut().map(|r| -> &mut dyn SlotKvHost { r }),
                    );
                    if let Some((t0, prev_wait)) = trace_admit_t0 {
                        crate::trace_dump::record_engine_step(&crate::trace_dump::StepTraceEvent {
                            dur_us: crate::nums::total_u64(t0.elapsed().as_micros()),
                            kind: "admit",
                            active: active.len(),
                            waiting: waiting.len(),
                            decode_ready: 0,
                            prefill_ready: prev_wait,
                            batch: prev_wait.saturating_sub(waiting.len()),
                            pos_max: active.iter().map(|s| s.req.prompt_tokens.len()).max().unwrap_or(0),
                            prompt_tokens: active.last().map_or(0, |s| s.req.prompt_tokens.len()),
                            cached_tokens: 0,
                            temps: Vec::new(),
                            dspark_synced: 0,
                            dspark_emitted: 0,
                            dspark_accepted: 0,
                            dspark_skip_reason: None,
                            draft_us: 0,
                            verify_us: 0,
                            rig_vram_free_mib: None,
                        });
                    }

                    // Cancel any active sequences whose client disconnected (covers both prefill and decode)
                    prune_cancelled_active(
                        &mut active,
                        &mut kv,
                        &mut free_slots,
                        &mut reserved_decode_blocks,
                    );

                    let snaps = runner.as_ref().map_or(0, super::model::RigModelRunner::prefix_cache_len);
                    metrics_thread.update_scheduler_gauges(
                        active.len(),
                        waiting.len(),
                        kv.num_blocks().saturating_sub(kv.free_blocks()),
                        kv.num_blocks(),
                        snaps,
                    );

                    if active.is_empty() {
                        continue;
                    }

                    // Full server60 fast path: host prefix snapshot reuse + power-of-2 causal
                    // chunked prefill (<=16 tokens/step) + lossless greedy DSpark-5 speculative
                    // decode at B=1 + interleaved batched decode for continuous batching!
                    if mode == EngineMode::RigFull
                        && let Some(ref mut r) = runner {
                            // 1. Try restoring any newly admitted sequence (prefill_idx == 0) from host prefix cache
                            for seq in &mut active {
                                if seq.prefill_idx == 0 && seq.pos == 0 {
                                    slot_dspark_synced[seq.seq_slot] = false;
                                    slot_dspark_steps[seq.seq_slot] = 0;
                                    slot_dspark_accepted[seq.seq_slot] = 0;
                                    slot_dspark_us[seq.seq_slot] = [0; 3];
                                    slot_pair_window[seq.seq_slot] =
                                        crate::lane::PairDraftWindow::new();
                                    let trace_pr_t0 = if crate::trace_dump::is_trace_active() {
                                        Some(Instant::now())
                                    } else {
                                        None
                                    };
                                    if let Ok(Some((restored_len, hist, dspark_restored))) =
                                        r.restore_prefix_snapshot(seq.seq_slot, &seq.req.prompt_tokens)
                                    {
                                        seq.prefill_idx = restored_len;
                                        seq.pos = restored_len;
                                        seq.kv_dirty_end = restored_len;
                                        seq.captured_win_blocks =
                                            r.slot_total_win_blocks(seq.seq_slot);
                                        seq.engram_hist = hist;
                                        seq.cached_tokens = restored_len;
                                        slot_dspark_synced[seq.seq_slot] = dspark_restored;
                                        if let Some(t0) = trace_pr_t0 {
                                            crate::trace_dump::record_engine_step(
                                                &crate::trace_dump::StepTraceEvent {
                                                    dur_us: crate::nums::total_u64(t0.elapsed().as_micros()),
                                                    kind: "prefix_restore",
                                                    active: 0,
                                                    waiting: 0,
                                                    decode_ready: 0,
                                                    prefill_ready: 1,
                                                    batch: restored_len,
                                                    pos_max: restored_len,
                                                    prompt_tokens: seq.req.prompt_tokens.len(),
                                                    cached_tokens: restored_len,
                                                    temps: Vec::new(),
                                                    dspark_synced: usize::from(dspark_restored),
                                                    dspark_emitted: 0,
                                                    dspark_accepted: 0,
                                                    dspark_skip_reason: None,
                                                    draft_us: 0,
                                                    verify_us: 0,
                                                    rig_vram_free_mib: None,
                                                },
                                            );
                                        }
                                    }
                                }
                            }

                            // One explicit lane transition (`crate::lane`) replaces the scattered
                            // `has_prefill` / `has_decode` / `prefill_turn` decision.
                            let has_prefill = active.iter().any(|s| {
                                seq_phase(s.prefill_idx, s.req.prompt_tokens.len())
                                    == SeqPhase::Prefilling
                            });
                            let has_decode = active.iter().any(|s| {
                                seq_phase(s.prefill_idx, s.req.prompt_tokens.len()) == SeqPhase::Decoding
                            });
                            lane_state = lane::step(lane_state, lane::Event { has_prefill, has_decode });

                            if lane_state.chosen == Lane::Prefill {
                                let p_idx = lane::next_prefill_slot(
                                    &mut short_prefill_next,
                                    active.iter().map(|s| (s.prefill_idx, s.req.prompt_tokens.len())),
                                )
                                .expect("prefill lane has a pending prompt");
                                let target = compute_shared_prefix_target(p_idx, &active, &waiting);
                                if active[p_idx].encoded_images.is_empty()
                                    && !active[p_idx].req.images.is_empty()
                                {
                                    match r.encode_images(&active[p_idx].req.images) {
                                        Ok(enc) => active[p_idx].encoded_images = enc,
                                        Err(e) => {
                                            let msg = format!("{e:#}");
                                            let seq = active.remove(p_idx);
                                            let _ = seq.tx.send(StreamEvent::Error(msg));
                                            continue;
                                        }
                                    }
                                }
                                let seq = &active[p_idx];
                                let plen = seq.req.prompt_tokens.len();
                                let cur = seq.prefill_idx;
                                let max_prefill_chunk = r.scheduled_prefill_chunk(has_decode);
                                let captures_inline = r.captures_prefill_windows_inline();
                                let mut stop_at = target.unwrap_or(plen);
                                // Stop at a window block boundary when the runner leaves
                                // capture to the scheduler. The large prefill path captures
                                // crossed blocks internally.
                                if !captures_inline || stop_at.saturating_sub(cur) < 64 {
                                    let next_128 = ((cur / 128) + 1) * 128;
                                    if next_128 < plen && next_128 < stop_at {
                                        stop_at = next_128;
                                    }
                                }
                                let remaining = stop_at - cur;
                                // Split the first turn only on long prompts. A prompt that fits
                                // within two turns benefits from a full first pipeline wave.
                                let turn_limit = if cur == seq.cached_tokens
                                    && remaining >= 2 * max_prefill_chunk
                                {
                                    r.opening_prefill_chunk(max_prefill_chunk)
                                } else {
                                    max_prefill_chunk
                                };
                                let k = if r.supports_ragged_prefill()
                                    || (!captures_inline && max_prefill_chunk >= 64)
                                {
                                    remaining.min(turn_limit)
                                } else {
                                    choose_prefill_chunk(remaining, turn_limit)
                                };
                                let is_final = cur + k >= plen;
                                let next_tokens = if is_final {
                                    None
                                } else {
                                    let rem_after = stop_at.saturating_sub(cur + k);
                                    if captures_inline && rem_after >= 64 && max_prefill_chunk >= 64 {
                                        let next_k = choose_prefill_chunk(rem_after, max_prefill_chunk);
                                        Some(&seq.req.prompt_tokens[cur + k..cur + k + next_k])
                                    } else {
                                        None
                                    }
                                };
                                let temp = if is_final { seq.req.temperature } else { 0.0 };
                                let top_p = if is_final { seq.req.top_p } else { 1.0 };
                                let slot = crate::nums::count_i32(seq.seq_slot);
                                let hist = seq.engram_hist;
                                let trace_on = crate::trace_dump::is_trace_active();
                                let trace_t0 = if trace_on { Some(Instant::now()) } else { None };
                                let trace_cached = seq.cached_tokens;
                                let mut seq_rng = active[p_idx].rng_state;
                                let enc_imgs = if seq.encoded_images.is_empty() {
                                    None
                                } else {
                                    Some(seq.encoded_images.as_slice())
                                };
                                let cache_prompt = cur == 0
                                    && is_final
                                    && seq.req.images.is_empty()
                                    && r.can_cache_prompt_logits(plen);
                                let cached = if cache_prompt {
                                    r.sample_cached_prompt(
                                        crate::nums::idx_usize(slot),
                                        &seq.req.prompt_tokens,
                                        temp,
                                        top_p,
                                        &mut seq_rng,
                                    )
                                } else {
                                    Ok(None)
                                };
                                let reused_logits = matches!(cached, Ok(Some(_)));
                                let res = match cached {
                                    Ok(Some((token, hist))) => Ok((Some(token), hist)),
                                    Ok(None) => r.forward_real_prefill_chunk(
                                        slot,
                                        cur,
                                        &seq.req.prompt_tokens[cur..cur + k],
                                        next_tokens,
                                        hist,
                                        temp,
                                        top_p,
                                        is_final,
                                        plen,
                                        target,
                                        enc_imgs,
                                        &mut seq_rng,
                                    ),
                                    Err(error) => Err(error),
                                };
                                active[p_idx].rng_state = seq_rng;
                                if let Some(t0) = trace_t0 {
                                    let prefill_cnt = active
                                        .iter()
                                        .filter(|s| {
                                            seq_phase(s.prefill_idx, s.req.prompt_tokens.len())
                                                == SeqPhase::Prefilling
                                        })
                                        .count();
                                    let decode_cnt = active.len().saturating_sub(prefill_cnt);
                                    crate::trace_dump::record_engine_step(
                                        &crate::trace_dump::StepTraceEvent {
                                            dur_us: crate::nums::total_u64(t0.elapsed().as_micros()),
                                            kind: if k > 16 { "prefill_large" } else { "prefill_small" },
                                            active: active.len(),
                                            waiting: waiting.len(),
                                            decode_ready: decode_cnt,
                                            prefill_ready: prefill_cnt,
                                            batch: k,
                                            pos_max: cur + k,
                                            prompt_tokens: plen,
                                            cached_tokens: trace_cached,
                                            temps: vec![temp],
                                            dspark_synced: 0,
                                            dspark_emitted: 0,
                                            dspark_accepted: 0,
                                            dspark_skip_reason: None,
                                            draft_us: 0,
                                            verify_us: 0,
                                            rig_vram_free_mib: metrics_thread.rig_vram_free_mib().map(crate::nums::wide_f64),
                                        },
                                    );
                                }
                                match res {
                                    Ok((pred_tok_opt, new_hist)) => {
                                        let slot_u = active[p_idx].seq_slot;
                                        let new_pos = cur + k;
                                        active[p_idx].prefill_idx = new_pos;
                                        active[p_idx].pos = new_pos;
                                        active[p_idx].kv_dirty_end =
                                            active[p_idx].kv_dirty_end.max(new_pos);
                                        active[p_idx].engram_hist = new_hist;
                                        if reused_logits {
                                            active[p_idx].cached_tokens = plen;
                                        }
                                        if (!captures_inline || k <= 16)
                                            && new_pos.is_multiple_of(128) && new_pos < plen {
                                            let capture_mtp = prefill_block_has_dspark_seed(
                                                new_pos,
                                                plen,
                                                target,
                                                active[p_idx].cached_tokens,
                                                slot_dspark_synced[slot_u],
                                            );
                                            let _ = r.capture_prefill_window_block(
                                                slot_u,
                                                new_pos,
                                                capture_mtp,
                                            );
                                        }
                                        if target == Some(new_pos) && new_pos >= 64 {
                                            let snap_len = new_pos;
                                            let save_mtp = slot_dspark_synced[slot_u]
                                                || active[p_idx].cached_tokens == 0
                                                || snap_len.saturating_sub(active[p_idx].cached_tokens)
                                                    >= WINDOW_RING_CAP;
                                            let trace_ps_t0 = if crate::trace_dump::is_trace_active() {
                                                Some(Instant::now())
                                            } else {
                                                None
                                            };
                                            let _ = r.save_prefix_snapshot(
                                                slot_u,
                                                &active[p_idx].req.prompt_tokens[..snap_len],
                                                new_hist,
                                                save_mtp,
                                            );
                                            if let Some(t0) = trace_ps_t0 {
                                                crate::trace_dump::record_engine_step(
                                                    &crate::trace_dump::StepTraceEvent {
                                                        dur_us: crate::nums::total_u64(t0.elapsed().as_micros()),
                                                        kind: "prefix_save",
                                                        active: active.len(),
                                                        waiting: waiting.len(),
                                                        decode_ready: 0,
                                                        prefill_ready: 1,
                                                        batch: snap_len,
                                                        pos_max: snap_len,
                                                        prompt_tokens: plen,
                                                        cached_tokens: active[p_idx].cached_tokens,
                                                        temps: Vec::new(),
                                                        dspark_synced: usize::from(save_mtp),
                                                        dspark_emitted: 0,
                                                        dspark_accepted: 0,
                                                        dspark_skip_reason: None,
                                                        draft_us: 0,
                                                        verify_us: 0,
                                                        rig_vram_free_mib: None,
                                                    },
                                                );
                                            }
                                            for j in 0..active.len() {
                                                if j == p_idx {
                                                    continue;
                                                }
                                                let can_upgrade = active[j].prefill_idx < snap_len
                                                    && active[j].req.prompt_tokens.len() > snap_len
                                                    && active[j].req.prompt_tokens[..snap_len]
                                                        == active[p_idx].req.prompt_tokens[..snap_len];
                                                if can_upgrade {
                                                    let o_slot = active[j].seq_slot;
                                                    if let Ok(Some((rlen, rhist, dspark_ok))) =
                                                        r.restore_prefix_snapshot(
                                                            o_slot,
                                                            &active[j].req.prompt_tokens,
                                                        )
                                                    {
                                                        active[j].prefill_idx = rlen;
                                                        active[j].pos = rlen;
                                                        active[j].kv_dirty_end = rlen;
                                                        active[j].captured_win_blocks =
                                                            r.slot_total_win_blocks(o_slot);
                                                        active[j].engram_hist = rhist;
                                                        active[j].cached_tokens = rlen;
                                                        slot_dspark_synced[o_slot] = dspark_ok;
                                                    }
                                                }
                                            }
                                        }
                                        if is_final {
                                            let pred_tok = pred_tok_opt.expect(
                                                "final prefill chunk must return predicted token",
                                            );
                                            slot_dspark_synced[slot_u] = slot_dspark_synced[slot_u]
                                                || (reused_logits && r.has_dspark())
                                                || active[p_idx].cached_tokens == 0
                                                || plen.saturating_sub(active[p_idx].cached_tokens)
                                                    >= ds41::SLIDING_WINDOW;
                                            // Capture a trailing block ending exactly at `plen` when
                                            // `plen % 128 == 0` so decode-time WindowBlocks stay contiguous.
                                            let _ = r.capture_decode_window_blocks(
                                                slot_u,
                                                plen,
                                                plen,
                                                slot_dspark_synced[slot_u],
                                            );
                                            active[p_idx].captured_win_blocks =
                                                r.slot_total_win_blocks(slot_u);
                                            let save_tokens = (cache_prompt && !reused_logits
                                                && (!r.has_dspark() || slot_dspark_synced[slot_u]))
                                                .then(|| active[p_idx].req.prompt_tokens.clone());
                                            let _ = emit_rig_tokens_and_retire(
                                                &mut active,
                                                p_idx,
                                                &[pred_tok],
                                                &mut kv,
                                                &mut free_slots,
                                                &mut reserved_decode_blocks,
                                                &slot_dspark_synced,
                                                &slot_dspark_steps,
                                                &slot_dspark_accepted,
                                                &slot_dspark_us,
                                                &stats_tx_thread,
                                                &metrics_thread,
                                            );
                                            if let Some(tokens) = save_tokens
                                                && let Err(err) = r.save_prompt_logits(slot_u, &tokens, new_hist)
                                            {
                                                tracing::warn!(%err, "could not save short prompt snapshot");
                                            }
                                        }
                                    }
                                    Err(e) => {
                                        let msg = format!("{e:#}");
                                        error!(error = %msg, "GPU chunked prefill failed");
                                        for seq in active.drain(..) {
                                            kv.release_blocks(&seq.kv_blocks);
                                            reserved_decode_blocks = reserved_decode_blocks
                                                .saturating_sub(seq.reserved_decode_blocks);
                                            free_slots.push_back(seq.seq_slot);
                                            let _ = seq.tx.send(StreamEvent::Error(msg.clone()));
                                        }
                                    }
                                }
                                continue;
                            }

                            if lane_state.chosen == Lane::Decode {
                                let decode_indices: Vec<usize> = active
                                    .iter()
                                    .enumerate()
                                    .filter(|(_, s)| {
                                        seq_phase(s.prefill_idx, s.req.prompt_tokens.len())
                                            == SeqPhase::Decoding
                                    })
                                    .map(|(i, _)| i)
                                    .collect();

                                // Exact distribution-preserving fast path for one decoding stream
                                // (greedy when temperature <= 1e-4; probabilistic drafting + exact rejection
                                // sampling when temperature > 1e-4 per J-M-Recipes Card BR4!).
                                if decode_indices.len() == 1 && (r.has_dspark() || r.has_dfly2()) {
                                    let d_idx = decode_indices[0];
                                    let seq = &active[d_idx];
                                    let max_emit = seq.emit_limit();
                                    if (slot_dspark_synced[seq.seq_slot] || r.has_dfly2())
                                        && max_emit >= 2
                                        && seq.pos > 0
                                        && seq.pos + 6 < max_context_tokens
                                    {
                                        let slot_u = seq.seq_slot;
                                        let trace_t0 = if crate::trace_dump::is_trace_active() {
                                            Some(Instant::now())
                                        } else {
                                            None
                                        };
                                        let trace_pos = seq.pos;
                                        let trace_plen = seq.req.prompt_tokens.len();
                                        let trace_cached = seq.cached_tokens;
                                        let trace_temp = seq.req.temperature;
                                        let mut seq_rng = seq.rng_state;
                                        let lookup = (r.dspark_uses_prompt_lookup()
                                            && seq.generated >= 8)
                                            .then(|| {
                                                prompt_continuation(
                                                    &seq.req.prompt_tokens,
                                                    &seq.decoded_kv_tokens,
                                                    &seq.recent_output,
                                                )
                                            })
                                            .flatten();
                                        let res = r.forward_dspark_with_prompt_proposal(
                                            crate::nums::count_i32(slot_u),
                                            seq.pos,
                                            seq.last_token,
                                            seq.engram_hist,
                                            max_emit,
                                            seq.req.ignore_eos,
                                            seq.req.temperature,
                                            seq.req.top_p,
                                            &mut seq_rng,
                                            lookup,
                                        );
                                        active[d_idx].rng_state = seq_rng;
                                        match res {
                                            Ok((emitted, new_hist, n_acc, step_us)) => {
                                                if let Some(t0) = trace_t0 {
                                                    crate::trace_dump::record_engine_step(
                                                        &crate::trace_dump::StepTraceEvent {
                                                            dur_us: crate::nums::total_u64(t0.elapsed().as_micros()),
                                                            kind: if lookup.is_some() {
                                                                "decode_lookup_b1"
                                                            } else if r.has_dfly2() {
                                                                "decode_dfly2_b1"
                                                            } else {
                                                                "decode_dspark_b1"
                                                            },
                                                            active: active.len(),
                                                            waiting: waiting.len(),
                                                            decode_ready: 1,
                                                            prefill_ready: active.len().saturating_sub(1),
                                                            batch: 1,
                                                            pos_max: trace_pos,
                                                            prompt_tokens: trace_plen,
                                                            cached_tokens: trace_cached,
                                                            temps: vec![trace_temp],
                                                            dspark_synced: 1,
                                                            dspark_emitted: emitted.len(),
                                                            dspark_accepted: n_acc,
                                                            dspark_skip_reason: None,
                                                            draft_us: step_us[0],
                                                            verify_us: step_us[1],
                                                            rig_vram_free_mib: metrics_thread.rig_vram_free_mib().map(crate::nums::wide_f64),
                                                        },
                                                    );
                                                }
                                                let prev_pos = active[d_idx].pos;
                                                let tok_cur = active[d_idx].last_token;
                                                record_speculative_kv_tokens(
                                                    &mut active[d_idx].decoded_kv_tokens,
                                                    tok_cur,
                                                    &emitted,
                                                );
                                                active[d_idx].pos = prev_pos + emitted.len();
                                                active[d_idx].kv_dirty_end = active[d_idx]
                                                    .kv_dirty_end
                                                    .max(prev_pos + 1 + ds41::DSPARK_BLOCK_SIZE);
                                                active[d_idx].engram_hist = new_hist;
                                                if lookup.is_some() {
                                                    tracing::debug!(target: "ds_prompt_lookup", accepted = n_acc, emitted = emitted.len(), "verified prompt continuation");
                                                } else {
                                                    slot_dspark_steps[slot_u] += 1;
                                                    slot_dspark_accepted[slot_u] += n_acc;
                                                    slot_dspark_us[slot_u][0] += step_us[0];
                                                    slot_dspark_us[slot_u][1] += step_us[1];
                                                    slot_dspark_us[slot_u][2] += step_us[2];
                                                }
                                                let post_snap = emit_rig_tokens_and_retire(
                                                    &mut active,
                                                    d_idx,
                                                    &emitted,
                                                    &mut kv,
                                                    &mut free_slots,
                                                    &mut reserved_decode_blocks,
                                                    &slot_dspark_synced,
                                                    &slot_dspark_steps,
                                                    &slot_dspark_accepted,
                                                    &slot_dspark_us,
                                                    &stats_tx_thread,
                                                    &metrics_thread,
                                                );
                                                if let Some(snap) = post_snap {
                                                    save_completed_decode_snapshot(
                                                        r,
                                                        &snap,
                                                        active.len(),
                                                        waiting.len(),
                                                    );
                                                } else if active
                                                    .get(d_idx)
                                                    .is_some_and(|s| s.seq_slot == slot_u)
                                                {
                                                    let seq = &mut active[d_idx];
                                                    let _ = r.capture_decode_window_blocks(
                                                        slot_u,
                                                        seq.pos,
                                                        seq.kv_dirty_end,
                                                        slot_dspark_synced[slot_u],
                                                    );
                                                    seq.captured_win_blocks =
                                                        r.slot_total_win_blocks(slot_u);
                                                }
                                            }
                                            Err(e) => {
                                                let msg = format!("{e:#}");
                                                error!(error = %msg, "GPU speculative decode step failed");
                                                for seq in active.drain(..) {
                                                    kv.release_blocks(&seq.kv_blocks);
                                                    reserved_decode_blocks = reserved_decode_blocks
                                                        .saturating_sub(seq.reserved_decode_blocks);
                                                    free_slots.push_back(seq.seq_slot);
                                                    let _ = seq.tx.send(StreamEvent::Error(msg.clone()));
                                                }
                                            }
                                        }
                                        continue;
                                    }
                                }

                                let pair_lookups: [Option<[u32; 5]>; 2] =
                                    if decode_indices.len() == 2
                                        && !has_prefill
                                        && r.dspark_uses_prompt_lookup()
                                    {
                                        [decode_indices[0], decode_indices[1]].map(|idx| {
                                            let seq = &active[idx];
                                            (seq.generated >= 8)
                                                .then(|| {
                                                    prompt_continuation(
                                                        &seq.req.prompt_tokens,
                                                        &seq.decoded_kv_tokens,
                                                        &seq.recent_output,
                                                    )
                                                })
                                                .flatten()
                                        })
                                    } else {
                                        [None, None]
                                    };
                                let both_pair_lookup =
                                    pair_lookups[0].is_some() && pair_lookups[1].is_some();
                                let pair_proposals = r.gguf_verify_proposals();
                                let verify_pair = decode_indices.len() == 2
                                    && !has_prefill
                                    && pair_proposals.is_some_and(|proposals| {
                                        let windows = [decode_indices[0], decode_indices[1]]
                                            .map(|idx| slot_pair_window[active[idx].seq_slot]);
                                        r.gguf_pair_verify_enabled(windows, both_pair_lookup)
                                            && decode_indices.iter().all(|&idx| {
                                                let seq = &active[idx];
                                                slot_dspark_synced[seq.seq_slot]
                                                    && seq.emit_limit() >= 2
                                                    && seq.pos > 0
                                                    && seq.pos + proposals + 1 < max_context_tokens
                                            })
                                    });
                                if (2..=8).contains(&decode_indices.len()) && !verify_pair {
                                    let prefill_ready = active.len() - decode_indices.len();
                                    let rows = decode_indices.iter().map(|&idx| {
                                        let seq = &active[idx];
                                        GgufDecodeRow {
                                            token: seq.last_token,
                                            position: crate::nums::count_i32(seq.pos),
                                            slot: seq.seq_slot,
                                            history: seq.engram_hist,
                                            temperature: seq.req.temperature,
                                            top_p: seq.req.top_p,
                                            rng_state: seq.rng_state,
                                        }
                                    }).collect();
                                    let trace_on = crate::trace_dump::is_trace_active();
                                    let r_has_dspark = r.has_dspark();
                                    let mut last_completion = Instant::now();
                                    let mut finished_snaps: Vec<PostDecodeSnapshot> = Vec::new();
                                    let result = r.run_gguf_decode_microbatches(rows, |batch, output| {
                                        if trace_on {
                                            crate::trace_dump::record_engine_step(
                                                &crate::trace_dump::StepTraceEvent {
                                                    dur_us: crate::nums::total_u64(last_completion.elapsed().as_micros()),
                                                    kind: "decode_pipelined",
                                                    active: active.len(),
                                                    waiting: waiting.len(),
                                                    decode_ready: active.len() - prefill_ready,
                                                    prefill_ready,
                                                    batch: batch.len(),
                                                    pos_max: batch.iter().map(|row| crate::nums::idx_usize(row.position)).max().unwrap_or(0),
                                                    prompt_tokens: 0,
                                                    cached_tokens: 0,
                                                    temps: batch.iter().map(|row| row.temperature).collect(),
                                                    dspark_synced: 0,
                                                    dspark_emitted: 0,
                                                    dspark_accepted: 0,
                                                    dspark_skip_reason: Some("pipelined"),
                                                    draft_us: 0,
                                                    verify_us: 0,
                                                    rig_vram_free_mib: metrics_thread.rig_vram_free_mib().map(crate::nums::wide_f64),
                                                },
                                            );
                                            last_completion = Instant::now();
                                        }
                                        let before = active.len();
                                        let mut need_win_capture = false;
                                        let mut reprobe_pair = false;
                                        let is_pair_decode = before - prefill_ready == 2;
                                        for (row, &token) in batch.iter_mut().zip(output) {
                                            let idx = active.iter().position(|seq| seq.seq_slot == row.slot)
                                                .expect("decode slot remains active until its microbatch finishes");
                                            let consumed_tok = row.token;
                                            let cid = engram_hasher_for_thread.as_deref()
                                                .map_or(pad_cid, |hasher| hasher.compress_id(consumed_tok));
                                            row.history.rotate_left(1);
                                            row.history[2] = cid;
                                            row.position += 1;
                                            let seq = &mut active[idx];
                                            seq.engram_hist = row.history;
                                            seq.pos = crate::nums::idx_usize(row.position);
                                            seq.decoded_kv_tokens.push(consumed_tok);
                                            seq.kv_dirty_end = seq.kv_dirty_end.max(seq.pos);
                                            seq.rng_state = row.rng_state;
                                            if r_has_dspark
                                                && !slot_dspark_synced[row.slot]
                                                && seq.pos.saturating_sub(seq.cached_tokens)
                                                    >= WINDOW_RING_CAP
                                            {
                                                slot_dspark_synced[row.slot] = true;
                                            }
                                            let snap = emit_rig_tokens_and_retire(
                                                &mut active,
                                                idx,
                                                &[token],
                                                &mut kv,
                                                &mut free_slots,
                                                &mut reserved_decode_blocks,
                                                &slot_dspark_synced,
                                                &slot_dspark_steps,
                                                &slot_dspark_accepted,
                                                &slot_dspark_us,
                                                &stats_tx_thread,
                                                &metrics_thread,
                                            );
                                            let alive = active
                                                .get(idx)
                                                .is_some_and(|s| s.seq_slot == row.slot);
                                            // The emitted token, which the thinking budget may
                                            // have replaced with </think>, is the row's next input.
                                            let token = if alive { active[idx].last_token } else { token };
                                            row.token = token;
                                            let window = &mut slot_pair_window[row.slot];
                                            let woke = if token == ds41::THINK_END_TOKEN_ID {
                                                window.on_think_end()
                                            } else {
                                                window.on_ar_token()
                                            };
                                            if is_pair_decode && woke {
                                                reprobe_pair = true;
                                            }
                                            if let Some(snap) = snap {
                                                finished_snaps.push(snap);
                                            } else if alive
                                                && pipeline_needs_window_capture(
                                                    active[idx].pos,
                                                    active[idx].captured_win_blocks,
                                                )
                                            {
                                                need_win_capture = true;
                                            }
                                        }
                                        !need_win_capture
                                            && !reprobe_pair
                                            && !has_prefill
                                            && active.len() == before
                                            && submit_rx.is_empty()
                                            && !submit_rx.is_disconnected()
                                            && active.iter().all(|seq| !seq.tx.is_disconnected())
                                    });
                                    match result {
                                        Ok(()) => {
                                            for seq in &mut active {
                                                if seq_phase(
                                                    seq.prefill_idx,
                                                    seq.req.prompt_tokens.len(),
                                                ) == SeqPhase::Decoding
                                                {
                                                    let _ = r.capture_decode_window_blocks(
                                                        seq.seq_slot,
                                                        seq.pos,
                                                        seq.kv_dirty_end,
                                                        slot_dspark_synced[seq.seq_slot],
                                                    );
                                                    seq.captured_win_blocks =
                                                        r.slot_total_win_blocks(seq.seq_slot);
                                                }
                                            }
                                            for snap in finished_snaps {
                                                save_completed_decode_snapshot(
                                                    r,
                                                    &snap,
                                                    active.len(),
                                                    waiting.len(),
                                                );
                                            }
                                        }
                                        Err(err) => {
                                            let msg = format!("{err:#}");
                                            error!(error = %msg, "GPU pipelined decode failed");
                                            for seq in active.drain(..) {
                                                kv.release_blocks(&seq.kv_blocks);
                                                reserved_decode_blocks = reserved_decode_blocks
                                                    .saturating_sub(seq.reserved_decode_blocks);
                                                free_slots.push_back(seq.seq_slot);
                                                let _ = seq.tx.send(StreamEvent::Error(msg.clone()));
                                            }
                                        }
                                    }
                                    continue;
                                }

                                if verify_pair {
                                    let nb = decode_indices.len();
                                    let mut batch_items: Vec<DsparkBatchItem> = decode_indices
                                        .iter()
                                        .enumerate()
                                        .map(|(bi, &idx)| {
                                            let s = &active[idx];
                                            DsparkBatchItem {
                                                seq_slot: crate::nums::count_i32(s.seq_slot),
                                                pos: s.pos,
                                                tok_cur: s.last_token,
                                                init_hist: s.engram_hist,
                                                max_emit: s.emit_limit(),
                                                ignore_eos: s.req.ignore_eos,
                                                temperature: s.req.temperature,
                                                top_p: s.req.top_p,
                                                rng_state: s.rng_state,
                                                prompt_draft: pair_lookups[bi],
                                            }
                                        })
                                        .collect();
                                    let trace_t0 = if crate::trace_dump::is_trace_active() {
                                        Some(Instant::now())
                                    } else {
                                        None
                                    };
                                    let trace_temps: Vec<f32> = if trace_t0.is_some() {
                                        batch_items.iter().map(|b| b.temperature).collect()
                                    } else {
                                        Vec::new()
                                    };
                                    let trace_pos_max =
                                        batch_items.iter().map(|b| b.pos).max().unwrap_or(0);
                                    match r.forward_real_dspark_decode_batch(&mut batch_items) {
                                        Ok(batch_out) => {
                                            for (bi, &d_idx) in decode_indices.iter().enumerate() {
                                                active[d_idx].rng_state = batch_items[bi].rng_state;
                                            }
                                            if let Some(t0) = trace_t0 {
                                                let tot_emit: usize =
                                                    batch_out.iter().map(|r| r.0.len()).sum();
                                                let tot_acc: usize =
                                                    batch_out.iter().map(|r| r.2).sum();
                                                let (d_us, v_us) = batch_out
                                                    .first()
                                                    .map_or((0, 0), |r| (r.3[0], r.3[1]));
                                                crate::trace_dump::record_engine_step(
                                                    &crate::trace_dump::StepTraceEvent {
                                                        dur_us: crate::nums::total_u64(t0.elapsed().as_micros()),
                                                        kind: if both_pair_lookup {
                                                            "decode_lookup_b2"
                                                        } else {
                                                            "decode_dspark_b2"
                                                        },
                                                        active: active.len(),
                                                        waiting: waiting.len(),
                                                        decode_ready: nb,
                                                        prefill_ready: active.len().saturating_sub(nb),
                                                        batch: nb,
                                                        pos_max: trace_pos_max,
                                                        prompt_tokens: 0,
                                                        cached_tokens: 0,
                                                        temps: trace_temps,
                                                        dspark_synced: nb,
                                                        dspark_emitted: tot_emit,
                                                        dspark_accepted: tot_acc,
                                                        dspark_skip_reason: None,
                                                        draft_us: d_us,
                                                        verify_us: v_us,
                                                        rig_vram_free_mib: metrics_thread.rig_vram_free_mib().map(crate::nums::wide_f64),
                                                    },
                                                );
                                            }
                                            // Retire in descending index order so removals never shift lower indices!
                                            let mut finished_snaps: Vec<PostDecodeSnapshot> =
                                                Vec::new();
                                            let mut surviving_slots: Vec<usize> = Vec::new();
                                            for bi in (0..nb).rev() {
                                                let d_idx = decode_indices[bi];
                                                let slot_u = active[d_idx].seq_slot;
                                                let (ref emitted, new_hist, n_acc, step_us) =
                                                    batch_out[bi];
                                                let prev_pos = active[d_idx].pos;
                                                let tok_cur = active[d_idx].last_token;
                                                record_speculative_kv_tokens(
                                                    &mut active[d_idx].decoded_kv_tokens,
                                                    tok_cur,
                                                    emitted,
                                                );
                                                active[d_idx].pos = prev_pos + emitted.len();
                                                active[d_idx].kv_dirty_end = active[d_idx]
                                                    .kv_dirty_end
                                                    .max(prev_pos + 1 + ds41::DSPARK_BLOCK_SIZE);
                                                active[d_idx].engram_hist = new_hist;
                                                if batch_items[bi].prompt_draft.is_some() {
                                                    tracing::debug!(
                                                        target: "ds_prompt_lookup",
                                                        accepted = n_acc,
                                                        emitted = emitted.len(),
                                                        "verified paired prompt continuation"
                                                    );
                                                } else {
                                                    slot_dspark_steps[slot_u] += 1;
                                                    slot_dspark_accepted[slot_u] += n_acc;
                                                    slot_dspark_us[slot_u][0] += step_us[0];
                                                    slot_dspark_us[slot_u][1] += step_us[1];
                                                    slot_dspark_us[slot_u][2] += step_us[2];
                                                    slot_pair_window[slot_u].record_step(n_acc);
                                                }
                                                if emitted.contains(&ds41::THINK_END_TOKEN_ID) {
                                                    slot_pair_window[slot_u].on_think_end();
                                                }
                                                if let Some(snap) = emit_rig_tokens_and_retire(
                                                    &mut active,
                                                    d_idx,
                                                    emitted,
                                                    &mut kv,
                                                    &mut free_slots,
                                                    &mut reserved_decode_blocks,
                                                    &slot_dspark_synced,
                                                    &slot_dspark_steps,
                                                    &slot_dspark_accepted,
                                                    &slot_dspark_us,
                                                    &stats_tx_thread,
                                                    &metrics_thread,
                                                ) {
                                                    finished_snaps.push(snap);
                                                } else if active
                                                    .get(d_idx)
                                                    .is_some_and(|s| s.seq_slot == slot_u)
                                                {
                                                    surviving_slots.push(slot_u);
                                                }
                                            }
                                            if let Some(proposals) = pair_proposals
                                                && batch_items.len() == 2
                                                && batch_items
                                                    .iter()
                                                    .all(|it| it.prompt_draft.is_none())
                                            {
                                                let s0 = crate::nums::idx_usize(batch_items[0].seq_slot);
                                                let s1 = crate::nums::idx_usize(batch_items[1].seq_slot);
                                                if s0 != s1 {
                                                    let mut w0 = slot_pair_window[s0];
                                                    let mut w1 = slot_pair_window[s1];
                                                    crate::lane::finish_pair_draft_step(
                                                        proposals, &mut w0, &mut w1,
                                                    );
                                                    slot_pair_window[s0] = w0;
                                                    slot_pair_window[s1] = w1;
                                                }
                                            }
                                            for slot_u in surviving_slots {
                                                if let Some(seq) =
                                                    active.iter_mut().find(|s| s.seq_slot == slot_u)
                                                {
                                                    let _ = r.capture_decode_window_blocks(
                                                        slot_u,
                                                        seq.pos,
                                                        seq.kv_dirty_end,
                                                        slot_dspark_synced[slot_u],
                                                    );
                                                    seq.captured_win_blocks =
                                                        r.slot_total_win_blocks(slot_u);
                                                }
                                            }
                                            for snap in finished_snaps {
                                                save_completed_decode_snapshot(
                                                    r,
                                                    &snap,
                                                    active.len(),
                                                    waiting.len(),
                                                );
                                            }
                                        }
                                        Err(e) => {
                                            let msg = format!("{e:#}");
                                            error!(
                                                error = %msg,
                                                "GPU batched DSpark decode step failed"
                                            );
                                            for seq in active.drain(..) {
                                                kv.release_blocks(&seq.kv_blocks);
                                                reserved_decode_blocks = reserved_decode_blocks
                                                    .saturating_sub(seq.reserved_decode_blocks);
                                                free_slots.push_back(seq.seq_slot);
                                                let _ =
                                                    seq.tx.send(StreamEvent::Error(msg.clone()));
                                            }
                                        }
                                    }
                                    continue;
                                }

                                // Batched decode step for all ready decoding sequences
                                let nb = decode_indices.len();
                                let trace_on = crate::trace_dump::is_trace_active();
                                let trace_t0 = if trace_on { Some(Instant::now()) } else { None };
                                let trace_dspark_synced = decode_indices
                                    .iter()
                                    .filter(|&&idx| slot_dspark_synced[active[idx].seq_slot])
                                    .count();
                                let trace_skip_reason: Option<&'static str> = if !trace_on {
                                    None
                                } else if !r.has_dspark() {
                                    Some("no_dspark")
                                } else if nb > 3 {
                                    Some("batch_gt_3")
                                } else if trace_dspark_synced < nb {
                                    Some("not_synced")
                                } else {
                                    Some("max_emit_or_ctx_guard")
                                };
                                let mut batch_tids = step_arena.new_vec_with_capacity::<u32>(nb);
                                let mut batch_pos = step_arena.new_vec_with_capacity::<i32>(nb);
                                let mut batch_slots = step_arena.new_vec_with_capacity::<i32>(nb);
                                let mut batch_hist =
                                    step_arena.new_vec_with_capacity::<[i64; 3]>(nb);
                                let mut batch_temps = step_arena.new_vec_with_capacity::<f32>(nb);
                                let mut batch_top_ps = step_arena.new_vec_with_capacity::<f32>(nb);
                                let mut batch_rngs = step_arena.new_vec_with_capacity::<u64>(nb);
                                for &idx in &decode_indices {
                                    let seq = &active[idx];
                                    batch_tids.push(seq.last_token);
                                    batch_pos.push(crate::nums::count_i32(seq.pos));
                                    batch_slots.push(crate::nums::count_i32(seq.seq_slot));
                                    batch_hist.push(seq.engram_hist);
                                    batch_temps.push(seq.req.temperature);
                                    batch_top_ps.push(seq.req.top_p);
                                    batch_rngs.push(seq.rng_state);
                                    // overlap_dspark_seed runs for b in {1, 2, 3, 4, 6, 12, 15} behind LM head!
                                    if !r.has_dspark() || nb > 4 {
                                        slot_dspark_synced[seq.seq_slot] = false;
                                    }
                                }
                                let res = r.forward_real_step_per_seq_rng(
                                    &batch_tids,
                                    &batch_pos,
                                    &batch_slots,
                                    &batch_hist,
                                    &batch_temps,
                                    &batch_top_ps,
                                    &mut batch_rngs,
                                );
                                if let Some(t0) = trace_t0 {
                                    crate::trace_dump::record_engine_step(
                                        &crate::trace_dump::StepTraceEvent {
                                            dur_us: crate::nums::total_u64(t0.elapsed().as_micros()),
                                            kind: "decode_batched",
                                            active: active.len(),
                                            waiting: waiting.len(),
                                            decode_ready: nb,
                                            prefill_ready: active.len().saturating_sub(nb),
                                            batch: nb,
                                            pos_max: crate::nums::idx_usize(batch_pos.iter().copied().max().unwrap_or(0)),
                                            prompt_tokens: 0,
                                            cached_tokens: 0,
                                            temps: batch_temps.to_vec(),
                                            dspark_synced: trace_dspark_synced,
                                            dspark_emitted: 0,
                                            dspark_accepted: 0,
                                            dspark_skip_reason: trace_skip_reason,
                                            draft_us: 0,
                                            verify_us: 0,
                                            rig_vram_free_mib: metrics_thread.rig_vram_free_mib().map(crate::nums::wide_f64),
                                        },
                                    );
                                }
                                match res {
                                    Ok(toks) => {
                                        for (bi, &idx) in decode_indices.iter().enumerate() {
                                            let consumed_tok = batch_tids[bi];
                                            let cid = engram_hasher_for_thread
                                                .as_deref()
                                                .map_or(pad_cid, |h| h.compress_id(consumed_tok));
                                            let seq = &mut active[idx];
                                            seq.engram_hist[0] = seq.engram_hist[1];
                                            seq.engram_hist[1] = seq.engram_hist[2];
                                            seq.engram_hist[2] = cid;
                                            seq.pos += 1;
                                            seq.decoded_kv_tokens.push(consumed_tok);
                                            seq.kv_dirty_end = seq.kv_dirty_end.max(seq.pos);
                                            seq.rng_state = batch_rngs[bi];
                                            if r.has_dspark()
                                                && nb <= 4
                                                && !slot_dspark_synced[seq.seq_slot]
                                                && seq.pos.saturating_sub(seq.cached_tokens)
                                                    >= WINDOW_RING_CAP
                                            {
                                                slot_dspark_synced[seq.seq_slot] = true;
                                            }
                                        }
                                        drop(batch_tids);
                                        drop(batch_pos);
                                        drop(batch_slots);
                                        drop(batch_hist);
                                        drop(batch_temps);
                                        drop(batch_top_ps);
                                        drop(batch_rngs);
                                        step_arena.reset();
                                        // Emit & retire in reverse active index order so swap_remove is safe!
                                        let mut finished_snaps: Vec<PostDecodeSnapshot> =
                                            Vec::new();
                                        let mut surviving_slots: Vec<usize> = Vec::new();
                                        for (bi, &idx) in decode_indices.iter().enumerate().rev() {
                                            let slot_u = active[idx].seq_slot;
                                            if let Some(snap) = emit_rig_tokens_and_retire(
                                                &mut active,
                                                idx,
                                                &[toks[bi]],
                                                &mut kv,
                                                &mut free_slots,
                                                &mut reserved_decode_blocks,
                                                &slot_dspark_synced,
                                                &slot_dspark_steps,
                                                &slot_dspark_accepted,
                                                &slot_dspark_us,
                                                &stats_tx_thread,
                                                &metrics_thread,
                                            ) {
                                                finished_snaps.push(snap);
                                            } else if active
                                                .get(idx)
                                                .is_some_and(|s| s.seq_slot == slot_u)
                                            {
                                                surviving_slots.push(slot_u);
                                            }
                                        }
                                        for slot_u in surviving_slots {
                                            if let Some(seq) =
                                                active.iter_mut().find(|s| s.seq_slot == slot_u)
                                            {
                                                let _ = r.capture_decode_window_blocks(
                                                    slot_u,
                                                    seq.pos,
                                                    seq.kv_dirty_end,
                                                    slot_dspark_synced[slot_u],
                                                );
                                                seq.captured_win_blocks =
                                                    r.slot_total_win_blocks(slot_u);
                                            }
                                        }
                                        for snap in finished_snaps {
                                            save_completed_decode_snapshot(
                                                r,
                                                &snap,
                                                active.len(),
                                                waiting.len(),
                                            );
                                        }
                                    }
                                    Err(e) => {
                                        let msg = format!("{e:#}");
                                        error!(error = %msg, "GPU batched decode step failed");
                                        for seq in active.drain(..) {
                                            kv.release_blocks(&seq.kv_blocks);
                                            reserved_decode_blocks = reserved_decode_blocks
                                                .saturating_sub(seq.reserved_decode_blocks);
                                            free_slots.push_back(seq.seq_slot);
                                            let _ = seq.tx.send(StreamEvent::Error(msg.clone()));
                                        }
                                        drop(batch_tids);
                                        drop(batch_pos);
                                        drop(batch_slots);
                                        drop(batch_hist);
                                        drop(batch_temps);
                                        drop(batch_top_ps);
                                        drop(batch_rngs);
                                        step_arena.reset();
                                    }
                                }
                                continue;
                            }
                        }

                    // Build batch arrays inside O(1)-reset StepArena (std::alloc::Allocator)
                    let mut batch_tids = step_arena.new_vec_with_capacity::<u32>(active.len());
                    let mut batch_pos = step_arena.new_vec_with_capacity::<i32>(active.len());
                    let mut batch_slots = step_arena.new_vec_with_capacity::<i32>(active.len());
                    let mut batch_hist = step_arena.new_vec_with_capacity::<[i64; 3]>(active.len());
                    let mut batch_temps = step_arena.new_vec_with_capacity::<f32>(active.len());
                    let mut batch_top_ps = step_arena.new_vec_with_capacity::<f32>(active.len());
                    let mut batch_rngs = step_arena.new_vec_with_capacity::<u64>(active.len());
                    for seq in &active {
                        let tok = if mode == EngineMode::RigFull
                            && seq_phase(seq.prefill_idx, seq.req.prompt_tokens.len())
                                == SeqPhase::Prefilling
                        {
                            seq.req.prompt_tokens[seq.prefill_idx]
                        } else {
                            seq.last_token
                        };
                        batch_tids.push(tok);
                        batch_pos.push(crate::nums::count_i32(seq.pos));
                        batch_slots.push(crate::nums::count_i32(seq.seq_slot));
                        batch_hist.push(seq.engram_hist);
                        batch_rngs.push(seq.rng_state);
                        if seq.prefill_idx + 1 >= seq.req.prompt_tokens.len() {
                            batch_temps.push(seq.req.temperature);
                            batch_top_ps.push(seq.req.top_p);
                        } else {
                            batch_temps.push(0.0);
                            batch_top_ps.push(1.0);
                        }
                    }

                    // Run real sm_86 GPU step when runner is loaded!
                    let gpu_tokens = if let Some(ref mut r) = runner {
                        let res = if mode == EngineMode::RigFull {
                            r.forward_real_step_per_seq_rng(
                                &batch_tids,
                                &batch_pos,
                                &batch_slots,
                                &batch_hist,
                                &batch_temps,
                                &batch_top_ps,
                                &mut batch_rngs,
                            )
                        } else {
                            r.forward_step(&batch_tids, &batch_pos)
                        };
                        match res {
                            Ok(toks) => Some(toks),
                            Err(e) => {
                                let msg = format!("{e:#}");
                                error!(error = %msg, "GPU forward step failed");
                                for seq in active.drain(..) {
                                    kv.release_blocks(&seq.kv_blocks);
                                    reserved_decode_blocks =
                                        reserved_decode_blocks.saturating_sub(seq.reserved_decode_blocks);
                                    free_slots.push_back(seq.seq_slot);
                                    let _ = seq.tx.send(StreamEvent::Error(msg.clone()));
                                }
                                drop(batch_tids);
                                drop(batch_pos);
                                drop(batch_slots);
                                drop(batch_hist);
                                drop(batch_temps);
                                drop(batch_top_ps);
                                drop(batch_rngs);
                                step_arena.reset();
                                continue;
                            }
                        }
                    } else {
                        None
                    };

                    // Update Engram compressed lookback histories + per-seq RNG states
                    for (idx, seq) in active.iter_mut().enumerate() {
                        if mode == EngineMode::RigFull {
                            let consumed_tok = batch_tids[idx];
                            let cid = engram_hasher_for_thread
                                .as_deref()
                                .map_or(pad_cid, |h| h.compress_id(consumed_tok));
                            seq.engram_hist[0] = seq.engram_hist[1];
                            seq.engram_hist[1] = seq.engram_hist[2];
                            seq.engram_hist[2] = cid;
                            seq.rng_state = batch_rngs[idx];
                        }
                    }

                    drop(batch_tids);
                    drop(batch_pos);
                    drop(batch_slots);
                    drop(batch_hist);
                    drop(batch_temps);
                    drop(batch_top_ps);
                    drop(batch_rngs);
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
                        Some(&stats_tx_thread),
                        Some(&metrics_thread),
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
                stats_tx,
                metrics,
                join: Some(join),
            }),
            mode,
            model_name: "deepseek-ai/DeepSeek-V4.1-Flash-1017".to_string(),
            max_num_seqs: max_batch,
            max_context_tokens,
        })
    }

    /// Checks a request against this engine's context window.
    ///
    /// # Errors
    ///
    /// Returns a client-facing message when the request does not fit.
    pub fn validate_admission_bounds(
        &self,
        prompt_tokens: usize,
        max_output_tokens: usize,
    ) -> std::result::Result<(), String> {
        validate_admission_bounds_for_limit(
            self.actual_max_context_tokens(),
            prompt_tokens,
            max_output_tokens,
        )
    }

    /// Validates and queues a request, returning its event stream.
    ///
    /// # Errors
    ///
    /// Returns an error when the request exceeds the context window or the scheduler has shut
    /// down.
    pub fn submit(
        &self,
        req: GenerationRequest,
    ) -> Result<flume::Receiver<StreamEvent>> {
        if let Err(msg) =
            self.validate_admission_bounds(req.prompt_tokens.len(), req.max_output_tokens)
        {
            self.core.metrics.record_admission_rejection(&msg);
            anyhow::bail!(msg);
        }
        let (tx, rx) = flume::unbounded();
        self.core
            .submit_tx
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("engine scheduler shut down"))?
            .send(PendingJob {
                req,
                tx,
                queued_at: Instant::now(),
            })
            .map_err(|_| anyhow::anyhow!("engine scheduler shut down"))?;
        Ok(rx)
    }
}

fn build_coding_agent_chunks(req: &GenerationRequest) -> VecDeque<String> {
    let max_output_tokens = req.max_output_tokens;
    let mut chunks = VecDeque::new();
    if req.thinking_enabled {
        chunks.push_back("Analyzing the Rust workspace and server60 kernel layout. ".into());
        chunks.push_back("Verifying arena allocator lifetimes and zero-copy UVA staging.\n".into());
        chunks.push_back("</think>".into());
    }
    if req.has_tools {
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

/// Extra KV positions reserved past a request's last token: speculative verification writes
/// draft positions before it knows which are accepted.
const SPECULATIVE_KV_SLACK_TOKENS: usize = 64;

/// Host memory that must hold a slot's KV before a request runs in it.
pub(crate) trait SlotKvHost {
    /// Make positions `0..tokens` of `slot` usable by the GPUs. Slots outside `busy_slots`
    /// hold no running request, so their rows may be released to make room.
    ///
    /// Returns `Ok(false)` when host RAM cannot hold the rows yet.
    ///
    /// # Errors
    /// Returns an error when pinning or releasing host memory fails.
    fn reserve_slot_kv(&mut self, slot: usize, tokens: usize, busy_slots: &[usize]) -> Result<bool>;
}

fn effective_output_budget(mode: EngineMode, req: &GenerationRequest) -> usize {
    match mode {
        EngineMode::Mock => {
            let scripted_len = build_coding_agent_chunks(req).len();
            scripted_len.min(req.max_output_tokens)
        }
        EngineMode::RigFull | EngineMode::RigProbe => req.max_output_tokens,
    }
}

#[cfg(test)]
#[expect(
    clippy::too_many_arguments,
    reason = "test entry point mirroring admit_waiting_sequences_with_limit"
)]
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
    admit_waiting_sequences_with_limit(
        waiting,
        active,
        kv,
        free_slots,
        reserved_decode_blocks,
        max_batch,
        mode,
        actual_max_context_tokens(mode),
        pad_cid,
        None,
        None,
    );
}

#[expect(
    clippy::too_many_arguments,
    reason = "scheduler state is passed as separate borrows of the engine loop's locals"
)]
#[expect(
    clippy::too_many_lines,
    reason = "two-pass admission (classify, then allocate) kept together with its invariants"
)]
fn admit_waiting_sequences_with_limit(
    waiting: &mut VecDeque<PendingJob>,
    active: &mut Vec<ActiveSeq>,
    kv: &mut PagedKvAllocator,
    free_slots: &mut VecDeque<usize>,
    reserved_decode_blocks: &mut usize,
    max_batch: usize,
    mode: EngineMode,
    max_ctx: Option<usize>,
    pad_cid: i64,
    tokenizer: Option<&Arc<DeepSeekTokenizer>>,
    mut host_kv: Option<&mut dyn SlotKvHost>,
) {
    // Pass 1: Classify waiting jobs independently of slot/block availability so impossible
    // requests reject immediately and zero-output requests complete without scheduling a
    // decode row (preventing e.g. probe pos=8192 from failing a batch or HOL blocking).
    let mut ready = VecDeque::with_capacity(waiting.len());
    while let Some(job) = waiting.pop_front() {
        if job.tx.is_disconnected() {
            continue;
        }
        if let Err(msg) = validate_admission_bounds_for_limit(
            max_ctx,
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
        if job.tx.is_disconnected() {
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
        if let Some(host) = host_kv.as_deref_mut() {
            let busy: Vec<usize> = active.iter().map(|seq| seq.seq_slot).collect();
            let kv_tokens = total_tokens.saturating_add(SPECULATIVE_KV_SLACK_TOKENS);
            let reserved = host.reserve_slot_kv(seq_slot, kv_tokens, &busy);
            if !matches!(reserved, Ok(true)) {
                free_slots.push_front(seq_slot);
                kv.release_blocks(&blocks);
                match reserved {
                    Ok(_) if !active.is_empty() => deferred.push_back(job),
                    Ok(_) => {
                        let _ = job.tx.send(StreamEvent::Error(format!(
                            "host RAM cannot hold the KV for {total_tokens} tokens, even after releasing idle slots and prefix snapshots"
                        )));
                    }
                    Err(error) => {
                        let _ = job
                            .tx
                            .send(StreamEvent::Error(format!("could not reserve host KV: {error:#}")));
                    }
                }
                continue;
            }
        }

        *reserved_decode_blocks += decode_blocks_needed;
        let last_tok = *job.req.prompt_tokens.first().unwrap_or(&ds41::BOS_TOKEN_ID);
        let scripted = if matches!(mode, EngineMode::Mock | EngineMode::RigProbe) {
            Some(build_coding_agent_chunks(&job.req))
        } else {
            None
        };

        let init_pos = if mode == EngineMode::RigFull {
            0
        } else {
            job.req.prompt_tokens.len()
        };
        let seq_rng = seed_sequence_rng(job.req.seed);
        let think = job
            .req
            .thinking_budget
            .filter(|_| job.req.thinking_enabled)
            .map(|budget| {
                ThinkingCap::new(budget, job.req.max_output_tokens, tokenizer.map(Arc::clone))
            });
        active.push(ActiveSeq {
            pos: init_pos,
            decoded_kv_tokens: Vec::new(),
            kv_dirty_end: init_pos,
            captured_win_blocks: 0,
            prefill_idx: 0,
            seq_slot,
            engram_hist: [pad_cid; 3],
            last_token: last_tok,
            recent_output: [0; 8],
            rng_state: seq_rng,
            req: job.req,
            tx: job.tx,
            kv_blocks: blocks,
            reserved_decode_blocks: decode_blocks_needed,
            cached_tokens,
            generated: 0,
            queued_at: job.queued_at,
            started_at: Instant::now(),
            first_token_at: None,
            last_token_at: None,
            prompt_stats_sent: false,
            scripted_chunks: scripted,
            encoded_images: Vec::new(),
            think,
        });
    }

    // Restore deferred jobs ahead of any unexamined ready jobs in FIFO order.
    while let Some(job) = ready.pop_front() {
        deferred.push_back(job);
    }
    *waiting = deferred;
}

fn prune_cancelled_waiting(waiting: &mut VecDeque<PendingJob>) {
    waiting.retain(|job| !job.tx.is_disconnected());
}

fn prune_cancelled_active(
    active: &mut Vec<ActiveSeq>,
    kv: &mut PagedKvAllocator,
    free_slots: &mut VecDeque<usize>,
    reserved_decode_blocks: &mut usize,
) {
    let mut i = 0usize;
    while i < active.len() {
        if active[i].tx.is_disconnected() {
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

#[expect(
    clippy::too_many_arguments,
    reason = "scheduler state is passed as separate borrows of the engine loop's locals"
)]
#[expect(
    clippy::too_many_lines,
    reason = "one per-sequence delivery and retirement pass of the scheduler loop"
)]
fn deliver_step_and_retire(
    active: &mut Vec<ActiveSeq>,
    gpu_tokens: Option<&[u32]>,
    tokenizer: Option<&DeepSeekTokenizer>,
    kv: &mut PagedKvAllocator,
    free_slots: &mut VecDeque<usize>,
    reserved_decode_blocks: &mut usize,
    stats_tx: Option<&StatsBus>,
    metrics: Option<&EngineMetrics>,
) {
    let now = Instant::now();
    for i in (0..active.len()).rev() {
        let seq = &mut active[i];
        let mut finished_reason: Option<&'static str> = None;
        let mut generated_token = false;

        if let Some(ref mut chunks) = seq.scripted_chunks {
            if let Some(mut chunk) = chunks.pop_front() {
                // A spent thinking budget makes the script close its reasoning here and skip
                // the reasoning chunks it had left, as a model forced into </think> would.
                let close_thinking = seq.think.as_mut().is_some_and(|cap| cap.close_now(1));
                if close_thinking {
                    while chunk != THINK_END_TEXT {
                        let Some(next) = chunks.pop_front() else {
                            chunk = THINK_END_TEXT.to_string();
                            break;
                        };
                        chunk = next;
                    }
                    seq.log_budget_close();
                }
                if seq.cached_tokens > 0 && !seq.prompt_stats_sent {
                    seq.prompt_stats_sent = true;
                    let _ = seq.tx.send(StreamEvent::PromptStats {
                        prompt_tokens: seq.req.prompt_tokens.len(),
                        cached_tokens: seq.cached_tokens,
                    });
                }
                if let Some(prev) = seq.last_token_at {
                    if let Some(m) = metrics {
                        m.itl_seconds.observe(now.saturating_duration_since(prev).as_secs_f64());
                    }
                } else {
                    seq.first_token_at = Some(now);
                }
                seq.last_token_at = Some(now);
                let tid = tokenizer
                    .and_then(|t| t.encode(&chunk).ok())
                    .and_then(|v| v.first().copied())
                    .unwrap_or(100);
                if let Some(cap) = seq.think.as_mut() {
                    let think_tid = if chunk == THINK_END_TEXT {
                        ds41::THINK_END_TOKEN_ID
                    } else {
                        tid
                    };
                    cap.observe(think_tid, Some(&chunk));
                }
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
                if seq.cached_tokens > 0 && !seq.prompt_stats_sent {
                    seq.prompt_stats_sent = true;
                    let _ = seq.tx.send(StreamEvent::PromptStats {
                        prompt_tokens: seq.req.prompt_tokens.len(),
                        cached_tokens: seq.cached_tokens,
                    });
                }
                if let Some(prev) = seq.last_token_at {
                    if let Some(m) = metrics {
                        m.itl_seconds.observe(now.saturating_duration_since(prev).as_secs_f64());
                    }
                } else {
                    seq.first_token_at = Some(now);
                }
                seq.last_token_at = Some(now);
                let close_thinking = seq.think.as_mut().is_some_and(|cap| cap.close_now(1));
                if close_thinking {
                    seq.log_budget_close();
                }
                let next_tok = if close_thinking {
                    ds41::THINK_END_TOKEN_ID
                } else {
                    toks[i]
                };
                if let Some(cap) = seq.think.as_mut() {
                    cap.observe(next_tok, None);
                }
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
            let fin_now = Instant::now();
            let e2e_secs = fin_now.saturating_duration_since(done.queued_at).as_secs_f64();
            let elapsed_ms = fin_now.saturating_duration_since(done.started_at).as_secs_f64() * 1000.0;
            let queue_secs = done
                .started_at
                .saturating_duration_since(done.queued_at)
                .as_secs_f64();
            let first_at = done.first_token_at.unwrap_or(fin_now);
            let prefill_secs = first_at
                .saturating_duration_since(done.started_at)
                .as_secs_f64();
            let ttft_secs = first_at
                .saturating_duration_since(done.queued_at)
                .as_secs_f64();
            let decode_secs = fin_now
                .saturating_duration_since(first_at)
                .as_secs_f64();
            if let Some(m) = metrics {
                m.record_request_finished(&crate::metrics::FinishedRequest {
                    prompt_tokens: done.req.prompt_tokens.len(),
                    cached_tokens: done.cached_tokens,
                    output_tokens: done.generated,
                    finish_reason: reason,
                    queue_secs,
                    prefill_secs,
                    ttft_secs,
                    decode_secs,
                    e2e_secs,
                    dspark_steps: 0,
                    dspark_draft_tokens: 0,
                    dspark_accepted: 0,
                });
            }
            if let Some(tx) = stats_tx {
                tx.send(&RequestStats {
                    request_id: done.req.request_id.clone(),
                    prompt_tokens: done.req.prompt_tokens.len(),
                    cached_tokens: done.cached_tokens,
                    output_tokens: done.generated,
                    finish_reason: reason,
                    elapsed_ms,
                    dspark_steps: 0,
                    dspark_accepted: 0,
                    avg_tok_per_step: 1.0,
                    draft_ms: 0.0,
                    verify_ms: 0.0,
                    seed_ms: 0.0,
                });
            }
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

/// Does nothing; kept public so existing references to it still compile.
pub fn _keep_duration_import(_: Duration) {}

fn longest_common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

fn highest_pow2_chunk(rem: usize, max_chunk: usize) -> usize {
    let cap = rem.min(max_chunk);
    if cap == 0 {
        return 0;
    }
    1usize << (usize::BITS - 1 - cap.leading_zeros())
}

/// Select the next prefill chunk length:
/// - For `rem >= 64` when large-chunk prefill (`max_prefill_chunk >= 64`) is enabled, take the
///   largest multiple of 64 up to `max_prefill_chunk` (up to `2048`), minimizing cold host-resident
///   expert sweeps while `forward_real_prefill_large` runs dense/attention ops in pre-warmed
///   power-of-2 strips `<= 512`.
/// - For `rem < 64` (short prompts / final tails), stay on the warm `B <= 16` CUDA-Graph path!
fn choose_prefill_chunk(rem: usize, max_prefill_chunk: usize) -> usize {
    if rem >= 64 && max_prefill_chunk >= 64 {
        rem.min(max_prefill_chunk)
    } else {
        highest_pow2_chunk(rem, max_prefill_chunk.min(16))
    }
}

fn compute_shared_prefix_target(
    seq_idx: usize,
    active: &[ActiveSeq],
    waiting: &VecDeque<PendingJob>,
) -> Option<usize> {
    let seq = &active[seq_idx];
    let cur = seq.prefill_idx;
    let plen = seq.req.prompt_tokens.len();
    if plen < 65 || cur >= plen - 1 {
        return None;
    }
    let mut best_shared: Option<usize> = None;
    for (j, other) in active.iter().enumerate() {
        if j == seq_idx {
            continue;
        }
        let lcp = longest_common_prefix(&seq.req.prompt_tokens, &other.req.prompt_tokens)
            .min(plen - 1)
            .min(other.req.prompt_tokens.len().saturating_sub(1));
        if lcp >= 64 && lcp > cur && other.prefill_idx < lcp {
            best_shared = Some(best_shared.map_or(lcp, |prev| prev.min(lcp)));
        }
    }
    for job in waiting {
        let lcp = longest_common_prefix(&seq.req.prompt_tokens, &job.req.prompt_tokens)
            .min(plen - 1)
            .min(job.req.prompt_tokens.len().saturating_sub(1));
        if lcp >= 64 && lcp > cur {
            best_shared = Some(best_shared.map_or(lcp, |prev| prev.min(lcp)));
        }
    }
    best_shared.or(Some(plen - 1))
}

#[expect(
    clippy::too_many_arguments,
    reason = "scheduler state is passed as separate borrows of the engine loop's locals"
)]
#[expect(
    clippy::too_many_lines,
    reason = "one per-sequence emission and retirement pass of the scheduler loop"
)]
fn emit_rig_tokens_and_retire(
    active: &mut Vec<ActiveSeq>,
    idx: usize,
    emitted_tokens: &[u32],
    kv: &mut PagedKvAllocator,
    free_slots: &mut VecDeque<usize>,
    reserved_decode_blocks: &mut usize,
    slot_dspark_synced: &[bool; MAX_RUNNER_TOKENS],
    slot_dspark_steps: &[usize; MAX_RUNNER_TOKENS],
    slot_dspark_accepted: &[usize; MAX_RUNNER_TOKENS],
    slot_dspark_us: &[[u64; 3]; MAX_RUNNER_TOKENS],
    stats_tx: &StatsBus,
    metrics: &EngineMetrics,
) -> Option<PostDecodeSnapshot> {
    let now = Instant::now();
    let seq = &mut active[idx];
    if seq.cached_tokens > 0 && !seq.prompt_stats_sent {
        seq.prompt_stats_sent = true;
        let _ = seq.tx.send(StreamEvent::PromptStats {
            prompt_tokens: seq.req.prompt_tokens.len(),
            cached_tokens: seq.cached_tokens,
        });
    }
    if !emitted_tokens.is_empty() {
        if let Some(prev) = seq.last_token_at {
            let step_dt = now.saturating_duration_since(prev).as_secs_f64();
            let per_tok_dt = step_dt / crate::nums::size_f64(emitted_tokens.len());
            for _ in 0..emitted_tokens.len() {
                metrics.itl_seconds.observe(per_tok_dt);
            }
        } else {
            seq.first_token_at = Some(now);
        }
        seq.last_token_at = Some(now);
    }
    let mut finished_reason: Option<&'static str> = None;
    let mut generated_any = false;
    // A spent thinking budget turns a one-token step's token into </think> (think_budget).
    let close_thinking = seq
        .think
        .as_mut()
        .is_some_and(|cap| cap.close_now(emitted_tokens.len()));
    if close_thinking {
        seq.log_budget_close();
    }
    for (i, &sampled) in emitted_tokens.iter().enumerate() {
        let next_tok = if close_thinking && i == 0 {
            ds41::THINK_END_TOKEN_ID
        } else {
            sampled
        };
        if let Some(cap) = seq.think.as_mut() {
            cap.observe(next_tok, None);
        }
        seq.last_token = next_tok;
        seq.recent_output.rotate_left(1);
        seq.recent_output[7] = next_tok;
        seq.generated += 1;
        generated_any = true;
        let is_eos = !seq.req.ignore_eos && next_tok == ds41::EOS_TOKEN_ID;
        if is_eos {
            finished_reason = Some("stop");
            break;
        }
        if seq
            .tx
            .send(StreamEvent::Token {
                token_id: next_tok,
                text_override: None,
            })
            .is_err()
        {
            finished_reason = Some("cancelled");
            break;
        }
        if seq.generated >= seq.req.max_output_tokens {
            finished_reason = Some("length");
            break;
        }
    }

    let mut decode_oom = false;
    if generated_any && finished_reason.is_none() {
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
        let failed = active.swap_remove(idx);
        kv.release_blocks(&failed.kv_blocks);
        *reserved_decode_blocks =
            reserved_decode_blocks.saturating_sub(failed.reserved_decode_blocks);
        free_slots.push_back(failed.seq_slot);
        let _ = failed
            .tx
            .send(StreamEvent::Error("KV cache pool exhausted during decode".to_string()));
    } else if let Some(reason) = finished_reason {
        let done = active.swap_remove(idx);
        let fin_now = Instant::now();
        let e2e_secs = fin_now.saturating_duration_since(done.queued_at).as_secs_f64();
        let elapsed_ms = fin_now.saturating_duration_since(done.started_at).as_secs_f64() * 1000.0;
        let queue_secs = done
            .started_at
            .saturating_duration_since(done.queued_at)
            .as_secs_f64();
        let first_at = done.first_token_at.unwrap_or(fin_now);
        let prefill_secs = first_at
            .saturating_duration_since(done.started_at)
            .as_secs_f64();
        let ttft_secs = first_at
            .saturating_duration_since(done.queued_at)
            .as_secs_f64();
        let decode_secs = fin_now
            .saturating_duration_since(first_at)
            .as_secs_f64();
        let ds_steps = slot_dspark_steps[done.seq_slot];
        let ds_acc = slot_dspark_accepted[done.seq_slot];
        let ds_draft_tokens = ds_steps * 5;
        let prompt_len = done.req.prompt_tokens.len();
        metrics.record_request_finished(&crate::metrics::FinishedRequest {
            prompt_tokens: prompt_len,
            cached_tokens: done.cached_tokens,
            output_tokens: done.generated,
            finish_reason: reason,
            queue_secs,
            prefill_secs,
            ttft_secs,
            decode_secs,
            e2e_secs,
            dspark_steps: ds_steps,
            dspark_draft_tokens: ds_draft_tokens,
            dspark_accepted: ds_acc,
        });
        let (avg_tok_per_step, draft_ms, verify_ms, seed_ms) = if ds_steps > 0 {
            let us = slot_dspark_us[done.seq_slot];
            let denom = crate::nums::size_f64(ds_steps) * 1000.0;
            (
                crate::nums::size_f64(ds_steps + ds_acc) / crate::nums::size_f64(ds_steps),
                crate::nums::wide_f64(us[0]) / denom,
                crate::nums::wide_f64(us[1]) / denom,
                crate::nums::wide_f64(us[2]) / denom,
            )
        } else {
            (1.0, 0.0, 0.0, 0.0)
        };
        if ds_steps > 0 {
            info!(
                request_id = %done.req.request_id,
                dspark_steps = ds_steps,
                dspark_accepted = ds_acc,
                avg_tok_per_step = format!("{avg_tok_per_step:.2}"),
                draft_ms = format!("{draft_ms:.2}"),
                verify_ms = format!("{verify_ms:.2}"),
                seed_ms = format!("{seed_ms:.2}"),
                cached_tokens = done.cached_tokens,
                "DSpark-5 speculative decode stats"
            );
        }
        stats_tx.send(&RequestStats {
            request_id: done.req.request_id.clone(),
            prompt_tokens: prompt_len,
            cached_tokens: done.cached_tokens,
            output_tokens: done.generated,
            finish_reason: reason,
            elapsed_ms,
            dspark_steps: ds_steps,
            dspark_accepted: ds_acc,
            avg_tok_per_step,
            draft_ms,
            verify_ms,
            seed_ms,
        });
        kv.release_blocks(&done.kv_blocks);
        *reserved_decode_blocks =
            reserved_decode_blocks.saturating_sub(done.reserved_decode_blocks);
        free_slots.push_back(done.seq_slot);
        let _ = done.tx.send(StreamEvent::Finished {
            finish_reason: reason,
            prompt_tokens: prompt_len,
            cached_tokens: done.cached_tokens,
            output_tokens: done.generated,
        });
        return build_post_decode_snapshot(
            reason,
            done.seq_slot,
            done.req.prompt_tokens,
            &done.decoded_kv_tokens,
            done.pos,
            done.kv_dirty_end,
            done.engram_hist,
            !done.req.images.is_empty(),
            slot_dspark_synced[done.seq_slot],
        );
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn post_decode_snapshot_tracks_consumed_kv_tokens_and_eligibility() {
        // Speculative steps feed tok_cur + accepted drafts (emitted[..len-1]); the last
        // emitted token (bonus or EOS) was sampled from the last accepted row and is not in KV.
        let mut decoded = Vec::new();
        record_speculative_kv_tokens(&mut decoded, 100, &[101, 102, 103]);
        assert_eq!(decoded, vec![100, 101, 102]);
        // Final step emits EOS (2) after accepting draft 104: KV gets [103, 104], NOT EOS.
        record_speculative_kv_tokens(&mut decoded, 103, &[104, ds41::EOS_TOKEN_ID]);
        assert_eq!(decoded, vec![100, 101, 102, 103, 104]);

        let prompt: Vec<u32> = (1..=64).collect();
        let snap = build_post_decode_snapshot(
            "stop",
            2,
            prompt.clone(),
            &decoded,
            prompt.len() + decoded.len(),
            prompt.len() + decoded.len() + 4,
            [11, 22, 33],
            false,
            true,
        )
        .expect("completed multi-token decode should build a post-decode snapshot");
        assert_eq!(snap.seq_slot, 2);
        assert_eq!(snap.tokens.len(), 69);
        assert_eq!(&snap.tokens[..64], prompt.as_slice());
        assert_eq!(&snap.tokens[64..], decoded.as_slice());
        assert_eq!(snap.ring_written_end, 73);
        assert_eq!(snap.engram_hist, [11, 22, 33]);
        assert!(snap.save_mtp);

        // Cancelled, multimodal, zero-decoded-in-KV, short (<64), or mismatched-len retirements skip.
        assert!(
            build_post_decode_snapshot("cancelled", 0, prompt.clone(), &decoded, 69, 69, [0; 3], false, true)
                .is_none()
        );
        assert!(
            build_post_decode_snapshot("stop", 0, prompt.clone(), &decoded, 69, 69, [0; 3], true, true)
                .is_none()
        );
        assert!(
            build_post_decode_snapshot("stop", 0, prompt.clone(), &[], 64, 64, [0; 3], false, true)
                .is_none()
        );
        assert!(
            build_post_decode_snapshot("length", 0, vec![1; 30], &[2; 10], 40, 40, [0; 3], false, true)
                .is_none()
        );
        assert!(
            build_post_decode_snapshot("stop", 0, prompt, &decoded, 70, 70, [0; 3], false, true)
                .is_none()
        );

        // Pipelined window-capture yield fires once two complete blocks accumulate and never
        // spins when optional window blocks were evicted or hit the cap.
        assert!(!pipeline_needs_window_capture(175 * 128 + 255, 175));
        assert!(pipeline_needs_window_capture(175 * 128 + 256, 175));
        assert!(!pipeline_needs_window_capture(175 * 128 + 257, 175));
        assert!(!pipeline_needs_window_capture(30_000, 0));
        assert!(!pipeline_needs_window_capture(
            (MAX_PREFIX_WIN_BLOCKS_PER_SNAP + 2) * PREFIX_WIN_BLOCK,
            MAX_PREFIX_WIN_BLOCKS_PER_SNAP
        ));
    }

    #[test]
    #[ignore = "requires an operator-approved four-GPU window and the Maya checkpoint"]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end scenario test that reads best as one sequence of steps"
    )]
    fn rig_post_decode_prefix_cache_exact_partial_and_drop_thinking_parity() -> Result<()> {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(ds_config::DEFAULT_MODEL_DIR);
        let tokenizer = DeepSeekTokenizer::from_model_dir(&dir)?;

        let run_req = |engine: &EngineHandle,
                       id: &str,
                       tokens: Vec<u32>,
                       max_out: usize|
         -> Result<(Vec<u32>, usize)> {
            let rx = engine.submit(GenerationRequest {
                request_id: id.to_string(),
                prompt_tokens: tokens,
                max_output_tokens: max_out,
                temperature: 0.0,
                top_p: 1.0,
                seed: Some(0),
                ignore_eos: true,
                has_tools: true,
                thinking_enabled: true,
                thinking_budget: None,
                images: Vec::new(),
            })?;
            let mut ids = Vec::with_capacity(max_out);
            let mut cached = 0usize;
            loop {
                match rx.recv_timeout(Duration::from_secs(120))? {
                    StreamEvent::PromptStats { cached_tokens, .. } => cached = cached_tokens,
                    StreamEvent::Token { token_id, .. } => ids.push(token_id),
                    StreamEvent::Finished { cached_tokens, .. } => {
                        cached = cached.max(cached_tokens);
                        return Ok((ids, cached));
                    }
                    event @ StreamEvent::Error(_) => {
                        anyhow::bail!("unexpected stream event in {id}: {event:?}")
                    }
                }
            }
        };

        let base_text = format!(
            "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n\
             You are a precise systems engineer implementing a deterministic Python parser. {}\
             <｜User｜>Write a thorough step-by-step design for an RFC 6902 JSON Patch engine covering add, remove, replace, move, copy, and test with full edge cases.<｜Assistant｜><think>",
            "Keep functions small, explicit, and well-tested. ".repeat(18),
        );
        let turn1_prompt = tokenizer.encode(&base_text)?;
        ensure!(turn1_prompt.len() >= 180, "prompt len={}", turn1_prompt.len());

        // Turn 1: decode 1350 tokens (> 1152-token backbone tail ring!) with DSpark-5 B=1.
        let engine = EngineHandle::spawn(EngineMode::RigFull, dir, 4, Some(tokenizer.clone()))?;
        let (turn1_out, turn1_cached) = run_req(&engine, "t1", turn1_prompt.clone(), 1350)?;
        ensure!(turn1_cached == 0, "turn 1 cached {turn1_cached} tokens");
        ensure!(turn1_out.len() == 1350, "turn 1 produced {} tokens", turn1_out.len());

        let followup = tokenizer.encode(
            "<｜end▁of▁sentence｜><｜User｜>Summarize the top 3 invariants in 1 sentence.<｜Assistant｜><think>",
        )?;

        // Turn 2A: exact post-decode continuation (prompt + 1349 consumed KV tokens + followup).
        let mut turn2_exact_prompt = turn1_prompt.clone();
        turn2_exact_prompt.extend_from_slice(&turn1_out[..turn1_out.len() - 1]);
        turn2_exact_prompt.extend_from_slice(&followup);
        let (exact_out, exact_cached) = run_req(&engine, "t2-exact", turn2_exact_prompt.clone(), 48)?;
        let expected_exact_cached = turn1_prompt.len() + turn1_out.len() - 1;
        ensure!(
            exact_cached == expected_exact_cached,
            "Turn 2A must hit the full post-decode snapshot: {exact_cached} != {expected_exact_cached}"
        );

        // Turn 2B: mid-turn divergence 1150 tokens before end of Turn 1 (outside 1152-token tail ring!),
        // with the entire 128-token sliding window landing inside pure decode WindowBlocks!
        let diverge_at = turn1_prompt.len() + 200;
        let mut turn2_partial_prompt = turn1_prompt.clone();
        turn2_partial_prompt.extend_from_slice(&turn1_out[..200]);
        turn2_partial_prompt.extend_from_slice(&followup);
        let (partial_out, partial_cached) =
            run_req(&engine, "t2-partial", turn2_partial_prompt.clone(), 48)?;
        let expected_partial_cached = diverge_at & !1;
        ensure!(
            partial_cached == expected_partial_cached,
            "Turn 2B must restore through decode-captured WindowBlocks past prefill: \
             {partial_cached} != {expected_partial_cached}"
        );

        // Turn 2C: drop-thinking turn replaces `<think>` at `plen - 1` with `</think>` — must
        // still hit the preserved pre-`<think>` snapshot!
        let drop_suffix = tokenizer.encode("</think>Done.<｜end▁of▁sentence｜><｜User｜>Next?<｜Assistant｜><think>")?;
        let mut turn2_drop_prompt = turn1_prompt[..turn1_prompt.len() - 1].to_vec();
        turn2_drop_prompt.extend_from_slice(&drop_suffix);
        let (_, drop_cached) = run_req(&engine, "t2-drop", turn2_drop_prompt, 16)?;
        ensure!(
            drop_cached == turn1_prompt.len() - 1,
            "drop-thinking turn must still hit the pre-<think> prompt snapshot: {drop_cached} != {}",
            turn1_prompt.len() - 1
        );

        // C=2 pipelined decode post-decode snapshot check.
        let p_a = tokenizer.encode(&format!(
            "<｜begin▁of▁sentence｜><｜System｜>{}<｜User｜>Count from 1 to 200 by ones.<｜Assistant｜><think>",
            "Stream A context. ".repeat(30)
        ))?;
        let p_b = tokenizer.encode(&format!(
            "<｜begin▁of▁sentence｜><｜System｜>{}<｜User｜>Count from 500 to 700 by ones.<｜Assistant｜><think>",
            "Stream B context. ".repeat(30)
        ))?;
        let rx_a = engine.submit(GenerationRequest {
            request_id: "c2-a".to_string(),
            prompt_tokens: p_a.clone(),
            max_output_tokens: 300,
            temperature: 0.0,
            top_p: 1.0,
            seed: Some(0),
            ignore_eos: true,
            has_tools: true,
            thinking_enabled: true,
            thinking_budget: None,
            images: Vec::new(),
        })?;
        let rx_b = engine.submit(GenerationRequest {
            request_id: "c2-b".to_string(),
            prompt_tokens: p_b.clone(),
            max_output_tokens: 300,
            temperature: 0.0,
            top_p: 1.0,
            seed: Some(0),
            ignore_eos: true,
            has_tools: true,
            thinking_enabled: true,
            thinking_budget: None,
            images: Vec::new(),
        })?;
        let collect = |rx: flume::Receiver<StreamEvent>| -> Result<Vec<u32>> {
            let mut ids = Vec::new();
            loop {
                match rx.recv_timeout(Duration::from_secs(120))? {
                    StreamEvent::Token { token_id, .. } => ids.push(token_id),
                    StreamEvent::Finished { .. } => return Ok(ids),
                    StreamEvent::PromptStats { .. } => {}
                    event @ StreamEvent::Error(_) => anyhow::bail!("unexpected C=2 event: {event:?}"),
                }
            }
        };
        let out_a = collect(rx_a)?;
        let out_b = collect(rx_b)?;
        let mut first_next_prompt = p_a.clone();
        first_next_prompt.extend_from_slice(&out_a[..out_a.len() - 1]);
        first_next_prompt.extend_from_slice(&followup);
        let (_, first_next_cached) = run_req(&engine, "c2-a-next", first_next_prompt, 16)?;
        let first_expected = p_a.len() + out_a.len() - 1;
        ensure!(
            first_next_cached == first_expected,
            "stream A cached {first_next_cached} != {first_expected}"
        );
        let mut second_next_prompt = p_b.clone();
        second_next_prompt.extend_from_slice(&out_b[..out_b.len() - 1]);
        second_next_prompt.extend_from_slice(&followup);
        let (_, second_next_cached) = run_req(&engine, "c2-b-next", second_next_prompt, 16)?;
        let second_expected = p_b.len() + out_b.len() - 1;
        ensure!(
            second_next_cached == second_expected,
            "stream B cached {second_next_cached} != {second_expected}"
        );

        // Both restored continuations must decode full coherent output cleanly.
        ensure!(exact_out.len() == 48, "Turn 2A produced {} tokens", exact_out.len());
        ensure!(partial_out.len() == 48, "Turn 2B produced {} tokens", partial_out.len());
        let exact_text = tokenizer.decode_all(&exact_out, true)?;
        let partial_text = tokenizer.decode_all(&partial_out, true)?;
        ensure!(
            !exact_text.trim().is_empty() && !partial_text.trim().is_empty(),
            "a restored continuation decoded to empty text"
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires an operator-approved four-GPU window and the Maya checkpoint"]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end scenario test that reads best as one sequence of steps"
    )]
    fn rig_microbatches_keep_greedy_streams_coherent_through_cancellation() -> Result<()> {
        ensure!(
            std::env::var_os("DS_DISABLE_DSPARK").as_deref() == Some(std::ffi::OsStr::new("1")),
            "run greedy pipeline parity with DS_DISABLE_DSPARK=1"
        );
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(ds_config::DEFAULT_MODEL_DIR);
        let tokenizer = DeepSeekTokenizer::from_model_dir(&dir)?;
        let engine = EngineHandle::spawn(EngineMode::RigFull, dir, 8, Some(tokenizer.clone()))?;
        let requests = (11..19)
            .map(|first| {
                let prompt = format!(
                    "Starting with {first}, keep counting upward by one for 100 numbers. Separate the numbers with commas."
                );
                let prompt = format!("<｜begin▁of▁sentence｜><｜User｜>{prompt}<｜Assistant｜></think>");
                Ok(GenerationRequest {
                    request_id: format!("microbatch-parity-{first}"),
                    prompt_tokens: tokenizer.encode(&prompt)?,
                    max_output_tokens: 64,
                    temperature: 0.0,
                    top_p: 1.0,
                    seed: Some(0),
                    ignore_eos: true,
                    has_tools: false,
                    thinking_enabled: false,
                    thinking_budget: None,
                    images: Vec::new(),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let collect = |rx: flume::Receiver<StreamEvent>| -> Result<Vec<u32>> {
            let mut ids = Vec::with_capacity(64);
            loop {
                match rx.recv_timeout(Duration::from_secs(30))? {
                    StreamEvent::Token { token_id, .. } => ids.push(token_id),
                    StreamEvent::Finished {
                        finish_reason: "length",
                        output_tokens: 64,
                        ..
                    } => {
                        ensure!(ids.len() == 64, "stream produced {} tokens", ids.len());
                        return Ok(ids);
                    }
                    StreamEvent::PromptStats { .. } => {}
                    event => anyhow::bail!("unexpected event in greedy decode parity: {event:?}"),
                }
            }
        };
        let baseline = requests
            .iter()
            .cloned()
            .map(|req| collect(engine.submit(req)?))
            .collect::<Result<Vec<_>>>()?;
        let check_counting = |ids: &[u32], stream: usize| -> Result<()> {
            let first = 11 + stream;
            let sequence = (first..first + 6)
                .map(|word| word.to_string())
                .collect::<Vec<_>>()
                .join(", ");
            let text = tokenizer.decode_all(ids, true)?;
            ensure!(text.contains(&sequence), "stream {stream}: {text:?}");
            Ok(())
        };
        for index in [1, 3, 6] {
            ensure!(
                collect(engine.submit(requests[index].clone())?)? == baseline[index],
                "repeated C=1 stream {index}"
            );
        }
        for concurrency in 2..=8 {
            let batch = requests[..concurrency]
                .iter()
                .cloned()
                .map(|req| engine.submit(req))
                .collect::<Result<Vec<_>>>()?;
            for (stream, rx) in batch.into_iter().enumerate() {
                let actual = collect(rx)?;
                check_counting(&actual, stream)?;
                if concurrency <= 4 {
                    ensure!(actual == baseline[stream], "C={concurrency} stream {stream}");
                }
            }
            println!("C={concurrency}: each 64-token stream counts from its assigned start");
        }
        let mut running = requests[..7]
            .iter()
            .cloned()
            .map(|req| engine.submit(req))
            .collect::<Result<Vec<_>>>()?;
        let cancel = running.remove(0);
        let mut received = 0;
        while received < 8 {
            match cancel.recv_timeout(Duration::from_secs(30))? {
                StreamEvent::Token { .. } => received += 1,
                StreamEvent::PromptStats { .. } => {}
                event => anyhow::bail!("unexpected event before cancellation: {event:?}"),
            }
        }
        drop(cancel);
        let replacement = engine.submit(requests[7].clone())?;
        for (index, rx) in running.into_iter().enumerate() {
            check_counting(&collect(rx)?, index + 1)?;
        }
        check_counting(&collect(replacement)?, 7)?;
        println!("cancellation and new prefill preserve surviving and replacement streams");
        Ok(())
    }

    #[test]
    fn available_output_tokens_is_the_only_output_limit() {
        // The whole native window is available to a prompt-less request: no magic default cap.
        assert_eq!(
            available_output_tokens(EngineMode::RigFull, 0),
            RIG_ACTUAL_MAX_CONTEXT_TOKENS
        );
        assert_eq!(
            available_output_tokens(EngineMode::RigProbe, 1_048_576 - 131_072),
            131_072
        );
        // A prompt that fills (or somehow exceeds) the window leaves nothing and saturates to 0.
        assert_eq!(available_output_tokens(EngineMode::RigFull, 1_048_576), 0);
        assert_eq!(available_output_tokens(EngineMode::RigFull, 1_048_577), 0);
        // Mock allocates no KV buffers; its scripted completion is bounted by the script.
        assert_eq!(available_output_tokens(EngineMode::Mock, 999_999), usize::MAX);
    }

    #[test]
    fn full_mode_withholds_cached_tokens_and_mock_reports_hits() {
        assert_eq!(effective_cached_tokens(EngineMode::RigFull, 64), 0);
        assert_eq!(effective_cached_tokens(EngineMode::Mock, 64), 64);

        let engine = EngineHandle::spawn(EngineMode::Mock, PathBuf::new(), 1, None)
            .expect("spawn mock engine");
        let shared_prompt: Vec<u32> = (10..50).collect(); // 40 tokens -> 2 full blocks (32 tokens)

        let rx1 = engine
            .submit(GenerationRequest {
                request_id: "r1".into(),
                prompt_tokens: shared_prompt.clone(),
                max_output_tokens: 2,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: false,
                has_tools: false,
                thinking_enabled: false,
                thinking_budget: None,
                images: Vec::new(),
            })
            .unwrap();
        let mut cached1 = None;
        while let Ok(ev) = rx1.recv() {
            if let StreamEvent::Finished { cached_tokens, .. } = ev {
                cached1 = Some(cached_tokens);
            }
        }
        assert_eq!(cached1, Some(0));

        let rx2 = engine
            .submit(GenerationRequest {
                request_id: "r2".into(),
                prompt_tokens: shared_prompt,
                max_output_tokens: 2,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: false,
                has_tools: false,
                thinking_enabled: false,
                thinking_budget: None,
                images: Vec::new(),
            })
            .unwrap();
        let mut cached2 = None;
        while let Ok(ev) = rx2.recv() {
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
        let (active_tx, active_rx) = flume::unbounded();
        let mut active = vec![ActiveSeq {
            req: GenerationRequest {
                request_id: "active-prefill".into(),
                prompt_tokens: vec![1, 2, 3, 4],
                max_output_tokens: 16,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: false,
                has_tools: false,
                thinking_enabled: false,
                thinking_budget: None,
                images: Vec::new(),
            },
            tx: active_tx,
            kv_blocks: vec![b0, b1],
            reserved_decode_blocks: 1,
            cached_tokens: 0,
            seq_slot: 0,
            prefill_idx: 0,
            engram_hist: [2; 3],
            pos: 0,
            decoded_kv_tokens: Vec::new(),
            kv_dirty_end: 0,
            captured_win_blocks: 0,
            generated: 0,
            last_token: 1,
            recent_output: [0; 8],
            rng_state: 0,
            queued_at: Instant::now(),
            started_at: Instant::now(),
            first_token_at: None,
            last_token_at: None,
            prompt_stats_sent: false,
            scripted_chunks: None,
            encoded_images: Vec::new(),
            think: None,
        }];

        // Queue two waiting requests while batch is saturated; drop the first waiting receiver.
        let (wait_drop_tx, wait_drop_rx) = flume::unbounded();
        let (wait_live_tx, _wait_live_rx) = flume::unbounded();
        waiting.push_back(PendingJob {
            req: GenerationRequest {
                request_id: "wait-dropped".into(),
                prompt_tokens: vec![10; 32],
                max_output_tokens: 8,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: false,
                has_tools: false,
                thinking_enabled: false,
                thinking_budget: None,
                images: Vec::new(),
            },
            tx: wait_drop_tx,
            queued_at: Instant::now(),
        });
        waiting.push_back(PendingJob {
            req: GenerationRequest {
                request_id: "wait-live".into(),
                prompt_tokens: vec![20; 16],
                max_output_tokens: 8,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: false,
                has_tools: false,
                thinking_enabled: false,
                thinking_budget: None,
                images: Vec::new(),
            },
            tx: wait_live_tx,
            queued_at: Instant::now(),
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
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end scenario test that reads best as one sequence of steps"
    )]
    fn deliver_step_and_retire_preserves_token_index_when_first_row_finishes() {
        let mut kv = PagedKvAllocator::new(8);
        let mut free_slots: VecDeque<usize> = VecDeque::new();
        let mut reserved_decode_blocks = 0usize;
        let (tx_a, rx_a) = flume::unbounded();
        let (tx_b, rx_b) = flume::unbounded();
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
                seed: None,
                    ignore_eos: false,
                    has_tools: false,
                    thinking_enabled: false,
                    thinking_budget: None,
                images: Vec::new(),
                },
                tx: tx_a,
                kv_blocks: vec![ba],
                reserved_decode_blocks: 0,
                cached_tokens: 0,
                seq_slot: 0,
                prefill_idx: 0,
                engram_hist: [2; 3],
                pos: 0,
                decoded_kv_tokens: Vec::new(),
                kv_dirty_end: 0,
                captured_win_blocks: 0,
                generated: 0,
                last_token: 10,
                recent_output: [0; 8],
                rng_state: 0,
                queued_at: Instant::now(),
                started_at: Instant::now(),
                first_token_at: None,
                last_token_at: None,
                prompt_stats_sent: false,
                scripted_chunks: None,
            encoded_images: Vec::new(),
            think: None,
            },
            ActiveSeq {
                req: GenerationRequest {
                    request_id: "B".into(),
                    prompt_tokens: vec![20],
                    max_output_tokens: 2, // continues after this step
                    temperature: 0.0,
                    top_p: 1.0,
                seed: None,
                    ignore_eos: false,
                    has_tools: false,
                    thinking_enabled: false,
                    thinking_budget: None,
                images: Vec::new(),
                },
                tx: tx_b,
                kv_blocks: vec![bb],
                reserved_decode_blocks: 0,
                cached_tokens: 0,
                seq_slot: 1,
                prefill_idx: 0,
                engram_hist: [2; 3],
                pos: 0,
                decoded_kv_tokens: Vec::new(),
                kv_dirty_end: 0,
                captured_win_blocks: 0,
                generated: 0,
                last_token: 20,
                recent_output: [0; 8],
                rng_state: 0,
                queued_at: Instant::now(),
                started_at: Instant::now(),
                first_token_at: None,
                last_token_at: None,
                prompt_stats_sent: false,
                scripted_chunks: None,
            encoded_images: Vec::new(),
            think: None,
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
            None,
            None,
        );

        match rx_a.try_recv().unwrap() {
            StreamEvent::Token { token_id, .. } => assert_eq!(token_id, 111),
            other => panic!("expected token 111 for A, got {other:?}"),
        }
        assert!(matches!(rx_a.try_recv().unwrap(), StreamEvent::Finished { .. }));

        match rx_b.try_recv().unwrap() {
            StreamEvent::Token { token_id, .. } => {
                assert_eq!(token_id, 222, "B must receive its own token 222, not A's token 111");
            }
            other => panic!("expected token 222 for B, got {other:?}"),
        }
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].req.request_id, "B");
        assert_eq!(active[0].last_token, 222);
        assert_eq!(free_slots.into_iter().collect::<Vec<_>>(), vec![0]);
    }

    #[test]
    fn admission_bounds_enforce_1m_and_overflow_for_real_engines_and_preserve_mock() {
        for mode in [EngineMode::RigFull, EngineMode::RigProbe] {
            assert_eq!(actual_max_context_tokens(mode), Some(1_048_576));
            // Real coding-agent workload (11,272 prompt + 131,072 output = 142,344) and 500k+/1M boundaries allowed
            assert!(validate_admission_bounds(mode, 11_272, 131_072).is_ok());
            assert!(validate_admission_bounds(mode, 500_000, 131_072).is_ok());
            assert!(validate_admission_bounds(mode, 1_048_575, 0).is_ok());
            assert!(validate_admission_bounds(mode, 1_048_576, 0).is_ok());
            assert!(validate_admission_bounds(mode, 524_288, 524_288).is_ok());

            let err_over = validate_admission_bounds(mode, 1_048_577, 0).unwrap_err();
            assert!(err_over.contains("1048576"));

            let err_gen = validate_admission_bounds(mode, 524_289, 524_288).unwrap_err();
            assert!(err_gen.contains("1048577"));

            let err_ovf = validate_admission_bounds(mode, 16, usize::MAX).unwrap_err();
            assert!(err_ovf.contains("overflow"));
        }

        // Mock mode preserves unconstrained admission bounds (no GPU KV buffers).
        assert_eq!(actual_max_context_tokens(EngineMode::Mock), None);
        assert!(validate_admission_bounds(EngineMode::Mock, 2_000_000, 4_096).is_ok());
        assert!(validate_admission_bounds(EngineMode::Mock, 16, usize::MAX).is_ok());
    }

    #[test]
    fn configurable_context_windows_validate_and_enforce_bounds() {
        for &ctx in &crate::model::RIG_SUPPORTED_CONTEXT_WINDOWS {
            assert_eq!(crate::model::validate_context_window(ctx).unwrap(), ctx);
            assert!(validate_admission_bounds_for_limit(Some(ctx), ctx, 0).is_ok());
            assert!(validate_admission_bounds_for_limit(Some(ctx), ctx - 1024, 1024).is_ok());
            let err = validate_admission_bounds_for_limit(Some(ctx), ctx, 1).unwrap_err();
            assert!(err.contains(&ctx.to_string()));
        }
        assert!(crate::model::validate_context_window(131_072).is_err());
        assert!(crate::model::validate_context_window(700_000).is_err());
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end scenario test that reads best as one sequence of steps"
    )]
    fn allocator_exhaustion_defers_rejects_impossible_and_reclaims_decode_blocks() {
        // Pool with 4 blocks (64 tokens total), batch capacity 2.
        let mut kv = PagedKvAllocator::new(4);
        let mut free_slots: VecDeque<usize> = (0..2).collect();
        let mut waiting: VecDeque<PendingJob> = VecDeque::new();
        let mut active: Vec<ActiveSeq> = Vec::new();
        let mut reserved_decode_blocks = 0usize;

        let make_job = |id: &str, prompt_len: usize, max_out: usize| {
            let (tx, rx) = flume::unbounded();
            (
                PendingJob {
                    req: GenerationRequest {
                        request_id: id.to_string(),
                        prompt_tokens: vec![7; prompt_len],
                        max_output_tokens: max_out,
                        temperature: 0.0,
                        top_p: 1.0,
                seed: None,
                        ignore_eos: true,
                        has_tools: false,
                        thinking_enabled: false,
                        thinking_budget: None,
                images: Vec::new(),
                    },
                    tx,
                    queued_at: Instant::now(),
                },
                rx,
            )
        };

        // 1. Impossible request (needs 5 blocks > 4-block pool) must be rejected immediately
        // without deadlocking the queue.
        let (job_too_big, rx_too_big) = make_job("too-big", 65, 1);
        // 2. Request A: prompt=16 (1 block) + max_out=32 (2 decode blocks reserved) = 3 blocks total.
        let (job_a, rx_a) = make_job("A", 16, 32);
        // 3. Request B: prompt=16 (1 block) + max_out=16 (1 decode block reserved) = 2 blocks total.
        // Together A+B need 5 blocks > 4, so B must be deferred (not admitted with missing blocks!).
        let (job_b, rx_b) = make_job("B", 16, 16);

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
            EngineMode::RigFull,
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
            None,
            None,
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
            EngineMode::RigFull,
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
            None,
            None,
        );
        assert!(matches!(rx_b.try_recv().unwrap(), StreamEvent::Finished { finish_reason: "stop", .. }));
        assert!(active.is_empty());
        assert_eq!(kv.free_blocks(), 4);
        assert_eq!(reserved_decode_blocks, 0);
        assert_eq!(free_slots.len(), 2);
    }

    /// Holds at most `budget` pinned tokens over all slots, like host RAM does for pinned KV.
    struct FakeHostKv {
        budget: usize,
        pinned: Vec<usize>,
        calls: Vec<(usize, usize, Vec<usize>)>,
        fail: bool,
    }

    impl SlotKvHost for FakeHostKv {
        fn reserve_slot_kv(&mut self, slot: usize, tokens: usize, busy_slots: &[usize]) -> Result<bool> {
            self.calls.push((slot, tokens, busy_slots.to_vec()));
            anyhow::ensure!(!self.fail, "pinning failed");
            for (other, pinned) in self.pinned.iter_mut().enumerate() {
                if other == slot || !busy_slots.contains(&other) {
                    *pinned = 0;
                }
            }
            if self.pinned.iter().sum::<usize>() + tokens > self.budget {
                return Ok(false);
            }
            self.pinned[slot] = tokens;
            Ok(true)
        }
    }

    #[test]
    fn host_kv_shortage_defers_behind_running_work_and_rejects_when_idle() {
        let mut kv = PagedKvAllocator::new(64);
        let mut free_slots: VecDeque<usize> = (0..2).collect();
        let mut waiting: VecDeque<PendingJob> = VecDeque::new();
        let mut active: Vec<ActiveSeq> = Vec::new();
        let mut reserved_decode_blocks = 0usize;
        let make_job = |id: &str, prompt_len: usize, max_out: usize| {
            let (tx, rx) = flume::unbounded();
            let job = PendingJob {
                req: GenerationRequest {
                    request_id: id.to_string(),
                    prompt_tokens: vec![7; prompt_len],
                    max_output_tokens: max_out,
                    temperature: 0.0,
                    top_p: 1.0,
                    seed: None,
                    ignore_eos: true,
                    has_tools: false,
                    thinking_enabled: false,
                    thinking_budget: None,
                    images: Vec::new(),
                },
                tx,
                queued_at: Instant::now(),
            };
            (job, rx)
        };
        // A reserves 16 + 32 + 64 = 112 tokens and B 16 + 16 + 64 = 96: together over 200.
        let mut host = FakeHostKv { budget: 200, pinned: vec![0; 2], calls: Vec::new(), fail: false };
        let (job_a, _rx_a) = make_job("A", 16, 32);
        let (job_b, rx_b) = make_job("B", 16, 16);
        waiting.extend([job_a, job_b]);
        let admit = |waiting: &mut VecDeque<PendingJob>,
                     active: &mut Vec<ActiveSeq>,
                     kv: &mut PagedKvAllocator,
                     free_slots: &mut VecDeque<usize>,
                     reserved: &mut usize,
                     host: &mut FakeHostKv| {
            admit_waiting_sequences_with_limit(
                waiting,
                active,
                kv,
                free_slots,
                reserved,
                2,
                EngineMode::RigFull,
                Some(1024),
                2,
                None,
                Some(host),
            );
        };
        admit(&mut waiting, &mut active, &mut kv, &mut free_slots, &mut reserved_decode_blocks, &mut host);
        assert_eq!(host.calls[0], (0, 112, vec![]));
        assert_eq!(host.calls[1], (1, 96, vec![0]), "A's slot is busy while B is reserved");
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].req.request_id, "A");
        assert_eq!(waiting.len(), 1, "B waits for host RAM");
        assert!(rx_b.try_recv().is_err(), "B is deferred, not rejected");
        assert_eq!(free_slots, VecDeque::from([1]), "B's slot returns to the free list");
        assert_eq!(kv.free_blocks(), 63, "B's prompt block returns to the pool");
        assert_eq!(reserved_decode_blocks, 2, "only A's decode blocks stay reserved");

        // A finishes: its slot is idle, so reserving B may release A's rows.
        let done = active.pop().unwrap();
        kv.release_blocks(&done.kv_blocks);
        reserved_decode_blocks = 0;
        free_slots.push_back(done.seq_slot);
        admit(&mut waiting, &mut active, &mut kv, &mut free_slots, &mut reserved_decode_blocks, &mut host);
        assert_eq!(host.calls[2], (1, 96, vec![]));
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].req.request_id, "B");
        assert_eq!(active[0].seq_slot, 1);

        // With nothing running, a request that RAM can never hold gets a clear error.
        active.clear();
        free_slots = (0..2).collect();
        kv = PagedKvAllocator::new(64);
        let (job_c, rx_c) = make_job("C", 16, 200);
        waiting.push_back(job_c);
        admit(&mut waiting, &mut active, &mut kv, &mut free_slots, &mut reserved_decode_blocks, &mut host);
        assert!(matches!(rx_c.try_recv().unwrap(), StreamEvent::Error(msg) if msg.contains("host RAM")));
        assert!(waiting.is_empty() && active.is_empty());
        assert_eq!(free_slots.len(), 2);
        assert_eq!(kv.free_blocks(), 64);

        // A pinning failure is reported to the client and returns the slot.
        host.fail = true;
        let (job_d, rx_d) = make_job("D", 16, 16);
        waiting.push_back(job_d);
        admit(&mut waiting, &mut active, &mut kv, &mut free_slots, &mut reserved_decode_blocks, &mut host);
        assert!(matches!(rx_d.try_recv().unwrap(), StreamEvent::Error(msg) if msg.contains("pinning failed")));
        assert_eq!(free_slots.len(), 2);
        assert_eq!(kv.free_blocks(), 64);
    }

    const SPEC_SLOTS: usize = 3;
    const SPEC_RAM_UNITS: usize = 5;
    const SPEC_UNIT_TOKENS: usize = 64;

    /// Host KV in whole chunks, reserving rows by the rule in `specs/KvHostPin.tla`.
    struct SpecHostKv {
        phase: [&'static str; SPEC_SLOTS],
        need: [usize; SPEC_SLOTS],
        pinned: [usize; SPEC_SLOTS],
        snap: usize,
    }

    impl SpecHostKv {
        fn free(&self) -> usize {
            SPEC_RAM_UNITS - self.pinned.iter().sum::<usize>() - self.snap
        }

        fn state(&self, action: Option<&str>) -> String {
            let state = format!(
                r#"{{"phase":{:?},"need":{:?},"pinned":{:?},"snap":{},"gpuViolation":false,"snapViolation":false}}"#,
                self.phase, self.need, self.pinned, self.snap
            );
            action.map_or_else(
                || format!(r#"{{"state":{state}}}"#),
                |action| format!(r#"{{"action":"{action}","state":{state}}}"#),
            )
        }
    }

    impl SlotKvHost for SpecHostKv {
        fn reserve_slot_kv(&mut self, slot: usize, tokens: usize, busy_slots: &[usize]) -> Result<bool> {
            let units = tokens.div_ceil(SPEC_UNIT_TOKENS);
            if units.saturating_sub(self.pinned[slot]) > self.free() {
                for other in (0..SPEC_SLOTS).filter(|&other| other != slot && !busy_slots.contains(&other)) {
                    self.pinned[other] = 0;
                }
                self.snap = 0;
            }
            let fits = units.saturating_sub(self.pinned[slot]) <= self.free();
            if fits {
                self.pinned[slot] = self.pinned[slot].max(units);
                self.phase[slot] = "running";
                self.need[slot] = units;
            }
            Ok(fits)
        }
    }

    #[test]
    fn everystate_conform_kv_host_pin_trace() {
        use std::io::Write as _;

        let mut kv = PagedKvAllocator::new(64);
        let mut free_slots: VecDeque<usize> = (0..SPEC_SLOTS).collect();
        let mut waiting: VecDeque<PendingJob> = VecDeque::new();
        let mut active: Vec<ActiveSeq> = Vec::new();
        let mut reserved = 0usize;
        let mut host = SpecHostKv { phase: ["idle"; SPEC_SLOTS], need: [0; SPEC_SLOTS], pinned: [0; SPEC_SLOTS], snap: 0 };
        let mut receivers = Vec::new();
        let mut trace = vec![host.state(None)];
        // Each request reserves prompt + output + 64 tokens, so (16, 112) takes 3 chunks and (16, 48) 2.
        let mut admit = |id: &str, max_out: usize, host: &mut SpecHostKv, active: &mut Vec<ActiveSeq>, free_slots: &mut VecDeque<usize>, trace: &mut Vec<String>| {
            let (tx, rx) = flume::unbounded();
            receivers.push(rx);
            waiting.push_back(PendingJob {
                req: GenerationRequest {
                    request_id: id.to_string(),
                    prompt_tokens: vec![7; 16],
                    max_output_tokens: max_out,
                    temperature: 0.0,
                    top_p: 1.0,
                    seed: None,
                    ignore_eos: true,
                    has_tools: false,
                    thinking_enabled: false,
                    thinking_budget: None,
                    images: Vec::new(),
                },
                tx,
                queued_at: Instant::now(),
            });
            admit_waiting_sequences_with_limit(
                &mut waiting, active, &mut kv, free_slots, &mut reserved, SPEC_SLOTS,
                EngineMode::RigFull, Some(4096), 2, None, Some(host),
            );
            trace.push(host.state(Some("Admit")));
        };
        admit("A", 112, &mut host, &mut active, &mut free_slots, &mut trace);
        assert_eq!(active.iter().map(|s| s.seq_slot).collect::<Vec<_>>(), [0]);
        trace.push(host.state(Some("GpuPass")));
        admit("B", 48, &mut host, &mut active, &mut free_slots, &mut trace);
        assert_eq!(active.iter().map(|s| s.seq_slot).collect::<Vec<_>>(), [0, 1]);
        // A finishes; its snapshot is copied before the next admission. RAM is full, so it goes to NVMe.
        let done = active.remove(0);
        free_slots.push_back(done.seq_slot);
        host.phase[0] = "finished";
        trace.push(host.state(Some("Finish")));
        host.phase[0] = "idle";
        trace.push(host.state(Some("SaveSnapshot")));
        // C needs 3 chunks with none free: admission releases A's idle rows.
        admit("C", 112, &mut host, &mut active, &mut free_slots, &mut trace);
        assert_eq!(active.iter().map(|s| s.seq_slot).collect::<Vec<_>>(), [1, 2]);
        assert_eq!(host.pinned, [0, 2, 3]);
        // D cannot fit behind B and C, so it waits without a slot.
        admit("D", 112, &mut host, &mut active, &mut free_slots, &mut trace);
        assert_eq!(active.len(), 2);
        assert_eq!(waiting.len(), 1, "D waits for host RAM");
        assert_eq!(free_slots, VecDeque::from([0]));

        let spec_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../specs/KvHostPin.tla");
        let cfg_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../specs/KvHostPin.cfg");
        if std::process::Command::new("everystate").arg("--version").output().is_err() {
            return;
        }
        let tmp = std::env::temp_dir().join(format!("ds-kv-host-pin-conform-{}.jsonl", std::process::id()));
        {
            let mut f = std::fs::File::create(&tmp).unwrap();
            for line in &trace {
                writeln!(f, "{line}").unwrap();
            }
        }
        let out = std::process::Command::new("everystate")
            .args(["conform", "-config"])
            .arg(&cfg_path)
            .arg("-trace")
            .arg(&tmp)
            .arg(&spec_path)
            .output()
            .expect("run everystate conform");
        let _ = std::fs::remove_file(&tmp);
        assert!(
            out.status.success(),
            "everystate conform failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn decode_pool_exhaustion_emits_error_and_reclaims_instead_of_skipping_block() {
        // Pool with 1 block total; active seq holds that 1 block without decode reservation.
        let mut kv = PagedKvAllocator::new(1);
        let mut free_slots: VecDeque<usize> = VecDeque::new();
        let mut reserved_decode_blocks = 0usize;
        let b0 = kv.alloc_block(None).unwrap();
        assert_eq!(kv.free_blocks(), 0);

        let (tx, rx) = flume::unbounded();
        let mut active = vec![ActiveSeq {
            req: GenerationRequest {
                request_id: "oom-decode".into(),
                prompt_tokens: vec![5; 16],
                max_output_tokens: 4,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: true,
                has_tools: false,
                thinking_enabled: false,
                thinking_budget: None,
                images: Vec::new(),
            },
            tx,
            kv_blocks: vec![b0],
            reserved_decode_blocks: 0,
            cached_tokens: 0,
            seq_slot: 0,
            prefill_idx: 15,
            engram_hist: [2; 3],
            pos: 15,
            decoded_kv_tokens: Vec::new(),
            kv_dirty_end: 15,
            captured_win_blocks: 0,
            generated: 0,
            last_token: 5,
            recent_output: [0; 8],
            rng_state: 0,
            queued_at: Instant::now(),
            started_at: Instant::now(),
            first_token_at: None,
            last_token_at: None,
            prompt_stats_sent: false,
            scripted_chunks: None,
            encoded_images: Vec::new(),
            think: None,
        }];

        deliver_step_and_retire(
            &mut active,
            Some(&[99]),
            None,
            &mut kv,
            &mut free_slots,
            &mut reserved_decode_blocks,
            None,
            None,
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

        let (tx_zero, rx_zero) = flume::unbounded();
        let (tx_peer, _rx_peer) = flume::unbounded();
        waiting.push_back(PendingJob {
            req: GenerationRequest {
                request_id: "probe-8192-zero".into(),
                prompt_tokens: vec![3; 8_192],
                max_output_tokens: 0,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: false,
                has_tools: false,
                thinking_enabled: false,
                thinking_budget: None,
                images: Vec::new(),
            },
            tx: tx_zero,
            queued_at: Instant::now(),
        });
        waiting.push_back(PendingJob {
            req: GenerationRequest {
                request_id: "live-peer".into(),
                prompt_tokens: vec![4; 32],
                max_output_tokens: 4,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: false,
                has_tools: false,
                thinking_enabled: false,
                thinking_budget: None,
                images: Vec::new(),
            },
            tx: tx_peer,
            queued_at: Instant::now(),
        });

        admit_waiting_sequences(
            &mut waiting,
            &mut active,
            &mut kv,
            &mut free_slots,
            &mut reserved_decode_blocks,
            2,
            EngineMode::RigProbe,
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
        assert!(active[0].pos < RIG_ACTUAL_MAX_CONTEXT_TOKENS);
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
            let (tx, rx) = flume::unbounded();
            (
                PendingJob {
                    req: GenerationRequest {
                        request_id: id.to_string(),
                        prompt_tokens: vec![9; prompt_len],
                        max_output_tokens: max_out,
                        temperature: 0.0,
                        top_p: 1.0,
                seed: None,
                        ignore_eos: true,
                        has_tools: false,
                        thinking_enabled: false,
                        thinking_budget: None,
                images: Vec::new(),
                    },
                    tx,
                    queued_at: Instant::now(),
                },
                rx,
            )
        };

        // A holds 2 blocks (1 prompt + 1 decode), leaving 2 blocks free.
        let (job_a, _rx_a) = make_job("A", 16, 16);
        // B needs 3 blocks -> must be deferred (2 free < 3).
        let (job_b, rx_b) = make_job("B-deferred", 16, 32);
        // C needs 5 blocks (> 4 pool total) -> must be rejected immediately despite B ahead of it.
        let (job_c, rx_c) = make_job("C-impossible", 65, 1);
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
            EngineMode::RigFull,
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
        let rx = engine
            .submit(GenerationRequest {
                request_id: "mock-max".into(),
                prompt_tokens: vec![1, 2, 3, 4],
                max_output_tokens: usize::MAX,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: false,
                has_tools: false,
                thinking_enabled: false,
                thinking_budget: None,
                images: Vec::new(),
            })
            .expect("mock submit must accept usize::MAX");

        let mut finished = false;
        while let Ok(ev) = rx.recv() {
            match ev {
                StreamEvent::Error(e) => panic!("mock must not error on usize::MAX: {e}"),
                StreamEvent::Finished { output_tokens, .. } => {
                    assert!(output_tokens > 0 && output_tokens <= 64);
                    finished = true;
                }
                StreamEvent::PromptStats { .. } | StreamEvent::Token { .. } => {}
            }
        }
        assert!(finished);
    }


    /// A 64-token mock request in thinking mode with the given budget.
    fn mock_request(thinking_budget: Option<usize>) -> GenerationRequest {
        GenerationRequest {
            request_id: "mock-think".into(),
            prompt_tokens: vec![1, 2, 3, 4],
            max_output_tokens: 64,
            temperature: 0.0,
            top_p: 1.0,
            seed: None,
            ignore_eos: false,
            has_tools: false,
            thinking_enabled: true,
            thinking_budget,
            images: Vec::new(),
        }
    }

    /// Streams one mock request and returns the scripted text of each emitted token.
    fn mock_chunks(request: GenerationRequest) -> Vec<String> {
        let engine = EngineHandle::spawn(EngineMode::Mock, PathBuf::new(), 1, None)
            .expect("spawn mock engine");
        let uncapped = request.thinking_budget.is_none() || !request.thinking_enabled;
        let expected = build_coding_agent_chunks(&request);
        let rx = engine.submit(request).expect("mock submit");
        let mut chunks = Vec::new();
        while let Ok(ev) = rx.recv() {
            match ev {
                StreamEvent::Token { text_override, .. } => {
                    chunks.push(text_override.expect("mock tokens carry their text"));
                }
                StreamEvent::Error(e) => panic!("mock request failed: {e}"),
                StreamEvent::PromptStats { .. } | StreamEvent::Finished { .. } => {}
            }
        }
        if uncapped {
            assert_eq!(chunks, Vec::from(expected), "an uncapped request follows the script");
        }
        chunks
    }

    #[test]
    fn mock_thinking_budget_closes_reasoning_and_keeps_the_answer() {
        let full = mock_chunks(mock_request(None));
        let think_end = full.iter().position(|c| c == "</think>").expect("scripted </think>");
        assert_eq!(think_end, 2, "the script reasons for two tokens");

        // Budget 1 under a 64-token limit: one reasoning token, then a forced </think>,
        // then the same answer the uncapped request gives.
        let capped = mock_chunks(mock_request(Some(1)));
        assert_eq!(capped[..1], full[..1]);
        assert_eq!(capped[1], "</think>");
        assert_eq!(capped[2..], full[think_end + 1..]);

        // A budget the reasoning never reaches, or reasoning turned off, changes nothing.
        assert_eq!(mock_chunks(mock_request(Some(40))), full);
        mock_chunks(GenerationRequest {
            thinking_enabled: false,
            ..mock_request(Some(1))
        });
    }

    #[test]
    fn highest_pow2_chunk_supports_large_prefill_and_small_decode() {
        assert_eq!(highest_pow2_chunk(0, 512), 0);
        assert_eq!(highest_pow2_chunk(1, 512), 1);
        assert_eq!(highest_pow2_chunk(15, 512), 8);
        assert_eq!(highest_pow2_chunk(16, 512), 16);
        assert_eq!(highest_pow2_chunk(31, 512), 16);
        assert_eq!(highest_pow2_chunk(32, 512), 32);
        assert_eq!(highest_pow2_chunk(255, 512), 128);
        assert_eq!(highest_pow2_chunk(256, 512), 256);
        assert_eq!(highest_pow2_chunk(511, 512), 256);
        assert_eq!(highest_pow2_chunk(512, 512), 512);
        assert_eq!(highest_pow2_chunk(15667, 512), 512);
        assert_eq!(highest_pow2_chunk(15667, 16), 16);

        assert_eq!(choose_prefill_chunk(58, 2048), 16);
        assert_eq!(choose_prefill_chunk(63, 2048), 16);
        assert_eq!(choose_prefill_chunk(64, 2048), 64);
        assert_eq!(choose_prefill_chunk(1751, 2048), 1751);
        assert_eq!(choose_prefill_chunk(3799, 2048), 2048);
        assert_eq!(choose_prefill_chunk(63200, 2048), 2048);
        assert_eq!(choose_prefill_chunk(3799, 4096), 3799);
        assert_eq!(choose_prefill_chunk(63200, 4096), 4096);
        assert_eq!(choose_prefill_chunk(63200, 8192), 8192);
        assert_eq!(choose_prefill_chunk(15667, 8192), 8192);
        assert_eq!(choose_prefill_chunk(3799, 16), 16);
    }

    #[test]
    fn everystate_conform_expert_hot_swap_trace() {
        use std::io::Write as _;

        // Verify the exact pointer-patch-before-DMA + lazy spare UVA packing + commit protocol
        // against `specs/ExpertHotSwap.tla` via `everystate conform`.
        let trace = vec![
            r#"{"state":{"hbmOwner":[1,2],"hbmSlotState":["clean","clean"],"gpuPtrLoc":["hbm","hbm","uva","uva"],"gpuPtrSlot":[1,2,1,2],"hbmMask":[true,true,false,false],"uvaBacking":[0,0,1,2],"uvaNextSpare":3,"pendingSwap":[0,0],"inWarmup":false,"evictUnbackedBug":false}}"#,
            r#"{"action":"ToggleWarmup","state":{"hbmOwner":[1,2],"hbmSlotState":["clean","clean"],"gpuPtrLoc":["hbm","hbm","uva","uva"],"gpuPtrSlot":[1,2,1,2],"hbmMask":[true,true,false,false],"uvaBacking":[0,0,1,2],"uvaNextSpare":3,"pendingSwap":[0,0],"inWarmup":true,"evictUnbackedBug":false}}"#,
            r#"{"action":"ToggleWarmup","state":{"hbmOwner":[1,2],"hbmSlotState":["clean","clean"],"gpuPtrLoc":["hbm","hbm","uva","uva"],"gpuPtrSlot":[1,2,1,2],"hbmMask":[true,true,false,false],"uvaBacking":[0,0,1,2],"uvaNextSpare":3,"pendingSwap":[0,0],"inWarmup":false,"evictUnbackedBug":false}}"#,
            r#"{"action":"StartAsyncSwap","state":{"hbmOwner":[1,2],"hbmSlotState":["dma_writing","clean"],"gpuPtrLoc":["uva","hbm","uva","uva"],"gpuPtrSlot":[3,2,1,2],"hbmMask":[false,true,false,false],"uvaBacking":[3,0,1,2],"uvaNextSpare":4,"pendingSwap":[3,1],"inWarmup":false,"evictUnbackedBug":false}}"#,
            r#"{"action":"CommitAsyncSwap","state":{"hbmOwner":[3,2],"hbmSlotState":["clean","clean"],"gpuPtrLoc":["uva","hbm","hbm","uva"],"gpuPtrSlot":[3,2,1,2],"hbmMask":[false,true,true,false],"uvaBacking":[3,0,1,2],"uvaNextSpare":4,"pendingSwap":[0,0],"inWarmup":false,"evictUnbackedBug":false}}"#,
            r#"{"action":"StartAsyncSwap","state":{"hbmOwner":[3,2],"hbmSlotState":["dma_writing","clean"],"gpuPtrLoc":["uva","hbm","uva","uva"],"gpuPtrSlot":[3,2,1,2],"hbmMask":[false,true,false,false],"uvaBacking":[3,0,1,2],"uvaNextSpare":4,"pendingSwap":[4,1],"inWarmup":false,"evictUnbackedBug":false}}"#,
            r#"{"action":"CommitAsyncSwap","state":{"hbmOwner":[4,2],"hbmSlotState":["clean","clean"],"gpuPtrLoc":["uva","hbm","uva","hbm"],"gpuPtrSlot":[3,2,1,1],"hbmMask":[false,true,false,true],"uvaBacking":[3,0,1,2],"uvaNextSpare":4,"pendingSwap":[0,0],"inWarmup":false,"evictUnbackedBug":false}}"#,
        ];

        let spec_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../specs/ExpertHotSwap.tla");
        let cfg_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../specs/ExpertHotSwap.cfg");
        if spec_path.exists()
            && cfg_path.exists()
            && std::process::Command::new("everystate")
                .arg("--version")
                .output()
                .is_ok()
        {
            let tmp = std::env::temp_dir().join(format!(
                "ds-expert-hot-swap-conform-{}.jsonl",
                std::process::id()
            ));
            {
                let mut f = std::fs::File::create(&tmp).unwrap();
                for line in &trace {
                    writeln!(f, "{line}").unwrap();
                }
            }
            let out = std::process::Command::new("everystate")
                .args(["conform", "-config"])
                .arg(&cfg_path)
                .arg("-trace")
                .arg(&tmp)
                .arg(&spec_path)
                .output()
                .expect("run everystate conform");
            let _ = std::fs::remove_file(&tmp);
            assert!(
                out.status.success(),
                "everystate conform failed:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }

    #[test]
    fn everystate_conform_idle_warmup_trace() {
        use std::io::Write as _;

        // Verify post-boot deferred warmup + immediate incoming-request preemption + slot-0 reset
        // against `specs/IdleWarmup.tla` via `everystate conform`.
        let trace = vec![
            r#"{"state":{"warmupRemaining":3,"reqsSubmitted":0,"waitingReqs":0,"activeReqs":0,"inWarmup":false,"slot0Dirty":false,"preemptViolation":false,"dirtyServeViolation":false}}"#,
            r#"{"action":"StartWarmupTask","state":{"warmupRemaining":3,"reqsSubmitted":0,"waitingReqs":0,"activeReqs":0,"inWarmup":true,"slot0Dirty":true,"preemptViolation":false,"dirtyServeViolation":false}}"#,
            r#"{"action":"SubmitRequest","state":{"warmupRemaining":3,"reqsSubmitted":1,"waitingReqs":1,"activeReqs":0,"inWarmup":true,"slot0Dirty":true,"preemptViolation":false,"dirtyServeViolation":false}}"#,
            r#"{"action":"FinishWarmupTask","state":{"warmupRemaining":2,"reqsSubmitted":1,"waitingReqs":1,"activeReqs":0,"inWarmup":false,"slot0Dirty":false,"preemptViolation":false,"dirtyServeViolation":false}}"#,
            r#"{"action":"AdmitAndStepRequest","state":{"warmupRemaining":2,"reqsSubmitted":1,"waitingReqs":0,"activeReqs":1,"inWarmup":false,"slot0Dirty":false,"preemptViolation":false,"dirtyServeViolation":false}}"#,
            r#"{"action":"CompleteRequest","state":{"warmupRemaining":2,"reqsSubmitted":1,"waitingReqs":0,"activeReqs":0,"inWarmup":false,"slot0Dirty":false,"preemptViolation":false,"dirtyServeViolation":false}}"#,
            r#"{"action":"StartWarmupTask","state":{"warmupRemaining":2,"reqsSubmitted":1,"waitingReqs":0,"activeReqs":0,"inWarmup":true,"slot0Dirty":true,"preemptViolation":false,"dirtyServeViolation":false}}"#,
            r#"{"action":"FinishWarmupTask","state":{"warmupRemaining":1,"reqsSubmitted":1,"waitingReqs":0,"activeReqs":0,"inWarmup":false,"slot0Dirty":false,"preemptViolation":false,"dirtyServeViolation":false}}"#,
        ];

        let spec_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../specs/IdleWarmup.tla");
        let cfg_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../specs/IdleWarmup.cfg");
        if spec_path.exists()
            && cfg_path.exists()
            && std::process::Command::new("everystate")
                .arg("--version")
                .output()
                .is_ok()
        {
            let tmp = std::env::temp_dir().join(format!(
                "ds-idle-warmup-conform-{}.jsonl",
                std::process::id()
            ));
            {
                let mut f = std::fs::File::create(&tmp).unwrap();
                for line in &trace {
                    writeln!(f, "{line}").unwrap();
                }
            }
            let out = std::process::Command::new("everystate")
                .args(["conform", "-config"])
                .arg(&cfg_path)
                .arg("-trace")
                .arg(&tmp)
                .arg(&spec_path)
                .output()
                .expect("run everystate conform");
            let _ = std::fs::remove_file(&tmp);
            assert!(
                out.status.success(),
                "everystate conform failed:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }
}
