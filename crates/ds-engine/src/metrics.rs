//! Lock-free vLLM-compatible Prometheus / `OpenMetrics` telemetry for `ds serve`.
//!
//! Designed for zero contention on the decode hot path (relaxed atomics only) and
//! direct scraping by OpenTelemetry Collector's `prometheus` receiver (`GET /metrics`).

use std::fmt::Write as _;
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use parking_lot::Mutex;

/// Rolling concurrency telemetry windows exposed on `GET /health` and `GET /metrics`.
pub const LOAD_WINDOW_SPECS: [(&str, u64); 5] = [
    ("1m", 60),
    ("5m", 300),
    ("15m", 900),
    ("30m", 1_800),
    ("60m", 3_600),
];

const LOAD_RING_SECS: usize = 3_600;

/// Rolling server concurrency statistics for one lookback window.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoadWindowSnapshot {
    /// Window label, such as `"5m"`.
    pub label: &'static str,
    /// Nominal window length in seconds.
    pub window_seconds: u64,
    /// Seconds of the window actually covered, capped at the process uptime.
    pub observed_seconds: f64,
    /// Time-weighted average running plus waiting requests.
    pub avg_concurrency: f64,
    /// Peak running plus waiting requests in the window.
    pub peak_concurrency: usize,
    /// Peak running requests in the window.
    pub peak_running: usize,
    /// Percentage (0 to 100) of the window with at least one running or waiting request.
    pub busy_pct: f64,
    /// Requests completed in the window.
    pub requests_completed: u64,
}

/// Instantaneous and rolling (`1m`, `5m`, `15m`, `30m`, `60m`) server concurrency snapshot
/// used by orchestrator agents to size concurrent requests across tool-execution pauses.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadSnapshot {
    /// Configured number of concurrent request slots.
    pub max_slots: usize,
    /// Seconds since the metrics store was created.
    pub uptime_seconds: f64,
    /// Requests running now.
    pub running: usize,
    /// Requests waiting now.
    pub waiting: usize,
    /// `max_slots` minus the largest of current load, the 1m peak and the rounded-up 5m
    /// average, floored at zero.
    pub available_slots_estimate: usize,
    /// Rolling windows in `LOAD_WINDOW_SPECS` order.
    pub windows: [LoadWindowSnapshot; 5],
}

#[derive(Debug, Clone, Copy)]
struct LoadBucket {
    sec: u64,
    busy_ms: u32,
    concurrency_ms: u32,
    peak_concurrency: u16,
    peak_running: u16,
    requests_completed: u32,
}

impl Default for LoadBucket {
    fn default() -> Self {
        Self {
            sec: u64::MAX,
            busy_ms: 0,
            concurrency_ms: 0,
            peak_concurrency: 0,
            peak_running: 0,
            requests_completed: 0,
        }
    }
}

struct LoadRing {
    buckets: Box<[LoadBucket; LOAD_RING_SECS]>,
    last_ms: u64,
    cur_running: usize,
    cur_waiting: usize,
}

impl LoadRing {
    fn new() -> Self {
        let vec = vec![LoadBucket::default(); LOAD_RING_SECS];
        let buckets: Box<[LoadBucket; LOAD_RING_SECS]> = vec
            .into_boxed_slice()
            .try_into()
            .expect("fixed ring buffer length matches LOAD_RING_SECS");
        Self {
            buckets,
            last_ms: 0,
            cur_running: 0,
            cur_waiting: 0,
        }
    }

    fn bucket_mut(&mut self, sec: u64) -> &mut LoadBucket {
        let slot = &mut self.buckets[crate::nums::len_usize(sec) % LOAD_RING_SECS];
        if slot.sec != sec {
            *slot = LoadBucket {
                sec,
                ..LoadBucket::default()
            };
        }
        slot
    }

    fn record_instant_peak(&mut self, sec: u64) {
        let total = self.cur_running.saturating_add(self.cur_waiting);
        let total_u16 = u16::try_from(total).unwrap_or(u16::MAX);
        let run_u16 = u16::try_from(self.cur_running).unwrap_or(u16::MAX);
        let b = self.bucket_mut(sec);
        if total_u16 > b.peak_concurrency {
            b.peak_concurrency = total_u16;
        }
        if run_u16 > b.peak_running {
            b.peak_running = run_u16;
        }
    }

    fn advance_to(&mut self, now_ms: u64) {
        if now_ms <= self.last_ms {
            self.record_instant_peak(now_ms / 1_000);
            return;
        }
        let total = self.cur_running.saturating_add(self.cur_waiting);
        let ring_ms = crate::nums::count_u64(LOAD_RING_SECS) * 1_000;
        let mut t = self.last_ms;
        if now_ms.saturating_sub(t) > ring_ms {
            // Fast-forward past stale buckets older than the 1-hour ring window.
            t = now_ms - ring_ms;
            if total == 0 {
                self.last_ms = now_ms;
                let _ = self.bucket_mut(now_ms / 1_000);
                return;
            }
        }
        if total == 0 {
            self.last_ms = now_ms;
            let _ = self.bucket_mut(now_ms / 1_000);
            return;
        }
        let total_u32 = crate::nums::count_u32(total);
        let total_u16 = u16::try_from(total).unwrap_or(u16::MAX);
        let run_u16 = u16::try_from(self.cur_running).unwrap_or(u16::MAX);
        while t < now_ms {
            let sec = t / 1_000;
            let next_t = ((sec + 1) * 1_000).min(now_ms);
            // At most 1,000 ms: `next_t` is capped at the end of the second that holds `t`.
            let dt = u32::try_from(next_t - t).unwrap_or(u32::MAX);
            let b = self.bucket_mut(sec);
            b.busy_ms = b.busy_ms.saturating_add(dt).min(1_000);
            b.concurrency_ms = b.concurrency_ms.saturating_add(total_u32.saturating_mul(dt));
            if total_u16 > b.peak_concurrency {
                b.peak_concurrency = total_u16;
            }
            if run_u16 > b.peak_running {
                b.peak_running = run_u16;
            }
            t = next_t;
        }
        self.last_ms = now_ms;
    }

    fn record_state(&mut self, now_ms: u64, running: usize, waiting: usize) {
        self.advance_to(now_ms);
        self.cur_running = running;
        self.cur_waiting = waiting;
        self.record_instant_peak(now_ms / 1_000);
    }

    fn record_completion(&mut self, now_ms: u64) {
        self.advance_to(now_ms);
        let b = self.bucket_mut(now_ms / 1_000);
        b.requests_completed = b.requests_completed.saturating_add(1);
    }

    fn snapshot(&mut self, now_ms: u64, max_slots: usize) -> LoadSnapshot {
        self.advance_to(now_ms);
        self.record_instant_peak(now_ms / 1_000);

        let cur_sec = now_ms / 1_000;
        let partial_ms = now_ms % 1_000;
        let windows = LOAD_WINDOW_SPECS.map(|(label, window_secs)| {
            let n_prior = window_secs.saturating_sub(1).min(cur_sec);
            let start_sec = cur_sec - n_prior;
            let span_ms = n_prior * 1_000 + partial_ms;

            let mut busy_ms: u64 = 0;
            let mut conc_ms: u64 = 0;
            let mut peak_concurrency: usize = 0;
            let mut peak_running: usize = 0;
            let mut requests_completed: u64 = 0;

            for sec in start_sec..=cur_sec {
                let b = &self.buckets[crate::nums::len_usize(sec) % LOAD_RING_SECS];
                if b.sec == sec {
                    busy_ms += u64::from(b.busy_ms);
                    conc_ms += u64::from(b.concurrency_ms);
                    peak_concurrency = peak_concurrency.max(usize::from(b.peak_concurrency));
                    peak_running = peak_running.max(usize::from(b.peak_running));
                    requests_completed += u64::from(b.requests_completed);
                }
            }

            let (avg_concurrency, busy_pct) = if span_ms > 0 {
                let denom = crate::nums::wide_f64(span_ms);
                (
                    crate::nums::wide_f64(conc_ms) / denom,
                    (crate::nums::wide_f64(busy_ms) / denom * 100.0).min(100.0),
                )
            } else {
                let now_total = self.cur_running.saturating_add(self.cur_waiting);
                (
                    crate::nums::size_f64(now_total),
                    if now_total > 0 { 100.0 } else { 0.0 },
                )
            };

            LoadWindowSnapshot {
                label,
                window_seconds: window_secs,
                observed_seconds: crate::nums::wide_f64(span_ms) / 1_000.0,
                avg_concurrency,
                peak_concurrency,
                peak_running,
                busy_pct,
                requests_completed,
            }
        });

        let now_total = self.cur_running.saturating_add(self.cur_waiting);
        let peak_1m = windows[0].peak_concurrency;
        let avg_5m_ceil = crate::nums::sat_usize(windows[1].avg_concurrency.ceil());
        let estimated_busy = now_total.max(peak_1m).max(avg_5m_ceil);
        let available_slots_estimate = max_slots.saturating_sub(estimated_busy);

        LoadSnapshot {
            max_slots,
            uptime_seconds: crate::nums::wide_f64(now_ms) / 1_000.0,
            running: self.cur_running,
            waiting: self.cur_waiting,
            available_slots_estimate,
            windows,
        }
    }
}

/// Coarse engine step phase tracked in lock-free atomics for live `/health`, `/metrics`,
/// and watchdog stall diagnostics even when `ds-engine-core` is blocked inside CUDA.
#[expect(
    clippy::exhaustive_enums,
    reason = "closed set; the numeric codes are published in the ds_engine_step_phase help text"
)]
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlightPhase {
    /// No engine step is running.
    Idle = 0,
    /// Large chunked prefill.
    PrefillLarge = 1,
    /// Small prefill.
    PrefillSmall = 2,
    /// Batched decode.
    DecodeBatched = 3,
    /// Decode with `DSpark` speculation.
    DecodeDspark = 4,
    /// Saving a prefix-cache snapshot.
    PrefixSave = 5,
    /// Restoring a prefix-cache snapshot.
    PrefixRestore = 6,
    /// Flushing asynchronous prefill work.
    FlushAsyncPrefill = 7,
}

impl FlightPhase {
    /// Decodes a stored phase code; unknown codes read as `Idle`.
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::PrefillLarge,
            2 => Self::PrefillSmall,
            3 => Self::DecodeBatched,
            4 => Self::DecodeDspark,
            5 => Self::PrefixSave,
            6 => Self::PrefixRestore,
            7 => Self::FlushAsyncPrefill,
            _ => Self::Idle,
        }
    }

    /// Returns the numeric phase code stored in the flight recorder.
    #[expect(
        clippy::as_conversions,
        reason = "reads the #[repr(u8)] discriminant, the single source of the phase codes"
    )]
    pub fn code(self) -> u8 {
        self as u8
    }

    /// Returns the snake-case phase name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::PrefillLarge => "prefill_large",
            Self::PrefillSmall => "prefill_small",
            Self::DecodeBatched => "decode_batched",
            Self::DecodeDspark => "decode_dspark",
            Self::PrefixSave => "prefix_save",
            Self::PrefixRestore => "prefix_restore",
            Self::FlushAsyncPrefill => "flush_async_prefill",
        }
    }
}

/// Fine-grained sub-operation within an active engine step.
#[expect(
    clippy::exhaustive_enums,
    reason = "closed set; the numeric codes are published in the ds_engine_step_subop help text"
)]
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlightSubop {
    /// No sub-operation recorded.
    None = 0,
    /// Engram table gather.
    EngramGather = 1,
    /// GPU execution.
    GpuExec = 2,
    /// Waiting for router outputs.
    RoutesSync = 3,
    /// Staging cold experts.
    ColdStage = 4,
    /// Stream synchronization.
    StreamSync = 5,
    /// `DSpark` draft.
    DsparkDraft = 6,
    /// `DSpark` verification.
    DsparkVerify = 7,
    /// Expert hot swap.
    HotSwap = 8,
    /// Draining the window bounce buffer.
    WinBounceDrain = 9,
}

impl FlightSubop {
    /// Decodes a stored sub-operation code; unknown codes read as `None`.
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::EngramGather,
            2 => Self::GpuExec,
            3 => Self::RoutesSync,
            4 => Self::ColdStage,
            5 => Self::StreamSync,
            6 => Self::DsparkDraft,
            7 => Self::DsparkVerify,
            8 => Self::HotSwap,
            9 => Self::WinBounceDrain,
            _ => Self::None,
        }
    }

    /// Returns the numeric sub-operation code stored in the flight recorder.
    #[expect(
        clippy::as_conversions,
        reason = "reads the #[repr(u8)] discriminant, the single source of the sub-operation codes"
    )]
    pub fn code(self) -> u8 {
        self as u8
    }

    /// Returns the snake-case sub-operation name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::EngramGather => "engram_gather",
            Self::GpuExec => "gpu_exec",
            Self::RoutesSync => "routes_sync",
            Self::ColdStage => "cold_stage",
            Self::StreamSync => "stream_sync",
            Self::DsparkDraft => "dspark_draft",
            Self::DsparkVerify => "dspark_verify",
            Self::HotSwap => "hot_swap",
            Self::WinBounceDrain => "win_bounce_drain",
        }
    }
}

/// Instantaneous, lock-free snapshot of what `ds-engine-core` is doing right now.
#[derive(Debug, Clone)]
pub struct FlightSnapshot {
    /// Current step phase.
    pub phase: FlightPhase,
    /// Current transformer layer, or `None` outside the layer loop.
    pub layer: Option<u8>,
    /// Current sub-operation.
    pub subop: FlightSubop,
    /// Token or sequence batch size of the current step.
    pub batch: usize,
    /// Engine steps entered since startup.
    pub step_seq: u64,
    /// Milliseconds the current step has run (0 when idle).
    pub inflight_ms: u64,
    /// Requests running.
    pub running: usize,
    /// Requests waiting.
    pub waiting: usize,
    /// Host RAM available for new allocations, from `/proc/meminfo`.
    pub host_ram_available_bytes: Option<u64>,
    /// Host RAM pinned for the slots' compressed KV.
    pub kv_host_pinned_bytes: u64,
    /// Free VRAM summed over the rig GPUs, from the last refresh.
    pub rig_vram_free_bytes: Option<u64>,
}

const TTFT_BUCKETS: &[f64] = &[
    0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0,
    20.0, 40.0, 80.0, 160.0, 640.0, 2560.0,
];

const ITL_BUCKETS: &[f64] = &[
    0.001, 0.002, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3,
    0.4, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0,
];

const REQUEST_LATENCY_BUCKETS: &[f64] = &[
    0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0, 120.0,
    240.0, 480.0, 960.0, 1920.0, 7680.0,
];

const TOKEN_COUNT_BUCKETS: &[f64] = &[
    1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0, 20000.0,
    50000.0, 100_000.0, 200_000.0, 500_000.0, 1_048_576.0,
];

/// Per-request totals passed to [`EngineMetrics::record_request_finished`].
#[derive(Debug, Clone, Copy)]
pub struct FinishedRequest<'a> {
    /// Prompt tokens of the request.
    pub prompt_tokens: usize,
    /// Prompt tokens served from the prefix cache.
    pub cached_tokens: usize,
    /// Generated tokens.
    pub output_tokens: usize,
    /// Finish reason, such as `"stop"` or `"length"`.
    pub finish_reason: &'a str,
    /// Seconds spent waiting for admission.
    pub queue_secs: f64,
    /// Seconds spent in prefill.
    pub prefill_secs: f64,
    /// Seconds from queueing to the first token.
    pub ttft_secs: f64,
    /// Seconds from the first token to completion.
    pub decode_secs: f64,
    /// Seconds from queueing to completion.
    pub e2e_secs: f64,
    /// `DSpark` speculation steps run for the request.
    pub dspark_steps: usize,
    /// Draft tokens proposed for the request.
    pub dspark_draft_tokens: usize,
    /// Draft tokens accepted for the request.
    pub dspark_accepted: usize,
}

/// Lock-free fixed-bucket Prometheus histogram storing sum in nanoseconds (or micro-units).
#[derive(Debug)]
pub struct AtomicHistogram {
    bounds: &'static [f64],
    /// Non-cumulative per-bucket counts (`len == bounds.len()`); `+Inf` is `count`.
    buckets: Vec<AtomicU64>,
    count: AtomicU64,
    /// Sum stored as fixed-point `value * scale` so updates stay lock-free.
    sum_scaled: AtomicU64,
    scale: f64,
}

impl AtomicHistogram {
    fn new(bounds: &'static [f64], scale: f64) -> Self {
        let mut buckets = Vec::with_capacity(bounds.len());
        for _ in 0..bounds.len() {
            buckets.push(AtomicU64::new(0));
        }
        Self {
            bounds,
            buckets,
            count: AtomicU64::new(0),
            sum_scaled: AtomicU64::new(0),
            scale,
        }
    }

    /// Return the cumulative sum and count for lock-free throughput reporting.
    pub fn sum_and_count(&self) -> (f64, u64) {
        let count = self.count.load(Ordering::Relaxed);
        let sum = crate::nums::wide_f64(self.sum_scaled.load(Ordering::Relaxed)) / self.scale;
        (sum, count)
    }

    /// Records one observation; negative and non-finite values are ignored.
    #[inline]
    pub fn observe(&self, value: f64) {
        if !value.is_finite() || value < 0.0 {
            return;
        }
        let idx = self.bounds.partition_point(|&b| b < value);
        if idx < self.buckets.len() {
            self.buckets[idx].fetch_add(1, Ordering::Relaxed);
        }
        self.count.fetch_add(1, Ordering::Relaxed);
        let scaled = crate::nums::sat_u64((value * self.scale).round().max(0.0));
        self.sum_scaled.fetch_add(scaled, Ordering::Relaxed);
    }

    fn render(&self, out: &mut String, name: &str, help: &str, labels: &str) {
        let _ = writeln!(out, "# HELP {name} {help}");
        let _ = writeln!(out, "# TYPE {name} histogram");
        let mut cumulative = 0u64;
        for (bound, counter) in self.bounds.iter().zip(self.buckets.iter()) {
            cumulative += counter.load(Ordering::Relaxed);
            let _ = writeln!(
                out,
                "{name}_bucket{{{labels},le=\"{bound}\"}} {cumulative}"
            );
        }
        let total_count = self.count.load(Ordering::Relaxed);
        let total_sum = crate::nums::wide_f64(self.sum_scaled.load(Ordering::Relaxed)) / self.scale;
        let _ = writeln!(out, "{name}_bucket{{{labels},le=\"+Inf\"}} {total_count}");
        let _ = writeln!(out, "{name}_sum{{{labels}}} {total_sum:.6}");
        let _ = writeln!(out, "{name}_count{{{labels}}} {total_count}");
    }
}

/// Shared lock-free metrics store owned by `EngineCore` and exposed via `GET /metrics`.
pub struct EngineMetrics {
    started_at: Instant,
    start_unix_secs: f64,

    // Live scheduler & KV gauges
    /// Requests in the running batch.
    pub requests_running: AtomicUsize,
    /// Requests waiting for admission.
    pub requests_waiting: AtomicUsize,
    /// KV blocks in use.
    pub kv_blocks_used: AtomicUsize,
    /// Total KV blocks.
    pub kv_blocks_total: AtomicUsize,
    /// Resident pinned host prefix KV snapshots.
    pub prefix_cache_snapshots: AtomicUsize,
    /// Host RAM pinned for the slots' compressed KV.
    pub kv_host_pinned_bytes: AtomicU64,

    /// Per GPU: observed backbone routes, VRAM hits, published promotions, and uploaded bytes.
    pub(crate) gguf_expert_counts: [[AtomicU64; 4]; ds_config::hw::NUM_GPUS],

    // Token & prefix-cache counters
    /// Prompt tokens of finished requests.
    pub prompt_tokens_total: AtomicU64,
    /// Generated tokens of finished requests.
    pub generation_tokens_total: AtomicU64,
    /// Prompt tokens looked up in the prefix cache.
    pub prefix_cache_queries_total: AtomicU64,
    /// Prompt tokens served from the prefix cache.
    pub prefix_cache_hits_total: AtomicU64,

    // Request completion counters by finish reason
    /// Requests that finished with reason `stop`.
    pub request_success_stop: AtomicU64,
    /// Requests that finished with reason `length`.
    pub request_success_length: AtomicU64,
    /// Requests that finished with any other reason.
    pub request_success_abort: AtomicU64,
    /// Preemptions (exported for vLLM compatibility).
    pub num_preemptions_total: AtomicU64,
    /// Admission rejections for exceeding the context limit.
    pub admission_rejections_context: AtomicU64,
    /// Admission rejections for exhausted KV cache.
    pub admission_rejections_kv_oom: AtomicU64,
    /// Admission rejections for any other reason.
    pub admission_rejections_other: AtomicU64,

    // Speculative decoding (DSpark-5) counters
    /// Speculative draft steps.
    pub spec_decode_num_drafts_total: AtomicU64,
    /// Proposed draft tokens.
    pub spec_decode_num_draft_tokens_total: AtomicU64,
    /// Accepted draft tokens.
    pub spec_decode_num_accepted_tokens_total: AtomicU64,

    // Latency & length histograms (exact vLLM V1 names)
    /// Time to first token, in seconds.
    pub ttft_seconds: AtomicHistogram,
    /// Inter-token latency, in seconds.
    pub itl_seconds: AtomicHistogram,
    /// Per-request time per output token, in seconds.
    pub tpot_seconds: AtomicHistogram,
    /// End-to-end request latency, in seconds.
    pub e2e_latency_seconds: AtomicHistogram,
    /// Time spent waiting for admission, in seconds.
    pub queue_time_seconds: AtomicHistogram,
    /// Time spent in prefill, in seconds.
    pub prefill_time_seconds: AtomicHistogram,
    /// Time spent in decode, in seconds.
    pub decode_time_seconds: AtomicHistogram,
    /// Prompt tokens per request.
    pub request_prompt_tokens: AtomicHistogram,
    /// Generated tokens per request.
    pub request_generation_tokens: AtomicHistogram,

    // HTTP route counters (responses, chat_completions, models, health, metrics)
    /// `/v1/responses` replies with a 2xx status.
    pub http_responses_2xx: AtomicU64,
    /// `/v1/responses` replies with a 4xx status.
    pub http_responses_4xx: AtomicU64,
    /// `/v1/responses` replies with any other status.
    pub http_responses_5xx: AtomicU64,
    /// `/v1/chat/completions` replies with a 2xx status.
    pub http_chat_2xx: AtomicU64,
    /// `/v1/chat/completions` replies with a 4xx status.
    pub http_chat_4xx: AtomicU64,
    /// `/v1/chat/completions` replies with any other status.
    pub http_chat_5xx: AtomicU64,
    /// `/v1/models` replies.
    pub http_models_2xx: AtomicU64,
    /// `/health` replies.
    pub http_health_2xx: AtomicU64,
    /// `/metrics` replies.
    pub http_metrics_2xx: AtomicU64,

    // Lock-free engine step flight recorder (zero CUDA calls; readable during GPU stalls)
    /// Current [`FlightPhase`] code.
    pub flight_phase: AtomicU8,
    /// Current layer, or `u8::MAX` outside the layer loop.
    pub flight_layer: AtomicU8,
    /// Current [`FlightSubop`] code.
    pub flight_subop: AtomicU8,
    /// Batch size of the current step.
    pub flight_batch: AtomicUsize,
    /// Engine steps entered since startup.
    pub flight_step_seq: AtomicU64,
    /// Start of the current step in milliseconds since startup, or 0 when idle.
    pub flight_started_ms: AtomicU64,
    /// Watchdog stall alerts emitted.
    pub watchdog_stalls_total: AtomicU64,
    rig_vram_free_mib: AtomicU64,
    max_slots: AtomicUsize,
    load_ring: Mutex<LoadRing>,
}

impl std::fmt::Debug for EngineMetrics {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EngineMetrics")
            .field("started_at", &self.started_at)
            .field("requests_running", &self.requests_running)
            .field("requests_waiting", &self.requests_waiting)
            .finish_non_exhaustive()
    }
}

impl EngineMetrics {
    /// Creates a metrics store with all counters at zero and the clock started now.
    pub fn new() -> Self {
        let start_unix_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0.0, |d| d.as_secs_f64());
        Self {
            started_at: Instant::now(),
            start_unix_secs,
            requests_running: AtomicUsize::new(0),
            requests_waiting: AtomicUsize::new(0),
            kv_blocks_used: AtomicUsize::new(0),
            kv_blocks_total: AtomicUsize::new(0),
            prefix_cache_snapshots: AtomicUsize::new(0),
            kv_host_pinned_bytes: AtomicU64::new(0),
            gguf_expert_counts: Default::default(),
            prompt_tokens_total: AtomicU64::new(0),
            generation_tokens_total: AtomicU64::new(0),
            prefix_cache_queries_total: AtomicU64::new(0),
            prefix_cache_hits_total: AtomicU64::new(0),
            request_success_stop: AtomicU64::new(0),
            request_success_length: AtomicU64::new(0),
            request_success_abort: AtomicU64::new(0),
            num_preemptions_total: AtomicU64::new(0),
            admission_rejections_context: AtomicU64::new(0),
            admission_rejections_kv_oom: AtomicU64::new(0),
            admission_rejections_other: AtomicU64::new(0),
            spec_decode_num_drafts_total: AtomicU64::new(0),
            spec_decode_num_draft_tokens_total: AtomicU64::new(0),
            spec_decode_num_accepted_tokens_total: AtomicU64::new(0),
            ttft_seconds: AtomicHistogram::new(TTFT_BUCKETS, 1_000_000.0),
            itl_seconds: AtomicHistogram::new(ITL_BUCKETS, 1_000_000.0),
            tpot_seconds: AtomicHistogram::new(ITL_BUCKETS, 1_000_000.0),
            e2e_latency_seconds: AtomicHistogram::new(REQUEST_LATENCY_BUCKETS, 1_000_000.0),
            queue_time_seconds: AtomicHistogram::new(REQUEST_LATENCY_BUCKETS, 1_000_000.0),
            prefill_time_seconds: AtomicHistogram::new(REQUEST_LATENCY_BUCKETS, 1_000_000.0),
            decode_time_seconds: AtomicHistogram::new(REQUEST_LATENCY_BUCKETS, 1_000_000.0),
            request_prompt_tokens: AtomicHistogram::new(TOKEN_COUNT_BUCKETS, 1.0),
            request_generation_tokens: AtomicHistogram::new(TOKEN_COUNT_BUCKETS, 1.0),
            http_responses_2xx: AtomicU64::new(0),
            http_responses_4xx: AtomicU64::new(0),
            http_responses_5xx: AtomicU64::new(0),
            http_chat_2xx: AtomicU64::new(0),
            http_chat_4xx: AtomicU64::new(0),
            http_chat_5xx: AtomicU64::new(0),
            http_models_2xx: AtomicU64::new(0),
            http_health_2xx: AtomicU64::new(0),
            http_metrics_2xx: AtomicU64::new(0),
            flight_phase: AtomicU8::new(FlightPhase::Idle.code()),
            flight_layer: AtomicU8::new(u8::MAX),
            flight_subop: AtomicU8::new(FlightSubop::None.code()),
            flight_batch: AtomicUsize::new(0),
            flight_step_seq: AtomicU64::new(0),
            flight_started_ms: AtomicU64::new(0),
            watchdog_stalls_total: AtomicU64::new(0),
            rig_vram_free_mib: AtomicU64::new(u64::MAX),
            max_slots: AtomicUsize::new(0),
            load_ring: Mutex::new(LoadRing::new()),
        }
    }

    /// Sets the slot count used by load snapshots.
    pub fn set_max_slots(&self, max_slots: usize) {
        self.max_slots.store(max_slots, Ordering::Relaxed);
    }

    /// Snapshot instantaneous and rolling (`1m`, `5m`, `15m`, `30m`, `60m`) server load.
    pub fn load_snapshot(&self, max_slots_override: Option<usize>) -> LoadSnapshot {
        let max_slots =
            max_slots_override.unwrap_or_else(|| self.max_slots.load(Ordering::Relaxed));
        let now_ms = crate::nums::total_u64(self.started_at.elapsed().as_millis());
        self.load_ring.lock().snapshot(now_ms, max_slots)
    }

    #[inline]
    fn elapsed_ms_nonzero(&self) -> u64 {
        crate::nums::total_u64(self.started_at.elapsed().as_millis()).max(1)
    }

    /// Records the start of an engine step with `phase` and `batch`.
    #[inline]
    pub fn enter_flight(&self, phase: FlightPhase, batch: usize) {
        self.flight_step_seq.fetch_add(1, Ordering::Relaxed);
        self.flight_batch.store(batch, Ordering::Relaxed);
        self.flight_layer.store(u8::MAX, Ordering::Relaxed);
        self.flight_subop.store(FlightSubop::None.code(), Ordering::Relaxed);
        self.flight_phase.store(phase.code(), Ordering::Relaxed);
        self.flight_started_ms
            .store(self.elapsed_ms_nonzero(), Ordering::Release);
    }

    /// Records the current layer, or `None` outside the layer loop.
    #[inline]
    pub fn set_flight_layer(&self, layer: Option<u8>) {
        self.flight_layer
            .store(layer.unwrap_or(u8::MAX), Ordering::Relaxed);
    }

    /// Records the current sub-operation.
    #[inline]
    pub fn set_flight_subop(&self, subop: FlightSubop) {
        self.flight_subop.store(subop.code(), Ordering::Relaxed);
    }

    /// Records the end of the current engine step.
    #[inline]
    pub fn leave_flight(&self) {
        self.flight_started_ms.store(0, Ordering::Release);
        self.flight_phase
            .store(FlightPhase::Idle.code(), Ordering::Relaxed);
        self.flight_layer.store(u8::MAX, Ordering::Relaxed);
        self.flight_subop
            .store(FlightSubop::None.code(), Ordering::Relaxed);
        self.flight_batch.store(0, Ordering::Relaxed);
    }

    /// Reads the flight recorder and the passive memory gauges without touching CUDA.
    pub fn flight_snapshot(&self) -> FlightSnapshot {
        let started = self.flight_started_ms.load(Ordering::Acquire);
        let phase = FlightPhase::from_u8(self.flight_phase.load(Ordering::Relaxed));
        let raw_layer = self.flight_layer.load(Ordering::Relaxed);
        let layer = if raw_layer == u8::MAX {
            None
        } else {
            Some(raw_layer)
        };
        let subop = FlightSubop::from_u8(self.flight_subop.load(Ordering::Relaxed));
        let batch = self.flight_batch.load(Ordering::Relaxed);
        let step_seq = self.flight_step_seq.load(Ordering::Relaxed);
        let inflight_ms = if started == 0 || phase == FlightPhase::Idle {
            0
        } else {
            self.elapsed_ms_nonzero().saturating_sub(started)
        };
        FlightSnapshot {
            phase,
            layer,
            subop,
            batch,
            step_seq,
            inflight_ms,
            running: self.requests_running.load(Ordering::Relaxed),
            waiting: self.requests_waiting.load(Ordering::Relaxed),
            host_ram_available_bytes: read_host_ram_available_bytes(),
            kv_host_pinned_bytes: self.kv_host_pinned_bytes.load(Ordering::Relaxed),
            rig_vram_free_bytes: self.rig_vram_free_mib().map(|mib| mib * MIB),
        }
    }

    pub(crate) fn refresh_rig_vram(&self) {
        let free_mib = read_rig_vram_free_mib().map_or(u64::MAX, |rows| rows.iter().sum());
        self.rig_vram_free_mib.store(free_mib, Ordering::Relaxed);
    }

    pub(crate) fn rig_vram_free_mib(&self) -> Option<u64> {
        let mib = self.rig_vram_free_mib.load(Ordering::Relaxed);
        (mib != u64::MAX).then_some(mib)
    }

    /// Updates the scheduler and KV gauges and, when the request counts changed, the load ring.
    #[inline]
    pub fn update_scheduler_gauges(
        &self,
        running: usize,
        waiting: usize,
        kv_used: usize,
        kv_total: usize,
        prefix_snapshots: usize,
    ) {
        let prev_running = self.requests_running.swap(running, Ordering::Relaxed);
        let prev_waiting = self.requests_waiting.swap(waiting, Ordering::Relaxed);
        self.kv_blocks_used.store(kv_used, Ordering::Relaxed);
        self.kv_blocks_total.store(kv_total, Ordering::Relaxed);
        self.prefix_cache_snapshots
            .store(prefix_snapshots, Ordering::Relaxed);
        if prev_running != running || prev_waiting != waiting {
            let now_ms = crate::nums::total_u64(self.started_at.elapsed().as_millis());
            self.load_ring.lock().record_state(now_ms, running, waiting);
        }
    }

    /// Counts one admission rejection, classified by keywords in `reason`.
    #[inline]
    pub fn record_admission_rejection(&self, reason: &str) {
        if reason.contains("context") || reason.contains("max_context") || reason.contains("exceed")
        {
            self.admission_rejections_context
                .fetch_add(1, Ordering::Relaxed);
        } else if reason.contains("KV") || reason.contains("cache") || reason.contains("OOM") {
            self.admission_rejections_kv_oom
                .fetch_add(1, Ordering::Relaxed);
        } else {
            self.admission_rejections_other
                .fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Counts one HTTP reply for `handler` by status class.
    #[inline]
    pub fn record_http(&self, handler: &str, status_code: u16) {
        let bucket = status_code / 100;
        match (handler, bucket) {
            ("/v1/responses", 2) => {
                self.http_responses_2xx.fetch_add(1, Ordering::Relaxed);
            }
            ("/v1/responses", 4) => {
                self.http_responses_4xx.fetch_add(1, Ordering::Relaxed);
            }
            ("/v1/responses", _) => {
                self.http_responses_5xx.fetch_add(1, Ordering::Relaxed);
            }
            ("/v1/chat/completions", 2) => {
                self.http_chat_2xx.fetch_add(1, Ordering::Relaxed);
            }
            ("/v1/chat/completions", 4) => {
                self.http_chat_4xx.fetch_add(1, Ordering::Relaxed);
            }
            ("/v1/chat/completions", _) => {
                self.http_chat_5xx.fetch_add(1, Ordering::Relaxed);
            }
            ("/v1/models", _) => {
                self.http_models_2xx.fetch_add(1, Ordering::Relaxed);
            }
            ("/health", _) => {
                self.http_health_2xx.fetch_add(1, Ordering::Relaxed);
            }
            ("/metrics", _) => {
                self.http_metrics_2xx.fetch_add(1, Ordering::Relaxed);
            }
            _ => {}
        }
    }

    /// Records the counters, histograms and load-ring completion for one finished request.
    #[inline]
    pub fn record_request_finished(&self, finished: &FinishedRequest<'_>) {
        let FinishedRequest {
            prompt_tokens,
            cached_tokens,
            output_tokens,
            finish_reason,
            queue_secs,
            prefill_secs,
            ttft_secs,
            decode_secs,
            e2e_secs,
            dspark_steps,
            dspark_draft_tokens,
            dspark_accepted,
        } = *finished;
        self.prompt_tokens_total
            .fetch_add(crate::nums::count_u64(prompt_tokens), Ordering::Relaxed);
        self.generation_tokens_total
            .fetch_add(crate::nums::count_u64(output_tokens), Ordering::Relaxed);
        self.prefix_cache_queries_total
            .fetch_add(crate::nums::count_u64(prompt_tokens), Ordering::Relaxed);
        self.prefix_cache_hits_total.fetch_add(
            crate::nums::count_u64(cached_tokens.min(prompt_tokens)),
            Ordering::Relaxed,
        );

        match finish_reason {
            "stop" => {
                self.request_success_stop.fetch_add(1, Ordering::Relaxed);
            }
            "length" => {
                self.request_success_length.fetch_add(1, Ordering::Relaxed);
            }
            _ => {
                self.request_success_abort.fetch_add(1, Ordering::Relaxed);
            }
        }

        if dspark_steps > 0 {
            self.spec_decode_num_drafts_total
                .fetch_add(crate::nums::count_u64(dspark_steps), Ordering::Relaxed);
            self.spec_decode_num_draft_tokens_total
                .fetch_add(crate::nums::count_u64(dspark_draft_tokens), Ordering::Relaxed);
            self.spec_decode_num_accepted_tokens_total
                .fetch_add(crate::nums::count_u64(dspark_accepted), Ordering::Relaxed);
        }

        self.queue_time_seconds.observe(queue_secs);
        self.prefill_time_seconds.observe(prefill_secs);
        if output_tokens > 0 {
            self.ttft_seconds.observe(ttft_secs);
            self.decode_time_seconds.observe(decode_secs);
        }
        self.e2e_latency_seconds.observe(e2e_secs);

        // vLLM V1 spec: TPOT is (e2e - ttft) / (output_tokens - 1), recorded as 0.0 when output_tokens <= 1.
        let tpot = if output_tokens > 1 {
            (e2e_secs - ttft_secs).max(0.0) / crate::nums::size_f64(output_tokens - 1)
        } else {
            0.0
        };
        self.tpot_seconds.observe(tpot);
        self.request_prompt_tokens
            .observe(crate::nums::size_f64(prompt_tokens));
        self.request_generation_tokens
            .observe(crate::nums::size_f64(output_tokens));
        let now_ms = crate::nums::total_u64(self.started_at.elapsed().as_millis());
        self.load_ring.lock().record_completion(now_ms);
    }

    /// Render all metrics in Prometheus text exposition format (0.0.4), matching vLLM V1 names.
    pub fn render_prometheus(&self, model_name: &str) -> String {
        let escaped_model = escape_prom_label(model_name);
        let labels = format!("engine=\"0\",model_name=\"{escaped_model}\"");
        let mut out = String::with_capacity(16 * 1024);

        self.render_scheduler_gauges(&mut out, &labels);
        self.render_prefix_cache(&mut out, &labels);
        self.render_request_counters(&mut out, &labels);
        self.render_spec_decode(&mut out, &labels);
        self.render_histograms(&mut out, &labels);
        self.render_http(&mut out);
        self.render_process(&mut out);
        self.render_flight(&mut out, &labels);
        self.render_load(&mut out, &labels);
        out
    }

    /// Writes the running/waiting request and KV-cache usage gauges.
    fn render_scheduler_gauges(&self, out: &mut String, labels: &str) {
        let running = self.requests_running.load(Ordering::Relaxed);
        let waiting = self.requests_waiting.load(Ordering::Relaxed);
        let kv_used = self.kv_blocks_used.load(Ordering::Relaxed);
        let kv_total = self.kv_blocks_total.load(Ordering::Relaxed);
        let kv_perc = if kv_total > 0 {
            (crate::nums::size_f64(kv_used) / crate::nums::size_f64(kv_total)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        // --- Live scheduler & KV cache gauges ---
        let _ = writeln!(
            out,
            "# HELP vllm:num_requests_running Number of requests in model execution batches."
        );
        let _ = writeln!(out, "# TYPE vllm:num_requests_running gauge");
        let _ = writeln!(out, "vllm:num_requests_running{{{labels}}} {running}");

        let _ = writeln!(
            out,
            "# HELP vllm:num_requests_waiting Number of requests waiting to be processed."
        );
        let _ = writeln!(out, "# TYPE vllm:num_requests_waiting gauge");
        let _ = writeln!(out, "vllm:num_requests_waiting{{{labels}}} {waiting}");

        let _ = writeln!(
            out,
            "# HELP vllm:num_requests_swapped Number of requests swapped to CPU."
        );
        let _ = writeln!(out, "# TYPE vllm:num_requests_swapped gauge");
        let _ = writeln!(out, "vllm:num_requests_swapped{{{labels}}} 0");

        let _ = writeln!(
            out,
            "# HELP vllm:kv_cache_usage_perc KV-cache usage. 1 means 100 percent usage."
        );
        let _ = writeln!(out, "# TYPE vllm:kv_cache_usage_perc gauge");
        let _ = writeln!(out, "vllm:kv_cache_usage_perc{{{labels}}} {kv_perc:.6}");

        let _ = writeln!(
            out,
            "# HELP vllm:gpu_cache_usage_perc GPU KV-cache usage. 1 means 100 percent usage."
        );
        let _ = writeln!(out, "# TYPE vllm:gpu_cache_usage_perc gauge");
        let _ = writeln!(out, "vllm:gpu_cache_usage_perc{{{labels}}} {kv_perc:.6}");
    }

    /// Writes the prefix-cache counters, hit rate, snapshot gauge and expert counters.
    fn render_prefix_cache(&self, out: &mut String, labels: &str) {
        let snapshots = self.prefix_cache_snapshots.load(Ordering::Relaxed);
        let cache_queries = self.prefix_cache_queries_total.load(Ordering::Relaxed);
        let cache_hits = self.prefix_cache_hits_total.load(Ordering::Relaxed);
        let cache_hit_rate = if cache_queries > 0 {
            (crate::nums::wide_f64(cache_hits) / crate::nums::wide_f64(cache_queries)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        // --- Prefix cache hit rate & counters ---
        let _ = writeln!(
            out,
            "# HELP vllm:prefix_cache_queries_total Prefix cache queries, in terms of number of queried tokens."
        );
        let _ = writeln!(out, "# TYPE vllm:prefix_cache_queries_total counter");
        let _ = writeln!(
            out,
            "vllm:prefix_cache_queries_total{{{labels}}} {cache_queries}"
        );

        let _ = writeln!(
            out,
            "# HELP vllm:prefix_cache_hits_total Prefix cache hits, in terms of number of cached tokens."
        );
        let _ = writeln!(out, "# TYPE vllm:prefix_cache_hits_total counter");
        let _ = writeln!(out, "vllm:prefix_cache_hits_total{{{labels}}} {cache_hits}");

        let _ = writeln!(
            out,
            "# HELP vllm:gpu_prefix_cache_queries_total GPU prefix cache queries, in terms of number of queried tokens."
        );
        let _ = writeln!(out, "# TYPE vllm:gpu_prefix_cache_queries_total counter");
        let _ = writeln!(
            out,
            "vllm:gpu_prefix_cache_queries_total{{{labels}}} {cache_queries}"
        );

        let _ = writeln!(
            out,
            "# HELP vllm:gpu_prefix_cache_hits_total GPU prefix cache hits, in terms of number of cached tokens."
        );
        let _ = writeln!(out, "# TYPE vllm:gpu_prefix_cache_hits_total counter");
        let _ = writeln!(
            out,
            "vllm:gpu_prefix_cache_hits_total{{{labels}}} {cache_hits}"
        );

        let _ = writeln!(
            out,
            "# HELP vllm:prefix_cache_hit_rate Cumulative prefix cache token hit ratio (0.0-1.0)."
        );
        let _ = writeln!(out, "# TYPE vllm:prefix_cache_hit_rate gauge");
        let _ = writeln!(
            out,
            "vllm:prefix_cache_hit_rate{{{labels}}} {cache_hit_rate:.6}"
        );

        let _ = writeln!(
            out,
            "# HELP ds_prefix_cache_snapshots Number of resident pinned DDR4 prefix KV snapshots."
        );
        let _ = writeln!(out, "# TYPE ds_prefix_cache_snapshots gauge");
        let _ = writeln!(out, "ds_prefix_cache_snapshots{{{labels}}} {snapshots}");

        for (index, name) in ["routes", "vram_hits", "promotions", "upload_bytes"]
            .iter()
            .enumerate()
        {
            let _ = writeln!(out, "# TYPE ds_gguf_expert_{name}_total counter");
            for (gpu, counters) in self.gguf_expert_counts.iter().enumerate() {
                let value = counters[index].load(Ordering::Relaxed);
                let _ = writeln!(out, "ds_gguf_expert_{name}_total{{gpu=\"{gpu}\"}} {value}");
            }
        }
    }

    /// Writes the token, request-outcome, preemption and admission counters.
    fn render_request_counters(&self, out: &mut String, labels: &str) {
        let prompt_toks = self.prompt_tokens_total.load(Ordering::Relaxed);
        let gen_toks = self.generation_tokens_total.load(Ordering::Relaxed);
        // --- Token & request counters ---
        let _ = writeln!(
            out,
            "# HELP vllm:prompt_tokens_total Number of prefill tokens processed."
        );
        let _ = writeln!(out, "# TYPE vllm:prompt_tokens_total counter");
        let _ = writeln!(out, "vllm:prompt_tokens_total{{{labels}}} {prompt_toks}");

        let _ = writeln!(
            out,
            "# HELP vllm:generation_tokens_total Number of generation tokens processed."
        );
        let _ = writeln!(out, "# TYPE vllm:generation_tokens_total counter");
        let _ = writeln!(out, "vllm:generation_tokens_total{{{labels}}} {gen_toks}");

        let _ = writeln!(
            out,
            "# HELP vllm:request_success_total Count of successfully processed requests."
        );
        let _ = writeln!(out, "# TYPE vllm:request_success_total counter");
        let _ = writeln!(
            out,
            "vllm:request_success_total{{{labels},finished_reason=\"stop\"}} {}",
            self.request_success_stop.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "vllm:request_success_total{{{labels},finished_reason=\"length\"}} {}",
            self.request_success_length.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "vllm:request_success_total{{{labels},finished_reason=\"abort\"}} {}",
            self.request_success_abort.load(Ordering::Relaxed)
        );

        let _ = writeln!(
            out,
            "# HELP vllm:num_preemptions_total Cumulative number of preemptions from the engine."
        );
        let _ = writeln!(out, "# TYPE vllm:num_preemptions_total counter");
        let _ = writeln!(
            out,
            "vllm:num_preemptions_total{{{labels}}} {}",
            self.num_preemptions_total.load(Ordering::Relaxed)
        );

        let _ = writeln!(
            out,
            "# HELP vllm:admission_rejections_total Number of requests rejected at admission by reason."
        );
        let _ = writeln!(out, "# TYPE vllm:admission_rejections_total counter");
        let _ = writeln!(
            out,
            "vllm:admission_rejections_total{{{labels},reason=\"context_length_exceeded\"}} {}",
            self.admission_rejections_context.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "vllm:admission_rejections_total{{{labels},reason=\"kv_cache_exhausted\"}} {}",
            self.admission_rejections_kv_oom.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "vllm:admission_rejections_total{{{labels},reason=\"other\"}} {}",
            self.admission_rejections_other.load(Ordering::Relaxed)
        );
    }

    /// Writes the speculative-decoding (`DSpark`) counters and rates.
    fn render_spec_decode(&self, out: &mut String, labels: &str) {
        let drafts = self.spec_decode_num_drafts_total.load(Ordering::Relaxed);
        let draft_toks = self
            .spec_decode_num_draft_tokens_total
            .load(Ordering::Relaxed);
        let accepted_toks = self
            .spec_decode_num_accepted_tokens_total
            .load(Ordering::Relaxed);
        let accept_rate = if draft_toks > 0 {
            (crate::nums::wide_f64(accepted_toks) / crate::nums::wide_f64(draft_toks)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let mean_accept_len = if drafts > 0 {
            1.0 + (crate::nums::wide_f64(accepted_toks) / crate::nums::wide_f64(drafts))
        } else {
            1.0
        };
        // --- Speculative decoding (DSpark-5) metrics ---
        let _ = writeln!(
            out,
            "# HELP vllm:spec_decode_num_drafts_total Number of spec decoding drafts."
        );
        let _ = writeln!(out, "# TYPE vllm:spec_decode_num_drafts_total counter");
        let _ = writeln!(
            out,
            "vllm:spec_decode_num_drafts_total{{{labels}}} {drafts}"
        );

        let _ = writeln!(
            out,
            "# HELP vllm:spec_decode_num_draft_tokens_total Number of draft tokens."
        );
        let _ = writeln!(out, "# TYPE vllm:spec_decode_num_draft_tokens_total counter");
        let _ = writeln!(
            out,
            "vllm:spec_decode_num_draft_tokens_total{{{labels}}} {draft_toks}"
        );

        let _ = writeln!(
            out,
            "# HELP vllm:spec_decode_num_accepted_tokens_total Number of accepted tokens."
        );
        let _ = writeln!(
            out,
            "# TYPE vllm:spec_decode_num_accepted_tokens_total counter"
        );
        let _ = writeln!(
            out,
            "vllm:spec_decode_num_accepted_tokens_total{{{labels}}} {accepted_toks}"
        );

        let _ = writeln!(
            out,
            "# HELP vllm:spec_decode_draft_acceptance_rate Cumulative speculative draft token acceptance rate (0.0-1.0)."
        );
        let _ = writeln!(out, "# TYPE vllm:spec_decode_draft_acceptance_rate gauge");
        let _ = writeln!(
            out,
            "vllm:spec_decode_draft_acceptance_rate{{{labels}}} {accept_rate:.6}"
        );

        let _ = writeln!(
            out,
            "# HELP vllm:spec_decode_mean_acceptance_length Mean tokens accepted per speculative step including bonus token."
        );
        let _ = writeln!(out, "# TYPE vllm:spec_decode_mean_acceptance_length gauge");
        let _ = writeln!(
            out,
            "vllm:spec_decode_mean_acceptance_length{{{labels}}} {mean_accept_len:.6}"
        );
    }

    /// Writes the latency and token-count histograms.
    fn render_histograms(&self, out: &mut String, labels: &str) {
        // --- Latency & token-count histograms ---
        self.ttft_seconds.render(
            out,
            "vllm:time_to_first_token_seconds",
            "Histogram of time to first token in seconds.",
            labels,
        );
        self.itl_seconds.render(
            out,
            "vllm:inter_token_latency_seconds",
            "Histogram of inter-token latency in seconds.",
            labels,
        );
        self.tpot_seconds.render(
            out,
            "vllm:request_time_per_output_token_seconds",
            "Histogram of per-request time per output token in seconds.",
            labels,
        );
        self.e2e_latency_seconds.render(
            out,
            "vllm:e2e_request_latency_seconds",
            "Histogram of end to end request latency in seconds.",
            labels,
        );
        self.queue_time_seconds.render(
            out,
            "vllm:request_queue_time_seconds",
            "Histogram of time spent in WAITING phase for request.",
            labels,
        );
        self.prefill_time_seconds.render(
            out,
            "vllm:request_prefill_time_seconds",
            "Histogram of time spent in PREFILL phase for request.",
            labels,
        );
        self.decode_time_seconds.render(
            out,
            "vllm:request_decode_time_seconds",
            "Histogram of time spent in DECODE phase for request.",
            labels,
        );
        self.request_prompt_tokens.render(
            out,
            "vllm:request_prompt_tokens",
            "Number of prefill tokens processed per request.",
            labels,
        );
        self.request_generation_tokens.render(
            out,
            "vllm:request_generation_tokens",
            "Number of generation tokens processed per request.",
            labels,
        );
    }

    /// Writes the HTTP request counters.
    fn render_http(&self, out: &mut String) {
        // --- HTTP counters ---
        let _ = writeln!(
            out,
            "# HELP http_requests_total Total HTTP requests handled by endpoint and status class."
        );
        let _ = writeln!(out, "# TYPE http_requests_total counter");
        let _ = writeln!(
            out,
            "http_requests_total{{handler=\"/v1/responses\",method=\"POST\",status=\"2xx\"}} {}",
            self.http_responses_2xx.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "http_requests_total{{handler=\"/v1/responses\",method=\"POST\",status=\"4xx\"}} {}",
            self.http_responses_4xx.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "http_requests_total{{handler=\"/v1/responses\",method=\"POST\",status=\"5xx\"}} {}",
            self.http_responses_5xx.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "http_requests_total{{handler=\"/v1/chat/completions\",method=\"POST\",status=\"2xx\"}} {}",
            self.http_chat_2xx.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "http_requests_total{{handler=\"/v1/chat/completions\",method=\"POST\",status=\"4xx\"}} {}",
            self.http_chat_4xx.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "http_requests_total{{handler=\"/v1/chat/completions\",method=\"POST\",status=\"5xx\"}} {}",
            self.http_chat_5xx.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "http_requests_total{{handler=\"/v1/models\",method=\"GET\",status=\"2xx\"}} {}",
            self.http_models_2xx.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "http_requests_total{{handler=\"/health\",method=\"GET\",status=\"2xx\"}} {}",
            self.http_health_2xx.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "http_requests_total{{handler=\"/metrics\",method=\"GET\",status=\"2xx\"}} {}",
            self.http_metrics_2xx.load(Ordering::Relaxed)
        );
    }

    /// Writes the process start time, uptime, RSS and open-file gauges.
    fn render_process(&self, out: &mut String) {
        // --- Process metrics ---
        let uptime = self.started_at.elapsed().as_secs_f64();
        let _ = writeln!(
            out,
            "# HELP process_start_time_seconds Start time of the process since unix epoch in seconds."
        );
        let _ = writeln!(out, "# TYPE process_start_time_seconds gauge");
        let _ = writeln!(out, "process_start_time_seconds {:.3}", self.start_unix_secs);

        let _ = writeln!(
            out,
            "# HELP process_uptime_seconds Process uptime in seconds."
        );
        let _ = writeln!(out, "# TYPE process_uptime_seconds gauge");
        let _ = writeln!(out, "process_uptime_seconds {uptime:.3}");

        if let Some(rss_bytes) = read_proc_rss_bytes() {
            let _ = writeln!(
                out,
                "# HELP process_resident_memory_bytes Resident memory size in bytes."
            );
            let _ = writeln!(out, "# TYPE process_resident_memory_bytes gauge");
            let _ = writeln!(out, "process_resident_memory_bytes {rss_bytes}");
        }
        if let Some(open_fds) = read_proc_open_fds() {
            let _ = writeln!(
                out,
                "# HELP process_open_fds Number of open file descriptors."
            );
            let _ = writeln!(out, "# TYPE process_open_fds gauge");
            let _ = writeln!(out, "process_open_fds {open_fds}");
        }
    }

    /// Writes the engine flight-recorder, watchdog and free-memory gauges.
    fn render_flight(&self, out: &mut String, labels: &str) {
        // --- Engine flight recorder & NUMA memory telemetry (CUDA-free, live during stalls) ---
        let snap = self.flight_snapshot();
        let _ = writeln!(
            out,
            "# HELP ds_engine_step_inflight_seconds Duration of the currently executing GPU engine step in seconds (0 when idle)."
        );
        let _ = writeln!(out, "# TYPE ds_engine_step_inflight_seconds gauge");
        let _ = writeln!(
            out,
            "ds_engine_step_inflight_seconds{{{labels}}} {:.3}",
            crate::nums::wide_f64(snap.inflight_ms) / 1000.0
        );
        let _ = writeln!(
            out,
            "# HELP ds_engine_step_phase Active engine step phase enum (0=idle,1=prefill_large,2=prefill_small,3=decode_batched,4=decode_dspark,5=prefix_save,6=prefix_restore,7=flush_async_prefill)."
        );
        let _ = writeln!(out, "# TYPE ds_engine_step_phase gauge");
        let _ = writeln!(
            out,
            "ds_engine_step_phase{{{labels}}} {}",
            snap.phase.code()
        );
        let _ = writeln!(
            out,
            "# HELP ds_engine_step_layer Active transformer layer index (-1 when outside layer loop)."
        );
        let _ = writeln!(out, "# TYPE ds_engine_step_layer gauge");
        let _ = writeln!(
            out,
            "ds_engine_step_layer{{{labels}}} {}",
            snap.layer.map_or(-1, i32::from)
        );
        let _ = writeln!(
            out,
            "# HELP ds_engine_step_subop Active engine sub-operation enum (0=none,1=engram_gather,2=gpu_exec,3=routes_sync,4=cold_stage,5=stream_sync,6=dspark_draft,7=dspark_verify,8=hot_swap,9=win_bounce_drain)."
        );
        let _ = writeln!(out, "# TYPE ds_engine_step_subop gauge");
        let _ = writeln!(
            out,
            "ds_engine_step_subop{{{labels}}} {}",
            snap.subop.code()
        );
        let _ = writeln!(
            out,
            "# HELP ds_engine_step_batch Token or sequence batch size of the active engine step."
        );
        let _ = writeln!(out, "# TYPE ds_engine_step_batch gauge");
        let _ = writeln!(out, "ds_engine_step_batch{{{labels}}} {}", snap.batch);
        let _ = writeln!(
            out,
            "# HELP ds_engine_steps_total Total engine steps entered since startup."
        );
        let _ = writeln!(out, "# TYPE ds_engine_steps_total counter");
        let _ = writeln!(out, "ds_engine_steps_total{{{labels}}} {}", snap.step_seq);
        let _ = writeln!(
            out,
            "# HELP ds_watchdog_stalls_total Total watchdog stall alerts emitted (>60s single engine step)."
        );
        let _ = writeln!(out, "# TYPE ds_watchdog_stalls_total counter");
        let _ = writeln!(
            out,
            "ds_watchdog_stalls_total{{{labels}}} {}",
            self.watchdog_stalls_total.load(Ordering::Relaxed)
        );
        if let Some(vram_free) = snap.rig_vram_free_bytes {
            let _ = writeln!(
                out,
                "# HELP ds_rig_vram_free_bytes Aggregate free VRAM bytes across the four server60 RTX 3090s."
            );
            let _ = writeln!(out, "# TYPE ds_rig_vram_free_bytes gauge");
            let _ = writeln!(out, "ds_rig_vram_free_bytes{{{labels}}} {vram_free}");
        }
        if let Some(ram_free) = snap.host_ram_available_bytes {
            let _ = writeln!(
                out,
                "# HELP ds_host_ram_available_bytes Available host RAM bytes reported by /proc/meminfo."
            );
            let _ = writeln!(out, "# TYPE ds_host_ram_available_bytes gauge");
            let _ = writeln!(out, "ds_host_ram_available_bytes{{{labels}}} {ram_free}");
        }
        let _ = writeln!(
            out,
            "# HELP ds_kv_host_pinned_bytes Host RAM pinned for the slots' compressed KV."
        );
        let _ = writeln!(out, "# TYPE ds_kv_host_pinned_bytes gauge");
        let _ = writeln!(
            out,
            "ds_kv_host_pinned_bytes{{{labels}}} {}",
            snap.kv_host_pinned_bytes
        );
    }

    /// Writes the rolling concurrency load gauges.
    fn render_load(&self, out: &mut String, labels: &str) {
        // --- Rolling concurrency load telemetry (1m, 5m, 15m, 30m, 60m) ---
        let load = self.load_snapshot(None);
        let _ = writeln!(
            out,
            "# HELP ds_server_available_slots_estimate Conservative estimate of free concurrent request slots considering recent load."
        );
        let _ = writeln!(out, "# TYPE ds_server_available_slots_estimate gauge");
        let _ = writeln!(
            out,
            "ds_server_available_slots_estimate{{{labels}}} {}",
            load.available_slots_estimate
        );
        let _ = writeln!(
            out,
            "# HELP ds_server_load_avg_concurrency Time-weighted average running+waiting concurrency over rolling lookback windows."
        );
        let _ = writeln!(out, "# TYPE ds_server_load_avg_concurrency gauge");
        for w in &load.windows {
            let _ = writeln!(
                out,
                "ds_server_load_avg_concurrency{{{labels},window=\"{}\"}} {:.4}",
                w.label, w.avg_concurrency
            );
        }
        let _ = writeln!(
            out,
            "# HELP ds_server_load_peak_concurrency Peak running+waiting concurrency observed over rolling lookback windows."
        );
        let _ = writeln!(out, "# TYPE ds_server_load_peak_concurrency gauge");
        for w in &load.windows {
            let _ = writeln!(
                out,
                "ds_server_load_peak_concurrency{{{labels},window=\"{}\"}} {}",
                w.label, w.peak_concurrency
            );
        }
        let _ = writeln!(
            out,
            "# HELP ds_server_load_busy_ratio Fraction of window time with at least one running or waiting request (0.0-1.0)."
        );
        let _ = writeln!(out, "# TYPE ds_server_load_busy_ratio gauge");
        for w in &load.windows {
            let _ = writeln!(
                out,
                "ds_server_load_busy_ratio{{{labels},window=\"{}\"}} {:.4}",
                w.label,
                w.busy_pct / 100.0
            );
        }
    }
}

impl Default for EngineMetrics {
    fn default() -> Self {
        Self::new()
    }
}

fn escape_prom_label(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            other => out.push(other),
        }
    }
    out
}

fn read_proc_rss_bytes() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb.saturating_mul(1024));
        }
    }
    None
}

fn read_proc_open_fds() -> Option<usize> {
    std::fs::read_dir("/proc/self/fd").ok().map(std::iter::Iterator::count)
}

const MIB: u64 = 1024 * 1024;

/// Host memory available for new allocations, including reclaimable cache.
pub fn read_host_ram_available_bytes() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = text
        .lines()
        .find_map(|line| line.strip_prefix("MemAvailable:"))?;
    let kib: u64 = line.split_whitespace().next()?.parse().ok()?;
    kib.checked_mul(1024)
}

/// Read free VRAM in fixed UUID order through NVML without creating CUDA contexts.
pub(crate) fn read_rig_vram_free_mib() -> Option<[u64; ds_config::hw::NUM_GPUS]> {
    let output = std::process::Command::new("timeout")
        .args([
            "1",
            "nvidia-smi",
            "--query-gpu=uuid,memory.free",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    parse_rig_vram_free_mib(std::str::from_utf8(&output.stdout).ok()?)
}

fn parse_rig_vram_free_mib(output: &str) -> Option<[u64; ds_config::hw::NUM_GPUS]> {
    let mut free = [None; ds_config::hw::NUM_GPUS];
    for line in output.lines() {
        let (uuid, mib) = line.split_once(',')?;
        if let Some(index) = ds_config::RTX3090_UUIDS
            .iter()
            .position(|&id| id == uuid.trim())
        {
            let mib = mib.trim().parse().ok()?;
            if free[index].replace(mib).is_some() {
                return None;
            }
        }
    }
    Some([free[0]?, free[1]?, free[2]?, free[3]?])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prometheus_preserves_serving_metrics_and_adds_passive_memory_gauges() {
        let metrics = EngineMetrics::new();
        metrics.set_max_slots(4);
        metrics.rig_vram_free_mib.store(2, Ordering::Relaxed);
        let rendered = metrics.render_prometheus("current");
        for name in [
            "ds_rig_vram_free_bytes",
            "ds_host_ram_available_bytes",
            "ds_kv_host_pinned_bytes",
            "ds_server_available_slots_estimate",
            "ds_server_load_avg_concurrency",
            "ds_server_load_peak_concurrency",
            "ds_server_load_busy_ratio",
            "vllm:prefix_cache_queries_total",
            "vllm:prefix_cache_hits_total",
            "vllm:prefix_cache_hit_rate",
            "vllm:kv_cache_usage_perc",
            "vllm:spec_decode_num_drafts_total",
        ] {
            assert!(
                rendered.lines().any(|line| line.starts_with(&format!("{name}{{"))),
                "{name}"
            );
        }
        for w in ["1m", "5m", "15m", "30m", "60m"] {
            assert!(
                rendered.contains(&format!("window=\"{w}\"")),
                "missing load window {w}"
            );
        }
    }

    #[test]
    fn load_ring_integrates_exact_windows_across_tool_pauses_and_hour_rollover() {
        let mut ring = LoadRing::new();
        // Idle at startup (t=0): all 4 slots available.
        let s0 = ring.snapshot(0, 4);
        assert_eq!(s0.available_slots_estimate, 4);
        assert_eq!(s0.windows.len(), 5);

        // Two agents run for 120s (t=0..120s), then one pauses for a 20s pytest run
        // (running=1 from t=120s..140s), then both go idle at t=140s.
        ring.record_state(0, 2, 0);
        ring.record_completion(60_000);
        ring.record_state(120_000, 1, 0);
        ring.record_completion(120_000);
        let during_pause = ring.snapshot(135_000, 4);
        assert_eq!(during_pause.running, 1);
        // 1m window still sees peak=2 (tool pause must not fool orchestrator into spawning 3 more!).
        assert_eq!(during_pause.windows[0].label, "1m");
        assert_eq!(during_pause.windows[0].peak_concurrency, 2);
        assert_eq!(during_pause.available_slots_estimate, 2);
        // 5m observed_seconds is capped to uptime (135s), not diluted to 300s!
        assert!((during_pause.windows[1].observed_seconds - 135.0).abs() < 1.0);
        assert!(during_pause.windows[1].avg_concurrency > 1.85);
        assert_eq!(during_pause.windows[1].requests_completed, 2);

        // Both go idle at t=140s. After 6 minutes idle (t=500s), 1m and 5m are 0 while
        // 15m / 30m / 60m still remember the earlier C=2 burst.
        ring.record_state(140_000, 0, 0);
        let after_6m = ring.snapshot(500_000, 4);
        assert_eq!(after_6m.windows[0].peak_concurrency, 0);
        assert_eq!(after_6m.windows[1].peak_concurrency, 0);
        assert_eq!(after_6m.windows[2].peak_concurrency, 2);
        assert_eq!(after_6m.available_slots_estimate, 4);

        // After 2 hours (ring wrap-around), old buckets are overwritten and a new burst of
        // 4 running + 2 waiting reports 0 available slots and peak=6 on all windows.
        let t_late = 7_500_000;
        ring.record_state(t_late, 4, 2);
        let overloaded = ring.snapshot(t_late + 30_000, 4);
        assert_eq!(overloaded.available_slots_estimate, 0);
        assert_eq!(overloaded.windows[0].peak_concurrency, 6);
        assert_eq!(overloaded.windows[0].peak_running, 4);
        assert_eq!(overloaded.windows[4].label, "60m");
        assert_eq!(overloaded.windows[4].peak_concurrency, 6);
        assert!(overloaded.windows[4].busy_pct < 2.0);
    }

    #[test]
    fn passive_vram_rows_require_each_expected_uuid_once() {
        let ids = ds_config::RTX3090_UUIDS;
        let rows = format!(
            "{}, 99\n{}, 22\n{}, 77\n{}, 44\n",
            ids[3], ids[1], ids[0], ids[2]
        );
        assert_eq!(parse_rig_vram_free_mib(&rows), Some([77, 22, 44, 99]));
        assert_eq!(
            parse_rig_vram_free_mib(&format!("{rows}{}, 10", ids[0])),
            None
        );
        assert_eq!(parse_rig_vram_free_mib("GPU-other, 24576"), None);
    }
}
