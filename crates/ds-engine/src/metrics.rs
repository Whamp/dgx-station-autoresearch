//! Lock-free vLLM-compatible Prometheus / OpenMetrics telemetry for `ds serve`.
//!
//! Designed for zero contention on the decode hot path (relaxed atomics only) and
//! direct scraping by OpenTelemetry Collector's `prometheus` receiver (`GET /metrics`).

use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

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
    50000.0, 100000.0, 200000.0, 500000.0, 1048576.0,
];

/// Lock-free fixed-bucket Prometheus histogram storing sum in nanoseconds (or micro-units).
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
        let scaled = (value * self.scale).round().max(0.0) as u64;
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
        let total_sum = self.sum_scaled.load(Ordering::Relaxed) as f64 / self.scale;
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
    pub requests_running: AtomicUsize,
    pub requests_waiting: AtomicUsize,
    pub kv_blocks_used: AtomicUsize,
    pub kv_blocks_total: AtomicUsize,
    pub prefix_cache_snapshots: AtomicUsize,

    // Token & prefix-cache counters
    pub prompt_tokens_total: AtomicU64,
    pub generation_tokens_total: AtomicU64,
    pub prefix_cache_queries_total: AtomicU64,
    pub prefix_cache_hits_total: AtomicU64,

    // Request completion counters by finish reason
    pub request_success_stop: AtomicU64,
    pub request_success_length: AtomicU64,
    pub request_success_abort: AtomicU64,
    pub num_preemptions_total: AtomicU64,
    pub admission_rejections_context: AtomicU64,
    pub admission_rejections_kv_oom: AtomicU64,
    pub admission_rejections_other: AtomicU64,

    // Speculative decoding (DSpark-5) counters
    pub spec_decode_num_drafts_total: AtomicU64,
    pub spec_decode_num_draft_tokens_total: AtomicU64,
    pub spec_decode_num_accepted_tokens_total: AtomicU64,

    // Latency & length histograms (exact vLLM V1 names)
    pub ttft_seconds: AtomicHistogram,
    pub itl_seconds: AtomicHistogram,
    pub tpot_seconds: AtomicHistogram,
    pub e2e_latency_seconds: AtomicHistogram,
    pub queue_time_seconds: AtomicHistogram,
    pub prefill_time_seconds: AtomicHistogram,
    pub decode_time_seconds: AtomicHistogram,
    pub request_prompt_tokens: AtomicHistogram,
    pub request_generation_tokens: AtomicHistogram,

    // HTTP route counters (responses, chat_completions, models, health, metrics)
    pub http_responses_2xx: AtomicU64,
    pub http_responses_4xx: AtomicU64,
    pub http_responses_5xx: AtomicU64,
    pub http_chat_2xx: AtomicU64,
    pub http_chat_4xx: AtomicU64,
    pub http_chat_5xx: AtomicU64,
    pub http_models_2xx: AtomicU64,
    pub http_health_2xx: AtomicU64,
    pub http_metrics_2xx: AtomicU64,
}

impl EngineMetrics {
    pub fn new() -> Self {
        let start_unix_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        Self {
            started_at: Instant::now(),
            start_unix_secs,
            requests_running: AtomicUsize::new(0),
            requests_waiting: AtomicUsize::new(0),
            kv_blocks_used: AtomicUsize::new(0),
            kv_blocks_total: AtomicUsize::new(0),
            prefix_cache_snapshots: AtomicUsize::new(0),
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
        }
    }

    #[inline]
    pub fn update_scheduler_gauges(
        &self,
        running: usize,
        waiting: usize,
        kv_used: usize,
        kv_total: usize,
        prefix_snapshots: usize,
    ) {
        self.requests_running.store(running, Ordering::Relaxed);
        self.requests_waiting.store(waiting, Ordering::Relaxed);
        self.kv_blocks_used.store(kv_used, Ordering::Relaxed);
        self.kv_blocks_total.store(kv_total, Ordering::Relaxed);
        self.prefix_cache_snapshots
            .store(prefix_snapshots, Ordering::Relaxed);
    }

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

    #[inline]
    pub fn record_request_finished(
        &self,
        prompt_tokens: usize,
        cached_tokens: usize,
        output_tokens: usize,
        finish_reason: &str,
        queue_secs: f64,
        prefill_secs: f64,
        ttft_secs: f64,
        decode_secs: f64,
        e2e_secs: f64,
        dspark_steps: usize,
        dspark_draft_tokens: usize,
        dspark_accepted: usize,
    ) {
        self.prompt_tokens_total
            .fetch_add(prompt_tokens as u64, Ordering::Relaxed);
        self.generation_tokens_total
            .fetch_add(output_tokens as u64, Ordering::Relaxed);
        self.prefix_cache_queries_total
            .fetch_add(prompt_tokens as u64, Ordering::Relaxed);
        self.prefix_cache_hits_total
            .fetch_add(cached_tokens.min(prompt_tokens) as u64, Ordering::Relaxed);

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
                .fetch_add(dspark_steps as u64, Ordering::Relaxed);
            self.spec_decode_num_draft_tokens_total
                .fetch_add(dspark_draft_tokens as u64, Ordering::Relaxed);
            self.spec_decode_num_accepted_tokens_total
                .fetch_add(dspark_accepted as u64, Ordering::Relaxed);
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
            (e2e_secs - ttft_secs).max(0.0) / (output_tokens - 1) as f64
        } else {
            0.0
        };
        self.tpot_seconds.observe(tpot);
        self.request_prompt_tokens.observe(prompt_tokens as f64);
        self.request_generation_tokens.observe(output_tokens as f64);
    }

    /// Render all metrics in Prometheus text exposition format (0.0.4), matching vLLM V1 names.
    pub fn render_prometheus(&self, model_name: &str) -> String {
        let escaped_model = escape_prom_label(model_name);
        let labels = format!("engine=\"0\",model_name=\"{escaped_model}\"");
        let mut out = String::with_capacity(16 * 1024);

        let running = self.requests_running.load(Ordering::Relaxed);
        let waiting = self.requests_waiting.load(Ordering::Relaxed);
        let kv_used = self.kv_blocks_used.load(Ordering::Relaxed);
        let kv_total = self.kv_blocks_total.load(Ordering::Relaxed);
        let kv_perc = if kv_total > 0 {
            (kv_used as f64 / kv_total as f64).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let snapshots = self.prefix_cache_snapshots.load(Ordering::Relaxed);

        let prompt_toks = self.prompt_tokens_total.load(Ordering::Relaxed);
        let gen_toks = self.generation_tokens_total.load(Ordering::Relaxed);
        let cache_queries = self.prefix_cache_queries_total.load(Ordering::Relaxed);
        let cache_hits = self.prefix_cache_hits_total.load(Ordering::Relaxed);
        let cache_hit_rate = if cache_queries > 0 {
            (cache_hits as f64 / cache_queries as f64).clamp(0.0, 1.0)
        } else {
            0.0
        };

        let drafts = self.spec_decode_num_drafts_total.load(Ordering::Relaxed);
        let draft_toks = self
            .spec_decode_num_draft_tokens_total
            .load(Ordering::Relaxed);
        let accepted_toks = self
            .spec_decode_num_accepted_tokens_total
            .load(Ordering::Relaxed);
        let accept_rate = if draft_toks > 0 {
            (accepted_toks as f64 / draft_toks as f64).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let mean_accept_len = if drafts > 0 {
            1.0 + (accepted_toks as f64 / drafts as f64)
        } else {
            1.0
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
            "# HELP ds_prefix_cache_snapshots Number of resident Grace-UVA prefix KV snapshots."
        );
        let _ = writeln!(out, "# TYPE ds_prefix_cache_snapshots gauge");
        let _ = writeln!(out, "ds_prefix_cache_snapshots{{{labels}}} {snapshots}");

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

        // --- Latency & token-count histograms ---
        self.ttft_seconds.render(
            &mut out,
            "vllm:time_to_first_token_seconds",
            "Histogram of time to first token in seconds.",
            &labels,
        );
        self.itl_seconds.render(
            &mut out,
            "vllm:inter_token_latency_seconds",
            "Histogram of inter-token latency in seconds.",
            &labels,
        );
        self.tpot_seconds.render(
            &mut out,
            "vllm:request_time_per_output_token_seconds",
            "Histogram of per-request time per output token in seconds.",
            &labels,
        );
        self.e2e_latency_seconds.render(
            &mut out,
            "vllm:e2e_request_latency_seconds",
            "Histogram of end to end request latency in seconds.",
            &labels,
        );
        self.queue_time_seconds.render(
            &mut out,
            "vllm:request_queue_time_seconds",
            "Histogram of time spent in WAITING phase for request.",
            &labels,
        );
        self.prefill_time_seconds.render(
            &mut out,
            "vllm:request_prefill_time_seconds",
            "Histogram of time spent in PREFILL phase for request.",
            &labels,
        );
        self.decode_time_seconds.render(
            &mut out,
            "vllm:request_decode_time_seconds",
            "Histogram of time spent in DECODE phase for request.",
            &labels,
        );
        self.request_prompt_tokens.render(
            &mut out,
            "vllm:request_prompt_tokens",
            "Number of prefill tokens processed per request.",
            &labels,
        );
        self.request_generation_tokens.render(
            &mut out,
            "vllm:request_generation_tokens",
            "Number of generation tokens processed per request.",
            &labels,
        );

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

        out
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
    std::fs::read_dir("/proc/self/fd").ok().map(|it| it.count())
}
