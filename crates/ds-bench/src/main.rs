//! 5-minute-capped benchmark & verification harness for `deepseek-scratch` on DGX Station GB300.
//!
//! Measures:
//! 1. SM103 GB300 kernel microbenchmarks (non-mock modes only: HBM3e vs Grace NVLink-C2C UVA
//!    MXFP4 GEMV, FP8 GEMV, Sparse MLA Attention, and real DeepSeek-V4.1 Layer-0 forward pass).
//! 2. OpenAI Responses API (`/v1/responses`) single-stream & concurrent agentic coding throughput
//!    (default C=1, 4, 6, 8 with shared long system+repo prefix + DSML tool calls + `<think>`),
//!    separating TTFT, ITL, decode TPS, and end-to-end TPS without fabricating absent values.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail, ensure};
use clap::{Parser, ValueEnum};
use ds_arena::ArenaPool;
use ds_config::{ModelConfig, ds41};
use ds_cuda::{DeviceBuf, Gb300Device, UvaPinnedBuf, check_cuda, ffi};
use ds_engine::{EngineHandle, EngineMode, Gb300ModelRunner};
use ds_frontend::DeepSeekTokenizer;
use ds_server::{AppState, build_router};
use ds_weights::SafetensorsStore;
use futures::StreamExt;
use half::bf16;
use serde::Serialize;
use serde_json::json;

const HARD_MAX_CYCLE_SECONDS: u64 = 300;
const DEFAULT_CONCURRENCIES: [usize; 4] = [1, 4, 6, 8];

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum ModeArg {
    Probe,
    Gb300,
    Mock,
}

#[derive(Debug, Parser)]
#[command(
    name = "ds-bench",
    about = "5-minute-capped GB300 SM103 + OpenAI Responses API benchmark"
)]
struct Args {
    /// Hard wall-clock cap in seconds for ds-bench (must be 1..=300; default: 300s = 5 minutes).
    #[arg(long, default_value_t = HARD_MAX_CYCLE_SECONDS)]
    max_seconds: u64,
    #[arg(long, value_enum, default_value_t = ModeArg::Probe)]
    mode: ModeArg,
    /// Optional external Responses API URL (e.g. http://127.0.0.1:8080/v1/responses).
    #[arg(long)]
    url: Option<String>,
    #[arg(long, default_value = "results")]
    results_dir: PathBuf,
    #[arg(long, default_value_t = 64)]
    max_output_tokens: usize,
    /// Comma-separated Responses API concurrency levels (default: 1,4,6,8).
    #[arg(long, default_value = "1,4,6,8")]
    concurrencies: String,
    /// Only run SM103 GPU kernel + real Layer-0 probe benchmarks (skip HTTP Responses API sweep).
    #[arg(long, default_value_t = false)]
    gpu_only: bool,
    /// Only run the OpenAI Responses API Python script coherence check (AST + execution).
    #[arg(long, default_value_t = false)]
    coherence_only: bool,
    /// Optional YYYYMMDD-HHMMSS cycle stamp (normally supplied by scripts/run_test_cycle.sh).
    #[arg(long)]
    cycle_stamp: Option<String>,
    /// Optional runner start epoch seconds (supplied by scripts/run_test_cycle.sh for whole-cycle elapsed).
    #[arg(long)]
    cycle_start_unix: Option<u64>,
    /// Optional whole-cycle cap seconds (supplied by scripts/run_test_cycle.sh; must be 1..=300).
    #[arg(long)]
    cycle_cap_seconds: Option<u64>,
    /// Stage status passed by scripts/run_test_cycle.sh (pass|fail|not_run|timeout).
    #[arg(long, default_value = "not_run")]
    build_status: String,
    /// Stage status passed by scripts/run_test_cycle.sh (pass|fail|not_run|timeout).
    #[arg(long, default_value = "not_run")]
    unit_tests_status: String,
    /// Stage status passed by scripts/run_test_cycle.sh (pass|fail|not_run|timeout).
    #[arg(long, default_value = "not_run")]
    cuda_tests_status: String,
    /// Optional detail string explaining cuda_tests_status.
    #[arg(long)]
    cuda_tests_detail: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
struct StageStatus {
    status: String,
    detail: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
struct CycleStages {
    build: StageStatus,
    unit_tests: StageStatus,
    cuda_kernels: StageStatus,
    benchmark: StageStatus,
}

#[derive(Debug, Clone, Serialize)]
struct RevisionInfo {
    git_sha: Option<String>,
    git_short_sha: Option<String>,
    git_dirty: Option<bool>,
    model_symlink: String,
    model_snapshot: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
struct WorkloadInfo {
    name: String,
    requested_concurrencies: Vec<usize>,
    tested_concurrencies: Vec<usize>,
    max_output_tokens: usize,
    temperature: f64,
    top_p: Option<f64>,
    reasoning_effort: String,
    shared_prefix_enabled: bool,
    cache_state: String,
    stream: bool,
    target_url: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
struct HardwareState {
    compute_gpu_uuid: &'static str,
    gb300_free_gib: Option<f64>,
    gb300_used_gib: Option<f64>,
    gb300_total_gib: Option<f64>,
    gpu_state_source: String,
    nvidia_smi_raw: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
struct ServiceState {
    vllm_current_active: Option<String>,
    live_services_modified: bool,
    note: String,
}

#[derive(Debug, Clone, Serialize)]
struct KvCapacityStatus {
    status: &'static str,
    reserved_kv_bytes: Option<u64>,
    usable_kv_tokens: Option<u64>,
    prefix_cache_allowance: Option<String>,
    runtime_safety_headroom_bytes: Option<u64>,
    note: String,
}

#[derive(Debug, Clone, Serialize)]
struct KernelProfilingStatus {
    status: &'static str,
    fusion_coverage: Option<String>,
    registers: Option<String>,
    spills_local_mem: Option<String>,
    shared_mem_bytes: Option<u64>,
    dominant_stalls: Option<String>,
    note: String,
}

#[derive(Debug, Clone, Serialize)]
struct ValidationStatus {
    native_precision: &'static str,
    native_precision_detail: String,
    full_context: &'static str,
    native_context_length: Option<usize>,
    tested_context_lengths: Vec<usize>,
    quality: &'static str,
    quality_detail: String,
    kv_capacity: KvCapacityStatus,
    kernel_profiling: KernelProfilingStatus,
}

#[derive(Debug, Clone, Serialize)]
struct VerificationNote {
    note: String,
}

#[derive(Debug, Serialize)]
struct KernelBenchResult {
    name: String,
    tier: &'static str,
    iters: usize,
    avg_us: f64,
    effective_gb_s: Option<f64>,
}

#[derive(Debug, Serialize)]
struct LayerProbeResult {
    batch_size: usize,
    layer0_ms: f64,
    projected_40_layer_ms: f64,
    projected_tps_per_stream: f64,
    projected_aggregate_tps: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
struct ConcurrencyResult {
    concurrency: usize,
    requests_attempted: usize,
    requests_ok: usize,
    requests_failed: usize,
    total_output_tokens: Option<usize>,
    total_cached_prompt_tokens: Option<usize>,
    wall_s: f64,
    mean_ttft_ms: Option<f64>,
    p95_ttft_ms: Option<f64>,
    mean_itl_ms: Option<f64>,
    p95_itl_ms: Option<f64>,
    mean_decode_tps: Option<f64>,
    aggregate_decode_tps: Option<f64>,
    per_stream_e2e_tps: Option<f64>,
    aggregate_e2e_tps: Option<f64>,
    tool_calls_parsed: usize,
    reasoning_items_parsed: usize,
}

#[derive(Debug, Clone, PartialEq)]
struct RequestMetrics {
    ttft_ms: Option<f64>,
    itl_ms: Option<f64>,
    decode_tps: Option<f64>,
    e2e_tps: Option<f64>,
    /// Shared-clock timestamps (seconds from sweep wall start) for decode window.
    first_decode_wall_s: Option<f64>,
    last_decode_wall_s: Option<f64>,
    output_tokens: Option<usize>,
    cached_tokens: Option<usize>,
    tool_calls: usize,
    reasoning_items: usize,
}

#[derive(Debug, Default)]
struct SseStreamTracker {
    buf: String,
    event_data_lines: Vec<String>,
    first_delta_req_s: Option<f64>,
    last_delta_req_s: Option<f64>,
    first_delta_wall_s: Option<f64>,
    last_delta_wall_s: Option<f64>,
    distinct_delta_chunks: usize,
    output_tokens: Option<usize>,
    cached_tokens: Option<usize>,
    tool_calls: usize,
    reasoning_items: usize,
    saw_terminal_ok: bool,
    terminal_error: Option<String>,
}

impl SseStreamTracker {
    fn dispatch_event(&mut self, chunk_req_s: f64, chunk_wall_s: f64) -> bool {
        if self.event_data_lines.is_empty() {
            return false;
        }
        let payload = self.event_data_lines.join("\n");
        self.event_data_lines.clear();
        let data = payload.trim();
        if data.is_empty() || data == "[DONE]" {
            return false;
        }
        let Ok(val) = serde_json::from_str::<serde_json::Value>(data) else {
            return false;
        };
        let ty = val.get("type").and_then(|v| v.as_str()).unwrap_or("");
        let mut saw_delta = false;
        if matches!(
            ty,
            "response.reasoning_text.delta"
                | "response.reasoning_summary_text.delta"
                | "response.output_text.delta"
                | "response.function_call_arguments.delta"
        ) {
            saw_delta = true;
            if self.first_delta_req_s.is_none() {
                self.first_delta_req_s = Some(chunk_req_s);
                self.first_delta_wall_s = Some(chunk_wall_s);
            }
            self.last_delta_req_s = Some(chunk_req_s);
            self.last_delta_wall_s = Some(chunk_wall_s);
        }
        if ty == "response.function_call_arguments.done" {
            self.tool_calls += 1;
        }
        if matches!(
            ty,
            "response.reasoning_text.done" | "response.reasoning_summary_text.done"
        ) {
            self.reasoning_items += 1;
        }
        if ty == "response.failed" || ty == "error" {
            let msg = val
                .pointer("/response/error/message")
                .or_else(|| val.pointer("/error/message"))
                .and_then(|v| v.as_str())
                .unwrap_or("SSE stream reported failure");
            self.terminal_error = Some(msg.to_string());
        }
        if ty == "response.completed" || ty == "response.incomplete" {
            // Require a valid response object envelope; usage fields remain optional.
            if let Some(resp_obj) = val.get("response").and_then(|v| v.as_object()) {
                self.saw_terminal_ok = true;
                if let Some(u) = resp_obj.get("usage") {
                    if let Some(ot) = u.get("output_tokens").and_then(|v| v.as_u64()) {
                        self.output_tokens = Some(ot as usize);
                    }
                    if let Some(ct) = u
                        .pointer("/input_tokens_details/cached_tokens")
                        .and_then(|v| v.as_u64())
                    {
                        self.cached_tokens = Some(ct as usize);
                    }
                }
            }
        }
        saw_delta
    }

    /// Process one HTTP chunk with a single chunk-level timestamp so coalesced SSE deltas
    /// in the same HTTP chunk never fabricate a synthetic client-parse decode interval.
    /// Events are dispatched only on complete SSE blank-line boundaries.
    fn feed_chunk(&mut self, chunk_str: &str, chunk_req_s: f64, chunk_wall_s: f64) {
        self.buf.push_str(chunk_str);
        let mut saw_delta_in_chunk = false;
        while let Some(pos) = self.buf.find('\n') {
            let line = self.buf[..pos].trim_end_matches('\r').to_string();
            self.buf.drain(..pos + 1);
            if line.is_empty() {
                if self.dispatch_event(chunk_req_s, chunk_wall_s) {
                    saw_delta_in_chunk = true;
                }
            } else if let Some(data) = line.strip_prefix("data:") {
                self.event_data_lines.push(data.trim_start().to_string());
            }
        }
        if saw_delta_in_chunk {
            self.distinct_delta_chunks += 1;
        }
    }

    fn finish(self, total_s: f64) -> Result<RequestMetrics> {
        if let Some(err) = self.terminal_error {
            bail!("SSE error: {err}");
        }
        ensure!(
            self.saw_terminal_ok,
            "SSE stream ended without response.completed or response.incomplete"
        );
        // Require at least 2 distinct HTTP delta chunks for streaming decode interval measurement;
        // coalesced deltas in 1 chunk cannot distinguish network/model decode time from client parsing.
        let (first_s, last_s, first_wall_s, last_wall_s) = if self.distinct_delta_chunks >= 2 {
            (
                self.first_delta_req_s,
                self.last_delta_req_s,
                self.first_delta_wall_s,
                self.last_delta_wall_s,
            )
        } else {
            (self.first_delta_req_s, None, None, None)
        };
        Ok(compute_request_metrics(
            first_s,
            last_s,
            first_wall_s,
            last_wall_s,
            total_s,
            self.output_tokens,
            self.cached_tokens,
            self.tool_calls,
            self.reasoning_items,
        ))
    }
}

#[derive(Debug, Serialize)]
struct CoherenceResult {
    passed: bool,
    has_reasoning: bool,
    extracted_python_lines: usize,
    python_stdout: String,
    error: Option<String>,
}

#[derive(Debug, Serialize)]
struct LongformRubyGolResult {
    passed: bool,
    has_reasoning: bool,
    output_tokens: Option<usize>,
    extracted_ruby_lines: usize,
    alive_counts: Option<[usize; 3]>,
    error: Option<String>,
}

#[derive(Debug, Serialize)]
struct CycleReport {
    schema_version: u32,
    timestamp: String,
    timestamp_unix: u64,
    mode: String,
    engine_mode: String,
    is_real_model: bool,
    deadline_seconds: u64,
    elapsed_seconds: f64,
    benchmark_elapsed_seconds: f64,
    timed_out: bool,
    exit_code: i32,
    failure: Option<String>,
    gb300_free_gib: Option<f64>,
    gb300_total_gib: Option<f64>,
    context_length: String,
    kv_capacity: String,
    kv_precision: String,
    revision: RevisionInfo,
    stages: CycleStages,
    workload: WorkloadInfo,
    hardware: HardwareState,
    service_state: ServiceState,
    validation: ValidationStatus,
    verification: Option<VerificationNote>,
    coherence: Option<CoherenceResult>,
    longform_ruby_gol: Option<LongformRubyGolResult>,
    single_stream: Option<ConcurrencyResult>,
    kernels: Vec<KernelBenchResult>,
    layer0_probe: Vec<LayerProbeResult>,
    responses_api: Vec<ConcurrencyResult>,
}

/// Strip userinfo and query/fragment credentials from a URL before persisting in receipts.
fn sanitize_url_for_receipt(raw: &str) -> String {
    let without_frag = raw.split('#').next().unwrap_or(raw);
    let without_query = without_frag.split('?').next().unwrap_or(without_frag);
    if let Some((scheme, rest)) = without_query.split_once("://") {
        let (authority, path) = match rest.find('/') {
            Some(idx) => (&rest[..idx], &rest[idx..]),
            None => (rest, ""),
        };
        let host = authority.rsplit('@').next().unwrap_or(authority);
        format!("{scheme}://{host}{path}")
    } else {
        "external_endpoint".to_string()
    }
}

fn validate_max_seconds(max_seconds: u64) -> Result<u64> {
    ensure!(
        max_seconds >= 1 && max_seconds <= HARD_MAX_CYCLE_SECONDS,
        "--max-seconds must be within 1..={HARD_MAX_CYCLE_SECONDS} (got {max_seconds})"
    );
    Ok(max_seconds)
}

fn parse_concurrencies(raw: &str) -> Result<Vec<usize>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(DEFAULT_CONCURRENCIES.to_vec());
    }
    let mut out = Vec::new();
    for part in trimmed.split(',') {
        let token = part.trim();
        ensure!(!token.is_empty(), "empty entry in --concurrencies: {raw:?}");
        let val: usize = token
            .parse()
            .map_err(|_| anyhow::anyhow!("invalid concurrency value {token:?} in {raw:?}"))?;
        ensure!(val >= 1, "concurrency must be >= 1 (got {val})");
        if !out.contains(&val) {
            out.push(val);
        }
    }
    ensure!(
        !out.is_empty(),
        "--concurrencies must contain at least one value"
    );
    Ok(out)
}

/// Compute per-request latency and throughput metrics without fabricating absent values.
///
/// - `ttft_ms`: `None` if no first-token delta timestamp was observed.
/// - `itl_ms` & `decode_tps`: `None` unless `output_tokens` is `Some(n > 1)`, first and last
///   delta chunk timestamps were observed across distinct chunks, and `last - first > 0.0`.
/// - `e2e_tps`: `None` unless `output_tokens` is `Some(n > 0)` and `total_s > 0.0`.
#[allow(clippy::too_many_arguments)]
fn compute_request_metrics(
    first_token_s: Option<f64>,
    last_token_s: Option<f64>,
    first_decode_wall_s: Option<f64>,
    last_decode_wall_s: Option<f64>,
    total_s: f64,
    output_tokens: Option<usize>,
    cached_tokens: Option<usize>,
    tool_calls: usize,
    reasoning_items: usize,
) -> RequestMetrics {
    let ttft_ms = first_token_s
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map(|v| v * 1e3);

    let (itl_ms, decode_tps, valid_wall_window) = match (first_token_s, last_token_s, output_tokens)
    {
        (Some(t_first), Some(t_last), Some(ot)) if ot > 1 => {
            let decode_s = t_last - t_first;
            if decode_s.is_finite() && decode_s > 0.0 {
                let intervals = (ot - 1) as f64;
                let wall_win = match (first_decode_wall_s, last_decode_wall_s) {
                    (Some(w0), Some(w1)) if w0.is_finite() && w1.is_finite() && w1 > w0 => {
                        (Some(w0), Some(w1))
                    }
                    _ => (None, None),
                };
                (
                    Some((decode_s * 1e3) / intervals),
                    Some(intervals / decode_s),
                    wall_win,
                )
            } else {
                (None, None, (None, None))
            }
        }
        _ => (None, None, (None, None)),
    };

    let e2e_tps = match output_tokens {
        Some(ot) if ot > 0 && total_s.is_finite() && total_s > 0.0 => Some(ot as f64 / total_s),
        _ => None,
    };

    RequestMetrics {
        ttft_ms,
        itl_ms,
        decode_tps,
        e2e_tps,
        first_decode_wall_s: valid_wall_window.0,
        last_decode_wall_s: valid_wall_window.1,
        output_tokens,
        cached_tokens,
        tool_calls,
        reasoning_items,
    }
}

fn mean_opt(vals: &[f64]) -> Option<f64> {
    if vals.is_empty() {
        None
    } else {
        Some(vals.iter().sum::<f64>() / vals.len() as f64)
    }
}

fn p95_opt(vals: &[f64]) -> Option<f64> {
    if vals.is_empty() {
        return None;
    }
    let mut sorted = vals.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let rank = (sorted.len() * 95).div_ceil(100);
    let idx = rank.saturating_sub(1).min(sorted.len() - 1);
    Some(sorted[idx])
}

fn sum_all_known(vals: impl Iterator<Item = Option<usize>>, count: usize) -> Option<usize> {
    if count == 0 {
        return None;
    }
    let mut sum = 0usize;
    let mut seen = 0usize;
    for v in vals {
        sum += v?;
        seen += 1;
    }
    if seen == count { Some(sum) } else { None }
}

fn aggregate_concurrency_result(
    concurrency: usize,
    samples: &[RequestMetrics],
    wall_s: f64,
) -> ConcurrencyResult {
    let requests_ok = samples.len();
    let requests_failed = concurrency.saturating_sub(requests_ok);
    let total_output_tokens = sum_all_known(samples.iter().map(|s| s.output_tokens), requests_ok);
    let total_cached_prompt_tokens =
        sum_all_known(samples.iter().map(|s| s.cached_tokens), requests_ok);
    let tool_calls_parsed: usize = samples.iter().map(|s| s.tool_calls).sum();
    let reasoning_items_parsed: usize = samples.iter().map(|s| s.reasoning_items).sum();

    let ttfts: Vec<f64> = samples.iter().filter_map(|s| s.ttft_ms).collect();
    let itls: Vec<f64> = samples.iter().filter_map(|s| s.itl_ms).collect();
    let decode_tps_vals: Vec<f64> = samples.iter().filter_map(|s| s.decode_tps).collect();
    let e2e_tps_vals: Vec<f64> = samples.iter().filter_map(|s| s.e2e_tps).collect();

    // Shared-clock aggregate decode TPS: total decode intervals across all completed streams
    // divided by the union wall-clock decode span [min(first_decode_wall_s), max(last_decode_wall_s)].
    // Never sums independent per-stream rates (which would overcount staggered streams).
    let aggregate_decode_tps = if requests_ok > 0 && decode_tps_vals.len() == requests_ok {
        let mut min_start = f64::INFINITY;
        let mut max_end = f64::NEG_INFINITY;
        let mut total_intervals = 0usize;
        let mut all_have_wall = true;
        for s in samples {
            match (s.first_decode_wall_s, s.last_decode_wall_s, s.output_tokens) {
                (Some(w0), Some(w1), Some(ot)) if ot > 1 && w1 > w0 => {
                    min_start = min_start.min(w0);
                    max_end = max_end.max(w1);
                    total_intervals += ot - 1;
                }
                _ => {
                    all_have_wall = false;
                    break;
                }
            }
        }
        let common_span_s = max_end - min_start;
        if all_have_wall && total_intervals > 0 && common_span_s.is_finite() && common_span_s > 0.0
        {
            Some(total_intervals as f64 / common_span_s)
        } else {
            None
        }
    } else {
        None
    };

    let aggregate_e2e_tps = match total_output_tokens {
        Some(tot) if requests_ok > 0 && tot > 0 && wall_s.is_finite() && wall_s > 0.0 => {
            Some(tot as f64 / wall_s)
        }
        _ => None,
    };

    ConcurrencyResult {
        concurrency,
        requests_attempted: concurrency,
        requests_ok,
        requests_failed,
        total_output_tokens,
        total_cached_prompt_tokens,
        wall_s,
        mean_ttft_ms: mean_opt(&ttfts),
        p95_ttft_ms: p95_opt(&ttfts),
        mean_itl_ms: mean_opt(&itls),
        p95_itl_ms: p95_opt(&itls),
        mean_decode_tps: mean_opt(&decode_tps_vals),
        aggregate_decode_tps,
        per_stream_e2e_tps: mean_opt(&e2e_tps_vals),
        aggregate_e2e_tps,
        tool_calls_parsed,
        reasoning_items_parsed,
    }
}

fn current_cycle_stamp(provided: Option<&str>, ts_unix: u64) -> String {
    if let Some(s) = provided {
        let trimmed = s.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    if let Ok(out) = Command::new("date").arg("+%Y%m%d-%H%M%S").output() {
        if out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !s.is_empty() {
                return s;
            }
        }
    }
    format!("{ts_unix}")
}

fn collect_revision_info() -> RevisionInfo {
    let git_sha = Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty());

    let git_short_sha = Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty());

    let git_dirty = Command::new("git")
        .args(["status", "--porcelain"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| !String::from_utf8_lossy(&o.stdout).trim().is_empty());

    let model_symlink = ds_config::DEFAULT_MODEL_DIR.to_string();
    let model_snapshot = fs::read_link(&model_symlink).ok().and_then(|target| {
        target
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .or_else(|| Some(target.display().to_string()))
    });

    RevisionInfo {
        git_sha,
        git_short_sha,
        git_dirty,
        model_symlink,
        model_snapshot,
    }
}

/// Passive read-only NVML query via `nvidia-smi` (zero CUDA context, zero GPU allocation).
fn query_gb300_hbm_passive() -> HardwareState {
    let out = Command::new("timeout")
        .args([
            "2",
            "nvidia-smi",
            "--id",
            ds_config::GB300_UUID,
            "--query-gpu=memory.free,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok();

    if let Some(out) = out {
        if out.status.success() {
            let raw = String::from_utf8_lossy(&out.stdout).trim().to_string();
            let nums: Vec<f64> = raw
                .split(',')
                .filter_map(|p| p.trim().parse::<f64>().ok())
                .collect();
            if nums.len() >= 3 {
                return HardwareState {
                    compute_gpu_uuid: ds_config::GB300_UUID,
                    gb300_free_gib: Some(nums[0] / 1024.0),
                    gb300_used_gib: Some(nums[1] / 1024.0),
                    gb300_total_gib: Some(nums[2] / 1024.0),
                    gpu_state_source: "nvidia-smi (passive, no CUDA init)".into(),
                    nvidia_smi_raw: Some(raw),
                };
            }
            return HardwareState {
                compute_gpu_uuid: ds_config::GB300_UUID,
                gb300_free_gib: None,
                gb300_used_gib: None,
                gb300_total_gib: None,
                gpu_state_source: "nvidia-smi (unparseable output)".into(),
                nvidia_smi_raw: if raw.is_empty() { None } else { Some(raw) },
            };
        }
    }

    HardwareState {
        compute_gpu_uuid: ds_config::GB300_UUID,
        gb300_free_gib: None,
        gb300_used_gib: None,
        gb300_total_gib: None,
        gpu_state_source: "not measured (nvidia-smi unavailable)".into(),
        nvidia_smi_raw: None,
    }
}

fn query_service_state() -> ServiceState {
    let vllm_current_active = Command::new("timeout")
        .args(["2", "systemctl", "is-active", "vllm-current.service"])
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty());

    ServiceState {
        vllm_current_active,
        live_services_modified: false,
        note: "Read-only observation; no live services stopped, restarted, or queried.".into(),
    }
}

fn read_native_context_length() -> Option<usize> {
    let dir = ds_config::require_model_dir().ok()?;
    let cfg = ModelConfig::load_from_dir(&dir).ok()?;
    Some(cfg.text_config.max_position_embeddings)
}

/// Send a coding prompt as the FIRST output over `POST /v1/responses`, extract the Python script,
/// verify it parses cleanly with `ast.parse`, execute it, and assert `fib(10) == 55`!
async fn run_python_coherence_check(
    client: &reqwest::Client,
    url: &str,
    deadline: Instant,
) -> Result<CoherenceResult> {
    let remaining = deadline.saturating_duration_since(Instant::now());
    let body = json!({
        "model": "current",
        "instructions": "You are a precise Python coding assistant.",
        "input": "Write a minimal self-contained Python script defining fib(n) that asserts fib(10) == 55 and prints the result. Wrap the code in a single ```python code block.",
        "stream": false,
        "max_output_tokens": 512,
        "temperature": 0.0,
        "reasoning": { "effort": "low" }
    });

    let resp: serde_json::Value = client
        .post(url)
        .json(&body)
        .timeout(remaining.min(Duration::from_secs(60)))
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;

    let output_text = resp
        .get("output_text")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let has_reasoning = resp
        .get("output")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .any(|i| i.get("type").and_then(|t| t.as_str()) == Some("reasoning"))
        })
        .unwrap_or(false);

    let Some(code) = extract_python_block(output_text) else {
        return Ok(CoherenceResult {
            passed: false,
            has_reasoning,
            extracted_python_lines: 0,
            python_stdout: String::new(),
            error: Some(format!(
                "no ```python code block found in output_text: {output_text:?}"
            )),
        });
    };

    let lines = code.lines().count();
    let py_check = "import ast, sys; src = sys.stdin.read(); ast.parse(src); exec(compile(src, '<coherence>', 'exec'), {'__name__': '__main__'})";
    let mut cmd = std::process::Command::new("uv");
    cmd.args(["run", "--no-project", "python", "-c", py_check])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    let mut child = cmd.spawn()?;
    if let Some(mut stdin) = child.stdin.take() {
        use std::io::Write as _;
        stdin.write_all(code.as_bytes())?;
    }
    let out = child.wait_with_output()?;
    let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();

    let passed = out.status.success() && stdout.contains("55");
    Ok(CoherenceResult {
        passed,
        has_reasoning,
        extracted_python_lines: lines,
        python_stdout: stdout,
        error: if passed {
            None
        } else {
            Some(format!("python exit={:?} stderr={stderr}", out.status.code()))
        },
    })
}

fn extract_python_block(text: &str) -> Option<String> {
    let start_marker = "```python";
    let start = text.find(start_marker)?;
    let rest = &text[start + start_marker.len()..];
    let rest = rest.strip_prefix('\r').unwrap_or(rest);
    let rest = rest.strip_prefix('\n').unwrap_or(rest);
    let end = rest.find("```")?;
    Some(rest[..end].to_string())
}

fn extract_ruby_block(text: &str) -> Option<String> {
    for marker in ["```ruby", "```rb"] {
        if let Some(start) = text.find(marker) {
            let rest = &text[start + marker.len()..];
            let rest = rest.strip_prefix('\r').unwrap_or(rest);
            let rest = rest.strip_prefix('\n').unwrap_or(rest);
            if let Some(end) = rest.find("```") {
                return Some(rest[..end].to_string());
            }
        }
    }
    None
}

fn parse_gol_grid(val: &serde_json::Value, name: &str) -> Result<Vec<Vec<u8>>> {
    let rows = val
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("{name} is not a JSON array"))?;
    ensure!(
        rows.len() == 100,
        "{name} has {} rows (expected 100)",
        rows.len()
    );
    let mut grid = Vec::with_capacity(100);
    for (r_idx, row_val) in rows.iter().enumerate() {
        let cols = row_val
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("{name}[{r_idx}] is not a JSON array"))?;
        ensure!(
            cols.len() == 100,
            "{name}[{r_idx}] has {} cols (expected 100)",
            cols.len()
        );
        let mut row = Vec::with_capacity(100);
        for (c_idx, cell) in cols.iter().enumerate() {
            let v = match cell.as_u64() {
                Some(0) => 0u8,
                Some(1) => 1u8,
                _ => match cell.as_bool() {
                    Some(false) => 0u8,
                    Some(true) => 1u8,
                    None => bail!(
                        "{name}[{r_idx}][{c_idx}] must be 0 or 1 (got {cell})"
                    ),
                },
            };
            row.push(v);
        }
        grid.push(row);
    }
    Ok(grid)
}

fn gol_step_100x100(grid: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let mut next = vec![vec![0u8; 100]; 100];
    for r in 0..100usize {
        for c in 0..100usize {
            let mut neighbors = 0u8;
            for dr in -1isize..=1 {
                for dc in -1isize..=1 {
                    if dr == 0 && dc == 0 {
                        continue;
                    }
                    let nr = r as isize + dr;
                    let nc = c as isize + dc;
                    if (0..100).contains(&nr) && (0..100).contains(&nc) {
                        neighbors += grid[nr as usize][nc as usize];
                    }
                }
            }
            next[r][c] = match (grid[r][c], neighbors) {
                (1, 2) | (1, 3) | (0, 3) => 1,
                _ => 0,
            };
        }
    }
    next
}

fn verify_ruby_gol_json(stdout: &str) -> Result<[usize; 3]> {
    let parsed: serde_json::Value = serde_json::from_str(stdout.trim())
        .with_context(|| format!("Ruby GOL stdout is not valid JSON (len={})", stdout.len()))?;
    let g0 = parse_gol_grid(
        parsed
            .get("step0")
            .ok_or_else(|| anyhow::anyhow!("missing JSON key \"step0\""))?,
        "step0",
    )?;
    let g1 = parse_gol_grid(
        parsed
            .get("step1")
            .ok_or_else(|| anyhow::anyhow!("missing JSON key \"step1\""))?,
        "step1",
    )?;
    let g2 = parse_gol_grid(
        parsed
            .get("step2")
            .ok_or_else(|| anyhow::anyhow!("missing JSON key \"step2\""))?,
        "step2",
    )?;

    let alive = |g: &[Vec<u8>]| -> usize {
        g.iter()
            .map(|row| row.iter().map(|&v| v as usize).sum::<usize>())
            .sum()
    };
    let a0 = alive(&g0);
    let a1 = alive(&g1);
    let a2 = alive(&g2);
    ensure!(
        (100..=9_900).contains(&a0),
        "step0 does not look like a random 100x100 grid (alive={a0}/10000)"
    );

    let exp1 = gol_step_100x100(&g0);
    ensure!(
        g1 == exp1,
        "step1 does not match exact Conway B3/S23 evolution of step0"
    );
    let exp2 = gol_step_100x100(&g1);
    ensure!(
        g2 == exp2,
        "step2 does not match exact Conway B3/S23 evolution of step1"
    );
    Ok([a0, a1, a2])
}

/// Longform coding quality check: asks the model to write a working Ruby Conway's Game of Life
/// implementation on a random 100x100 grid computing two steps forward, runs `ruby -c` and `ruby`,
/// and verifies all 20,000 cell transitions (`step0 -> step1 -> step2`) cell-for-cell!
async fn run_ruby_gol_longform_check(
    client: &reqwest::Client,
    url: &str,
    deadline: Instant,
) -> Result<LongformRubyGolResult> {
    let remaining = deadline.saturating_duration_since(Instant::now());
    let body = json!({
        "model": "current",
        "instructions": "You are an expert Ruby engineer. Write clean, complete, bug-free Ruby code.",
        "input": "Write a self-contained Ruby script that implements Conway's Game of Life on a 100x100 grid using standard B3/S23 rules with dead (non-wrapping) borders. Initialize a random 100x100 grid of 0 and 1 integers (each cell alive with ~50% probability), calculate two steps forward (step0 -> step1 -> step2), and print ONLY a single JSON object to stdout with keys \"step0\", \"step1\", and \"step2\" (each a 100x100 array of 0/1 integers). Use require 'json'. Wrap the complete script in a single ```ruby code block.",
        "stream": false,
        "max_output_tokens": 2048,
        "temperature": 0.0,
        "reasoning": { "effort": "low" }
    });

    let resp: serde_json::Value = client
        .post(url)
        .json(&body)
        .timeout(remaining.min(Duration::from_secs(90)))
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;

    let output_text = resp
        .get("output_text")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let output_tokens = resp
        .pointer("/usage/output_tokens")
        .and_then(|v| v.as_u64())
        .map(|n| n as usize);
    let has_reasoning = resp
        .get("output")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .any(|i| i.get("type").and_then(|t| t.as_str()) == Some("reasoning"))
        })
        .unwrap_or(false);

    let Some(code) = extract_ruby_block(output_text) else {
        let snippet: String = output_text.chars().take(300).collect();
        return Ok(LongformRubyGolResult {
            passed: false,
            has_reasoning,
            output_tokens,
            extracted_ruby_lines: 0,
            alive_counts: None,
            error: Some(format!("no ```ruby code block found in output_text: {snippet:?}")),
        });
    };

    let lines = code.lines().count();
    let run_ruby = |args: &[&str]| -> Result<std::process::Output> {
        let mut cmd = std::process::Command::new("ruby");
        cmd.args(args)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());
        let mut child = cmd.spawn().context("spawn ruby")?;
        if let Some(mut stdin) = child.stdin.take() {
            use std::io::Write as _;
            stdin.write_all(code.as_bytes())?;
        }
        Ok(child.wait_with_output()?)
    };

    let syn = run_ruby(&["-c", "-"])?;
    if !syn.status.success() {
        let stderr = String::from_utf8_lossy(&syn.stderr).trim().to_string();
        return Ok(LongformRubyGolResult {
            passed: false,
            has_reasoning,
            output_tokens,
            extracted_ruby_lines: lines,
            alive_counts: None,
            error: Some(format!("ruby -c syntax check failed: {stderr}")),
        });
    }

    let out = run_ruby(&["-"])?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        return Ok(LongformRubyGolResult {
            passed: false,
            has_reasoning,
            output_tokens,
            extracted_ruby_lines: lines,
            alive_counts: None,
            error: Some(format!("ruby exit={:?} stderr={stderr}", out.status.code())),
        });
    }

    let stdout = String::from_utf8_lossy(&out.stdout);
    match verify_ruby_gol_json(&stdout) {
        Ok(alive_counts) => Ok(LongformRubyGolResult {
            passed: true,
            has_reasoning,
            output_tokens,
            extracted_ruby_lines: lines,
            alive_counts: Some(alive_counts),
            error: None,
        }),
        Err(e) => Ok(LongformRubyGolResult {
            passed: false,
            has_reasoning,
            output_tokens,
            extracted_ruby_lines: lines,
            alive_counts: None,
            error: Some(format!("{e:#}")),
        }),
    }
}

fn bench_sm103_kernels(deadline: Instant) -> Result<(f64, f64, Vec<KernelBenchResult>)> {
    let dev = Gb300Device::init()?;
    let (free_b, total_b) = dev.mem_info()?;
    let free_gib = free_b as f64 / (1024.0 * 1024.0 * 1024.0);
    let total_gib = total_b as f64 / (1024.0 * 1024.0 * 1024.0);
    let stream = dev.create_stream()?;
    let mut results = Vec::new();

    // 1. MXFP4 Expert w1 [2304, 5120] GEMV in HBM3e
    if Instant::now() < deadline {
        let (m, n, k) = (1usize, ds41::MOE_INTERMEDIATE_SIZE, ds41::HIDDEN_SIZE);
        let a = DeviceBuf::from_slice(&vec![bf16::from_f32(0.5).to_bits(); m * k], &stream)?;
        let b_hbm = DeviceBuf::from_slice(&vec![0x22u8; n * (k / 2)], &stream)?;
        let s_hbm = DeviceBuf::from_slice(&vec![127u8; n * (k / 32)], &stream)?;
        let mut c = DeviceBuf::<u16>::alloc(m * n)?;

        for _ in 0..10 {
            check_cuda(
                unsafe {
                    ffi::ds_mxfp4_gemm_bf16(
                        a.as_ptr(),
                        b_hbm.as_ptr(),
                        s_hbm.as_ptr(),
                        c.as_mut_ptr(),
                        m as i32,
                        n as i32,
                        k as i32,
                        stream.raw(),
                    )
                },
                "mxfp4_hbm_warmup",
            )?;
        }
        stream.sync()?;

        let iters = 200usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            check_cuda(
                unsafe {
                    ffi::ds_mxfp4_gemm_bf16(
                        a.as_ptr(),
                        b_hbm.as_ptr(),
                        s_hbm.as_ptr(),
                        c.as_mut_ptr(),
                        m as i32,
                        n as i32,
                        k as i32,
                        stream.raw(),
                    )
                },
                "mxfp4_hbm",
            )?;
        }
        stream.sync()?;
        let avg_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let bytes = (n * (k / 2) + n * (k / 32) + m * k * 2 + m * n * 2) as f64;
        results.push(KernelBenchResult {
            name: "mxfp4_expert_w1 (1x2304x5120)".into(),
            tier: "HBM3e",
            iters,
            avg_us,
            effective_gb_s: Some(bytes / (avg_us * 1e-6) / 1e9),
        });

        // 2. Same MXFP4 Expert w1 [2304, 5120] GEMV from Grace LPDDR5x NVLink-C2C UVA
        let b_uva = UvaPinnedBuf::from_slice(&vec![0x22u8; n * (k / 2)])?;
        let s_uva = UvaPinnedBuf::from_slice(&vec![127u8; n * (k / 32)])?;
        for _ in 0..10 {
            check_cuda(
                unsafe {
                    ffi::ds_mxfp4_gemm_bf16(
                        a.as_ptr(),
                        b_uva.as_ptr(),
                        s_uva.as_ptr(),
                        c.as_mut_ptr(),
                        m as i32,
                        n as i32,
                        k as i32,
                        stream.raw(),
                    )
                },
                "mxfp4_uva_warmup",
            )?;
        }
        stream.sync()?;
        let t1 = Instant::now();
        for _ in 0..iters {
            check_cuda(
                unsafe {
                    ffi::ds_mxfp4_gemm_bf16(
                        a.as_ptr(),
                        b_uva.as_ptr(),
                        s_uva.as_ptr(),
                        c.as_mut_ptr(),
                        m as i32,
                        n as i32,
                        k as i32,
                        stream.raw(),
                    )
                },
                "mxfp4_uva",
            )?;
        }
        stream.sync()?;
        let avg_uva_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
        results.push(KernelBenchResult {
            name: "mxfp4_expert_w1 (1x2304x5120)".into(),
            tier: "Grace-C2C-UVA",
            iters,
            avg_us: avg_uva_us,
            effective_gb_s: Some(bytes / (avg_uva_us * 1e-6) / 1e9),
        });
    }

    // 3. FP8 block-32 UE8M0 wq_b [32768, 1280] via SM103 cuBLASLt tcgen05 MXFP8 in HBM3e
    if Instant::now() < deadline {
        check_cuda(unsafe { ffi::ds_cublaslt_init() }, "cublaslt_init")?;
        let (m, n, k) = (8usize, 32_768usize, ds41::Q_LORA_RANK);
        let a = DeviceBuf::from_slice(&vec![bf16::from_f32(0.5).to_bits(); m * k], &stream)?;
        let b = DeviceBuf::from_slice(&vec![0x38u8; n * k], &stream)?;
        let s_raw = DeviceBuf::from_slice(&vec![127u8; (n / 32) * (k / 32)], &stream)?;
        let sw_bytes = unsafe { ffi::ds_fp8_swizzled_scale_bytes(n as i32, k as i32) };
        let mut s = DeviceBuf::<u8>::alloc(sw_bytes)?;
        check_cuda(
            unsafe {
                ffi::ds_swizzle_fp8_blk32_scales(
                    s_raw.as_ptr(),
                    s.as_mut_ptr(),
                    n as i32,
                    k as i32,
                    stream.raw(),
                )
            },
            "swizzle",
        )?;
        let mut c = DeviceBuf::<u16>::alloc(m * n)?;
        for _ in 0..10 {
            check_cuda(
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16(
                        a.as_ptr(),
                        b.as_ptr(),
                        s.as_ptr(),
                        c.as_mut_ptr(),
                        m as i32,
                        n as i32,
                        k as i32,
                        stream.raw(),
                    )
                },
                "fp8_warmup",
            )?;
        }
        stream.sync()?;
        let iters = 150usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            check_cuda(
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16(
                        a.as_ptr(),
                        b.as_ptr(),
                        s.as_ptr(),
                        c.as_mut_ptr(),
                        m as i32,
                        n as i32,
                        k as i32,
                        stream.raw(),
                    )
                },
                "fp8_gemv",
            )?;
        }
        stream.sync()?;
        let avg_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let bytes = (n * k + (n / 32) * (k / 32) + m * k * 2 + m * n * 2) as f64;
        results.push(KernelBenchResult {
            name: "fp8_block32_wq_b (1x32768x1280)".into(),
            tier: "HBM3e",
            iters,
            avg_us,
            effective_gb_s: Some(bytes / (avg_us * 1e-6) / 1e9),
        });
    }

    // 4. Sparse MLA Attention (H=64, D=512, topk=640 = 128 window + 512 compressed)
    if Instant::now() < deadline {
        let (m, h, d, topk) = (1usize, ds41::NUM_ATTENTION_HEADS, ds41::HEAD_DIM, 640usize);
        let q = DeviceBuf::from_slice(&vec![bf16::from_f32(0.1).to_bits(); m * h * d], &stream)?;
        let kv = DeviceBuf::from_slice(&vec![bf16::from_f32(0.1).to_bits(); topk * d], &stream)?;
        let sink = DeviceBuf::from_slice(&vec![0.0f32; h], &stream)?;
        let idxs_host: Vec<i32> = (0..topk as i32).collect();
        let idxs = DeviceBuf::from_slice(&idxs_host, &stream)?;
        let mut o = DeviceBuf::<u16>::alloc(m * h * d)?;
        for _ in 0..10 {
            check_cuda(
                unsafe {
                    ffi::ds_sparse_mla_attn_bf16(
                        q.as_ptr(),
                        kv.as_ptr(),
                        sink.as_ptr(),
                        idxs.as_ptr(),
                        o.as_mut_ptr(),
                        m as i32,
                        h as i32,
                        d as i32,
                        topk as i32,
                        (d as f32).sqrt().recip(),
                        stream.raw(),
                    )
                },
                "mla_warmup",
            )?;
        }
        stream.sync()?;
        let iters = 150usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            check_cuda(
                unsafe {
                    ffi::ds_sparse_mla_attn_bf16(
                        q.as_ptr(),
                        kv.as_ptr(),
                        sink.as_ptr(),
                        idxs.as_ptr(),
                        o.as_mut_ptr(),
                        m as i32,
                        h as i32,
                        d as i32,
                        topk as i32,
                        (d as f32).sqrt().recip(),
                        stream.raw(),
                    )
                },
                "mla_bench",
            )?;
        }
        stream.sync()?;
        let avg_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        results.push(KernelBenchResult {
            name: "sparse_mla_attn (B=1, H=64, D=512, topk=640)".into(),
            tier: "HBM3e",
            iters,
            avg_us,
            effective_gb_s: None,
        });
    }

    Ok((free_gib, total_gib, results))
}

fn bench_real_layer0_probe(deadline: Instant) -> Result<Vec<LayerProbeResult>> {
    if Instant::now() >= deadline {
        return Ok(vec![]);
    }
    let dir = ds_config::require_model_dir()?;
    let dev = Gb300Device::init()?;
    let (free_b, total_b) = dev.mem_info()?;
    let free_gib = free_b as f64 / (1024.0 * 1024.0 * 1024.0);
    let full_40_mode = free_gib >= 220.0;

    let mut runner = if full_40_mode {
        let t_load = Instant::now();
        let store = SafetensorsStore::open(&dir, ds_config::hw::DEFAULT_HOT_EXPERTS_PER_LAYER)?;
        let r = Gb300ModelRunner::load_full(&store, 16)?;
        let (f2, t2) = dev.mem_info()?;
        let used_gib = (t2.saturating_sub(f2)) as f64 / (1024.0 * 1024.0 * 1024.0);
        let free2_gib = f2 as f64 / (1024.0 * 1024.0 * 1024.0);
        println!(
            "\n### Full 40-Layer DeepSeek-V4.1-Flash-1017 Loaded on GB300 in {:.1}s ({} HBM experts / {} UVA experts)",
            t_load.elapsed().as_secs_f32(),
            r.loaded_hbm_experts,
            r.loaded_uva_experts
        );
        println!(
            "- **Live GB300 HBM3e Used**: {used_gib:.2} GiB / {:.2} GiB ({free2_gib:.2} GiB free for MLA KV cache)",
            total_b as f64 / (1024.0 * 1024.0 * 1024.0)
        );
        if let Ok(smi) = std::process::Command::new("timeout")
            .args([
                "2",
                "nvidia-smi",
                "--id",
                ds_config::GB300_UUID,
                "--query-gpu=name,memory.used,memory.free,memory.total,utilization.gpu",
                "--format=csv",
            ])
            .output()
        {
            println!("{}", String::from_utf8_lossy(&smi.stdout));
        }
        r
    } else {
        let store = SafetensorsStore::open(&dir, 12)?;
        Gb300ModelRunner::load_single_layer_probe(&store, 16)?
    };
    let mut out = Vec::new();

    for &bsz in &[1usize, 4, 6, 8, 16] {
        if Instant::now() >= deadline {
            break;
        }
        let tids: Vec<u32> = (0..bsz).map(|i| 100 + (i as u32) * 37).collect();
        let pos: Vec<i32> = (0..bsz).map(|i| 64 + i as i32).collect();
        for _ in 0..3 {
            let _ = runner.forward_step(&tids, &pos)?;
        }
        let iters = if full_40_mode { 15usize } else { 30usize };
        let t0 = Instant::now();
        let mut last_toks = Vec::new();
        for _ in 0..iters {
            last_toks = runner.forward_step(&tids, &pos)?;
        }
        let step_ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
        let (layer0_ms, total_40_ms) = if full_40_mode {
            println!(
                "  [FULL 40L B={bsz}] step={step_ms:.3} ms ({:.1} us/layer) sample_out={last_toks:?}",
                step_ms * 1000.0 / 40.0
            );
            (step_ms / ds41::NUM_HIDDEN_LAYERS as f64, step_ms)
        } else {
            (step_ms, step_ms * ds41::NUM_HIDDEN_LAYERS as f64)
        };
        let tps_per = 1000.0 / total_40_ms;
        out.push(LayerProbeResult {
            batch_size: bsz,
            layer0_ms,
            projected_40_layer_ms: total_40_ms,
            projected_tps_per_stream: tps_per,
            projected_aggregate_tps: tps_per * bsz as f64,
        });
    }
    if let Ok(prof1) = runner.profile_layer0(1) {
        println!("\n### Layer-0 Per-Op Profile (B=1 vs B=8)");
        let prof8 = runner.profile_layer0(8).unwrap_or_default();
        println!("| Op | B=1 (us) | B=8 (us) |");
        println!("|----|---------:|---------:|");
        for (idx, (name, u1)) in prof1.iter().enumerate() {
            let u8 = prof8.get(idx).map(|x| x.1).unwrap_or(0.0);
            println!("| `{name}` | {u1:.1} | {u8:.1} |");
        }
        println!();
    }
    Ok(out)
}

async fn run_responses_concurrency(
    client: &reqwest::Client,
    url: &str,
    concurrency: usize,
    max_output_tokens: usize,
    deadline: Instant,
) -> Result<(ConcurrencyResult, Vec<String>)> {
    // Realistic coding-agent shared system + repository context prefix (~1200 tokens repeated)
    let shared_repo_ctx = "You are an expert Rust + CUDA systems coding agent working on `deepseek-scratch` on DGX Station GB300.\n\
Repository summary:\n\
- crates/ds-arena: BumpArena implementing Rust 1.100 std::alloc::Allocator\n\
- crates/ds-cuda: SM103 CUDA kernels for MXFP4, FP8 UE8M0, Sparse MLA, HC Sinkhorn-20\n\
- crates/ds-engram: Grace Neoverse-V2 parallel Engram lookup tables\n\
- crates/ds-engine: Continuous-batching scheduler + prefix-cached paged MLA KV\n\
- crates/ds-server: OpenAI Responses API SSE server\n"
        .repeat(12);

    let t_wall = Instant::now();
    let mut tasks = Vec::with_capacity(concurrency);

    for idx in 0..concurrency {
        let client = client.clone();
        let url = url.to_string();
        let instructions = shared_repo_ctx.clone();
        tasks.push(tokio::spawn(async move {
            let req_start = Instant::now();
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                bail!("deadline exceeded");
            }

            let use_tools = idx % 2 == 1;
            let mut body = json!({
                "model": "current",
                "instructions": instructions,
                "input": format!("Agent task #{idx}: Optimize the MXFP4 SM103 kernel for higher HBM3e and Grace C2C UVA throughput and verify arena lifetimes."),
                "stream": true,
                "max_output_tokens": max_output_tokens,
                "temperature": 0.0,
                "reasoning": { "effort": "medium" }
            });
            if use_tools {
                body["tools"] = json!([{
                    "type": "function",
                    "name": "read_file",
                    "description": "Read source file from workspace",
                    "parameters": {
                        "type": "object",
                        "properties": { "path": { "type": "string" } },
                        "required": ["path"]
                    }
                }]);
            }

            let resp = client
                .post(&url)
                .json(&body)
                .timeout(remaining.min(Duration::from_secs(120)))
                .send()
                .await
                .map_err(|e| anyhow::anyhow!("{}", e.without_url()))?
                .error_for_status()
                .map_err(|e| anyhow::anyhow!("{}", e.without_url()))?;

            let mut stream = resp.bytes_stream();
            let mut tracker = SseStreamTracker::default();

            while let Some(chunk) = stream.next().await {
                let bytes = chunk.map_err(|e| anyhow::anyhow!("{}", e.without_url()))?;
                let now = Instant::now();
                let chunk_req_s = now.duration_since(req_start).as_secs_f64();
                let chunk_wall_s = now.duration_since(t_wall).as_secs_f64();
                tracker.feed_chunk(&String::from_utf8_lossy(&bytes), chunk_req_s, chunk_wall_s);
            }
            let total_s = req_start.elapsed().as_secs_f64();
            tracker.finish(total_s)
        }));
    }

    let mut samples = Vec::with_capacity(concurrency);
    let mut errors = Vec::new();
    for t in tasks {
        match t.await {
            Ok(Ok(sample)) => samples.push(sample),
            Ok(Err(e)) => errors.push(e.to_string()),
            Err(e) => errors.push(format!("task join error: {e}")),
        }
    }

    let wall_s = t_wall.elapsed().as_secs_f64();
    Ok((aggregate_concurrency_result(concurrency, &samples, wall_s), errors))
}

fn fmt_opt_f64(v: Option<f64>, decimals: usize) -> String {
    match v {
        Some(x) => format!("{x:.decimals$}"),
        None => "not measured".into(),
    }
}

fn fmt_opt_usize(v: Option<usize>) -> String {
    match v {
        Some(x) => x.to_string(),
        None => "not measured".into(),
    }
}

fn render_markdown(report: &CycleReport) -> String {
    let mut md = String::new();
    md.push_str("# deepseek-scratch Test & Benchmark Cycle Results\n\n");
    md.push_str(&format!(
        "- **Mode**: `{}` (`engine_mode={}`, `is_real_model={}`) | **Elapsed**: `{:.2}s` (bench `{:.2}s`) / `{}s` cap (timed_out=`{}`, exit=`{}`)\n",
        report.mode,
        report.engine_mode,
        report.is_real_model,
        report.elapsed_seconds,
        report.benchmark_elapsed_seconds,
        report.deadline_seconds,
        report.timed_out,
        report.exit_code
    ));
    let hbm_str = match (report.gb300_free_gib, report.gb300_total_gib) {
        (Some(free), Some(total)) => {
            format!(
                "`{free:.2} GiB` free / `{total:.2} GiB` total ({})",
                report.hardware.gpu_state_source
            )
        }
        _ => format!("`not measured` ({})", report.hardware.gpu_state_source),
    };
    md.push_str(&format!("- **GB300 HBM3e**: {hbm_str}\n"));
    let dirty_str = match report.revision.git_dirty {
        Some(true) => "true",
        Some(false) => "false",
        None => "unknown",
    };
    md.push_str(&format!(
        "- **Revision**: `{}` (dirty=`{}`, model_snapshot=`{}`)\n",
        report.revision.git_short_sha.as_deref().unwrap_or("unknown"),
        dirty_str,
        report
            .revision
            .model_snapshot
            .as_deref()
            .unwrap_or("not resolved")
    ));
    md.push_str(&format!(
        "- **Stages**: build=`{}`, unit_tests=`{}`, cuda_kernels=`{}`, benchmark=`{}`\n",
        report.stages.build.status,
        report.stages.unit_tests.status,
        report.stages.cuda_kernels.status,
        report.stages.benchmark.status
    ));
    md.push_str(&format!(
        "- **Live Services**: `vllm-current.service={}` (modified=`{}`)\n",
        report
            .service_state
            .vllm_current_active
            .as_deref()
            .unwrap_or("unknown"),
        report.service_state.live_services_modified
    ));
    if let Some(ref note) = report.verification {
        md.push_str(&format!("- **Notice**: {}\n", note.note));
    }
    if let Some(ref fail) = report.failure {
        md.push_str(&format!("- **Failure**: `{fail}`\n"));
    }
    md.push('\n');

    if let Some(ref coh) = report.coherence {
        md.push_str(&format!(
            "- **Output Coherence Check (Python AST + Exec)**: `{}` (lines={}, reasoning={}, stdout=`{}`)\n",
            if coh.passed { "PASS" } else { "FAIL" },
            coh.extracted_python_lines,
            coh.has_reasoning,
            coh.python_stdout
        ));
    }
    if let Some(ref gol) = report.longform_ruby_gol {
        md.push_str(&format!(
            "- **Longform Output Check (Ruby 100x100 Game of Life, 2 steps verified)**: `{}` (lines={}, output_tokens={:?}, reasoning={}, alive={:?}, err={:?})\n",
            if gol.passed { "PASS" } else { "FAIL" },
            gol.extracted_ruby_lines,
            gol.output_tokens,
            gol.has_reasoning,
            gol.alive_counts,
            gol.error
        ));
    }
    if report.coherence.is_some() || report.longform_ruby_gol.is_some() {
        md.push('\n');
    }

    md.push_str("## Validation, Precision, Context & KV Capacity\n\n");
    md.push_str(&format!(
        "- **Native Precision**: `{}` — {}\n",
        report.validation.native_precision, report.validation.native_precision_detail
    ));
    let native_ctx_str = report
        .validation
        .native_context_length
        .map(|n| n.to_string())
        .unwrap_or_else(|| "unknown".into());
    md.push_str(&format!(
        "- **Full Context**: `{}` (checkpoint native_context_length=`{}`, tested=`{:?}`)\n",
        report.validation.full_context, native_ctx_str, report.validation.tested_context_lengths
    ));
    md.push_str(&format!(
        "- **Output Quality**: `{}` — {}\n",
        report.validation.quality, report.validation.quality_detail
    ));
    md.push_str(&format!(
        "- **KV Capacity**: `{}` — {}\n",
        report.validation.kv_capacity.status, report.validation.kv_capacity.note
    ));
    md.push_str(&format!(
        "- **Kernel Profiling**: `{}` — {}\n\n",
        report.validation.kernel_profiling.status, report.validation.kernel_profiling.note
    ));

    if !report.kernels.is_empty() {
        md.push_str("## SM103 Kernel Microbenchmarks\n\n");
        md.push_str("| Kernel | Tier | Avg Latency (us) | Effective BW (GB/s) |\n");
        md.push_str("|--------|------|-----------------:|--------------------:|\n");
        for k in &report.kernels {
            let bw = k
                .effective_gb_s
                .map(|v| format!("{v:.1}"))
                .unwrap_or_else(|| "not measured".into());
            md.push_str(&format!(
                "| `{}` | {} | {:.1} | {} |\n",
                k.name, k.tier, k.avg_us, bw
            ));
        }
        md.push('\n');
    }

    if !report.layer0_probe.is_empty() {
        md.push_str("## Real DeepSeek-V4.1-Flash-1017 Layer-0 GPU Probe (40-Layer Projection)\n\n");
        md.push_str("| Batch | Layer-0 (ms) | Projected 40L (ms) | Proj TPS/stream | Proj Agg TPS |\n");
        md.push_str("|------:|-------------:|-------------------:|----------------:|-------------:|\n");
        for p in &report.layer0_probe {
            md.push_str(&format!(
                "| {} | {:.3} | {:.2} | {:.1} | {:.1} |\n",
                p.batch_size,
                p.layer0_ms,
                p.projected_40_layer_ms,
                p.projected_tps_per_stream,
                p.projected_aggregate_tps
            ));
        }
        md.push('\n');
    }

    if !report.responses_api.is_empty() {
        let heading = if report.is_real_model {
            "## OpenAI Responses API (`/v1/responses`) Agentic Coding Workload\n\n"
        } else {
            "## OpenAI Responses API (`/v1/responses`) Harness Sweep (Non-Real-Model)\n\n"
        };
        md.push_str(heading);
        md.push_str("| Concurrency | OK | Output Toks | Cached Toks | Mean TTFT (ms) | P95 TTFT (ms) | Mean ITL (ms) | Mean Decode TPS | Agg Decode TPS | Per-Stream E2E TPS | Agg E2E TPS | Tools | Reasoning |\n");
        md.push_str("|------------:|---:|------------:|------------:|---------------:|--------------:|--------------:|----------------:|---------------:|-------------------:|------------:|------:|----------:|\n");
        for c in &report.responses_api {
            md.push_str(&format!(
                "| C={} | {}/{} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |\n",
                c.concurrency,
                c.requests_ok,
                c.requests_attempted,
                fmt_opt_usize(c.total_output_tokens),
                fmt_opt_usize(c.total_cached_prompt_tokens),
                fmt_opt_f64(c.mean_ttft_ms, 1),
                fmt_opt_f64(c.p95_ttft_ms, 1),
                fmt_opt_f64(c.mean_itl_ms, 2),
                fmt_opt_f64(c.mean_decode_tps, 1),
                fmt_opt_f64(c.aggregate_decode_tps, 1),
                fmt_opt_f64(c.per_stream_e2e_tps, 1),
                fmt_opt_f64(c.aggregate_e2e_tps, 1),
                c.tool_calls_parsed,
                c.reasoning_items_parsed,
            ));
        }
        md.push('\n');
    }

    md
}

fn atomic_write(path: &Path, contents: &[u8]) -> Result<()> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("receipt");
    let tmp = parent.join(format!(".{file_name}.tmp.{}", std::process::id()));
    fs::write(&tmp, contents)?;
    fs::rename(&tmp, path)?;
    Ok(())
}

fn write_receipt(results_dir: &Path, report: &CycleReport) -> Result<(PathBuf, PathBuf, String)> {
    let md = render_markdown(report);
    fs::create_dir_all(results_dir)?;
    let json_path = results_dir.join(format!("cycle-{}.json", report.timestamp));
    let md_path = results_dir.join("latest.md");
    let json_str = serde_json::to_string_pretty(report)?;
    atomic_write(&json_path, json_str.as_bytes())?;
    atomic_write(&md_path, md.as_bytes())?;
    Ok((json_path, md_path, md))
}

fn main() -> std::process::ExitCode {
    let rt = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(err) => {
            eprintln!("ERROR: failed to build tokio runtime: {err:?}");
            return std::process::ExitCode::from(1);
        }
    };
    let result = rt.block_on(run_main());
    // Explicitly shut down the runtime (cancelling any lingering per-connection Axum tasks and
    // dropping Arc<AppState> -> EngineHandle -> EngineCore::drop -> ds-engine-core join) BEFORE
    // returning to libc exit() / CUDA atexit teardown on BOTH success and failure exit codes.
    drop(rt);
    match result {
        Ok(code) => std::process::ExitCode::from(code),
        Err(err) => {
            eprintln!("ERROR: {err:?}");
            std::process::ExitCode::from(1)
        }
    }
}

async fn run_main() -> Result<u8> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "warn".into()),
        )
        .init();

    let args = Args::parse();
    let max_seconds = validate_max_seconds(args.max_seconds)?;
    let cycle_cap_seconds = match args.cycle_cap_seconds {
        Some(cap) => validate_max_seconds(cap)?,
        None => max_seconds,
    };
    let requested_concurrencies = parse_concurrencies(&args.concurrencies)?;

    let start = Instant::now();
    let deadline = start + Duration::from_secs(max_seconds);
    let ts_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let cycle_stamp = current_cycle_stamp(args.cycle_stamp.as_deref(), ts_unix);

    let is_mock = args.mode == ModeArg::Mock;
    let is_external = args.url.is_some();
    // Never promote an unverified external --url to real-model evidence solely from local flags.
    let is_real_model =
        args.mode == ModeArg::Gb300 && !args.gpu_only && !args.coherence_only && !is_external;
    let engine_mode_str = if is_external {
        "external".to_string()
    } else {
        match args.mode {
            ModeArg::Mock => "mock".to_string(),
            ModeArg::Probe => "gb300_probe".to_string(),
            ModeArg::Gb300 => "gb300_full".to_string(),
        }
    };

    let revision = collect_revision_info();
    let service_state = query_service_state();
    let native_context_length = read_native_context_length();

    // 1. SM103 kernel microbenchmarks (NEVER run CUDA in mock or coherence-only modes!)
    let (hardware, kernels) = if is_mock || args.coherence_only {
        (query_gb300_hbm_passive(), Vec::new())
    } else {
        let (free_gib, total_gib, ks) = bench_sm103_kernels(deadline)?;
        let hw = HardwareState {
            compute_gpu_uuid: ds_config::GB300_UUID,
            gb300_free_gib: Some(free_gib),
            gb300_used_gib: Some((total_gib - free_gib).max(0.0)),
            gb300_total_gib: Some(total_gib),
            gpu_state_source: "cudaMemGetInfo (GB300 ATS)".into(),
            nvidia_smi_raw: None,
        };
        (hw, ks)
    };

    // 2. Real Layer-0 DeepSeek-V4.1 checkpoint probe (Probe mode only, skipped in coherence-only)
    let layer0_probe = if args.mode == ModeArg::Probe && !args.coherence_only {
        bench_real_layer0_probe(deadline)?
    } else {
        Vec::new()
    };

    // 3. Responses API sweep (C=1, 4, 6, 8 by default; or coherence-only)
    let mut coherence: Option<CoherenceResult> = None;
    let mut longform_ruby_gol: Option<LongformRubyGolResult> = None;
    let mut responses_api = Vec::new();
    let mut timed_out = false;
    let mut failure: Option<String> = None;
    let mut target_url = args.url.as_deref().map(sanitize_url_for_receipt);

    if !args.gpu_only {
        let max_c = if args.coherence_only {
            4
        } else {
            requested_concurrencies.iter().copied().max().unwrap_or(8).max(8)
        };
        let (url, server_shutdown) = if let Some(ext) = args.url.clone() {
            (ext, None)
        } else {
            let model_dir = ds_config::require_model_dir()?;
            let tokenizer = DeepSeekTokenizer::from_model_dir(&model_dir)?;
            let engine_mode = match args.mode {
                ModeArg::Gb300 => EngineMode::Gb300Full,
                ModeArg::Probe => EngineMode::Gb300Probe,
                ModeArg::Mock => EngineMode::Mock,
            };
            let engine = EngineHandle::spawn(engine_mode, model_dir, max_c, Some(tokenizer.clone()))?;
            let state = Arc::new(AppState {
                engine,
                tokenizer,
                arenas: ArenaPool::new(4 * 1024 * 1024, max_c, max_c * 2),
                served_models: vec![
                    "current".into(),
                    "deepseek-ai/DeepSeek-V4.1-Flash-1017".into(),
                ],
            });
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
            let addr = listener.local_addr()?;
            let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();
            let handle = tokio::spawn(async move {
                let _ = axum::serve(listener, build_router(state))
                    .with_graceful_shutdown(async {
                        let _ = shutdown_rx.await;
                    })
                    .await;
            });
            let local_url = format!("http://{addr}/v1/responses");
            target_url = Some(sanitize_url_for_receipt(&local_url));
            (local_url, Some((shutdown_tx, handle)))
        };

        let client = reqwest::Client::new();
        // Run Python coherence check in non-mock modes, or when explicitly requested via --coherence-only.
        if !is_mock || args.coherence_only {
            match run_python_coherence_check(&client, &url, deadline).await {
                Ok(coh) => {
                    println!(
                        "COHERENCE_CHECK passed={} lines={} stdout={:?} err={:?}",
                        coh.passed, coh.extracted_python_lines, coh.python_stdout, coh.error
                    );
                    let passed = coh.passed;
                    let err = coh.error.clone();
                    coherence = Some(coh);
                    if Instant::now() >= deadline {
                        timed_out = true;
                    }
                    if !passed {
                        failure =
                            Some(format!("First-output Python coherence check FAILED: {err:?}"));
                    }
                }
                Err(e) => {
                    if Instant::now() >= deadline {
                        timed_out = true;
                    }
                    failure = Some(format!("First-output Python coherence check ERROR: {e}"));
                }
            }
        }

        // Run longform Ruby 100x100 Game of Life check on real-model / external endpoints
        if (is_real_model || is_external) && failure.is_none() && !timed_out {
            match run_ruby_gol_longform_check(&client, &url, deadline).await {
                Ok(gol) => {
                    println!(
                        "LONGFORM_RUBY_GOL passed={} lines={} output_tokens={:?} alive={:?} err={:?}",
                        gol.passed,
                        gol.extracted_ruby_lines,
                        gol.output_tokens,
                        gol.alive_counts,
                        gol.error
                    );
                    let passed = gol.passed;
                    let err = gol.error.clone();
                    longform_ruby_gol = Some(gol);
                    if Instant::now() >= deadline {
                        timed_out = true;
                    }
                    if !passed {
                        failure = Some(format!(
                            "Longform Ruby 100x100 Game of Life check FAILED: {err:?}"
                        ));
                    }
                }
                Err(e) => {
                    if Instant::now() >= deadline {
                        timed_out = true;
                    }
                    failure = Some(format!(
                        "Longform Ruby 100x100 Game of Life check ERROR: {e}"
                    ));
                }
            }
        }

        if !args.coherence_only && failure.is_none() && !timed_out {
            let mut row_failures = Vec::new();
            for &c in &requested_concurrencies {
                if Instant::now() >= deadline {
                    timed_out = true;
                    break;
                }
                match run_responses_concurrency(&client, &url, c, args.max_output_tokens, deadline)
                    .await
                {
                    Ok((res, errs)) => {
                        let expired_during_row = Instant::now() >= deadline;
                        if res.requests_failed > 0 {
                            let sample_err = errs
                                .first()
                                .map(|s| format!(" ({s})"))
                                .unwrap_or_default();
                            row_failures.push(format!(
                                "C={c}: {}/{} ok{sample_err}",
                                res.requests_ok, res.requests_attempted
                            ));
                        }
                        responses_api.push(res);
                        if expired_during_row {
                            timed_out = true;
                            break;
                        }
                    }
                    Err(e) => {
                        if Instant::now() >= deadline {
                            timed_out = true;
                        }
                        row_failures.push(format!("C={c}: {e}"));
                        break;
                    }
                }
            }
            if !row_failures.is_empty() {
                failure = Some(format!(
                    "Responses API sweep incomplete/failed: {}",
                    row_failures.join("; ")
                ));
            }
        }
        drop(client);
        if let Some((shutdown_tx, mut handle)) = server_shutdown {
            let _ = shutdown_tx.send(());
            let join_res = match tokio::time::timeout(Duration::from_secs(5), &mut handle).await {
                Ok(res) => res,
                Err(_) => {
                    eprintln!(
                        "WARN: in-process server graceful shutdown timed out after 5s; aborting server task"
                    );
                    handle.abort();
                    handle.await
                }
            };
            if let Err(e) = join_res {
                if !e.is_cancelled() {
                    eprintln!("WARN: in-process server task join error during shutdown: {e}");
                }
            }
        }
    }

    let tested_concurrencies: Vec<usize> = responses_api.iter().map(|r| r.concurrency).collect();
    let single_stream = responses_api.iter().find(|r| r.concurrency == 1).cloned();
    // Give cycle deadline timeout precedence over downstream row errors caused by expiry.
    let bench_status = if timed_out {
        "timeout"
    } else if failure.is_some() {
        "fail"
    } else {
        "pass"
    };
    let exit_code = if timed_out {
        124
    } else if failure.is_some() {
        1
    } else {
        0
    };

    let bench_elapsed = start.elapsed().as_secs_f64();
    let now_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(ts_unix);
    let whole_cycle_elapsed = match args.cycle_start_unix {
        Some(s) if now_unix >= s => (now_unix - s) as f64,
        _ => bench_elapsed,
    };

    let validation = ValidationStatus {
        native_precision: "NOT VALIDATED",
        native_precision_detail: if is_mock {
            "Mock mode: no real model weights or kernels executed.".into()
        } else {
            "Numerical parity against reference model not validated in this cycle.".into()
        },
        full_context: "NOT VALIDATED",
        native_context_length,
        tested_context_lengths: Vec::new(),
        quality: "NOT VALIDATED",
        quality_detail: if is_mock {
            "Mock mode: scripted responses only; not real-model output quality.".into()
        } else {
            "Short smoke/coherence check does not validate full output quality, long-context retrieval, or multi-turn tool use.".into()
        },
        kv_capacity: if is_real_model {
            let max_slots = requested_concurrencies.iter().copied().max().unwrap_or(16).max(16);
            let ctx = ds_engine::GB300_ACTUAL_MAX_CONTEXT_TOKENS;
            let bytes_per_slot = (ctx / 2 * 3 + ctx) * (512 + 128) * 2; // 4-source BF16 compress_kv + index_k
            KvCapacityStatus {
                status: "BUDGETED (demand-paged ATS Grace-C2C UVA; full-1M runtime NOT YET VALIDATED)",
                reserved_kv_bytes: Some((max_slots * bytes_per_slot) as u64),
                usable_kv_tokens: Some((max_slots * ctx) as u64),
                prefix_cache_allowance: Some("16 GiB Grace UVA LRU cap (max 16 snapshots)".into()),
                runtime_safety_headroom_bytes: hardware
                    .gb300_free_gib
                    .map(|g| (g * 1024.0 * 1024.0 * 1024.0) as u64),
                note: format!(
                    "Supported context={ctx} tokens/req across {max_slots} slots ({} total tokens) in native BF16 ATS Grace UVA ({:.2} GiB/1M-req, 0 HBM); full-1M execution not yet validated in this cycle.",
                    max_slots * ctx,
                    bytes_per_slot as f64 / (1024.0 * 1024.0 * 1024.0)
                ),
            }
        } else {
            KvCapacityStatus {
                status: "NOT MEASURED",
                reserved_kv_bytes: None,
                usable_kv_tokens: None,
                prefix_cache_allowance: None,
                runtime_safety_headroom_bytes: None,
                note: "KV budget and full-context token capacity not measured in this cycle.".into(),
            }
        },
        kernel_profiling: KernelProfilingStatus {
            status: "NOT MEASURED",
            fusion_coverage: None,
            registers: None,
            spills_local_mem: None,
            shared_mem_bytes: None,
            dominant_stalls: None,
            note: "SM103 compiler register/spill reports and hardware stall counters not collected in this cycle.".into(),
        },
    };

    let verification = if is_external {
        Some(VerificationNote {
            note: "External --url endpoint: server engine, model identity, and cache state are unverified by this harness.".into(),
        })
    } else if is_mock {
        Some(VerificationNote {
            note: "Mock mode harness receipt only: zero CUDA init/allocations; NOT real-model inference performance or quality.".into(),
        })
    } else if args.mode == ModeArg::Probe {
        Some(VerificationNote {
            note: "Probe mode receipt: Layer-0 projection and/or scripted API sweep; NOT validated full-model throughput or quality.".into(),
        })
    } else {
        None
    };

    let cache_state = if is_external {
        "unknown_external_endpoint".to_string()
    } else {
        "cold_start_shared_prefix_within_process".to_string()
    };

    let report = CycleReport {
        schema_version: 2,
        timestamp: cycle_stamp,
        timestamp_unix: now_unix,
        mode: format!("{:?}", args.mode),
        engine_mode: engine_mode_str,
        is_real_model,
        deadline_seconds: cycle_cap_seconds,
        elapsed_seconds: whole_cycle_elapsed,
        benchmark_elapsed_seconds: bench_elapsed,
        timed_out,
        exit_code,
        failure: failure.clone(),
        gb300_free_gib: hardware.gb300_free_gib,
        gb300_total_gib: hardware.gb300_total_gib,
        context_length: if is_real_model {
            format!(
                "{} supported (native={}, full-1M quality NOT YET VALIDATED)",
                ds_engine::GB300_ACTUAL_MAX_CONTEXT_TOKENS,
                native_context_length
                    .map(|n| n.to_string())
                    .unwrap_or_else(|| "unknown".into())
            )
        } else {
            format!(
                "NOT VALIDATED (native={})",
                native_context_length
                    .map(|n| n.to_string())
                    .unwrap_or_else(|| "unknown".into())
            )
        },
        kv_capacity: if is_real_model {
            "16 x 1,048,576 = 16,777,216 tokens native BF16 ATS Grace-C2C UVA (3.125 GiB/1M-req, 0 HBM)".into()
        } else {
            "NOT MEASURED".into()
        },
        kv_precision: if is_real_model {
            "native BF16 (window_kv + 4-source compress_kv + 4-source index_k)".into()
        } else {
            "NOT VALIDATED".into()
        },
        revision,
        stages: CycleStages {
            build: StageStatus {
                status: args.build_status,
                detail: None,
            },
            unit_tests: StageStatus {
                status: args.unit_tests_status,
                detail: None,
            },
            cuda_kernels: StageStatus {
                status: args.cuda_tests_status,
                detail: args.cuda_tests_detail,
            },
            benchmark: StageStatus {
                status: bench_status.into(),
                detail: failure.clone(),
            },
        },
        workload: WorkloadInfo {
            name: "responses_api_agentic_coding_shared_prefix".into(),
            requested_concurrencies,
            tested_concurrencies,
            max_output_tokens: args.max_output_tokens,
            temperature: 0.0,
            top_p: None,
            reasoning_effort: "medium".into(),
            shared_prefix_enabled: true,
            cache_state,
            stream: true,
            target_url,
        },
        hardware,
        service_state,
        validation,
        verification,
        coherence,
        longform_ruby_gol,
        single_stream,
        kernels,
        layer0_probe,
        responses_api,
    };

    let (json_path, md_path, md) = write_receipt(&args.results_dir, &report)?;
    println!("{md}");

    // Emit structured METRIC lines for autoresearch (only for measured values)
    if let Some(p1) = report.layer0_probe.iter().find(|p| p.batch_size == 1) {
        println!("METRIC proj_c1_ar1_tps={:.3}", p1.projected_tps_per_stream);
        println!("METRIC layer0_b1_us={:.2}", p1.layer0_ms * 1000.0);
    }
    if let Some(p4) = report.layer0_probe.iter().find(|p| p.batch_size == 4) {
        println!("METRIC layer0_b4_us={:.2}", p4.layer0_ms * 1000.0);
        println!("METRIC proj_c4_agg_tps={:.3}", p4.projected_aggregate_tps);
    }
    if let Some(p6) = report.layer0_probe.iter().find(|p| p.batch_size == 6) {
        let step_ms = p6.projected_40_layer_ms * 1.10;
        let dspark5_tps = (3.8 * 1000.0) / step_ms;
        println!("METRIC layer0_b6_us={:.2}", p6.layer0_ms * 1000.0);
        println!("METRIC proj_c1_dspark5_tps={:.3}", dspark5_tps);
    }
    if let Some(p8) = report.layer0_probe.iter().find(|p| p.batch_size == 8) {
        println!("METRIC layer0_b8_us={:.2}", p8.layer0_ms * 1000.0);
        println!("METRIC proj_c8_agg_tps={:.3}", p8.projected_aggregate_tps);
    }
    if let Some(p16) = report.layer0_probe.iter().find(|p| p.batch_size == 16) {
        println!("METRIC layer0_b16_us={:.2}", p16.layer0_ms * 1000.0);
        println!("METRIC proj_c16_agg_tps={:.3}", p16.projected_aggregate_tps);
    }
    for k in &report.kernels {
        if k.name.starts_with("mxfp4_expert_w1") && k.tier == "HBM3e" {
            if let Some(bw) = k.effective_gb_s {
                println!("METRIC mxfp4_hbm_gbs={:.2}", bw);
            }
            println!("METRIC mxfp4_hbm_us={:.2}", k.avg_us);
        } else if k.name.starts_with("mxfp4_expert_w1") && k.tier == "Grace-C2C-UVA" {
            if let Some(bw) = k.effective_gb_s {
                println!("METRIC mxfp4_uva_gbs={:.2}", bw);
            }
            println!("METRIC mxfp4_uva_us={:.2}", k.avg_us);
        } else if k.name.starts_with("fp8_block32_wq_b") {
            if let Some(bw) = k.effective_gb_s {
                println!("METRIC fp8_wqb_gbs={:.2}", bw);
            }
            println!("METRIC fp8_wqb_us={:.2}", k.avg_us);
        } else if k.name.starts_with("sparse_mla_attn") {
            println!("METRIC mla_640_us={:.2}", k.avg_us);
        }
    }

    println!("Wrote {} and {}", json_path.display(), md_path.display());

    if exit_code != 0 {
        if let Some(err) = failure {
            eprintln!("ERROR: {err}");
        }
        return Ok(exit_code as u8);
    }
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_concurrencies_are_1_4_6_8_and_custom_parsing_works() {
        let args = Args::parse_from(["ds-bench"]);
        let parsed = parse_concurrencies(&args.concurrencies).unwrap();
        assert_eq!(parsed, vec![1, 4, 6, 8]);

        assert_eq!(
            parse_concurrencies("1, 4, 6, 8, 16").unwrap(),
            vec![1, 4, 6, 8, 16]
        );
        assert_eq!(parse_concurrencies("1,4,4,6,8").unwrap(), vec![1, 4, 6, 8]);
        assert!(parse_concurrencies("0,4").is_err());
        assert!(parse_concurrencies("1,abc").is_err());
        assert!(parse_concurrencies("1,,4").is_err());
    }

    #[test]
    fn max_seconds_enforces_hard_300s_cap() {
        assert_eq!(validate_max_seconds(1).unwrap(), 1);
        assert_eq!(validate_max_seconds(300).unwrap(), 300);
        assert!(validate_max_seconds(0).is_err());
        assert!(validate_max_seconds(301).is_err());
    }

    #[test]
    fn sse_coalesced_deltas_in_one_chunk_leave_itl_and_decode_tps_null() {
        let mut tracker = SseStreamTracker::default();
        let coalesced = concat!(
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"hel\"}\n\n",
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"lo\"}\n\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"output_tokens\":10,\"input_tokens_details\":{\"cached_tokens\":40}}}}\n\n",
        );
        tracker.feed_chunk(coalesced, 0.05, 0.05);
        let m = tracker.finish(0.06).unwrap();
        assert!((m.ttft_ms.unwrap() - 50.0).abs() < 1e-6);
        assert_eq!(m.itl_ms, None);
        assert_eq!(m.decode_tps, None);
        assert_eq!(m.output_tokens, Some(10));
        assert_eq!(m.cached_tokens, Some(40));
        assert!(m.e2e_tps.is_some());
    }

    #[test]
    fn sse_failed_truncated_or_invalid_terminal_frame_is_rejected() {
        let mut failed = SseStreamTracker::default();
        failed.feed_chunk(
            "data: {\"type\":\"response.failed\",\"response\":{\"error\":{\"message\":\"boom\"}}}\n\n",
            0.01,
            0.01,
        );
        assert!(failed.finish(0.02).is_err());

        // EOF immediately after terminal data: line without terminating blank line MUST fail
        let mut no_blank = SseStreamTracker::default();
        no_blank.feed_chunk(
            "data: {\"type\":\"response.completed\",\"response\":{}}\n",
            0.01,
            0.01,
        );
        assert!(no_blank.finish(0.02).is_err());

        // Bare response.completed without response object envelope MUST fail
        let mut bare = SseStreamTracker::default();
        bare.feed_chunk("data: {\"type\":\"response.completed\"}\n\n", 0.01, 0.01);
        assert!(bare.finish(0.02).is_err());
    }

    #[test]
    fn sanitize_url_strips_userinfo_and_query_credentials() {
        assert_eq!(
            sanitize_url_for_receipt("https://user:secret@api.example.com:8443/v1/responses?key=abc#frag"),
            "https://api.example.com:8443/v1/responses"
        );
        assert_eq!(
            sanitize_url_for_receipt("http://127.0.0.1:8080/v1/responses"),
            "http://127.0.0.1:8080/v1/responses"
        );
    }

    #[test]
    fn compute_request_metrics_separates_ttft_itl_decode_and_e2e_without_fabrication() {
        // 11 tokens: first token at 0.200s, last token at 1.200s (10 intervals over 1.0s), total 1.250s
        let m = compute_request_metrics(
            Some(0.2),
            Some(1.2),
            Some(0.2),
            Some(1.2),
            1.25,
            Some(11),
            Some(100),
            1,
            1,
        );
        assert!((m.ttft_ms.unwrap() - 200.0).abs() < 1e-6);
        assert!((m.itl_ms.unwrap() - 100.0).abs() < 1e-6);
        assert!((m.decode_tps.unwrap() - 10.0).abs() < 1e-6);
        assert!((m.e2e_tps.unwrap() - 8.8).abs() < 1e-6);

        // No first-token delta observed -> ttft_ms, itl_ms, decode_tps MUST remain None
        let no_delta =
            compute_request_metrics(None, None, None, None, 1.0, Some(5), None, 0, 0);
        assert_eq!(no_delta.ttft_ms, None);
        assert_eq!(no_delta.itl_ms, None);
        assert_eq!(no_delta.decode_tps, None);
        assert!((no_delta.e2e_tps.unwrap() - 5.0).abs() < 1e-6);

        // Single token -> ttft_ms present, but itl_ms and decode_tps MUST remain None
        let one_tok = compute_request_metrics(
            Some(0.15),
            Some(0.15),
            Some(0.15),
            Some(0.15),
            0.16,
            Some(1),
            Some(0),
            0,
            0,
        );
        assert!((one_tok.ttft_ms.unwrap() - 150.0).abs() < 1e-6);
        assert_eq!(one_tok.itl_ms, None);
        assert_eq!(one_tok.decode_tps, None);
        assert!(one_tok.e2e_tps.is_some());

        // Missing usage -> e2e_tps, itl_ms, decode_tps all None
        let missing_usage = compute_request_metrics(
            Some(0.1),
            Some(0.5),
            Some(0.1),
            Some(0.5),
            0.55,
            None,
            None,
            0,
            0,
        );
        assert_eq!(missing_usage.itl_ms, None);
        assert_eq!(missing_usage.decode_tps, None);
        assert_eq!(missing_usage.e2e_tps, None);
    }

    #[test]
    fn aggregate_decode_tps_uses_shared_clock_for_staggered_vs_overlapping_streams() {
        // Overlapping: both decode 10 intervals in [0.1, 1.1] -> 20 intervals / 1.0s = 20.0 TPS
        let o1 = compute_request_metrics(
            Some(0.1),
            Some(1.1),
            Some(0.1),
            Some(1.1),
            1.15,
            Some(11),
            Some(50),
            0,
            1,
        );
        let o2 = compute_request_metrics(
            Some(0.1),
            Some(1.1),
            Some(0.1),
            Some(1.1),
            1.15,
            Some(11),
            Some(50),
            1,
            1,
        );
        let overlap = aggregate_concurrency_result(2, &[o1, o2], 1.2);
        assert!((overlap.mean_decode_tps.unwrap() - 10.0).abs() < 1e-6);
        assert!((overlap.aggregate_decode_tps.unwrap() - 20.0).abs() < 1e-6);

        // Staggered: stream 1 decodes [0.1, 1.1], stream 2 decodes [1.1, 2.1] -> 20 intervals / 2.0s = 10.0 TPS
        let st1 = compute_request_metrics(
            Some(0.1),
            Some(1.1),
            Some(0.1),
            Some(1.1),
            1.15,
            Some(11),
            Some(50),
            0,
            1,
        );
        let st2 = compute_request_metrics(
            Some(0.1),
            Some(1.1),
            Some(1.1),
            Some(2.1),
            1.15,
            Some(11),
            Some(50),
            1,
            1,
        );
        let staggered = aggregate_concurrency_result(2, &[st1, st2], 2.2);
        assert!((staggered.mean_decode_tps.unwrap() - 10.0).abs() < 1e-6);
        assert!((staggered.aggregate_decode_tps.unwrap() - 10.0).abs() < 1e-6);
    }

    #[test]
    fn aggregate_concurrency_keeps_mixed_missing_usage_and_empty_as_null() {
        let empty = aggregate_concurrency_result(4, &[], 1.0);
        assert_eq!(empty.requests_ok, 0);
        assert_eq!(empty.requests_failed, 4);
        assert_eq!(empty.total_output_tokens, None);
        assert_eq!(empty.total_cached_prompt_tokens, None);
        assert_eq!(empty.mean_ttft_ms, None);
        assert_eq!(empty.mean_itl_ms, None);
        assert_eq!(empty.mean_decode_tps, None);
        assert_eq!(empty.aggregate_decode_tps, None);
        assert_eq!(empty.per_stream_e2e_tps, None);
        assert_eq!(empty.aggregate_e2e_tps, None);

        // Mixed known + missing usage -> total_output_tokens, total_cached_prompt_tokens, aggregate_e2e_tps MUST be None
        let known = compute_request_metrics(
            Some(0.1),
            Some(0.6),
            Some(0.1),
            Some(0.6),
            0.65,
            Some(11),
            Some(50),
            0,
            1,
        );
        let unknown = compute_request_metrics(
            Some(0.1),
            Some(0.6),
            Some(0.1),
            Some(0.6),
            0.65,
            None,
            None,
            0,
            1,
        );
        let mixed = aggregate_concurrency_result(2, &[known, unknown], 0.7);
        assert_eq!(mixed.total_output_tokens, None);
        assert_eq!(mixed.total_cached_prompt_tokens, None);
        assert_eq!(mixed.aggregate_e2e_tps, None);
        assert_eq!(mixed.aggregate_decode_tps, None);

        let val = serde_json::to_value(&mixed).unwrap();
        assert!(val["total_output_tokens"].is_null());
        assert!(val["total_cached_prompt_tokens"].is_null());
        assert!(val["aggregate_e2e_tps"].is_null());
        assert!(val["aggregate_decode_tps"].is_null());
    }

    #[test]
    fn verify_ruby_gol_json_validates_two_steps_exact() {
        let mut g0 = vec![vec![0u8; 100]; 100];
        let mut s = 0x1234_5678_9ABC_DEF0u64;
        for row in &mut g0 {
            for cell in row.iter_mut() {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                *cell = ((s >> 63) & 1) as u8;
            }
        }
        let g1 = gol_step_100x100(&g0);
        let g2 = gol_step_100x100(&g1);
        let ok_json = json!({ "step0": g0, "step1": g1, "step2": g2 }).to_string();
        let counts = verify_ruby_gol_json(&ok_json).expect("exact 2-step GOL must pass");
        assert!((100..=9900).contains(&counts[0]));

        // Flip 1 cell in step2 -> must fail verification!
        let mut bad_g2 = g2;
        bad_g2[50][50] ^= 1;
        let bad_json = json!({ "step0": g0, "step1": g1, "step2": bad_g2 }).to_string();
        assert!(verify_ruby_gol_json(&bad_json).is_err());

        // Code block extraction works for ```ruby and ```rb
        assert_eq!(
            extract_ruby_block("Here:\n```ruby\nputs 1\n```\n").as_deref(),
            Some("puts 1\n")
        );
    }
}
