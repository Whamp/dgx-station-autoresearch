//! 5-minute-capped benchmark and verification harness for server60.
//!
//! Measures:
//! 1. Ampere SM86 native GGUF GEMV and `PCIe` Gen4 transfers, plus a DeepSeek-V4.1 layer-0 probe.
//! 2. `OpenAI` Responses API (`/v1/responses`) single-stream & concurrent agentic coding throughput
//!    (default C=1, 2, 4 with shared long system+repo prefix + DSML tool calls + `<think>`),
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
use ds_engine::{EngineHandle, EngineMode, RigModelRunner};
use ds_frontend::DeepSeekTokenizer;
use ds_server::{AppState, DEFAULT_MONOIO_WORKERS, spawn_monoio_server};
use ds_weights::GgufWeightStore;
use serde::Serialize;
use serde_json::json;

mod ear;
mod ear_external;
mod nums;
mod rig_bench;

use rig_bench::{KernelBenchResult, bench_sm86_kernels};

const HARD_MAX_CYCLE_SECONDS: u64 = 300;
const DEFAULT_CONCURRENCIES: [usize; 3] = [1, 2, 4];

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum ModeArg {
    Probe,
    Rig,
    Mock,
}

#[derive(Debug, Parser)]
#[command(
    name = "ds-bench",
    about = "5-minute-capped server60 SM86 and OpenAI Responses API benchmark"
)]
struct Args {
    /// Hard wall-clock cap in seconds for ds-bench (must be 1..=300; default: 300s = 5 minutes).
    #[arg(long, default_value_t = HARD_MAX_CYCLE_SECONDS)]
    max_seconds: u64,
    #[arg(long, value_enum, default_value_t = ModeArg::Mock)]
    mode: ModeArg,
    /// Compare teacher-forced logits using native BF16/FP32 and `q8_1` activations.
    #[arg(long, value_enum, num_args = 0..=1, default_missing_value = "prefill")]
    ear10: Option<ear::Scope>,
    /// Evaluate one calibration domain to split long runs (rust, python, math, technical, needle).
    #[arg(long, requires = "ear10")]
    ear10_domain: Option<String>,
    /// Save native BF16/FP32 teacher-forced logits for a later EAR comparison.
    #[arg(long, requires = "ear10", conflicts_with = "ear10_read_native_logits")]
    ear10_write_native_logits: Option<PathBuf>,
    /// Compare this build's native logits against a saved reference.
    #[arg(long, requires = "ear10")]
    ear10_read_native_logits: Option<PathBuf>,
    /// Save or replay a reference router trace alongside native logits.
    #[arg(long, requires = "ear10")]
    ear10_fixed_router: Option<PathBuf>,
    /// Compare with free routing using the 0.97 native kernel quality gate.
    #[arg(long, requires = "ear10_read_native_logits")]
    ear10_free_router: bool,
    /// Score teacher-forced logits against a hosted top-20 log-probability reference.
    #[arg(
        long,
        requires = "ear10",
        conflicts_with_all = ["ear10_domain", "ear10_write_native_logits", "ear10_read_native_logits", "ear10_fixed_router"]
    )]
    ear10_external: Option<PathBuf>,
    /// Optional external Responses API URL (e.g. <http://127.0.0.1:8080/v1/responses>).
    #[arg(long)]
    url: Option<String>,
    #[arg(long, default_value = "results")]
    results_dir: PathBuf,
    #[arg(long, default_value_t = 64)]
    max_output_tokens: usize,
    /// Comma-separated Responses API concurrency levels (default: 1,2,4).
    #[arg(long, default_value = "1,2,4")]
    concurrencies: String,
    /// Only run SM86 GPU kernel and real Layer-0 probe benchmarks (skip HTTP Responses API sweep).
    #[arg(long, default_value_t = false)]
    gpu_only: bool,
    /// Only run the `OpenAI` Responses API Python script coherence check (AST + execution).
    #[arg(long, default_value_t = false)]
    coherence_only: bool,
    /// Optional YYYYMMDD-HHMMSS cycle stamp (normally supplied by `scripts/run_test_cycle.sh`).
    #[arg(long)]
    cycle_stamp: Option<String>,
    /// Optional runner start epoch seconds (supplied by `scripts/run_test_cycle.sh` for whole-cycle elapsed).
    #[arg(long)]
    cycle_start_unix: Option<u64>,
    /// Optional whole-cycle cap seconds (supplied by `scripts/run_test_cycle.sh`; must be 1..=300).
    #[arg(long)]
    cycle_cap_seconds: Option<u64>,
    /// Stage status passed by `scripts/run_test_cycle.sh` (`pass|fail|not_run|timeout`).
    #[arg(long, default_value = "not_run")]
    build_status: String,
    /// Stage status passed by `scripts/run_test_cycle.sh` (`pass|fail|not_run|timeout`).
    #[arg(long, default_value = "not_run")]
    unit_tests_status: String,
    /// Stage status passed by `scripts/run_test_cycle.sh` (`pass|fail|not_run|timeout`).
    #[arg(long, default_value = "not_run")]
    cuda_tests_status: String,
    /// Optional detail string explaining `cuda_tests_status`.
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
struct GpuVram {
    uuid: &'static str,
    free_gib: f64,
    used_gib: f64,
    total_gib: f64,
}

#[derive(Debug, Clone, Serialize)]
struct AggregateVram {
    free: f64,
    used: f64,
    total: f64,
}

#[derive(Debug, Clone, Serialize)]
struct HardwareState {
    gpus: Vec<GpuVram>,
    aggregate_vram_gib: Option<AggregateVram>,
    gpu_state_source: &'static str,
}

#[derive(Debug, Clone, Serialize)]
struct ServiceState {
    project_maya_processes: Option<Vec<String>>,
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
                    if let Some(ot) = u.get("output_tokens").and_then(serde_json::Value::as_u64) {
                        self.output_tokens = Some(nums::len_usize(ot));
                    }
                    if let Some(ct) = u
                        .pointer("/input_tokens_details/cached_tokens")
                        .and_then(serde_json::Value::as_u64)
                    {
                        self.cached_tokens = Some(nums::len_usize(ct));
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
            self.buf.drain(..=pos);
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
        (1..=HARD_MAX_CYCLE_SECONDS).contains(&max_seconds),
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
#[expect(
    clippy::too_many_arguments,
    reason = "one input per measured field of a request; callers pass them positionally"
)]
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
                let intervals = nums::count_f64(ot - 1);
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
        Some(ot) if ot > 0 && total_s.is_finite() && total_s > 0.0 => Some(nums::count_f64(ot) / total_s),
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
        Some(vals.iter().sum::<f64>() / nums::count_f64(vals.len()))
    }
}

fn p95_opt(vals: &[f64]) -> Option<f64> {
    if vals.is_empty() {
        return None;
    }
    let mut sorted = vals.to_vec();
    sorted.sort_by(f64::total_cmp);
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
            Some(nums::count_f64(total_intervals) / common_span_s)
        } else {
            None
        }
    } else {
        None
    };

    let aggregate_e2e_tps = match total_output_tokens {
        Some(tot) if requests_ok > 0 && tot > 0 && wall_s.is_finite() && wall_s > 0.0 => {
            Some(nums::count_f64(tot) / wall_s)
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
    if let Ok(out) = Command::new("date").arg("+%Y%m%d-%H%M%S").output()
        && out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !s.is_empty() {
                return s;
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

/// Query four GPU memory snapshots through NVML, without initializing CUDA.
fn query_rig_4x3090_vram_passive() -> HardwareState {
    let output = Command::new("timeout")
        .args([
            "2",
            "nvidia-smi",
            "--id",
            ds_config::CUDA_VISIBLE_DEVICES_4X3090,
            "--query-gpu=uuid,memory.free,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output();

    match output {
        Ok(out) if out.status.success() => parse_rig_vram(&String::from_utf8_lossy(&out.stdout)),
        _ => HardwareState {
            gpus: Vec::new(),
            aggregate_vram_gib: None,
            gpu_state_source: "not measured",
        },
    }
}

fn parse_rig_vram(output: &str) -> HardwareState {
    let rows: Vec<_> = output
        .lines()
        .filter_map(|line| {
            let mut fields = line.split(',').map(str::trim);
            let id = fields.next()?;
            let uuid = ds_config::RTX3090_UUIDS
                .into_iter()
                .find(|&uuid| uuid == id)?;
            let free = fields.next()?.parse::<u64>().ok()?;
            let used = fields.next()?.parse::<u64>().ok()?;
            let total = fields.next()?.parse::<u64>().ok()?;
            fields.next().is_none().then_some(GpuVram {
                uuid,
                free_gib: nums::u64_f64(free) / 1024.0,
                used_gib: nums::u64_f64(used) / 1024.0,
                total_gib: nums::u64_f64(total) / 1024.0,
            })
        })
        .collect();

    let gpus: Vec<_> = ds_config::RTX3090_UUIDS
        .iter()
        .flat_map(|uuid| rows.iter().filter(move |row| row.uuid == *uuid).cloned())
        .collect();
    let aggregate_vram_gib = gpus
        .iter()
        .map(|gpu| gpu.uuid)
        .eq(ds_config::RTX3090_UUIDS)
        .then(|| AggregateVram {
            free: gpus.iter().map(|gpu| gpu.free_gib).sum(),
            used: gpus.iter().map(|gpu| gpu.used_gib).sum(),
            total: gpus.iter().map(|gpu| gpu.total_gib).sum(),
        });
    let gpu_state_source = if aggregate_vram_gib.is_some() {
        "nvidia-smi (passive)"
    } else {
        "incomplete nvidia-smi output"
    };
    HardwareState {
        gpus,
        aggregate_vram_gib,
        gpu_state_source,
    }
}

fn query_service_state() -> ServiceState {
    let output = Command::new("timeout")
        .args([
            "2",
            "pgrep",
            "-a",
            "-f",
            "maya-ds4|project-maya/build/maya|maya-ik2",
        ])
        .output();

    let project_maya_processes = output.ok().and_then(|out| match out.status.code() {
        Some(1) => Some(Vec::new()),
        Some(0) => {
            let mut names = Vec::new();
            // pgrep matches arguments too. Record only known executables and omit command lines.
            let cmdlines = String::from_utf8_lossy(&out.stdout);
            for executable in cmdlines
                .lines()
                .filter_map(|line| line.split_whitespace().nth(1))
            {
                let name = executable.rsplit('/').next().unwrap_or(executable);
                if matches!(name, "maya-ds4" | "maya-ik2")
                    || executable.ends_with("project-maya/build/maya")
                {
                    names.push(name.to_string());
                }
            }
            names.sort_unstable();
            names.dedup();
            Some(names)
        }
        _ => None,
    });

    ServiceState {
        project_maya_processes,
        live_services_modified: false,
        note: "Read-only observation of Project Maya processes and GPU memory.".into(),
    }
}

fn read_native_context_length() -> Option<usize> {
    let dir = ds_config::require_model_dir().ok()?;
    let cfg = ModelConfig::load_from_dir(&dir).ok()?;
    Some(cfg.text_config.max_position_embeddings)
}

/// Send a coding prompt as the FIRST output over `POST /v1/responses`, extract the Python script,
/// verify it parses cleanly with `ast.parse`, execute it, and assert `fib(10) == 55`!
fn run_python_coherence_check(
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

    let agent = ureq::AgentBuilder::new()
        .timeout(remaining.min(Duration::from_secs(60)))
        .build();
    let resp: serde_json::Value = agent.post(url).send_json(&body)?.into_json()?;

    let output_text = resp
        .get("output_text")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let has_reasoning = resp
        .get("output")
        .and_then(|v| v.as_array())
        .is_some_and(|arr| {
            arr.iter()
                .any(|i| i.get("type").and_then(|t| t.as_str()) == Some("reasoning"))
        });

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
                    let nr = r.cast_signed() + dr;
                    let nc = c.cast_signed() + dc;
                    if (0..100).contains(&nr) && (0..100).contains(&nc) {
                        neighbors += grid[nr.cast_unsigned()][nc.cast_unsigned()];
                    }
                }
            }
            next[r][c] = match (grid[r][c], neighbors) {
                (1, 2 | 3) | (0, 3) => 1,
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
            .map(|row| row.iter().map(|&v| usize::from(v)).sum::<usize>())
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
fn run_ruby_gol_longform_check(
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

    let agent = ureq::AgentBuilder::new()
        .timeout(remaining.min(Duration::from_secs(90)))
        .build();
    let resp: serde_json::Value = agent.post(url).send_json(&body)?.into_json()?;

    let output_text = resp
        .get("output_text")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let output_tokens = resp
        .pointer("/usage/output_tokens")
        .and_then(serde_json::Value::as_u64)
        .map(nums::len_usize);
    let has_reasoning = resp
        .get("output")
        .and_then(|v| v.as_array())
        .is_some_and(|arr| {
            arr.iter()
                .any(|i| i.get("type").and_then(|t| t.as_str()) == Some("reasoning"))
        });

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

fn bench_real_layer0_probe(deadline: Instant) -> Result<Vec<LayerProbeResult>> {
    ensure!(Instant::now() < deadline, "Layer-0 probe deadline exceeded");
    let dir = ds_config::require_model_dir()?;
    let store = GgufWeightStore::open(&dir, 12)?;
    let max_batch = ds_config::hw::DEFAULT_CONCURRENT_SLOTS;
    let mut runner = RigModelRunner::load_single_layer_probe(&store, max_batch)?;
    let mut results = Vec::new();
    for batch_size in DEFAULT_CONCURRENCIES {
        const ITERS: usize = 30;
        ensure!(Instant::now() < deadline, "Layer-0 probe deadline exceeded");
        let token_ids = vec![100; batch_size];
        let positions = vec![0; batch_size];
        for _ in 0..3 {
            runner.forward_step(&token_ids, &positions)?;
        }
        let start = Instant::now();
        for _ in 0..ITERS {
            runner.forward_step(&token_ids, &positions)?;
        }
        let layer0_ms = start.elapsed().as_secs_f64() * 1e3 / nums::count_f64(ITERS);
        let projected_40_layer_ms = layer0_ms * nums::count_f64(ds41::NUM_HIDDEN_LAYERS);
        let projected_tps_per_stream = 1000.0 / projected_40_layer_ms;
        results.push(LayerProbeResult {
            batch_size,
            layer0_ms,
            projected_40_layer_ms,
            projected_tps_per_stream,
            projected_aggregate_tps: projected_tps_per_stream * nums::count_f64(batch_size),
        });
    }
    Ok(results)
}

fn run_responses_concurrency(
    url: &str,
    concurrency: usize,
    max_output_tokens: usize,
    deadline: Instant,
) -> (ConcurrencyResult, Vec<String>) {
    use std::io::{BufRead, BufReader};
    let shared_repo_ctx = "You are an expert Rust + CUDA systems coding agent working on `deepseek-scratch` on server60 (4× RTX 3090).\n\
Repository summary:\n\
- crates/ds-arena: BumpArena implementing Rust 1.100 std::alloc::Allocator\n\
- crates/ds-cuda: SM86 CUDA kernels for native GGUF GEMV, sparse MLA, and PCIe transfers\n\
- crates/ds-engram: Zen 2 Engram lookup with bounded NVMe staging\n\
- crates/ds-engine: Continuous-batching scheduler + prefix-cached paged MLA KV\n\
- crates/ds-server: OpenAI Responses API SSE server\n"
        .repeat(12);

    let t_wall = Instant::now();
    let mut handles = Vec::with_capacity(concurrency);

    for idx in 0..concurrency {
        let url = url.to_string();
        let instructions = shared_repo_ctx.clone();
        handles.push(std::thread::spawn(move || {
            let req_start = Instant::now();
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                bail!("deadline exceeded");
            }

            let use_tools = idx % 2 == 1;
            let mut body = json!({
                "model": "current",
                "instructions": instructions,
                "input": format!("Agent task #{idx}: Optimize the native GGUF GEMV on SM86, measure PCIe transfer costs, and verify arena lifetimes."),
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

            let agent = ureq::AgentBuilder::new()
                .timeout(remaining.min(Duration::from_secs(120)))
                .build();
            let resp = agent
                .post(&url)
                .send_json(&body)
                .map_err(|e| anyhow::anyhow!("{e}"))?;

            let mut tracker = SseStreamTracker::default();
            let mut reader = BufReader::new(resp.into_reader());
            let mut line = String::new();
            loop {
                line.clear();
                let n = reader.read_line(&mut line)?;
                if n == 0 {
                    break;
                }
                let now = Instant::now();
                let chunk_req_s = now.duration_since(req_start).as_secs_f64();
                let chunk_wall_s = now.duration_since(t_wall).as_secs_f64();
                tracker.feed_chunk(&line, chunk_req_s, chunk_wall_s);
            }
            let total_s = req_start.elapsed().as_secs_f64();
            tracker.finish(total_s)
        }));
    }

    let mut samples = Vec::with_capacity(concurrency);
    let mut errors = Vec::new();
    for h in handles {
        match h.join() {
            Ok(Ok(sample)) => samples.push(sample),
            Ok(Err(e)) => errors.push(e.to_string()),
            Err(_) => errors.push("worker thread panicked".into()),
        }
    }

    let wall_s = t_wall.elapsed().as_secs_f64();
    (aggregate_concurrency_result(concurrency, &samples, wall_s), errors)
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

#[expect(
    clippy::too_many_lines,
    reason = "writes the receipt sections in document order"
)]
fn render_markdown(report: &CycleReport) -> String {
    use std::fmt::Write as _;
    let mut md = String::new();
    md.push_str("# server60-autoresearch Test & Benchmark Cycle Results\n\n");
    let _ = writeln!(
        md,
        "- **Mode**: `{}` (`engine_mode={}`, `is_real_model={}`) | **Elapsed**: `{:.2}s` (bench `{:.2}s`) / `{}s` cap (timed_out=`{}`, exit=`{}`)",
        report.mode,
        report.engine_mode,
        report.is_real_model,
        report.elapsed_seconds,
        report.benchmark_elapsed_seconds,
        report.deadline_seconds,
        report.timed_out,
        report.exit_code
    );
    let _ = writeln!(
        md,
        "- **RTX 3090 VRAM** ({})",
        report.hardware.gpu_state_source
    );
    if let Some(aggregate) = &report.hardware.aggregate_vram_gib {
        let _ = writeln!(
            md,
            "  - Aggregate GiB: {:.2} free / {:.2} used / {:.2} total",
            aggregate.free, aggregate.used, aggregate.total
        );
    } else {
        md.push_str("  - Aggregate GiB: unavailable\n");
    }
    for gpu in &report.hardware.gpus {
        let _ = writeln!(
            md,
            "  - {}: {:.2} free / {:.2} used / {:.2} total GiB",
            gpu.uuid, gpu.free_gib, gpu.used_gib, gpu.total_gib
        );
    }
    let dirty_str = match report.revision.git_dirty {
        Some(true) => "true",
        Some(false) => "false",
        None => "unknown",
    };
    let _ = writeln!(
        md,
        "- **Revision**: `{}` (dirty=`{}`, model_snapshot=`{}`)",
        report.revision.git_short_sha.as_deref().unwrap_or("unknown"),
        dirty_str,
        report
            .revision
            .model_snapshot
            .as_deref()
            .unwrap_or("not resolved")
    );
    let _ = writeln!(
        md,
        "- **Stages**: build=`{}`, unit_tests=`{}`, cuda_kernels=`{}`, benchmark=`{}`",
        report.stages.build.status,
        report.stages.unit_tests.status,
        report.stages.cuda_kernels.status,
        report.stages.benchmark.status
    );
    let maya_processes = match report.service_state.project_maya_processes.as_deref() {
        None => "unknown".into(),
        Some([]) => "none observed".into(),
        Some(names) => names.join(", "),
    };
    let _ = writeln!(
        md,
        "- **Project Maya processes**: {maya_processes} (modified=`{}`)",
        report.service_state.live_services_modified
    );
    if let Some(ref note) = report.verification {
        let _ = writeln!(md, "- **Notice**: {}", note.note);
    }
    if let Some(ref fail) = report.failure {
        let _ = writeln!(md, "- **Failure**: `{fail}`");
    }
    md.push('\n');

    if let Some(ref coh) = report.coherence {
        let _ = writeln!(
            md,
            "- **Output Coherence Check (Python AST + Exec)**: `{}` (lines={}, reasoning={}, stdout=`{}`)",
            if coh.passed { "PASS" } else { "FAIL" },
            coh.extracted_python_lines,
            coh.has_reasoning,
            coh.python_stdout
        );
    }
    if let Some(ref gol) = report.longform_ruby_gol {
        let _ = writeln!(
            md,
            "- **Longform Output Check (Ruby 100x100 Game of Life, 2 steps verified)**: `{}` (lines={}, output_tokens={:?}, reasoning={}, alive={:?}, err={:?})",
            if gol.passed { "PASS" } else { "FAIL" },
            gol.extracted_ruby_lines,
            gol.output_tokens,
            gol.has_reasoning,
            gol.alive_counts,
            gol.error
        );
    }
    if report.coherence.is_some() || report.longform_ruby_gol.is_some() {
        md.push('\n');
    }

    md.push_str("## Validation, Precision, Context & KV Capacity\n\n");
    let _ = writeln!(
        md,
        "- **Native Precision**: `{}` — {}",
        report.validation.native_precision, report.validation.native_precision_detail
    );
    let native_ctx_str = report
        .validation
        .native_context_length.map_or_else(|| "unknown".into(), |n| n.to_string());
    let _ = writeln!(
        md,
        "- **Full Context**: `{}` (checkpoint native_context_length=`{}`, tested=`{:?}`)",
        report.validation.full_context, native_ctx_str, report.validation.tested_context_lengths
    );
    let _ = writeln!(
        md,
        "- **Output Quality**: `{}` — {}",
        report.validation.quality, report.validation.quality_detail
    );
    let _ = writeln!(
        md,
        "- **KV Capacity**: `{}` — {}",
        report.validation.kv_capacity.status, report.validation.kv_capacity.note
    );
    let _ = write!(
        md,
        "- **Kernel Profiling**: `{}` — {}\n\n",
        report.validation.kernel_profiling.status, report.validation.kernel_profiling.note
    );

    md.push_str(concat!(
        "## Project Maya baselines and server60 targets\n\n",
        "Numbers below are repository baselines. Checkpoint, context, draft mode, and cache state must match for an A/B result.\n\n",
        "| Workload | Project Maya baseline | server60 target |\n",
        "| --- | --- | --- |\n",
        "| Mix-128G C=1, draft off | ~37.9 tok/s | Higher decode TPS and lower ITL |\n",
        "| Mix-128G C=1, DSpark-5 | ~48.1 tok/s at 131K, ~63.4 tok/s on calibration | Higher decode TPS and lower ITL |\n",
        "| Maya-S C=1 | ~35.4 tok/s draft off, ~42.4 tok/s with DSpark-5 | Higher decode TPS and lower ITL in both modes |\n",
        "| Mix-128G 131K prefill | 1,821 tok/s | Measure prefill and TTFT separately |\n",
        "| Concurrent coding | Four configured slots, matched TPS and latency pending | Scale at C=4 and test up to C=8 |\n",
        "| Context and KV | 512K or 1M tokens per request × four configured slots | Preserve 512K–1M including generation, with exact 16-token prefix sharing |\n\n",
    ));
    if !report.kernels.is_empty() {
        md.push_str("## SM86 GGUF GEMV and PCIe Gen4 Microbenchmarks\n\n");
        md.push_str("| Kernel | Tier | Avg Latency (us) | Effective BW (GB/s) |\n");
        md.push_str("|--------|------|-----------------:|--------------------:|\n");
        for k in &report.kernels {
            let _ = writeln!(
                md,
                "| `{}` | {} | {:.1} | {:.1} |",
                k.name, k.tier, k.avg_us, k.effective_gb_s
            );
        }
        md.push('\n');
    }

    if !report.layer0_probe.is_empty() {
        md.push_str("## Real DeepSeek-V4.1-Flash-1017 Layer-0 GPU Probe (40-Layer Projection)\n\n");
        md.push_str("| Batch | Layer-0 (ms) | Projected 40L (ms) | Proj TPS/stream | Proj Agg TPS |\n");
        md.push_str("|------:|-------------:|-------------------:|----------------:|-------------:|\n");
        for p in &report.layer0_probe {
            let _ = writeln!(
                md,
                "| {} | {:.3} | {:.2} | {:.1} | {:.1} |",
                p.batch_size,
                p.layer0_ms,
                p.projected_40_layer_ms,
                p.projected_tps_per_stream,
                p.projected_aggregate_tps
            );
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
            let _ = writeln!(
                md,
                "| C={} | {}/{} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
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
            );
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

#[expect(
    clippy::print_stderr,
    reason = "the error line is part of the benchmark's output contract"
)]
fn main() -> std::process::ExitCode {
    match run_main() {
        Ok(code) => std::process::ExitCode::from(code),
        Err(err) => {
            eprintln!("ERROR: {err:?}");
            std::process::ExitCode::from(1)
        }
    }
}

#[expect(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "COHERENCE_CHECK, METRIC and receipt lines are parsed by the cycle scripts"
)]
#[expect(
    clippy::too_many_lines,
    reason = "the cycle runs its stages in order and records each outcome in one report"
)]
fn run_main() -> Result<u8> {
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
        .map_or(0, |d| d.as_secs());
    let cycle_stamp = current_cycle_stamp(args.cycle_stamp.as_deref(), ts_unix);

    let is_mock = args.mode == ModeArg::Mock;
    let is_external = args.url.is_some();
    // Never promote an unverified external --url to real-model evidence solely from local flags.
    let is_real_model =
        args.mode == ModeArg::Rig && !args.gpu_only && !args.coherence_only && !is_external;
    let engine_mode_str = if is_external {
        "external".to_string()
    } else {
        match args.mode {
            ModeArg::Mock => "mock".to_string(),
            ModeArg::Probe => "probe".to_string(),
            ModeArg::Rig => "rig".to_string(),
        }
    };

    let revision = collect_revision_info();
    let service_state = query_service_state();
    let native_context_length = read_native_context_length();

    let hardware = query_rig_4x3090_vram_passive();
    if let Some(scope) = args.ear10 {
        ensure!(
            args.ear10_fixed_router.is_none()
                || args.ear10_write_native_logits.is_some()
                || args.ear10_read_native_logits.is_some(),
            "--ear10-fixed-router requires reading or writing native logits"
        );
        ensure!(
            args.mode == ModeArg::Rig && !is_external && !args.gpu_only && !args.coherence_only,
            "--ear10 requires local --mode rig"
        );
        ensure!(
            std::env::var("DS_DRAFTER").as_deref() == Ok("none"),
            "--ear10 requires DS_DRAFTER=none"
        );
        ensure!(
            service_state.project_maya_processes.as_deref() == Some(&[])
                && hardware.gpus.len() == 4,
            "EAR requires the operator-approved four-GPU window with Project Maya idle"
        );
        if let Some(reference) = args.ear10_external.as_deref() {
            return ear_external::run(scope, reference, &args.results_dir, &cycle_stamp, deadline);
        }
        return ear::run(
            scope,
            args.ear10_domain.as_deref(),
            args.ear10_write_native_logits
                .as_deref()
                .map(ear::NativeLogits::Write)
                .or_else(|| {
                    args.ear10_read_native_logits
                        .as_deref()
                        .map(ear::NativeLogits::Read)
                }),
            args.ear10_fixed_router.as_deref().map_or(
                if args.ear10_free_router {
                    ear::NativeRouter::Free
                } else {
                    ear::NativeRouter::Legacy
                },
                |path| {
                    if args.ear10_free_router {
                        ear::NativeRouter::Both(path)
                    } else {
                        ear::NativeRouter::Fixed(path)
                    }
                },
            ),
            &args.results_dir,
            &cycle_stamp,
            deadline,
        );
    }
    let run_gpu_benchmarks = !is_mock && !is_external && !args.coherence_only;
    let kernels = if run_gpu_benchmarks {
        const REQUIRED_FREE_MIB: usize = ds_config::hw::VRAM_SAFETY_RESERVE_MIB + 64;
        ensure!(
            service_state.project_maya_processes.as_deref() == Some(&[]),
            "SM86 benchmarks require an operator-approved GPU window with Project Maya idle"
        );
        ensure!(
            hardware.aggregate_vram_gib.is_some()
                && hardware
                    .gpus
                    .iter()
                    .all(|gpu| gpu.free_gib * 1024.0 >= nums::count_f64(REQUIRED_FREE_MIB)),
            "SM86 benchmarks require at least {REQUIRED_FREE_MIB} MiB free per RTX 3090"
        );
        bench_sm86_kernels(deadline)?
    } else {
        Vec::new()
    };

    let layer0_probe = if run_gpu_benchmarks && args.mode == ModeArg::Probe {
        bench_real_layer0_probe(deadline)?
    } else {
        Vec::new()
    };

    // 3. Responses API sweep (C=1, 2, 4 by default; or coherence-only)
    let mut coherence: Option<CoherenceResult> = None;
    let mut longform_ruby_gol: Option<LongformRubyGolResult> = None;
    let mut responses_api = Vec::new();
    let mut timed_out = false;
    let mut failure: Option<String> = None;
    let mut target_url = args.url.as_deref().map(sanitize_url_for_receipt);

    if !args.gpu_only {
        let max_c = if args.coherence_only {
            ds_config::hw::DEFAULT_CONCURRENT_SLOTS
        } else {
            requested_concurrencies
                .iter()
                .copied()
                .max()
                .unwrap_or(ds_config::hw::DEFAULT_CONCURRENT_SLOTS)
        };
        let (url, server_shutdown) = if let Some(ext) = args.url.clone() {
            (ext, None)
        } else {
            let model_dir = ds_config::require_model_dir()?;
            let tokenizer = DeepSeekTokenizer::from_model_dir(&model_dir)?;
            let engine_mode = match args.mode {
                ModeArg::Rig => EngineMode::RigFull,
                ModeArg::Probe => EngineMode::RigProbe,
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
                thinking_budget: None,
            });
            let addr: std::net::SocketAddr = "127.0.0.1:0".parse()?;
            let srv = spawn_monoio_server(addr, &state, DEFAULT_MONOIO_WORKERS)?;
            let local_url = format!("http://{}/v1/responses", srv.local_addr());
            target_url = Some(sanitize_url_for_receipt(&local_url));
            (local_url, Some(srv))
        };

        // Run Python coherence check in non-mock modes, or when explicitly requested via --coherence-only.
        if !is_mock || is_external || args.coherence_only {
            match run_python_coherence_check(&url, deadline) {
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
            match run_ruby_gol_longform_check(&url, deadline) {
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
                let (res, errs) =
                    run_responses_concurrency(&url, c, args.max_output_tokens, deadline);
                let expired_during_row = Instant::now() >= deadline;
                if res.requests_failed > 0 {
                    let sample_err = errs
                        .first()
                        .map_or_default(|s| format!(" ({s})"));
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
            if !row_failures.is_empty() {
                failure = Some(format!(
                    "Responses API sweep incomplete/failed: {}",
                    row_failures.join("; ")
                ));
            }
        }
        if let Some(srv) = server_shutdown {
            srv.shutdown_and_join();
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
    } else { i32::from(failure.is_some()) };

    let bench_elapsed = start.elapsed().as_secs_f64();
    let now_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(ts_unix, |d| d.as_secs());
    let whole_cycle_elapsed = match args.cycle_start_unix {
        Some(s) if now_unix >= s => nums::u64_f64(now_unix - s),
        _ => bench_elapsed,
    };

    let validation = ValidationStatus {
        native_precision: "NOT VALIDATED",
        native_precision_detail: if is_mock && !is_external {
            "Mock mode: no real model weights or kernels executed.".into()
        } else {
            "Numerical parity against reference model not validated in this cycle.".into()
        },
        full_context: "NOT VALIDATED",
        native_context_length,
        tested_context_lengths: Vec::new(),
        quality: "NOT VALIDATED",
        quality_detail: if is_mock && !is_external {
            "Mock mode: scripted responses only; not real-model output quality.".into()
        } else {
            "Short smoke/coherence check does not validate full output quality, long-context retrieval, or multi-turn tool use.".into()
        },
        kv_capacity: KvCapacityStatus {
            status: "NOT MEASURED",
            reserved_kv_bytes: None,
            usable_kv_tokens: None,
            prefix_cache_allowance: None,
            runtime_safety_headroom_bytes: None,
            note: format!(
                "Target {}–{} tokens per request including generation, with up to {} configured slots. Actual KV reservation, capacity, and prefix allowance were not measured.",
                ds_config::hw::DEFAULT_CONTEXT_TOKENS,
                ds_config::hw::MAX_CONTEXT_TOKENS,
                ds_config::hw::MAX_CONCURRENT_SLOTS
            ),
        },
        kernel_profiling: KernelProfilingStatus {
            status: "NOT MEASURED",
            fusion_coverage: None,
            registers: None,
            spills_local_mem: None,
            shared_mem_bytes: None,
            dominant_stalls: None,
            note: "SM86 compiler register/spill reports and hardware stall counters not collected in this cycle.".into(),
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
        schema_version: 3,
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
        context_length: if is_real_model {
            format!(
                "{} configured limit (native={}, full context NOT VALIDATED)",
                ds_engine::RIG_ACTUAL_MAX_CONTEXT_TOKENS,
                native_context_length.map_or_else(|| "unknown".into(), |n| n.to_string())
            )
        } else {
            format!(
                "NOT VALIDATED (native={})",
                native_context_length.map_or_else(|| "unknown".into(), |n| n.to_string())
            )
        },
        kv_capacity: "NOT MEASURED".into(),
        kv_precision: ds_engine::model::KvFormat::from_env().map_or_else(
            |error| format!("invalid KV format: {error}"),
            |format| format!("{} (NOT VALIDATED by this cycle)", format.name()),
        ),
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
    for probe in &report.layer0_probe {
        println!(
            "METRIC layer0_b{}_us={:.2}",
            probe.batch_size,
            probe.layer0_ms * 1000.0
        );
    }
    for kernel in &report.kernels {
        println!("METRIC {}_us={:.2}", kernel.name, kernel.avg_us);
        println!("METRIC {}_gbs={:.2}", kernel.name, kernel.effective_gb_s);
    }

    println!("Wrote {} and {}", json_path.display(), md_path.display());

    if exit_code != 0 {
        if let Some(err) = failure {
            eprintln!("ERROR: {err}");
        }
        return Ok(u8::try_from(exit_code).unwrap_or(u8::MAX));
    }
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_concurrencies_are_1_2_4_and_custom_parsing_works() {
        let args = Args::parse_from(["ds-bench"]);
        assert_eq!(args.mode, ModeArg::Mock);
        let parsed = parse_concurrencies(&args.concurrencies).unwrap();
        assert_eq!(parsed, vec![1, 2, 4]);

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
    fn passive_vram_aggregates_only_a_complete_set_in_fixed_gpu_order() {
        let ids = ds_config::RTX3090_UUIDS;
        let rows = format!(
            "{}, 1024, 23552, 24576\n{}, 4096, 20480, 24576\n{}, 2048, 22528, 24576\n{}, 8192, 16384, 24576",
            ids[2], ids[0], ids[3], ids[1]
        );
        let hardware = parse_rig_vram(&rows);
        let free_gib: Vec<_> = hardware.gpus.iter().map(|gpu| gpu.free_gib).collect();
        assert_eq!(free_gib, [4.0, 8.0, 1.0, 2.0]);
        let aggregate = hardware.aggregate_vram_gib.unwrap();
        assert_eq!(
            (aggregate.free, aggregate.used, aggregate.total),
            (15.0, 81.0, 96.0)
        );

        let (_, missing_first) = rows.split_once('\n').unwrap();
        assert!(parse_rig_vram(missing_first).aggregate_vram_gib.is_none());
        let duplicate = format!("{rows}\n{}, 1024, 23552, 24576", ids[2]);
        assert!(parse_rig_vram(&duplicate).aggregate_vram_gib.is_none());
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
                s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                *cell = u8::from(s >> 63 == 1);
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
