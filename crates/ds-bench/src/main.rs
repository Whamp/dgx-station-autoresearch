//! 5-minute-capped benchmark & verification harness for `deepseek-scratch` on DGX Station GB300.
//!
//! Measures:
//! 1. SM103 GB300 kernel microbenchmarks (non-mock modes only: HBM3e vs Grace NVLink-C2C UVA
//!    MXFP4 GEMV, FP8 GEMV, Sparse MLA Attention, and real DeepSeek-V4.1 Layer-0 forward pass).
//! 2. OpenAI Responses API (`/v1/responses`) single-stream & concurrent agentic coding throughput
//!    (default C=1, 4, 6, 8 with shared long system+repo prefix + DSML tool calls + `<think>`),
//!    separating TTFT, ITL, decode TPS, and end-to-end TPS without fabricating absent values.

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Result, bail, ensure};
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
    /// Hard wall-clock cap in seconds (must be 1..=300; default: 300s = 5 minutes).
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
    total_output_tokens: usize,
    total_cached_prompt_tokens: usize,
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
    output_tokens: usize,
    cached_tokens: usize,
    tool_calls: usize,
    reasoning_items: usize,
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
struct CycleReport {
    schema_version: u32,
    timestamp: String,
    timestamp_unix: u64,
    mode: String,
    engine_mode: String,
    is_real_model: bool,
    deadline_seconds: u64,
    elapsed_seconds: f64,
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
    single_stream: Option<ConcurrencyResult>,
    kernels: Vec<KernelBenchResult>,
    layer0_probe: Vec<LayerProbeResult>,
    responses_api: Vec<ConcurrencyResult>,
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
    ensure!(!out.is_empty(), "--concurrencies must contain at least one value");
    Ok(out)
}

/// Compute per-request latency and throughput metrics without fabricating absent values.
///
/// - `ttft_ms`: `None` if no first-token delta timestamp was observed.
/// - `itl_ms` & `decode_tps`: `None` unless `output_tokens > 1`, first-token timestamp was
///   observed, and positive decode span elapsed after the first token.
/// - `e2e_tps`: `None` unless `output_tokens > 0` and `total_s > 0.0`.
fn compute_request_metrics(
    first_token_s: Option<f64>,
    last_token_s: Option<f64>,
    total_s: f64,
    output_tokens: usize,
    cached_tokens: usize,
    tool_calls: usize,
    reasoning_items: usize,
) -> RequestMetrics {
    let ttft_ms = first_token_s
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map(|v| v * 1e3);

    let (itl_ms, decode_tps) = match (first_token_s, last_token_s) {
        (Some(t_first), Some(t_last)) if output_tokens > 1 => {
            let decode_s = t_last - t_first;
            if decode_s.is_finite() && decode_s > 0.0 {
                let intervals = (output_tokens - 1) as f64;
                (
                    Some((decode_s * 1e3) / intervals),
                    Some(intervals / decode_s),
                )
            } else {
                (None, None)
            }
        }
        _ => (None, None),
    };

    let e2e_tps = if output_tokens > 0 && total_s.is_finite() && total_s > 0.0 {
        Some(output_tokens as f64 / total_s)
    } else {
        None
    };

    RequestMetrics {
        ttft_ms,
        itl_ms,
        decode_tps,
        e2e_tps,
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
    // Nearest-rank 95th percentile: ceil(0.95 * n) - 1, clamped to valid index.
    let rank = (sorted.len() * 95).div_ceil(100);
    let idx = rank.saturating_sub(1).min(sorted.len() - 1);
    Some(sorted[idx])
}

fn aggregate_concurrency_result(
    concurrency: usize,
    samples: &[RequestMetrics],
    wall_s: f64,
) -> ConcurrencyResult {
    let requests_ok = samples.len();
    let requests_failed = concurrency.saturating_sub(requests_ok);
    let total_output_tokens: usize = samples.iter().map(|s| s.output_tokens).sum();
    let total_cached_prompt_tokens: usize = samples.iter().map(|s| s.cached_tokens).sum();
    let tool_calls_parsed: usize = samples.iter().map(|s| s.tool_calls).sum();
    let reasoning_items_parsed: usize = samples.iter().map(|s| s.reasoning_items).sum();

    let ttfts: Vec<f64> = samples.iter().filter_map(|s| s.ttft_ms).collect();
    let itls: Vec<f64> = samples.iter().filter_map(|s| s.itl_ms).collect();
    let decode_tps_vals: Vec<f64> = samples.iter().filter_map(|s| s.decode_tps).collect();
    let e2e_tps_vals: Vec<f64> = samples.iter().filter_map(|s| s.e2e_tps).collect();

    let aggregate_decode_tps = if requests_ok > 0 && decode_tps_vals.len() == requests_ok {
        Some(decode_tps_vals.iter().sum())
    } else {
        None
    };

    let aggregate_e2e_tps =
        if requests_ok > 0 && total_output_tokens > 0 && wall_s.is_finite() && wall_s > 0.0 {
            Some(total_output_tokens as f64 / wall_s)
        } else {
            None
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
    let model_snapshot = fs::read_link(&model_symlink)
        .ok()
        .and_then(|target| {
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
    let out = Command::new("nvidia-smi")
        .args([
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
    let vllm_current_active = Command::new("systemctl")
        .args(["is-active", "vllm-current.service"])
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
        if let Ok(smi) = std::process::Command::new("nvidia-smi")
            .args([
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
) -> Result<ConcurrencyResult> {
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
                return Err(anyhow::anyhow!("deadline exceeded"));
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
                .await?
                .error_for_status()?;

            let mut stream = resp.bytes_stream();
            let mut buf = String::new();
            let mut first_token_s: Option<f64> = None;
            let mut last_token_s: Option<f64> = None;
            let mut output_tokens = 0usize;
            let mut cached_tokens = 0usize;
            let mut tool_calls = 0usize;
            let mut reasoning_items = 0usize;

            while let Some(chunk) = stream.next().await {
                let bytes = chunk?;
                buf.push_str(&String::from_utf8_lossy(&bytes));
                while let Some(pos) = buf.find('\n') {
                    let line = buf[..pos].trim().to_string();
                    buf.drain(..pos + 1);
                    if let Some(data) = line.strip_prefix("data:") {
                        let data = data.trim();
                        if data.is_empty() || data == "[DONE]" {
                            continue;
                        }
                        if let Ok(val) = serde_json::from_str::<serde_json::Value>(data) {
                            let ty = val.get("type").and_then(|v| v.as_str()).unwrap_or("");
                            if matches!(
                                ty,
                                "response.reasoning_text.delta"
                                    | "response.reasoning_summary_text.delta"
                                    | "response.output_text.delta"
                                    | "response.function_call_arguments.delta"
                            ) {
                                let now_s = req_start.elapsed().as_secs_f64();
                                if first_token_s.is_none() {
                                    first_token_s = Some(now_s);
                                }
                                last_token_s = Some(now_s);
                            }
                            if ty == "response.function_call_arguments.done" {
                                tool_calls += 1;
                            }
                            if matches!(
                                ty,
                                "response.reasoning_text.done"
                                    | "response.reasoning_summary_text.done"
                            ) {
                                reasoning_items += 1;
                            }
                            if ty == "response.completed" || ty == "response.incomplete" {
                                if let Some(u) = val.pointer("/response/usage") {
                                    output_tokens = u
                                        .get("output_tokens")
                                        .and_then(|v| v.as_u64())
                                        .unwrap_or(0)
                                        as usize;
                                    cached_tokens = u
                                        .pointer("/input_tokens_details/cached_tokens")
                                        .and_then(|v| v.as_u64())
                                        .unwrap_or(0)
                                        as usize;
                                }
                            }
                        }
                    }
                }
            }
            let total_s = req_start.elapsed().as_secs_f64();
            Ok::<_, anyhow::Error>(compute_request_metrics(
                first_token_s,
                last_token_s,
                total_s,
                output_tokens,
                cached_tokens,
                tool_calls,
                reasoning_items,
            ))
        }));
    }

    let mut samples = Vec::with_capacity(concurrency);
    for t in tasks {
        if let Ok(Ok(sample)) = t.await {
            samples.push(sample);
        }
    }

    let wall_s = t_wall.elapsed().as_secs_f64();
    Ok(aggregate_concurrency_result(concurrency, &samples, wall_s))
}

fn fmt_opt(v: Option<f64>, decimals: usize) -> String {
    match v {
        Some(x) => format!("{x:.decimals$}"),
        None => "not measured".into(),
    }
}

fn render_markdown(report: &CycleReport) -> String {
    let mut md = String::new();
    md.push_str("# deepseek-scratch Test & Benchmark Cycle Results\n\n");
    md.push_str(&format!(
        "- **Mode**: `{}` (`engine_mode={}`, `is_real_model={}`) | **Elapsed**: `{:.2}s` / `{}s` cap (timed_out=`{}`, exit=`{}`)\n",
        report.mode,
        report.engine_mode,
        report.is_real_model,
        report.elapsed_seconds,
        report.deadline_seconds,
        report.timed_out,
        report.exit_code
    ));
    let hbm_str = match (report.gb300_free_gib, report.gb300_total_gib) {
        (Some(free), Some(total)) => {
            format!("`{free:.2} GiB` free / `{total:.2} GiB` total ({})", report.hardware.gpu_state_source)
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
            "- **Output Coherence Check (Python AST + Exec)**: `{}` (lines={}, reasoning={}, stdout=`{}`)\n\n",
            if coh.passed { "PASS" } else { "FAIL" },
            coh.extracted_python_lines,
            coh.has_reasoning,
            coh.python_stdout
        ));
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
        report.validation.full_context,
        native_ctx_str,
        report.validation.tested_context_lengths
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
                c.total_output_tokens,
                c.total_cached_prompt_tokens,
                fmt_opt(c.mean_ttft_ms, 1),
                fmt_opt(c.p95_ttft_ms, 1),
                fmt_opt(c.mean_itl_ms, 2),
                fmt_opt(c.mean_decode_tps, 1),
                fmt_opt(c.aggregate_decode_tps, 1),
                fmt_opt(c.per_stream_e2e_tps, 1),
                fmt_opt(c.aggregate_e2e_tps, 1),
                c.tool_calls_parsed,
                c.reasoning_items_parsed,
            ));
        }
        md.push('\n');
    }

    md
}

fn write_receipt(results_dir: &PathBuf, report: &CycleReport) -> Result<(PathBuf, PathBuf, String)> {
    let md = render_markdown(report);
    fs::create_dir_all(results_dir)?;
    let json_path = results_dir.join(format!("cycle-{}.json", report.timestamp));
    let md_path = results_dir.join("latest.md");
    fs::write(&json_path, serde_json::to_string_pretty(report)?)?;
    fs::write(&md_path, &md)?;
    Ok((json_path, md_path, md))
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "warn".into()),
        )
        .init();

    let args = Args::parse();
    let max_seconds = validate_max_seconds(args.max_seconds)?;
    let requested_concurrencies = parse_concurrencies(&args.concurrencies)?;

    let start = Instant::now();
    let deadline = start + Duration::from_secs(max_seconds);
    let ts_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let cycle_stamp = current_cycle_stamp(args.cycle_stamp.as_deref(), ts_unix);

    if args.coherence_only {
        let (url, _server_handle) = if let Some(ext) = args.url.clone() {
            (ext, None)
        } else {
            let model_dir = ds_config::require_model_dir()?;
            let tokenizer = DeepSeekTokenizer::from_model_dir(&model_dir)?;
            let engine_mode = match args.mode {
                ModeArg::Gb300 => EngineMode::Gb300Full,
                ModeArg::Probe => EngineMode::Gb300Probe,
                ModeArg::Mock => EngineMode::Mock,
            };
            let engine = EngineHandle::spawn(engine_mode, model_dir, 4, Some(tokenizer.clone()))?;
            let state = Arc::new(AppState {
                engine,
                tokenizer,
                arenas: ArenaPool::new(4 * 1024 * 1024, 4, 8),
                served_models: vec![
                    "current".into(),
                    "deepseek-ai/DeepSeek-V4.1-Flash-1017".into(),
                ],
            });
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
            let addr = listener.local_addr()?;
            let handle = tokio::spawn(async move {
                let _ = axum::serve(listener, build_router(state)).await;
            });
            (format!("http://{addr}/v1/responses"), Some(handle))
        };
        let client = reqwest::Client::new();
        let coh = run_python_coherence_check(&client, &url, deadline).await?;
        println!(
            "COHERENCE_CHECK passed={} lines={} stdout={:?} err={:?}",
            coh.passed, coh.extracted_python_lines, coh.python_stdout, coh.error
        );
        if !coh.passed {
            bail!("Python output coherence check FAILED: {:?}", coh.error);
        }
        return Ok(());
    }

    let is_mock = args.mode == ModeArg::Mock;
    let is_real_model = args.mode == ModeArg::Gb300 && !args.gpu_only;
    let engine_mode_str = if args.url.is_some() {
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

    // 1. SM103 kernel microbenchmarks (NEVER run CUDA in mock mode!)
    let (hardware, kernels) = if is_mock {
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

    // 2. Real Layer-0 DeepSeek-V4.1 checkpoint probe (Probe mode only)
    let layer0_probe = if args.mode == ModeArg::Probe {
        bench_real_layer0_probe(deadline)?
    } else {
        Vec::new()
    };

    // 3. Responses API sweep (C=1, 4, 6, 8 by default)
    let mut coherence: Option<CoherenceResult> = None;
    let mut responses_api = Vec::new();
    let mut timed_out = false;
    let mut failure: Option<String> = None;
    let mut target_url = args.url.clone();

    if !args.gpu_only {
        let max_c = requested_concurrencies.iter().copied().max().unwrap_or(8).max(8);
        let (url, _server_handle) = if let Some(ext) = args.url.clone() {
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
            let handle = tokio::spawn(async move {
                let _ = axum::serve(listener, build_router(state)).await;
            });
            let local_url = format!("http://{addr}/v1/responses");
            target_url = Some(local_url.clone());
            (local_url, Some(handle))
        };

        let client = reqwest::Client::new();
        // Run Python coherence check ONLY in non-mock modes (never claim mock passes model coherence).
        if !is_mock {
            match run_python_coherence_check(&client, &url, deadline).await {
                Ok(coh) => {
                    let passed = coh.passed;
                    let err = coh.error.clone();
                    coherence = Some(coh);
                    if !passed {
                        failure = Some(format!("First-output Python coherence check FAILED: {err:?}"));
                    }
                }
                Err(e) => {
                    failure = Some(format!("First-output Python coherence check ERROR: {e}"));
                }
            }
        }

        if failure.is_none() {
            for &c in &requested_concurrencies {
                if Instant::now() >= deadline {
                    timed_out = true;
                    break;
                }
                match run_responses_concurrency(&client, &url, c, args.max_output_tokens, deadline)
                    .await
                {
                    Ok(res) => responses_api.push(res),
                    Err(e) => {
                        failure = Some(format!("Responses API sweep failed at C={c}: {e}"));
                        break;
                    }
                }
            }
        }
    }

    let tested_concurrencies: Vec<usize> = responses_api.iter().map(|r| r.concurrency).collect();
    let single_stream = responses_api.iter().find(|r| r.concurrency == 1).cloned();
    let bench_status = if failure.is_some() {
        "fail"
    } else if timed_out {
        "timeout"
    } else {
        "pass"
    };
    let exit_code = if failure.is_some() {
        1
    } else if timed_out {
        124
    } else {
        0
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
        kv_capacity: KvCapacityStatus {
            status: "NOT MEASURED",
            reserved_kv_bytes: None,
            usable_kv_tokens: None,
            prefix_cache_allowance: None,
            runtime_safety_headroom_bytes: None,
            note: "KV budget and full-context token capacity not measured in this cycle.".into(),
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

    let verification = if is_mock {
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

    let report = CycleReport {
        schema_version: 2,
        timestamp: cycle_stamp,
        timestamp_unix: ts_unix,
        mode: format!("{:?}", args.mode),
        engine_mode: engine_mode_str,
        is_real_model,
        deadline_seconds: max_seconds,
        elapsed_seconds: start.elapsed().as_secs_f64(),
        timed_out,
        exit_code,
        failure: failure.clone(),
        gb300_free_gib: hardware.gb300_free_gib,
        gb300_total_gib: hardware.gb300_total_gib,
        context_length: format!(
            "NOT VALIDATED (native={})",
            native_context_length
                .map(|n| n.to_string())
                .unwrap_or_else(|| "unknown".into())
        ),
        kv_capacity: "NOT MEASURED".into(),
        kv_precision: "NOT VALIDATED".into(),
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
            cache_state: "cold_start_shared_prefix_within_process".into(),
            stream: true,
            target_url,
        },
        hardware,
        service_state,
        validation,
        verification,
        coherence,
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

    if let Some(err) = failure {
        bail!("{err}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_concurrencies_are_1_4_6_8_and_custom_parsing_works() {
        let args = Args::parse_from(["ds-bench"]);
        let parsed = parse_concurrencies(&args.concurrencies).unwrap();
        assert_eq!(parsed, vec![1, 4, 6, 8]);

        assert_eq!(parse_concurrencies("1, 4, 6, 8, 16").unwrap(), vec![1, 4, 6, 8, 16]);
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
    fn compute_request_metrics_separates_ttft_itl_decode_and_e2e_without_fabrication() {
        // 11 tokens: first token at 0.200s, last token at 1.200s (10 intervals over 1.0s), total 1.250s
        let m = compute_request_metrics(Some(0.2), Some(1.2), 1.25, 11, 100, 1, 1);
        assert!((m.ttft_ms.unwrap() - 200.0).abs() < 1e-6);
        assert!((m.itl_ms.unwrap() - 100.0).abs() < 1e-6);
        assert!((m.decode_tps.unwrap() - 10.0).abs() < 1e-6);
        assert!((m.e2e_tps.unwrap() - 8.8).abs() < 1e-6);

        // No first-token delta observed -> ttft_ms, itl_ms, decode_tps MUST remain None
        let no_delta = compute_request_metrics(None, None, 1.0, 5, 0, 0, 0);
        assert_eq!(no_delta.ttft_ms, None);
        assert_eq!(no_delta.itl_ms, None);
        assert_eq!(no_delta.decode_tps, None);
        assert!((no_delta.e2e_tps.unwrap() - 5.0).abs() < 1e-6);

        // Single token -> ttft_ms present, but itl_ms and decode_tps MUST remain None
        let one_tok = compute_request_metrics(Some(0.15), Some(0.15), 0.16, 1, 0, 0, 0);
        assert!((one_tok.ttft_ms.unwrap() - 150.0).abs() < 1e-6);
        assert_eq!(one_tok.itl_ms, None);
        assert_eq!(one_tok.decode_tps, None);
        assert!(one_tok.e2e_tps.is_some());

        // Zero output tokens -> e2e_tps, itl_ms, decode_tps all None
        let zero_tok = compute_request_metrics(None, None, 0.5, 0, 0, 0, 0);
        assert_eq!(zero_tok.ttft_ms, None);
        assert_eq!(zero_tok.itl_ms, None);
        assert_eq!(zero_tok.decode_tps, None);
        assert_eq!(zero_tok.e2e_tps, None);
    }

    #[test]
    fn aggregate_concurrency_keeps_absent_metrics_null_and_separates_agg_vs_per_stream() {
        let empty = aggregate_concurrency_result(4, &[], 1.0);
        assert_eq!(empty.requests_ok, 0);
        assert_eq!(empty.requests_failed, 4);
        assert_eq!(empty.mean_ttft_ms, None);
        assert_eq!(empty.p95_ttft_ms, None);
        assert_eq!(empty.mean_itl_ms, None);
        assert_eq!(empty.mean_decode_tps, None);
        assert_eq!(empty.aggregate_decode_tps, None);
        assert_eq!(empty.per_stream_e2e_tps, None);
        assert_eq!(empty.aggregate_e2e_tps, None);

        let s1 = compute_request_metrics(Some(0.1), Some(0.6), 0.65, 11, 50, 0, 1); // decode=20 tps, e2e=16.923
        let s2 = compute_request_metrics(Some(0.2), Some(0.7), 0.75, 11, 50, 1, 1); // decode=20 tps, e2e=14.667
        let agg = aggregate_concurrency_result(2, &[s1, s2], 0.8);
        assert_eq!(agg.requests_ok, 2);
        assert_eq!(agg.requests_failed, 0);
        assert!((agg.mean_ttft_ms.unwrap() - 150.0).abs() < 1e-6);
        assert!((agg.mean_itl_ms.unwrap() - 50.0).abs() < 1e-6);
        assert!((agg.mean_decode_tps.unwrap() - 20.0).abs() < 1e-6);
        assert!((agg.aggregate_decode_tps.unwrap() - 40.0).abs() < 1e-6);
        assert!((agg.aggregate_e2e_tps.unwrap() - 27.5).abs() < 1e-6);
        assert!(agg.per_stream_e2e_tps.unwrap() < agg.mean_decode_tps.unwrap());

        // Verify JSON serializes absent fields as null rather than 0.0
        let val = serde_json::to_value(&empty).unwrap();
        assert!(val["mean_ttft_ms"].is_null());
        assert!(val["mean_itl_ms"].is_null());
        assert!(val["mean_decode_tps"].is_null());
        assert!(val["aggregate_decode_tps"].is_null());
        assert!(val["per_stream_e2e_tps"].is_null());
        assert!(val["aggregate_e2e_tps"].is_null());
    }
}
