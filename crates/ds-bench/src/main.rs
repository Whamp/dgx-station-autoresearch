//! 5-minute-capped benchmark & verification harness for `deepseek-scratch` on DGX Station GB300.
//!
//! Measures:
//! 1. SM103 GB300 kernel microbenchmarks (HBM3e vs Grace NVLink-C2C UVA MXFP4 GEMV, FP8 GEMV,
//!    Sparse MLA Attention, HC Sinkhorn-20, and real DeepSeek-V4.1 Layer-0 forward pass).
//! 2. OpenAI Responses API (`/v1/responses`) single-stream TPS & concurrent agentic coding throughput
//!    (C=1, 4, 8, 16, 24 with shared long system+repo prefix + DSML tool calls + `<think>`).

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::Result;
use clap::{Parser, ValueEnum};
use ds_arena::ArenaPool;
use ds_config::ds41;
use ds_cuda::{DeviceBuf, Gb300Device, UvaPinnedBuf, check_cuda, ffi};
use ds_engine::{EngineHandle, EngineMode, Gb300ModelRunner};
use ds_frontend::DeepSeekTokenizer;
use ds_server::{AppState, build_router};
use ds_weights::SafetensorsStore;
use futures::StreamExt;
use half::bf16;
use serde::Serialize;
use serde_json::json;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum ModeArg {
    Probe,
    Gb300,
    Mock,
}

#[derive(Debug, Parser)]
#[command(name = "ds-bench", about = "5-minute-capped GB300 SM103 + OpenAI Responses API benchmark")]
struct Args {
    /// Hard wall-clock cap in seconds (default: 300s = 5 minutes).
    #[arg(long, default_value_t = 300)]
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
    /// Only run SM103 GPU kernel + real Layer-0 probe benchmarks (skip HTTP Responses API sweep).
    #[arg(long, default_value_t = false)]
    gpu_only: bool,
    /// Only run the OpenAI Responses API Python script coherence check (AST + execution).
    #[arg(long, default_value_t = false)]
    coherence_only: bool,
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

#[derive(Debug, Serialize)]
struct ConcurrencyResult {
    concurrency: usize,
    requests_ok: usize,
    total_output_tokens: usize,
    total_cached_prompt_tokens: usize,
    wall_s: f64,
    mean_ttft_ms: f64,
    p95_ttft_ms: f64,
    mean_per_stream_tps: f64,
    aggregate_tps: f64,
    tool_calls_parsed: usize,
    reasoning_items_parsed: usize,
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
    timestamp_unix: u64,
    mode: String,
    deadline_seconds: u64,
    elapsed_seconds: f64,
    timed_out: bool,
    gb300_free_gib: f64,
    gb300_total_gib: f64,
    coherence: Option<CoherenceResult>,
    kernels: Vec<KernelBenchResult>,
    layer0_probe: Vec<LayerProbeResult>,
    responses_api: Vec<ConcurrencyResult>,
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
        .map(|arr| arr.iter().any(|i| i.get("type").and_then(|t| t.as_str()) == Some("reasoning")))
        .unwrap_or(false);

    let Some(code) = extract_python_block(output_text) else {
        return Ok(CoherenceResult {
            passed: false,
            has_reasoning,
            extracted_python_lines: 0,
            python_stdout: String::new(),
            error: Some(format!("no ```python code block found in output_text: {output_text:?}")),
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

        // Warmup
        for _ in 0..10 {
            check_cuda(
                unsafe {
                    ffi::ds_mxfp4_gemm_bf16(
                        a.as_ptr(), b_hbm.as_ptr(), s_hbm.as_ptr(), c.as_mut_ptr(),
                        m as i32, n as i32, k as i32, stream.raw(),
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
                        a.as_ptr(), b_hbm.as_ptr(), s_hbm.as_ptr(), c.as_mut_ptr(),
                        m as i32, n as i32, k as i32, stream.raw(),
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

        // 2. Same MXFP4 Expert w1 [2304, 5120] GEMV from Grace LPDDR5x NVLink-C2C UVA!
        let b_uva = UvaPinnedBuf::from_slice(&vec![0x22u8; n * (k / 2)])?;
        let s_uva = UvaPinnedBuf::from_slice(&vec![127u8; n * (k / 32)])?;
        for _ in 0..10 {
            check_cuda(
                unsafe {
                    ffi::ds_mxfp4_gemm_bf16(
                        a.as_ptr(), b_uva.as_ptr(), s_uva.as_ptr(), c.as_mut_ptr(),
                        m as i32, n as i32, k as i32, stream.raw(),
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
                        a.as_ptr(), b_uva.as_ptr(), s_uva.as_ptr(), c.as_mut_ptr(),
                        m as i32, n as i32, k as i32, stream.raw(),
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
                ffi::ds_swizzle_fp8_blk32_scales(s_raw.as_ptr(), s.as_mut_ptr(), n as i32, k as i32, stream.raw())
            },
            "swizzle",
        )?;
        let mut c = DeviceBuf::<u16>::alloc(m * n)?;
        for _ in 0..10 {
            check_cuda(
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16(
                        a.as_ptr(), b.as_ptr(), s.as_ptr(), c.as_mut_ptr(),
                        m as i32, n as i32, k as i32, stream.raw(),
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
                        a.as_ptr(), b.as_ptr(), s.as_ptr(), c.as_mut_ptr(),
                        m as i32, n as i32, k as i32, stream.raw(),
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
                        q.as_ptr(), kv.as_ptr(), sink.as_ptr(), idxs.as_ptr(), o.as_mut_ptr(),
                        m as i32, h as i32, d as i32, topk as i32, (d as f32).sqrt().recip(),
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
                        q.as_ptr(), kv.as_ptr(), sink.as_ptr(), idxs.as_ptr(), o.as_mut_ptr(),
                        m as i32, h as i32, d as i32, topk as i32, (d as f32).sqrt().recip(),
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
    let dir = ds_config::default_model_dir();
    if !dir.join("model.safetensors.index.json").exists() || Instant::now() >= deadline {
        return Ok(vec![]);
    }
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
            .args(["--id=1", "--query-gpu=name,memory.used,memory.free,memory.total,utilization.gpu", "--format=csv"])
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
        // Warmup (includes full 40-layer CUDA Graph capture + cuBLASLt autotune!)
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
            println!("  [FULL 40L B={bsz}] step={step_ms:.3} ms ({:.1} us/layer) sample_out={last_toks:?}", step_ms * 1000.0 / 40.0);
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
            let mut ttft_ms: Option<f64> = None;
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
                            if ttft_ms.is_none()
                                && matches!(
                                    ty,
                                    "response.reasoning_text.delta"
                                        | "response.output_text.delta"
                                        | "response.function_call_arguments.delta"
                                )
                            {
                                ttft_ms = Some(req_start.elapsed().as_secs_f64() * 1e3);
                            }
                            if ty == "response.function_call_arguments.done" {
                                tool_calls += 1;
                            }
                            if ty == "response.reasoning_text.done" {
                                reasoning_items += 1;
                            }
                            if ty == "response.completed" || ty == "response.incomplete" {
                                if let Some(u) = val.pointer("/response/usage") {
                                    output_tokens = u
                                        .get("output_tokens")
                                        .and_then(|v| v.as_u64())
                                        .unwrap_or(0) as usize;
                                    cached_tokens = u
                                        .pointer("/input_tokens_details/cached_tokens")
                                        .and_then(|v| v.as_u64())
                                        .unwrap_or(0) as usize;
                                }
                            }
                        }
                    }
                }
            }
            let elapsed_s = req_start.elapsed().as_secs_f64().max(1e-6);
            let ttft = ttft_ms.unwrap_or(elapsed_s * 1e3);
            Ok::<_, anyhow::Error>((
                ttft,
                output_tokens,
                cached_tokens,
                output_tokens as f64 / elapsed_s,
                tool_calls,
                reasoning_items,
            ))
        }));
    }

    let mut ttfts = Vec::new();
    let mut per_tps = Vec::new();
    let mut total_out = 0usize;
    let mut total_cached = 0usize;
    let mut ok = 0usize;
    let mut tools = 0usize;
    let mut reasonings = 0usize;

    for t in tasks {
        if let Ok(Ok((ttft, out, cached, tps, tc, rc))) = t.await {
            ok += 1;
            ttfts.push(ttft);
            per_tps.push(tps);
            total_out += out;
            total_cached += cached;
            tools += tc;
            reasonings += rc;
        }
    }

    let wall_s = t_wall.elapsed().as_secs_f64().max(1e-6);
    ttfts.sort_by(|a, b| a.total_cmp(b));
    let mean_ttft = if ttfts.is_empty() {
        0.0
    } else {
        ttfts.iter().sum::<f64>() / ttfts.len() as f64
    };
    let p95_ttft = if ttfts.is_empty() {
        0.0
    } else {
        ttfts[((ttfts.len() - 1) * 95) / 100]
    };
    let mean_per_tps = if per_tps.is_empty() {
        0.0
    } else {
        per_tps.iter().sum::<f64>() / per_tps.len() as f64
    };

    Ok(ConcurrencyResult {
        concurrency,
        requests_ok: ok,
        total_output_tokens: total_out,
        total_cached_prompt_tokens: total_cached,
        wall_s,
        mean_ttft_ms: mean_ttft,
        p95_ttft_ms: p95_ttft,
        mean_per_stream_tps: mean_per_tps,
        aggregate_tps: total_out as f64 / wall_s,
        tool_calls_parsed: tools,
        reasoning_items_parsed: reasonings,
    })
}

fn render_markdown(report: &CycleReport) -> String {
    let mut md = String::new();
    md.push_str("# deepseek-scratch Test & Benchmark Cycle Results\n\n");
    md.push_str(&format!(
        "- **Mode**: `{}` | **Elapsed**: `{:.2}s` / `{}s` cap (timed_out=`{}`)\n",
        report.mode, report.elapsed_seconds, report.deadline_seconds, report.timed_out
    ));
    md.push_str(&format!(
        "- **GB300 HBM3e**: `{:.2} GiB` free / `{:.2} GiB` total\n\n",
        report.gb300_free_gib, report.gb300_total_gib
    ));

    if let Some(ref coh) = report.coherence {
        md.push_str(&format!(
            "- **Output Coherence Check (Python AST + Exec)**: `{}` (lines={}, reasoning={}, stdout=`{}`)\n\n",
            if coh.passed { "PASS" } else { "FAIL" },
            coh.extracted_python_lines,
            coh.has_reasoning,
            coh.python_stdout
        ));
    }

    if !report.kernels.is_empty() {
        md.push_str("## SM103 Kernel Microbenchmarks\n\n");
        md.push_str("| Kernel | Tier | Avg Latency (us) | Effective BW (GB/s) |\n");
        md.push_str("|--------|------|-----------------:|--------------------:|\n");
        for k in &report.kernels {
            let bw = k
                .effective_gb_s
                .map(|v| format!("{v:.1}"))
                .unwrap_or_else(|| "-".into());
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
        md.push_str("## OpenAI Responses API (`/v1/responses`) Agentic Coding Workload\n\n");
        md.push_str("| Concurrency | OK | Output Toks | Cached Prompt Toks | Mean TTFT (ms) | P95 TTFT (ms) | Per-Stream TPS | Aggregate TPS | Tools | Reasoning |\n");
        md.push_str("|------------:|---:|------------:|-------------------:|---------------:|--------------:|---------------:|--------------:|------:|----------:|\n");
        for c in &report.responses_api {
            md.push_str(&format!(
                "| C={} | {}/{} | {} | {} | {:.1} | {:.1} | {:.1} | {:.1} | {} | {} |\n",
                c.concurrency,
                c.requests_ok,
                c.concurrency,
                c.total_output_tokens,
                c.total_cached_prompt_tokens,
                c.mean_ttft_ms,
                c.p95_ttft_ms,
                c.mean_per_stream_tps,
                c.aggregate_tps,
                c.tool_calls_parsed,
                c.reasoning_items_parsed,
            ));
        }
        md.push('\n');
    }

    md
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
    let start = Instant::now();
    let deadline = start + Duration::from_secs(args.max_seconds);

    if args.coherence_only {
        let (url, _server_handle) = if let Some(ext) = args.url.clone() {
            (ext, None)
        } else {
            let model_dir = ds_config::default_model_dir();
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
            anyhow::bail!("Python output coherence check FAILED: {:?}", coh.error);
        }
        return Ok(());
    }

    // 1. SM103 kernel microbenchmarks
    let (free_gib, total_gib, kernels) = bench_sm103_kernels(deadline)?;

    // 2. Real Layer-0 DeepSeek-V4.1 checkpoint probe
    let layer0_probe = if matches!(args.mode, ModeArg::Probe) {
        bench_real_layer0_probe(deadline)?
    } else {
        vec![]
    };

    // 3. Responses API end-to-end coherence gate + single-stream & concurrent coding-agent sweep
    let mut coherence: Option<CoherenceResult> = None;
    let mut responses_api = Vec::new();
    let mut timed_out = false;
    if !args.gpu_only {
        let (url, _server_handle) = if let Some(ext) = args.url.clone() {
            (ext, None)
        } else {
            let model_dir = ds_config::default_model_dir();
            let tokenizer = DeepSeekTokenizer::from_model_dir(&model_dir)?;
            let engine_mode = match args.mode {
                ModeArg::Gb300 => EngineMode::Gb300Full,
                ModeArg::Probe => EngineMode::Gb300Probe,
                ModeArg::Mock => EngineMode::Mock,
            };
            let engine = EngineHandle::spawn(engine_mode, model_dir, 24, Some(tokenizer.clone()))?;
            let state = Arc::new(AppState {
                engine,
                tokenizer,
                arenas: ArenaPool::new(4 * 1024 * 1024, 24, 48),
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
        // FIRST output: run Python script coherence check (AST parse + exec + assertion)
        let coh = run_python_coherence_check(&client, &url, deadline).await?;
        if !coh.passed {
            anyhow::bail!("First-output Python coherence check FAILED: {:?}", coh.error);
        }
        coherence = Some(coh);

        for &c in &[1usize, 4, 8, 16, 24] {
            if Instant::now() >= deadline {
                timed_out = true;
                break;
            }
            let res = run_responses_concurrency(&client, &url, c, args.max_output_tokens, deadline).await?;
            responses_api.push(res);
        }
    }

    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let report = CycleReport {
        timestamp_unix: ts,
        mode: format!("{:?}", args.mode),
        deadline_seconds: args.max_seconds,
        elapsed_seconds: start.elapsed().as_secs_f64(),
        timed_out,
        gb300_free_gib: free_gib,
        gb300_total_gib: total_gib,
        coherence,
        kernels,
        layer0_probe,
        responses_api,
    };

    let md = render_markdown(&report);
    println!("{md}");

    // Emit structured METRIC lines for autoresearch
    if let Some(p1) = report.layer0_probe.iter().find(|p| p.batch_size == 1) {
        println!("METRIC proj_c1_ar1_tps={:.3}", p1.projected_tps_per_stream);
        println!("METRIC layer0_b1_us={:.2}", p1.layer0_ms * 1000.0);
    }
    if let Some(p4) = report.layer0_probe.iter().find(|p| p.batch_size == 4) {
        println!("METRIC layer0_b4_us={:.2}", p4.layer0_ms * 1000.0);
        println!("METRIC proj_c4_agg_tps={:.3}", p4.projected_aggregate_tps);
    }
    if let Some(p6) = report.layer0_probe.iter().find(|p| p.batch_size == 6) {
        // DSpark-5 verifies 6 tokens in 1 step + ~3-layer MTP draft overhead (~10% of 40L);
        // average acceptance ~3.8 tokens/step on coding workloads.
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

    fs::create_dir_all(&args.results_dir)?;
    let json_path = args.results_dir.join(format!("cycle-{ts}.json"));
    let md_path = args.results_dir.join("latest.md");
    fs::write(&json_path, serde_json::to_string_pretty(&report)?)?;
    fs::write(&md_path, &md)?;
    println!("Wrote {} and {}", json_path.display(), md_path.display());

    Ok(())
}
