//! `ds` — DeepSeek-V4.1-Flash-1017 CLI for NVIDIA DGX Station GB300.
//!
//! Subcommands:
//! - `ds serve`               Start the OpenAI Responses API HTTP/SSE server (default port 8002, `-p/--port`)
//! - `ds exec -- <cmd...>`    Run a command with `PORT` and `OPENAI_*` pointing at :8002 or a private `--local`/`--self` server
//! - `ds pi [-- <pi-args>]`   Launch Pi via the same session bridge (reuses :8002 or `--local`/`--self`)
//! - `ds query "text"`        Stream a query; reuse localhost:8002 or load in-process (`--local`/`--self` to force)
//! - `ds chat ["first"]`      Interactive chat; reuse localhost:8002 or load once in-process (`--local`/`--self` to force)

mod cache;
mod ui;

use std::io::{self, BufRead, Write};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use cache::{CacheTracker, CacheUsage};
use clap::{Parser, Subcommand, ValueEnum};
use ds_arena::{ArenaPool, BumpArena};
use ds_engine::{
    EngineHandle, EngineMetrics, EngineMode, GenerationRequest, RequestStats, StreamEvent,
};
use ds_frontend::{
    DeepSeekTokenizer, DeepSeekV41OutputParser, ParsedEvent, ResponseInputItem,
    ResponseMessageContent, ResponsesInput, ResponsesReasoning, ResponsesRequest,
    format_deepseek_v41_prompt,
};
use ds_server::{AppState, build_router};
use futures::StreamExt;
use ratatui::style::Color;
use serde_json::{Value, json};
use ui::{
    ServeStatsPanel, StartupSequence, StreamPrinter, print_chat_prompt, print_inline_banner,
};

const DEFAULT_PORT: u16 = 8002;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum EngineArg {
    Gb300,
    Probe,
    Mock,
}

impl From<EngineArg> for EngineMode {
    fn from(a: EngineArg) -> Self {
        match a {
            EngineArg::Gb300 => EngineMode::Gb300Full,
            EngineArg::Probe => EngineMode::Gb300Probe,
            EngineArg::Mock => EngineMode::Mock,
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "ds",
    about = "DeepSeek-V4.1-Flash-1017 inference CLI (NVIDIA DGX Station GB300 SM103)",
    version
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Start the OpenAI Responses API HTTP/SSE protocol server.
    Serve {
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(short = 'p', long, default_value_t = DEFAULT_PORT)]
        port: u16,
        #[arg(long, value_enum, default_value_t = EngineArg::Gb300)]
        engine: EngineArg,
        #[arg(long, default_value_t = 16)]
        max_num_seqs: usize,
        /// Reload an already-running `ds serve` on this port (or start fresh if none is running).
        #[arg(long, default_value_t = false)]
        reload: bool,
        /// Toggle live SIGUSR1 trace capture (`requests.jsonl` + `steps.jsonl` + `summary.md`) on a running `ds serve`.
        #[arg(long, default_value_t = false)]
        trace: bool,
    },

    /// Run any command with `PORT` and `OPENAI_*` envs pointing at :8002 (or a private `--local`/`--self` server).
    Exec {
        /// Host of an existing server to reuse.
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// Port of an existing server to reuse (0 = always load in-process on an ephemeral port).
        #[arg(short = 'p', long, default_value_t = DEFAULT_PORT)]
        port: u16,
        /// Always boot a private session-only server instead of reusing an existing server.
        #[arg(long, alias = "self", alias = "new-server", default_value_t = false)]
        local: bool,
        #[arg(long, value_enum, default_value_t = EngineArg::Gb300)]
        engine: EngineArg,
        #[arg(long, default_value_t = 16)]
        max_num_seqs: usize,
        /// Default `OPENAI_MODEL` advertised to the child process.
        #[arg(long, default_value = "current")]
        model: String,
        /// Command and arguments to execute (use `--` before command flags if needed).
        #[arg(required = true, trailing_var_arg = true, allow_hyphen_values = true)]
        command: Vec<String>,
    },

    /// Launch Pi using localhost:8002 if available, or an in-process engine (--local/--self to force).
    Pi {
        /// Host of an existing server to reuse.
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// Port of an existing server to reuse (0 = always load in-process).
        #[arg(short = 'p', long, default_value_t = DEFAULT_PORT)]
        port: u16,
        /// Always load the model in-process, even if a server is running.
        #[arg(long, alias = "self", alias = "new-server", default_value_t = false)]
        local: bool,
        #[arg(long, value_enum, default_value_t = EngineArg::Gb300)]
        engine: EngineArg,
        #[arg(long, default_value_t = 16)]
        max_num_seqs: usize,
        /// Model ID served by `/v1/models` to select in `pi`.
        #[arg(long, default_value = "current")]
        model: String,
        /// Path or binary name of the `pi` CLI.
        #[arg(long, env = "DS_PI_BIN", default_value = "pi")]
        pi_bin: String,
        /// Extra arguments passed directly through to `pi` (use `--` before flags like `-p`).
        #[arg(last = true)]
        pi_args: Vec<String>,
    },

    /// Stream a query using localhost:8002 if available, or load in-process (--local/--self to force).
    Query {
        /// Prompt text (multiple words allowed without extra quoting).
        #[arg(required = true)]
        text: Vec<String>,
        #[arg(short = 'p', long, default_value_t = DEFAULT_PORT)]
        port: u16,
        /// Explicit server base URL (e.g. http://127.0.0.1:8001).
        #[arg(long)]
        url: Option<String>,
        /// Force running the engine locally in-process instead of connecting to a server.
        #[arg(long, alias = "self", default_value_t = false, conflicts_with = "url")]
        local: bool,
        #[arg(long, value_enum, default_value_t = EngineArg::Gb300)]
        engine: EngineArg,
        /// Max output tokens (default: all remaining context; the KV window is the only limit).
        #[arg(short = 'm', long)]
        max_tokens: Option<usize>,
        #[arg(short = 't', long, default_value_t = 0.0)]
        temperature: f32,
        /// Disable `<think>` reasoning mode in prompt template.
        #[arg(long, default_value_t = false)]
        no_think: bool,
        /// Hide `<think>` output while still allowing reasoning.
        #[arg(long, default_value_t = false)]
        hide_think: bool,
        #[arg(long)]
        system: Option<String>,
    },

    /// Chat using localhost:8002 if available, or load once in-process (--local/--self to force).
    Chat {
        /// Optional initial message to send immediately.
        first_query: Vec<String>,
        #[arg(short = 'p', long, default_value_t = DEFAULT_PORT)]
        port: u16,
        /// Explicit server base URL (e.g. http://127.0.0.1:8001).
        #[arg(long)]
        url: Option<String>,
        /// Force running the engine locally in-process instead of connecting to a server.
        #[arg(long, alias = "self", default_value_t = false, conflicts_with = "url")]
        local: bool,
        #[arg(long, value_enum, default_value_t = EngineArg::Gb300)]
        engine: EngineArg,
        /// Max output tokens (default: all remaining context; the KV window is the only limit).
        #[arg(short = 'm', long)]
        max_tokens: Option<usize>,
        #[arg(short = 't', long, default_value_t = 0.2)]
        temperature: f32,
        #[arg(long, default_value_t = false)]
        no_think: bool,
        #[arg(long, default_value_t = false)]
        hide_think: bool,
        #[arg(long)]
        system: Option<String>,
    },
}

enum Backend {
    Remote {
        base_url: String,
        client: reqwest::Client,
    },
    Local {
        engine: EngineHandle,
        tokenizer: DeepSeekTokenizer,
        arena: BumpArena,
    },
}

#[derive(Debug, Clone)]
struct ChatTurn {
    role: &'static str,
    text: String,
}

struct TurnResult {
    answer: String,
    cache: Option<CacheUsage>,
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Command::Serve {
            host,
            port,
            engine,
            max_num_seqs,
            reload,
            trace,
        } => {
            // Keep logs quiet during the startup UI unless RUST_LOG is explicitly set
            if std::env::var("RUST_LOG").is_ok() {
                tracing_subscriber::fmt()
                    .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
                    .init();
            }
            cmd_serve(host, port, engine, max_num_seqs, reload, trace).await
        }
        Command::Exec {
            host,
            port,
            local,
            engine,
            max_num_seqs,
            model,
            command,
        } => {
            if std::env::var("RUST_LOG").is_ok() {
                tracing_subscriber::fmt()
                    .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
                    .init();
            }
            cmd_exec(
                host,
                port,
                local,
                engine.into(),
                max_num_seqs,
                model,
                command,
            )
            .await
        }
        Command::Pi {
            host,
            port,
            local,
            engine,
            max_num_seqs,
            model,
            pi_bin,
            pi_args,
        } => {
            if std::env::var("RUST_LOG").is_ok() {
                tracing_subscriber::fmt()
                    .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
                    .init();
            }
            cmd_pi(
                host,
                port,
                local,
                engine.into(),
                max_num_seqs,
                model,
                pi_bin,
                pi_args,
            )
            .await
        }
        Command::Query {
            text,
            port,
            url,
            local,
            engine,
            max_tokens,
            temperature,
            no_think,
            hide_think,
            system,
        } => {
            let prompt = text.join(" ");
            let mut backend = connect_or_boot(url, port, local, engine.into()).await?;
            let turns = vec![ChatTurn {
                role: "user",
                text: prompt,
            }];
            let _ = run_turn(
                &mut backend,
                &turns,
                system.as_deref(),
                max_tokens,
                temperature,
                !no_think,
                !hide_think && !no_think,
            )
            .await?;
            Ok(())
        }
        Command::Chat {
            first_query,
            port,
            url,
            local,
            engine,
            max_tokens,
            temperature,
            no_think,
            hide_think,
            system,
        } => {
            let mut backend = connect_or_boot(url, port, local, engine.into()).await?;
            let target = match &backend {
                Backend::Remote { base_url, .. } => format!("remote · {base_url}"),
                Backend::Local { engine, .. } => format!("in-process · {:?}", engine.mode()),
            };
            let mut thinking = !no_think;
            let mut show_think = !hide_think && !no_think;

            print_inline_banner(
                "DeepSeek-V4.1-Flash Chat",
                vec![
                    ("Backend".into(), target),
                    (
                        "Controls".into(),
                        "/think (toggle)  /clear (history)  /cache (stats)  /quit or Ctrl-D".into(),
                    ),
                ],
                Color::Cyan,
            );

            let mut cache_tracker = CacheTracker::default();
            let mut history: Vec<ChatTurn> = Vec::new();
            if !first_query.is_empty() {
                let first = first_query.join(" ");
                history.push(ChatTurn {
                    role: "user",
                    text: first,
                });
                let reply = run_turn(
                    &mut backend,
                    &history,
                    system.as_deref(),
                    max_tokens,
                    temperature,
                    thinking,
                    show_think,
                )
                .await?;
                cache_tracker.record(reply.cache);
                if !reply.answer.is_empty() {
                    history.push(ChatTurn {
                        role: "assistant",
                        text: reply.answer,
                    });
                }
            }

            let stdin = io::stdin();
            let mut lines = stdin.lock().lines();
            loop {
                print_chat_prompt();
                let Some(line_res) = lines.next() else {
                    println!();
                    break;
                };
                let line = line_res?;
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                match trimmed {
                    "/quit" | "/exit" | ":q" => break,
                    "/clear" | "/reset" => {
                        history.clear();
                        eprintln!("  ↺ conversation cleared");
                        continue;
                    }
                    "/cache" => {
                        eprintln!("  {}", cache_tracker.summary());
                        continue;
                    }
                    "/think" => {
                        thinking = !thinking;
                        show_think = thinking && !hide_think;
                        eprintln!("  ◆ thinking mode: {}", if thinking { "on" } else { "off" });
                        continue;
                    }
                    _ => {}
                }

                history.push(ChatTurn {
                    role: "user",
                    text: trimmed.to_string(),
                });
                match run_turn(
                    &mut backend,
                    &history,
                    system.as_deref(),
                    max_tokens,
                    temperature,
                    thinking,
                    show_think,
                )
                .await
                {
                    Ok(reply) => {
                        cache_tracker.record(reply.cache);
                        if !reply.answer.is_empty() {
                            history.push(ChatTurn {
                                role: "assistant",
                                text: reply.answer,
                            });
                        }
                    }
                    Err(e) => {
                        history.pop();
                        eprintln!("\n✗ error: {e}");
                    }
                }
            }
            eprintln!("  {}", cache_tracker.summary());
            Ok(())
        }
    }
}

async fn boot_local_server(
    title: &str,
    host: &str,
    port: u16,
    mode: EngineMode,
    max_num_seqs: usize,
) -> Result<(
    tokio::net::TcpListener,
    axum::Router,
    SocketAddr,
    f64,
    tokio::sync::broadcast::Receiver<RequestStats>,
    Arc<EngineMetrics>,
)> {
    let model_dir = ds_config::require_model_dir()?;
    // Bind the listening socket BEFORE loading 475 GiB of model weights so port conflicts
    // (e.g., Address already in use) fail in <1ms instead of after 30+ seconds.
    let addr: SocketAddr = format!("{host}:{port}").parse()?;
    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .with_context(|| format!("failed to bind {addr}"))?;
    let bound_addr = listener.local_addr()?;

    let startup = StartupSequence::start(
        title,
        format!("DGX Station GB300 SM103 · mode={mode:?} · port={}", bound_addr.port()),
    );

    startup.phase("Loading DeepSeek-V4.1 tokenizer (129,280 vocab)");
    let tokenizer = match DeepSeekTokenizer::from_model_dir(&model_dir) {
        Ok(t) => t,
        Err(e) => {
            startup.fail(&e.to_string());
            return Err(e);
        }
    };

    let engine = match EngineHandle::spawn_with_progress(
        mode,
        model_dir.clone(),
        max_num_seqs,
        Some(tokenizer.clone()),
        |phase| startup.phase(phase),
    ) {
        Ok(e) => e,
        Err(e) => {
            startup.fail(&e.to_string());
            return Err(e);
        }
    };
    let stats_rx = engine.subscribe_stats();
    let metrics = engine.metrics();

    startup.phase(format!(
        "Starting OpenAI API router on http://{bound_addr}"
    ));
    let arenas = ArenaPool::new(4 * 1024 * 1024, max_num_seqs.min(32), 64);
    let state = Arc::new(AppState {
        engine,
        tokenizer,
        arenas,
        served_models: vec![
            "current".to_string(),
            "deepseek-ai/DeepSeek-V4.1-Flash-1017".to_string(),
        ],
    });
    let app = build_router(state);

    let total_s = startup.finish(Some(&format!("Ready on http://{bound_addr}/v1")));
    Ok((listener, app, bound_addr, total_s, stats_rx, metrics))
}

#[derive(Debug, Clone)]
struct RunningServeInfo {
    pid: u32,
    reload_sighup: bool,
    started_ns: u128,
}

fn serve_pid_file(port: u16) -> PathBuf {
    std::env::temp_dir().join(format!("ds-serve-{port}.pid"))
}

struct PidFileGuard {
    path: PathBuf,
    pid: u32,
    started_ns: u128,
}

impl PidFileGuard {
    fn write(host: &str, port: u16) -> Self {
        let path = serve_pid_file(port);
        let pid = std::process::id();
        let started_ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let body = json!({
            "pid": pid,
            "port": port,
            "host": host,
            "reload_sighup": true,
            "started_ns": started_ns.to_string(),
        });
        let _ = std::fs::write(&path, body.to_string());
        Self {
            path,
            pid,
            started_ns,
        }
    }
}

impl Drop for PidFileGuard {
    fn drop(&mut self) {
        if let Ok(raw) = std::fs::read_to_string(&self.path) {
            if let Ok(v) = serde_json::from_str::<Value>(&raw) {
                let same_pid = v.get("pid").and_then(Value::as_u64) == Some(self.pid as u64);
                let same_ts = v
                    .get("started_ns")
                    .and_then(Value::as_str)
                    .and_then(|s| s.parse::<u128>().ok())
                    == Some(self.started_ns);
                if same_pid && same_ts {
                    let _ = std::fs::remove_file(&self.path);
                }
            }
        }
    }
}

fn read_pid_file_info(port: u16) -> Option<RunningServeInfo> {
    let raw = std::fs::read_to_string(serve_pid_file(port)).ok()?;
    let v: Value = serde_json::from_str(&raw).ok()?;
    let pid = v.get("pid")?.as_u64()? as u32;
    if pid == std::process::id() || !is_live_ds_serve_pid(pid, None) {
        return None;
    }
    let reload_sighup = v
        .get("reload_sighup")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let started_ns = v
        .get("started_ns")
        .and_then(Value::as_str)
        .and_then(|s| s.parse::<u128>().ok())
        .unwrap_or(0);
    Some(RunningServeInfo {
        pid,
        reload_sighup,
        started_ns,
    })
}

fn proc_cmdline(pid: u32) -> Option<Vec<String>> {
    let bytes = std::fs::read(format!("/proc/{pid}/cmdline")).ok()?;
    if bytes.is_empty() {
        return None;
    }
    let parts: Vec<String> = bytes
        .split(|&b| b == 0)
        .filter(|s| !s.is_empty())
        .map(|s| String::from_utf8_lossy(s).into_owned())
        .collect();
    if parts.is_empty() { None } else { Some(parts) }
}

fn is_live_ds_serve_pid(pid: u32, expected_port: Option<u16>) -> bool {
    let Some(argv) = proc_cmdline(pid) else {
        return false;
    };
    let bin_name = std::path::Path::new(&argv[0])
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    if bin_name != "ds" {
        return false;
    }
    let has_serve = argv.get(1).is_some_and(|a| a == "serve");
    if !has_serve {
        return false;
    }
    let Some(want_port) = expected_port else {
        return true;
    };
    let mut parsed_port: u16 = DEFAULT_PORT;
    let mut i = 2;
    while i < argv.len() {
        if (argv[i] == "-p" || argv[i] == "--port") && i + 1 < argv.len() {
            if let Ok(p) = argv[i + 1].parse::<u16>() {
                parsed_port = p;
            }
            i += 2;
            continue;
        }
        if let Some(rest) = argv[i].strip_prefix("--port=") {
            if let Ok(p) = rest.parse::<u16>() {
                parsed_port = p;
            }
        }
        i += 1;
    }
    parsed_port == want_port
}

async fn is_ds_serve_healthy(connect_host: &str, port: u16) -> bool {
    let Ok(client) = reqwest::Client::builder()
        .timeout(Duration::from_millis(500))
        .build()
    else {
        return false;
    };
    let Ok(resp) = client
        .get(format!("http://{connect_host}:{port}/health"))
        .send()
        .await
    else {
        return false;
    };
    if !resp.status().is_success() {
        return false;
    }
    resp.json::<Value>()
        .await
        .map(|v| v.get("engine_mode").is_some() && v.get("model").is_some())
        .unwrap_or(false)
}

async fn find_running_ds_serve(connect_host: &str, port: u16) -> Option<RunningServeInfo> {
    if port == 0 {
        return None;
    }
    if let Some(info) = read_pid_file_info(port) {
        return Some(info);
    }
    // Fallback for a `ds serve` started before PID files were written: verify /health first,
    // then locate the live `ds serve` process targeting this port via /proc.
    if !is_ds_serve_healthy(connect_host, port).await {
        return None;
    }
    let self_pid = std::process::id();
    let entries = std::fs::read_dir("/proc").ok()?;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Ok(pid) = name.to_string_lossy().parse::<u32>() else {
            continue;
        };
        if pid != self_pid && is_live_ds_serve_pid(pid, Some(port)) {
            return Some(RunningServeInfo {
                pid,
                reload_sighup: false,
                started_ns: 0,
            });
        }
    }
    None
}

fn send_signal(pid: u32, sig: &str) -> Result<()> {
    let status = std::process::Command::new("kill")
        .arg(format!("-{sig}"))
        .arg(pid.to_string())
        .status()
        .with_context(|| format!("failed to invoke `kill -{sig} {pid}`"))?;
    if !status.success() {
        bail!("failed to send SIG{sig} to ds serve pid {pid}");
    }
    Ok(())
}

fn resolve_fresh_exe_path() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        let s = exe.to_string_lossy();
        if let Some(stripped) = s.strip_suffix(" (deleted)") {
            let candidate = PathBuf::from(stripped);
            if candidate.exists() {
                return candidate;
            }
        }
        return exe;
    }
    PathBuf::from("ds")
}

fn engine_arg_str(a: EngineArg) -> &'static str {
    match a {
        EngineArg::Gb300 => "gb300",
        EngineArg::Probe => "probe",
        EngineArg::Mock => "mock",
    }
}

async fn cmd_serve(
    host: String,
    port: u16,
    engine_arg: EngineArg,
    max_num_seqs: usize,
    reload: bool,
    trace: bool,
) -> Result<()> {
    let mode: EngineMode = engine_arg.into();
    let connect_host = if host == "0.0.0.0" || host == "::" {
        "127.0.0.1"
    } else {
        host.as_str()
    };

    if trace {
        let Some(running) = find_running_ds_serve(connect_host, port).await else {
            bail!("no running ds serve found on http://{connect_host}:{port} to toggle trace capture");
        };
        send_signal(running.pid, "USR1")?;
        tokio::time::sleep(Duration::from_millis(150)).await;
        if let Ok(resp) = reqwest::Client::new()
            .get(format!("http://{connect_host}:{port}/health"))
            .timeout(Duration::from_secs(3))
            .send()
            .await
        {
            if let Ok(v) = resp.json::<Value>().await {
                let active = v.get("trace_active").and_then(|x| x.as_bool()).unwrap_or(false);
                if active {
                    let dir = v
                        .get("trace_dir")
                        .and_then(|x| x.as_str())
                        .unwrap_or("/tmp/ds-trace-latest");
                    let _ = writeln!(
                        io::stderr(),
                        "Trace capture STARTED on pid {} -> {dir} (run `ds serve --trace` again or `kill -USR1 {}` to stop & summarize)",
                        running.pid,
                        running.pid
                    );
                } else {
                    let _ = writeln!(
                        io::stderr(),
                        "Trace capture STOPPED on pid {} -> /tmp/ds-trace-latest/summary.md (replay with `./scripts/replay_trace.py /tmp/ds-trace-latest`)",
                        running.pid
                    );
                }
                return Ok(());
            }
        }
        let _ = writeln!(
            io::stderr(),
            "Sent SIGUSR1 to ds serve pid {} (/tmp/ds-trace-latest)",
            running.pid
        );
        return Ok(());
    }

    if !reload {
        // Validate the fixed `./models/deepseek-4.1-flash-1017` symlink before probing ports.
        let _ = ds_config::require_model_dir()?;
    }

    if port != 0 {
        if let Some(running) = find_running_ds_serve(connect_host, port).await {
            if !reload {
                let _ = writeln!(
                    io::stderr(),
                    "ds serve is already running on http://{connect_host}:{port} (pid {}).\nRun `ds serve --reload`{} to reload it.",
                    running.pid,
                    if port == DEFAULT_PORT {
                        String::new()
                    } else {
                        format!(" --port {port}")
                    }
                );
                bail!(
                    "ds serve is already running on http://{connect_host}:{port} (pid {}); pass --reload to restart it",
                    running.pid
                );
            }

            if running.reload_sighup {
                let t0 = Instant::now();
                let _ = writeln!(
                    io::stderr(),
                    "Reloading running ds serve on http://{connect_host}:{port} (pid {}) via SIGHUP...",
                    running.pid
                );
                send_signal(running.pid, "HUP")?;
                let deadline = Instant::now() + Duration::from_secs(120);
                loop {
                    tokio::time::sleep(Duration::from_millis(200)).await;
                    let reloaded_pid = read_pid_file_info(port)
                        .filter(|info| info.started_ns != running.started_ns && info.started_ns > 0);
                    if let Some(info) = reloaded_pid {
                        if is_ds_serve_healthy(connect_host, port).await {
                            let _ = writeln!(
                                io::stderr(),
                                "Reloaded ds serve (pid {}) on http://{connect_host}:{port} in {:.1}s",
                                info.pid,
                                t0.elapsed().as_secs_f64()
                            );
                            return Ok(());
                        }
                    }
                    if Instant::now() >= deadline {
                        bail!(
                            "timed out waiting for ds serve (pid {}) on http://{connect_host}:{port} to reload",
                            running.pid
                        );
                    }
                }
            } else {
                let _ = writeln!(
                    io::stderr(),
                    "Stopping legacy ds serve on http://{connect_host}:{port} (pid {}) before starting fresh server...",
                    running.pid
                );
                send_signal(running.pid, "TERM")?;
                let deadline = Instant::now() + Duration::from_secs(30);
                while is_live_ds_serve_pid(running.pid, None) {
                    if Instant::now() >= deadline {
                        bail!(
                            "timed out waiting for previous ds serve (pid {}) to exit",
                            running.pid
                        );
                    }
                    tokio::time::sleep(Duration::from_millis(100)).await;
                }
                let _ = writeln!(
                    io::stderr(),
                    "Stopped previous ds serve (pid {}); starting fresh server...",
                    running.pid
                );
            }
        } else if reload {
            let _ = writeln!(
                io::stderr(),
                "No running ds serve on port {port}; starting fresh server..."
            );
        }
    }

    let (listener, app, addr, _boot_s, mut stats_rx, metrics) = boot_local_server(
        "ds serve · DeepSeek-V4.1-Flash-1017",
        &host,
        port,
        mode,
        max_num_seqs,
    )
    .await?;

    let pid_guard = PidFileGuard::write(&host, addr.port());
    let reload_hint = if addr.port() == DEFAULT_PORT {
        format!("ds serve --reload (pid {})", std::process::id())
    } else {
        format!(
            "ds serve --reload --port {} (pid {})",
            addr.port(),
            std::process::id()
        )
    };

    print_inline_banner(
        "DeepSeek-V4.1-Flash Server Ready",
        vec![
            ("Endpoint".into(), format!("http://{addr}/v1/responses")),
            (
                "Chat API".into(),
                format!("http://{addr}/v1/chat/completions"),
            ),
            ("Metrics".into(), format!("http://{addr}/metrics")),
            ("Reload".into(), reload_hint),
            (
                "Models".into(),
                "current · deepseek-ai/DeepSeek-V4.1-Flash-1017".into(),
            ),
            (
                "Engine".into(),
                format!("{mode:?} · max_seqs={max_num_seqs}"),
            ),
            (
                "Quick try".into(),
                format!("ds query -p {} \"Write a Rust ring buffer\"", addr.port()),
            ),
        ],
        Color::LightGreen,
    );

    let mut stats_panel = ServeStatsPanel::new(metrics);
    let stats_task = tokio::spawn(async move {
        let mut ticker = tokio::time::interval(Duration::from_secs(1));
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            tokio::select! {
                _ = ticker.tick() => stats_panel.tick(),
                ev = stats_rx.recv() => match ev {
                    Ok(stats) => stats_panel.record(stats),
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                }
            }
        }
    });

    let reload_requested = Arc::new(AtomicBool::new(false));
    let reload_flag = Arc::clone(&reload_requested);

    // Background SIGUSR1 listener: toggles live request + engine-step trace capture cleanly
    // without interrupting serving or restarting the server.
    #[cfg(unix)]
    let trace_sig_task = tokio::spawn(async move {
        use tokio::signal::unix::{SignalKind, signal};
        if let Ok(mut sigusr1) = signal(SignalKind::user_defined1()) {
            while sigusr1.recv().await.is_some() {
                match ds_engine::toggle_trace_capture() {
                    Ok(res) if res.active => {
                        tracing::info!(dir = %res.dir.display(), "SIGUSR1: live trace capture STARTED");
                    }
                    Ok(res) => {
                        tracing::info!(
                            dir = %res.dir.display(),
                            requests = res.requests_captured,
                            steps = res.steps_captured,
                            "SIGUSR1: live trace capture STOPPED (summary.md written)"
                        );
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, "SIGUSR1: failed to toggle trace capture");
                    }
                }
            }
        }
    });

    axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            #[cfg(unix)]
            {
                use tokio::signal::unix::{SignalKind, signal};
                let mut sigterm = signal(SignalKind::terminate()).ok();
                let mut sighup = signal(SignalKind::hangup()).ok();
                tokio::select! {
                    _ = tokio::signal::ctrl_c() => {}
                    _ = async {
                        if let Some(ref mut s) = sigterm {
                            s.recv().await;
                        } else {
                            std::future::pending::<()>().await;
                        }
                    } => {}
                    _ = async {
                        if let Some(ref mut s) = sighup {
                            s.recv().await;
                        } else {
                            std::future::pending::<()>().await;
                        }
                    } => {
                        reload_flag.store(true, Ordering::SeqCst);
                    }
                }
            }
            #[cfg(not(unix))]
            {
                let _ = tokio::signal::ctrl_c().await;
            }
        })
        .await?;

    stats_task.abort();
    let _ = stats_task.await;
    #[cfg(unix)]
    {
        trace_sig_task.abort();
        let _ = trace_sig_task.await;
    }
    drop(pid_guard);

    #[cfg(unix)]
    if reload_requested.load(Ordering::SeqCst) {
        use std::os::unix::process::CommandExt;
        let exe = resolve_fresh_exe_path();
        let _ = writeln!(
            io::stderr(),
            "\nReloading ds serve in-place ({} serve --host {} --port {} --engine {} --max-num-seqs {})...",
            exe.display(),
            host,
            addr.port(),
            engine_arg_str(engine_arg),
            max_num_seqs
        );
        let mut cmd = std::process::Command::new(&exe);
        cmd.args([
            "serve",
            "--host",
            &host,
            "--port",
            &addr.port().to_string(),
            "--engine",
            engine_arg_str(engine_arg),
            "--max-num-seqs",
            &max_num_seqs.to_string(),
        ]);
        let err = cmd.exec();
        return Err(err).with_context(|| format!("failed to re-exec `{}`", exe.display()));
    }

    Ok(())
}

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn build_pi_provider_extension(fallback_base_url: &str, model_ids: &[String]) -> String {
    let models_json: Vec<Value> = model_ids
        .iter()
        .map(|id| {
            let display_name = if id == "current" {
                "DeepSeek-V4.1-Flash-1017 (ds GB300)"
            } else {
                id.as_str()
            };
            json!({
                "id": id,
                "name": display_name,
                "reasoning": true,
                "input": ["text"],
                "contextWindow": 1048576,
                "maxTokens": 131072,
                "thinkingLevelMap": {
                    "off": "none",
                    "minimal": Value::Null,
                    "low": "low",
                    "medium": "medium",
                    "high": "high",
                    "xhigh": "xhigh",
                    "max": "max",
                },
                "samplingParams": {
                    "temperature": 1.0,
                    "top_p": 1.0,
                },
                "cost": {
                    "input": 0,
                    "output": 0,
                    "cacheRead": 0,
                    "cacheWrite": 0,
                },
            })
        })
        .collect();

    let models_str = serde_json::to_string_pretty(&models_json).unwrap_or_else(|_| "[]".to_string());
    let fallback_json = serde_json::to_string(fallback_base_url)
        .unwrap_or_else(|_| format!("\"http://127.0.0.1:{DEFAULT_PORT}/v1\""));
    format!(
        "// Auto-generated by `ds pi` — connects Pi to the DeepSeek engine via $PORT / $OPENAI_BASE_URL.\nexport default function (pi) {{\n  const host = process.env.DS_HOST || \"127.0.0.1\";\n  const baseUrl = process.env.PORT ? `http://${{host}}:${{process.env.PORT}}/v1` : (process.env.OPENAI_BASE_URL || {fallback_json});\n  const apiKey = process.env.OPENAI_API_KEY || \"ds-local\";\n  pi.registerProvider(\"ds\", {{\n    baseUrl,\n    apiKey,\n    api: \"openai-responses\",\n    models: {models_str}\n  }});\n}}\n"
    )
}

// Abort the private transport on every exit path, including setup/wait failures.
struct SessionBridgeTask(tokio::task::JoinHandle<()>);

impl Drop for SessionBridgeTask {
    fn drop(&mut self) {
        self.0.abort();
    }
}

struct SessionEndpoint {
    connect_host: String,
    port: u16,
    base_url: String,
    base_v1: String,
    model_ids: Vec<String>,
    remote: bool,
    local_bridge: Option<(tokio::net::TcpListener, axum::Router)>,
}

impl SessionEndpoint {
    #[allow(clippy::too_many_arguments)]
    async fn resolve_or_boot(
        caller_label: &str,
        host: &str,
        port: u16,
        force_local: bool,
        mode: EngineMode,
        max_num_seqs: usize,
        model: &str,
        show_remote_banner: bool,
    ) -> Result<Self> {
        let connect_host = if host == "0.0.0.0" || host == "::" {
            "127.0.0.1".to_string()
        } else {
            host.to_string()
        };
        let remote_base = format!("http://{connect_host}:{port}");
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(5))
            .build()?;
        // --local / --self must not even probe the remote endpoint.
        let remote = if !force_local && port != 0 {
            client
                .get(format!("{remote_base}/health"))
                .timeout(Duration::from_millis(350))
                .send()
                .await
                .map(|response| response.status().is_success())
                .unwrap_or(false)
        } else {
            false
        };

        let mut model_ids = vec![
            "current".to_string(),
            "deepseek-ai/DeepSeek-V4.1-Flash-1017".to_string(),
        ];

        let (resolved_host, resolved_port, base_url, base_v1, local_bridge) = if remote {
            let base_v1 = format!("{remote_base}/v1");
            if show_remote_banner {
                print_inline_banner(
                    &format!("{caller_label} · remote inference (no local model loaded)"),
                    vec![("Endpoint".into(), base_v1.clone())],
                    Color::Cyan,
                );
            }
            let catalog: Value = client
                .get(format!("{base_v1}/models"))
                .send()
                .await?
                .error_for_status()?
                .json()
                .await?;
            if let Some(models) = catalog.get("data").and_then(Value::as_array) {
                model_ids = models
                    .iter()
                    .filter_map(|entry| {
                        entry.get("id").and_then(Value::as_str).map(str::to_owned)
                    })
                    .collect();
            }
            (connect_host, port, remote_base, base_v1, None)
        } else {
            if !model_ids.contains(&model.to_string()) {
                bail!(
                    "unknown local model {model:?}; expected {}",
                    model_ids.join(" or ")
                );
            }
            let title = if force_local {
                format!("ds {caller_label} · in-process inference (--local)")
            } else {
                format!("ds {caller_label} · no healthy remote server; loading in-process")
            };
            // Bind an ephemeral loopback port so private sessions never collide with :8000.
            let (listener, app, bound_addr, _boot_s, _stats_rx, _metrics) =
                boot_local_server(&title, "127.0.0.1", 0, mode, max_num_seqs).await?;
            let bound_port = bound_addr.port();
            let base = format!("http://127.0.0.1:{bound_port}");
            let base_v1 = format!("{base}/v1");
            (
                "127.0.0.1".to_string(),
                bound_port,
                base,
                base_v1,
                Some((listener, app)),
            )
        };

        if !model_ids.iter().any(|m| m == model) {
            bail!("model {model:?} is not advertised by {base_v1}/models");
        }

        Ok(Self {
            connect_host: resolved_host,
            port: resolved_port,
            base_url,
            base_v1,
            model_ids,
            remote,
            local_bridge,
        })
    }

    fn env_pairs(&self, model: &str) -> [(&'static str, String); 7] {
        [
            ("PORT", self.port.to_string()),
            ("DS_HOST", self.connect_host.clone()),
            ("DS_BASE_URL", self.base_url.clone()),
            ("OPENAI_BASE_URL", self.base_v1.clone()),
            ("OPENAI_API_BASE", self.base_v1.clone()),
            ("OPENAI_API_KEY", "ds-local".to_string()),
            ("OPENAI_MODEL", model.to_string()),
        ]
    }

    /// Execute `program` with `args` and `PORT` + `OPENAI_*` environment variables injected.
    ///
    /// When `use_unix_exec_when_remote` is true and no private local bridge is owned, replaces the
    /// current process via `execvp` on Unix for zero wrapper overhead.
    async fn run_child(
        mut self,
        program: &str,
        args: &[String],
        model: &str,
        use_unix_exec_when_remote: bool,
    ) -> Result<std::process::ExitStatus> {
        let envs = self.env_pairs(model);

        #[cfg(unix)]
        if use_unix_exec_when_remote && self.local_bridge.is_none() {
            use std::os::unix::process::CommandExt;
            let mut cmd = std::process::Command::new(program);
            cmd.args(args);
            for (k, v) in &envs {
                cmd.env(k, v);
            }
            let err = cmd.exec();
            return Err(err).with_context(|| format!("failed to exec `{program}`"));
        }

        let mut cmd = tokio::process::Command::new(program);
        cmd.args(args)
            .stdin(Stdio::inherit())
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit())
            .kill_on_drop(true);
        for (k, v) in &envs {
            cmd.env(k, v);
        }

        let mut bridge_task = self.local_bridge.take().map(|(listener, app)| {
            let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();
            let task = SessionBridgeTask(tokio::spawn(async move {
                if let Err(error) = axum::serve(listener, app)
                    .with_graceful_shutdown(async move {
                        let _ = shutdown_rx.await;
                    })
                    .await
                {
                    tracing::error!(%error, "private session bridge failed");
                }
            }));
            (shutdown_tx, task)
        });

        let mut child = cmd
            .spawn()
            .with_context(|| format!("failed to launch `{program}`"))?;

        // Swallow Ctrl-C in the wrapper so the child process handles SIGINT and restores TTY state cleanly.
        let status = loop {
            tokio::select! {
                res = child.wait() => break res.with_context(|| format!("failed waiting for `{program}`"))?,
                _ = tokio::signal::ctrl_c() => {}
            }
        };

        if let Some((shutdown_tx, mut task)) = bridge_task.take() {
            let _ = shutdown_tx.send(());
            let _ = tokio::time::timeout(Duration::from_secs(2), &mut task.0).await;
        }
        Ok(status)
    }
}

#[allow(clippy::too_many_arguments)]
async fn cmd_exec(
    host: String,
    port: u16,
    force_local: bool,
    mode: EngineMode,
    max_num_seqs: usize,
    model: String,
    command: Vec<String>,
) -> Result<()> {
    let (program, args) = command
        .split_first()
        .ok_or_else(|| anyhow::anyhow!("ds exec requires a command to execute"))?;

    let ep = SessionEndpoint::resolve_or_boot(
        "exec",
        &host,
        port,
        force_local,
        mode,
        max_num_seqs,
        &model,
        false,
    )
    .await?;

    let status = ep.run_child(program, args, &model, true).await?;
    if !status.success() {
        std::process::exit(status.code().unwrap_or(1));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn cmd_pi(
    host: String,
    port: u16,
    force_local: bool,
    mode: EngineMode,
    max_num_seqs: usize,
    model: String,
    pi_bin: String,
    pi_args: Vec<String>,
) -> Result<()> {
    let ep = SessionEndpoint::resolve_or_boot(
        "pi",
        &host,
        port,
        force_local,
        mode,
        max_num_seqs,
        &model,
        true,
    )
    .await?;

    let ext_path = std::env::temp_dir().join(format!(
        "ds-pi-provider-{}-{}.mjs",
        std::process::id(),
        ep.port
    ));
    let ext_src = build_pi_provider_extension(&ep.base_v1, &ep.model_ids);
    std::fs::write(&ext_path, ext_src).with_context(|| {
        format!(
            "failed to write Pi provider extension {}",
            ext_path.display()
        )
    })?;
    let _ext_guard = TempFileGuard(ext_path.clone());

    print_inline_banner(
        "Launching Pi on Local DeepSeek-V4.1-Flash",
        vec![
            (
                "Engine".into(),
                if ep.remote {
                    "remote · existing server".into()
                } else {
                    format!("in-process · {mode:?}")
                },
            ),
            (
                "Pi bridge".into(),
                format!(
                    "{} (PORT={} · {})",
                    ep.base_v1,
                    ep.port,
                    if ep.remote {
                        "remote"
                    } else {
                        "private, session-only"
                    }
                ),
            ),
            ("Model".into(), format!("ds/{model}")),
            ("Catalog".into(), ep.model_ids.join(" · ")),
        ],
        Color::Cyan,
    );

    let mut full_args = vec![
        "-e".to_string(),
        ext_path.to_string_lossy().into_owned(),
        "--provider".to_string(),
        "ds".to_string(),
        "--model".to_string(),
        model.clone(),
        "--api-key".to_string(),
        "ds-local".to_string(),
    ];
    full_args.extend(pi_args);

    let status = ep
        .run_child(&pi_bin, &full_args, &model, false)
        .await
        .with_context(|| {
            format!("failed to launch `{pi_bin}` (override with --pi-bin or DS_PI_BIN)")
        })?;
    drop(_ext_guard);

    if !status.success() {
        std::process::exit(status.code().unwrap_or(1));
    }
    Ok(())
}

async fn connect_or_boot(
    url: Option<String>,
    port: u16,
    force_local: bool,
    mode: EngineMode,
) -> Result<Backend> {
    if !force_local {
        let base_url = url
            .clone()
            .unwrap_or_else(|| format!("http://127.0.0.1:{port}"))
            .trim_end_matches('/')
            .to_string();
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(600))
            .build()?;
        let health_ok = client
            .get(format!("{base_url}/health"))
            .timeout(Duration::from_millis(350))
            .send()
            .await
            .map(|r| r.status().is_success())
            .unwrap_or(false);
        if health_ok || url.is_some() {
            if !health_ok {
                bail!("server at {base_url} did not respond to /health");
            }
            print_inline_banner(
                "Remote inference · no model loaded in this process",
                vec![("Endpoint".into(), base_url.clone())],
                Color::Cyan,
            );
            return Ok(Backend::Remote { base_url, client });
        }
    }

    // Boot local in-process engine with live ticking-seconds startup sequence!
    let model_dir = ds_config::require_model_dir()?;
    let startup = StartupSequence::start(
        "ds · DeepSeek-V4.1-Flash-1017",
        if force_local {
            format!("In-process inference (--local) · {mode:?}")
        } else {
            format!("No healthy server on :{port} — in-process inference · {mode:?}")
        },
    );

    startup.phase("Loading DeepSeek-V4.1 tokenizer (129,280 vocab)");
    let tokenizer = match DeepSeekTokenizer::from_model_dir(&model_dir) {
        Ok(t) => t,
        Err(e) => {
            startup.fail(&e.to_string());
            return Err(e);
        }
    };

    let engine = match EngineHandle::spawn_with_progress(
        mode,
        model_dir,
        4,
        Some(tokenizer.clone()),
        |phase| startup.phase(phase),
    ) {
        Ok(e) => e,
        Err(e) => {
            startup.fail(&e.to_string());
            return Err(e);
        }
    };

    let _ = startup.finish(Some("In-process engine ready on GB300 SM103"));
    Ok(Backend::Local {
        engine,
        tokenizer,
        arena: BumpArena::new(4 * 1024 * 1024),
    })
}

async fn run_turn(
    backend: &mut Backend,
    history: &[ChatTurn],
    system: Option<&str>,
    max_tokens: Option<usize>,
    temperature: f32,
    thinking: bool,
    show_thinking: bool,
) -> Result<TurnResult> {
    match backend {
        Backend::Remote { base_url, client } => {
            run_turn_remote(
                client,
                base_url,
                history,
                system,
                max_tokens,
                temperature,
                thinking,
                show_thinking,
            )
            .await
        }
        Backend::Local {
            engine,
            tokenizer,
            arena,
        } => {
            run_turn_local(
                engine,
                tokenizer,
                arena,
                history,
                system,
                max_tokens,
                temperature,
                thinking,
                show_thinking,
            )
            .await
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_turn_remote(
    client: &reqwest::Client,
    base_url: &str,
    history: &[ChatTurn],
    system: Option<&str>,
    max_tokens: Option<usize>,
    temperature: f32,
    thinking: bool,
    show_thinking: bool,
) -> Result<TurnResult> {
    let input_items: Vec<Value> = history
        .iter()
        .map(|t| {
            json!({
                "type": "message",
                "role": t.role,
                "content": t.text,
            })
        })
        .collect();

    let mut body = json!({
        "model": "current",
        "input": input_items,
        "stream": true,
        "temperature": temperature,
        "reasoning": { "effort": if thinking { "medium" } else { "none" } }
    });
    // No output cap by default: the server fills the request's remaining KV window.
    if let Some(n) = max_tokens {
        body["max_output_tokens"] = json!(n);
    }
    if let Some(sys) = system {
        body["instructions"] = json!(sys);
    }

    let resp = client
        .post(format!("{base_url}/v1/responses"))
        .json(&body)
        .send()
        .await
        .with_context(|| format!("POST {base_url}/v1/responses failed"))?;

    if !resp.status().is_success() {
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        bail!("HTTP {status}: {text}");
    }

    let mut printer = StreamPrinter::new(show_thinking);
    printer.print_header(base_url);

    let mut answer_acc = String::new();
    let mut prompt_tokens = 0usize;
    let mut output_tokens = 0usize;
    let mut cache_usage = None;

    let mut stream = resp.bytes_stream();
    let mut buf = String::new();
    let mut cur_event = String::new();

    while let Some(chunk) = stream.next().await {
        let bytes = chunk?;
        buf.push_str(&String::from_utf8_lossy(&bytes));
        while let Some(nl) = buf.find('\n') {
            let line = buf[..nl].trim_end_matches('\r').to_string();
            buf.drain(..=nl);
            if line.is_empty() {
                cur_event.clear();
                continue;
            }
            if let Some(ev) = line.strip_prefix("event:") {
                cur_event = ev.trim().to_string();
                continue;
            }
            if let Some(data) = line.strip_prefix("data:") {
                let data = data.trim();
                if data == "[DONE]" {
                    continue;
                }
                let Ok(v) = serde_json::from_str::<Value>(data) else {
                    continue;
                };
                let ev_type = if !cur_event.is_empty() {
                    cur_event.as_str()
                } else {
                    v.get("type").and_then(|t| t.as_str()).unwrap_or("")
                };
                match ev_type {
                    "response.reasoning_text.delta" | "response.reasoning_summary_text.delta" => {
                        if let Some(d) = v.get("delta").and_then(|x| x.as_str()) {
                            printer.output_tokens += 1;
                            printer.push_reasoning(d);
                        }
                    }
                    "response.reasoning_text.done" | "response.reasoning_summary_text.done" => {
                        printer.finish_reasoning();
                    }
                    "response.output_text.delta" => {
                        if let Some(d) = v.get("delta").and_then(|x| x.as_str()) {
                            printer.output_tokens += 1;
                            printer.push_text(d);
                            answer_acc.push_str(d);
                        }
                    }
                    "response.completed" | "response.incomplete" => {
                        if let Some(u) = v.pointer("/response/usage") {
                            prompt_tokens =
                                u.get("input_tokens").and_then(|x| x.as_u64()).unwrap_or(0)
                                    as usize;
                            output_tokens =
                                u.get("output_tokens").and_then(|x| x.as_u64()).unwrap_or(0)
                                    as usize;
                            cache_usage = CacheUsage::from_response_usage(u);
                        }
                    }
                    "response.failed" => {
                        let msg = v
                            .pointer("/error/message")
                            .and_then(|x| x.as_str())
                            .unwrap_or("unknown server error");
                        bail!("{msg}");
                    }
                    _ => {}
                }
            }
        }
    }

    printer.finish(prompt_tokens, output_tokens, cache_usage);
    Ok(TurnResult {
        answer: answer_acc,
        cache: cache_usage,
    })
}

#[allow(clippy::too_many_arguments)]
async fn run_turn_local(
    engine: &EngineHandle,
    tokenizer: &DeepSeekTokenizer,
    arena: &mut BumpArena,
    history: &[ChatTurn],
    system: Option<&str>,
    max_tokens: Option<usize>,
    temperature: f32,
    thinking: bool,
    show_thinking: bool,
) -> Result<TurnResult> {
    arena.reset();
    let items: Vec<ResponseInputItem> = history
        .iter()
        .map(|t| ResponseInputItem::Message {
            role: t.role.to_string(),
            content: ResponseMessageContent::Text(t.text.clone()),
        })
        .collect();

    let req = ResponsesRequest {
        model: Some("deepseek-ai/DeepSeek-V4.1-Flash-1017".to_string()),
        instructions: system.map(|s| s.to_string()),
        input: ResponsesInput::Items(items),
        tools: Vec::new(),
        tool_choice: None,
        parallel_tool_calls: true,
        reasoning: Some(ResponsesReasoning {
            effort: Some(if thinking { "medium" } else { "none" }.to_string()),
            summary: None,
        }),
        stream: Some(true),
        max_output_tokens: max_tokens,
        temperature: Some(temperature),
        top_p: Some(1.0),
        seed: None,
        stop: None,
        metadata: None,
        user: None,
        store: None,
        ignore_eos: Some(false),
    };

    let (prompt_str, thinking_enabled) = format_deepseek_v41_prompt(&req, arena);
    let prompt_tokens = tokenizer.encode(prompt_str.as_str())?;
    let prompt_len = prompt_tokens.len();
    // No CLI-level output cap: default to everything the KV window leaves after the prompt.
    let max_tokens =
        max_tokens.unwrap_or(ds_engine::available_output_tokens(engine.mode(), prompt_len));

    let gen_req = GenerationRequest {
        request_id: "cli-local".to_string(),
        prompt_tokens,
        max_output_tokens: max_tokens,
        temperature,
        top_p: req.top_p.unwrap_or(1.0),
        seed: req.seed,
        ignore_eos: false,
        has_tools: false,
        thinking_enabled,
    };

    let mut rx = engine.submit(gen_req)?;
    let mut decoder = tokenizer.incremental_decoder();
    let mut parser = DeepSeekV41OutputParser::new(thinking_enabled);
    let mut printer = StreamPrinter::new(show_thinking);
    printer.print_header(&format!("in-process ({:?})", engine.mode()));

    let mut answer_acc = String::new();
    let mut out_toks = 0usize;
    let mut cache_usage = None;
    let mut parsed_events: Vec<ParsedEvent> = Vec::with_capacity(8);

    while let Some(ev) = rx.recv().await {
        match ev {
            StreamEvent::PromptStats { .. } => {}
            StreamEvent::Token {
                token_id,
                text_override,
            } => {
                out_toks += 1;
                printer.output_tokens = out_toks;
                let piece = match text_override {
                    Some(t) => t,
                    None => decoder.push_token(token_id),
                };
                if piece.is_empty() {
                    continue;
                }
                parsed_events.clear();
                parser.push(&piece, &mut parsed_events);
                for pe in parsed_events.drain(..) {
                    match pe {
                        ParsedEvent::ReasoningDelta(d) => printer.push_reasoning(&d),
                        ParsedEvent::ReasoningDone => printer.finish_reasoning(),
                        ParsedEvent::TextDelta(d) => {
                            printer.push_text(&d);
                            answer_acc.push_str(&d);
                        }
                        _ => {}
                    }
                }
            }
            StreamEvent::Finished {
                prompt_tokens,
                output_tokens,
                cached_tokens,
                ..
            } => {
                out_toks = output_tokens;
                cache_usage = CacheUsage::new(prompt_tokens, cached_tokens);
                let tail = decoder.flush();
                parsed_events.clear();
                if !tail.is_empty() {
                    parser.push(&tail, &mut parsed_events);
                }
                parser.finish(&mut parsed_events);
                for pe in parsed_events.drain(..) {
                    match pe {
                        ParsedEvent::ReasoningDelta(d) => printer.push_reasoning(&d),
                        ParsedEvent::ReasoningDone => printer.finish_reasoning(),
                        ParsedEvent::TextDelta(d) => {
                            printer.push_text(&d);
                            answer_acc.push_str(&d);
                        }
                        _ => {}
                    }
                }
                break;
            }
            StreamEvent::Error(e) => bail!("{e}"),
        }
    }

    printer.finish(prompt_len, out_toks, cache_usage);
    Ok(TurnResult {
        answer: answer_acc,
        cache: cache_usage,
    })
}
