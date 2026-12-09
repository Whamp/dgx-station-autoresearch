//! `ds` — DeepSeek-V4.1-Flash-1017 CLI for server60.
//!
//! Subcommands:
//! - `ds serve`               Start the `OpenAI` Responses API HTTP/SSE server (default port 8002, `-p/--port`)
//! - `ds exec -- <cmd...>`    Run a command with `PORT` and `OPENAI_*` pointing at :8002 or a private `--local`/`--self` server
//! - `ds pi [-- <pi-args>]`   Launch Pi via the same session bridge (reuses :8002 or `--local`/`--self`)
//! - `ds query "text"`        Stream a query; reuse localhost:8002 or load in-process (`--local`/`--self` to force)
//! - `ds chat ["first"]`      Interactive chat; reuse localhost:8002 or load once in-process (`--local`/`--self` to force)

mod cache;
mod nums;
mod ui;

use std::io::{self, BufRead, BufReader, Write};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::Ordering;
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
    render_deepseek_v41_prompt,
};
use ds_server::{
    AppState, DEFAULT_MONOIO_WORKERS, MonoioServerHandle, preflight_bind_addr, spawn_monoio_server,
};
use ratatui::style::Color;
use serde_json::{Value, json};
use ui::{
    ReasoningDisplay, ServeStatsPanel, StartupSequence, StreamPrinter, print_chat_prompt,
    print_inline_banner,
};

#[cfg(unix)]
mod unix_signals {
    use std::sync::atomic::{AtomicBool, Ordering};

    pub(crate) static SHUTDOWN: AtomicBool = AtomicBool::new(false);
    pub(crate) static RELOAD: AtomicBool = AtomicBool::new(false);
    pub(crate) static TRACE_TOGGLE: AtomicBool = AtomicBool::new(false);

    extern "C" fn handle_shutdown(_sig: libc::c_int) {
        SHUTDOWN.store(true, Ordering::SeqCst);
    }
    extern "C" fn handle_reload(_sig: libc::c_int) {
        RELOAD.store(true, Ordering::SeqCst);
        SHUTDOWN.store(true, Ordering::SeqCst);
    }
    extern "C" fn handle_trace(_sig: libc::c_int) {
        TRACE_TOGGLE.store(true, Ordering::SeqCst);
    }

    /// Returns the address of a signal handler in the integer form `libc::signal` takes.
    #[expect(
        clippy::as_conversions,
        reason = "libc::signal takes the handler as an integer address; \
                  a function pointer has no lossless conversion API to it"
    )]
    fn handler_addr(handler: extern "C" fn(libc::c_int)) -> libc::sighandler_t {
        handler as *const () as libc::sighandler_t
    }

    pub(crate) fn install_serve_handlers() {
        SHUTDOWN.store(false, Ordering::SeqCst);
        RELOAD.store(false, Ordering::SeqCst);
        TRACE_TOGGLE.store(false, Ordering::SeqCst);
        // SAFETY: `handle_shutdown` is an `extern "C"` handler that only does lock-free stores
        // to static atomics, which is async-signal-safe.
        unsafe {
            libc::signal(libc::SIGINT, handler_addr(handle_shutdown));
        }
        // SAFETY: as above; `handle_shutdown` only stores to static atomics.
        unsafe {
            libc::signal(libc::SIGTERM, handler_addr(handle_shutdown));
        }
        // SAFETY: `handle_reload` is an `extern "C"` handler that only does lock-free stores to
        // static atomics, which is async-signal-safe.
        unsafe {
            libc::signal(libc::SIGHUP, handler_addr(handle_reload));
        }
        // SAFETY: `handle_trace` is an `extern "C"` handler that only does a lock-free store to
        // a static atomic, which is async-signal-safe.
        unsafe {
            libc::signal(libc::SIGUSR1, handler_addr(handle_trace));
        }
    }

    pub(crate) fn ignore_sigint_for_child() {
        // SAFETY: `SIG_IGN` is a valid disposition and installs no handler code.
        unsafe {
            libc::signal(libc::SIGINT, libc::SIG_IGN);
        }
    }

    pub(crate) fn restore_default_sigint() {
        // SAFETY: `SIG_DFL` is a valid disposition and installs no handler code.
        unsafe {
            libc::signal(libc::SIGINT, libc::SIG_DFL);
        }
    }
}

const DEFAULT_PORT: u16 = 8002;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum EngineArg {
    Rig,
    Probe,
    Mock,
}

impl From<EngineArg> for EngineMode {
    fn from(a: EngineArg) -> Self {
        match a {
            EngineArg::Rig => EngineMode::RigFull,
            EngineArg::Probe => EngineMode::RigProbe,
            EngineArg::Mock => EngineMode::Mock,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum ContextArg {
    #[value(name = "256k")]
    Ctx256k,
    #[value(name = "512k")]
    Ctx512k,
    #[value(name = "1m")]
    Ctx1m,
}

impl ContextArg {
    const fn tokens(self) -> usize {
        match self {
            Self::Ctx256k => 262_144,
            Self::Ctx512k => 524_288,
            Self::Ctx1m => 1_048_576,
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::Ctx256k => "256k",
            Self::Ctx512k => "512k",
            Self::Ctx1m => "1m",
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "ds",
    about = "DeepSeek-V4.1-Flash-1017 inference CLI (server60, 4× RTX 3090 sm_86)",
    version
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Start the `OpenAI` Responses API HTTP/SSE protocol server.
    Serve {
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(short = 'p', long, default_value_t = DEFAULT_PORT)]
        port: u16,
        #[arg(long, value_enum, default_value_t = EngineArg::Rig)]
        engine: EngineArg,
        #[arg(long, default_value_t = ds_config::hw::DEFAULT_CONCURRENT_SLOTS)]
        max_num_seqs: usize,
        /// Per-request KV context window (`256k`, `512k`, or `1m`; defaults to full native `1m`).
        #[arg(long, value_enum, default_value_t = ContextArg::Ctx1m)]
        max_context: ContextArg,
        /// Reload an already-running `ds serve` on this port (or start fresh if none is running).
        #[arg(long, default_value_t = false)]
        reload: bool,
        /// Toggle live SIGUSR1 trace capture (`requests.jsonl` + `steps.jsonl` + `summary.md`) on a running `ds serve`.
        #[arg(long, default_value_t = false)]
        trace: bool,
        /// Cap reasoning at about this many tokens per turn, as Project Maya does: past it the
        /// reasoning closes at the next sentence or line end, at most 512 tokens later. Off by
        /// default. A request's `thinking_token_budget` overrides it (`-1` lifts it).
        #[arg(long, value_name = "TOKENS")]
        thinking_budget: Option<usize>,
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
        #[arg(long, value_enum, default_value_t = EngineArg::Rig)]
        engine: EngineArg,
        #[arg(long, default_value_t = ds_config::hw::DEFAULT_CONCURRENT_SLOTS)]
        max_num_seqs: usize,
        /// Per-request KV context window when booting a local server (`256k`, `512k`, or `1m`).
        #[arg(long, value_enum, default_value_t = ContextArg::Ctx1m)]
        max_context: ContextArg,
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
        #[arg(long, value_enum, default_value_t = EngineArg::Rig)]
        engine: EngineArg,
        #[arg(long, default_value_t = ds_config::hw::DEFAULT_CONCURRENT_SLOTS)]
        max_num_seqs: usize,
        /// Per-request KV context window when booting a local server (`256k`, `512k`, or `1m`).
        #[arg(long, value_enum, default_value_t = ContextArg::Ctx1m)]
        max_context: ContextArg,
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
        /// Explicit server base URL (e.g. <http://127.0.0.1:8001>).
        #[arg(long)]
        url: Option<String>,
        /// Force running the engine locally in-process instead of connecting to a server.
        #[arg(long, alias = "self", default_value_t = false, conflicts_with = "url")]
        local: bool,
        #[arg(long, value_enum, default_value_t = EngineArg::Rig)]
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
        /// Explicit server base URL (e.g. <http://127.0.0.1:8001>).
        #[arg(long)]
        url: Option<String>,
        /// Force running the engine locally in-process instead of connecting to a server.
        #[arg(long, alias = "self", default_value_t = false, conflicts_with = "url")]
        local: bool,
        #[arg(long, value_enum, default_value_t = EngineArg::Rig)]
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
        agent: ureq::Agent,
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

/// Whether a command may reuse a healthy server or must load the model in this process.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Placement {
    /// Reuse a healthy server when one answers, otherwise load the model in this process.
    ReuseHealthy,
    /// Always load the model in this process (`--local`).
    ForceLocal,
}

/// What `ds serve` does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ServeAction {
    /// Start a server; refuse if one is already running on the port.
    Start,
    /// Restart a server already running on the port (`--reload`).
    Reload,
    /// Toggle trace capture on a running server (`--trace`).
    ToggleTrace,
}

/// Whether `resolve_or_boot` prints a banner when it reuses a remote server.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RemoteBanner {
    /// Print the banner.
    Show,
    /// Print nothing.
    Hide,
}

/// How `run_child` starts the child program.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChildLaunch {
    /// Replace this process with the child (`exec`) when no private bridge must outlive it.
    ExecWhenRemote,
    /// Spawn the child and wait for it.
    Spawn,
}

/// Thinking mode for a chat or query turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Thinking {
    /// Thinking disabled (reasoning effort `none`).
    Off,
    /// Thinking enabled, reasoning text not printed.
    Hidden,
    /// Thinking enabled, reasoning text printed.
    Shown,
}

impl Thinking {
    /// Returns whether the model is asked to think.
    fn enabled(self) -> bool {
        self != Self::Off
    }

    /// Returns whether reasoning text is printed.
    fn display(self) -> ReasoningDisplay {
        if self == Self::Shown {
            ReasoningDisplay::Shown
        } else {
            ReasoningDisplay::Hidden
        }
    }
}

#[expect(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "interactive chat output; the text is part of the CLI's user interface"
)]
#[expect(
    clippy::too_many_lines,
    reason = "one match arm per subcommand, each unpacking its clap arguments"
)]
fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Command::Serve {
            host,
            port,
            engine,
            max_num_seqs,
            max_context,
            reload,
            trace,
            thinking_budget,
        } => {
            // Keep logs quiet during the startup UI unless RUST_LOG is explicitly set
            if std::env::var("RUST_LOG").is_ok() {
                tracing_subscriber::fmt()
                    .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
                    .init();
            }
            let action = if trace {
                ServeAction::ToggleTrace
            } else if reload {
                ServeAction::Reload
            } else {
                ServeAction::Start
            };
            cmd_serve(
                &host,
                port,
                engine,
                max_num_seqs,
                max_context,
                thinking_budget,
                action,
            )
        }
        Command::Exec {
            host,
            port,
            local,
            engine,
            max_num_seqs,
            max_context,
            model,
            command,
        } => {
            if std::env::var("RUST_LOG").is_ok() {
                tracing_subscriber::fmt()
                    .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
                    .init();
            }
            cmd_exec(
                &host,
                port,
                if local {
                    Placement::ForceLocal
                } else {
                    Placement::ReuseHealthy
                },
                engine.into(),
                max_num_seqs,
                max_context,
                &model,
                &command,
            )
        }
        Command::Pi {
            host,
            port,
            local,
            engine,
            max_num_seqs,
            max_context,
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
                &host,
                port,
                if local {
                    Placement::ForceLocal
                } else {
                    Placement::ReuseHealthy
                },
                engine.into(),
                max_num_seqs,
                max_context,
                &model,
                &pi_bin,
                pi_args,
            )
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
            let placement = if local {
                Placement::ForceLocal
            } else {
                Placement::ReuseHealthy
            };
            let mut backend = connect_or_boot(url.as_deref(), port, placement, engine.into())?;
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
                if no_think {
                    Thinking::Off
                } else if hide_think {
                    Thinking::Hidden
                } else {
                    Thinking::Shown
                },
            )?;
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
            let placement = if local {
                Placement::ForceLocal
            } else {
                Placement::ReuseHealthy
            };
            let mut backend = connect_or_boot(url.as_deref(), port, placement, engine.into())?;
            let target = match &backend {
                Backend::Remote { base_url, .. } => format!("remote · {base_url}"),
                Backend::Local { engine, .. } => format!("in-process · {:?}", engine.mode()),
            };
            let mut thinking = if no_think {
                Thinking::Off
            } else if hide_think {
                Thinking::Hidden
            } else {
                Thinking::Shown
            };

            print_inline_banner(
                "DeepSeek-V4.1-Flash Chat",
                &[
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
                )?;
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
                        thinking = if thinking.enabled() {
                            Thinking::Off
                        } else if hide_think {
                            Thinking::Hidden
                        } else {
                            Thinking::Shown
                        };
                        eprintln!(
                            "  ◆ thinking mode: {}",
                            if thinking.enabled() { "on" } else { "off" }
                        );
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
                ) {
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

fn prepare_local_model(mode: EngineMode) -> Result<PathBuf> {
    let model_dir = ds_config::require_model_dir()?;
    if mode != EngineMode::Mock && std::env::var_os("CUDA_VISIBLE_DEVICES").is_none() {
        // The startup UI and tokenizer can start threads before the runner checks the mask.
        let mut threads = std::fs::read_dir("/proc/self/task")?;
        anyhow::ensure!(
            threads.nth(1).is_none(),
            "set CUDA_VISIBLE_DEVICES to the fixed RTX 3090 UUID list before starting worker threads"
        );
        // SAFETY: Local boot runs on the only thread, before starting the UI or tokenizer.
        unsafe {
            std::env::set_var(
                "CUDA_VISIBLE_DEVICES",
                ds_config::CUDA_VISIBLE_DEVICES_4X3090,
            );
        }
    }
    Ok(model_dir)
}

/// What `boot_local_server` returns: the server, its bound address, the boot time in seconds,
/// the per-request stats receiver and the engine metrics.
type BootedServer = (
    MonoioServerHandle,
    SocketAddr,
    f64,
    flume::Receiver<RequestStats>,
    Arc<EngineMetrics>,
);

#[expect(
    clippy::too_many_arguments,
    reason = "each caller passes its own listen address, engine shape and serving options"
)]
fn boot_local_server(
    title: &str,
    host: &str,
    port: u16,
    mode: EngineMode,
    max_num_seqs: usize,
    max_context_tokens: usize,
    monoio_workers: usize,
    thinking_budget: Option<usize>,
) -> Result<BootedServer> {
    let model_dir = prepare_local_model(mode)?;
    // Pre-bind the listening port BEFORE loading checkpoint weights so port conflicts
    // (e.g., Address already in use) fail in <1ms instead of after boot.
    let addr: SocketAddr = format!("{host}:{port}").parse()?;
    let (preflight_listener, bound_addr) = if port == 0 {
        // Let the serving listener acquire its own ephemeral port in one bind.
        (None, addr)
    } else {
        let (listener, bound) = preflight_bind_addr(addr)?;
        (Some(listener), bound)
    };

    let startup = StartupSequence::start(
        title,
        format!(
            "server60 · 4× RTX 3090 sm_86 · 96 GiB VRAM + 128 GB RAM · mode={mode:?} · port={}",
            bound_addr.port()
        ),
    );

    startup.phase("Loading DeepSeek-V4.1 tokenizer (129,280 vocab)");
    let tokenizer = match DeepSeekTokenizer::from_model_dir(&model_dir) {
        Ok(t) => t,
        Err(e) => {
            startup.fail(&e.to_string());
            return Err(e);
        }
    };

    let engine = match EngineHandle::spawn_with_context_and_progress(
        mode,
        model_dir,
        max_num_seqs,
        max_context_tokens,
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
        "Starting OpenAI API router (Monoio io_uring ×{monoio_workers}) on http://{bound_addr}"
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
        thinking_budget,
    });
    // Release preflight probe socket and bind Monoio `SO_REUSEPORT` `io_uring` listeners.
    drop(preflight_listener);
    let server = match spawn_monoio_server(bound_addr, &state, monoio_workers) {
        Ok(s) => s,
        Err(e) => {
            startup.fail(&e.to_string());
            return Err(e);
        }
    };
    let final_addr = server.local_addr();
    let total_s = startup.finish(Some(&format!("Ready on http://{final_addr}/v1")));
    Ok((server, final_addr, total_s, stats_rx, metrics))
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

fn prune_stale_pid_files() {
    let Ok(entries) = std::fs::read_dir(std::env::temp_dir()) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !(name.starts_with("ds-serve-") && path.extension().is_some_and(|ext| ext == "pid")) {
            continue;
        }
        let is_live = std::fs::read_to_string(&path)
            .ok()
            .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
            .and_then(|v| v.get("pid").and_then(Value::as_u64))
            .and_then(|pid| u32::try_from(pid).ok())
            .is_some_and(|pid| pid == std::process::id() || is_live_ds_serve_pid(pid, None));
        if !is_live {
            let _ = std::fs::remove_file(&path);
        }
    }
}

impl PidFileGuard {
    fn write(host: &str, port: u16) -> Self {
        prune_stale_pid_files();
        let path = serve_pid_file(port);
        let pid = std::process::id();
        let started_ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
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
        if let Ok(raw) = std::fs::read_to_string(&self.path)
            && let Ok(v) = serde_json::from_str::<Value>(&raw) {
                let same_pid = v.get("pid").and_then(Value::as_u64) == Some(u64::from(self.pid));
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

fn read_pid_file_info(port: u16) -> Option<RunningServeInfo> {
    let raw = std::fs::read_to_string(serve_pid_file(port)).ok()?;
    let v: Value = serde_json::from_str(&raw).ok()?;
    let pid = u32::try_from(v.get("pid")?.as_u64()?).ok()?;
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
        if let Some(rest) = argv[i].strip_prefix("--port=")
            && let Ok(p) = rest.parse::<u16>() {
                parsed_port = p;
            }
        i += 1;
    }
    parsed_port == want_port
}

fn is_ds_serve_healthy(connect_host: &str, port: u16) -> bool {
    let agent = ureq::AgentBuilder::new()
        .timeout(Duration::from_millis(500))
        .build();
    let Ok(resp) = agent
        .get(&format!("http://{connect_host}:{port}/health"))
        .call()
    else {
        return false;
    };
    if resp.status() != 200 {
        return false;
    }
    resp.into_json::<Value>()
        .is_ok_and(|v| v.get("engine_mode").is_some() && v.get("model").is_some())
}

fn find_running_ds_serve(connect_host: &str, port: u16) -> Option<RunningServeInfo> {
    if port == 0 {
        return None;
    }
    if let Some(info) = read_pid_file_info(port) {
        return Some(info);
    }
    if !is_ds_serve_healthy(connect_host, port) {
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
        EngineArg::Rig => "rig",
        EngineArg::Probe => "probe",
        EngineArg::Mock => "mock",
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "linear serve flow: trace toggle, reload handshake, boot, then the stats loop"
)]
fn cmd_serve(
    host: &str,
    port: u16,
    engine_arg: EngineArg,
    max_num_seqs: usize,
    max_context: ContextArg,
    thinking_budget: Option<usize>,
    action: ServeAction,
) -> Result<()> {
    let mode: EngineMode = engine_arg.into();
    let connect_host = if host == "0.0.0.0" || host == "::" {
        "127.0.0.1"
    } else {
        host
    };

    if action == ServeAction::ToggleTrace {
        let Some(running) = find_running_ds_serve(connect_host, port) else {
            bail!("no running ds serve found on http://{connect_host}:{port} to toggle trace capture");
        };
        send_signal(running.pid, "USR1")?;
        std::thread::sleep(Duration::from_millis(150));
        let agent = ureq::AgentBuilder::new()
            .timeout(Duration::from_secs(3))
            .build();
        if let Ok(resp) = agent
            .get(&format!("http://{connect_host}:{port}/health"))
            .call()
            && let Ok(v) = resp.into_json::<Value>() {
                let active = v
                    .get("trace_active")
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or(false);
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
        let _ = writeln!(
            io::stderr(),
            "Sent SIGUSR1 to ds serve pid {} (/tmp/ds-trace-latest)",
            running.pid
        );
        return Ok(());
    }

    if action != ServeAction::Reload {
        let _ = ds_config::require_model_dir()?;
    }

    if port != 0 {
        if let Some(running) = find_running_ds_serve(connect_host, port) {
            if action != ServeAction::Reload {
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
                    std::thread::sleep(Duration::from_millis(200));
                    let reloaded_pid = read_pid_file_info(port).filter(|info| {
                        info.started_ns != running.started_ns && info.started_ns > 0
                    });
                    if let Some(info) = reloaded_pid
                        && is_ds_serve_healthy(connect_host, port) {
                            let _ = writeln!(
                                io::stderr(),
                                "Reloaded ds serve (pid {}) on http://{connect_host}:{port} in {:.1}s",
                                info.pid,
                                t0.elapsed().as_secs_f64()
                            );
                            return Ok(());
                        }
                    if Instant::now() >= deadline {
                        bail!(
                            "timed out waiting for ds serve (pid {}) on http://{connect_host}:{port} to reload",
                            running.pid
                        );
                    }
                }
            }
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
                std::thread::sleep(Duration::from_millis(100));
            }
            let _ = writeln!(
                io::stderr(),
                "Stopped previous ds serve (pid {}); starting fresh server...",
                running.pid
            );
        } else if action == ServeAction::Reload {
            let _ = writeln!(
                io::stderr(),
                "No running ds serve on port {port}; starting fresh server..."
            );
        }
    }

    let (server, addr, _boot_s, stats_rx, metrics) = boot_local_server(
        "ds serve · DeepSeek-V4.1-Flash-1017",
        host,
        port,
        mode,
        max_num_seqs,
        max_context.tokens(),
        DEFAULT_MONOIO_WORKERS,
        thinking_budget,
    )?;

    let pid_guard = PidFileGuard::write(host, addr.port());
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
        &[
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
                format!(
                    "{mode:?} · max_seqs={max_num_seqs} · ctx={} · monoio io_uring ×{}{}",
                    max_context.label(),
                    server.workers(),
                    thinking_budget
                        .map_or_else(String::new, |n| format!(" · thinking budget {n}"))
                ),
            ),
            (
                "Quick try".into(),
                format!("ds query -p {} \"Write a Rust ring buffer\"", addr.port()),
            ),
        ],
        Color::LightGreen,
    );

    #[cfg(unix)]
    unix_signals::install_serve_handlers();

    let mut stats_panel = ServeStatsPanel::new(metrics);
    let mut last_tick = Instant::now();
    loop {
        #[cfg(unix)]
        {
            if unix_signals::TRACE_TOGGLE.swap(false, Ordering::SeqCst) {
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
            if unix_signals::SHUTDOWN.load(Ordering::SeqCst) {
                break;
            }
        }

        match stats_rx.recv_timeout(Duration::from_millis(100)) {
            Ok(stats) => stats_panel.record(&stats),
            Err(flume::RecvTimeoutError::Timeout) => {}
            Err(flume::RecvTimeoutError::Disconnected) => break,
        }
        if last_tick.elapsed() >= Duration::from_secs(1) {
            stats_panel.tick();
            last_tick = Instant::now();
        }
    }

    drop(pid_guard);
    server.shutdown_and_join();
    drop(stats_panel);

    #[cfg(unix)]
    if unix_signals::RELOAD.load(Ordering::SeqCst) {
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
            host,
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

fn build_pi_provider_extension(
    fallback_base_url: &str,
    model_ids: &[String],
    context_window: usize,
) -> String {
    let models_json: Vec<Value> = model_ids
        .iter()
        .map(|id| {
            let display_name = if id == "current" {
                "DeepSeek-V4.1-Flash-1017 (ds server60)"
            } else {
                id.as_str()
            };
            json!({
                "id": id,
                "name": display_name,
                "reasoning": true,
                "input": ["text"],
                "contextWindow": context_window,
                "maxTokens": 131_072,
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

struct SessionEndpoint {
    connect_host: String,
    port: u16,
    base_url: String,
    base_v1: String,
    model_ids: Vec<String>,
    context_window: usize,
    remote: bool,
    local_bridge: Option<MonoioServerHandle>,
}

impl SessionEndpoint {
    #[expect(
        clippy::too_many_arguments,
        reason = "takes the shared exec/pi clap arguments one by one"
    )]
    fn resolve_or_boot(
        caller_label: &str,
        host: &str,
        port: u16,
        placement: Placement,
        mode: EngineMode,
        max_num_seqs: usize,
        max_context: ContextArg,
        model: &str,
        remote_banner: RemoteBanner,
    ) -> Result<Self> {
        let connect_host = if host == "0.0.0.0" || host == "::" {
            "127.0.0.1".to_string()
        } else {
            host.to_string()
        };
        let remote_base = format!("http://{connect_host}:{port}");
        let probe_agent = ureq::AgentBuilder::new()
            .timeout(Duration::from_millis(350))
            .build();
        let remote = if placement == Placement::ReuseHealthy && port != 0 {
            probe_agent
                .get(&format!("{remote_base}/health"))
                .call()
                .is_ok_and(|r| r.status() == 200)
        } else {
            false
        };

        let mut model_ids = vec![
            "current".to_string(),
            "deepseek-ai/DeepSeek-V4.1-Flash-1017".to_string(),
        ];

        let mut context_window = max_context.tokens();
        let (resolved_host, resolved_port, base_url, base_v1, local_bridge) = if remote {
            let base_v1 = format!("{remote_base}/v1");
            if remote_banner == RemoteBanner::Show {
                print_inline_banner(
                    &format!("{caller_label} · remote inference (no local model loaded)"),
                    &[("Endpoint".into(), base_v1.clone())],
                    Color::Cyan,
                );
            }
            let cat_agent = ureq::AgentBuilder::new()
                .timeout(Duration::from_secs(5))
                .build();
            let catalog: Value = cat_agent
                .get(&format!("{base_v1}/models"))
                .call()
                .with_context(|| format!("GET {base_v1}/models failed"))?
                .into_json()?;
            if let Some(models) = catalog.get("data").and_then(Value::as_array) {
                model_ids = models
                    .iter()
                    .filter_map(|entry| entry.get("id").and_then(Value::as_str).map(str::to_owned))
                    .collect();
                if let Some(len) = models
                    .iter()
                    .find(|entry| entry.get("id").and_then(Value::as_str) == Some(model))
                    .or_else(|| models.first())
                    .and_then(|entry| entry.get("max_model_len").and_then(Value::as_u64))
                {
                    context_window = nums::len_usize(len);
                }
            }
            (connect_host, port, remote_base, base_v1, None)
        } else {
            if !model_ids.contains(&model.to_string()) {
                bail!(
                    "unknown local model {model:?}; expected {}",
                    model_ids.join(" or ")
                );
            }
            let title = if placement == Placement::ForceLocal {
                format!("ds {caller_label} · in-process inference (--local)")
            } else {
                format!("ds {caller_label} · no healthy remote server; loading in-process")
            };
            let (server, bound_addr, _boot_s, _stats_rx, _metrics) = boot_local_server(
                &title,
                "127.0.0.1",
                0,
                mode,
                max_num_seqs,
                max_context.tokens(),
                1,
                None,
            )?;
            let bound_port = bound_addr.port();
            let base = format!("http://127.0.0.1:{bound_port}");
            let base_v1 = format!("{base}/v1");
            (
                "127.0.0.1".to_string(),
                bound_port,
                base,
                base_v1,
                Some(server),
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
            context_window,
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
    fn run_child(
        mut self,
        program: &str,
        args: &[String],
        model: &str,
        launch: ChildLaunch,
    ) -> Result<std::process::ExitStatus> {
        let envs = self.env_pairs(model);

        #[cfg(unix)]
        if launch == ChildLaunch::ExecWhenRemote && self.local_bridge.is_none() {
            use std::os::unix::process::CommandExt;
            let mut cmd = std::process::Command::new(program);
            cmd.args(args);
            for (k, v) in &envs {
                cmd.env(k, v);
            }
            let err = cmd.exec();
            return Err(err).with_context(|| format!("failed to exec `{program}`"));
        }

        let mut cmd = std::process::Command::new(program);
        cmd.args(args)
            .stdin(Stdio::inherit())
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit());
        for (k, v) in &envs {
            cmd.env(k, v);
        }

        let bridge = self.local_bridge.take();
        #[cfg(unix)]
        unix_signals::ignore_sigint_for_child();
        let mut child = cmd
            .spawn()
            .with_context(|| format!("failed to launch `{program}`"))?;
        let status = child
            .wait()
            .with_context(|| format!("failed waiting for `{program}`"));
        #[cfg(unix)]
        unix_signals::restore_default_sigint();

        if let Some(srv) = bridge {
            srv.shutdown_and_join();
        }
        status
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "takes the ds exec clap arguments one by one"
)]
fn cmd_exec(
    host: &str,
    port: u16,
    placement: Placement,
    mode: EngineMode,
    max_num_seqs: usize,
    max_context: ContextArg,
    model: &str,
    command: &[String],
) -> Result<()> {
    let (program, args) = command
        .split_first()
        .ok_or_else(|| anyhow::anyhow!("ds exec requires a command to execute"))?;

    let ep = SessionEndpoint::resolve_or_boot(
        "exec",
        host,
        port,
        placement,
        mode,
        max_num_seqs,
        max_context,
        model,
        RemoteBanner::Hide,
    )?;

    let status = ep.run_child(program, args, model, ChildLaunch::ExecWhenRemote)?;
    if !status.success() {
        std::process::exit(status.code().unwrap_or(1));
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "takes the ds pi clap arguments one by one"
)]
fn cmd_pi(
    host: &str,
    port: u16,
    placement: Placement,
    mode: EngineMode,
    max_num_seqs: usize,
    max_context: ContextArg,
    model: &str,
    pi_bin: &str,
    pi_args: Vec<String>,
) -> Result<()> {
    let ep = SessionEndpoint::resolve_or_boot(
        "pi",
        host,
        port,
        placement,
        mode,
        max_num_seqs,
        max_context,
        model,
        RemoteBanner::Show,
    )?;

    let ext_path = std::env::temp_dir().join(format!(
        "ds-pi-provider-{}-{}.mjs",
        std::process::id(),
        ep.port
    ));
    let ext_src = build_pi_provider_extension(&ep.base_v1, &ep.model_ids, ep.context_window);
    std::fs::write(&ext_path, ext_src).with_context(|| {
        format!(
            "failed to write Pi provider extension {}",
            ext_path.display()
        )
    })?;
    let ext_guard = TempFileGuard(ext_path.clone());

    print_inline_banner(
        "Launching Pi on Local DeepSeek-V4.1-Flash",
        &[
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
        model.to_string(),
        "--api-key".to_string(),
        "ds-local".to_string(),
    ];
    full_args.extend(pi_args);

    let status = ep
        .run_child(pi_bin, &full_args, model, ChildLaunch::Spawn)
        .with_context(|| {
            format!("failed to launch `{pi_bin}` (override with --pi-bin or DS_PI_BIN)")
        })?;
    drop(ext_guard);

    if !status.success() {
        std::process::exit(status.code().unwrap_or(1));
    }
    Ok(())
}

fn connect_or_boot(
    url: Option<&str>,
    port: u16,
    placement: Placement,
    mode: EngineMode,
) -> Result<Backend> {
    if placement == Placement::ReuseHealthy {
        let base_url = url
            .map_or_else(|| format!("http://127.0.0.1:{port}"), str::to_owned)
            .trim_end_matches('/')
            .to_string();
        let probe = ureq::AgentBuilder::new()
            .timeout(Duration::from_millis(350))
            .build();
        let health_ok = probe
            .get(&format!("{base_url}/health"))
            .call()
            .is_ok_and(|r| r.status() == 200);
        if health_ok || url.is_some() {
            if !health_ok {
                bail!("server at {base_url} did not respond to /health");
            }
            let agent = ureq::AgentBuilder::new()
                .timeout_read(Duration::from_secs(600))
                .build();
            print_inline_banner(
                "Remote inference · no model loaded in this process",
                &[("Endpoint".into(), base_url.clone())],
                Color::Cyan,
            );
            return Ok(Backend::Remote { base_url, agent });
        }
    }

    let model_dir = prepare_local_model(mode)?;
    let startup = StartupSequence::start(
        "ds · DeepSeek-V4.1-Flash-1017",
        if placement == Placement::ForceLocal {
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
        ds_config::hw::DEFAULT_CONCURRENT_SLOTS,
        Some(tokenizer.clone()),
        |phase| startup.phase(phase),
    ) {
        Ok(e) => e,
        Err(e) => {
            startup.fail(&e.to_string());
            return Err(e);
        }
    };

    let _ = startup.finish(Some("In-process engine ready"));
    Ok(Backend::Local {
        engine,
        tokenizer,
        arena: BumpArena::new(4 * 1024 * 1024),
    })
}

fn run_turn(
    backend: &mut Backend,
    history: &[ChatTurn],
    system: Option<&str>,
    max_tokens: Option<usize>,
    temperature: f32,
    thinking: Thinking,
) -> Result<TurnResult> {
    match backend {
        Backend::Remote { base_url, agent } => run_turn_remote(
            agent,
            base_url,
            history,
            system,
            max_tokens,
            temperature,
            thinking,
        ),
        Backend::Local {
            engine,
            tokenizer,
            arena,
        } => run_turn_local(
            engine,
            tokenizer,
            arena,
            history,
            system,
            max_tokens,
            temperature,
            thinking,
        ),
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "one request plus its SSE read loop; splitting would scatter the stream state"
)]
fn run_turn_remote(
    agent: &ureq::Agent,
    base_url: &str,
    history: &[ChatTurn],
    system: Option<&str>,
    max_tokens: Option<usize>,
    temperature: f32,
    thinking: Thinking,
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
        "reasoning": { "effort": if thinking.enabled() { "medium" } else { "none" } }
    });
    if let Some(n) = max_tokens {
        body["max_output_tokens"] = json!(n);
    }
    if let Some(sys) = system {
        body["instructions"] = json!(sys);
    }

    let resp = match agent
        .post(&format!("{base_url}/v1/responses"))
        .send_json(&body)
    {
        Ok(r) => r,
        Err(ureq::Error::Status(code, r)) => {
            let text = r.into_string().unwrap_or_default();
            bail!("HTTP {code}: {text}");
        }
        Err(e) => {
            return Err(e).with_context(|| format!("POST {base_url}/v1/responses failed"));
        }
    };

    let mut printer = StreamPrinter::new(thinking.display());
    StreamPrinter::print_header(base_url);

    let mut answer_acc = String::new();
    let mut prompt_tokens = 0usize;
    let mut output_tokens = 0usize;
    let mut cache_usage = None;
    let mut cur_event = String::new();

    let reader = BufReader::new(resp.into_reader());
    for line_res in reader.lines() {
        let line = line_res?;
        let line = line.trim_end_matches('\r');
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
            let ev_type = if cur_event.is_empty() {
                v.get("type").and_then(|t| t.as_str()).unwrap_or("")
            } else {
                cur_event.as_str()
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
                            u.get("input_tokens").and_then(serde_json::Value::as_u64).map_or(0, nums::len_usize);
                        output_tokens =
                            u.get("output_tokens").and_then(serde_json::Value::as_u64).map_or(0, nums::len_usize);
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

    printer.finish(prompt_tokens, output_tokens, cache_usage);
    Ok(TurnResult {
        answer: answer_acc,
        cache: cache_usage,
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "borrows the local backend's separate parts plus the turn settings"
)]
#[expect(
    clippy::too_many_lines,
    reason = "one request plus its event loop; splitting would scatter the stream state"
)]
fn run_turn_local(
    engine: &EngineHandle,
    tokenizer: &DeepSeekTokenizer,
    arena: &mut BumpArena,
    history: &[ChatTurn],
    system: Option<&str>,
    max_tokens: Option<usize>,
    temperature: f32,
    thinking: Thinking,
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
        instructions: system.map(std::string::ToString::to_string),
        input: ResponsesInput::Items(items),
        tools: Vec::new(),
        tool_choice: None,
        parallel_tool_calls: true,
        reasoning: Some(ResponsesReasoning {
            effort: Some(if thinking.enabled() { "medium" } else { "none" }.to_string()),
            summary: None,
        }),
        thinking_token_budget: None,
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

    let prompt = render_deepseek_v41_prompt(&req, arena);
    let thinking_enabled = prompt.thinking_enabled;
    let prompt_tokens = tokenizer.encode_prompt(prompt.text.as_str(), &prompt.data)?;
    let prompt_len = prompt_tokens.len();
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
        thinking_budget: None,
        images: Vec::new(),
    };

    let rx = engine.submit(gen_req)?;
    let mut decoder = tokenizer.incremental_decoder();
    let mut parser = DeepSeekV41OutputParser::new(thinking_enabled);
    let mut printer = StreamPrinter::new(thinking.display());
    StreamPrinter::print_header(&format!("in-process ({:?})", engine.mode()));

    let mut answer_acc = String::new();
    let mut out_toks = 0usize;
    let mut cache_usage = None;
    let mut parsed_events: Vec<ParsedEvent> = Vec::with_capacity(8);

    while let Ok(ev) = rx.recv() {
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
                        ParsedEvent::ToolCall { .. } => {}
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
                        ParsedEvent::ToolCall { .. } => {}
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
