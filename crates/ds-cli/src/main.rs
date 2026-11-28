//! `ds` — DeepSeek-V4.1-Flash-1017 CLI for NVIDIA DGX Station GB300.
//!
//! Subcommands:
//! - `ds serve`               Start the OpenAI Responses API HTTP/SSE server (default port 8000, `-p/--port`)
//! - `ds pi [-- <pi-args>]`   Reuse a localhost engine or load one in-process; --local forces in-process loading
//! - `ds query "text"`        Stream a query; reuse localhost:8000 or load in-process (--local to force)
//! - `ds chat ["first"]`      Interactive chat; reuse localhost:8000 or load once in-process (--local to force)

mod ui;

use std::io::{self, BufRead};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand, ValueEnum};
use ds_arena::{ArenaPool, BumpArena};
use ds_engine::{EngineHandle, EngineMode, GenerationRequest, StreamEvent};
use ds_frontend::{
    DeepSeekTokenizer, DeepSeekV41OutputParser, ParsedEvent, ResponseInputItem,
    ResponseMessageContent, ResponsesInput, ResponsesReasoning, ResponsesRequest,
    format_deepseek_v41_prompt,
};
use ds_server::{AppState, build_router};
use futures::StreamExt;
use ratatui::style::Color;
use serde_json::{Value, json};
use ui::{StartupSequence, StreamPrinter, print_chat_prompt, print_inline_banner};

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
        #[arg(short = 'p', long, default_value_t = 8000)]
        port: u16,
        #[arg(long, value_enum, default_value_t = EngineArg::Gb300)]
        engine: EngineArg,
        #[arg(long)]
        model_dir: Option<PathBuf>,
        #[arg(long, default_value_t = 16)]
        max_num_seqs: usize,
    },

    /// Launch Pi using localhost:8000 if available, or an in-process engine (--local to force).
    Pi {
        /// Host of an existing server to reuse.
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// Port of an existing server to reuse (0 = always load in-process).
        #[arg(short = 'p', long, default_value_t = 8000)]
        port: u16,
        /// Always load the model in-process, even if a server is running.
        #[arg(long, alias = "new-server", default_value_t = false)]
        local: bool,
        #[arg(long, value_enum, default_value_t = EngineArg::Gb300)]
        engine: EngineArg,
        #[arg(long)]
        model_dir: Option<PathBuf>,
        #[arg(long, default_value_t = 16)]
        max_num_seqs: usize,
        /// Model ID served by `/v1/models` to select in `pi`.
        #[arg(long, default_value = "current")]
        model: String,
        /// Path or binary name of the `pi` CLI.
        #[arg(long, env = "DS_PI_BIN", default_value = "pi")]
        pi_bin: String,
        /// Extra arguments passed directly through to `pi` (use `--` before flags like `-p`).
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        pi_args: Vec<String>,
    },

    /// Stream a query using localhost:8000 if available, or load in-process (--local to force).
    Query {
        /// Prompt text (multiple words allowed without extra quoting).
        #[arg(required = true)]
        text: Vec<String>,
        #[arg(short = 'p', long, default_value_t = 8000)]
        port: u16,
        /// Explicit server base URL (e.g. http://127.0.0.1:8001).
        #[arg(long)]
        url: Option<String>,
        /// Force running the engine locally in-process instead of connecting to a server.
        #[arg(long, default_value_t = false, conflicts_with = "url")]
        local: bool,
        #[arg(long, value_enum, default_value_t = EngineArg::Gb300)]
        engine: EngineArg,
        #[arg(long)]
        model_dir: Option<PathBuf>,
        #[arg(short = 'm', long, default_value_t = 1024)]
        max_tokens: usize,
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

    /// Chat using localhost:8000 if available, or load once in-process (--local to force).
    Chat {
        /// Optional initial message to send immediately.
        first_query: Vec<String>,
        #[arg(short = 'p', long, default_value_t = 8000)]
        port: u16,
        /// Explicit server base URL (e.g. http://127.0.0.1:8001).
        #[arg(long)]
        url: Option<String>,
        /// Force running the engine locally in-process instead of connecting to a server.
        #[arg(long, default_value_t = false, conflicts_with = "url")]
        local: bool,
        #[arg(long, value_enum, default_value_t = EngineArg::Gb300)]
        engine: EngineArg,
        #[arg(long)]
        model_dir: Option<PathBuf>,
        #[arg(short = 'm', long, default_value_t = 2048)]
        max_tokens: usize,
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

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Command::Serve {
            host,
            port,
            engine,
            model_dir,
            max_num_seqs,
        } => {
            // Keep logs quiet during the startup UI unless RUST_LOG is explicitly set
            if std::env::var("RUST_LOG").is_ok() {
                tracing_subscriber::fmt()
                    .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
                    .init();
            }
            cmd_serve(host, port, engine.into(), model_dir, max_num_seqs).await
        }
        Command::Pi {
            host,
            port,
            local,
            engine,
            model_dir,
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
                model_dir,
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
            model_dir,
            max_tokens,
            temperature,
            no_think,
            hide_think,
            system,
        } => {
            let prompt = text.join(" ");
            let mut backend = connect_or_boot(url, port, local, engine.into(), model_dir).await?;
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
            model_dir,
            max_tokens,
            temperature,
            no_think,
            hide_think,
            system,
        } => {
            let mut backend = connect_or_boot(url, port, local, engine.into(), model_dir).await?;
            let target = match &backend {
                Backend::Remote { base_url, .. } => format!("remote · {base_url}"),
                Backend::Local { engine, .. } => format!("in-process · {:?}", engine.mode),
            };
            let mut thinking = !no_think;
            let mut show_think = !hide_think && !no_think;

            print_inline_banner(
                "DeepSeek-V4.1-Flash Chat",
                vec![
                    ("Backend".into(), target),
                    (
                        "Controls".into(),
                        "/think (toggle)  /clear (reset)  /quit or Ctrl-D".into(),
                    ),
                ],
                Color::Cyan,
            );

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
                if !reply.is_empty() {
                    history.push(ChatTurn {
                        role: "assistant",
                        text: reply,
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
                    "/think" => {
                        thinking = !thinking;
                        show_think = thinking && !hide_think;
                        eprintln!(
                            "  ◆ thinking mode: {}",
                            if thinking { "on" } else { "off" }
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
                    show_think,
                )
                .await
                {
                    Ok(reply) => {
                        if !reply.is_empty() {
                            history.push(ChatTurn {
                                role: "assistant",
                                text: reply,
                            });
                        }
                    }
                    Err(e) => {
                        history.pop();
                        eprintln!("\n✗ error: {e}");
                    }
                }
            }
            Ok(())
        }
    }
}

async fn boot_local_server(
    title: &str,
    host: &str,
    port: u16,
    mode: EngineMode,
    model_dir: Option<PathBuf>,
    max_num_seqs: usize,
) -> Result<(tokio::net::TcpListener, axum::Router, SocketAddr, f64)> {
    let model_dir = model_dir.unwrap_or_else(ds_config::default_model_dir);
    let startup = StartupSequence::start(
        title,
        format!("DGX Station GB300 SM103 · mode={mode:?} · port={port}"),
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

    startup.phase(format!("Binding OpenAI Responses API on http://{host}:{port}"));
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
    let addr: SocketAddr = format!("{host}:{port}").parse()?;
    let listener = match tokio::net::TcpListener::bind(addr).await {
        Ok(l) => l,
        Err(e) => {
            startup.fail(&format!("failed to bind {addr}: {e}"));
            return Err(e.into());
        }
    };
    let bound_addr = listener.local_addr()?;

    let total_s = startup.finish(Some(&format!(
        "Ready on http://{bound_addr}/v1/responses"
    )));
    Ok((listener, app, bound_addr, total_s))
}

async fn cmd_serve(
    host: String,
    port: u16,
    mode: EngineMode,
    model_dir: Option<PathBuf>,
    max_num_seqs: usize,
) -> Result<()> {
    let (listener, app, addr, total_s) = boot_local_server(
        "ds serve · DeepSeek-V4.1-Flash-1017",
        &host,
        port,
        mode,
        model_dir,
        max_num_seqs,
    )
    .await?;

    print_inline_banner(
        "DeepSeek-V4.1-Flash Server Ready",
        vec![
            ("Endpoint".into(), format!("http://{addr}/v1/responses")),
            ("Models".into(), "current · deepseek-ai/DeepSeek-V4.1-Flash-1017".into()),
            ("Engine".into(), format!("{mode:?} · max_seqs={max_num_seqs} · boot={total_s:.1}s")),
            ("Quick try".into(), format!("ds query -p {} \"Write a Rust ring buffer\"", addr.port())),
        ],
        Color::LightGreen,
    );

    axum::serve(listener, app).await?;
    Ok(())
}

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn build_pi_provider_extension(base_url: &str, model_ids: &[String]) -> String {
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
                    "top_p": 0.95,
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

    let cfg = json!({
        "baseUrl": base_url,
        "apiKey": "ds-local",
        "api": "openai-responses",
        "models": models_json,
    });
    let cfg_str = serde_json::to_string_pretty(&cfg).unwrap_or_else(|_| "{}".to_string());
    format!(
        "// Auto-generated by `ds pi` — connects Pi to the selected DeepSeek engine.\nexport default function (pi) {{\n  pi.registerProvider(\"ds\", {cfg_str});\n}}\n"
    )
}

// Abort the private transport on every exit path, including setup/wait failures.
struct PiBridgeTask(tokio::task::JoinHandle<()>);

impl Drop for PiBridgeTask {
    fn drop(&mut self) {
        self.0.abort();
    }
}

#[allow(clippy::too_many_arguments)]
async fn cmd_pi(
    host: String,
    port: u16,
    force_local: bool,
    mode: EngineMode,
    model_dir: Option<PathBuf>,
    max_num_seqs: usize,
    model: String,
    pi_bin: String,
    pi_args: Vec<String>,
) -> Result<()> {
    let connect_host = if host == "0.0.0.0" || host == "::" {
        "127.0.0.1"
    } else {
        &host
    };
    let remote_base = format!("http://{connect_host}:{port}");
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(5))
        .build()?;
    // --local must not even probe the remote endpoint.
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
    // Bind but do not serve yet: setup failures simply drop the owned engine.
    let (base_v1, local_bridge) = if remote {
        let base_v1 = format!("{remote_base}/v1");
        print_inline_banner(
            "Pi · remote inference (no local model loaded)",
            vec![("Endpoint".into(), base_v1.clone())],
            Color::Cyan,
        );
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
                .filter_map(|entry| entry.get("id").and_then(Value::as_str).map(str::to_owned))
                .collect();
        }
        (base_v1, None)
    } else {
        if !model_ids.contains(&model) {
            bail!(
                "unknown local model {model:?}; expected {}",
                model_ids.join(" or ")
            );
        }
        let title = if force_local {
            "ds pi · in-process inference (--local)"
        } else {
            "ds pi · no healthy remote server; loading in-process"
        };
        // Pi runs separately, so its in-process engine needs a session-only
        // transport. An ephemeral loopback port cannot collide with :8000.
        let (listener, app, bound_addr, _boot_s) =
            boot_local_server(title, "127.0.0.1", 0, mode, model_dir, max_num_seqs).await?;
        (format!("http://{bound_addr}/v1"), Some((listener, app)))
    };
    if !model_ids.contains(&model) {
        bail!("model {model:?} is not advertised by {base_v1}/models");
    }

    let ext_path = std::env::temp_dir().join(format!(
        "ds-pi-provider-{}-{}.mjs",
        std::process::id(),
        base_v1
            .rsplit(':')
            .next()
            .unwrap_or("local")
            .replace('/', "-")
    ));
    let ext_src = build_pi_provider_extension(&base_v1, &model_ids);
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
                if remote {
                    "remote · existing server".into()
                } else {
                    format!("in-process · {mode:?}")
                },
            ),
            (
                "Pi bridge".into(),
                format!(
                    "{base_v1} ({})",
                    if remote {
                        "remote"
                    } else {
                        "private, session-only"
                    }
                ),
            ),
            ("Model".into(), format!("ds/{model}")),
            ("Catalog".into(), model_ids.join(" · ")),
        ],
        Color::Cyan,
    );

    let mut cmd = tokio::process::Command::new(&pi_bin);
    cmd.arg("-e")
        .arg(&ext_path)
        .arg("--provider")
        .arg("ds")
        .arg("--model")
        .arg(&model)
        .arg("--api-key")
        .arg("ds-local")
        .args(&pi_args)
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .kill_on_drop(true);

    let mut bridge_task = local_bridge.map(|(listener, app)| {
        let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();
        let task = PiBridgeTask(tokio::spawn(async move {
            if let Err(error) = axum::serve(listener, app)
                .with_graceful_shutdown(async move {
                    let _ = shutdown_rx.await;
                })
                .await
            {
                tracing::error!(%error, "private Pi bridge failed");
            }
        }));
        (shutdown_tx, task)
    });

    let mut child = cmd.spawn().with_context(|| {
        format!("failed to launch `{pi_bin}` (override with --pi-bin or DS_PI_BIN)")
    })?;

    // Keep the in-process engine and its private transport alive until Pi exits.
    // Swallow Ctrl-C in the wrapper so `pi` can handle SIGINT and restore the terminal cleanly.
    let status = loop {
        tokio::select! {
            res = child.wait() => break res.context("failed waiting for pi")?,
            _ = tokio::signal::ctrl_c() => {}
        }
    };

    if let Some((shutdown_tx, mut task)) = bridge_task.take() {
        let _ = shutdown_tx.send(());
        let _ = tokio::time::timeout(Duration::from_secs(2), &mut task.0).await;
    }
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
    model_dir: Option<PathBuf>,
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
    let model_dir = model_dir.unwrap_or_else(ds_config::default_model_dir);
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
    max_tokens: usize,
    temperature: f32,
    thinking: bool,
    show_thinking: bool,
) -> Result<String> {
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
    max_tokens: usize,
    temperature: f32,
    thinking: bool,
    show_thinking: bool,
) -> Result<String> {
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
        "max_output_tokens": max_tokens,
        "temperature": temperature,
        "reasoning": { "effort": if thinking { "medium" } else { "none" } }
    });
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
    let mut cached_tokens = 0usize;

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
                            prompt_tokens = u
                                .get("input_tokens")
                                .and_then(|x| x.as_u64())
                                .unwrap_or(0) as usize;
                            output_tokens = u
                                .get("output_tokens")
                                .and_then(|x| x.as_u64())
                                .unwrap_or(0) as usize;
                            cached_tokens = u
                                .pointer("/input_tokens_details/cached_tokens")
                                .and_then(|x| x.as_u64())
                                .unwrap_or(0) as usize;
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

    printer.finish(prompt_tokens, output_tokens, cached_tokens);
    Ok(answer_acc)
}

#[allow(clippy::too_many_arguments)]
async fn run_turn_local(
    engine: &EngineHandle,
    tokenizer: &DeepSeekTokenizer,
    arena: &mut BumpArena,
    history: &[ChatTurn],
    system: Option<&str>,
    max_tokens: usize,
    temperature: f32,
    thinking: bool,
    show_thinking: bool,
) -> Result<String> {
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
        max_output_tokens: Some(max_tokens),
        temperature: Some(temperature),
        top_p: Some(0.95),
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

    let gen_req = GenerationRequest {
        request_id: "cli-local".to_string(),
        prompt_tokens,
        max_output_tokens: max_tokens,
        temperature,
        ignore_eos: false,
        has_tools: false,
        thinking_enabled,
    };

    let mut rx = engine.submit(gen_req)?;
    let mut decoder = tokenizer.incremental_decoder();
    let mut parser = DeepSeekV41OutputParser::new(thinking_enabled);
    let mut printer = StreamPrinter::new(show_thinking);
    printer.print_header(&format!("in-process ({:?})", engine.mode));

    let mut answer_acc = String::new();
    let mut out_toks = 0usize;
    let mut cached_toks = 0usize;
    let mut parsed_events: Vec<ParsedEvent> = Vec::with_capacity(8);

    while let Some(ev) = rx.recv().await {
        match ev {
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
                output_tokens,
                cached_tokens,
                ..
            } => {
                out_toks = output_tokens;
                cached_toks = cached_tokens;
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

    printer.finish(prompt_len, out_toks, cached_toks);
    Ok(answer_acc)
}
