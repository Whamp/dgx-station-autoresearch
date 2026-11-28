use std::net::SocketAddr;
use std::sync::Arc;

use anyhow::Result;
use clap::{Parser, ValueEnum};
use ds_arena::ArenaPool;
use ds_engine::{EngineHandle, EngineMode};
use ds_frontend::DeepSeekTokenizer;
use ds_server::{AppState, build_router};
use tracing::info;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum EngineArg {
    Gb300,
    Probe,
    Mock,
}

#[derive(Debug, Parser)]
#[command(
    name = "ds-server",
    about = "DeepSeek-V4.1-Flash-1017 OpenAI Responses API server (DGX Station GB300)"
)]
struct Args {
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    #[arg(short = 'p', long, default_value_t = 8000)]
    port: u16,
    #[arg(long, value_enum, default_value_t = EngineArg::Gb300)]
    engine: EngineArg,
    #[arg(long, default_value_t = 24)]
    max_num_seqs: usize,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .init();

    let args = Args::parse();
    let model_dir = ds_config::require_model_dir()?;
    let mode = match args.engine {
        EngineArg::Gb300 => EngineMode::Gb300Full,
        EngineArg::Probe => EngineMode::Gb300Probe,
        EngineArg::Mock => EngineMode::Mock,
    };

    let tokenizer = DeepSeekTokenizer::from_model_dir(&model_dir)?;
    let engine = EngineHandle::spawn(mode, model_dir, args.max_num_seqs, Some(tokenizer.clone()))?;

    // Pool of 4 MiB bump arenas for zero-churn direct DeepSeek-V4.1 prompt formatting
    let arenas = ArenaPool::new(4 * 1024 * 1024, args.max_num_seqs.min(32), 64);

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
    let addr: SocketAddr = format!("{}:{}", args.host, args.port).parse()?;
    let listener = tokio::net::TcpListener::bind(addr).await?;
    info!(%addr, ?mode, "ds-server listening on OpenAI Responses API (/v1/responses)");
    axum::serve(listener, app).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_path_override_is_not_a_cli_option() {
        let error = Args::try_parse_from(["ds-server", "--model-dir", "/tmp/model"]).unwrap_err();
        assert_eq!(error.kind(), clap::error::ErrorKind::UnknownArgument);
    }
}
