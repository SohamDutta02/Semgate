//! `semgate-proxy`: run the Semgate proxy.
//!
//! ```text
//! semgate-proxy --config semgate.toml
//! semgate-proxy --upstream http://localhost:8000      # no config file needed
//! ```

use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use clap::Parser;
use semgate_proxy::{AppState, Config, router, system_clock};
use tracing_subscriber::EnvFilter;

/// Semgate: verified response reuse for LLM serving.
#[derive(Parser)]
#[command(version, about)]
struct Cli {
    /// Path to the TOML configuration file.
    #[arg(short, long)]
    config: Option<PathBuf>,
    /// Upstream base URL. Overrides the config file; enough on its own.
    #[arg(long)]
    upstream: Option<String>,
    /// Address to listen on. Overrides the config file.
    #[arg(long)]
    listen: Option<SocketAddr>,
}

#[tokio::main]
async fn main() -> ExitCode {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();
    match run(Cli::parse()).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("error: {message}");
            ExitCode::FAILURE
        }
    }
}

async fn run(cli: Cli) -> Result<(), String> {
    let mut config = match (&cli.config, &cli.upstream) {
        (Some(path), _) => {
            let text = std::fs::read_to_string(path)
                .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
            Config::from_toml(&text).map_err(|e| format!("{}: {e}", path.display()))?
        }
        (None, Some(upstream)) => Config::for_upstream(upstream),
        (None, None) => return Err("pass --config <file> or --upstream <url>".to_owned()),
    };
    if let Some(upstream) = cli.upstream {
        config.upstream.base_url = upstream;
    }
    if let Some(listen) = cli.listen {
        config.server.listen = listen;
    }

    let state = AppState::new(&config, system_clock()).map_err(|e| e.to_string())?;
    let app = router(Arc::new(state), config.server.max_request_bytes);
    let listener = tokio::net::TcpListener::bind(config.server.listen)
        .await
        .map_err(|e| format!("cannot listen on {}: {e}", config.server.listen))?;
    tracing::info!(
        listen = %config.server.listen,
        upstream = %config.upstream_base(),
        auth = ?config.auth.mode,
        cache = config.cache.enabled,
        "semgate-proxy started"
    );
    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await
        .map_err(|e| format!("server error: {e}"))
}
