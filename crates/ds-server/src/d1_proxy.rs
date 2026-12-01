//! Lazy-spawned `ds-d1` sidecar proxy on RTX PRO 2000 Blackwell.
//!
//! - Zero RTX 2000 VRAM used until the first `POST /v1/decisions`, `/v1/systemone`,
//!   or `/v1/decisions/batch` request arrives.
//! - Spawns `ds-d1` as an isolated RTX-only OS process (`CUDA_VISIBLE_DEVICES=RTX2000_UUID`,
//!   `CUDA_DEVICE_MODALITY` removed) — never mixes GB300 ATS and RTX 2000 HMM.
//! - Passes `--idle-timeout-secs 900` (15 minutes) so `ds-d1` automatically unloads
//!   and releases 100% of RTX 2000 VRAM when idle, and transparently re-spawns on demand.
//! - Once running, forwards requests directly over native Monoio `io_uring` `TcpStream`
//!   (zero per-request OS thread spawn).

use std::io::{Read, Write};
use std::net::TcpStream as StdTcpStream;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use monoio::io::{AsyncReadRent, AsyncWriteRentExt};
use monoio::net::TcpStream as MonoioTcpStream;
use tracing::info;

use crate::http::HttpResponse;
use crate::{DispatchResult, error_response};

const D1_SIDECAR_HOST: &str = "127.0.0.1";
const D1_SIDECAR_PORT: u16 = 18003;
const D1_IDLE_TIMEOUT_SECS: u64 = 900; // 15 minutes
const RTX2000_UUID: &str = "GPU-286193ac-34a5-bcf6-1b1d-516e184c0e00";

struct D1Sidecar {
    child: Mutex<Option<Child>>,
}

impl D1Sidecar {
    fn global() -> &'static Self {
        static SIDECAR: OnceLock<D1Sidecar> = OnceLock::new();
        SIDECAR.get_or_init(|| D1Sidecar {
            child: Mutex::new(None),
        })
    }

    fn resolve_ds_d1_binary() -> Result<PathBuf> {
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                let sibling = dir.join("ds-d1");
                if sibling.is_file() {
                    return Ok(sibling);
                }
            }
        }
        let fallback = PathBuf::from("./target/release/ds-d1");
        if fallback.is_file() {
            return Ok(fallback);
        }
        bail!(
            "ds-d1 binary not found next to ds or at ./target/release/ds-d1 (run: cargo build --release -p d1-decision)"
        );
    }

    fn is_child_alive(&self) -> bool {
        let mut guard = self.child.lock().unwrap();
        if let Some(ch) = guard.as_mut() {
            if matches!(ch.try_wait(), Ok(None)) {
                return true;
            }
            let _ = ch.wait();
            *guard = None;
        }
        false
    }

    fn ensure_running(&self) -> Result<()> {
        let mut guard = self.child.lock().unwrap();
        if let Some(ch) = guard.as_mut() {
            if matches!(ch.try_wait(), Ok(None)) {
                return Ok(());
            }
            let _ = ch.wait();
            *guard = None;
        }

        // If an external ds-d1 is already healthy on the sidecar port, reuse it.
        if probe_health() {
            return Ok(());
        }

        let bin = Self::resolve_ds_d1_binary()?;
        info!(
            bin = %bin.display(),
            port = D1_SIDECAR_PORT,
            idle_timeout_secs = D1_IDLE_TIMEOUT_SECS,
            "lazy-spawning ds-d1 sidecar on RTX PRO 2000 Blackwell"
        );
        let child = Command::new(&bin)
            .args([
                "--host",
                D1_SIDECAR_HOST,
                "--port",
                &D1_SIDECAR_PORT.to_string(),
                "--idle-timeout-secs",
                &D1_IDLE_TIMEOUT_SECS.to_string(),
            ])
            .env_remove("CUDA_DEVICE_MODALITY")
            .env("CUDA_VISIBLE_DEVICES", RTX2000_UUID)
            .stdin(Stdio::null())
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit())
            .spawn()
            .with_context(|| format!("spawn {}", bin.display()))?;
        *guard = Some(child);

        let deadline = Instant::now() + Duration::from_secs(20);
        while Instant::now() < deadline {
            if probe_health() {
                return Ok(());
            }
            if let Some(ch) = guard.as_mut() {
                if let Ok(Some(status)) = ch.try_wait() {
                    *guard = None;
                    bail!("ds-d1 exited during startup with status {status}");
                }
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        bail!(
            "timed out waiting for ds-d1 sidecar /health on {D1_SIDECAR_HOST}:{D1_SIDECAR_PORT}"
        );
    }

    fn shutdown(&self) {
        let mut guard = self.child.lock().unwrap();
        if let Some(mut ch) = guard.take() {
            let _ = ch.kill();
            let _ = ch.wait();
        }
    }
}

/// Cleanly terminate any lazily spawned `ds-d1` sidecar child on server exit/reload.
pub fn shutdown_d1_sidecar() {
    D1Sidecar::global().shutdown();
}

fn probe_health() -> bool {
    let addr = format!("{D1_SIDECAR_HOST}:{D1_SIDECAR_PORT}");
    let Ok(mut stream) = StdTcpStream::connect(&addr) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
    if stream
        .write_all(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
        .is_err()
    {
        return false;
    }
    let mut buf = [0u8; 64];
    match stream.read(&mut buf) {
        Ok(n) if n > 12 => buf[..n].starts_with(b"HTTP/1.1 200"),
        _ => false,
    }
}

async fn forward_over_monoio(path: &str, body: &[u8]) -> Result<(u16, Vec<u8>)> {
    let addr = format!("{D1_SIDECAR_HOST}:{D1_SIDECAR_PORT}");
    let mut stream = MonoioTcpStream::connect(&addr)
        .await
        .with_context(|| format!("connect {addr}"))?;
    let _ = stream.set_nodelay(true);

    let mut req = Vec::with_capacity(body.len() + 160);
    {
        use std::io::Write as _;
        let _ = write!(
            &mut req,
            "POST {path} HTTP/1.1\r\n\
Host: {addr}\r\n\
Content-Type: application/json\r\n\
Content-Length: {}\r\n\
Connection: close\r\n\r\n",
            body.len()
        );
    }
    req.extend_from_slice(body);
    let (res, _) = stream.write_all(req).await;
    res.context("write request to ds-d1")?;

    let mut raw = Vec::with_capacity(4096);
    let mut chunk = vec![0u8; 4096];
    loop {
        let (r, returned) = stream.read(chunk).await;
        chunk = returned;
        match r {
            Ok(0) => break,
            Ok(n) => raw.extend_from_slice(&chunk[..n]),
            Err(e) => return Err(e).context("read response from ds-d1"),
        }
    }

    let hdr_end = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| anyhow::anyhow!("malformed HTTP response from ds-d1"))?;
    let status_line = std::str::from_utf8(&raw[..hdr_end])
        .unwrap_or("")
        .lines()
        .next()
        .unwrap_or("");
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(502);
    Ok((status, raw[hdr_end + 4..].to_vec()))
}

pub(crate) async fn forward_decision_route(path: &str, body: Vec<u8>) -> DispatchResult {
    // Fast path: if sidecar is already alive, forward directly on Monoio io_uring (0 threads spawned!).
    if !D1Sidecar::global().is_child_alive() {
        let (tx, rx) = flume::bounded(1);
        std::thread::spawn(move || {
            let _ = tx.send(D1Sidecar::global().ensure_running());
        });
        match rx.recv_async().await {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                return DispatchResult::Response(error_response(
                    503,
                    format!("ds-d1 sidecar unavailable: {e}"),
                    "service_unavailable",
                    None,
                    "d1_sidecar_unavailable",
                ));
            }
            Err(_) => {
                return DispatchResult::Response(error_response(
                    500,
                    "ds-d1 sidecar launcher exited unexpectedly",
                    "server_error",
                    None,
                    "d1_proxy_error",
                ));
            }
        }
    }

    match forward_over_monoio(path, &body).await {
        Ok((status, resp_body)) => {
            DispatchResult::Response(HttpResponse::text(status, "application/json", resp_body))
        }
        Err(e) => DispatchResult::Response(error_response(
            503,
            format!("ds-d1 sidecar error: {e}"),
            "service_unavailable",
            None,
            "d1_sidecar_unavailable",
        )),
    }
}
