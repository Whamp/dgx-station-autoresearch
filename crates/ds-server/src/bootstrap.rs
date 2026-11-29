//! Self-contained, same-origin Pi bootstrap. No model allocation or external discovery.
use std::sync::Arc;

use axum::{
    Json,
    extract::State,
    http::{HeaderMap, StatusCode},
    response::Html,
};
use serde_json::{Value, json};

use crate::AppState;

pub const PI_VERSION: &str = "1.6.1";
pub const BUN_VERSION: &str = "1.4.5";
const INSTALLER: &str = include_str!("../web/pi.sh");

pub async fn index() -> Html<&'static str> {
    Html(include_str!("../web/index.html"))
}

// Reverse proxies must preserve Host and set X-Forwarded-Proto. Do not interpolate
// arbitrary header text into executable shell: only a validated HTTP authority.
fn origin(headers: &HeaderMap) -> Result<String, (StatusCode, &'static str)> {
    let bad = (
        StatusCode::BAD_REQUEST,
        "Invalid Host or X-Forwarded-Proto header",
    );
    let host = headers
        .get("host")
        .and_then(|v| v.to_str().ok())
        .ok_or(bad)?;
    if host.is_empty()
        || !host
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b".-:[]".contains(&c))
    {
        return Err(bad);
    }
    let authority = host
        .parse::<axum::http::uri::Authority>()
        .map_err(|_| bad)?;
    if authority.host().is_empty() {
        return Err(bad);
    }
    let scheme = match headers.get("x-forwarded-proto") {
        None => "http",
        Some(value) => match value.to_str().map(str::trim) {
            Ok("https") => "https",
            Ok("http") => "http",
            _ => return Err(bad),
        },
    };
    Ok(format!("{scheme}://{host}"))
}

fn configuration(state: &AppState, origin: &str) -> Value {
    // Expose the actual admission guard, not the native context as a false promise.
    // The server clamps an over-window `max_output_tokens` to the remaining context, so the
    // advertized output budget is the whole window: no separate magic `maxTokens` cap.
    let context = ds_engine::actual_max_context_tokens(state.engine.mode()).unwrap_or(1_048_576);
    let models: Vec<Value> = state.served_models.iter().map(|id| json!({
        "id": id,
        "name": if id == "current" { state.engine.model_name.as_str() } else { id.as_str() },
        "api": "openai-responses",
        "reasoning": true,
        "input": ["text"],
        "contextWindow": context,
        "maxTokens": context,
        "thinkingLevelMap": {"off": "none", "minimal": null, "low": "low", "medium": "medium", "high": "high", "xhigh": "xhigh", "max": "max"},
        "samplingParams": {"temperature": 1.0, "top_p": 0.95},
        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
        "compat": {"supportsLongCacheRetention": false, "supportsStrictMode": false}
    })).collect();
    json!({"providers": {"ds-local": {
        "baseUrl": format!("{origin}/v1"),
        "api": "openai-responses",
        "apiKey": "ds-local",
        "models": models
    }}})
}

pub async fn installer(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<([(&'static str, &'static str); 2], String), (StatusCode, &'static str)> {
    if state.served_models.is_empty() {
        return Err((StatusCode::SERVICE_UNAVAILABLE, "No models available"));
    }
    let origin = origin(&headers)?;
    let models = serde_json::to_string_pretty(&configuration(&state, &origin)).unwrap();
    // Model IDs are checkpoint data, never shell code. The quoted heredoc delimiter
    // cannot occur on its own line in pretty-printed JSON (newlines are escaped).
    let context = ds_engine::actual_max_context_tokens(state.engine.mode()).unwrap_or(1_048_576);
    let compaction: serde_json::Map<String, Value> = state.served_models.iter().map(|id| (
        format!("ds-local/{id}"),
        json!({"reserveTokens": (context / 2).min(16_384), "keepRecentTokens": (context / 4).min(20_000)})
    )).collect();
    let settings = json!({
        "defaultProvider": "ds-local",
        "defaultModel": state.served_models.first(),
        "enabledModels": state.served_models.iter().map(|id| format!("ds-local/{id}")).collect::<Vec<_>>(),
        "compaction": {"modelOverrides": compaction}
    });
    let script = INSTALLER
        .replace("@@PI_VERSION@@", PI_VERSION)
        .replace("@@BUN_VERSION@@", BUN_VERSION)
        .replace("@@MODELS_JSON@@", &models)
        .replace(
            "@@SETTINGS_JSON@@",
            &serde_json::to_string_pretty(&settings).unwrap(),
        );
    Ok((
        [
            ("content-type", "text/x-shellscript; charset=utf-8"),
            ("cache-control", "no-store"),
        ],
        script,
    ))
}

pub async fn status(State(state): State<Arc<AppState>>) -> Json<Value> {
    let actual = ds_engine::actual_max_context_tokens(state.engine.mode());
    Json(json!({
        "model": state.engine.model_name,
        "models": state.served_models,
        "engine_mode": format!("{:?}", state.engine.mode()),
        "is_real_model": matches!(state.engine.mode(), ds_engine::EngineMode::Gb300Full),
        "native_context": 1_048_576,
        "supported_context": actual,
        "context_note": if actual.is_some() { "Temporary safety guard; full-context goal not validated" } else { "Mock engine; no real model loaded" },
        "pi_version": PI_VERSION,
        "bun_version": BUN_VERSION
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn origin_accepts_proxy_https_and_rejects_shell_injection() {
        for host in [
            "gb300.example.ts.net:8443",
            "localhost:8000",
            "[::1]:8000",
        ] {
            let mut headers = HeaderMap::new();
            headers.insert("host", host.parse().unwrap());
            headers.insert("x-forwarded-proto", "https".parse().unwrap());
            assert_eq!(origin(&headers).unwrap(), format!("https://{host}"));
        }
        for host in [
            "evil'host",
            "$(id)",
            "host/path",
            "host;id",
            "host@evil",
            "host\\evil",
        ] {
            let mut headers = HeaderMap::new();
            headers.insert("host", host.parse().unwrap());
            assert!(origin(&headers).is_err(), "{host}");
        }
        assert!(origin(&HeaderMap::new()).is_err());
        let mut headers = HeaderMap::new();
        headers.insert("host", "localhost:8000".parse().unwrap());
        assert_eq!(origin(&headers).unwrap(), "http://localhost:8000");
        headers.insert("x-forwarded-proto", "https,http".parse().unwrap());
        assert!(origin(&headers).is_err());
    }
}
