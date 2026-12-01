//! HTTP server for `ds-d1`: `POST /v1/decisions`, `POST /v1/systemone`,
//! `POST /v1/decisions/batch`, `GET /v1/models`, `GET /health`, `GET /metrics`.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use axum::extract::{DefaultBodyLimit, Path, Request, State};
use axum::http::{StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use indexmap::IndexMap;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::Semaphore;
use tower_http::cors::CorsLayer;

use crate::engine::{DecisionService, build_decision_response};
use crate::prompt::{MAX_CONTEXT_TOKENS, PreparedDecision, QuestionSpec};

/// 16 MiB body cap (sufficient for 32,768-token text/JSON states).
const MAX_BODY_BYTES: usize = 16 * 1024 * 1024;
/// Bounded in-flight decision requests (matching `specs/DecisionEndpoint.tla`).
pub const MAX_CONCURRENT_DECISIONS: usize = 8;

pub struct DecisionMetrics {
    pub http_2xx: AtomicU64,
    pub http_4xx: AtomicU64,
    pub http_5xx: AtomicU64,
    pub decisions_total: AtomicU64,
    pub input_tokens_total: AtomicU64,
    pub admission_rejects: AtomicU64,
    pub in_flight: AtomicU64,
}

impl Default for DecisionMetrics {
    fn default() -> Self {
        Self {
            http_2xx: AtomicU64::new(0),
            http_4xx: AtomicU64::new(0),
            http_5xx: AtomicU64::new(0),
            decisions_total: AtomicU64::new(0),
            input_tokens_total: AtomicU64::new(0),
            admission_rejects: AtomicU64::new(0),
            in_flight: AtomicU64::new(0),
        }
    }
}

pub struct AppState {
    pub service: DecisionService,
    pub metrics: DecisionMetrics,
    pub ready: AtomicBool,
    pub slots: Semaphore,
    pub max_concurrent: usize,
}

impl AppState {
    pub fn new(service: DecisionService, max_concurrent: usize) -> Arc<Self> {
        Arc::new(Self {
            service,
            metrics: DecisionMetrics::default(),
            ready: AtomicBool::new(true),
            slots: Semaphore::new(max_concurrent),
            max_concurrent,
        })
    }
}

pub fn build_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/metrics", get(prometheus_metrics))
        .route("/v1/models", get(list_models))
        .route("/v1/models/{*id}", get(get_model))
        .route("/v1/decisions", post(create_decision))
        .route("/v1/systemone", post(create_decision))
        .route("/v1/decisions/batch", post(create_decision_batch))
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
        .layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            record_http_metrics,
        ))
        .layer(CorsLayer::permissive())
        .with_state(state)
}

async fn record_http_metrics(
    State(state): State<Arc<AppState>>,
    req: Request,
    next: Next,
) -> Response {
    let resp = next.run(req).await;
    let code = resp.status().as_u16();
    if (200..300).contains(&code) {
        state.metrics.http_2xx.fetch_add(1, Ordering::Relaxed);
    } else if (400..500).contains(&code) {
        state.metrics.http_4xx.fetch_add(1, Ordering::Relaxed);
    } else if code >= 500 {
        state.metrics.http_5xx.fetch_add(1, Ordering::Relaxed);
    }
    resp
}

fn error_response(status: StatusCode, code: &'static str, message: impl Into<String>) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "code": code,
                "message": message.into(),
            }
        })),
    )
        .into_response()
}

async fn health(State(state): State<Arc<AppState>>) -> Response {
    if !state.ready.load(Ordering::Acquire) {
        return error_response(StatusCode::SERVICE_UNAVAILABLE, "not_ready", "engine not ready");
    }
    (
        StatusCode::OK,
        Json(json!({
            "status": "ok",
            "model": state.service.model_id,
            "backend": state.service.backend.backend_name(),
            "max_context_tokens": MAX_CONTEXT_TOKENS,
        })),
    )
        .into_response()
}

async fn prometheus_metrics(State(state): State<Arc<AppState>>) -> Response {
    let m = &state.metrics;
    let body = format!(
        "# TYPE d1_http_requests_total counter\n         d1_http_requests_total{{class=\"2xx\"}} {}\n         d1_http_requests_total{{class=\"4xx\"}} {}\n         d1_http_requests_total{{class=\"5xx\"}} {}\n         # TYPE d1_decisions_total counter\n         d1_decisions_total {}\n         # TYPE d1_input_tokens_total counter\n         d1_input_tokens_total {}\n         # TYPE d1_admission_rejects_total counter\n         d1_admission_rejects_total {}\n         # TYPE d1_in_flight gauge\n         d1_in_flight {}\n",
        m.http_2xx.load(Ordering::Relaxed),
        m.http_4xx.load(Ordering::Relaxed),
        m.http_5xx.load(Ordering::Relaxed),
        m.decisions_total.load(Ordering::Relaxed),
        m.input_tokens_total.load(Ordering::Relaxed),
        m.admission_rejects.load(Ordering::Relaxed),
        m.in_flight.load(Ordering::Relaxed),
    );
    (
        StatusCode::OK,
        [(
            header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        body,
    )
        .into_response()
}

async fn list_models(State(state): State<Arc<AppState>>) -> Response {
    let data: Vec<Value> = state
        .service
        .served_models
        .iter()
        .map(|id| {
            json!({
                "id": id,
                "object": "model",
                "owned_by": "LiquidAI",
                "max_context_tokens": MAX_CONTEXT_TOKENS,
            })
        })
        .collect();
    (StatusCode::OK, Json(json!({ "object": "list", "data": data }))).into_response()
}

async fn get_model(State(state): State<Arc<AppState>>, Path(id): Path<String>) -> Response {
    if state.service.served_models.iter().any(|m| m == &id) {
        (
            StatusCode::OK,
            Json(json!({
                "id": id,
                "object": "model",
                "owned_by": "LiquidAI",
                "max_context_tokens": MAX_CONTEXT_TOKENS,
            })),
        )
            .into_response()
    } else {
        error_response(StatusCode::NOT_FOUND, "model_not_found", format!("unknown model '{id}'"))
    }
}

#[derive(Debug, Deserialize)]
pub struct DecisionRequest {
    #[serde(default)]
    pub state: Option<Value>,
    pub questions: IndexMap<String, QuestionSpec>,
    #[serde(default)]
    pub images: Option<Vec<Value>>,
}

#[derive(Debug, Deserialize)]
pub struct BatchDecisionRequest {
    pub requests: Vec<DecisionRequest>,
}

fn validate_and_prepare(state: &AppState, req: &DecisionRequest) -> Result<PreparedDecision, Response> {
    if let Some(imgs) = &req.images {
        if !imgs.is_empty() {
            state.metrics.admission_rejects.fetch_add(1, Ordering::Relaxed);
            return Err(error_response(
                StatusCode::BAD_REQUEST,
                "images_not_supported",
                "image inputs are not yet supported on ds-d1; send text/JSON state only",
            ));
        }
    }
    match PreparedDecision::prepare(&state.service.tokenizer, &req.state, &req.questions) {
        Ok(p) => Ok(p),
        Err(e) => {
            state.metrics.admission_rejects.fetch_add(1, Ordering::Relaxed);
            let msg = e.to_string();
            let code = if msg.contains("context_length_exceeded") {
                "context_length_exceeded"
            } else {
                "invalid_request"
            };
            Err(error_response(StatusCode::BAD_REQUEST, code, msg))
        }
    }
}

struct InFlightGuard<'a>(&'a DecisionMetrics);
impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        self.0.in_flight.fetch_sub(1, Ordering::Relaxed);
    }
}

async fn create_decision(
    State(state): State<Arc<AppState>>,
    body: Result<Json<DecisionRequest>, axum::extract::rejection::JsonRejection>,
) -> Response {
    if !state.ready.load(Ordering::Acquire) {
        return error_response(StatusCode::SERVICE_UNAVAILABLE, "not_ready", "engine not ready");
    }
    let Json(req) = match body {
        Ok(j) => j,
        Err(e) => {
            state.metrics.admission_rejects.fetch_add(1, Ordering::Relaxed);
            return error_response(StatusCode::BAD_REQUEST, "invalid_json", e.to_string());
        }
    };

    let prepared = match validate_and_prepare(&state, &req) {
        Ok(p) => p,
        Err(resp) => return resp,
    };

    let _permit = match state.slots.try_acquire() {
        Ok(p) => p,
        Err(_) => {
            state.metrics.admission_rejects.fetch_add(1, Ordering::Relaxed);
            return error_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "server_busy",
                format!("max concurrent decisions ({}) reached", state.max_concurrent),
            );
        }
    };
    state.metrics.in_flight.fetch_add(1, Ordering::Relaxed);
    let _guard = InFlightGuard(&state.metrics);

    let backend = Arc::clone(&state.service.backend);
    let prep_clone = prepared.clone();
    let res = tokio::task::spawn_blocking(move || backend.eval_prepared(&prep_clone)).await;

    match res {
        Ok(Ok(probs)) => {
            state.metrics.decisions_total.fetch_add(1, Ordering::Relaxed);
            state
                .metrics
                .input_tokens_total
                .fetch_add(prepared.input_tokens as u64, Ordering::Relaxed);
            let out = build_decision_response(&prepared, &probs);
            (StatusCode::OK, Json(out)).into_response()
        }
        Ok(Err(e)) => error_response(StatusCode::INTERNAL_SERVER_ERROR, "inference_error", e.to_string()),
        Err(e) => error_response(StatusCode::INTERNAL_SERVER_ERROR, "worker_join_error", e.to_string()),
    }
}

async fn create_decision_batch(
    State(state): State<Arc<AppState>>,
    body: Result<Json<BatchDecisionRequest>, axum::extract::rejection::JsonRejection>,
) -> Response {
    if !state.ready.load(Ordering::Acquire) {
        return error_response(StatusCode::SERVICE_UNAVAILABLE, "not_ready", "engine not ready");
    }
    let Json(batch) = match body {
        Ok(j) => j,
        Err(e) => {
            state.metrics.admission_rejects.fetch_add(1, Ordering::Relaxed);
            return error_response(StatusCode::BAD_REQUEST, "invalid_json", e.to_string());
        }
    };
    if batch.requests.is_empty() {
        state.metrics.admission_rejects.fetch_add(1, Ordering::Relaxed);
        return error_response(StatusCode::BAD_REQUEST, "invalid_request", "requests must be non-empty");
    }

    let mut prepared_list = Vec::with_capacity(batch.requests.len());
    for req in &batch.requests {
        match validate_and_prepare(&state, req) {
            Ok(p) => prepared_list.push(p),
            Err(resp) => return resp,
        }
    }

    let _permit = match state.slots.try_acquire() {
        Ok(p) => p,
        Err(_) => {
            state.metrics.admission_rejects.fetch_add(1, Ordering::Relaxed);
            return error_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "server_busy",
                format!("max concurrent decisions ({}) reached", state.max_concurrent),
            );
        }
    };
    state.metrics.in_flight.fetch_add(1, Ordering::Relaxed);
    let _guard = InFlightGuard(&state.metrics);

    let backend = Arc::clone(&state.service.backend);
    let prep_clone = prepared_list.clone();
    let res = tokio::task::spawn_blocking(move || -> anyhow::Result<Vec<Value>> {
        let mut results = Vec::with_capacity(prep_clone.len());
        for p in &prep_clone {
            let probs = backend.eval_prepared(p)?;
            results.push(build_decision_response(p, &probs));
        }
        Ok(results)
    })
    .await;

    match res {
        Ok(Ok(results)) => {
            let tok_sum: u64 = prepared_list.iter().map(|p| p.input_tokens as u64).sum();
            state
                .metrics
                .decisions_total
                .fetch_add(results.len() as u64, Ordering::Relaxed);
            state
                .metrics
                .input_tokens_total
                .fetch_add(tok_sum, Ordering::Relaxed);
            (StatusCode::OK, Json(json!({ "results": results }))).into_response()
        }
        Ok(Err(e)) => error_response(StatusCode::INTERNAL_SERVER_ERROR, "inference_error", e.to_string()),
        Err(e) => error_response(StatusCode::INTERNAL_SERVER_ERROR, "worker_join_error", e.to_string()),
    }
}
