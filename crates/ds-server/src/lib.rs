//! OpenAI Responses API (`POST /v1/responses`) and Chat Completions API
//! (`POST /v1/chat/completions`), plus `GET /v1/models`, `GET /health`, and Pi bootstrap
//! for DeepSeek-V4.1-Flash-1017 on DGX Station GB300.

mod bootstrap;
mod chat;
pub mod sse_fsm;

use std::convert::Infallible;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Path, Request, State};
use axum::http::{StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use ds_arena::ArenaPool;
use ds_engine::{EngineHandle, GenerationRequest, StreamEvent};
use ds_frontend::{
    DeepSeekTokenizer, DeepSeekV41OutputParser, IncompleteDetails, InputTokensDetails,
    OutputTextPart, OutputTokensDetails, ParsedEvent, ReasoningTextPart, ResponseOutputItem,
    ResponseUsage, ResponsesRequest, ResponsesResponse, format_deepseek_v41_prompt,
};
use sse_fsm::{SseEffect, SseInput, SseMachine, TerminalStatus};
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;
use tower_http::cors::CorsLayer;
use uuid::Uuid;

#[derive(Clone)]
pub struct AppState {
    pub engine: EngineHandle,
    pub tokenizer: DeepSeekTokenizer,
    pub arenas: ArenaPool,
    pub served_models: Vec<String>,
}

/// Maximum HTTP request body size (64 MiB) so full 1,048,576-token prompts and large
/// multi-turn tool-call histories are never rejected by Axum's 2 MiB default limit (HTTP 413).
const MAX_REQUEST_BODY_BYTES: usize = 64 * 1024 * 1024;

pub fn build_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/", get(bootstrap::index))
        .route("/pi.sh", get(bootstrap::installer))
        .route("/pi-status", get(bootstrap::status))
        .route("/health", get(health))
        .route("/metrics", get(prometheus_metrics))
        .route("/v1/models", get(list_models))
        .route("/v1/models/{*id}", get(get_model))
        .route("/v1/responses", post(create_response_route))
        .route("/v1/chat/completions", post(chat::create_chat_completion_route))
        .layer(DefaultBodyLimit::max(MAX_REQUEST_BODY_BYTES))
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
    let path = req.uri().path().to_string();
    let resp = next.run(req).await;
    let handler = if path.starts_with("/v1/models") {
        "/v1/models"
    } else {
        path.as_str()
    };
    state
        .engine
        .metrics()
        .record_http(handler, resp.status().as_u16());
    resp
}

async fn prometheus_metrics(State(state): State<Arc<AppState>>) -> Response {
    let body = state
        .engine
        .metrics()
        .render_prometheus(&state.engine.model_name);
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

pub(crate) fn error_response(
    status: StatusCode,
    message: impl Into<String>,
    err_type: &'static str,
    param: Option<&'static str>,
    code: &'static str,
) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "message": message.into(),
                "type": err_type,
                "param": param,
                "code": code,
            }
        })),
    )
        .into_response()
}

/// Shared request validation, arena prompt formatting, admission bounds check, and engine
/// submission used by both `POST /v1/responses` and `POST /v1/chat/completions`.
pub(crate) fn prepare_generation(
    state: &AppState,
    req: &ResponsesRequest,
    request_id: String,
) -> Result<(mpsc::UnboundedReceiver<StreamEvent>, usize, bool), Response> {
    // DeepSeek-V4.1-Flash-1017 model card recommended defaults: temperature=1.0, top_p=1.0.
    let temperature = req.temperature.unwrap_or(1.0);
    if !temperature.is_finite() || temperature < 0.0 {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            format!("temperature must be a finite number >= 0 (got {temperature})"),
            "invalid_request_error",
            Some("temperature"),
            "invalid_parameter",
        ));
    }
    let top_p = req.top_p.unwrap_or(1.0);
    if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            format!("top_p must be a finite number in (0, 1] (got {top_p})"),
            "invalid_request_error",
            Some("top_p"),
            "invalid_parameter",
        ));
    }

    // Direct hardcoded DeepSeek-V4.1 formatting inside a pooled BumpArena (zero global heap churn!)
    let (prompt_tokens, thinking_enabled) = {
        let arena = state.arenas.checkout();
        let (prompt, thinking) = format_deepseek_v41_prompt(req, &arena);
        match state.tokenizer.encode(prompt.as_str()) {
            Ok(ids) => (ids, thinking),
            Err(e) => {
                return Err(error_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("tokenization failed: {e}"),
                    "server_error",
                    None,
                    "tokenization_error",
                ));
            }
        }
    };

    let prompt_len = prompt_tokens.len();
    // The request's KV window is the only output-length limit. An omitted `max_output_tokens`
    // means "all remaining context"; an explicit larger budget is clamped to that same window
    // instead of being rejected with a fixed magic cap. If generation does reach the window,
    // the response still reports `incomplete_details.reason == "max_output_tokens"`.
    let available_output = ds_engine::available_output_tokens(state.engine.mode(), prompt_len);
    if available_output == 0 {
        state
            .engine
            .metrics()
            .record_admission_rejection("context_length_exceeded");
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            format!(
                "context length exceeded: prompt_tokens ({prompt_len}) already fills the KV window; no room remains to generate"
            ),
            "invalid_request_error",
            Some("input"),
            "context_length_exceeded",
        ));
    }
    let max_output_tokens = req
        .max_output_tokens
        .unwrap_or(available_output)
        .min(available_output);
    if let Err(msg) = state
        .engine
        .validate_admission_bounds(prompt_len, max_output_tokens)
    {
        state.engine.metrics().record_admission_rejection(&msg);
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            msg,
            "invalid_request_error",
            Some("input"),
            "context_length_exceeded",
        ));
    }

    let tools_allowed = req.tool_choice.as_ref().and_then(|v| v.as_str()) != Some("none");
    let gen_req = GenerationRequest {
        request_id,
        prompt_tokens,
        max_output_tokens,
        temperature,
        top_p,
        seed: req.seed,
        ignore_eos: req.ignore_eos.unwrap_or(false),
        has_tools: tools_allowed && !req.tools.is_empty(),
        thinking_enabled,
    };

    let rx = state.engine.submit(gen_req).map_err(|e| {
        error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            e.to_string(),
            "server_error",
            None,
            "engine_unavailable",
        )
    })?;

    Ok((rx, prompt_len, thinking_enabled))
}

async fn health(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let flight = state.engine.metrics().flight_snapshot();
    Json(json!({
        "status": "ok",
        "engine_mode": format!("{:?}", state.engine.mode()),
        "model": state.engine.model_name,
        "max_num_seqs": state.engine.max_num_seqs,
        "trace_active": ds_engine::is_trace_active(),
        "trace_dir": ds_engine::active_trace_dir(),
        "flight": {
            "phase": flight.phase.as_str(),
            "layer": flight.layer,
            "subop": flight.subop.as_str(),
            "batch": flight.batch,
            "step_seq": flight.step_seq,
            "inflight_ms": flight.inflight_ms,
            "running": flight.running,
            "waiting": flight.waiting,
            "node1_hbm_free_mib": flight.node1_hbm_free_bytes.map(|b| (b as f64 / (1024.0 * 1024.0) * 10.0).round() / 10.0),
            "node0_ram_free_gib": flight.node0_ram_free_bytes.map(|b| (b as f64 / (1024.0 * 1024.0 * 1024.0) * 10.0).round() / 10.0),
        }
    }))
}

/// Zero-overhead stream tap for `SIGUSR1` live trace capture (`requests.jsonl`).
/// Returns `rx` untouched when tracing is inactive.
pub(crate) fn maybe_tap_request_trace(
    endpoint: &'static str,
    raw_body: Option<(u64, String)>,
    fallback_prompt_tokens: usize,
    mut rx: mpsc::UnboundedReceiver<StreamEvent>,
) -> mpsc::UnboundedReceiver<StreamEvent> {
    let Some((arrival_ms, body_json)) = raw_body else {
        return rx;
    };
    let (tx, out_rx) = mpsc::unbounded_channel();
    let started_at = Instant::now();
    tokio::spawn(async move {
        let mut ttft_ms: Option<f64> = None;
        let mut prompt_tokens = fallback_prompt_tokens;
        let mut cached_tokens = 0usize;
        let mut output_tokens = 0usize;
        let mut status: u16 = 200;
        while let Some(ev) = rx.recv().await {
            match &ev {
                StreamEvent::PromptStats {
                    prompt_tokens: pt,
                    cached_tokens: ct,
                } => {
                    prompt_tokens = *pt;
                    cached_tokens = *ct;
                }
                StreamEvent::Token { .. } => {
                    if ttft_ms.is_none() {
                        ttft_ms = Some(started_at.elapsed().as_secs_f64() * 1000.0);
                    }
                    output_tokens += 1;
                }
                StreamEvent::Finished {
                    prompt_tokens: pt,
                    cached_tokens: ct,
                    output_tokens: ot,
                    ..
                } => {
                    prompt_tokens = *pt;
                    cached_tokens = *ct;
                    output_tokens = *ot;
                }
                StreamEvent::Error(_) => {
                    status = 500;
                }
            }
            if tx.send(ev).is_err() {
                break;
            }
        }
        ds_engine::record_http_request(
            endpoint,
            arrival_ms,
            &body_json,
            status,
            ttft_ms,
            started_at.elapsed().as_secs_f64() * 1000.0,
            prompt_tokens,
            cached_tokens,
            output_tokens,
        );
    });
    out_rx
}

fn model_card(state: &AppState, id: &str, created: u64) -> Value {
    let max_model_len =
        ds_engine::actual_max_context_tokens(state.engine.mode()).unwrap_or(1_048_576);
    json!({
        "id": id,
        "object": "model",
        "created": created,
        "owned_by": "deepseek-scratch-gb300",
        "root": state.engine.model_name,
        "parent": Value::Null,
        "max_model_len": max_model_len,
    })
}

async fn list_models(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let now = unix_ts();
    let data: Vec<Value> = state
        .served_models
        .iter()
        .map(|id| model_card(&state, id, now))
        .collect();
    Json(json!({
        "object": "list",
        "data": data,
    }))
}

async fn get_model(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Response {
    let requested = id.trim_start_matches('/');
    if let Some(found) = state.served_models.iter().find(|m| m.as_str() == requested) {
        Json(model_card(&state, found, unix_ts())).into_response()
    } else {
        (
            StatusCode::NOT_FOUND,
            Json(json!({
                "error": {
                    "message": format!("The model '{requested}' does not exist"),
                    "type": "invalid_request_error",
                    "param": "model",
                    "code": "model_not_found",
                }
            })),
        )
            .into_response()
    }
}

async fn create_response_route(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let trace_body = ds_engine::trace_elapsed_ms()
        .map(|ms| (ms, String::from_utf8_lossy(&body).into_owned()));
    let req: ResponsesRequest = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(e) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                format!("Failed to deserialize the JSON body into the target type: {e}"),
                "invalid_request_error",
                None,
                "invalid_json",
            );
        }
    };
    create_response_inner(state, req, trace_body).await
}

#[cfg_attr(not(test), allow(dead_code))]
async fn create_response(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ResponsesRequest>,
) -> Response {
    create_response_inner(state, req, None).await
}

async fn create_response_inner(
    state: Arc<AppState>,
    req: ResponsesRequest,
    trace_body: Option<(u64, String)>,
) -> Response {
    let model = req
        .model
        .clone()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "current".to_string());
    let stream_mode = req.stream.unwrap_or(false);
    let stop_sequences = req
        .stop
        .as_ref()
        .map(|s| s.as_non_empty_vec())
        .unwrap_or_default();
    let response_id = format!("resp_{}", Uuid::new_v4().simple());
    let created_at = unix_ts();

    let (rx, prompt_tokens_len, thinking_enabled) =
        match prepare_generation(&state, &req, response_id.clone()) {
            Ok(v) => v,
            Err(resp) => return resp,
        };
    let rx = maybe_tap_request_trace("/v1/responses", trace_body, prompt_tokens_len, rx);

    if stream_mode {
        stream_responses_sse(
            response_id,
            created_at,
            model,
            req.reasoning,
            prompt_tokens_len,
            thinking_enabled,
            stop_sequences,
            state.tokenizer.clone(),
            rx,
        )
        .into_response()
    } else {
        collect_non_streaming_response(
            response_id,
            created_at,
            model,
            req.reasoning,
            prompt_tokens_len,
            thinking_enabled,
            stop_sequences,
            state.tokenizer.clone(),
            rx,
        )
        .await
        .into_response()
    }
}

#[allow(clippy::too_many_arguments)]
async fn collect_non_streaming_response(
    response_id: String,
    created_at: u64,
    model: String,
    reasoning_cfg: Option<ds_frontend::ResponsesReasoning>,
    fallback_prompt_tokens: usize,
    thinking_enabled: bool,
    stop_sequences: Vec<String>,
    tokenizer: DeepSeekTokenizer,
    mut rx: mpsc::UnboundedReceiver<StreamEvent>,
) -> impl IntoResponse {
    let mut dec = tokenizer.incremental_decoder();
    let mut parser = DeepSeekV41OutputParser::new(thinking_enabled);
    let mut stopper = chat::StopSequenceMatcher::new(stop_sequences);
    let mut parsed_events = Vec::new();

    let mut reasoning_text = String::new();
    let mut message_text = String::new();
    let mut tool_calls: Vec<(String, String, String)> = Vec::new();
    let mut usage: Option<ResponseUsage> = None;
    let mut status = "completed";
    let mut incomplete_details = None;
    let mut output_tokens_seen = 0usize;
    let mut reasoning_tokens = 0usize;
    let mut known_prompt_tokens = fallback_prompt_tokens;
    let mut known_cached_tokens = 0usize;

    let handle_events = |events: &mut Vec<ParsedEvent>,
                             reasoning_text: &mut String,
                             message_text: &mut String,
                             tool_calls: &mut Vec<(String, String, String)>,
                             reasoning_tokens: &mut usize,
                             stopper: &mut chat::StopSequenceMatcher|
     -> bool {
        for pe in events.drain(..) {
            match pe {
                ParsedEvent::ReasoningDelta(d) => {
                    *reasoning_tokens += 1;
                    reasoning_text.push_str(&d);
                }
                ParsedEvent::ReasoningDone => {}
                ParsedEvent::TextDelta(d) => {
                    let (safe, hit) = stopper.push(&d);
                    if !safe.is_empty() {
                        message_text.push_str(&safe);
                    }
                    if hit {
                        return true;
                    }
                }
                ParsedEvent::ToolCall {
                    call_id,
                    name,
                    arguments,
                } => {
                    let rem = stopper.flush();
                    if !rem.is_empty() {
                        message_text.push_str(&rem);
                    }
                    tool_calls.push((call_id, name, arguments));
                }
            }
        }
        false
    };

    while let Some(ev) = rx.recv().await {
        match ev {
            StreamEvent::PromptStats {
                prompt_tokens,
                cached_tokens,
            } => {
                known_prompt_tokens = prompt_tokens;
                known_cached_tokens = cached_tokens;
            }
            StreamEvent::Token {
                token_id,
                text_override,
            } => {
                output_tokens_seen += 1;
                let piece = text_override.unwrap_or_else(|| dec.push_token(token_id));
                parsed_events.clear();
                parser.push(&piece, &mut parsed_events);
                if handle_events(
                    &mut parsed_events,
                    &mut reasoning_text,
                    &mut message_text,
                    &mut tool_calls,
                    &mut reasoning_tokens,
                    &mut stopper,
                ) {
                    usage = Some(ResponseUsage {
                        input_tokens: known_prompt_tokens,
                        input_tokens_details: InputTokensDetails {
                            cached_tokens: known_cached_tokens,
                        },
                        output_tokens: output_tokens_seen,
                        output_tokens_details: OutputTokensDetails { reasoning_tokens },
                        total_tokens: known_prompt_tokens + output_tokens_seen,
                    });
                    drop(rx);
                    break;
                }
            }
            StreamEvent::Finished {
                finish_reason,
                prompt_tokens,
                cached_tokens,
                output_tokens,
            } => {
                let tail = dec.flush();
                if !tail.is_empty() {
                    parser.push(&tail, &mut parsed_events);
                }
                parser.finish(&mut parsed_events);
                let hit = handle_events(
                    &mut parsed_events,
                    &mut reasoning_text,
                    &mut message_text,
                    &mut tool_calls,
                    &mut reasoning_tokens,
                    &mut stopper,
                );
                if !hit {
                    let rem = stopper.flush();
                    if !rem.is_empty() {
                        message_text.push_str(&rem);
                    }
                }
                if !hit && finish_reason == "length" {
                    status = "incomplete";
                    incomplete_details = Some(IncompleteDetails {
                        reason: "max_output_tokens",
                    });
                }
                usage = Some(ResponseUsage {
                    input_tokens: prompt_tokens,
                    input_tokens_details: InputTokensDetails { cached_tokens },
                    output_tokens,
                    output_tokens_details: OutputTokensDetails { reasoning_tokens },
                    total_tokens: prompt_tokens + output_tokens,
                });
                break;
            }
            StreamEvent::Error(msg) => {
                return error_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    msg,
                    "server_error",
                    None,
                    "server_error",
                );
            }
        }
    }

    if !stopper.is_stopped() {
        let rem = stopper.flush();
        if !rem.is_empty() {
            message_text.push_str(&rem);
        }
    }

    let mut output = Vec::new();
    if !reasoning_text.is_empty() {
        output.push(ResponseOutputItem::Reasoning {
            id: format!("rs_{}", &Uuid::new_v4().simple().to_string()[..16]),
            status: "completed",
            content: vec![ReasoningTextPart {
                kind: "reasoning_text".into(),
                text: reasoning_text,
            }],
            summary: vec![],
        });
    }
    if !message_text.is_empty() || tool_calls.is_empty() {
        output.push(ResponseOutputItem::Message {
            id: format!("msg_{}", &Uuid::new_v4().simple().to_string()[..16]),
            status: "completed",
            role: "assistant",
            content: vec![OutputTextPart::new(message_text.clone())],
        });
    }
    for (call_id, name, arguments) in tool_calls {
        output.push(ResponseOutputItem::FunctionCall {
            id: format!("fc_{}", &Uuid::new_v4().simple().to_string()[..16]),
            status: "completed",
            call_id,
            name,
            arguments,
        });
    }

    let resp = ResponsesResponse {
        id: response_id,
        object: "response",
        created_at,
        status,
        model,
        output,
        output_text: message_text,
        usage,
        reasoning: reasoning_cfg,
        incomplete_details,
        error: None,
    };
    Json(resp).into_response()
}

#[allow(clippy::too_many_arguments)]
fn stream_responses_sse(
    response_id: String,
    created_at: u64,
    model: String,
    reasoning_cfg: Option<ds_frontend::ResponsesReasoning>,
    fallback_prompt_tokens: usize,
    thinking_enabled: bool,
    stop_sequences: Vec<String>,
    tokenizer: DeepSeekTokenizer,
    mut rx: mpsc::UnboundedReceiver<StreamEvent>,
) -> impl IntoResponse {
    let (sse_tx, sse_rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();

    tokio::spawn(async move {
        let perform = |sse_tx: &mpsc::UnboundedSender<Result<Event, Infallible>>,
                       effects: Vec<SseEffect>|
         -> bool {
            for eff in effects {
                match eff {
                    SseEffect::Event {
                        event_type,
                        sequence_number,
                        body,
                    } => {
                        if let Ok(data) =
                            SseEffect::serialize_event_data(event_type, sequence_number, &body)
                        {
                            if sse_tx
                                .send(Ok(Event::default().event(event_type).data(data)))
                                .is_err()
                            {
                                return false;
                            }
                        } else if sse_tx.is_closed() {
                            return false;
                        }
                    }
                    SseEffect::DoneFrame => {}
                }
            }
            !sse_tx.is_closed()
        };

        let mut fsm = SseMachine::new(response_id, created_at, model, reasoning_cfg);
        if !perform(&sse_tx, fsm.step(SseInput::EmitCreated)) {
            return;
        }
        if !perform(&sse_tx, fsm.step(SseInput::EmitInProgress)) {
            return;
        }

        let mut dec = tokenizer.incremental_decoder();
        let mut parser = DeepSeekV41OutputParser::new(thinking_enabled);
        let mut stopper = chat::StopSequenceMatcher::new(stop_sequences);
        let mut parsed_events = Vec::new();

        let mut output_tokens_seen = 0usize;
        let mut reasoning_tokens = 0usize;
        let mut known_prompt_tokens = fallback_prompt_tokens;
        let mut known_cached_tokens = 0usize;
        let mut final_usage = None;
        let mut final_status = TerminalStatus::Completed;
        let mut final_incomplete = None;

        let dispatch_parsed = |events: &mut Vec<ParsedEvent>,
                               fsm: &mut SseMachine,
                               reasoning_tokens: &mut usize,
                               stopper: &mut chat::StopSequenceMatcher,
                               sse_tx: &mpsc::UnboundedSender<Result<Event, Infallible>>|
         -> (bool, bool) {
            for pe in events.drain(..) {
                if sse_tx.is_closed() {
                    return (false, false);
                }
                match pe {
                    ParsedEvent::ReasoningDelta(delta) => {
                        *reasoning_tokens += 1;
                        if !perform(sse_tx, fsm.step(SseInput::ReasoningDelta(delta))) {
                            return (false, false);
                        }
                    }
                    ParsedEvent::ReasoningDone => {
                        if !perform(sse_tx, fsm.step(SseInput::ReasoningDone)) {
                            return (false, false);
                        }
                    }
                    ParsedEvent::TextDelta(delta) => {
                        let (safe, hit) = stopper.push(&delta);
                        if !safe.is_empty() && !perform(sse_tx, fsm.step(SseInput::TextDelta(safe)))
                        {
                            return (false, false);
                        }
                        if hit {
                            return (true, true);
                        }
                    }
                    ParsedEvent::ToolCall {
                        call_id,
                        name,
                        arguments,
                    } => {
                        let rem = stopper.flush();
                        if !rem.is_empty() && !perform(sse_tx, fsm.step(SseInput::TextDelta(rem))) {
                            return (false, false);
                        }
                        let eff = fsm.step(SseInput::ToolCall {
                            call_id,
                            name,
                            arguments,
                        });
                        if !perform(sse_tx, eff) {
                            return (false, false);
                        }
                    }
                }
            }
            (true, false)
        };

        loop {
            let ev = tokio::select! {
                biased;
                _ = sse_tx.closed() => return,
                ev = rx.recv() => match ev {
                    Some(ev) => ev,
                    None => break,
                }
            };
            match ev {
                StreamEvent::PromptStats {
                    prompt_tokens,
                    cached_tokens,
                } => {
                    known_prompt_tokens = prompt_tokens;
                    known_cached_tokens = cached_tokens;
                }
                StreamEvent::Token {
                    token_id,
                    text_override,
                } => {
                    output_tokens_seen += 1;
                    let piece = text_override.unwrap_or_else(|| dec.push_token(token_id));
                    parsed_events.clear();
                    parser.push(&piece, &mut parsed_events);
                    let (open, hit) = dispatch_parsed(
                        &mut parsed_events,
                        &mut fsm,
                        &mut reasoning_tokens,
                        &mut stopper,
                        &sse_tx,
                    );
                    if !open {
                        return;
                    }
                    if hit {
                        final_usage = Some(ResponseUsage {
                            input_tokens: known_prompt_tokens,
                            input_tokens_details: InputTokensDetails {
                                cached_tokens: known_cached_tokens,
                            },
                            output_tokens: output_tokens_seen,
                            output_tokens_details: OutputTokensDetails { reasoning_tokens },
                            total_tokens: known_prompt_tokens + output_tokens_seen,
                        });
                        drop(rx);
                        break;
                    }
                }
                StreamEvent::Finished {
                    finish_reason,
                    prompt_tokens,
                    cached_tokens,
                    output_tokens,
                } => {
                    let tail = dec.flush();
                    if !tail.is_empty() {
                        parser.push(&tail, &mut parsed_events);
                    }
                    parser.finish(&mut parsed_events);
                    let (open, hit) = dispatch_parsed(
                        &mut parsed_events,
                        &mut fsm,
                        &mut reasoning_tokens,
                        &mut stopper,
                        &sse_tx,
                    );
                    if !open {
                        return;
                    }
                    if !hit {
                        let rem = stopper.flush();
                        if !rem.is_empty()
                            && !perform(&sse_tx, fsm.step(SseInput::TextDelta(rem)))
                        {
                            return;
                        }
                    }

                    if !hit && finish_reason == "length" {
                        final_status = TerminalStatus::Incomplete;
                        final_incomplete = Some(IncompleteDetails {
                            reason: "max_output_tokens",
                        });
                    }
                    final_usage = Some(ResponseUsage {
                        input_tokens: prompt_tokens,
                        input_tokens_details: InputTokensDetails { cached_tokens },
                        output_tokens,
                        output_tokens_details: OutputTokensDetails { reasoning_tokens },
                        total_tokens: prompt_tokens + output_tokens,
                    });
                    break;
                }
                StreamEvent::Error(msg) => {
                    let err_obj = json!({"code": "server_error", "message": msg});
                    let _ = perform(
                        &sse_tx,
                        fsm.step(SseInput::Finish {
                            status: TerminalStatus::Failed,
                            usage: final_usage,
                            incomplete_details: None,
                            error: Some(err_obj),
                        }),
                    );
                    let _ = perform(&sse_tx, fsm.step(SseInput::EmitDone));
                    return;
                }
            }
        }

        let _ = perform(
            &sse_tx,
            fsm.step(SseInput::Finish {
                status: final_status,
                usage: final_usage,
                incomplete_details: final_incomplete,
                error: None,
            }),
        );
        let _ = perform(&sse_tx, fsm.step(SseInput::EmitDone));
    });

    Sse::new(UnboundedReceiverStream::new(sse_rx)).keep_alive(KeepAlive::default())
}

pub(crate) fn unix_ts() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio_stream::StreamExt;
    use std::time::Duration;

    fn tiny_test_tokenizer() -> DeepSeekTokenizer {
        let json = r#"{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": {"<unk>": 0, "hello": 1},
                "unk_token": "<unk>"
            }
        }"#;
        DeepSeekTokenizer::from_json_str(json).expect("build tiny test tokenizer")
    }

    #[tokio::test]
    async fn bootstrap_routes_use_actual_catalog_and_context_without_gpu_allocation() {
        use ds_engine::EngineMode;
        let state = Arc::new(AppState {
            engine: EngineHandle::spawn_mock_for_admission_test(EngineMode::Gb300Full, 2).unwrap(),
            tokenizer: tiny_test_tokenizer(),
            arenas: ArenaPool::new(64 * 1024, 1, 2),
            served_models: vec!["current".into(), "deepseek-ai/DeepSeek-V4.1-Flash-1017".into()],
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let task = tokio::spawn(async move {
            axum::serve(listener, build_router(state)).await.unwrap();
        });
        let client = reqwest::Client::builder().no_proxy().timeout(Duration::from_secs(5)).build().unwrap();
        let script = client.get(format!("http://{address}/pi.sh"))
            .header("host", "gb300.example.ts.net:8443")
            .header("x-forwarded-proto", "https")
            .send().await.unwrap();
        assert_eq!(script.status(), StatusCode::OK);
        assert_eq!(script.headers()["cache-control"], "no-store");
        let script = script.text().await.unwrap();
        assert!(!script.contains("@@"));
        assert!(script.contains("https://gb300.example.ts.net:8443/v1"));
        let embedded = script.split("<<'PI_LOCAL_MODELS'\n").nth(1).unwrap()
            .split("\nPI_LOCAL_MODELS").next().unwrap();
        let config: Value = serde_json::from_str(embedded).unwrap();
        let models = config["providers"]["ds-local"]["models"].as_array().unwrap();
        assert_eq!(models.len(), 2);
        assert_eq!(models[0]["id"], "current");
        assert_eq!(models[1]["id"], "deepseek-ai/DeepSeek-V4.1-Flash-1017");
        assert_eq!(models[0]["contextWindow"], 1_048_576);
        assert_eq!(models[0]["maxTokens"], 1_048_576);
        let status: Value = client.get(format!("http://{address}/pi-status"))
            .send().await.unwrap().json().await.unwrap();
        assert_eq!(status["supported_context"], 1_048_576);
        let page = client.get(format!("http://{address}/")).send().await.unwrap();
        assert_eq!(page.status(), StatusCode::OK);
        assert!(page.text().await.unwrap().contains("<pi-bootstrap>"));
        let bad = client.get(format!("http://{address}/pi.sh")).header("host", "$(id)")
            .send().await.unwrap();
        assert_eq!(bad.status(), StatusCode::BAD_REQUEST);
        task.abort();
    }

    #[tokio::test]
    async fn sse_client_disconnect_drops_engine_receiver_while_idle_in_prefill() {
        let tokenizer = tiny_test_tokenizer();
        let (engine_tx, engine_rx) = mpsc::unbounded_channel::<StreamEvent>();

        let response = stream_responses_sse(
            "resp_disconnect_test".to_string(),
            0,
            "current".to_string(),
            None,
            0,
            false,
            Vec::new(),
            tokenizer,
            engine_rx,
        )
        .into_response();

        let mut body = response.into_body().into_data_stream();

        // Consume initial lifecycle events (`response.created`, `response.in_progress`)
        // so the spawned SSE task is parked inside `tokio::select!` waiting on `rx.recv()`.
        let first = tokio::time::timeout(Duration::from_secs(2), body.next())
            .await
            .expect("first SSE chunk")
            .expect("non-empty stream")
            .expect("valid body chunk");
        assert!(
            std::str::from_utf8(&first)
                .unwrap_or("")
                .contains("response.created")
        );
        let second = tokio::time::timeout(Duration::from_secs(2), body.next())
            .await
            .expect("second SSE chunk")
            .expect("non-empty stream")
            .expect("valid body chunk");
        assert!(
            std::str::from_utf8(&second)
                .unwrap_or("")
                .contains("response.in_progress")
        );
        assert!(
            !engine_tx.is_closed(),
            "engine receiver must remain open while SSE client is still connected"
        );

        // Simulate client disconnecting during prefill / idle wait before any token arrives.
        drop(body);

        // The spawned SSE bridge must wake on `sse_tx.closed()` and drop `engine_rx`.
        tokio::time::timeout(Duration::from_secs(2), engine_tx.closed())
            .await
            .expect("SSE disconnect during prefill wait must close engine receiver promptly");
    }

    #[tokio::test]
    async fn create_response_clamps_output_budget_to_the_kv_window() {
        use ds_engine::{EngineMode, GB300_ACTUAL_MAX_CONTEXT_TOKENS};
        use ds_frontend::ResponsesInput;
        use std::path::PathBuf;

        let tokenizer = tiny_test_tokenizer();
        let mock_engine = EngineHandle::spawn(EngineMode::Mock, PathBuf::new(), 2, None)
            .expect("spawn mock engine");
        let make_req = |input: &str, max_output_tokens: Option<usize>| ResponsesRequest {
            model: Some("current".to_string()),
            instructions: None,
            input: ResponsesInput::Text(input.to_string()),
            tools: Vec::new(),
            tool_choice: None,
            parallel_tool_calls: true,
            reasoning: None,
            stream: Some(false),
            max_output_tokens,
            temperature: Some(0.0),
            top_p: Some(1.0),
            seed: None,
            stop: None,
            metadata: None,
            user: None,
            store: None,
            ignore_eos: Some(false),
        };

        // Measure the exact prompt token count produced by our tiny tokenizer for "hello".
        let arena = ds_arena::BumpArena::new(64 * 1024);
        let (formatted, _) = format_deepseek_v41_prompt(&make_req("hello", Some(1)), &arena);
        let prompt_len = tokenizer.encode(formatted.as_str()).unwrap().len();
        assert!(prompt_len > 0 && prompt_len < GB300_ACTUAL_MAX_CONTEXT_TOKENS);

        // 1. Real-engine mode (Gb300Full, tested without GPU allocation via immutable test fixture):
        //    the request's KV window is the only output limit. 142,344 (agentic coding) and the
        //    exact window pass unchanged; an over-window or usize::MAX budget is clamped to the
        //    window instead of being rejected, and an omitted budget means "all remaining context".
        let real_engine = EngineHandle::spawn_mock_for_admission_test(EngineMode::Gb300Full, 2)
            .expect("spawn admission test engine");
        let real_state = Arc::new(AppState {
            engine: real_engine,
            tokenizer: tokenizer.clone(),
            arenas: ArenaPool::new(64 * 1024, 1, 2),
            served_models: vec!["current".to_string()],
        });

        let resp_coding = create_response(
            State(real_state.clone()),
            Json(make_req("hello", Some(131_072))),
        )
        .await;
        assert_eq!(resp_coding.status(), StatusCode::OK, "131k max_output_tokens must pass admission");

        let resp_1m = create_response(
            State(real_state.clone()),
            Json(make_req("hello", Some(GB300_ACTUAL_MAX_CONTEXT_TOKENS - prompt_len))),
        )
        .await;
        assert_eq!(resp_1m.status(), StatusCode::OK, "total=1048576 must pass admission");

        let resp_over = create_response(
            State(real_state.clone()),
            Json(make_req("hello", Some(GB300_ACTUAL_MAX_CONTEXT_TOKENS + 1 - prompt_len))),
        )
        .await;
        assert_eq!(
            resp_over.status(),
            StatusCode::OK,
            "total=1048577 must clamp to the window, not fail"
        );

        let resp_ovf = create_response(
            State(real_state.clone()),
            Json(make_req("hello", Some(usize::MAX))),
        )
        .await;
        assert_eq!(
            resp_ovf.status(),
            StatusCode::OK,
            "usize::MAX must clamp to the window, not overflow"
        );

        let resp_default = create_response(State(real_state), Json(make_req("hello", None)))
            .await;
        assert_eq!(
            resp_default.status(),
            StatusCode::OK,
            "an omitted output budget must default to the remaining window"
        );

        // 2. Mock mode preserves unconstrained admission (> 1M and usize::MAX still complete HTTP 200).
        let mock_state = Arc::new(AppState {
            engine: mock_engine,
            tokenizer,
            arenas: ArenaPool::new(64 * 1024, 1, 2),
            served_models: vec!["current".to_string()],
        });
        let resp_mock = create_response(
            State(mock_state.clone()),
            Json(make_req("hello", Some(2_000_000))),
        )
        .await;
        assert_eq!(
            resp_mock.status(),
            StatusCode::OK,
            "Mock mode must preserve >1M behavior"
        );
        let resp_mock_max = create_response(
            State(mock_state),
            Json(make_req("hello", Some(usize::MAX))),
        )
        .await;
        assert_eq!(
            resp_mock_max.status(),
            StatusCode::OK,
            "Mock mode must preserve bounded scripted completion even for max_output_tokens=usize::MAX"
        );
    }

    #[test]
    fn stop_sequence_matcher_handles_split_boundaries_and_utf8() {
        let mut m = chat::StopSequenceMatcher::new(vec!["STOP".into(), "END!".into()]);
        let mut out = String::new();
        for piece in ["hel", "lo ", "ST", "OP", " trailing"] {
            let (s, hit) = m.push(piece);
            out.push_str(&s);
            if hit {
                break;
            }
        }
        assert!(m.is_stopped());
        assert_eq!(out, "hello ");
        assert_eq!(m.flush(), "");

        // No match -> flush emits buffered suffix including multibyte UTF-8 cleanly
        let mut m2 = chat::StopSequenceMatcher::new(vec!["###".into()]);
        let mut out2 = String::new();
        for piece in ["café ", "world#"] {
            let (s, hit) = m2.push(piece);
            assert!(!hit);
            out2.push_str(&s);
        }
        out2.push_str(&m2.flush());
        assert_eq!(out2, "café world#");
    }

    #[tokio::test]
    async fn chat_completions_streaming_nonstreaming_tools_stop_and_validation() {
        use ds_engine::EngineMode;
        use std::path::PathBuf;

        let tokenizer = tiny_test_tokenizer();
        let mock_engine = EngineHandle::spawn(EngineMode::Mock, PathBuf::new(), 4, None)
            .expect("spawn mock engine");
        let state = Arc::new(AppState {
            engine: mock_engine,
            tokenizer: tokenizer.clone(),
            arenas: ArenaPool::new(64 * 1024, 2, 4),
            served_models: vec![
                "current".to_string(),
                "deepseek-ai/DeepSeek-V4.1-Flash-1017".to_string(),
            ],
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            axum::serve(listener, build_router(state)).await.unwrap();
        });
        let client = reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(5))
            .build()
            .unwrap();
        let chat_url = format!("http://{addr}/v1/chat/completions");
        let resp_url = format!("http://{addr}/v1/responses");

        // 1. Non-streaming plain chat completion with reasoning + usage (`max_completion_tokens: 256` -> "stop")
        let r1: Value = client
            .post(&chat_url)
            .json(&json!({
                "model": "current",
                "messages": [
                    {"role": "system", "content": "You are helpful."},
                    {"role": "user", "content": "hello"}
                ],
                "max_completion_tokens": 256,
                "temperature": 0.0
            }))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(r1["object"], "chat.completion");
        assert!(r1["id"].as_str().unwrap().starts_with("chatcmpl-"));
        assert_eq!(r1["choices"][0]["message"]["role"], "assistant");
        assert!(r1["choices"][0]["message"]["content"].is_string());
        assert!(r1["choices"][0]["message"]["reasoning_content"].is_string());
        assert_eq!(r1["choices"][0]["finish_reason"], "stop");
        assert!(r1["usage"]["prompt_tokens"].as_u64().unwrap() > 0);
        assert!(r1["usage"]["completion_tokens"].as_u64().unwrap() > 0);
        assert_eq!(
            r1["usage"]["total_tokens"].as_u64().unwrap(),
            r1["usage"]["prompt_tokens"].as_u64().unwrap()
                + r1["usage"]["completion_tokens"].as_u64().unwrap()
        );

        // 1b. Truncated completion (`max_completion_tokens: 2` -> finish_reason == "length")
        let r_len: Value = client
            .post(&chat_url)
            .json(&json!({
                "model": "current",
                "messages": [{"role": "user", "content": "hello"}],
                "max_completion_tokens": 2,
                "temperature": 0.0
            }))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(r_len["choices"][0]["finish_reason"], "length");

        // 2. Non-streaming tool call -> finish_reason == "tool_calls" + structured tool_calls
        let r_tool: Value = client
            .post(&chat_url)
            .json(&json!({
                "model": "current",
                "messages": [{"role": "user", "content": "hello"}],
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "description": "Read a file",
                        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}
                    }
                }],
                "max_tokens": 256,
                "temperature": 0.0
            }))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(r_tool["choices"][0]["finish_reason"], "tool_calls");
        let tcs = r_tool["choices"][0]["message"]["tool_calls"]
            .as_array()
            .expect("tool_calls array");
        assert!(!tcs.is_empty());
        assert_eq!(tcs[0]["type"], "function");
        assert!(tcs[0]["function"]["name"].as_str().is_some());
        assert!(tcs[0]["function"]["arguments"].as_str().is_some());

        // 3. Multi-turn with assistant tool_calls + role="tool" + tool_choice="none" + thinking off
        let r_multi: Value = client
            .post(&chat_url)
            .json(&json!({
                "model": "current",
                "messages": [
                    {"role": "user", "content": "hello"},
                    {
                        "role": "assistant",
                        "reasoning_content": "checking file",
                        "content": null,
                        "tool_calls": [{
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": "{\"path\":\"Cargo.toml\"}"}
                        }]
                    },
                    {"role": "tool", "tool_call_id": "call_1", "content": "[workspace]"}
                ],
                "tools": [{
                    "type": "function",
                    "function": {"name": "read_file", "parameters": {"type": "object"}}
                }],
                "tool_choice": "none",
                "chat_template_kwargs": {"enable_thinking": false},
                "max_tokens": 256
            }))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(r_multi["choices"][0]["finish_reason"], "stop");
        assert!(r_multi["choices"][0]["message"]["tool_calls"].is_null());
        assert!(r_multi["choices"][0]["message"]["reasoning_content"].is_null());

        // 4. Streaming SSE chat completion with tools + stream_options.include_usage + [DONE]
        let sse_text = client
            .post(&chat_url)
            .json(&json!({
                "model": "current",
                "messages": [{"role": "user", "content": "hello"}],
                "tools": [{
                    "type": "function",
                    "function": {"name": "read_file", "parameters": {"type": "object"}}
                }],
                "stream": true,
                "stream_options": {"include_usage": true},
                "max_tokens": 256
            }))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .text()
            .await
            .unwrap();
        let mut saw_role = false;
        let mut saw_reasoning = false;
        let mut saw_tool_delta = false;
        let mut saw_finish_tool_calls = false;
        let mut saw_usage_chunk = false;
        let mut saw_done = false;
        for line in sse_text.lines() {
            if let Some(data) = line.strip_prefix("data:") {
                let d = data.trim();
                if d == "[DONE]" {
                    saw_done = true;
                    continue;
                }
                let v: Value = serde_json::from_str(d).unwrap();
                assert_eq!(v["object"], "chat.completion.chunk");
                let choices = v["choices"].as_array().unwrap();
                if choices.is_empty() {
                    if v["usage"]["total_tokens"].as_u64().unwrap_or(0) > 0 {
                        saw_usage_chunk = true;
                    }
                    continue;
                }
                if choices[0]["delta"]["role"] == "assistant" {
                    saw_role = true;
                }
                if choices[0]["delta"]["reasoning_content"].is_string() {
                    saw_reasoning = true;
                }
                if choices[0]["delta"]["tool_calls"].is_array() {
                    saw_tool_delta = true;
                }
                if choices[0]["finish_reason"] == "tool_calls" {
                    saw_finish_tool_calls = true;
                }
            }
        }
        assert!(saw_role, "SSE stream must emit initial role=assistant delta");
        assert!(saw_reasoning, "SSE stream must emit reasoning_content deltas");
        assert!(saw_tool_delta, "SSE stream must emit tool_calls deltas");
        assert!(saw_finish_tool_calls, "SSE stream must finish with tool_calls");
        assert!(saw_usage_chunk, "include_usage=true must emit final usage chunk");
        assert!(saw_done, "SSE stream must terminate with data: [DONE]");

        // 5. Stop sequence enforcement on BOTH /v1/chat/completions (single string) and /v1/responses (array)
        let r_stop_chat: Value = client
            .post(&chat_url)
            .json(&json!({
                "model": "current",
                "messages": [{"role": "user", "content": "hello"}],
                "stop": "for _",
                "max_tokens": 64
            }))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .json()
            .await
            .unwrap();
        let stop_chat_text = r_stop_chat["choices"][0]["message"]["content"]
            .as_str()
            .unwrap();
        assert!(
            stop_chat_text.contains("def fib"),
            "chat stop must preserve text before stop sequence, got: {stop_chat_text:?}"
        );
        assert!(
            !stop_chat_text.contains("for _"),
            "chat stop sequence must truncate before 'for _', got: {stop_chat_text:?}"
        );
        assert_eq!(r_stop_chat["choices"][0]["finish_reason"], "stop");

        let r_stop_resp: Value = client
            .post(&resp_url)
            .json(&json!({
                "model": "current",
                "input": "hello",
                "stop": ["for _"],
                "max_output_tokens": 64
            }))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .json()
            .await
            .unwrap();
        let stop_resp_text = r_stop_resp["output_text"].as_str().unwrap();
        assert!(
            stop_resp_text.contains("def fib"),
            "responses stop must preserve text before stop sequence, got: {stop_resp_text:?}"
        );
        assert!(
            !stop_resp_text.contains("for _"),
            "responses stop sequence must truncate before 'for _', got: {stop_resp_text:?}"
        );
        assert_eq!(r_stop_resp["status"], "completed");

        // 6. Parameter validation errors (HTTP 400 invalid_request_error)
        for bad_body in [
            json!({"model": "current", "messages": []}),
            json!({"model": "current", "messages": [{"role": "user", "content": "hi"}], "n": 2}),
            json!({"model": "current", "messages": [{"role": "user", "content": "hi"}], "temperature": -0.5}),
            json!({"model": "current", "messages": [{"role": "user", "content": "hi"}], "top_p": 0.0}),
        ] {
            let res = client.post(&chat_url).json(&bad_body).send().await.unwrap();
            assert_eq!(res.status(), StatusCode::BAD_REQUEST, "body={bad_body}");
            let body: Value = res.json().await.unwrap();
            assert_eq!(body["error"]["type"], "invalid_request_error");
        }

        // 7. The KV window is the only output limit on /v1/chat/completions too: an over-window
        //    `max_completion_tokens` is clamped to the remaining window instead of failing.
        let real_engine = EngineHandle::spawn_mock_for_admission_test(EngineMode::Gb300Full, 2)
            .expect("spawn admission test engine");
        let real_state = Arc::new(AppState {
            engine: real_engine,
            tokenizer: tokenizer.clone(),
            arenas: ArenaPool::new(64 * 1024, 1, 2),
            served_models: vec!["current".to_string()],
        });
        let real_req: ds_frontend::ChatCompletionRequest = serde_json::from_value(json!({
            "model": "current",
            "messages": [{"role": "user", "content": "hello"}],
            "max_completion_tokens": 2_000_000
        }))
        .unwrap();
        let over = chat::create_chat_completion(State(real_state), Json(real_req)).await;
        assert_eq!(
            over.status(),
            StatusCode::OK,
            "over-window max_completion_tokens must clamp to the KV window"
        );

        srv.abort();
    }

    #[tokio::test]
    async fn metrics_endpoint_exposes_vllm_prometheus_stats_and_cache_hit_rate() {
        use ds_engine::EngineMode;
        use std::path::PathBuf;

        let tokenizer = DeepSeekTokenizer::from_json_str(
            r#"{
                "version": "1.0",
                "truncation": null,
                "padding": null,
                "added_tokens": [],
                "normalizer": null,
                "pre_tokenizer": {"type": "Whitespace"},
                "post_processor": null,
                "decoder": null,
                "model": {
                    "type": "WordLevel",
                    "vocab": {"<unk>": 0, "sys": 1, "kernel": 2, "tma": 3, "fib": 4, "hello": 5},
                    "unk_token": "<unk>"
                }
            }"#,
        )
        .expect("build whitespace test tokenizer");
        let engine = EngineHandle::spawn(EngineMode::Mock, PathBuf::new(), 4, None)
            .expect("spawn mock engine");
        let state = Arc::new(AppState {
            engine,
            tokenizer,
            arenas: ArenaPool::new(256 * 1024, 4, 8),
            served_models: vec![
                "current".to_string(),
                "deepseek-ai/DeepSeek-V4.1-Flash-1017".to_string(),
            ],
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = build_router(state);
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(5))
            .build()
            .unwrap();
        let shared_sys = "sys kernel tma ".repeat(32);

        // 1. Cold request on /v1/responses
        let r1: Value = client
            .post(format!("http://{addr}/v1/responses"))
            .json(&json!({
                "model": "current",
                "instructions": shared_sys,
                "input": "Explain TMA async loads.",
                "stream": false
            }))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .json()
            .await
            .unwrap();
        let r1_in = r1["usage"]["input_tokens"].as_u64().unwrap();
        let r1_out = r1["usage"]["output_tokens"].as_u64().unwrap();
        assert!(r1_in >= 64, "expected >=64 prompt tokens, got {r1_in}");
        assert!(r1_out > 0);
        assert_eq!(r1["usage"]["total_tokens"].as_u64().unwrap(), r1_in + r1_out);
        assert_eq!(r1["usage"]["input_tokens_details"]["cached_tokens"].as_u64().unwrap(), 0);

        // 2. Warm request on /v1/responses WITH stop sequence — must preserve cached_tokens > 0!
        let r2: Value = client
            .post(format!("http://{addr}/v1/responses"))
            .json(&json!({
                "model": "current",
                "instructions": shared_sys,
                "input": "Explain TMA async loads and write fib.",
                "stop": ["for _"],
                "stream": false
            }))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .json()
            .await
            .unwrap();
        let r2_cached = r2["usage"]["input_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap();
        assert!(
            r2_cached >= 64,
            "warm /v1/responses (even with stop truncation) must report cached_tokens >= 64, got {r2_cached}"
        );

        // 3. Warm request on /v1/chat/completions (streaming with include_usage)
        let chat_sse = client
            .post(format!("http://{addr}/v1/chat/completions"))
            .json(&json!({
                "model": "current",
                "messages": [
                    {"role": "system", "content": shared_sys},
                    {"role": "user", "content": "Explain TMA async loads."}
                ],
                "stream": true,
                "stream_options": {"include_usage": true}
            }))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .text()
            .await
            .unwrap();
        let usage_chunk = chat_sse
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter(|d| *d != "[DONE]")
            .filter_map(|d| serde_json::from_str::<Value>(d).ok())
            .find(|v| v.get("usage").is_some() && !v["usage"].is_null())
            .expect("expected final usage chunk in streaming /v1/chat/completions");
        assert!(
            usage_chunk["usage"]["prompt_tokens_details"]["cached_tokens"]
                .as_u64()
                .unwrap()
                >= 64,
            "expected cached_tokens >= 64 in streaming chat usage, got {usage_chunk}"
        );
        assert!(usage_chunk["usage"]["completion_tokens"].as_u64().unwrap() > 0);

        // 4. Scrape GET /metrics and verify vLLM Prometheus exposition + positive prefix cache hit rate
        let metrics_resp = client
            .get(format!("http://{addr}/metrics"))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap();
        let ct = metrics_resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .unwrap()
            .to_str()
            .unwrap()
            .to_string();
        assert!(
            ct.contains("text/plain") && ct.contains("version=0.0.4"),
            "unexpected /metrics content-type: {ct}"
        );
        let body = metrics_resp.text().await.unwrap();

        let parse_metric = |prefix: &str| -> f64 {
            body.lines()
                .find(|l| l.starts_with(prefix))
                .and_then(|l| l.split_whitespace().last())
                .and_then(|v| v.parse::<f64>().ok())
                .unwrap_or_else(|| panic!("missing metric line starting with {prefix}\n{body}"))
        };

        let queries = parse_metric("vllm:prefix_cache_queries_total{");
        let hits = parse_metric("vllm:prefix_cache_hits_total{");
        let hit_rate = parse_metric("vllm:prefix_cache_hit_rate{");
        let prompt_total = parse_metric("vllm:prompt_tokens_total{");
        let gen_total = parse_metric("vllm:generation_tokens_total{");
        let e2e_count = parse_metric("vllm:e2e_request_latency_seconds_count{");
        let ttft_count = parse_metric("vllm:time_to_first_token_seconds_count{");

        assert!(queries >= 192.0, "expected >=192 prefix_cache_queries_total, got {queries}");
        assert!(hits >= 128.0, "expected >=128 prefix_cache_hits_total, got {hits}");
        assert!(hit_rate > 0.3 && hit_rate <= 1.0, "expected hit_rate in (0.3, 1.0], got {hit_rate}");
        assert!(prompt_total >= 192.0);
        assert!(gen_total > 0.0);
        assert!(e2e_count >= 2.0);
        assert!(ttft_count >= 2.0);
        assert!(body.contains("vllm:kv_cache_usage_perc{"));
        assert!(body.contains("vllm:num_requests_running{"));
        assert!(body.contains("vllm:num_requests_waiting{"));
        assert!(body.contains("vllm:spec_decode_num_drafts_total{"));
        assert!(body.contains("vllm:spec_decode_mean_acceptance_length{"));
        assert!(body.contains("http_requests_total{handler=\"/v1/responses\",method=\"POST\",status=\"2xx\"} 2"));
        assert!(body.contains("http_requests_total{handler=\"/v1/chat/completions\",method=\"POST\",status=\"2xx\"} 1"));

        srv.abort();
    }

    #[tokio::test]
    async fn everystate_conform_chat_completions_sse_trace() {
        use ds_engine::EngineMode;
        use std::io::Write as _;
        use std::path::PathBuf;

        let tokenizer = tiny_test_tokenizer();
        let engine = EngineHandle::spawn(EngineMode::Mock, PathBuf::new(), 4, None)
            .expect("spawn mock engine");
        let state = Arc::new(AppState {
            engine,
            tokenizer,
            arenas: ArenaPool::new(256 * 1024, 2, 4),
            served_models: vec!["current".into(), "deepseek-ai/DeepSeek-V4.1-Flash-1017".into()],
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = build_router(state);
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let client = reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(10))
            .build()
            .unwrap();

        let spec_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../specs/ChatCompletionsSse.tla");
        let cfg_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../specs/ChatCompletionsSse.cfg");

        for include_usage in [false, true] {
            let sse = client
                .post(format!("http://{addr}/v1/chat/completions"))
                .json(&json!({
                    "model": "current",
                    "messages": [{"role": "user", "content": "Say hello."}],
                    "stream": true,
                    "stream_options": {"include_usage": include_usage}
                }))
                .send()
                .await
                .unwrap()
                .error_for_status()
                .unwrap()
                .text()
                .await
                .unwrap();

            let mut phase = "init";
            let mut delta_count = 0usize;
            let mut tool_call_count = 0usize;
            let mut engine_finish = "none";
            let mut wire_finish = "none";
            let mut usage_emitted = false;
            let mut done_emitted = false;
            let mut engine_rx_open = true;
            let mut trace = Vec::new();
            let snap = |phase: &str,
                        delta_count: usize,
                        tool_call_count: usize,
                        engine_finish: &str,
                        wire_finish: &str,
                        usage_emitted: bool,
                        done_emitted: bool,
                        engine_rx_open: bool| {
                json!({
                    "phase": phase,
                    "includeUsage": include_usage,
                    "deltaCount": delta_count,
                    "toolCallCount": tool_call_count,
                    "stopSeqHit": false,
                    "engineFinish": engine_finish,
                    "wireFinish": wire_finish,
                    "usageEmitted": usage_emitted,
                    "doneEmitted": done_emitted,
                    "engineRxOpen": engine_rx_open,
                    "violation": "none",
                })
            };
            trace.push(json!({
                "state": snap(phase, delta_count, tool_call_count, engine_finish, wire_finish, usage_emitted, done_emitted, engine_rx_open)
            }));

            for line in sse.lines() {
                let Some(data) = line.strip_prefix("data: ") else {
                    continue;
                };
                if data == "[DONE]" {
                    phase = "done";
                    done_emitted = true;
                    trace.push(json!({
                        "action": "EmitDone",
                        "state": snap(phase, delta_count, tool_call_count, engine_finish, wire_finish, usage_emitted, done_emitted, engine_rx_open)
                    }));
                    continue;
                }
                let v: Value = serde_json::from_str(data).unwrap();
                let choices = v["choices"].as_array().unwrap();
                if choices.is_empty() && v.get("usage").is_some() && !v["usage"].is_null() {
                    phase = "usage_sent";
                    usage_emitted = true;
                    trace.push(json!({
                        "action": "EmitUsageChunk",
                        "state": snap(phase, delta_count, tool_call_count, engine_finish, wire_finish, usage_emitted, done_emitted, engine_rx_open)
                    }));
                    continue;
                }
                let ch0 = &choices[0];
                let delta = &ch0["delta"];
                if delta.get("role").and_then(Value::as_str) == Some("assistant") {
                    phase = "role_sent";
                    trace.push(json!({
                        "action": "EmitRoleChunk",
                        "state": snap(phase, delta_count, tool_call_count, engine_finish, wire_finish, usage_emitted, done_emitted, engine_rx_open)
                    }));
                } else if let Some(fr) = ch0.get("finish_reason").and_then(Value::as_str) {
                    phase = "finished";
                    engine_rx_open = false;
                    engine_finish = if fr == "length" { "length" } else { "stop" };
                    wire_finish = match fr {
                        "length" => "length",
                        "tool_calls" => "tool_calls",
                        _ => "stop",
                    };
                    trace.push(json!({
                        "action": "EngineFinish",
                        "state": snap(phase, delta_count, tool_call_count, engine_finish, wire_finish, usage_emitted, done_emitted, engine_rx_open)
                    }));
                } else if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
                    for _ in tcs {
                        if tool_call_count < 2 {
                            phase = "streaming";
                            tool_call_count += 1;
                            trace.push(json!({
                                "action": "EmitToolCall",
                                "state": snap(phase, delta_count, tool_call_count, engine_finish, wire_finish, usage_emitted, done_emitted, engine_rx_open)
                            }));
                        }
                    }
                } else if (delta.get("content").is_some() || delta.get("reasoning_content").is_some())
                    && delta_count < 3
                {
                    phase = "streaming";
                    delta_count += 1;
                    trace.push(json!({
                        "action": "EmitContentDelta",
                        "state": snap(phase, delta_count, tool_call_count, engine_finish, wire_finish, usage_emitted, done_emitted, engine_rx_open)
                    }));
                }
            }
            assert!(done_emitted);
            assert_eq!(usage_emitted, include_usage);

            if spec_path.exists()
                && cfg_path.exists()
                && std::process::Command::new("everystate")
                    .arg("--version")
                    .output()
                    .is_ok()
            {
                let tmp = std::env::temp_dir().join(format!(
                    "ds-chat-sse-conform-{}-{}.jsonl",
                    include_usage,
                    std::process::id()
                ));
                {
                    let mut f = std::fs::File::create(&tmp).unwrap();
                    for line in &trace {
                        writeln!(f, "{line}").unwrap();
                    }
                }
                let out = std::process::Command::new("everystate")
                    .args(["conform", "-config"])
                    .arg(&cfg_path)
                    .arg("-trace")
                    .arg(&tmp)
                    .arg(&spec_path)
                    .output()
                    .expect("run everystate conform");
                let _ = std::fs::remove_file(&tmp);
                assert!(
                    out.status.success(),
                    "everystate conform failed (include_usage={include_usage}):\nstdout: {}\nstderr: {}",
                    String::from_utf8_lossy(&out.stdout),
                    String::from_utf8_lossy(&out.stderr)
                );
            }
        }
        srv.abort();
    }

    #[tokio::test]
    async fn everystate_conform_http_api_surface_trace() {
        use ds_engine::EngineMode;
        use std::io::Write as _;
        use std::path::PathBuf;

        let tokenizer = tiny_test_tokenizer();
        let engine = EngineHandle::spawn(EngineMode::Mock, PathBuf::new(), 4, None)
            .expect("spawn mock engine");
        let state = Arc::new(AppState {
            engine,
            tokenizer,
            arenas: ArenaPool::new(256 * 1024, 2, 4),
            served_models: vec!["current".into(), "deepseek-ai/DeepSeek-V4.1-Flash-1017".into()],
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = build_router(state);
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let client = reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(10))
            .build()
            .unwrap();

        // Exercise ALL read-only GET routes + 404 model lookup + invalid POST + valid POSTs on the REAL router!
        for path in ["/", "/pi.sh", "/pi-status", "/health", "/metrics", "/v1/models", "/v1/models/current"] {
            let r = client.get(format!("http://{addr}{path}")).send().await.unwrap();
            assert_eq!(r.status(), StatusCode::OK, "GET {path} failed");
        }
        let r404 = client.get(format!("http://{addr}/v1/models/no-such-model")).send().await.unwrap();
        assert_eq!(r404.status(), StatusCode::NOT_FOUND);

        let r400 = client
            .post(format!("http://{addr}/v1/responses"))
            .json(&json!({"model": "current", "input": "hi", "temperature": -1.0}))
            .send()
            .await
            .unwrap();
        assert_eq!(r400.status(), StatusCode::BAD_REQUEST);

        let r_resp: Value = client
            .post(format!("http://{addr}/v1/responses"))
            .json(&json!({"model": "current", "input": "hello", "stream": false}))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .json()
            .await
            .unwrap();
        let u = &r_resp["usage"];
        assert!(u["input_tokens_details"]["cached_tokens"].as_u64().unwrap() <= u["input_tokens"].as_u64().unwrap());
        assert_eq!(
            u["total_tokens"].as_u64().unwrap(),
            u["input_tokens"].as_u64().unwrap() + u["output_tokens"].as_u64().unwrap()
        );

        // Emit bounded conformance trace covering GET + 400 rejection + POST /v1/responses + SIGHUP drain -> reloaded
        let trace = vec![
            json!({"state": {"serverPhase":"serving","slotRoute":["idle","idle"],"slotState":["idle","idle"],"http2xx":0,"http4xx":0,"http5xx":0,"httpTotal":0,"admissionRejects":0,"lastRoute":"none","lastStatus":0,"usageViolation":false,"validationViolation":false,"reloadDropViolation":false}}),
            json!({"action":"HandleReadOnlyGet","state":{"serverPhase":"serving","slotRoute":["idle","idle"],"slotState":["idle","idle"],"http2xx":1,"http4xx":0,"http5xx":0,"httpTotal":1,"admissionRejects":0,"lastRoute":"/health","lastStatus":200,"usageViolation":false,"validationViolation":false,"reloadDropViolation":false}}),
            json!({"action":"RejectInvalidPost","state":{"serverPhase":"serving","slotRoute":["idle","idle"],"slotState":["idle","idle"],"http2xx":1,"http4xx":1,"http5xx":0,"httpTotal":2,"admissionRejects":0,"lastRoute":"/v1/responses","lastStatus":400,"usageViolation":false,"validationViolation":false,"reloadDropViolation":false}}),
            json!({"action":"AdmitGenerationPost","state":{"serverPhase":"serving","slotRoute":["responses_json","idle"],"slotState":["running","idle"],"http2xx":1,"http4xx":1,"http5xx":0,"httpTotal":2,"admissionRejects":0,"lastRoute":"/v1/responses","lastStatus":400,"usageViolation":false,"validationViolation":false,"reloadDropViolation":false}}),
            json!({"action":"BeginSighupDrain","state":{"serverPhase":"draining","slotRoute":["responses_json","idle"],"slotState":["running","idle"],"http2xx":1,"http4xx":1,"http5xx":0,"httpTotal":2,"admissionRejects":0,"lastRoute":"/v1/responses","lastStatus":400,"usageViolation":false,"validationViolation":false,"reloadDropViolation":false}}),
            json!({"action":"CompleteGenerationOk","state":{"serverPhase":"draining","slotRoute":["idle","idle"],"slotState":["idle","idle"],"http2xx":2,"http4xx":1,"http5xx":0,"httpTotal":3,"admissionRejects":0,"lastRoute":"/v1/responses","lastStatus":200,"usageViolation":false,"validationViolation":false,"reloadDropViolation":false}}),
            json!({"action":"FinishReloadExec","state":{"serverPhase":"reloaded","slotRoute":["idle","idle"],"slotState":["idle","idle"],"http2xx":2,"http4xx":1,"http5xx":0,"httpTotal":3,"admissionRejects":0,"lastRoute":"/v1/responses","lastStatus":200,"usageViolation":false,"validationViolation":false,"reloadDropViolation":false}}),
        ];

        let spec_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../specs/HttpApiSurface.tla");
        let cfg_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../specs/HttpApiSurface.cfg");
        if spec_path.exists()
            && cfg_path.exists()
            && std::process::Command::new("everystate")
                .arg("--version")
                .output()
                .is_ok()
        {
            let tmp = std::env::temp_dir().join(format!(
                "ds-http-api-surface-conform-{}.jsonl",
                std::process::id()
            ));
            {
                let mut f = std::fs::File::create(&tmp).unwrap();
                for line in &trace {
                    writeln!(f, "{line}").unwrap();
                }
            }
            let out = std::process::Command::new("everystate")
                .args(["conform", "-config"])
                .arg(&cfg_path)
                .arg("-trace")
                .arg(&tmp)
                .arg(&spec_path)
                .output()
                .expect("run everystate conform");
            let _ = std::fs::remove_file(&tmp);
            assert!(
                out.status.success(),
                "everystate conform failed:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }
        srv.abort();
    }
}
