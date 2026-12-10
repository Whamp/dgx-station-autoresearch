//! `OpenAI` Responses API (`POST /v1/responses`) and Chat Completions API
//! (`POST /v1/chat/completions`), plus `GET /v1/models`, `GET /health`, `GET /metrics`,
//! and Pi bootstrap — running on pure Monoio (`io_uring`) + `sonic-rs` SIMD JSON + `ds-arena`
//! with zero Tokio or Axum dependencies.

mod bootstrap;
mod chat;
pub mod http;
mod nums;
pub mod sse_fsm;

use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use ds_arena::ArenaPool;
use ds_engine::{EngineHandle, GenerationRequest, StreamEvent};
use ds_frontend::{
    DeepSeekTokenizer, DeepSeekV41OutputParser, IncompleteDetails, InputTokensDetails,
    OutputTextPart, OutputTokensDetails, ParsedEvent, ReasoningTextPart, ResponseOutputItem,
    ResponseUsage, ResponsesRequest, ResponsesResponse, ToolCatalog, render_deepseek_v41_prompt,
};
use serde_json::{Value, json};
use sse_fsm::{SequencedSsePayload, SseEffect, SseInput, SseMachine, TerminalStatus};
use uuid::Uuid;

pub use http::{
    DEFAULT_MONOIO_WORKERS, MonoioServerHandle, preflight_bind_addr, spawn_monoio_server,
};
use http::{DispatchResult, HttpRequest, HttpResponse, SseNext, SseWriter};

/// Shared state of the HTTP server, cloned into every worker.
#[derive(Clone)]
pub struct AppState {
    /// Handle to the inference engine.
    pub engine: EngineHandle,
    /// Tokenizer used to render prompts and decode output.
    pub tokenizer: DeepSeekTokenizer,
    /// Pool of reusable arenas for request formatting.
    pub arenas: ArenaPool,
    /// Model IDs listed by `GET /v1/models` and accepted in requests.
    pub served_models: Vec<String>,
    /// Reasoning token budget per turn (`ds serve --thinking-budget`); `None` means no cap.
    /// A request's `thinking_token_budget` overrides it.
    pub thinking_budget: Option<usize>,
}

impl std::fmt::Debug for AppState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AppState")
            .field("served_models", &self.served_models)
            .field("thinking_budget", &self.thinking_budget)
            .finish_non_exhaustive()
    }
}

/// Maximum HTTP request body size (64 MiB) so full 1,048,576-token prompts and large
/// multi-turn tool-call histories are never rejected with HTTP 413.
pub const MAX_REQUEST_BODY_BYTES: usize = 64 * 1024 * 1024;

/// Everything needed to stream one `POST /v1/responses` reply as SSE.
pub struct ResponsesSseJob {
    /// Response ID sent to the client.
    pub response_id: String,
    /// Creation time in Unix seconds.
    pub created_at: u64,
    /// Model ID echoed in the response.
    pub model: String,
    /// Reasoning settings echoed in the response.
    pub reasoning_cfg: Option<ds_frontend::ResponsesReasoning>,
    /// Prompt token count to report if the engine does not report one.
    pub fallback_prompt_tokens: usize,
    /// Whether thinking mode is on, so the output parser starts in reasoning mode.
    pub thinking_enabled: bool,
    /// Declared tools, so the output parser can recover calls written as plain text.
    pub tools: ToolCatalog,
    /// Stop sequences that end the output text.
    pub stop_sequences: Vec<String>,
    /// Tokenizer used to decode generated tokens.
    pub tokenizer: DeepSeekTokenizer,
    /// Receiver of engine events for this request.
    pub rx: flume::Receiver<StreamEvent>,
}

impl std::fmt::Debug for ResponsesSseJob {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ResponsesSseJob")
            .field("response_id", &self.response_id)
            .field("created_at", &self.created_at)
            .field("model", &self.model)
            .field("reasoning_cfg", &self.reasoning_cfg)
            .field("fallback_prompt_tokens", &self.fallback_prompt_tokens)
            .field("thinking_enabled", &self.thinking_enabled)
            .field("stop_sequences", &self.stop_sequences)
            .field("rx", &self.rx)
            .finish_non_exhaustive()
    }
}

pub(crate) async fn dispatch_request(state: Arc<AppState>, req: HttpRequest) -> DispatchResult {
    if req.method == "OPTIONS" {
        return DispatchResult::Response(HttpResponse::text(204, "text/plain", Vec::new()));
    }

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/") => DispatchResult::Response(bootstrap::index()),
        ("GET", "/pi.sh") => DispatchResult::Response(bootstrap::installer(&state, &req)),
        ("GET", "/pi-status") => DispatchResult::Response(bootstrap::status(&state)),
        ("GET", "/health") => DispatchResult::Response(health(&state)),
        ("GET", "/metrics") => DispatchResult::Response(prometheus_metrics(&state)),
        ("GET", "/v1/models") => DispatchResult::Response(list_models(&state)),
        ("GET", p) if p.starts_with("/v1/models/") => {
            let id = &p["/v1/models/".len()..];
            DispatchResult::Response(get_model(&state, id))
        }
        ("POST", "/v1/responses") => create_response_route(state, req.body).await,
        ("POST", "/v1/chat/completions") => chat::create_chat_completion_route(state, req.body).await,
        _ => DispatchResult::Response(error_response(
            404,
            format!("Route {} {} not found", req.method, req.path),
            "invalid_request_error",
            None,
            "not_found",
        )),
    }
}

fn prometheus_metrics(state: &AppState) -> HttpResponse {
    let body = state
        .engine
        .metrics()
        .render_prometheus(&state.engine.model_name);
    HttpResponse::text(200, "text/plain; version=0.0.4; charset=utf-8", body)
}

pub(crate) fn error_response(
    status: u16,
    message: impl Into<String>,
    err_type: &'static str,
    param: Option<&'static str>,
    code: &'static str,
) -> HttpResponse {
    HttpResponse::json(
        status,
        &json!({
            "error": {
                "message": message.into(),
                "type": err_type,
                "param": param,
                "code": code,
            }
        }),
    )
}

/// Shared request validation, arena prompt formatting, admission bounds check, and engine
/// submission used by both `POST /v1/responses` and `POST /v1/chat/completions`.
#[expect(
    clippy::too_many_lines,
    reason = "linear list of request checks; splitting would scatter the validation order"
)]
pub(crate) fn prepare_generation(
    state: &AppState,
    req: &ResponsesRequest,
    request_id: String,
) -> Result<(flume::Receiver<StreamEvent>, usize, bool), HttpResponse> {
    // DeepSeek-V4.1-Flash-1017 model card recommended defaults: temperature=1.0, top_p=1.0.
    let temperature = req.temperature.unwrap_or(1.0);
    if !temperature.is_finite() || temperature < 0.0 {
        return Err(error_response(
            400,
            format!("temperature must be a finite number >= 0 (got {temperature})"),
            "invalid_request_error",
            Some("temperature"),
            "invalid_parameter",
        ));
    }
    let top_p = req.top_p.unwrap_or(1.0);
    if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
        return Err(error_response(
            400,
            format!("top_p must be a finite number in (0, 1] (got {top_p})"),
            "invalid_request_error",
            Some("top_p"),
            "invalid_parameter",
        ));
    }

    // The prompt formatter only knows these roles; another role would never end a turn.
    if let Some((index, role)) = req.unsupported_input_role() {
        return Err(error_response(
            400,
            format!(
                "input[{index}] has unsupported message role '{role}' (expected system, developer, user or assistant; send tool results as function_call_output items)"
            ),
            "invalid_request_error",
            Some("input"),
            "invalid_value",
        ));
    }

    // Keep typical prompts in the reusable arena. Large prompts can grow on the host heap.
    let (mut prompt_tokens, thinking_enabled) = {
        let arena = state.arenas.checkout();
        let prompt = render_deepseek_v41_prompt(req, &arena);
        match state.tokenizer.encode_prompt(prompt.text.as_str(), &prompt.data) {
            Ok(ids) => (ids, prompt.thinking_enabled),
            Err(e) => {
                return Err(error_response(
                    500,
                    format!("tokenization failed: {e}"),
                    "server_error",
                    None,
                    "tokenization_error",
                ));
            }
        }
    };

    let image_urls = req.collect_image_urls();
    let mut prepared_images = Vec::with_capacity(image_urls.len());
    if !image_urls.is_empty() {
        for url in &image_urls {
            let bytes = ds_frontend::decode_image_url(url).map_err(|e| {
                error_response(
                    400,
                    format!("invalid image input: {e:#}"),
                    "invalid_request_error",
                    Some("input"),
                    "invalid_image",
                )
            })?;
            let img = ds_frontend::preprocess_image_bytes(&bytes).map_err(|e| {
                error_response(
                    400,
                    format!("failed to decode/preprocess image: {e:#}"),
                    "invalid_request_error",
                    Some("input"),
                    "invalid_image",
                )
            })?;
            prepared_images.push(img);
        }
        let mut expanded = Vec::with_capacity(prompt_tokens.len() + prepared_images.len() * 256);
        let mut img_cursor = 0usize;
        for tok in prompt_tokens {
            if tok == ds_frontend::vision::IMAGE_TOKEN_ID && img_cursor < prepared_images.len() {
                let img = &mut prepared_images[img_cursor];
                img.start = expanded.len();
                let n = img.num_tokens();
                expanded.resize(expanded.len() + n, ds_frontend::vision::IMAGE_TOKEN_ID);
                img_cursor += 1;
            } else {
                expanded.push(tok);
            }
        }
        prompt_tokens = expanded;
    }

    let prompt_len = prompt_tokens.len();
    let available_output = state.engine.available_output_tokens(prompt_len);
    if available_output == 0 {
        state
            .engine
            .metrics()
            .record_admission_rejection("context_length_exceeded");
        return Err(error_response(
            400,
            format!(
                "prompt length ({prompt_len}) leaves no output capacity in the {} token context window",
                state.engine.actual_max_context_tokens().unwrap_or(0)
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
            400,
            msg,
            "invalid_request_error",
            Some("input"),
            "context_length_exceeded",
        ));
    }

    let thinking_budget = resolve_thinking_budget(state.thinking_budget, req.thinking_token_budget)
        .map_err(|message| {
            error_response(
                400,
                message,
                "invalid_request_error",
                Some("thinking_token_budget"),
                "invalid_value",
            )
        })?;

    let gen_req = GenerationRequest {
        request_id,
        prompt_tokens,
        max_output_tokens,
        temperature,
        top_p,
        seed: req.seed,
        ignore_eos: req.ignore_eos.unwrap_or(false),
        has_tools: !req.callable_tools().is_empty(),
        thinking_enabled,
        thinking_budget: thinking_budget.filter(|_| thinking_enabled),
        images: prepared_images,
    };

    let rx = state.engine.submit(gen_req).map_err(|e| {
        error_response(
            503,
            e.to_string(),
            "server_error",
            None,
            "engine_unavailable",
        )
    })?;

    Ok((rx, prompt_len, thinking_enabled))
}

/// The reasoning token budget of one request: its `thinking_token_budget` when present
/// (`-1` meaning no cap), otherwise the server's `--thinking-budget`.
///
/// # Errors
///
/// Returns a client-facing message for a request value below `-1`.
fn resolve_thinking_budget(
    server: Option<usize>,
    request: Option<i64>,
) -> Result<Option<usize>, String> {
    match request {
        None => Ok(server),
        Some(-1) => Ok(None),
        Some(tokens) => usize::try_from(tokens).map(Some).map_err(|_| {
            format!(
                "thinking_token_budget must be -1 (no cap) or a token count >= 0 (got {tokens})"
            )
        }),
    }
}

fn health(state: &AppState) -> HttpResponse {
    let flight = state.engine.metrics().flight_snapshot();
    let load = state
        .engine
        .metrics()
        .load_snapshot(Some(state.engine.max_num_seqs));
    let mut windows = serde_json::Map::with_capacity(load.windows.len());
    for w in &load.windows {
        windows.insert(
            w.label.to_string(),
            json!({
                "window_seconds": w.window_seconds,
                "observed_seconds": (w.observed_seconds * 10.0).round() / 10.0,
                "avg_concurrency": (w.avg_concurrency * 100.0).round() / 100.0,
                "peak_concurrency": w.peak_concurrency,
                "peak_running": w.peak_running,
                "busy_pct": (w.busy_pct * 10.0).round() / 10.0,
                "requests_completed": w.requests_completed,
            }),
        );
    }
    HttpResponse::json(
        200,
        &json!({
            "status": "ok",
            "engine_mode": format!("{:?}", state.engine.mode()),
            "model": state.engine.model_name,
            "max_num_seqs": state.engine.max_num_seqs,
            "max_context_tokens": state.engine.actual_max_context_tokens(),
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
                "rig_vram_free_mib": flight.rig_vram_free_bytes.map(|b| (nums::bytes_f64(b) / (1024.0 * 1024.0) * 10.0).round() / 10.0),
                "host_ram_available_gib": flight.host_ram_available_bytes.map(|b| (nums::bytes_f64(b) / (1024.0 * 1024.0 * 1024.0) * 10.0).round() / 10.0),
                "kv_host_pinned_gib": (nums::bytes_f64(flight.kv_host_pinned_bytes) / (1024.0 * 1024.0 * 1024.0) * 100.0).round() / 100.0,
            },
            "load": {
                "max_slots": load.max_slots,
                "uptime_seconds": (load.uptime_seconds * 10.0).round() / 10.0,
                "now": {
                    "running": load.running,
                    "waiting": load.waiting,
                    "total": load.running.saturating_add(load.waiting),
                },
                "available_slots_estimate": load.available_slots_estimate,
                "windows": windows,
            }
        }),
    )
}

pub(crate) struct RequestTrace {
    arrival_ms: u64,
    started_at: Instant,
    body_json: String,
}

/// Capture arrival before request preparation so HTTP timings include admission.
pub(crate) fn capture_request_trace(body: &[u8]) -> Option<RequestTrace> {
    let arrival_ms = ds_engine::trace_elapsed_ms()?;
    Some(RequestTrace {
        arrival_ms,
        started_at: Instant::now(),
        body_json: String::from_utf8_lossy(body).into_owned(),
    })
}

/// Stream tap for `SIGUSR1` live trace capture (`requests.jsonl`).
/// Returns `rx` untouched when tracing is inactive.
pub(crate) fn maybe_tap_request_trace(
    endpoint: &'static str,
    request_trace: Option<RequestTrace>,
    fallback_prompt_tokens: usize,
    rx: flume::Receiver<StreamEvent>,
) -> flume::Receiver<StreamEvent> {
    let Some(RequestTrace {
        arrival_ms,
        started_at,
        body_json,
    }) = request_trace
    else {
        return rx;
    };
    let (tx, out_rx) = flume::unbounded();
    monoio::spawn(async move {
        let mut ttft_ms: Option<f64> = None;
        let mut prompt_tokens = fallback_prompt_tokens;
        let mut cached_tokens = 0usize;
        let mut output_tokens = 0usize;
        let mut status: u16 = 200;
        while let Ok(ev) = rx.recv_async().await {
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
    let max_model_len = state.engine.actual_max_context_tokens().unwrap_or(1_048_576);
    json!({
        "id": id,
        "object": "model",
        "created": created,
        "owned_by": "deepseek-server60-4x3090",
        "root": state.engine.model_name,
        "parent": Value::Null,
        "max_model_len": max_model_len,
    })
}

fn list_models(state: &AppState) -> HttpResponse {
    let now = unix_ts();
    let data: Vec<Value> = state
        .served_models
        .iter()
        .map(|id| model_card(state, id, now))
        .collect();
    HttpResponse::json(
        200,
        &json!({
            "object": "list",
            "data": data,
        }),
    )
}

fn get_model(state: &AppState, id: &str) -> HttpResponse {
    let requested = id.trim_start_matches('/');
    if let Some(found) = state.served_models.iter().find(|m| m.as_str() == requested) {
        HttpResponse::json(200, &model_card(state, found, unix_ts()))
    } else {
        error_response(
            404,
            format!("The model '{requested}' does not exist"),
            "invalid_request_error",
            Some("model"),
            "model_not_found",
        )
    }
}

async fn create_response_route(state: Arc<AppState>, body: Vec<u8>) -> DispatchResult {
    let request_trace = capture_request_trace(&body);
    // SIMD JSON parsing via sonic-rs directly on the HTTP body buffer!
    let req: ResponsesRequest = match sonic_rs::from_slice(&body) {
        Ok(r) => r,
        Err(e) => {
            return DispatchResult::Response(error_response(
                400,
                format!("Failed to deserialize the JSON body into the target type: {e}"),
                "invalid_request_error",
                None,
                "invalid_json",
            ));
        }
    };

    let model = req
        .model
        .clone()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "current".to_string());
    let stream_mode = req.stream.unwrap_or(false);
    let stop_sequences = req
        .stop
        .as_ref()
        .map_or_default(ds_frontend::StopSequences::as_non_empty_vec);
    let response_id = format!("resp_{}", Uuid::new_v4().simple());
    let created_at = unix_ts();

    let (rx, prompt_tokens_len, thinking_enabled) =
        match prepare_generation(&state, &req, response_id.clone()) {
            Ok(v) => v,
            Err(resp) => return DispatchResult::Response(resp),
        };
    let rx = maybe_tap_request_trace("/v1/responses", request_trace, prompt_tokens_len, rx);
    let tools = ToolCatalog::for_request(&req);

    if stream_mode {
        DispatchResult::StreamResponses(ResponsesSseJob {
            response_id,
            created_at,
            model,
            reasoning_cfg: req.reasoning,
            fallback_prompt_tokens: prompt_tokens_len,
            thinking_enabled,
            tools,
            stop_sequences,
            tokenizer: state.tokenizer.clone(),
            rx,
        })
    } else {
        DispatchResult::Response(
            collect_non_streaming_response(
                response_id,
                created_at,
                model,
                req.reasoning,
                prompt_tokens_len,
                thinking_enabled,
                tools,
                stop_sequences,
                state.tokenizer.clone(),
                rx,
            )
            .await,
        )
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::fn_params_excessive_bools,
    clippy::too_many_lines,
    reason = "mirrors the ResponsesSseJob fields; thinking_enabled feeds \
              DeepSeekV41OutputParser::new(bool) from ds-frontend"
)]
async fn collect_non_streaming_response(
    response_id: String,
    created_at: u64,
    model: String,
    reasoning_cfg: Option<ds_frontend::ResponsesReasoning>,
    fallback_prompt_tokens: usize,
    thinking_enabled: bool,
    tools: ToolCatalog,
    stop_sequences: Vec<String>,
    tokenizer: DeepSeekTokenizer,
    rx: flume::Receiver<StreamEvent>,
) -> HttpResponse {
    let mut dec = tokenizer.incremental_decoder();
    let mut parser = DeepSeekV41OutputParser::new(thinking_enabled).with_tool_catalog(tools);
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

    while let Ok(ev) = rx.recv_async().await {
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
                return error_response(500, msg, "server_error", None, "server_error");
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
    HttpResponse::json(200, &resp)
}

async fn perform_sse_effects(writer: &mut SseWriter, effects: Vec<SseEffect>) -> bool {
    for eff in effects {
        match eff {
            SseEffect::Event {
                event_type,
                sequence_number,
                body,
            } => {
                let payload = SequencedSsePayload {
                    event_type,
                    sequence_number,
                    body: &body,
                };
                if !writer.send_json_event(Some(event_type), &payload).await {
                    return false;
                }
            }
            SseEffect::DoneFrame => {}
        }
    }
    true
}

#[expect(
    clippy::too_many_lines,
    reason = "one streaming loop over engine events; splitting would scatter its shared state"
)]
pub(crate) async fn run_responses_sse_stream(mut writer: SseWriter, job: ResponsesSseJob) {
    async fn dispatch_parsed(
        events: &mut Vec<ParsedEvent>,
        fsm: &mut SseMachine,
        reasoning_tokens: &mut usize,
        stopper: &mut chat::StopSequenceMatcher,
        writer: &mut SseWriter,
    ) -> (bool, bool) {
        for pe in events.drain(..) {
            match pe {
                ParsedEvent::ReasoningDelta(d) => {
                    *reasoning_tokens += 1;
                    if !perform_sse_effects(writer, fsm.step(SseInput::ReasoningDelta(d))).await {
                        return (false, false);
                    }
                }
                ParsedEvent::ReasoningDone => {
                    if !perform_sse_effects(writer, fsm.step(SseInput::ReasoningDone)).await {
                        return (false, false);
                    }
                }
                ParsedEvent::TextDelta(d) => {
                    let (safe, hit) = stopper.push(&d);
                    if !safe.is_empty()
                        && !perform_sse_effects(writer, fsm.step(SseInput::TextDelta(safe))).await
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
                    if !rem.is_empty()
                        && !perform_sse_effects(writer, fsm.step(SseInput::TextDelta(rem))).await
                    {
                        return (false, false);
                    }
                    if !perform_sse_effects(
                        writer,
                        fsm.step(SseInput::ToolCall {
                            call_id,
                            name,
                            arguments,
                        }),
                    )
                    .await
                    {
                        return (false, false);
                    }
                }
            }
        }
        (true, false)
    }

    let ResponsesSseJob {
        response_id,
        created_at,
        model,
        reasoning_cfg,
        fallback_prompt_tokens,
        thinking_enabled,
        tools,
        stop_sequences,
        tokenizer,
        rx,
    } = job;

    let mut fsm = SseMachine::new(response_id, created_at, model, reasoning_cfg);
    if !perform_sse_effects(&mut writer, fsm.step(SseInput::EmitCreated)).await {
        return;
    }
    if !perform_sse_effects(&mut writer, fsm.step(SseInput::EmitInProgress)).await {
        return;
    }

    let mut dec = tokenizer.incremental_decoder();
    let mut parser = DeepSeekV41OutputParser::new(thinking_enabled).with_tool_catalog(tools);
    let mut stopper = chat::StopSequenceMatcher::new(stop_sequences);
    let mut parsed_events = Vec::new();
    let mut final_usage: Option<ResponseUsage> = None;
    let mut final_status = TerminalStatus::Completed;
    let mut final_incomplete: Option<IncompleteDetails> = None;
    let mut output_tokens_seen = 0usize;
    let mut reasoning_tokens = 0usize;
    let mut known_prompt_tokens = fallback_prompt_tokens;
    let mut known_cached_tokens = 0usize;

    loop {
        let ev = match writer.next_event(&rx).await {
            SseNext::Event(ev) => ev,
            SseNext::StreamClosed => break,
            SseNext::ClientDisconnected => {
                drop(rx);
                return;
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
                    &mut writer,
                )
                .await;
                if !open {
                    drop(rx);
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
                    &mut writer,
                )
                .await;
                if !open {
                    return;
                }
                if !hit {
                    let rem = stopper.flush();
                    if !rem.is_empty()
                        && !perform_sse_effects(&mut writer, fsm.step(SseInput::TextDelta(rem)))
                            .await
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
                let _ = perform_sse_effects(
                    &mut writer,
                    fsm.step(SseInput::Finish {
                        status: TerminalStatus::Failed,
                        usage: None,
                        incomplete_details: None,
                        error: Some(json!({ "code": "server_error", "message": msg })),
                    }),
                )
                .await;
                let _ = perform_sse_effects(&mut writer, fsm.step(SseInput::EmitDone)).await;
                let _ = writer.send_event(None, "[DONE]").await;
                writer.finish().await;
                return;
            }
        }
    }

    let _ = perform_sse_effects(
        &mut writer,
        fsm.step(SseInput::Finish {
            status: final_status,
            usage: final_usage,
            incomplete_details: final_incomplete,
            error: None,
        }),
    )
    .await;
    let _ = perform_sse_effects(&mut writer, fsm.step(SseInput::EmitDone)).await;
    let _ = writer.send_event(None, "[DONE]").await;
    writer.finish().await;
}

pub(crate) fn unix_ts() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ds_engine::{EngineMode, RIG_ACTUAL_MAX_CONTEXT_TOKENS};
    use std::io::{BufRead, BufReader, Write as _};
    use std::net::SocketAddr;
    use std::path::PathBuf;
    use std::time::Duration;

    fn tiny_test_tokenizer() -> DeepSeekTokenizer {
        let json = r#"{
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
                "vocab": {"<unk>": 0, "hello": 1, "sys": 2, "kernel": 3, "tma": 4, "fib": 5},
                "unk_token": "<unk>"
            }
        }"#;
        DeepSeekTokenizer::from_json_str(json).expect("build tiny test tokenizer")
    }

    fn spawn_test_server(mode: EngineMode, admission_override: Option<EngineMode>) -> (MonoioServerHandle, ureq::Agent) {
        spawn_test_server_with_thinking_budget(mode, admission_override, None)
    }

    fn spawn_test_server_with_thinking_budget(
        mode: EngineMode,
        admission_override: Option<EngineMode>,
        thinking_budget: Option<usize>,
    ) -> (MonoioServerHandle, ureq::Agent) {
        let engine = match admission_override {
            Some(adm) => EngineHandle::spawn_mock_for_admission_test(adm, 4).unwrap(),
            None => EngineHandle::spawn(mode, PathBuf::new(), 4, None).unwrap(),
        };
        let state = Arc::new(AppState {
            engine,
            tokenizer: tiny_test_tokenizer(),
            arenas: ArenaPool::new(256 * 1024, 2, 4),
            served_models: vec![
                "current".into(),
                "deepseek-ai/DeepSeek-V4.1-Flash-1017".into(),
            ],
            thinking_budget,
        });
        let addr: SocketAddr = "127.0.0.1:0".parse().unwrap();
        let srv = spawn_monoio_server(addr, &state, 2).expect("spawn monoio server");
        let agent = ureq::AgentBuilder::new()
            .timeout(Duration::from_secs(10))
            .build();
        (srv, agent)
    }

    /// Pi's `read` and `bash` tools, as Pi declares them.
    pub(crate) fn pi_read_bash_tools() -> ToolCatalog {
        let tools: Vec<ds_frontend::ResponseTool> = serde_json::from_value(json!([
            {"type": "function", "name": "read", "parameters": {"type": "object", "required": ["path"],
                "properties": {"path": {"type": "string"}, "offset": {"type": "number"}, "limit": {"type": "number"}}}},
            {"type": "function", "name": "bash", "parameters": {"type": "object", "required": ["command"],
                "properties": {"command": {"type": "string"}, "timeout": {"type": "number"}}}}
        ]))
        .unwrap();
        ToolCatalog::new(&tools)
    }

    /// Maya's real turn-1 `cron_next` reply, which wrote its two tool calls as plain text.
    pub(crate) const MAYA_PLAIN_TEXT_CALLS: &str =
        include_str!("../../ds-frontend/src/testdata/maya_tag_per_parameter_calls.txt");
    pub(crate) const MAYA_PLAIN_TEXT_PREFIX: &str =
        "I'll start by reading the task and existing code in the specified directory.";
    pub(crate) const MAYA_TASK_DIR: &str =
        "/home/will/tmp/agent-coding/2026-12-05-c1-maya/cron_next";

    /// An engine stream that generates `text` in 3-character tokens, then finishes.
    pub(crate) fn scripted_reply(text: &str) -> flume::Receiver<StreamEvent> {
        let (tx, rx) = flume::unbounded();
        let chars: Vec<char> = text.chars().collect();
        for piece in chars.chunks(3) {
            tx.send(StreamEvent::Token {
                token_id: 0,
                text_override: Some(piece.iter().collect()),
            })
            .unwrap();
        }
        tx.send(StreamEvent::Finished {
            finish_reason: "stop",
            prompt_tokens: 10,
            cached_tokens: 0,
            output_tokens: chars.len().div_ceil(3),
        })
        .unwrap();
        rx
    }

    fn block_on<F: std::future::Future>(fut: F) -> F::Output {
        monoio::RuntimeBuilder::<monoio::FusionDriver>::new()
            .enable_timer()
            .build()
            .unwrap()
            .block_on(fut)
    }

    fn expected_maya_calls() -> Vec<(String, Value)> {
        vec![
            (
                "read".to_string(),
                json!({"path": format!("{MAYA_TASK_DIR}/TASK.md")}),
            ),
            (
                "bash".to_string(),
                json!({"command": format!("find {MAYA_TASK_DIR} -maxdepth 2 -type f | sort")}),
            ),
        ]
    }

    #[test]
    fn responses_sse_turns_a_plain_text_tool_call_into_function_call_items() {
        let tokenizer = tiny_test_tokenizer();
        let (addr_tx, addr_rx) = std::sync::mpsc::sync_channel::<SocketAddr>(1);
        let worker = std::thread::spawn(move || {
            block_on(async move {
                let listener = monoio::net::TcpListener::bind("127.0.0.1:0").unwrap();
                addr_tx.send(listener.local_addr().unwrap()).unwrap();
                let (stream, _) = listener.accept().await.unwrap();
                let writer = SseWriter::start(stream, Vec::with_capacity(1024))
                    .await
                    .unwrap();
                run_responses_sse_stream(
                    writer,
                    ResponsesSseJob {
                        response_id: "resp_plain_text_call".into(),
                        created_at: 0,
                        model: "current".into(),
                        reasoning_cfg: None,
                        fallback_prompt_tokens: 10,
                        thinking_enabled: false,
                        tools: pi_read_bash_tools(),
                        stop_sequences: Vec::new(),
                        tokenizer,
                        rx: scripted_reply(MAYA_PLAIN_TEXT_CALLS),
                    },
                )
                .await;
            });
        });
        let mut tcp = std::net::TcpStream::connect(addr_rx.recv().unwrap()).unwrap();
        tcp.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let mut raw = String::new();
        std::io::Read::read_to_string(&mut tcp, &mut raw).unwrap();
        worker.join().unwrap();

        // (event type, data) for every SSE event with a JSON payload.
        let events: Vec<(String, Value)> = raw
            .split("\n\n")
            .filter_map(|block| {
                let kind = block.lines().find_map(|l| l.strip_prefix("event: "))?;
                let data = block.lines().find_map(|l| l.strip_prefix("data: "))?;
                Some((kind.to_string(), serde_json::from_str(data).ok()?))
            })
            .collect();
        let kinds: Vec<&str> = events.iter().map(|(k, _)| k.as_str()).collect();
        let first_call = events
            .iter()
            .position(|(k, d)| {
                k == "response.output_item.added" && d["item"]["type"] == "function_call"
            })
            .expect("a function_call item");
        let text: String = events
            .iter()
            .filter(|(k, _)| k == "response.output_text.delta")
            .map(|(_, d)| d["delta"].as_str().unwrap())
            .collect();
        assert_eq!(
            text, MAYA_PLAIN_TEXT_PREFIX,
            "only the sentence before the calls is text"
        );
        assert!(
            events[first_call..]
                .iter()
                .all(|(k, _)| k != "response.output_text.delta"),
            "no text after the calls start: {kinds:?}"
        );
        let calls: Vec<(String, Value)> = events
            .iter()
            .filter(|(k, d)| {
                k == "response.output_item.done" && d["item"]["type"] == "function_call"
            })
            .map(|(_, d)| {
                let item = &d["item"];
                (
                    item["name"].as_str().unwrap().to_string(),
                    serde_json::from_str(item["arguments"].as_str().unwrap()).unwrap(),
                )
            })
            .collect();
        assert_eq!(calls, expected_maya_calls());
        let (last_kind, last) = events.last().unwrap();
        assert_eq!(last_kind, "response.completed");
        let output_types: Vec<&str> = last["response"]["output"]
            .as_array()
            .unwrap()
            .iter()
            .map(|item| item["type"].as_str().unwrap())
            .collect();
        assert_eq!(output_types, ["message", "function_call", "function_call"]);
    }

    #[test]
    fn responses_json_turns_a_plain_text_tool_call_into_function_calls() {
        let resp = block_on(collect_non_streaming_response(
            "resp_plain_text_call".into(),
            0,
            "current".into(),
            None,
            10,
            false,
            pi_read_bash_tools(),
            Vec::new(),
            tiny_test_tokenizer(),
            scripted_reply(MAYA_PLAIN_TEXT_CALLS),
        ));
        let body: Value = serde_json::from_slice(&resp.body).unwrap();
        let output = body["output"].as_array().unwrap();
        assert_eq!(output[0]["type"], "message");
        assert_eq!(output[0]["content"][0]["text"], MAYA_PLAIN_TEXT_PREFIX);
        let calls: Vec<(String, Value)> = output[1..]
            .iter()
            .map(|item| {
                assert_eq!(item["type"], "function_call");
                (
                    item["name"].as_str().unwrap().to_string(),
                    serde_json::from_str(item["arguments"].as_str().unwrap()).unwrap(),
                )
            })
            .collect();
        assert_eq!(calls, expected_maya_calls());
    }

    #[test]
    fn responses_rejects_unsupported_message_role() {
        let (srv, agent) = spawn_test_server(EngineMode::Mock, None);
        let addr = srv.local_addr();
        let request = json!({
            "model": "current",
            "input": [
                {"role": "user", "content": "hello"},
                {"role": "tool", "content": "result"}
            ]
        });
        match agent
            .post(&format!("http://{addr}/v1/responses"))
            .send_json(request)
        {
            Err(ureq::Error::Status(400, response)) => {
                let body: Value = response.into_json().unwrap();
                assert_eq!(body["error"]["param"], "input");
                assert_eq!(body["error"]["code"], "invalid_value");
                let message = body["error"]["message"].as_str().unwrap();
                assert!(message.contains("input[1]") && message.contains("'tool'"), "{message}");
            }
            other => panic!("expected 400 for an unsupported role, got {other:?}"),
        }
        srv.shutdown_and_join();
    }

    #[test]
    fn removed_sidecar_routes_return_not_found() {
        let (srv, agent) = spawn_test_server(EngineMode::Mock, None);
        let addr = srv.local_addr();
        for path in [
            "/v1/decisions",
            "/v1/systemone",
            "/v1/decisions/batch",
            "/v1/embeddings",
        ] {
            match agent
                .post(&format!("http://{addr}{path}"))
                .send_json(json!({}))
            {
                Err(ureq::Error::Status(404, response)) => {
                    let body: Value = response.into_json().unwrap();
                    assert_eq!(body["error"]["code"], "not_found", "{path}");
                }
                other => panic!("expected 404 for {path}, got {other:?}"),
            }
        }
        srv.shutdown_and_join();
    }

    #[test]
    fn bootstrap_routes_use_actual_catalog_and_context_without_gpu_allocation() {
        let (srv, agent) = spawn_test_server(EngineMode::Mock, Some(EngineMode::RigFull));
        let addr = srv.local_addr();

        let resp = agent
            .get(&format!("http://{addr}/pi.sh"))
            .set("Host", "server60.example.ts.net:8443")
            .set("X-Forwarded-Proto", "https")
            .call()
            .unwrap();
        assert_eq!(resp.status(), 200);
        assert_eq!(resp.header("cache-control"), Some("no-store"));
        let script = resp.into_string().unwrap();
        assert!(!script.contains("@@"));
        assert!(script.contains("https://server60.example.ts.net:8443/v1"));
        let embedded = script
            .split("<<'PI_LOCAL_MODELS'\n")
            .nth(1)
            .unwrap()
            .split("\nPI_LOCAL_MODELS")
            .next()
            .unwrap();
        let config: Value = serde_json::from_str(embedded).unwrap();
        let models = config["providers"]["ds-local"]["models"].as_array().unwrap();
        assert_eq!(models.len(), 2);
        assert_eq!(
            models[0]["contextWindow"].as_u64().unwrap(),
            u64::try_from(RIG_ACTUAL_MAX_CONTEXT_TOKENS).unwrap()
        );
        assert_eq!(
            models[0]["maxTokens"].as_u64().unwrap(),
            u64::try_from(RIG_ACTUAL_MAX_CONTEXT_TOKENS).unwrap()
        );

        let status: Value = agent
            .get(&format!("http://{addr}/pi-status"))
            .call()
            .unwrap()
            .into_json()
            .unwrap();
        assert_eq!(status["is_real_model"], true);
        assert_eq!(
            status["supported_context"].as_u64().unwrap(),
            u64::try_from(RIG_ACTUAL_MAX_CONTEXT_TOKENS).unwrap()
        );

        srv.shutdown_and_join();
    }

    #[test]
    fn sse_client_disconnect_drops_engine_receiver_while_idle_in_prefill() {
        // Real TCP loopback test on Monoio `io_uring`: client reads `response.created` +
        // `response.in_progress`, then drops its TCP socket while `engine_tx` sits idle in prefill.
        // `SseWriter::next_event` must wake via `io_uring` peer-EOF read and drop `engine_rx` promptly!
        let (engine_tx, engine_rx) = flume::unbounded::<StreamEvent>();
        let tokenizer = tiny_test_tokenizer();

        let (addr_tx, addr_rx) = std::sync::mpsc::sync_channel::<SocketAddr>(1);
        let worker = std::thread::spawn(move || {
            let mut rt = monoio::RuntimeBuilder::<monoio::FusionDriver>::new()
                .enable_timer()
                .build()
                .unwrap();
            rt.block_on(async move {
                let listener = monoio::net::TcpListener::bind("127.0.0.1:0").unwrap();
                addr_tx.send(listener.local_addr().unwrap()).unwrap();
                let (stream, _) = listener.accept().await.unwrap();
                let _ = stream.set_nodelay(true);
                let writer = SseWriter::start(stream, Vec::with_capacity(1024))
                    .await
                    .unwrap();
                run_responses_sse_stream(
                    writer,
                    ResponsesSseJob {
                        response_id: "resp_disconnect_test".into(),
                        created_at: 0,
                        model: "current".into(),
                        reasoning_cfg: None,
                        fallback_prompt_tokens: 0,
                        thinking_enabled: false,
                        tools: ToolCatalog::default(),
                        stop_sequences: Vec::new(),
                        tokenizer,
                        rx: engine_rx,
                    },
                )
                .await;
            });
        });

        let addr = addr_rx.recv().unwrap();
        let tcp = std::net::TcpStream::connect(addr).unwrap();
        tcp.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let mut reader = BufReader::new(tcp);

        let mut seen_created = false;
        let mut seen_in_progress = false;
        let mut line = String::new();
        while !(seen_created && seen_in_progress) {
            line.clear();
            let n = reader.read_line(&mut line).unwrap();
            assert!(n > 0, "unexpected EOF before lifecycle events");
            if line.contains("response.created") {
                seen_created = true;
            }
            if line.contains("response.in_progress") {
                seen_in_progress = true;
            }
        }
        assert!(
            !engine_tx.is_disconnected(),
            "engine receiver must stay open while SSE client is connected"
        );

        // Drop client TCP socket while engine sits idle in prefill (zero tokens sent).
        drop(reader);

        let deadline = Instant::now() + Duration::from_secs(2);
        while !engine_tx.is_disconnected() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            engine_tx.is_disconnected(),
            "SSE disconnect during prefill wait must close engine receiver promptly"
        );
        worker.join().unwrap();
    }

    #[test]
    fn create_response_clamps_output_budget_to_the_kv_window() {
        let (srv, agent) = spawn_test_server(EngineMode::Mock, Some(EngineMode::RigFull));
        let addr = srv.local_addr();

        // Explicit over-window max_output_tokens must clamp cleanly instead of failing.
        let r: Value = agent
            .post(&format!("http://{addr}/v1/responses"))
            .send_json(json!({
                "model": "current",
                "input": "hello",
                "max_output_tokens": RIG_ACTUAL_MAX_CONTEXT_TOKENS + 9999,
                "stream": false
            }))
            .unwrap()
            .into_json()
            .unwrap();
        assert_eq!(r["status"], "completed");

        // Negative temperature must fail cleanly with 400.
        let err = agent
            .post(&format!("http://{addr}/v1/responses"))
            .send_json(json!({
                "model": "current",
                "input": "hello",
                "temperature": -0.5,
                "stream": false
            }))
            .unwrap_err();
        match err {
            ureq::Error::Status(code, _) => assert_eq!(code, 400),
            other @ ureq::Error::Transport(_) => panic!("expected 400, got {other:?}"),
        }

        srv.shutdown_and_join();
    }

    #[test]
    fn stop_sequence_matcher_handles_split_boundaries_and_utf8() {
        let mut m = chat::StopSequenceMatcher::new(vec!["</STOP>".into(), "###".into()]);
        let mut emitted = String::new();
        for piece in ["héllo ", "world</", "ST", "OP>ignored"] {
            let (safe, hit) = m.push(piece);
            emitted.push_str(&safe);
            if hit {
                break;
            }
        }
        assert!(m.is_stopped());
        assert_eq!(emitted, "héllo world");
        assert_eq!(m.flush(), "");
    }

    #[test]
    fn chat_completions_streaming_nonstreaming_tools_stop_and_validation() {
        let (srv, agent) = spawn_test_server(EngineMode::Mock, None);
        let addr = srv.local_addr();

        // 1. Non-streaming JSON
        let r: Value = agent
            .post(&format!("http://{addr}/v1/chat/completions"))
            .send_json(json!({
                "model": "current",
                "messages": [{"role": "user", "content": "Write a Rust ring buffer."}],
                "stream": false
            }))
            .unwrap()
            .into_json()
            .unwrap();
        assert_eq!(r["object"], "chat.completion");
        assert!(r["usage"]["completion_tokens"].as_u64().unwrap() > 0);

        // 2. Streaming SSE with include_usage=true
        let sse = agent
            .post(&format!("http://{addr}/v1/chat/completions"))
            .send_json(json!({
                "model": "current",
                "messages": [{"role": "user", "content": "Say hello."}],
                "stream": true,
                "stream_options": {"include_usage": true}
            }))
            .unwrap()
            .into_string()
            .unwrap();
        assert!(sse.contains("data: [DONE]"));
        assert!(sse.contains("\"usage\""));

        // 3. Invalid n != 1 returns 400
        let err = agent
            .post(&format!("http://{addr}/v1/chat/completions"))
            .send_json(json!({
                "model": "current",
                "messages": [{"role": "user", "content": "hi"}],
                "n": 2
            }))
            .unwrap_err();
        match err {
            ureq::Error::Status(code, _) => assert_eq!(code, 400),
            other @ ureq::Error::Transport(_) => panic!("expected 400, got {other:?}"),
        }

        srv.shutdown_and_join();
    }

    #[test]
    fn metrics_endpoint_exposes_vllm_prometheus_stats_and_cache_hit_rate() {
        let (srv, agent) = spawn_test_server(EngineMode::Mock, None);
        let addr = srv.local_addr();

        let shared_sys = "sys kernel tma fib ".repeat(40);
        let r1: Value = agent
            .post(&format!("http://{addr}/v1/responses"))
            .send_json(json!({
                "model": "current",
                "instructions": shared_sys,
                "input": "hello",
                "stream": false
            }))
            .unwrap()
            .into_json()
            .unwrap();
        let r1_in = r1["usage"]["input_tokens"].as_u64().unwrap();
        let r1_out = r1["usage"]["output_tokens"].as_u64().unwrap();
        assert!(r1_in >= 64 && r1_out > 0);
        assert_eq!(r1["usage"]["total_tokens"].as_u64().unwrap(), r1_in + r1_out);

        let r2: Value = agent
            .post(&format!("http://{addr}/v1/responses"))
            .send_json(json!({
                "model": "current",
                "instructions": shared_sys,
                "input": "fib",
                "stop": ["for _"],
                "stream": false
            }))
            .unwrap()
            .into_json()
            .unwrap();
        assert!(
            r2["usage"]["input_tokens_details"]["cached_tokens"]
                .as_u64()
                .unwrap()
                >= 64
        );

        let chat_sse = agent
            .post(&format!("http://{addr}/v1/chat/completions"))
            .send_json(json!({
                "model": "current",
                "messages": [
                    {"role": "system", "content": shared_sys},
                    {"role": "user", "content": "tma"}
                ],
                "stream": true,
                "stream_options": {"include_usage": true}
            }))
            .unwrap()
            .into_string()
            .unwrap();
        let usage_chunk = chat_sse
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter(|d| *d != "[DONE]")
            .filter_map(|d| serde_json::from_str::<Value>(d).ok())
            .find(|v| v.get("usage").is_some() && !v["usage"].is_null())
            .expect("expected final usage chunk");
        assert!(
            usage_chunk["usage"]["prompt_tokens_details"]["cached_tokens"]
                .as_u64()
                .unwrap()
                >= 64
        );

        let m_resp = agent.get(&format!("http://{addr}/metrics")).call().unwrap();
        assert!(
            m_resp
                .header("content-type")
                .unwrap_or("")
                .contains("text/plain")
        );
        let body = m_resp.into_string().unwrap();
        assert!(body.contains("vllm:prefix_cache_queries_total{"));
        assert!(body.contains("vllm:prefix_cache_hits_total{"));
        assert!(body.contains("vllm:prefix_cache_hit_rate{"));
        assert!(body.contains("vllm:kv_cache_usage_perc{"));
        assert!(body.contains("vllm:spec_decode_num_drafts_total{"));
        assert!(body.contains("http_requests_total{handler=\"/v1/responses\",method=\"POST\",status=\"2xx\"} 2"));
        assert!(body.contains("http_requests_total{handler=\"/v1/chat/completions\",method=\"POST\",status=\"2xx\"} 1"));

        srv.shutdown_and_join();
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "one end-to-end trace test that checks every step in order"
    )]
    fn everystate_conform_chat_completions_sse_trace() {
        let (srv, agent) = spawn_test_server(EngineMode::Mock, None);
        let addr = srv.local_addr();

        let spec_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../specs/ChatCompletionsSse.tla");
        let cfg_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../specs/ChatCompletionsSse.cfg");

        for include_usage in [false, true] {
            let sse = agent
                .post(&format!("http://{addr}/v1/chat/completions"))
                .send_json(json!({
                    "model": "current",
                    "messages": [{"role": "user", "content": "Say hello."}],
                    "stream": true,
                    "stream_options": {"include_usage": include_usage}
                }))
                .unwrap()
                .into_string()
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
        srv.shutdown_and_join();
    }

    #[test]
    fn everystate_conform_http_api_surface_trace() {
        let (srv, agent) = spawn_test_server(EngineMode::Mock, None);
        let addr = srv.local_addr();

        // Exercise ALL 9 real HTTP routes on Monoio `io_uring` and record real observed statuses!
        for path in [
            "/",
            "/pi.sh",
            "/pi-status",
            "/health",
            "/metrics",
            "/v1/models",
            "/v1/models/current",
        ] {
            let r = agent.get(&format!("http://{addr}{path}")).call().unwrap();
            assert_eq!(r.status(), 200, "GET {path} failed");
        }
        match agent.get(&format!("http://{addr}/v1/models/no-such-model")).call() {
            Err(ureq::Error::Status(404, _)) => {}
            other => panic!("expected 404, got {other:?}"),
        }
        match agent
            .post(&format!("http://{addr}/v1/responses"))
            .send_json(json!({"model": "current", "input": "hi", "temperature": -1.0}))
        {
            Err(ureq::Error::Status(400, _)) => {}
            other => panic!("expected 400, got {other:?}"),
        }
        let r_resp: Value = agent
            .post(&format!("http://{addr}/v1/responses"))
            .send_json(json!({"model": "current", "input": "hello", "stream": false}))
            .unwrap()
            .into_json()
            .unwrap();
        let u = &r_resp["usage"];
        assert!(
            u["input_tokens_details"]["cached_tokens"].as_u64().unwrap()
                <= u["input_tokens"].as_u64().unwrap()
        );
        assert_eq!(
            u["total_tokens"].as_u64().unwrap(),
            u["input_tokens"].as_u64().unwrap() + u["output_tokens"].as_u64().unwrap()
        );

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
        srv.shutdown_and_join();
    }

    #[test]
    fn health_exposes_rolling_load_windows_and_tracks_completed_requests() {
        let (srv, agent) = spawn_test_server(EngineMode::Mock, None);
        let addr = srv.local_addr();

        let before: Value = agent
            .get(&format!("http://{addr}/health"))
            .call()
            .unwrap()
            .into_json()
            .unwrap();
        let load0 = &before["load"];
        assert_eq!(load0["max_slots"].as_u64(), before["max_num_seqs"].as_u64());
        assert_eq!(
            load0["available_slots_estimate"].as_u64(),
            load0["max_slots"].as_u64()
        );
        for (label, secs) in [
            ("1m", 60),
            ("5m", 300),
            ("15m", 900),
            ("30m", 1800),
            ("60m", 3600),
        ] {
            let w = &load0["windows"][label];
            assert_eq!(w["window_seconds"].as_u64(), Some(secs), "window {label}");
            assert!(w["avg_concurrency"].is_f64());
            assert!(w["busy_pct"].is_f64());
        }

        // Complete one request and verify the 1m..60m windows record it cleanly.
        let r = agent
            .post(&format!("http://{addr}/v1/responses"))
            .send_json(json!({"model": "current", "input": "hello load", "stream": false}))
            .unwrap();
        assert_eq!(r.status(), 200);

        let after: Value = agent
            .get(&format!("http://{addr}/health"))
            .call()
            .unwrap()
            .into_json()
            .unwrap();
        for label in ["1m", "5m", "15m", "30m", "60m"] {
            let w = &after["load"]["windows"][label];
            assert!(
                w["requests_completed"].as_u64().unwrap() >= 1,
                "window {label} did not record completion: {w}"
            );
            assert!(
                w["peak_concurrency"].as_u64().unwrap() >= 1,
                "window {label} did not record peak concurrency: {w}"
            );
        }

        let prom = agent
            .get(&format!("http://{addr}/metrics"))
            .call()
            .unwrap()
            .into_string()
            .unwrap();
        assert!(prom.contains("ds_server_available_slots_estimate{"));
        assert!(prom.contains("ds_server_load_peak_concurrency{"));
        assert!(prom.contains("window=\"60m\""));

        srv.shutdown_and_join();
    }

    /// The mock engine's scripted reasoning (`ds_engine::scheduler`'s coding-agent script):
    /// two reasoning chunks, one token each, then `</think>` and the answer or tool call.
    const MOCK_REASONING_1: &str = "Analyzing the Rust workspace and server60 kernel layout. ";
    const MOCK_REASONING_2: &str =
        "Verifying arena allocator lifetimes and zero-copy UVA staging.\n";

    fn post_json(agent: &ureq::Agent, url: &str, body: &Value) -> Value {
        agent.post(url).send_json(body.clone()).unwrap().into_json().unwrap()
    }

    /// The reasoning text and the visible text of a non-streaming Responses reply.
    fn reasoning_and_answer(reply: &Value) -> (String, String) {
        let mut reasoning = String::new();
        for item in reply["output"].as_array().unwrap() {
            if item["type"] == "reasoning" {
                for part in item["content"].as_array().unwrap() {
                    reasoning.push_str(part["text"].as_str().unwrap());
                }
            }
        }
        (reasoning, reply["output_text"].as_str().unwrap().to_string())
    }

    fn reasoning_tokens(reply: &Value) -> u64 {
        reply["usage"]["output_tokens_details"]["reasoning_tokens"].as_u64().unwrap()
    }

    #[test]
    fn thinking_budget_is_off_by_default_and_minus_one_lifts_the_server_cap() {
        let request = json!({"model": "current", "input": "Write fib.", "max_output_tokens": 64});
        let (srv, agent) = spawn_test_server(EngineMode::Mock, None);
        let url = format!("http://{}/v1/responses", srv.local_addr());
        let default_reply = post_json(&agent, &url, &request);
        srv.shutdown_and_join();

        // No flag and no field: the whole scripted reasoning, then the answer.
        let (reasoning, answer) = reasoning_and_answer(&default_reply);
        assert_eq!(reasoning, format!("{MOCK_REASONING_1}{MOCK_REASONING_2}"));
        assert!(answer.contains("COHERENT_PY_OK"), "{answer}");
        assert_eq!(reasoning_tokens(&default_reply), 2);

        // A server cap lifted by the request's -1 gives the same reply as no cap at all.
        let (srv, agent) = spawn_test_server_with_thinking_budget(EngineMode::Mock, None, Some(1));
        let url = format!("http://{}/v1/responses", srv.local_addr());
        let mut lifted = request;
        lifted["thinking_token_budget"] = json!(-1);
        let lifted_reply = post_json(&agent, &url, &lifted);
        srv.shutdown_and_join();
        assert_eq!(reasoning_and_answer(&lifted_reply), (reasoning, answer));
        assert_eq!(lifted_reply["usage"], default_reply["usage"]);
        assert_eq!(lifted_reply["status"], default_reply["status"]);
        assert_eq!(
            lifted_reply["incomplete_details"],
            default_reply["incomplete_details"]
        );
    }

    #[test]
    fn thinking_budget_closes_reasoning_and_the_answer_follows() {
        let (srv, agent) = spawn_test_server(EngineMode::Mock, None);
        let url = format!("http://{}/v1/responses", srv.local_addr());
        // A tiny output limit closes at the hard limit; no limit closes at the first sentence
        // end past the budget. The first scripted chunk ends a sentence, so both close there.
        for request in [
            json!({"model": "current", "input": "Write fib.", "max_output_tokens": 64,
                   "thinking_token_budget": 1}),
            json!({"model": "current", "input": "Write fib.", "thinking_token_budget": 1}),
        ] {
            let reply = post_json(&agent, &url, &request);
            let (reasoning, answer) = reasoning_and_answer(&reply);
            assert_eq!(reasoning, MOCK_REASONING_1, "{request}");
            assert!(!reasoning.contains("</think>"), "{reasoning}");
            assert!(answer.contains("COHERENT_PY_OK"), "{answer}");
            assert_eq!(reasoning_tokens(&reply), 1, "{request}");
            assert_eq!(reply["status"], "completed");
        }
        // A budget the reasoning never reaches changes nothing.
        let reply = post_json(
            &agent,
            &url,
            &json!({"model": "current", "input": "Write fib.", "thinking_token_budget": 100}),
        );
        assert_eq!(
            reasoning_and_answer(&reply).0,
            format!("{MOCK_REASONING_1}{MOCK_REASONING_2}")
        );
        srv.shutdown_and_join();
    }

    #[test]
    fn server_thinking_budget_applies_unless_the_request_overrides_it() {
        let (srv, agent) = spawn_test_server_with_thinking_budget(EngineMode::Mock, None, Some(1));
        let url = format!("http://{}/v1/responses", srv.local_addr());
        let capped = post_json(&agent, &url, &json!({"model": "current", "input": "Write fib."}));
        assert_eq!(reasoning_and_answer(&capped).0, MOCK_REASONING_1);
        let raised = post_json(
            &agent,
            &url,
            &json!({"model": "current", "input": "Write fib.", "thinking_token_budget": 100}),
        );
        assert_eq!(
            reasoning_and_answer(&raised).0,
            format!("{MOCK_REASONING_1}{MOCK_REASONING_2}")
        );
        // With reasoning off there is nothing to cap.
        let chat_mode = post_json(
            &agent,
            &url,
            &json!({"model": "current", "input": "Write fib.", "reasoning": {"effort": "none"}}),
        );
        assert_eq!(reasoning_and_answer(&chat_mode).0, "");
        assert!(reasoning_and_answer(&chat_mode).1.contains("COHERENT_PY_OK"));
        srv.shutdown_and_join();
    }

    #[test]
    fn thinking_budget_rejects_values_below_minus_one_on_both_routes() {
        let (srv, agent) = spawn_test_server(EngineMode::Mock, None);
        let addr = srv.local_addr();
        let requests = [
            ("/v1/responses", json!({"model": "current", "input": "hi", "thinking_token_budget": -2})),
            (
                "/v1/chat/completions",
                json!({"model": "current", "messages": [{"role": "user", "content": "hi"}],
                       "thinking_token_budget": -2}),
            ),
        ];
        for (path, request) in requests {
            match agent.post(&format!("http://{addr}{path}")).send_json(request) {
                Err(ureq::Error::Status(400, response)) => {
                    let body: Value = response.into_json().unwrap();
                    assert_eq!(body["error"]["param"], "thinking_token_budget", "{path}");
                    assert_eq!(body["error"]["code"], "invalid_value", "{path}");
                }
                other => panic!("expected 400 on {path}, got {other:?}"),
            }
        }
        srv.shutdown_and_join();
    }

    #[test]
    fn capped_streaming_reply_closes_reasoning_before_the_tool_call() {
        let (srv, agent) = spawn_test_server(EngineMode::Mock, None);
        let url = format!("http://{}/v1/responses", srv.local_addr());
        let sse = agent
            .post(&url)
            .send_json(json!({
                "model": "current",
                "input": "Read lib.rs.",
                "stream": true,
                "thinking_token_budget": 1,
                "tools": [{"type": "function", "name": "read_file",
                           "parameters": {"type": "object",
                                          "properties": {"path": {"type": "string"}}}}]
            }))
            .unwrap()
            .into_string()
            .unwrap();
        let events: Vec<Value> = sse
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter(|d| *d != "[DONE]")
            .map(|d| serde_json::from_str(d).unwrap())
            .collect();
        let kinds: Vec<&str> = events.iter().map(|e| e["type"].as_str().unwrap()).collect();
        let position = |kind: &str| kinds.iter().position(|k| *k == kind).unwrap();
        let reasoning: String = events
            .iter()
            .filter(|e| e["type"] == "response.reasoning_text.delta")
            .map(|e| e["delta"].as_str().unwrap())
            .collect();
        assert_eq!(reasoning, MOCK_REASONING_1);
        let call_added = events
            .iter()
            .position(|e| {
                e["type"] == "response.output_item.added" && e["item"]["type"] == "function_call"
            })
            .unwrap();
        assert!(position("response.reasoning_text.done") < call_added, "{kinds:?}");
        assert_eq!(kinds.last(), Some(&"response.completed"), "{kinds:?}");
        let done = events.last().unwrap();
        let call = done["response"]["output"]
            .as_array()
            .unwrap()
            .iter()
            .find(|item| item["type"] == "function_call")
            .unwrap();
        assert_eq!(call["name"], "read_file");
        let arguments: Value = serde_json::from_str(call["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(arguments["path"], "crates/ds-cuda/src/lib.rs");
        assert_eq!(
            done["response"]["usage"]["output_tokens_details"]["reasoning_tokens"],
            1
        );
        srv.shutdown_and_join();
    }

    #[test]
    fn chat_completions_honors_thinking_token_budget() {
        let (srv, agent) = spawn_test_server(EngineMode::Mock, None);
        let url = format!("http://{}/v1/chat/completions", srv.local_addr());
        let request = |budget: Value| {
            json!({"model": "current", "messages": [{"role": "user", "content": "Write fib."}],
                   "thinking_token_budget": budget})
        };
        let capped = post_json(&agent, &url, &request(json!(1)));
        let message = &capped["choices"][0]["message"];
        assert_eq!(message["reasoning_content"], MOCK_REASONING_1);
        assert!(message["content"].as_str().unwrap().contains("COHERENT_PY_OK"));
        assert_eq!(capped["usage"]["completion_tokens_details"]["reasoning_tokens"], 1);
        let uncapped = post_json(&agent, &url, &request(json!(-1)));
        assert_eq!(
            uncapped["choices"][0]["message"]["reasoning_content"],
            format!("{MOCK_REASONING_1}{MOCK_REASONING_2}")
        );
        srv.shutdown_and_join();
    }
}
