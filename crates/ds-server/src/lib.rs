//! OpenAI Responses API (`POST /v1/responses`) and Chat Completions API
//! (`POST /v1/chat/completions`), plus `GET /v1/models`, `GET /health`, and Pi bootstrap
//! for DeepSeek-V4.1-Flash-1017 on DGX Station GB300.

mod bootstrap;
mod chat;

use std::convert::Infallible;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use ds_arena::ArenaPool;
use ds_engine::{EngineHandle, GenerationRequest, StreamEvent};
use ds_frontend::{
    DeepSeekTokenizer, DeepSeekV41OutputParser, IncompleteDetails, InputTokensDetails,
    OutputTextPart, OutputTokensDetails, ParsedEvent, ReasoningTextPart, ResponseOutputItem,
    ResponseUsage, ResponsesRequest, ResponsesResponse, SequencedSseEvent,
    format_deepseek_v41_prompt,
};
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

pub fn build_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/", get(bootstrap::index))
        .route("/pi.sh", get(bootstrap::installer))
        .route("/pi-status", get(bootstrap::status))
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/v1/models/{*id}", get(get_model))
        .route("/v1/responses", post(create_response))
        .route("/v1/chat/completions", post(chat::create_chat_completion))
        .layer(CorsLayer::permissive())
        .with_state(state)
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
    let temperature = req.temperature.unwrap_or(0.6);
    if !temperature.is_finite() || temperature < 0.0 {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            format!("temperature must be a finite number >= 0 (got {temperature})"),
            "invalid_request_error",
            Some("temperature"),
            "invalid_parameter",
        ));
    }
    let top_p = req.top_p.unwrap_or(0.95);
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
    let max_output_tokens = match req.max_output_tokens {
        Some(n) => n,
        None => match ds_engine::actual_max_context_tokens(state.engine.mode()) {
            Some(max_ctx) if prompt_len < max_ctx => 4096.min(max_ctx - prompt_len),
            _ => 4096,
        },
    };
    if let Err(msg) = state
        .engine
        .validate_admission_bounds(prompt_len, max_output_tokens)
    {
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
    Json(json!({
        "status": "ok",
        "engine_mode": format!("{:?}", state.engine.mode()),
        "model": state.engine.model_name,
        "max_num_seqs": state.engine.max_num_seqs,
    }))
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

async fn create_response(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ResponsesRequest>,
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
                        input_tokens: fallback_prompt_tokens,
                        input_tokens_details: InputTokensDetails { cached_tokens: 0 },
                        output_tokens: output_tokens_seen,
                        output_tokens_details: OutputTokensDetails { reasoning_tokens },
                        total_tokens: fallback_prompt_tokens + output_tokens_seen,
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
        let mut seq = 0u64;
        let emit = |sse_tx: &mpsc::UnboundedSender<Result<Event, Infallible>>,
                    seq: &mut u64,
                    event_type: &'static str,
                    body: Value|
         -> bool {
            let payload = SequencedSseEvent {
                event_type,
                sequence_number: *seq,
                body,
            };
            *seq += 1;
            if let Ok(data) = serde_json::to_string(&payload) {
                sse_tx
                    .send(Ok(Event::default().event(event_type).data(data)))
                    .is_ok()
            } else {
                !sse_tx.is_closed()
            }
        };

        let base_resp = |status: &'static str,
                         output: Vec<ResponseOutputItem>,
                         output_text: String,
                         usage: Option<ResponseUsage>,
                         incomplete_details: Option<IncompleteDetails>,
                         error: Option<Value>| {
            ResponsesResponse {
                id: response_id.clone(),
                object: "response",
                created_at,
                status,
                model: model.clone(),
                output,
                output_text,
                usage,
                reasoning: reasoning_cfg.clone(),
                incomplete_details,
                error,
            }
        };

        // response.created & response.in_progress
        if !emit(
            &sse_tx,
            &mut seq,
            "response.created",
            json!({"response": base_resp("in_progress", vec![], String::new(), None, None, None)}),
        ) {
            return;
        }
        if !emit(
            &sse_tx,
            &mut seq,
            "response.in_progress",
            json!({"response": base_resp("in_progress", vec![], String::new(), None, None, None)}),
        ) {
            return;
        }

        let mut dec = tokenizer.incremental_decoder();
        let mut parser = DeepSeekV41OutputParser::new(thinking_enabled);
        let mut stopper = chat::StopSequenceMatcher::new(stop_sequences);
        let mut parsed_events = Vec::new();

        let mut output_items: Vec<ResponseOutputItem> = Vec::new();
        let mut next_output_index = 0u32;

        // Track open reasoning item
        let mut open_reasoning: Option<(u32, String, String)> = None; // (out_idx, item_id, text)
        // Track open assistant message item
        let mut open_message: Option<(u32, String, String)> = None;
        let mut output_tokens_seen = 0usize;
        let mut reasoning_tokens = 0usize;

        let close_reasoning = |open_reasoning: &mut Option<(u32, String, String)>,
                               output_items: &mut Vec<ResponseOutputItem>,
                               sse_tx: &mpsc::UnboundedSender<Result<Event, Infallible>>,
                               seq: &mut u64| {
            if let Some((out_idx, item_id, text)) = open_reasoning.take() {
                emit(
                    sse_tx,
                    seq,
                    "response.reasoning_text.done",
                    json!({
                        "item_id": item_id,
                        "output_index": out_idx,
                        "content_index": 0,
                        "text": text,
                    }),
                );
                let item = ResponseOutputItem::Reasoning {
                    id: item_id,
                    status: "completed",
                    content: vec![ReasoningTextPart {
                        kind: "reasoning_text".into(),
                        text,
                    }],
                    summary: vec![],
                };
                emit(
                    sse_tx,
                    seq,
                    "response.output_item.done",
                    json!({"output_index": out_idx, "item": item}),
                );
                output_items.push(item);
            }
        };

        let close_message = |open_message: &mut Option<(u32, String, String)>,
                             output_items: &mut Vec<ResponseOutputItem>,
                             sse_tx: &mpsc::UnboundedSender<Result<Event, Infallible>>,
                             seq: &mut u64| {
            if let Some((out_idx, item_id, text)) = open_message.take() {
                emit(
                    sse_tx,
                    seq,
                    "response.output_text.done",
                    json!({
                        "item_id": item_id,
                        "output_index": out_idx,
                        "content_index": 0,
                        "text": text,
                        "logprobs": [],
                    }),
                );
                let part = OutputTextPart::new(text.clone());
                emit(
                    sse_tx,
                    seq,
                    "response.content_part.done",
                    json!({
                        "item_id": item_id,
                        "output_index": out_idx,
                        "content_index": 0,
                        "part": part,
                    }),
                );
                let item = ResponseOutputItem::Message {
                    id: item_id,
                    status: "completed",
                    role: "assistant",
                    content: vec![OutputTextPart::new(text)],
                };
                emit(
                    sse_tx,
                    seq,
                    "response.output_item.done",
                    json!({"output_index": out_idx, "item": item}),
                );
                output_items.push(item);
            }
        };

        let emit_text_delta = |delta: String,
                               open_reasoning: &mut Option<(u32, String, String)>,
                               open_message: &mut Option<(u32, String, String)>,
                               output_items: &mut Vec<ResponseOutputItem>,
                               next_output_index: &mut u32,
                               final_text: &mut String,
                               sse_tx: &mpsc::UnboundedSender<Result<Event, Infallible>>,
                               seq: &mut u64| {
            if delta.is_empty() {
                return;
            }
            close_reasoning(open_reasoning, output_items, sse_tx, seq);
            if open_message.is_none() {
                let out_idx = *next_output_index;
                *next_output_index += 1;
                let item_id = format!("msg_{}", &Uuid::new_v4().simple().to_string()[..16]);
                let item = ResponseOutputItem::Message {
                    id: item_id.clone(),
                    status: "in_progress",
                    role: "assistant",
                    content: vec![],
                };
                emit(
                    sse_tx,
                    seq,
                    "response.output_item.added",
                    json!({"output_index": out_idx, "item": item}),
                );
                emit(
                    sse_tx,
                    seq,
                    "response.content_part.added",
                    json!({
                        "item_id": item_id,
                        "output_index": out_idx,
                        "content_index": 0,
                        "part": OutputTextPart::new(String::new()),
                    }),
                );
                *open_message = Some((out_idx, item_id, String::new()));
            }
            let (out_idx, item_id, text) = open_message.as_mut().unwrap();
            text.push_str(&delta);
            final_text.push_str(&delta);
            emit(
                sse_tx,
                seq,
                "response.output_text.delta",
                json!({
                    "item_id": item_id,
                    "output_index": *out_idx,
                    "content_index": 0,
                    "delta": delta,
                    "logprobs": [],
                }),
            );
        };

        let mut final_text = String::new();
        let mut final_usage = None;
        let mut final_status = "completed";
        let mut final_incomplete = None;

        #[allow(clippy::too_many_arguments)]
        let dispatch_parsed = |events: &mut Vec<ParsedEvent>,
                               open_reasoning: &mut Option<(u32, String, String)>,
                               open_message: &mut Option<(u32, String, String)>,
                               output_items: &mut Vec<ResponseOutputItem>,
                               next_output_index: &mut u32,
                               final_text: &mut String,
                               reasoning_tokens: &mut usize,
                               stopper: &mut chat::StopSequenceMatcher,
                               sse_tx: &mpsc::UnboundedSender<Result<Event, Infallible>>,
                               seq: &mut u64|
         -> (bool, bool) {
            for pe in events.drain(..) {
                if sse_tx.is_closed() {
                    return (false, false);
                }
                match pe {
                    ParsedEvent::ReasoningDelta(delta) => {
                        *reasoning_tokens += 1;
                        if open_reasoning.is_none() {
                            let out_idx = *next_output_index;
                            *next_output_index += 1;
                            let item_id =
                                format!("rs_{}", &Uuid::new_v4().simple().to_string()[..16]);
                            let item = ResponseOutputItem::Reasoning {
                                id: item_id.clone(),
                                status: "in_progress",
                                content: vec![],
                                summary: vec![],
                            };
                            emit(
                                sse_tx,
                                seq,
                                "response.output_item.added",
                                json!({"output_index": out_idx, "item": item}),
                            );
                            *open_reasoning = Some((out_idx, item_id, String::new()));
                        }
                        let (out_idx, item_id, text) = open_reasoning.as_mut().unwrap();
                        text.push_str(&delta);
                        emit(
                            sse_tx,
                            seq,
                            "response.reasoning_text.delta",
                            json!({
                                "item_id": item_id,
                                "output_index": *out_idx,
                                "content_index": 0,
                                "delta": delta,
                            }),
                        );
                    }
                    ParsedEvent::ReasoningDone => {
                        close_reasoning(open_reasoning, output_items, sse_tx, seq);
                    }
                    ParsedEvent::TextDelta(delta) => {
                        let (safe, hit) = stopper.push(&delta);
                        emit_text_delta(
                            safe,
                            open_reasoning,
                            open_message,
                            output_items,
                            next_output_index,
                            final_text,
                            sse_tx,
                            seq,
                        );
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
                        emit_text_delta(
                            rem,
                            open_reasoning,
                            open_message,
                            output_items,
                            next_output_index,
                            final_text,
                            sse_tx,
                            seq,
                        );
                        close_reasoning(open_reasoning, output_items, sse_tx, seq);
                        close_message(open_message, output_items, sse_tx, seq);
                        let out_idx = *next_output_index;
                        *next_output_index += 1;
                        let item_id =
                            format!("fc_{}", &Uuid::new_v4().simple().to_string()[..16]);
                        let added = ResponseOutputItem::FunctionCall {
                            id: item_id.clone(),
                            status: "in_progress",
                            call_id: call_id.clone(),
                            name: name.clone(),
                            arguments: String::new(),
                        };
                        emit(
                            sse_tx,
                            seq,
                            "response.output_item.added",
                            json!({"output_index": out_idx, "item": added}),
                        );
                        emit(
                            sse_tx,
                            seq,
                            "response.function_call_arguments.delta",
                            json!({
                                "item_id": item_id,
                                "output_index": out_idx,
                                "delta": arguments,
                            }),
                        );
                        emit(
                            sse_tx,
                            seq,
                            "response.function_call_arguments.done",
                            json!({
                                "item_id": item_id,
                                "output_index": out_idx,
                                "name": name,
                                "arguments": arguments,
                            }),
                        );
                        let done_item = ResponseOutputItem::FunctionCall {
                            id: item_id,
                            status: "completed",
                            call_id,
                            name,
                            arguments,
                        };
                        emit(
                            sse_tx,
                            seq,
                            "response.output_item.done",
                            json!({"output_index": out_idx, "item": done_item}),
                        );
                        output_items.push(done_item);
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
                        &mut open_reasoning,
                        &mut open_message,
                        &mut output_items,
                        &mut next_output_index,
                        &mut final_text,
                        &mut reasoning_tokens,
                        &mut stopper,
                        &sse_tx,
                        &mut seq,
                    );
                    if !open {
                        return;
                    }
                    if hit {
                        close_reasoning(&mut open_reasoning, &mut output_items, &sse_tx, &mut seq);
                        close_message(&mut open_message, &mut output_items, &sse_tx, &mut seq);
                        final_usage = Some(ResponseUsage {
                            input_tokens: fallback_prompt_tokens,
                            input_tokens_details: InputTokensDetails { cached_tokens: 0 },
                            output_tokens: output_tokens_seen,
                            output_tokens_details: OutputTokensDetails { reasoning_tokens },
                            total_tokens: fallback_prompt_tokens + output_tokens_seen,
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
                        &mut open_reasoning,
                        &mut open_message,
                        &mut output_items,
                        &mut next_output_index,
                        &mut final_text,
                        &mut reasoning_tokens,
                        &mut stopper,
                        &sse_tx,
                        &mut seq,
                    );
                    if !open {
                        return;
                    }
                    if !hit {
                        let rem = stopper.flush();
                        emit_text_delta(
                            rem,
                            &mut open_reasoning,
                            &mut open_message,
                            &mut output_items,
                            &mut next_output_index,
                            &mut final_text,
                            &sse_tx,
                            &mut seq,
                        );
                    }
                    close_reasoning(&mut open_reasoning, &mut output_items, &sse_tx, &mut seq);
                    close_message(&mut open_message, &mut output_items, &sse_tx, &mut seq);

                    if !hit && finish_reason == "length" {
                        final_status = "incomplete";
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
                    emit(
                        &sse_tx,
                        &mut seq,
                        "response.failed",
                        json!({
                            "response": base_resp(
                                "failed",
                                output_items,
                                final_text,
                                final_usage,
                                None,
                                Some(err_obj),
                            )
                        }),
                    );
                    return;
                }
            }
        }

        let terminal_type = if final_status == "incomplete" {
            "response.incomplete"
        } else {
            "response.completed"
        };
        emit(
            &sse_tx,
            &mut seq,
            terminal_type,
            json!({
                "response": base_resp(
                    final_status,
                    output_items,
                    final_text,
                    final_usage,
                    final_incomplete,
                    None,
                )
            }),
        );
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
        assert_eq!(models[0]["maxTokens"], 4096);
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
    async fn create_response_enforces_1m_http_400_for_real_engine_and_preserves_mock() {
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
        //    142,344 (agentic coding), 1,048,575, and 1,048,576 pass admission;
        //    1,048,577 and usize::MAX overflow fail fast with HTTP 400.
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
        assert_eq!(resp_over.status(), StatusCode::BAD_REQUEST, "total=1048577 must return HTTP 400");
        let body_over = axum::body::to_bytes(resp_over.into_body(), usize::MAX)
            .await
            .unwrap();
        let json_over: Value = serde_json::from_slice(&body_over).unwrap();
        assert_eq!(json_over["error"]["code"], "context_length_exceeded");
        assert!(
            json_over["error"]["message"]
                .as_str()
                .unwrap_or("")
                .contains("1048576")
        );

        let resp_ovf = create_response(
            State(real_state),
            Json(make_req("hello", Some(usize::MAX))),
        )
        .await;
        assert_eq!(
            resp_ovf.status(),
            StatusCode::BAD_REQUEST,
            "prompt_tokens + usize::MAX overflow must return HTTP 400"
        );
        let body_ovf = axum::body::to_bytes(resp_ovf.into_body(), usize::MAX)
            .await
            .unwrap();
        let json_ovf: Value = serde_json::from_slice(&body_ovf).unwrap();
        assert_eq!(json_ovf["error"]["code"], "context_length_exceeded");
        assert!(
            json_ovf["error"]["message"]
                .as_str()
                .unwrap_or("")
                .contains("overflow")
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

        // 7. Real-engine 1M admission guard applies identically to /v1/chat/completions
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
        assert_eq!(over.status(), StatusCode::BAD_REQUEST);
        let over_json: Value = serde_json::from_slice(
            &axum::body::to_bytes(over.into_body(), usize::MAX)
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(over_json["error"]["code"], "context_length_exceeded");

        srv.abort();
    }
}
