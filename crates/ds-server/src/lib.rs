//! OpenAI Responses API HTTP/SSE server (`POST /v1/responses`, `GET /v1/models`, `GET /health`)
//! for DeepSeek-V4.1-Flash-1017 on DGX Station GB300.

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
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/v1/models/{*id}", get(get_model))
        .route("/v1/responses", post(create_response))
        .layer(CorsLayer::permissive())
        .with_state(state)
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
    json!({
        "id": id,
        "object": "model",
        "created": created,
        "owned_by": "deepseek-scratch-gb300",
        "root": state.engine.model_name,
        "parent": Value::Null,
        "max_model_len": 1_048_576usize,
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
    let response_id = format!("resp_{}", Uuid::new_v4().simple());
    let created_at = unix_ts();

    // Direct hardcoded DeepSeek-V4.1 formatting inside a pooled BumpArena (zero global heap churn!)
    let (prompt_tokens, thinking_enabled) = {
        let arena = state.arenas.checkout();
        let (prompt, thinking) = format_deepseek_v41_prompt(&req, &arena);
        match state.tokenizer.encode(prompt.as_str()) {
            Ok(ids) => (ids, thinking),
            Err(e) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({"error": {"message": format!("tokenization failed: {e}")}})),
                )
                    .into_response();
            }
        }
    };

    let max_output_tokens = req.max_output_tokens.unwrap_or(4096);
    if let Err(msg) = state
        .engine
        .validate_admission_bounds(prompt_tokens.len(), max_output_tokens)
    {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": {
                    "message": msg,
                    "type": "invalid_request_error",
                    "param": "input",
                    "code": "context_length_exceeded",
                }
            })),
        )
            .into_response();
    }

    let gen_req = GenerationRequest {
        request_id: response_id.clone(),
        prompt_tokens,
        max_output_tokens,
        temperature: req.temperature.unwrap_or(0.6),
        top_p: req.top_p.unwrap_or(0.95),
        ignore_eos: req.ignore_eos.unwrap_or(false),
        has_tools: !req.tools.is_empty(),
        thinking_enabled,
    };

    let rx = match state.engine.submit(gen_req) {
        Ok(rx) => rx,
        Err(e) => {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({"error": {"message": e.to_string()}})),
            )
                .into_response();
        }
    };

    if stream_mode {
        stream_responses_sse(
            response_id,
            created_at,
            model,
            req.reasoning,
            thinking_enabled,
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
            thinking_enabled,
            state.tokenizer.clone(),
            rx,
        )
        .await
        .into_response()
    }
}

async fn collect_non_streaming_response(
    response_id: String,
    created_at: u64,
    model: String,
    reasoning_cfg: Option<ds_frontend::ResponsesReasoning>,
    thinking_enabled: bool,
    tokenizer: DeepSeekTokenizer,
    mut rx: mpsc::UnboundedReceiver<StreamEvent>,
) -> impl IntoResponse {
    let mut dec = tokenizer.incremental_decoder();
    let mut parser = DeepSeekV41OutputParser::new(thinking_enabled);
    let mut parsed_events = Vec::new();

    let mut reasoning_text = String::new();
    let mut message_text = String::new();
    let mut tool_calls: Vec<(String, String, String)> = Vec::new();
    let mut usage: Option<ResponseUsage> = None;
    let mut status = "completed";
    let mut incomplete_details = None;
    let mut reasoning_tokens = 0usize;

    while let Some(ev) = rx.recv().await {
        match ev {
            StreamEvent::Token {
                token_id,
                text_override,
            } => {
                let piece = text_override.unwrap_or_else(|| dec.push_token(token_id));
                parsed_events.clear();
                parser.push(&piece, &mut parsed_events);
                for pe in parsed_events.drain(..) {
                    match pe {
                        ParsedEvent::ReasoningDelta(d) => {
                            reasoning_tokens += 1;
                            reasoning_text.push_str(&d);
                        }
                        ParsedEvent::ReasoningDone => {}
                        ParsedEvent::TextDelta(d) => message_text.push_str(&d),
                        ParsedEvent::ToolCall {
                            call_id,
                            name,
                            arguments,
                        } => tool_calls.push((call_id, name, arguments)),
                    }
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
                for pe in parsed_events.drain(..) {
                    match pe {
                        ParsedEvent::ReasoningDelta(d) => reasoning_text.push_str(&d),
                        ParsedEvent::ReasoningDone => {}
                        ParsedEvent::TextDelta(d) => message_text.push_str(&d),
                        ParsedEvent::ToolCall {
                            call_id,
                            name,
                            arguments,
                        } => tool_calls.push((call_id, name, arguments)),
                    }
                }
                if finish_reason == "length" {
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
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({"error": {"message": msg}})),
                )
                    .into_response();
            }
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

fn stream_responses_sse(
    response_id: String,
    created_at: u64,
    model: String,
    reasoning_cfg: Option<ds_frontend::ResponsesReasoning>,
    thinking_enabled: bool,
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
                         incomplete_details: Option<IncompleteDetails>| {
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
                error: None,
            }
        };

        // response.created & response.in_progress
        if !emit(
            &sse_tx,
            &mut seq,
            "response.created",
            json!({"response": base_resp("in_progress", vec![], String::new(), None, None)}),
        ) {
            return;
        }
        if !emit(
            &sse_tx,
            &mut seq,
            "response.in_progress",
            json!({"response": base_resp("in_progress", vec![], String::new(), None, None)}),
        ) {
            return;
        }

        let mut dec = tokenizer.incremental_decoder();
        let mut parser = DeepSeekV41OutputParser::new(thinking_enabled);
        let mut parsed_events = Vec::new();

        let mut output_items: Vec<ResponseOutputItem> = Vec::new();
        let mut next_output_index = 0u32;

        // Track open reasoning item
        let mut open_reasoning: Option<(u32, String, String)> = None; // (out_idx, item_id, text)
        // Track open assistant message item
        let mut open_message: Option<(u32, String, String)> = None;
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

        let mut final_text = String::new();
        let mut final_usage = None;
        let mut final_status = "completed";
        let mut final_incomplete = None;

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
                    let piece = text_override.unwrap_or_else(|| dec.push_token(token_id));
                    parsed_events.clear();
                    parser.push(&piece, &mut parsed_events);
                    for pe in parsed_events.drain(..) {
                        if sse_tx.is_closed() {
                            return;
                        }
                        match pe {
                            ParsedEvent::ReasoningDelta(delta) => {
                                reasoning_tokens += 1;
                                if open_reasoning.is_none() {
                                    let out_idx = next_output_index;
                                    next_output_index += 1;
                                    let item_id =
                                        format!("rs_{}", &Uuid::new_v4().simple().to_string()[..16]);
                                    let item = ResponseOutputItem::Reasoning {
                                        id: item_id.clone(),
                                        status: "in_progress",
                                        content: vec![],
                                        summary: vec![],
                                    };
                                    emit(
                                        &sse_tx,
                                        &mut seq,
                                        "response.output_item.added",
                                        json!({"output_index": out_idx, "item": item}),
                                    );
                                    open_reasoning = Some((out_idx, item_id, String::new()));
                                }
                                let (out_idx, item_id, text) = open_reasoning.as_mut().unwrap();
                                text.push_str(&delta);
                                emit(
                                    &sse_tx,
                                    &mut seq,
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
                                close_reasoning(
                                    &mut open_reasoning,
                                    &mut output_items,
                                    &sse_tx,
                                    &mut seq,
                                );
                            }
                            ParsedEvent::TextDelta(delta) => {
                                close_reasoning(
                                    &mut open_reasoning,
                                    &mut output_items,
                                    &sse_tx,
                                    &mut seq,
                                );
                                if open_message.is_none() {
                                    let out_idx = next_output_index;
                                    next_output_index += 1;
                                    let item_id = format!(
                                        "msg_{}",
                                        &Uuid::new_v4().simple().to_string()[..16]
                                    );
                                    let item = ResponseOutputItem::Message {
                                        id: item_id.clone(),
                                        status: "in_progress",
                                        role: "assistant",
                                        content: vec![],
                                    };
                                    emit(
                                        &sse_tx,
                                        &mut seq,
                                        "response.output_item.added",
                                        json!({"output_index": out_idx, "item": item}),
                                    );
                                    emit(
                                        &sse_tx,
                                        &mut seq,
                                        "response.content_part.added",
                                        json!({
                                            "item_id": item_id,
                                            "output_index": out_idx,
                                            "content_index": 0,
                                            "part": OutputTextPart::new(String::new()),
                                        }),
                                    );
                                    open_message = Some((out_idx, item_id, String::new()));
                                }
                                let (out_idx, item_id, text) = open_message.as_mut().unwrap();
                                text.push_str(&delta);
                                final_text.push_str(&delta);
                                emit(
                                    &sse_tx,
                                    &mut seq,
                                    "response.output_text.delta",
                                    json!({
                                        "item_id": item_id,
                                        "output_index": *out_idx,
                                        "content_index": 0,
                                        "delta": delta,
                                        "logprobs": [],
                                    }),
                                );
                            }
                            ParsedEvent::ToolCall {
                                call_id,
                                name,
                                arguments,
                            } => {
                                close_reasoning(
                                    &mut open_reasoning,
                                    &mut output_items,
                                    &sse_tx,
                                    &mut seq,
                                );
                                close_message(
                                    &mut open_message,
                                    &mut output_items,
                                    &sse_tx,
                                    &mut seq,
                                );
                                let out_idx = next_output_index;
                                next_output_index += 1;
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
                                    &sse_tx,
                                    &mut seq,
                                    "response.output_item.added",
                                    json!({"output_index": out_idx, "item": added}),
                                );
                                emit(
                                    &sse_tx,
                                    &mut seq,
                                    "response.function_call_arguments.delta",
                                    json!({
                                        "item_id": item_id,
                                        "output_index": out_idx,
                                        "delta": arguments,
                                    }),
                                );
                                emit(
                                    &sse_tx,
                                    &mut seq,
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
                                    &sse_tx,
                                    &mut seq,
                                    "response.output_item.done",
                                    json!({"output_index": out_idx, "item": done_item}),
                                );
                                output_items.push(done_item);
                            }
                        }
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
                    for pe in parsed_events.drain(..) {
                        if let ParsedEvent::TextDelta(d) = pe {
                            final_text.push_str(&d);
                            if let Some((_, _, ref mut t)) = open_message {
                                t.push_str(&d);
                            }
                        }
                    }
                    close_reasoning(&mut open_reasoning, &mut output_items, &sse_tx, &mut seq);
                    close_message(&mut open_message, &mut output_items, &sse_tx, &mut seq);

                    if finish_reason == "length" {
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
                    emit(
                        &sse_tx,
                        &mut seq,
                        "response.failed",
                        json!({"error": {"message": msg}}),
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
            json!({"response": base_resp(final_status, output_items, final_text, final_usage, final_incomplete)}),
        );
    });

    Sse::new(UnboundedReceiverStream::new(sse_rx)).keep_alive(KeepAlive::default())
}

fn unix_ts() -> u64 {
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
    async fn sse_client_disconnect_drops_engine_receiver_while_idle_in_prefill() {
        let tokenizer = tiny_test_tokenizer();
        let (engine_tx, engine_rx) = mpsc::unbounded_channel::<StreamEvent>();

        let response = stream_responses_sse(
            "resp_disconnect_test".to_string(),
            0,
            "current".to_string(),
            None,
            false,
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
}
