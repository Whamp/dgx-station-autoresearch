//! OpenAI Chat Completions API (`POST /v1/chat/completions`) and shared streaming
//! stop-sequence matcher for both `/v1/responses` and `/v1/chat/completions`.

use std::convert::Infallible;
use std::sync::Arc;

use axum::Json;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use ds_engine::StreamEvent;
use ds_frontend::{
    ChatAssistantMessage, ChatCompletionChoice, ChatCompletionChunk, ChatCompletionChunkChoice,
    ChatCompletionDelta, ChatCompletionRequest, ChatCompletionResponse,
    ChatCompletionTokensDetails, ChatCompletionUsage, ChatPromptTokensDetails, ChatToolCall,
    ChatToolCallDelta, ChatToolCallFunction, ChatToolCallFunctionDelta, DeepSeekTokenizer,
    DeepSeekV41OutputParser, ParsedEvent,
};
use serde_json::json;
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;
use uuid::Uuid;

use crate::{AppState, error_response, maybe_tap_request_trace, prepare_generation, unix_ts};

/// Streaming-safe stop sequence filter over visible assistant text.
///
/// Buffers at most `max_stop_bytes - 1` trailing bytes (always snapped to a UTF-8 char boundary)
/// so a stop sequence split across arbitrary token boundaries is never leaked to the client.
/// Zero buffering when `stops` is empty.
pub(crate) struct StopSequenceMatcher {
    stops: Vec<String>,
    max_len: usize,
    pending: String,
    stopped: bool,
}

impl StopSequenceMatcher {
    pub fn new(stops: Vec<String>) -> Self {
        let stops: Vec<String> = stops.into_iter().filter(|s| !s.is_empty()).collect();
        let max_len = stops.iter().map(|s| s.len()).max().unwrap_or(0);
        Self {
            stops,
            max_len,
            pending: String::new(),
            stopped: false,
        }
    }

    pub fn is_stopped(&self) -> bool {
        self.stopped
    }

    /// Push a visible text delta. Returns `(safe_to_emit, hit_stop)`.
    pub fn push(&mut self, delta: &str) -> (String, bool) {
        if self.stopped || delta.is_empty() {
            return (String::new(), self.stopped);
        }
        if self.stops.is_empty() {
            return (delta.to_string(), false);
        }

        self.pending.push_str(delta);

        // Earliest match across all stop sequences wins (exact OpenAI behavior).
        let mut earliest: Option<usize> = None;
        for stop in &self.stops {
            if let Some(pos) = self.pending.find(stop.as_str()) {
                earliest = Some(match earliest {
                    Some(cur) => cur.min(pos),
                    None => pos,
                });
            }
        }
        if let Some(pos) = earliest {
            let emit = self.pending[..pos].to_string();
            self.pending.clear();
            self.stopped = true;
            return (emit, true);
        }

        // Hold back at most `max_len - 1` trailing bytes (snapped to a char boundary).
        let keep = self.max_len.saturating_sub(1);
        if self.pending.len() <= keep {
            return (String::new(), false);
        }
        let mut split = self.pending.len() - keep;
        while split > 0 && !self.pending.is_char_boundary(split) {
            split -= 1;
        }
        let emit = self.pending[..split].to_string();
        self.pending.drain(..split);
        (emit, false)
    }

    /// Flush any remaining buffered text when the stream finishes without hitting a stop sequence.
    pub fn flush(&mut self) -> String {
        if self.stopped {
            self.pending.clear();
            return String::new();
        }
        std::mem::take(&mut self.pending)
    }
}

pub(crate) async fn create_chat_completion_route(
    State(state): State<Arc<AppState>>,
    body: Bytes,
) -> Response {
    let trace_body = ds_engine::trace_elapsed_ms()
        .map(|ms| (ms, String::from_utf8_lossy(&body).into_owned()));
    let chat_req: ChatCompletionRequest = match serde_json::from_slice(&body) {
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
    create_chat_completion_inner(state, chat_req, trace_body).await
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) async fn create_chat_completion(
    State(state): State<Arc<AppState>>,
    Json(chat_req): Json<ChatCompletionRequest>,
) -> Response {
    create_chat_completion_inner(state, chat_req, None).await
}

async fn create_chat_completion_inner(
    state: Arc<AppState>,
    chat_req: ChatCompletionRequest,
    trace_body: Option<(u64, String)>,
) -> Response {
    let resp_req = match chat_req.to_responses_request() {
        Ok(r) => r,
        Err((msg, param)) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                msg,
                "invalid_request_error",
                Some(param),
                "invalid_request",
            );
        }
    };

    let model = resp_req
        .model
        .clone()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "current".to_string());
    let stream_mode = chat_req.stream.unwrap_or(false);
    let include_usage = chat_req
        .stream_options
        .as_ref()
        .and_then(|o| o.include_usage)
        .unwrap_or(false);
    let stop_sequences = resp_req
        .stop
        .as_ref()
        .map(|s| s.as_non_empty_vec())
        .unwrap_or_default();
    let completion_id = format!("chatcmpl-{}", Uuid::new_v4().simple());
    let created = unix_ts();

    let (rx, prompt_tokens_len, thinking_enabled) =
        match prepare_generation(&state, &resp_req, completion_id.clone()) {
            Ok(v) => v,
            Err(resp) => return resp,
        };
    let rx = maybe_tap_request_trace("/v1/chat/completions", trace_body, prompt_tokens_len, rx);

    if stream_mode {
        stream_chat_completion_sse(
            completion_id,
            created,
            model,
            prompt_tokens_len,
            thinking_enabled,
            include_usage,
            stop_sequences,
            state.tokenizer.clone(),
            rx,
        )
        .into_response()
    } else {
        collect_non_streaming_chat_completion(
            completion_id,
            created,
            model,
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
async fn collect_non_streaming_chat_completion(
    completion_id: String,
    created: u64,
    model: String,
    fallback_prompt_tokens: usize,
    thinking_enabled: bool,
    stop_sequences: Vec<String>,
    tokenizer: DeepSeekTokenizer,
    mut rx: mpsc::UnboundedReceiver<StreamEvent>,
) -> Response {
    let mut dec = tokenizer.incremental_decoder();
    let mut parser = DeepSeekV41OutputParser::new(thinking_enabled);
    let mut stopper = StopSequenceMatcher::new(stop_sequences);
    let mut parsed_events = Vec::new();

    let mut reasoning_text = String::new();
    let mut content_text = String::new();
    let mut tool_calls: Vec<ChatToolCall> = Vec::new();
    let mut finish_reason: &'static str = "stop";
    let mut prompt_tokens = fallback_prompt_tokens;
    let mut cached_tokens = 0usize;
    let mut completion_tokens = 0usize;
    let mut reasoning_tokens = 0usize;

    let handle_events = |events: &mut Vec<ParsedEvent>,
                             reasoning_text: &mut String,
                             content_text: &mut String,
                             tool_calls: &mut Vec<ChatToolCall>,
                             reasoning_tokens: &mut usize,
                             stopper: &mut StopSequenceMatcher|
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
                        content_text.push_str(&safe);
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
                    let tail = stopper.flush();
                    if !tail.is_empty() {
                        content_text.push_str(&tail);
                    }
                    tool_calls.push(ChatToolCall {
                        id: call_id,
                        kind: "function".to_string(),
                        function: ChatToolCallFunction { name, arguments },
                    });
                }
            }
        }
        false
    };

    while let Some(ev) = rx.recv().await {
        match ev {
            StreamEvent::PromptStats {
                prompt_tokens: pt,
                cached_tokens: ct,
            } => {
                prompt_tokens = pt;
                cached_tokens = ct;
            }
            StreamEvent::Token {
                token_id,
                text_override,
            } => {
                completion_tokens += 1;
                let piece = text_override.unwrap_or_else(|| dec.push_token(token_id));
                parsed_events.clear();
                parser.push(&piece, &mut parsed_events);
                if handle_events(
                    &mut parsed_events,
                    &mut reasoning_text,
                    &mut content_text,
                    &mut tool_calls,
                    &mut reasoning_tokens,
                    &mut stopper,
                ) {
                    finish_reason = "stop";
                    drop(rx);
                    break;
                }
            }
            StreamEvent::Finished {
                finish_reason: engine_finish,
                prompt_tokens: pt,
                cached_tokens: ct,
                output_tokens: ot,
            } => {
                prompt_tokens = pt;
                cached_tokens = ct;
                completion_tokens = ot;
                let tail = dec.flush();
                if !tail.is_empty() {
                    parser.push(&tail, &mut parsed_events);
                }
                parser.finish(&mut parsed_events);
                let hit = handle_events(
                    &mut parsed_events,
                    &mut reasoning_text,
                    &mut content_text,
                    &mut tool_calls,
                    &mut reasoning_tokens,
                    &mut stopper,
                );
                if !hit {
                    let rem = stopper.flush();
                    if !rem.is_empty() {
                        content_text.push_str(&rem);
                    }
                }
                finish_reason = if hit {
                    "stop"
                } else if engine_finish == "length" {
                    "length"
                } else if !tool_calls.is_empty() {
                    "tool_calls"
                } else {
                    "stop"
                };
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
            content_text.push_str(&rem);
        }
    }

    let content = if content_text.is_empty() && !tool_calls.is_empty() {
        None
    } else {
        Some(content_text)
    };
    let reasoning_content = if reasoning_text.is_empty() {
        None
    } else {
        Some(reasoning_text)
    };
    let tool_calls_opt = if tool_calls.is_empty() {
        None
    } else {
        Some(tool_calls)
    };

    let resp = ChatCompletionResponse {
        id: completion_id,
        object: "chat.completion",
        created,
        model,
        choices: vec![ChatCompletionChoice {
            index: 0,
            message: ChatAssistantMessage {
                role: "assistant",
                content,
                reasoning_content,
                tool_calls: tool_calls_opt,
            },
            logprobs: None,
            finish_reason,
        }],
        usage: ChatCompletionUsage {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
            prompt_tokens_details: ChatPromptTokensDetails { cached_tokens },
            completion_tokens_details: ChatCompletionTokensDetails { reasoning_tokens },
        },
    };
    Json(resp).into_response()
}

#[allow(clippy::too_many_arguments)]
fn stream_chat_completion_sse(
    completion_id: String,
    created: u64,
    model: String,
    fallback_prompt_tokens: usize,
    thinking_enabled: bool,
    include_usage: bool,
    stop_sequences: Vec<String>,
    tokenizer: DeepSeekTokenizer,
    mut rx: mpsc::UnboundedReceiver<StreamEvent>,
) -> impl IntoResponse {
    let (sse_tx, sse_rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();

    tokio::spawn(async move {
        let send_chunk = |sse_tx: &mpsc::UnboundedSender<Result<Event, Infallible>>,
                          choices: Vec<ChatCompletionChunkChoice>,
                          usage: Option<ChatCompletionUsage>|
         -> bool {
            let chunk = ChatCompletionChunk {
                id: completion_id.clone(),
                object: "chat.completion.chunk",
                created,
                model: model.clone(),
                choices,
                usage,
            };
            if let Ok(data) = serde_json::to_string(&chunk) {
                sse_tx.send(Ok(Event::default().data(data))).is_ok()
            } else {
                !sse_tx.is_closed()
            }
        };

        // Initial assistant role delta chunk (standard OpenAI Chat Completions SSE contract)
        if !send_chunk(
            &sse_tx,
            vec![ChatCompletionChunkChoice {
                index: 0,
                delta: ChatCompletionDelta {
                    role: Some("assistant"),
                    ..Default::default()
                },
                logprobs: None,
                finish_reason: None,
            }],
            None,
        ) {
            return;
        }

        let mut dec = tokenizer.incremental_decoder();
        let mut parser = DeepSeekV41OutputParser::new(thinking_enabled);
        let mut stopper = StopSequenceMatcher::new(stop_sequences);
        let mut parsed_events = Vec::new();

        let mut prompt_tokens = fallback_prompt_tokens;
        let mut cached_tokens = 0usize;
        let mut completion_tokens = 0usize;
        let mut reasoning_tokens = 0usize;
        let mut tool_call_index = 0u32;
        let mut finish_reason: &'static str = "stop";

        let dispatch_parsed = |events: &mut Vec<ParsedEvent>,
                               sse_tx: &mpsc::UnboundedSender<Result<Event, Infallible>>,
                               stopper: &mut StopSequenceMatcher,
                               reasoning_tokens: &mut usize,
                               tool_call_index: &mut u32|
         -> (bool, bool) {
            // Returns (still_open, hit_stop)
            for pe in events.drain(..) {
                if sse_tx.is_closed() {
                    return (false, false);
                }
                match pe {
                    ParsedEvent::ReasoningDelta(delta) => {
                        *reasoning_tokens += 1;
                        if !send_chunk(
                            sse_tx,
                            vec![ChatCompletionChunkChoice {
                                index: 0,
                                delta: ChatCompletionDelta {
                                    reasoning_content: Some(delta),
                                    ..Default::default()
                                },
                                logprobs: None,
                                finish_reason: None,
                            }],
                            None,
                        ) {
                            return (false, false);
                        }
                    }
                    ParsedEvent::ReasoningDone => {}
                    ParsedEvent::TextDelta(delta) => {
                        let (safe, hit) = stopper.push(&delta);
                        if !safe.is_empty()
                            && !send_chunk(
                                sse_tx,
                                vec![ChatCompletionChunkChoice {
                                    index: 0,
                                    delta: ChatCompletionDelta {
                                        content: Some(safe),
                                        ..Default::default()
                                    },
                                    logprobs: None,
                                    finish_reason: None,
                                }],
                                None,
                            )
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
                            && !send_chunk(
                                sse_tx,
                                vec![ChatCompletionChunkChoice {
                                    index: 0,
                                    delta: ChatCompletionDelta {
                                        content: Some(rem),
                                        ..Default::default()
                                    },
                                    logprobs: None,
                                    finish_reason: None,
                                }],
                                None,
                            )
                        {
                            return (false, false);
                        }
                        let idx = *tool_call_index;
                        *tool_call_index += 1;
                        if !send_chunk(
                            sse_tx,
                            vec![ChatCompletionChunkChoice {
                                index: 0,
                                delta: ChatCompletionDelta {
                                    tool_calls: Some(vec![ChatToolCallDelta {
                                        index: idx,
                                        id: Some(call_id),
                                        kind: Some("function"),
                                        function: ChatToolCallFunctionDelta {
                                            name: Some(name),
                                            arguments,
                                        },
                                    }]),
                                    ..Default::default()
                                },
                                logprobs: None,
                                finish_reason: None,
                            }],
                            None,
                        ) {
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
                    prompt_tokens: pt,
                    cached_tokens: ct,
                } => {
                    prompt_tokens = pt;
                    cached_tokens = ct;
                }
                StreamEvent::Token {
                    token_id,
                    text_override,
                } => {
                    completion_tokens += 1;
                    let piece = text_override.unwrap_or_else(|| dec.push_token(token_id));
                    parsed_events.clear();
                    parser.push(&piece, &mut parsed_events);
                    let (open, hit) = dispatch_parsed(
                        &mut parsed_events,
                        &sse_tx,
                        &mut stopper,
                        &mut reasoning_tokens,
                        &mut tool_call_index,
                    );
                    if !open {
                        return;
                    }
                    if hit {
                        finish_reason = "stop";
                        drop(rx);
                        break;
                    }
                }
                StreamEvent::Finished {
                    finish_reason: engine_finish,
                    prompt_tokens: pt,
                    cached_tokens: ct,
                    output_tokens: ot,
                } => {
                    prompt_tokens = pt;
                    cached_tokens = ct;
                    completion_tokens = ot;
                    let tail = dec.flush();
                    if !tail.is_empty() {
                        parser.push(&tail, &mut parsed_events);
                    }
                    parser.finish(&mut parsed_events);
                    let (open, hit) = dispatch_parsed(
                        &mut parsed_events,
                        &sse_tx,
                        &mut stopper,
                        &mut reasoning_tokens,
                        &mut tool_call_index,
                    );
                    if !open {
                        return;
                    }
                    if !hit {
                        let rem = stopper.flush();
                        if !rem.is_empty()
                            && !send_chunk(
                                &sse_tx,
                                vec![ChatCompletionChunkChoice {
                                    index: 0,
                                    delta: ChatCompletionDelta {
                                        content: Some(rem),
                                        ..Default::default()
                                    },
                                    logprobs: None,
                                    finish_reason: None,
                                }],
                                None,
                            )
                        {
                            return;
                        }
                    }
                    finish_reason = if hit {
                        "stop"
                    } else if engine_finish == "length" {
                        "length"
                    } else if tool_call_index > 0 {
                        "tool_calls"
                    } else {
                        "stop"
                    };
                    break;
                }
                StreamEvent::Error(msg) => {
                    let err_payload = json!({
                        "error": {
                            "message": msg,
                            "type": "server_error",
                            "param": serde_json::Value::Null,
                            "code": "server_error",
                        }
                    });
                    if let Ok(data) = serde_json::to_string(&err_payload) {
                        let _ = sse_tx.send(Ok(Event::default().data(data)));
                    }
                    let _ = sse_tx.send(Ok(Event::default().data("[DONE]")));
                    return;
                }
            }
        }

        // Terminal finish_reason chunk
        if !send_chunk(
            &sse_tx,
            vec![ChatCompletionChunkChoice {
                index: 0,
                delta: ChatCompletionDelta::default(),
                logprobs: None,
                finish_reason: Some(finish_reason),
            }],
            None,
        ) {
            return;
        }

        // Optional final usage-only chunk (`stream_options: {"include_usage": true}`)
        if include_usage {
            let _ = send_chunk(
                &sse_tx,
                Vec::new(),
                Some(ChatCompletionUsage {
                    prompt_tokens,
                    completion_tokens,
                    total_tokens: prompt_tokens + completion_tokens,
                    prompt_tokens_details: ChatPromptTokensDetails { cached_tokens },
                    completion_tokens_details: ChatCompletionTokensDetails { reasoning_tokens },
                }),
            );
        }

        let _ = sse_tx.send(Ok(Event::default().data("[DONE]")));
    });

    Sse::new(UnboundedReceiverStream::new(sse_rx)).keep_alive(KeepAlive::default())
}
