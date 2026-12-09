//! `OpenAI` Chat Completions API (`POST /v1/chat/completions`) and shared streaming
//! stop-sequence matcher for both `/v1/responses` and `/v1/chat/completions`, running
//! natively on Monoio `io_uring` without Tokio or Axum.

use std::sync::Arc;

use ds_engine::StreamEvent;
use ds_frontend::{
    ChatAssistantMessage, ChatCompletionChoice, ChatCompletionChunk, ChatCompletionChunkChoice,
    ChatCompletionDelta, ChatCompletionRequest, ChatCompletionResponse,
    ChatCompletionTokensDetails, ChatCompletionUsage, ChatPromptTokensDetails, ChatToolCall,
    ChatToolCallDelta, ChatToolCallFunction, ChatToolCallFunctionDelta, DeepSeekTokenizer,
    DeepSeekV41OutputParser, ParsedEvent, ToolCatalog,
};
use serde_json::json;
use uuid::Uuid;

use crate::http::{DispatchResult, HttpResponse, SseNext, SseWriter};
use crate::{
    AppState, capture_request_trace, error_response, maybe_tap_request_trace, prepare_generation,
    unix_ts,
};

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
    pub(crate) fn new(stops: Vec<String>) -> Self {
        let stops: Vec<String> = stops.into_iter().filter(|s| !s.is_empty()).collect();
        let max_len = stops.iter().map(std::string::String::len).max().unwrap_or(0);
        Self {
            stops,
            max_len,
            pending: String::new(),
            stopped: false,
        }
    }

    pub(crate) fn is_stopped(&self) -> bool {
        self.stopped
    }

    /// Push a visible text delta. Returns `(safe_to_emit, hit_stop)`.
    pub(crate) fn push(&mut self, delta: &str) -> (String, bool) {
        if self.stopped || delta.is_empty() {
            return (String::new(), self.stopped);
        }
        if self.stops.is_empty() {
            return (delta.to_string(), false);
        }

        self.pending.push_str(delta);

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
    pub(crate) fn flush(&mut self) -> String {
        if self.stopped {
            self.pending.clear();
            return String::new();
        }
        std::mem::take(&mut self.pending)
    }
}

/// Everything needed to stream one `POST /v1/chat/completions` reply as SSE.
pub struct ChatSseJob {
    pub completion_id: String,
    pub created: u64,
    pub model: String,
    pub fallback_prompt_tokens: usize,
    pub thinking_enabled: bool,
    pub tools: ToolCatalog,
    pub include_usage: bool,
    pub stop_sequences: Vec<String>,
    pub tokenizer: DeepSeekTokenizer,
    pub rx: flume::Receiver<StreamEvent>,
}

impl std::fmt::Debug for ChatSseJob {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChatSseJob")
            .field("completion_id", &self.completion_id)
            .field("created", &self.created)
            .field("model", &self.model)
            .field("fallback_prompt_tokens", &self.fallback_prompt_tokens)
            .field("thinking_enabled", &self.thinking_enabled)
            .field("include_usage", &self.include_usage)
            .field("stop_sequences", &self.stop_sequences)
            .field("rx", &self.rx)
            .finish_non_exhaustive()
    }
}

pub(crate) async fn create_chat_completion_route(
    state: Arc<AppState>,
    body: Vec<u8>,
) -> DispatchResult {
    let request_trace = capture_request_trace(&body);
    let chat_req: ChatCompletionRequest = match sonic_rs::from_slice(&body) {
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

    let resp_req = match chat_req.to_responses_request() {
        Ok(r) => r,
        Err((msg, param)) => {
            return DispatchResult::Response(error_response(
                400,
                msg,
                "invalid_request_error",
                Some(param),
                "invalid_request",
            ));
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
        .map_or_default(ds_frontend::StopSequences::as_non_empty_vec);
    let completion_id = format!("chatcmpl-{}", Uuid::new_v4().simple());
    let created = unix_ts();

    let (rx, prompt_tokens_len, thinking_enabled) =
        match prepare_generation(&state, &resp_req, completion_id.clone()) {
            Ok(v) => v,
            Err(resp) => return DispatchResult::Response(resp),
        };
    let rx = maybe_tap_request_trace("/v1/chat/completions", request_trace, prompt_tokens_len, rx);
    let tools = ToolCatalog::for_request(&resp_req);

    if stream_mode {
        DispatchResult::StreamChat(ChatSseJob {
            completion_id,
            created,
            model,
            fallback_prompt_tokens: prompt_tokens_len,
            thinking_enabled,
            tools,
            include_usage,
            stop_sequences,
            tokenizer: state.tokenizer.clone(),
            rx,
        })
    } else {
        DispatchResult::Response(
            collect_non_streaming_chat_completion(
                completion_id,
                created,
                model,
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
    reason = "mirrors the ChatSseJob fields; thinking_enabled feeds \
              DeepSeekV41OutputParser::new(bool) from ds-frontend"
)]
async fn collect_non_streaming_chat_completion(
    completion_id: String,
    created: u64,
    model: String,
    fallback_prompt_tokens: usize,
    thinking_enabled: bool,
    tools: ToolCatalog,
    stop_sequences: Vec<String>,
    tokenizer: DeepSeekTokenizer,
    rx: flume::Receiver<StreamEvent>,
) -> HttpResponse {
    let mut dec = tokenizer.incremental_decoder();
    let mut parser = DeepSeekV41OutputParser::new(thinking_enabled).with_tool_catalog(tools);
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
                    let rem = stopper.flush();
                    if !rem.is_empty() {
                        content_text.push_str(&rem);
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

    while let Ok(ev) = rx.recv_async().await {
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
                return error_response(500, msg, "server_error", None, "server_error");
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
    HttpResponse::json(200, &resp)
}

async fn write_chat_chunk(
    writer: &mut SseWriter,
    completion_id: &str,
    created: u64,
    model: &str,
    choices: Vec<ChatCompletionChunkChoice>,
    usage: Option<ChatCompletionUsage>,
) -> bool {
    let chunk = ChatCompletionChunk {
        id: completion_id.to_string(),
        object: "chat.completion.chunk",
        created,
        model: model.to_string(),
        choices,
        usage,
    };
    writer.send_json_event(None, &chunk).await
}

#[expect(
    clippy::too_many_lines,
    reason = "one streaming loop over engine events; splitting would scatter its shared state"
)]
pub(crate) async fn run_chat_sse_stream(mut writer: SseWriter, job: ChatSseJob) {
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "helper of the streaming loop that borrows its separate pieces of state"
    )]
    async fn dispatch_parsed(
        events: &mut Vec<ParsedEvent>,
        writer: &mut SseWriter,
        completion_id: &str,
        created: u64,
        model: &str,
        stopper: &mut StopSequenceMatcher,
        reasoning_tokens: &mut usize,
        tool_call_index: &mut u32,
    ) -> (bool, bool) {
        for pe in events.drain(..) {
            match pe {
                ParsedEvent::ReasoningDelta(d) => {
                    *reasoning_tokens += 1;
                    if !write_chat_chunk(
                        writer,
                        completion_id,
                        created,
                        model,
                        vec![ChatCompletionChunkChoice {
                            index: 0,
                            delta: ChatCompletionDelta {
                                reasoning_content: Some(d),
                                ..Default::default()
                            },
                            logprobs: None,
                            finish_reason: None,
                        }],
                        None,
                    )
                    .await
                    {
                        return (false, false);
                    }
                }
                ParsedEvent::ReasoningDone => {}
                ParsedEvent::TextDelta(d) => {
                    let (safe, hit) = stopper.push(&d);
                    if !safe.is_empty()
                        && !write_chat_chunk(
                            writer,
                            completion_id,
                            created,
                            model,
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
                        .await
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
                        && !write_chat_chunk(
                            writer,
                            completion_id,
                            created,
                            model,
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
                        .await
                    {
                        return (false, false);
                    }
                    let idx = *tool_call_index;
                    *tool_call_index += 1;
                    if !write_chat_chunk(
                        writer,
                        completion_id,
                        created,
                        model,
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

    let ChatSseJob {
        completion_id,
        created,
        model,
        fallback_prompt_tokens,
        thinking_enabled,
        tools,
        include_usage,
        stop_sequences,
        tokenizer,
        rx,
    } = job;

    // Initial assistant role delta chunk (standard OpenAI Chat Completions SSE contract)
    if !write_chat_chunk(
        &mut writer,
        &completion_id,
        created,
        &model,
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
    )
    .await
    {
        return;
    }

    let mut dec = tokenizer.incremental_decoder();
    let mut parser = DeepSeekV41OutputParser::new(thinking_enabled).with_tool_catalog(tools);
    let mut stopper = StopSequenceMatcher::new(stop_sequences);
    let mut parsed_events = Vec::new();

    let mut prompt_tokens = fallback_prompt_tokens;
    let mut cached_tokens = 0usize;
    let mut completion_tokens = 0usize;
    let mut reasoning_tokens = 0usize;
    let mut tool_call_index = 0u32;
    let mut finish_reason: &'static str = "stop";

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
                    &mut writer,
                    &completion_id,
                    created,
                    &model,
                    &mut stopper,
                    &mut reasoning_tokens,
                    &mut tool_call_index,
                )
                .await;
                if !open {
                    drop(rx);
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
                    &mut writer,
                    &completion_id,
                    created,
                    &model,
                    &mut stopper,
                    &mut reasoning_tokens,
                    &mut tool_call_index,
                )
                .await;
                if !open {
                    return;
                }
                if !hit {
                    let rem = stopper.flush();
                    if !rem.is_empty()
                        && !write_chat_chunk(
                            &mut writer,
                            &completion_id,
                            created,
                            &model,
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
                        .await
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
                        "param": null,
                        "code": "server_error",
                    }
                })
                .to_string();
                let _ = writer.send_event(Some("error"), &err_payload).await;
                let _ = writer.send_event(None, "[DONE]").await;
                writer.finish().await;
                return;
            }
        }
    }

    if !write_chat_chunk(
        &mut writer,
        &completion_id,
        created,
        &model,
        vec![ChatCompletionChunkChoice {
            index: 0,
            delta: ChatCompletionDelta::default(),
            logprobs: None,
            finish_reason: Some(finish_reason),
        }],
        None,
    )
    .await
    {
        return;
    }

    if include_usage {
        let _ = write_chat_chunk(
            &mut writer,
            &completion_id,
            created,
            &model,
            Vec::new(),
            Some(ChatCompletionUsage {
                prompt_tokens,
                completion_tokens,
                total_tokens: prompt_tokens + completion_tokens,
                prompt_tokens_details: ChatPromptTokensDetails { cached_tokens },
                completion_tokens_details: ChatCompletionTokensDetails { reasoning_tokens },
            }),
        )
        .await;
    }

    let _ = writer.send_event(None, "[DONE]").await;
    writer.finish().await;
}

#[cfg(test)]
mod tests {
    use serde_json::Value;

    use super::collect_non_streaming_chat_completion;
    use crate::tests::{
        MAYA_PLAIN_TEXT_CALLS, MAYA_PLAIN_TEXT_PREFIX, MAYA_TASK_DIR, pi_read_bash_tools,
        scripted_reply,
    };

    #[test]
    fn chat_json_turns_a_plain_text_tool_call_into_tool_calls() {
        let tokenizer = ds_frontend::DeepSeekTokenizer::from_json_str(
            r#"{"version": "1.0", "model": {"type": "WordLevel", "vocab": {"<unk>": 0}, "unk_token": "<unk>"}}"#,
        )
        .unwrap();
        let resp = monoio::RuntimeBuilder::<monoio::FusionDriver>::new()
            .build()
            .unwrap()
            .block_on(collect_non_streaming_chat_completion(
                "chatcmpl-plain".into(),
                0,
                "current".into(),
                10,
                false,
                pi_read_bash_tools(),
                Vec::new(),
                tokenizer,
                scripted_reply(MAYA_PLAIN_TEXT_CALLS),
            ));
        let body: Value = serde_json::from_slice(&resp.body).unwrap();
        let choice = &body["choices"][0];
        assert_eq!(choice["finish_reason"], "tool_calls");
        assert_eq!(choice["message"]["content"], MAYA_PLAIN_TEXT_PREFIX);
        let names: Vec<&str> = choice["message"]["tool_calls"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c["function"]["name"].as_str().unwrap())
            .collect();
        assert_eq!(names, ["read", "bash"]);
        let read_args: Value = serde_json::from_str(
            choice["message"]["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(read_args["path"], format!("{MAYA_TASK_DIR}/TASK.md"));
    }
}
