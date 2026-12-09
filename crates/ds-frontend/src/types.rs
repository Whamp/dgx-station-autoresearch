//! `OpenAI` Responses API wire types (`/v1/responses`), adapted cleanly for DeepSeek-V4.1-Flash.

use std::collections::HashMap;
use std::fmt;

use serde::de::{self, Deserializer, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// `POST /v1/responses` request body.
#[derive(Debug, Clone, Deserialize)]
pub struct ResponsesRequest {
    /// Requested model id.
    #[serde(default)]
    pub model: Option<String>,
    /// Prompt: plain text or a list of input items.
    pub input: ResponsesInput,
    /// System instructions written at the start of the prompt.
    #[serde(default)]
    pub instructions: Option<String>,
    /// Tools the model may call.
    #[serde(default)]
    pub tools: Vec<ResponseTool>,
    /// Tool choice; `"none"` hides the tools from the prompt.
    #[serde(default)]
    pub tool_choice: Option<Value>,
    /// Accepted for API compatibility; defaults to `true` and is not read by the server.
    #[serde(default = "default_true")]
    pub parallel_tool_calls: bool,
    /// Maximum number of generated tokens.
    #[serde(default)]
    pub max_output_tokens: Option<usize>,
    /// Reasoning settings, including the reasoning effort.
    #[serde(default)]
    pub reasoning: Option<ResponsesReasoning>,
    /// Reasoning token budget for this turn (vLLM's field name): a count of `0` or more caps
    /// the reasoning, `-1` lifts the server's `--thinking-budget`, and absent uses it.
    #[serde(default)]
    pub thinking_token_budget: Option<i64>,
    /// Stream the response as server-sent events.
    #[serde(default)]
    pub stream: Option<bool>,
    /// Sampling temperature.
    #[serde(default)]
    pub temperature: Option<f32>,
    /// Nucleus sampling probability mass.
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Seed for the sampling random number generator.
    #[serde(default)]
    pub seed: Option<u64>,
    /// Stop sequences.
    #[serde(default)]
    pub stop: Option<StopSequences>,
    /// Accepted for API compatibility; not used by the server.
    #[serde(default)]
    pub metadata: Option<HashMap<String, String>>,
    /// Accepted for API compatibility; not used by the server.
    #[serde(default)]
    pub user: Option<String>,
    /// Accepted for API compatibility; not used by the server.
    #[serde(default)]
    pub store: Option<bool>,
    /// Keep generating after the end-of-sentence token, up to the output limit.
    #[serde(default)]
    pub ignore_eos: Option<bool>,
}

fn default_true() -> bool {
    true
}

impl ResponsesRequest {
    /// Tools the model may call: none when `tool_choice` is `"none"`, which also hides them
    /// from the prompt.
    pub fn callable_tools(&self) -> &[ResponseTool] {
        if self.tool_choice.as_ref().and_then(Value::as_str) == Some("none") {
            &[]
        } else {
            &self.tools
        }
    }

    /// The first input message whose role the prompt formatter does not support, as
    /// `(input index, role)`. Supported roles are `system`, `developer`, `user` and
    /// `assistant`; tool results arrive as `function_call_output` items instead.
    pub fn unsupported_input_role(&self) -> Option<(usize, &str)> {
        let ResponsesInput::Items(items) = &self.input else {
            return None;
        };
        items.iter().enumerate().find_map(|(index, item)| match item {
            ResponseInputItem::Message { role, .. }
                if !matches!(role.as_str(), "system" | "developer" | "user" | "assistant") =>
            {
                Some((index, role.as_str()))
            }
            _ => None,
        })
    }

    /// Collect all `input_image` / `image_url` strings in reading order across all message items.
    pub fn collect_image_urls(&self) -> Vec<String> {
        let mut urls = Vec::new();
        if let ResponsesInput::Items(items) = &self.input {
            for item in items {
                if let ResponseInputItem::Message { content, .. } = item
                    && let ResponseMessageContent::Parts(parts) = content {
                        for p in parts {
                            if let Some(u) = p.image_url_str() {
                                urls.push(u.to_owned());
                            }
                        }
                    }
            }
        }
        urls
    }
}

/// Responses API `input`: a plain string or a list of items.
#[derive(Debug, Clone)]
#[expect(
    clippy::exhaustive_enums,
    reason = "closed OpenAI wire format (string or item list); matched exhaustively in ds-cli"
)]
pub enum ResponsesInput {
    /// A single user message.
    Text(String),
    /// A list of conversation items.
    Items(Vec<ResponseInputItem>),
}

impl<'de> Deserialize<'de> for ResponsesInput {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct InputVisitor;
        impl<'de> Visitor<'de> for InputVisitor {
            type Value = ResponsesInput;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a string or a list of Responses input items")
            }
            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(ResponsesInput::Text(v.to_owned()))
            }
            fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(ResponsesInput::Text(v))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut items = Vec::with_capacity(seq.size_hint().unwrap_or(0));
                while let Some(item) = seq.next_element()? {
                    items.push(item);
                }
                Ok(ResponsesInput::Items(items))
            }
        }
        deserializer.deserialize_any(InputVisitor)
    }
}

/// One item of the Responses API `input` list.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
#[expect(
    clippy::exhaustive_enums,
    reason = "closed set of supported Responses input items; matched exhaustively in ds-cli and template.rs"
)]
pub enum ResponseInputItem {
    /// A tool call made by the assistant.
    FunctionCall {
        /// The `"function_call"` type tag.
        #[serde(rename = "type")]
        kind: FunctionCallTag,
        /// Id that links the call to its output.
        #[serde(default)]
        call_id: String,
        /// Name of the called tool.
        name: String,
        /// Call arguments as a JSON string.
        arguments: String,
    },
    /// The result of a tool call.
    FunctionCallOutput {
        /// The `"function_call_output"` type tag.
        #[serde(rename = "type")]
        kind: FunctionCallOutputTag,
        /// Id of the call this output answers.
        call_id: String,
        /// Tool output.
        output: ResponseToolOutput,
    },
    /// Assistant reasoning from an earlier turn.
    Reasoning {
        /// The `"reasoning"` type tag.
        #[serde(rename = "type")]
        kind: ReasoningTag,
        /// Full reasoning text parts.
        #[serde(default)]
        content: Vec<ReasoningTextPart>,
        /// Reasoning summary parts, used when `content` is empty.
        #[serde(default)]
        summary: Vec<ReasoningTextPart>,
    },
    /// A chat message.
    Message {
        /// Message role: `system`, `developer`, `user` or `assistant`.
        role: String,
        /// Message content.
        content: ResponseMessageContent,
    },
}

/// Serde tag that matches `"type": "function_call"`.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "snake_case")]
#[expect(
    clippy::exhaustive_enums,
    reason = "single-variant serde tag for one literal `type` value"
)]
pub enum FunctionCallTag {
    /// The only value.
    FunctionCall,
}

/// Serde tag that matches `"type": "function_call_output"`.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "snake_case")]
#[expect(
    clippy::exhaustive_enums,
    reason = "single-variant serde tag for one literal `type` value"
)]
pub enum FunctionCallOutputTag {
    /// The only value.
    FunctionCallOutput,
}

/// Serde tag that matches `"type": "reasoning"`.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "snake_case")]
#[expect(
    clippy::exhaustive_enums,
    reason = "single-variant serde tag for one literal `type` value"
)]
pub enum ReasoningTag {
    /// The only value.
    Reasoning,
}

/// Message content: a plain string or a list of typed parts.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
#[expect(
    clippy::exhaustive_enums,
    reason = "closed OpenAI wire format (string or part list); matched exhaustively in ds-cli"
)]
pub enum ResponseMessageContent {
    /// Plain text.
    Text(String),
    /// Text and image parts.
    Parts(Vec<ResponseContentPart>),
}

/// One part of a message or tool output (text or image).
#[derive(Debug, Clone, Deserialize)]
pub struct ResponseContentPart {
    /// Part type, such as `input_text` or `input_image`.
    #[serde(rename = "type")]
    pub kind: String,
    /// Text of a text part.
    #[serde(default)]
    pub text: Option<String>,
    /// Image URL of an image part: a string or an object with a `url` field.
    #[serde(default)]
    pub image_url: Option<serde_json::Value>,
}

impl ResponseContentPart {
    /// Text of this part, if any.
    pub fn text(&self) -> Option<&str> {
        self.text.as_deref()
    }

    /// Image URL of this part, from either a string or a `{"url": ...}` object.
    pub fn image_url_str(&self) -> Option<&str> {
        let v = self.image_url.as_ref()?;
        if let Some(s) = v.as_str() {
            return Some(s);
        }
        v.get("url").and_then(|u| u.as_str())
    }
}

/// Tool call output: a plain string or a list of parts.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
#[expect(
    clippy::exhaustive_enums,
    reason = "closed OpenAI wire format (string or part list), like ResponseMessageContent"
)]
pub enum ResponseToolOutput {
    /// Plain text output.
    Text(String),
    /// Output parts; only their text is used.
    Parts(Vec<ResponseContentPart>),
}

/// One reasoning text or summary part.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReasoningTextPart {
    /// Part type; defaults to `reasoning_text`.
    #[serde(rename = "type", default = "default_reasoning_text_type")]
    pub kind: String,
    /// The text.
    pub text: String,
}

fn default_reasoning_text_type() -> String {
    "reasoning_text".to_string()
}

fn deserialize_opt_string_or_int<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: Deserializer<'de>,
{
    struct OptStringOrIntVisitor;
    impl<'de> Visitor<'de> for OptStringOrIntVisitor {
        type Value = Option<String>;
        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a string, integer, or null")
        }
        fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }
        fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }
        fn visit_some<D2: Deserializer<'de>>(self, d: D2) -> Result<Self::Value, D2::Error> {
            d.deserialize_any(OptStringOrIntVisitor)
        }
        fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
            Ok(Some(v.to_owned()))
        }
        fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
            Ok(Some(v))
        }
        fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
            Ok(Some(v.to_string()))
        }
        fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
            Ok(Some(v.to_string()))
        }
    }
    deserializer.deserialize_option(OptStringOrIntVisitor)
}

/// Responses API reasoning settings.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ResponsesReasoning {
    /// Reasoning effort: a level name (such as `"high"` or `"none"`) or an integer `1..=100`.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_opt_string_or_int"
    )]
    pub effort: Option<String>,
    /// Reasoning summary mode, echoed back in the response.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
}

/// A tool definition in either the Responses or the legacy Chat Completions shape.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResponseTool {
    /// Tool type, normally `"function"`.
    #[serde(rename = "type")]
    pub kind: String,
    /// Tool name (Responses shape).
    #[serde(default)]
    pub name: Option<String>,
    /// Tool description (Responses shape).
    #[serde(default)]
    pub description: Option<String>,
    /// JSON schema of the tool parameters (Responses shape).
    #[serde(default)]
    pub parameters: Option<Value>,
    /// Nested function definition (legacy Chat Completions shape).
    #[serde(default)]
    pub function: Option<LegacyFunctionDef>,
}

/// Function definition nested under `function` in the legacy Chat Completions tool shape.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LegacyFunctionDef {
    /// Function name.
    pub name: String,
    /// Function description.
    #[serde(default)]
    pub description: Option<String>,
    /// JSON schema of the function parameters.
    #[serde(default)]
    pub parameters: Option<Value>,
}

impl ResponseTool {
    /// Tool name from either shape.
    pub fn resolved_name(&self) -> Option<&str> {
        self.name
            .as_deref()
            .or_else(|| self.function.as_ref().map(|f| f.name.as_str()))
    }

    /// Tool description from either shape.
    pub fn resolved_description(&self) -> Option<&str> {
        self.description
            .as_deref()
            .or_else(|| self.function.as_ref().and_then(|f| f.description.as_deref()))
    }

    /// Tool parameter schema from either shape.
    pub fn resolved_parameters(&self) -> Option<&Value> {
        self.parameters
            .as_ref()
            .or_else(|| self.function.as_ref().and_then(|f| f.parameters.as_ref()))
    }
}

// -----------------------------------------------------------------------------
// Responses API Output & Streaming Types
// -----------------------------------------------------------------------------

/// `POST /v1/responses` response body.
#[derive(Debug, Clone, Serialize)]
pub struct ResponsesResponse {
    /// Response id.
    pub id: String,
    /// Object type, `"response"`.
    pub object: &'static str,
    /// Creation time in Unix seconds.
    pub created_at: u64,
    /// Response status, such as `completed`.
    pub status: &'static str,
    /// Model id.
    pub model: String,
    /// Output items: reasoning, message and function calls.
    pub output: Vec<ResponseOutputItem>,
    /// Concatenated visible output text.
    pub output_text: String,
    /// Token usage.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<ResponseUsage>,
    /// Reasoning settings echoed from the request.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<ResponsesReasoning>,
    /// Why the response is incomplete, when it is.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub incomplete_details: Option<IncompleteDetails>,
    /// Error details, when generation failed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<Value>,
}

/// Why a response stopped early.
#[derive(Debug, Clone, Serialize)]
pub struct IncompleteDetails {
    /// Reason, such as `max_output_tokens`.
    pub reason: &'static str,
}

/// Responses API token usage.
#[derive(Debug, Clone, Serialize)]
pub struct ResponseUsage {
    /// Prompt tokens.
    pub input_tokens: usize,
    /// Prompt token breakdown.
    pub input_tokens_details: InputTokensDetails,
    /// Generated tokens.
    pub output_tokens: usize,
    /// Generated token breakdown.
    pub output_tokens_details: OutputTokensDetails,
    /// Prompt plus generated tokens.
    pub total_tokens: usize,
}

/// Prompt token breakdown.
#[derive(Debug, Clone, Serialize)]
pub struct InputTokensDetails {
    /// Prompt tokens served from the prefix cache.
    pub cached_tokens: usize,
}

/// Generated token breakdown.
#[derive(Debug, Clone, Serialize)]
pub struct OutputTokensDetails {
    /// Generated tokens spent on reasoning.
    pub reasoning_tokens: usize,
}

/// One output item of a Responses API response.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[expect(
    clippy::exhaustive_enums,
    reason = "closed set of output item kinds this server emits; built and matched in ds-server"
)]
pub enum ResponseOutputItem {
    /// Reasoning output.
    Reasoning {
        /// Item id.
        id: String,
        /// Item status, such as `completed`.
        status: &'static str,
        /// Reasoning text parts.
        content: Vec<ReasoningTextPart>,
        /// Reasoning summary parts.
        summary: Vec<ReasoningTextPart>,
    },
    /// Visible assistant message.
    Message {
        /// Item id.
        id: String,
        /// Item status, such as `completed`.
        status: &'static str,
        /// Message role, `"assistant"`.
        role: &'static str,
        /// Message text parts.
        content: Vec<OutputTextPart>,
    },
    /// Tool call.
    FunctionCall {
        /// Item id.
        id: String,
        /// Item status, such as `completed`.
        status: &'static str,
        /// Call id the client echoes back with the output.
        call_id: String,
        /// Name of the called tool.
        name: String,
        /// Call arguments as a JSON string.
        arguments: String,
    },
}

/// One `output_text` part of an output message.
#[derive(Debug, Clone, Serialize)]
pub struct OutputTextPart {
    /// Part type, `"output_text"`.
    #[serde(rename = "type")]
    pub kind: &'static str,
    /// The text.
    pub text: String,
    /// Annotations; always empty here.
    pub annotations: Vec<Value>,
}

impl OutputTextPart {
    /// Create an `output_text` part with no annotations.
    pub fn new(text: String) -> Self {
        Self {
            kind: "output_text",
            text,
            annotations: Vec::new(),
        }
    }
}

/// Accepts either a single stop string (`"END"`) or an array of stop strings (`["END", "\n\n"]`),
/// matching both `OpenAI` `/v1/responses` and `/v1/chat/completions`.
#[derive(Debug, Clone)]
#[expect(
    clippy::exhaustive_enums,
    reason = "closed OpenAI wire format (one string or a list); matched in ds-server"
)]
pub enum StopSequences {
    /// One stop string.
    Single(String),
    /// Several stop strings.
    Many(Vec<String>),
}

impl StopSequences {
    /// The stop strings with empty strings removed.
    pub fn into_non_empty(self) -> Vec<String> {
        match self {
            Self::Single(s) => {
                if s.is_empty() {
                    Vec::new()
                } else {
                    vec![s]
                }
            }
            Self::Many(v) => v.into_iter().filter(|s| !s.is_empty()).collect(),
        }
    }

    /// Like [`Self::into_non_empty`], without consuming `self`.
    pub fn as_non_empty_vec(&self) -> Vec<String> {
        self.clone().into_non_empty()
    }
}

impl<'de> Deserialize<'de> for StopSequences {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct StopVisitor;
        impl<'de> Visitor<'de> for StopVisitor {
            type Value = StopSequences;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a stop string or a list of stop strings")
            }
            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(StopSequences::Single(v.to_owned()))
            }
            fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(StopSequences::Single(v))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut items = Vec::with_capacity(seq.size_hint().unwrap_or(0));
                while let Some(item) = seq.next_element()? {
                    items.push(item);
                }
                Ok(StopSequences::Many(items))
            }
        }
        deserializer.deserialize_any(StopVisitor)
    }
}

/// Sequenced SSE event payload for `POST /v1/responses` (`stream: true`).
#[derive(Debug, Clone, Serialize)]
pub struct SequencedSseEvent<T: Serialize> {
    /// SSE event type, such as `response.output_text.delta`.
    #[serde(rename = "type")]
    pub event_type: &'static str,
    /// Position of this event in the stream.
    pub sequence_number: u64,
    /// Event fields, flattened into the event object.
    #[serde(flatten)]
    pub body: T,
}

// -----------------------------------------------------------------------------
// OpenAI Chat Completions API Types (`/v1/chat/completions`)
// -----------------------------------------------------------------------------

/// `POST /v1/chat/completions` request body.
#[derive(Debug, Clone, Deserialize)]
pub struct ChatCompletionRequest {
    /// Requested model id.
    #[serde(default)]
    pub model: Option<String>,
    /// Conversation messages.
    pub messages: Vec<ChatMessage>,
    /// Tools the model may call.
    #[serde(default)]
    pub tools: Vec<ResponseTool>,
    /// Tool choice; `"none"` hides the tools from the prompt.
    #[serde(default)]
    pub tool_choice: Option<Value>,
    /// Accepted for API compatibility; defaults to `true` and is not read by the server.
    #[serde(default = "default_true")]
    pub parallel_tool_calls: bool,
    /// Maximum number of generated tokens (preferred over `max_tokens`).
    #[serde(default)]
    pub max_completion_tokens: Option<usize>,
    /// Legacy maximum number of generated tokens.
    #[serde(default)]
    pub max_tokens: Option<usize>,
    /// Sampling temperature.
    #[serde(default)]
    pub temperature: Option<f32>,
    /// Nucleus sampling probability mass.
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Number of choices; only `1` is supported.
    #[serde(default)]
    pub n: Option<usize>,
    /// Stream the response as server-sent events.
    #[serde(default)]
    pub stream: Option<bool>,
    /// Streaming options.
    #[serde(default)]
    pub stream_options: Option<ChatStreamOptions>,
    /// Stop sequences.
    #[serde(default)]
    pub stop: Option<StopSequences>,
    /// Seed for the sampling random number generator.
    #[serde(default)]
    pub seed: Option<u64>,
    /// Accepted for API compatibility; not used by the server.
    #[serde(default)]
    pub user: Option<String>,
    /// Reasoning effort, used when `reasoning` is absent.
    #[serde(default, deserialize_with = "deserialize_opt_string_or_int")]
    pub reasoning_effort: Option<String>,
    /// Reasoning settings.
    #[serde(default)]
    pub reasoning: Option<ResponsesReasoning>,
    /// Reasoning token budget for this turn; see [`ResponsesRequest::thinking_token_budget`].
    #[serde(default)]
    pub thinking_token_budget: Option<i64>,
    /// Template options; `thinking` or `enable_thinking` set to `false` turns reasoning off.
    #[serde(default)]
    pub chat_template_kwargs: Option<Value>,
    /// Keep generating after the end-of-sentence token, up to the output limit.
    #[serde(default)]
    pub ignore_eos: Option<bool>,
}

/// Chat Completions streaming options.
#[derive(Debug, Clone, Deserialize, Default)]
pub struct ChatStreamOptions {
    /// Send a final chunk with token usage.
    #[serde(default)]
    pub include_usage: Option<bool>,
}

/// One Chat Completions message.
#[derive(Debug, Clone, Deserialize)]
pub struct ChatMessage {
    /// Role: `system`, `developer`, `user`, `assistant`, `tool` or `function`.
    pub role: String,
    /// Message content.
    #[serde(default)]
    pub content: Option<ResponseMessageContent>,
    /// Reasoning text of an assistant message.
    #[serde(default)]
    pub reasoning_content: Option<String>,
    /// Tool calls made by an assistant message.
    #[serde(default)]
    pub tool_calls: Option<Vec<ChatToolCall>>,
    /// Id of the call that a `tool` message answers.
    #[serde(default)]
    pub tool_call_id: Option<String>,
    /// Function name of a legacy `function` message, used when `tool_call_id` is missing.
    #[serde(default)]
    pub name: Option<String>,
}

/// One Chat Completions tool call.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatToolCall {
    /// Call id.
    pub id: String,
    /// Call type; defaults to `"function"`.
    #[serde(rename = "type", default = "default_function_tool_type")]
    pub kind: String,
    /// Called function and arguments.
    pub function: ChatToolCallFunction,
}

impl ChatMessage {
    /// Append the Responses input items for this message to `items`.
    ///
    /// An assistant message becomes reasoning, message and function-call items; a `tool` or
    /// `function` message becomes a function-call output.
    fn push_response_items(
        &self,
        items: &mut Vec<ResponseInputItem>,
    ) -> Result<(), (String, &'static str)> {
        match self.role.as_str() {
            "system" | "developer" | "user" => {
                items.push(ResponseInputItem::Message {
                    role: self.role.clone(),
                    content: self
                        .content
                        .clone()
                        .unwrap_or_else(|| ResponseMessageContent::Text(String::new())),
                });
            }
            "assistant" => {
                if let Some(rc) = self.reasoning_content.as_ref().filter(|s| !s.is_empty()) {
                    items.push(ResponseInputItem::Reasoning {
                        kind: ReasoningTag::Reasoning,
                        content: vec![ReasoningTextPart {
                            kind: "reasoning_text".into(),
                            text: rc.clone(),
                        }],
                        summary: Vec::new(),
                    });
                }
                if let Some(content) = self.content.clone() {
                    items.push(ResponseInputItem::Message {
                        role: "assistant".into(),
                        content,
                    });
                }
                if let Some(calls) = &self.tool_calls {
                    for call in calls {
                        items.push(ResponseInputItem::FunctionCall {
                            kind: FunctionCallTag::FunctionCall,
                            call_id: call.id.clone(),
                            name: call.function.name.clone(),
                            arguments: call.function.arguments.clone(),
                        });
                    }
                }
            }
            "tool" | "function" => {
                let output = match self.content.clone() {
                    Some(ResponseMessageContent::Text(s)) => ResponseToolOutput::Text(s),
                    Some(ResponseMessageContent::Parts(parts)) => {
                        ResponseToolOutput::Parts(parts)
                    }
                    None => ResponseToolOutput::Text(String::new()),
                };
                items.push(ResponseInputItem::FunctionCallOutput {
                    kind: FunctionCallOutputTag::FunctionCallOutput,
                    call_id: self
                        .tool_call_id
                        .clone()
                        .or_else(|| self.name.clone())
                        .unwrap_or_default(),
                    output,
                });
            }
            other => {
                return Err((
                    format!("unsupported message role '{other}'"),
                    "messages",
                ));
            }
        }
        Ok(())
    }
}

fn default_function_tool_type() -> String {
    "function".to_string()
}

/// Function name and arguments of a Chat Completions tool call.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatToolCallFunction {
    /// Function name.
    pub name: String,
    /// Arguments as a JSON string.
    pub arguments: String,
}

impl ChatCompletionRequest {
    /// Convert a `/v1/chat/completions` request into a [`ResponsesRequest`] so both APIs
    /// share the exact same zero-churn arena DeepSeek-V4.1 prompt formatter.
    ///
    /// # Errors
    /// Returns `(message, param)` when `messages` is empty, `n` is not `1`, or a message has
    /// an unsupported role.
    pub fn to_responses_request(&self) -> Result<ResponsesRequest, (String, &'static str)> {
        if self.messages.is_empty() {
            return Err((
                "messages must be a non-empty array".to_string(),
                "messages",
            ));
        }
        if let Some(n) = self.n
            && n != 1
        {
            return Err((
                format!("n must be 1 (got {n})"),
                "n",
            ));
        }

        let mut items = Vec::with_capacity(self.messages.len());
        for msg in &self.messages {
            msg.push_response_items(&mut items)?;
        }

        let mut reasoning = self.reasoning.clone();
        if reasoning.is_none()
            && let Some(eff) = self.reasoning_effort.clone()
        {
            reasoning = Some(ResponsesReasoning {
                effort: Some(eff),
                summary: None,
            });
        }
        if let Some(kwargs) = &self.chat_template_kwargs {
            let explicit_off = kwargs
                .get("thinking")
                .and_then(serde_json::Value::as_bool)
                .or_else(|| kwargs.get("enable_thinking").and_then(serde_json::Value::as_bool));
            if explicit_off == Some(false) {
                reasoning = Some(ResponsesReasoning {
                    effort: Some("none".into()),
                    summary: None,
                });
            }
        }

        Ok(ResponsesRequest {
            model: self.model.clone(),
            input: ResponsesInput::Items(items),
            instructions: None,
            tools: self.tools.clone(),
            tool_choice: self.tool_choice.clone(),
            parallel_tool_calls: self.parallel_tool_calls,
            max_output_tokens: self.max_completion_tokens.or(self.max_tokens),
            reasoning,
            thinking_token_budget: self.thinking_token_budget,
            stream: self.stream,
            temperature: self.temperature,
            top_p: self.top_p,
            seed: self.seed,
            stop: self.stop.clone(),
            metadata: None,
            user: self.user.clone(),
            store: None,
            ignore_eos: self.ignore_eos,
        })
    }
}

/// Non-streaming `POST /v1/chat/completions` response body.
#[derive(Debug, Clone, Serialize)]
pub struct ChatCompletionResponse {
    /// Completion id.
    pub id: String,
    /// Object type, `"chat.completion"`.
    pub object: &'static str,
    /// Creation time in Unix seconds.
    pub created: u64,
    /// Model id.
    pub model: String,
    /// Choices; always exactly one.
    pub choices: Vec<ChatCompletionChoice>,
    /// Token usage.
    pub usage: ChatCompletionUsage,
}

/// One Chat Completions choice.
#[derive(Debug, Clone, Serialize)]
pub struct ChatCompletionChoice {
    /// Choice index.
    pub index: u32,
    /// Assistant message.
    pub message: ChatAssistantMessage,
    /// Log probabilities; not produced.
    pub logprobs: Option<Value>,
    /// Finish reason, such as `stop` or `length`.
    pub finish_reason: &'static str,
}

/// Assistant message of a Chat Completions choice.
#[derive(Debug, Clone, Serialize)]
pub struct ChatAssistantMessage {
    /// Role, `"assistant"`.
    pub role: &'static str,
    /// Visible text.
    pub content: Option<String>,
    /// Reasoning text.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// Tool calls.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ChatToolCall>>,
}

/// Chat Completions token usage.
#[derive(Debug, Clone, Serialize)]
pub struct ChatCompletionUsage {
    /// Prompt tokens.
    pub prompt_tokens: usize,
    /// Generated tokens.
    pub completion_tokens: usize,
    /// Prompt plus generated tokens.
    pub total_tokens: usize,
    /// Prompt token breakdown.
    pub prompt_tokens_details: ChatPromptTokensDetails,
    /// Generated token breakdown.
    pub completion_tokens_details: ChatCompletionTokensDetails,
}

/// Chat Completions prompt token breakdown.
#[derive(Debug, Clone, Serialize)]
pub struct ChatPromptTokensDetails {
    /// Prompt tokens served from the prefix cache.
    pub cached_tokens: usize,
}

/// Chat Completions generated token breakdown.
#[derive(Debug, Clone, Serialize)]
pub struct ChatCompletionTokensDetails {
    /// Generated tokens spent on reasoning.
    pub reasoning_tokens: usize,
}

/// One streamed `chat.completion.chunk`.
#[derive(Debug, Clone, Serialize)]
pub struct ChatCompletionChunk {
    /// Completion id.
    pub id: String,
    /// Object type, `"chat.completion.chunk"`.
    pub object: &'static str,
    /// Creation time in Unix seconds.
    pub created: u64,
    /// Model id.
    pub model: String,
    /// Choice deltas.
    pub choices: Vec<ChatCompletionChunkChoice>,
    /// Token usage, sent only in the final chunk when requested.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<ChatCompletionUsage>,
}

/// One streamed choice delta.
#[derive(Debug, Clone, Serialize)]
pub struct ChatCompletionChunkChoice {
    /// Choice index.
    pub index: u32,
    /// Incremental message fields.
    pub delta: ChatCompletionDelta,
    /// Log probabilities; not produced.
    pub logprobs: Option<Value>,
    /// Finish reason, set in the last chunk of the choice.
    pub finish_reason: Option<&'static str>,
}

/// Incremental fields of a streamed assistant message.
#[derive(Debug, Clone, Serialize, Default)]
pub struct ChatCompletionDelta {
    /// Role, sent in the first chunk.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<&'static str>,
    /// Visible text delta.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    /// Reasoning text delta.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// Tool call deltas.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ChatToolCallDelta>>,
}

/// One streamed tool call delta.
#[derive(Debug, Clone, Serialize)]
pub struct ChatToolCallDelta {
    /// Index of the tool call within the message.
    pub index: u32,
    /// Call id, sent in the first delta of the call.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// Call type, sent in the first delta of the call.
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    pub kind: Option<&'static str>,
    /// Function name and argument delta.
    pub function: ChatToolCallFunctionDelta,
}

/// Function fields of a streamed tool call delta.
#[derive(Debug, Clone, Serialize)]
pub struct ChatToolCallFunctionDelta {
    /// Function name, sent in the first delta of the call.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Arguments delta.
    pub arguments: String,
}
