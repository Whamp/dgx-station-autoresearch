//! `OpenAI` Responses API wire types (`/v1/responses`), adapted cleanly for DeepSeek-V4.1-Flash.

use std::collections::HashMap;
use std::fmt;

use serde::de::{self, Deserializer, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Deserialize)]
pub struct ResponsesRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub input: ResponsesInput,
    #[serde(default)]
    pub instructions: Option<String>,
    #[serde(default)]
    pub tools: Vec<ResponseTool>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default = "default_true")]
    pub parallel_tool_calls: bool,
    #[serde(default)]
    pub max_output_tokens: Option<usize>,
    #[serde(default)]
    pub reasoning: Option<ResponsesReasoning>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub stop: Option<StopSequences>,
    #[serde(default)]
    pub metadata: Option<HashMap<String, String>>,
    #[serde(default)]
    pub user: Option<String>,
    #[serde(default)]
    pub store: Option<bool>,
    #[serde(default)]
    pub ignore_eos: Option<bool>,
}

fn default_true() -> bool {
    true
}

impl ResponsesRequest {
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

#[derive(Debug, Clone)]
pub enum ResponsesInput {
    Text(String),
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

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum ResponseInputItem {
    FunctionCall {
        #[serde(rename = "type")]
        kind: FunctionCallTag,
        #[serde(default)]
        call_id: String,
        name: String,
        arguments: String,
    },
    FunctionCallOutput {
        #[serde(rename = "type")]
        kind: FunctionCallOutputTag,
        call_id: String,
        output: ResponseToolOutput,
    },
    Reasoning {
        #[serde(rename = "type")]
        kind: ReasoningTag,
        #[serde(default)]
        content: Vec<ReasoningTextPart>,
        #[serde(default)]
        summary: Vec<ReasoningTextPart>,
    },
    Message {
        role: String,
        content: ResponseMessageContent,
    },
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FunctionCallTag {
    FunctionCall,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FunctionCallOutputTag {
    FunctionCallOutput,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningTag {
    Reasoning,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum ResponseMessageContent {
    Text(String),
    Parts(Vec<ResponseContentPart>),
}

impl ResponseMessageContent {
    pub fn write_text(&self, out: &mut impl fmt::Write) -> fmt::Result {
        match self {
            Self::Text(s) => out.write_str(s),
            Self::Parts(parts) => {
                let mut wrote = false;
                for p in parts {
                    if p.image_url_str().is_some() {
                        out.write_str("<｜deepseek_image｜>")?;
                        wrote = true;
                    } else if let Some(t) = p.text() {
                        if wrote {
                            out.write_str("\n")?;
                        }
                        out.write_str(t)?;
                        wrote = true;
                    }
                }
                Ok(())
            }
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ResponseContentPart {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub image_url: Option<serde_json::Value>,
}

impl ResponseContentPart {
    pub fn text(&self) -> Option<&str> {
        self.text.as_deref()
    }

    pub fn image_url_str(&self) -> Option<&str> {
        let v = self.image_url.as_ref()?;
        if let Some(s) = v.as_str() {
            return Some(s);
        }
        v.get("url").and_then(|u| u.as_str())
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum ResponseToolOutput {
    Text(String),
    Parts(Vec<ResponseContentPart>),
}

impl ResponseToolOutput {
    pub fn write_text(&self, out: &mut impl fmt::Write) -> fmt::Result {
        match self {
            Self::Text(s) => out.write_str(s),
            Self::Parts(parts) => {
                for (i, p) in parts.iter().enumerate() {
                    if i > 0 {
                        out.write_str("\n")?;
                    }
                    if let Some(t) = p.text() {
                        out.write_str(t)?;
                    }
                }
                Ok(())
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReasoningTextPart {
    #[serde(rename = "type", default = "default_reasoning_text_type")]
    pub kind: String,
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

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ResponsesReasoning {
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_opt_string_or_int"
    )]
    pub effort: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResponseTool {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub parameters: Option<Value>,
    #[serde(default)]
    pub function: Option<LegacyFunctionDef>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LegacyFunctionDef {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub parameters: Option<Value>,
}

impl ResponseTool {
    pub fn resolved_name(&self) -> Option<&str> {
        self.name
            .as_deref()
            .or_else(|| self.function.as_ref().map(|f| f.name.as_str()))
    }

    pub fn resolved_description(&self) -> Option<&str> {
        self.description
            .as_deref()
            .or_else(|| self.function.as_ref().and_then(|f| f.description.as_deref()))
    }

    pub fn resolved_parameters(&self) -> Option<&Value> {
        self.parameters
            .as_ref()
            .or_else(|| self.function.as_ref().and_then(|f| f.parameters.as_ref()))
    }
}

// -----------------------------------------------------------------------------
// Responses API Output & Streaming Types
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
pub struct ResponsesResponse {
    pub id: String,
    pub object: &'static str,
    pub created_at: u64,
    pub status: &'static str,
    pub model: String,
    pub output: Vec<ResponseOutputItem>,
    pub output_text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<ResponseUsage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<ResponsesReasoning>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub incomplete_details: Option<IncompleteDetails>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<Value>,
}

#[derive(Debug, Clone, Serialize)]
pub struct IncompleteDetails {
    pub reason: &'static str,
}

#[derive(Debug, Clone, Serialize)]
pub struct ResponseUsage {
    pub input_tokens: usize,
    pub input_tokens_details: InputTokensDetails,
    pub output_tokens: usize,
    pub output_tokens_details: OutputTokensDetails,
    pub total_tokens: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct InputTokensDetails {
    pub cached_tokens: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct OutputTokensDetails {
    pub reasoning_tokens: usize,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseOutputItem {
    Reasoning {
        id: String,
        status: &'static str,
        content: Vec<ReasoningTextPart>,
        summary: Vec<ReasoningTextPart>,
    },
    Message {
        id: String,
        status: &'static str,
        role: &'static str,
        content: Vec<OutputTextPart>,
    },
    FunctionCall {
        id: String,
        status: &'static str,
        call_id: String,
        name: String,
        arguments: String,
    },
}

#[derive(Debug, Clone, Serialize)]
pub struct OutputTextPart {
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub text: String,
    pub annotations: Vec<Value>,
}

impl OutputTextPart {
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
pub enum StopSequences {
    Single(String),
    Many(Vec<String>),
}

impl StopSequences {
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
    #[serde(rename = "type")]
    pub event_type: &'static str,
    pub sequence_number: u64,
    #[serde(flatten)]
    pub body: T,
}

// -----------------------------------------------------------------------------
// OpenAI Chat Completions API Types (`/v1/chat/completions`)
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
pub struct ChatCompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub tools: Vec<ResponseTool>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default = "default_true")]
    pub parallel_tool_calls: bool,
    #[serde(default)]
    pub max_completion_tokens: Option<usize>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub n: Option<usize>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub stream_options: Option<ChatStreamOptions>,
    #[serde(default)]
    pub stop: Option<StopSequences>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub user: Option<String>,
    #[serde(default, deserialize_with = "deserialize_opt_string_or_int")]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub reasoning: Option<ResponsesReasoning>,
    #[serde(default)]
    pub chat_template_kwargs: Option<Value>,
    #[serde(default)]
    pub ignore_eos: Option<bool>,
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct ChatStreamOptions {
    #[serde(default)]
    pub include_usage: Option<bool>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<ResponseMessageContent>,
    #[serde(default)]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Vec<ChatToolCall>>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatToolCall {
    pub id: String,
    #[serde(rename = "type", default = "default_function_tool_type")]
    pub kind: String,
    pub function: ChatToolCallFunction,
}

fn default_function_tool_type() -> String {
    "function".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatToolCallFunction {
    pub name: String,
    pub arguments: String,
}

impl ChatCompletionRequest {
    /// Convert a `/v1/chat/completions` request into a [`ResponsesRequest`] so both APIs
    /// share the exact same zero-churn arena DeepSeek-V4.1 prompt formatter.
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
            match msg.role.as_str() {
                "system" | "developer" | "user" => {
                    items.push(ResponseInputItem::Message {
                        role: msg.role.clone(),
                        content: msg
                            .content
                            .clone()
                            .unwrap_or_else(|| ResponseMessageContent::Text(String::new())),
                    });
                }
                "assistant" => {
                    if let Some(rc) = msg.reasoning_content.as_ref().filter(|s| !s.is_empty()) {
                        items.push(ResponseInputItem::Reasoning {
                            kind: ReasoningTag::Reasoning,
                            content: vec![ReasoningTextPart {
                                kind: "reasoning_text".into(),
                                text: rc.clone(),
                            }],
                            summary: Vec::new(),
                        });
                    }
                    if let Some(content) = msg.content.clone() {
                        items.push(ResponseInputItem::Message {
                            role: "assistant".into(),
                            content,
                        });
                    }
                    if let Some(calls) = &msg.tool_calls {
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
                    let output = match msg.content.clone() {
                        Some(ResponseMessageContent::Text(s)) => ResponseToolOutput::Text(s),
                        Some(ResponseMessageContent::Parts(parts)) => {
                            ResponseToolOutput::Parts(parts)
                        }
                        None => ResponseToolOutput::Text(String::new()),
                    };
                    items.push(ResponseInputItem::FunctionCallOutput {
                        kind: FunctionCallOutputTag::FunctionCallOutput,
                        call_id: msg
                            .tool_call_id
                            .clone()
                            .or_else(|| msg.name.clone())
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

#[derive(Debug, Clone, Serialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatCompletionChoice>,
    pub usage: ChatCompletionUsage,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatCompletionChoice {
    pub index: u32,
    pub message: ChatAssistantMessage,
    pub logprobs: Option<Value>,
    pub finish_reason: &'static str,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatAssistantMessage {
    pub role: &'static str,
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ChatToolCall>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatCompletionUsage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
    pub prompt_tokens_details: ChatPromptTokensDetails,
    pub completion_tokens_details: ChatCompletionTokensDetails,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatPromptTokensDetails {
    pub cached_tokens: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatCompletionTokensDetails {
    pub reasoning_tokens: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatCompletionChunk {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatCompletionChunkChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<ChatCompletionUsage>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatCompletionChunkChoice {
    pub index: u32,
    pub delta: ChatCompletionDelta,
    pub logprobs: Option<Value>,
    pub finish_reason: Option<&'static str>,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct ChatCompletionDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ChatToolCallDelta>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatToolCallDelta {
    pub index: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    pub kind: Option<&'static str>,
    pub function: ChatToolCallFunctionDelta,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatToolCallFunctionDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub arguments: String,
}
