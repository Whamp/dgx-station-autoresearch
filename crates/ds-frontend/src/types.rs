//! OpenAI Responses API wire types (`/v1/responses`), adapted cleanly for DeepSeek-V4.1-Flash.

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
    pub stop: Option<Vec<String>>,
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
                    if let Some(t) = p.text() {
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
}

impl ResponseContentPart {
    pub fn text(&self) -> Option<&str> {
        self.text.as_deref()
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

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ResponsesReasoning {
    #[serde(default, skip_serializing_if = "Option::is_none")]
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

/// Sequenced SSE event payload for `POST /v1/responses` (`stream: true`).
#[derive(Debug, Clone, Serialize)]
pub struct SequencedSseEvent<T: Serialize> {
    #[serde(rename = "type")]
    pub event_type: &'static str,
    pub sequence_number: u64,
    #[serde(flatten)]
    pub body: T,
}
