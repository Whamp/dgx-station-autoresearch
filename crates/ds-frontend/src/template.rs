//! Direct hardcoded DeepSeek-V4.1-Flash prompt formatter writing straight into an
//! [`ds_arena::ArenaString`] (`std::alloc::Allocator`) — zero Jinja or template parser overhead.

use std::fmt::{self, Write as _};
use std::ops::Range;

use ds_arena::{ArenaString, BumpArena};
use serde_json::{Map, Value};

use crate::types::{
    ResponseInputItem, ResponseMessageContent, ResponseTool, ResponseToolOutput, ResponsesInput,
    ResponsesRequest,
};

pub const BOS_TOKEN: &str = "<｜begin▁of▁sentence｜>";
pub const EOS_TOKEN: &str = "<｜end▁of▁sentence｜>";
pub const SYSTEM_TOKEN: &str = "<｜System｜>";
pub const USER_TOKEN: &str = "<｜User｜>";
pub const ASSISTANT_TOKEN: &str = "<｜Assistant｜>";
pub const THINK_START: &str = "<think>";
pub const THINK_END: &str = "</think>";
pub const DSML_TOKEN: &str = "｜DSML｜";
/// The placeholder the template writes for each image part of a message.
const IMAGE_TOKEN: &str = "<｜deepseek_image｜>";

/// A rendered DeepSeek-V4.1 prompt and the byte ranges of it that came from request data.
pub struct RenderedPrompt<'a> {
    /// The prompt text, byte-identical to [`format_deepseek_v41_prompt`].
    pub text: ArenaString<'a>,
    /// Whether the open assistant turn starts in thinking mode.
    pub thinking_enabled: bool,
    /// Sorted, non-overlapping, non-adjacent byte ranges of `text` copied from the request:
    /// instructions, message text, tool output, reasoning, tool-call names and arguments, and
    /// tool schemas. Control-token strings inside them are data, not control tokens; pass the
    /// ranges to [`DeepSeekTokenizer::encode_prompt`](crate::DeepSeekTokenizer::encode_prompt).
    pub data: Vec<Range<usize>>,
}

impl fmt::Debug for RenderedPrompt<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RenderedPrompt")
            .field("text", &self.text.as_str())
            .field("thinking_enabled", &self.thinking_enabled)
            .field("data", &self.data)
            .finish()
    }
}

/// Prompt builder: template text goes through `push_str` and [`fmt::Write`], request data
/// through [`PromptText::data`], which records its byte range.
struct PromptText<'a> {
    text: ArenaString<'a>,
    data: Vec<Range<usize>>,
}

impl<'a> PromptText<'a> {
    fn push_str(&mut self, s: &str) {
        self.text.push_str(s);
    }

    fn push(&mut self, c: char) {
        self.text.push(c);
    }

    /// Append request data.
    fn data(&mut self, s: &str) {
        self.data_with(|text| text.push_str(s));
    }

    /// Append request data written by `write`, merging it with a data range that ends here.
    fn data_with(&mut self, write: impl FnOnce(&mut ArenaString<'a>)) {
        let start = self.text.len();
        write(&mut self.text);
        let end = self.text.len();
        if start == end {
            return;
        }
        match self.data.last_mut() {
            Some(last) if last.end == start => last.end = end,
            _ => self.data.push(start..end),
        }
    }
}

impl fmt::Write for PromptText<'_> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        self.push_str(s);
        Ok(())
    }
}

/// Resolve DeepSeek-V4.1 reasoning effort into `(thinking_enabled, numeric_budget_1_to_100)`,
/// matching `models/deepseek-4.1-flash-1017/encoding/encoding.py`:
/// - `"none" | "off" | "disabled" | "0"` -> `(false, 0)` (chat mode: `<｜Assistant｜></think>`)
/// - `"minimal"` -> `(true, 25)`
/// - `"low"` -> `(true, 50)`
/// - `"medium"` -> `(true, 65)`
/// - `"high"` / default -> `(true, 75)`
/// - `"xhigh"` -> `(true, 90)`
/// - `"max"` -> `(true, 100)`
/// - integer `"1".."100"` -> `(true, n.clamp(1, 100))`
pub fn resolve_v41_reasoning_effort(effort: Option<&str>) -> (bool, u8) {
    let raw = effort.map(str::trim).filter(|s| !s.is_empty());
    let Some(val) = raw else {
        return (true, 75);
    };
    match val.to_ascii_lowercase().as_str() {
        "none" | "off" | "disabled" => (false, 0),
        "minimal" => (true, 25),
        "low" => (true, 50),
        "medium" => (true, 65),
        "high" => (true, 75),
        "xhigh" => (true, 90),
        "max" => (true, 100),
        other => match other.parse::<i64>() {
            Ok(n) if n <= 0 => (false, 0),
            Ok(n) => (true, n.clamp(1, 100) as u8),
            Err(_) => (true, 75),
        },
    }
}

/// Format an `OpenAI` Responses API request directly into DeepSeek-V4.1 prompt text
/// inside the caller's reusable [`BumpArena`], matching `encoding/encoding.py`.
///
/// Returns `(prompt, thinking_enabled)`. Use [`render_deepseek_v41_prompt`] to tokenize it:
/// it also returns which bytes are request data.
pub fn format_deepseek_v41_prompt<'a>(
    req: &ResponsesRequest,
    arena: &'a BumpArena,
) -> (ArenaString<'a>, bool) {
    let rendered = render_deepseek_v41_prompt(req, arena);
    (rendered.text, rendered.thinking_enabled)
}

/// Render an `OpenAI` Responses API request like [`format_deepseek_v41_prompt`], and record
/// the byte ranges of the prompt that came from request data.
pub fn render_deepseek_v41_prompt<'a>(
    req: &ResponsesRequest,
    arena: &'a BumpArena,
) -> RenderedPrompt<'a> {
    let (thinking_enabled, effort_budget) = resolve_v41_reasoning_effort(
        req.reasoning.as_ref().and_then(|r| r.effort.as_deref()),
    );

    let mut out = PromptText {
        text: arena.new_string(8192),
        data: Vec::new(),
    };
    out.push_str(BOS_TOKEN);

    // 1. Determine whether index-0 system header `<｜System｜>` is needed
    //    (matching encoding.py:625: emitted when reasoning_effort_prompt or leading system/tools exist).
    let has_instr = req.instructions.as_deref().is_some_and(|s| !s.is_empty());
    let mut start_idx = 0usize;
    if let ResponsesInput::Items(items) = &req.input {
        while start_idx < items.len() {
            match &items[start_idx] {
                ResponseInputItem::Message { role, .. }
                    if role == "system" || role == "developer" =>
                {
                    start_idx += 1;
                }
                _ => break,
            }
        }
    }
    let has_leading_system = start_idx > 0;
    let tools_allowed = req.tool_choice.as_ref().and_then(|v| v.as_str()) != Some("none");
    let has_tools = tools_allowed && !req.tools.is_empty();

    if thinking_enabled || has_instr || has_leading_system || has_tools {
        out.push_str(SYSTEM_TOKEN);
    }

    // V4.1 numeric reasoning effort prefix (thinking mode, index 0)
    if thinking_enabled {
        let _ = write!(
            out,
            "Reasoning Effort: {effort_budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
        );
    }

    // Initial instructions + leading system/developer messages
    let mut wrote_system = false;
    if let Some(instr) = req.instructions.as_deref().filter(|s| !s.is_empty()) {
        out.data(instr);
        wrote_system = true;
    }

    if let ResponsesInput::Items(items) = &req.input {
        for item in &items[..start_idx] {
            if let ResponseInputItem::Message { content, .. } = item {
                if wrote_system {
                    out.push_str("\n\n");
                }
                write_message_content(&mut out, content);
                wrote_system = true;
            }
        }
    }

    if has_tools {
        if wrote_system {
            out.push_str("\n\n");
        }
        write_v41_tools_block(&mut out, &req.tools);
    }

    // 2. Conversation turns
    match &req.input {
        ResponsesInput::Text(text) => {
            out.push_str(USER_TOKEN);
            out.data(text);
        }
        ResponsesInput::Items(items) => {
            let slice = &items[start_idx..];
            // Match encoding.py drop_thinking semantics:
            // - When tools are declared, preserve reasoning across all turns (drop_thinking=False).
            // - Without tools, strip reasoning before the latest non-tool user/mid-system turn.
            let drop_thinking = !has_tools;
            let last_user_idx = slice
                .iter()
                .rposition(|it| {
                    matches!(
                        it,
                        ResponseInputItem::Message { role, .. }
                            if role == "user" || role == "system" || role == "developer"
                    )
                })
                .unwrap_or(0);
            let mut i = 0usize;
            while i < slice.len() {
                match &slice[i] {
                    ResponseInputItem::Message { role, content }
                        if role == "system" || role == "developer" =>
                    {
                        out.push_str(SYSTEM_TOKEN);
                        write_message_content(&mut out, content);
                        i += 1;
                    }
                    ResponseInputItem::Message { role, .. } if role == "user" => {
                        // Merge consecutive user + function_call_output items under one <｜User｜>
                        out.push_str(USER_TOKEN);
                        let mut first = true;
                        while i < slice.len() {
                            match &slice[i] {
                                ResponseInputItem::Message { role, content } if role == "user" => {
                                    if !first {
                                        out.push_str("\n\n");
                                    }
                                    write_message_content(&mut out, content);
                                    first = false;
                                    i += 1;
                                }
                                ResponseInputItem::FunctionCallOutput { output, .. } => {
                                    if !first {
                                        out.push_str("\n\n");
                                    }
                                    out.push_str("<tool_result>");
                                    write_tool_output(&mut out, output);
                                    out.push_str("</tool_result>");
                                    first = false;
                                    i += 1;
                                }
                                _ => break,
                            }
                        }
                    }
                    ResponseInputItem::FunctionCallOutput { .. } => {
                        out.push_str(USER_TOKEN);
                        let mut first = true;
                        while i < slice.len() {
                            match &slice[i] {
                                ResponseInputItem::FunctionCallOutput { output, .. } => {
                                    if !first {
                                        out.push_str("\n\n");
                                    }
                                    out.push_str("<tool_result>");
                                    write_tool_output(&mut out, output);
                                    out.push_str("</tool_result>");
                                    first = false;
                                    i += 1;
                                }
                                ResponseInputItem::Message { role, content } if role == "user" => {
                                    if !first {
                                        out.push_str("\n\n");
                                    }
                                    write_message_content(&mut out, content);
                                    first = false;
                                    i += 1;
                                }
                                _ => break,
                            }
                        }
                    }
                    // Assistant turn: coalesce consecutive Reasoning + assistant Message + FunctionCall items
                    ResponseInputItem::Reasoning { .. }
                    | ResponseInputItem::FunctionCall { .. }
                    | ResponseInputItem::Message { .. } => {
                        out.push_str(ASSISTANT_TOKEN);
                        let turn_start = i;
                        while i < slice.len() {
                            match &slice[i] {
                                ResponseInputItem::Reasoning { .. }
                                | ResponseInputItem::FunctionCall { .. } => {
                                    i += 1;
                                }
                                ResponseInputItem::Message { role, .. } if role == "assistant" => {
                                    i += 1;
                                }
                                _ => break,
                            }
                        }
                        let turn = &slice[turn_start..i];
                        // encoding.py writes <think>{reasoning}</think> for every kept turn, an empty
                        // reasoning included; only a dropped turn gets the bare </think>.
                        let keep_turn_thinking =
                            thinking_enabled && (!drop_thinking || turn_start > last_user_idx);
                        if keep_turn_thinking {
                            out.push_str(THINK_START);
                            for item in turn {
                                if let ResponseInputItem::Reasoning { content, summary, .. } = item {
                                    // The reasoning text, else its summary: clients may send both.
                                    let parts = if content.is_empty() { summary } else { content };
                                    for p in parts {
                                        out.data(&p.text);
                                    }
                                }
                            }
                            out.push_str(THINK_END);
                        } else {
                            out.push_str(THINK_END);
                        }

                        // Assistant visible text
                        let mut wrote_text = false;
                        for item in turn {
                            if let ResponseInputItem::Message { role, content } = item
                                && role == "assistant"
                            {
                                if wrote_text {
                                    out.push_str("\n\n");
                                }
                                write_message_content(&mut out, content);
                                wrote_text = true;
                            }
                        }

                        // Assistant DSML tool calls
                        let calls: Vec<(&str, &str)> = turn
                            .iter()
                            .filter_map(|item| match item {
                                ResponseInputItem::FunctionCall {
                                    name, arguments, ..
                                } => Some((name.as_str(), arguments.as_str())),
                                _ => None,
                            })
                            .collect();
                        if !calls.is_empty() {
                            let _ = write!(out, "\n\n<{DSML_TOKEN} calls>\n");
                            for (idx, (name, arguments)) in calls.iter().enumerate() {
                                if idx > 0 {
                                    out.push('\n');
                                }
                                write_v41_dsml_invoke(&mut out, name, arguments);
                            }
                            let _ = write!(out, "\n</{DSML_TOKEN} calls>");
                        }

                        out.push_str(EOS_TOKEN);
                    }
                }
            }
        }
    }

    // 3. Open assistant generation turn
    out.push_str(ASSISTANT_TOKEN);
    if thinking_enabled {
        out.push_str(THINK_START);
    } else {
        out.push_str(THINK_END);
    }

    RenderedPrompt {
        text: out.text,
        thinking_enabled,
        data: out.data,
    }
}

/// Write message content: text parts are request data, and each image part is the template's
/// image placeholder.
fn write_message_content(out: &mut PromptText<'_>, content: &ResponseMessageContent) {
    match content {
        ResponseMessageContent::Text(s) => out.data(s),
        ResponseMessageContent::Parts(parts) => {
            let mut wrote = false;
            for p in parts {
                if p.image_url_str().is_some() {
                    out.push_str(IMAGE_TOKEN);
                    wrote = true;
                } else if let Some(t) = p.text() {
                    if wrote {
                        out.push('\n');
                    }
                    out.data(t);
                    wrote = true;
                }
            }
        }
    }
}

/// Write tool output as request data, its parts separated by newlines.
fn write_tool_output(out: &mut PromptText<'_>, output: &ResponseToolOutput) {
    match output {
        ResponseToolOutput::Text(s) => out.data(s),
        ResponseToolOutput::Parts(parts) => {
            for (i, p) in parts.iter().enumerate() {
                if i > 0 {
                    out.push('\n');
                }
                if let Some(t) = p.text() {
                    out.data(t);
                }
            }
        }
    }
}

fn write_py_json_value(out: &mut ArenaString<'_>, v: &Value) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => {
            let _ = write!(out, "{n}");
        }
        Value::String(_) => {
            if let Ok(s) = serde_json::to_string(v) {
                out.push_str(&s);
            }
        }
        Value::Array(arr) => {
            out.push('[');
            for (idx, item) in arr.iter().enumerate() {
                if idx > 0 {
                    out.push_str(", ");
                }
                write_py_json_value(out, item);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (idx, (k, val)) in map.iter().enumerate() {
                if idx > 0 {
                    out.push_str(", ");
                }
                if let Ok(ks) = serde_json::to_string(k) {
                    out.push_str(&ks);
                }
                out.push_str(": ");
                write_py_json_value(out, val);
            }
            out.push('}');
        }
    }
}

fn write_v41_tools_block(out: &mut PromptText<'_>, tools: &[ResponseTool]) {
    let _ = write!(
        out,
        "## Tools\n\n\
You have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<{DSML_TOKEN} calls>\" block like the following:\n\n\
<{DSML_TOKEN} calls>\n\
<{DSML_TOKEN} invoke name=\"$TOOL_NAME\">\n\
<{DSML_TOKEN} parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</{DSML_TOKEN} parameter>\n\
...\n\
</{DSML_TOKEN} invoke>\n\
<{DSML_TOKEN} invoke name=\"$TOOL_NAME2\">\n\
...\n\
</{DSML_TOKEN} invoke>\n\
</{DSML_TOKEN} calls>\n\n\
String parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n\
If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\n\
Otherwise, output directly after </think> with tool calls or final response.\n\n\
### Available Tool Schemas\n\n"
    );

    let mut wrote_any = false;
    for tool in tools {
        let Some(name) = tool.resolved_name() else {
            continue;
        };
        if wrote_any {
            out.push('\n');
        }
        let mut obj = Map::new();
        obj.insert("name".into(), Value::String(name.to_string()));
        if let Some(desc) = tool.resolved_description() {
            obj.insert("description".into(), Value::String(desc.to_string()));
        }
        if let Some(params) = tool.resolved_parameters() {
            obj.insert("parameters".into(), params.clone());
        }
        let tool = Value::Object(obj);
        out.data_with(|text| write_py_json_value(text, &tool));
        wrote_any = true;
    }

    out.push_str(
        "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n",
    );
}

fn write_v41_dsml_invoke(out: &mut PromptText<'_>, name: &str, arguments: &str) {
    let _ = write!(out, "<{DSML_TOKEN} invoke name=\"");
    out.data(name);
    out.push_str("\">\n");
    let map = serde_json::from_str::<Map<String, Value>>(arguments).unwrap_or_else(|_| {
        let mut m = Map::new();
        m.insert("arguments".into(), Value::String(arguments.to_string()));
        m
    });
    for (idx, (k, v)) in map.iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        let is_str = matches!(v, Value::String(_));
        let _ = write!(out, "<{DSML_TOKEN} parameter name=\"");
        out.data(k);
        let _ = write!(
            out,
            "\" string=\"{}\">",
            if is_str { "true" } else { "false" }
        );
        match v {
            Value::String(s) => out.data(s),
            other => {
                if let Ok(j) = serde_json::to_string(other) {
                    out.data(&j);
                }
            }
        }
        let _ = write!(out, "</{DSML_TOKEN} parameter>");
    }
    let _ = write!(out, "\n</{DSML_TOKEN} invoke>");
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn formats_agentic_coding_responses_request_directly_in_arena() {
        let req: ResponsesRequest = serde_json::from_value(json!({
            "model": "current",
            "instructions": "You are a Rust coding agent.",
            "tools": [{
                "type": "function",
                "name": "read_file",
                "description": "Read a file",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}
            }],
            "input": [
                {"role": "user", "content": "Inspect src/main.rs"},
                {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "Need to read main.rs"}]},
                {"type": "function_call", "call_id": "call_1", "name": "read_file", "arguments": "{\"path\":\"src/main.rs\"}"},
                {"type": "function_call_output", "call_id": "call_1", "output": "fn main() {}"}
            ]
        }))
        .unwrap();

        let arena = BumpArena::new(1024 * 1024);
        let (prompt, thinking) = format_deepseek_v41_prompt(&req, &arena);
        assert!(thinking);
        let s = prompt.as_str();
        assert!(s.starts_with("<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n"));
        assert!(s.contains("You are a Rust coding agent."));
        assert!(s.contains("<｜DSML｜ calls>"));
        assert!(s.contains("<｜DSML｜ invoke name=\"read_file\">"));
        assert!(s.contains("<｜DSML｜ parameter name=\"path\" string=\"true\">src/main.rs</｜DSML｜ parameter>"));
        assert!(s.contains("<tool_result>fn main() {}</tool_result>"));
        assert!(s.ends_with("<｜Assistant｜><think>"));
    }

    #[test]
    fn v41_numeric_effort_aliases_and_mid_conversation_system_match_encoding_py() {
        let arena = BumpArena::new(1024 * 1024);

        // 1. Numeric & string effort mapping matches encoding.py (low=50, high=75, max=100, raw 1..100, none=off)
        assert_eq!(resolve_v41_reasoning_effort(None), (true, 75));
        assert_eq!(resolve_v41_reasoning_effort(Some("low")), (true, 50));
        assert_eq!(resolve_v41_reasoning_effort(Some("medium")), (true, 65));
        assert_eq!(resolve_v41_reasoning_effort(Some("high")), (true, 75));
        assert_eq!(resolve_v41_reasoning_effort(Some("max")), (true, 100));
        assert_eq!(resolve_v41_reasoning_effort(Some("42")), (true, 42));
        assert_eq!(resolve_v41_reasoning_effort(Some("none")), (false, 0));
        assert_eq!(resolve_v41_reasoning_effort(Some("0")), (false, 0));

        // 2. Integer effort in JSON + mid-conversation <｜System｜> message
        let req_mid: ResponsesRequest = serde_json::from_value(json!({
            "model": "current",
            "reasoning": {"effort": 50},
            "input": [
                {"role": "system", "content": "Initial policy."},
                {"role": "user", "content": "Turn 1"},
                {"role": "assistant", "content": "Reply 1"},
                {"role": "system", "content": "Updated mid-conversation instruction."}
            ]
        }))
        .unwrap();
        let (p_mid, thinking) = format_deepseek_v41_prompt(&req_mid, &arena);
        assert!(thinking);
        assert_eq!(
            p_mid.as_str(),
            "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 50 (range 1-100, the higher the value, the more thorough the reasoning)\n\nInitial policy.<｜User｜>Turn 1<｜Assistant｜></think>Reply 1<｜end▁of▁sentence｜><｜System｜>Updated mid-conversation instruction.<｜Assistant｜><think>"
        );

        // 3. Chat mode (effort="none") with no system prompt omits leading <｜System｜> & opens </think>
        let req_chat: ResponsesRequest = serde_json::from_value(json!({
            "model": "current",
            "reasoning": {"effort": "none"},
            "input": "Quick answer"
        }))
        .unwrap();
        let (p_chat, thinking_chat) = format_deepseek_v41_prompt(&req_chat, &arena);
        assert!(!thinking_chat);
        assert_eq!(
            p_chat.as_str(),
            "<｜begin▁of▁sentence｜><｜User｜>Quick answer<｜Assistant｜></think>"
        );
    }

    /// Project a real formatted DeepSeek-V4.1 prompt string onto the symbolic token alphabet of
    /// `specs/PrefixCacheThinking.tla` so `everystate conform` verifies our real Rust formatter!
    fn project_prompt_to_tla_tokens(prompt: &str) -> Vec<&'static str> {
        let mut out = Vec::new();
        let mut rest = prompt;
        let role_tokens: &[(&str, &'static str)] = &[
            (BOS_TOKEN, "BOS"),
            (SYSTEM_TOKEN, "SYS"),
            (USER_TOKEN, "USER"),
            (ASSISTANT_TOKEN, "ASST"),
            (EOS_TOKEN, "EOS"),
        ];
        let asst_tokens: &[(&str, &'static str)] = &[
            (BOS_TOKEN, "BOS"),
            (SYSTEM_TOKEN, "SYS"),
            (USER_TOKEN, "USER"),
            (ASSISTANT_TOKEN, "ASST"),
            (THINK_START, "THK_OPEN"),
            (THINK_END, "THK_CLOSE"),
            (EOS_TOKEN, "EOS"),
        ];
        let mut in_asst = false;
        let mut in_think = false;
        let mut after_think_close = false;
        while !rest.is_empty() {
            let active_set = if in_asst { asst_tokens } else { role_tokens };
            if let Some((pat, sym)) = active_set.iter().find(|(p, _)| rest.starts_with(p)) {
                out.push(*sym);
                rest = &rest[pat.len()..];
                match *sym {
                    "ASST" => {
                        in_asst = true;
                        in_think = false;
                        after_think_close = false;
                    }
                    "THK_OPEN" => {
                        in_think = true;
                        after_think_close = false;
                    }
                    "THK_CLOSE" => {
                        in_think = false;
                        after_think_close = true;
                    }
                    _ => {
                        in_asst = false;
                        in_think = false;
                        after_think_close = false;
                    }
                }
                continue;
            }
            let next_pos = active_set
                .iter()
                .filter_map(|(p, _)| rest.find(p))
                .min()
                .unwrap_or(rest.len());
            let chunk = &rest[..next_pos];
            if !chunk.is_empty() && in_asst {
                if in_think {
                    if out.last() != Some(&"REASON") {
                        out.push("REASON");
                    }
                } else if after_think_close && out.last() != Some(&"ANS") {
                    out.push("ANS");
                }
            }
            rest = &rest[next_pos..];
        }
        out
    }

    #[test]
    fn everystate_conform_prefix_cache_thinking_trace() {
        use std::collections::BTreeSet;
        use std::io::Write as _;

        let spec_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../specs/PrefixCacheThinking.tla");
        let cfg_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../specs/PrefixCacheThinking.cfg");

        for (has_tools, client_echoes_think) in [
            (false, false),
            (false, true),
            (true, false),
            (true, true),
        ] {
            let arena = BumpArena::new(1024 * 1024);
            let mut snaps: BTreeSet<Vec<&'static str>> = BTreeSet::new();
            let mut last_prompt: Vec<&'static str> = Vec::new();
            let mut prev_prompt_len = 0usize;
            let mut last_cached_len = 0usize;
            let mut last_restore_exact = false;
            let mut last_restore_snap: Vec<&'static str> = Vec::new();
            let mut trace = Vec::new();

            let state_json = |phase: &str,
                              turn: usize,
                              snaps: &BTreeSet<Vec<&'static str>>,
                              last_prompt: &[&'static str],
                              prev_prompt_len: usize,
                              last_cached_len: usize,
                              last_restore_exact: bool,
                              last_restore_snap: &[&'static str]| {
                json!({
                    "phase": phase,
                    "turn": turn,
                    "hasTools": has_tools,
                    "clientEchoesThink": client_echoes_think,
                    "snaps": snaps.iter().collect::<Vec<_>>(),
                    "lastPrompt": last_prompt,
                    "prevPromptLen": prev_prompt_len,
                    "lastCachedLen": last_cached_len,
                    "lastRestoreExact": last_restore_exact,
                    "lastRestoreSnap": last_restore_snap,
                })
            };

            trace.push(json!({
                "state": state_json(
                    "init", 0, &snaps, &last_prompt, prev_prompt_len,
                    last_cached_len, last_restore_exact, &last_restore_snap
                )
            }));

            let mut history: Vec<Value> = vec![json!({"role": "system", "content": "Be concise."})];
            let tools_json = if has_tools {
                json!([{
                    "type": "function",
                    "name": "bash",
                    "description": "Run shell command",
                    "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}
                }])
            } else {
                json!([])
            };

            for turn in 1..=3usize {
                history.push(json!({"role": "user", "content": format!("Turn {turn} question")}));
                let req: ResponsesRequest = serde_json::from_value(json!({
                    "model": "current",
                    "tools": tools_json,
                    "input": history,
                }))
                .unwrap();
                let (prompt_str, thinking) = format_deepseek_v41_prompt(&req, &arena);
                assert!(thinking);
                let sym = project_prompt_to_tla_tokens(prompt_str.as_str());

                let max_strict = sym.len() - 1;
                let mut best_len = 0usize;
                let mut best_exact = false;
                let mut best_snap: Vec<&'static str> = Vec::new();
                for s in &snaps {
                    let lcp = s
                        .iter()
                        .zip(sym.iter())
                        .take(max_strict)
                        .take_while(|(a, b)| a == b)
                        .count();
                    let (mlen, exact) = if lcp == s.len() {
                        (lcp, true)
                    } else {
                        (lcp & !1, false)
                    };
                    if mlen > best_len {
                        best_len = mlen;
                        best_exact = exact;
                        best_snap = s.clone();
                    }
                }
                prev_prompt_len = last_prompt.len();
                last_prompt = sym;
                last_cached_len = best_len;
                last_restore_exact = best_exact;
                last_restore_snap = best_snap;
                snaps.insert(last_prompt[..last_prompt.len() - 1].to_vec());
                trace.push(json!({
                    "action": "PrefillTurn",
                    "state": state_json(
                        "prefilled", turn, &snaps, &last_prompt, prev_prompt_len,
                        last_cached_len, last_restore_exact, &last_restore_snap
                    )
                }));

                let mut post_snap = last_prompt.clone();
                post_snap.extend_from_slice(&["REASON", "THK_CLOSE", "ANS", "EOS"]);
                snaps.insert(post_snap);
                let next_phase = if turn == 3 { "done" } else { "decoded" };
                trace.push(json!({
                    "action": "DecodeTurn",
                    "state": state_json(
                        next_phase, turn, &snaps, &last_prompt, prev_prompt_len,
                        last_cached_len, last_restore_exact, &last_restore_snap
                    )
                }));

                if client_echoes_think {
                    history.push(json!({
                        "type": "reasoning",
                        "content": [{"type": "reasoning_text", "text": format!("Thinking {turn}")}]
                    }));
                }
                history.push(json!({"role": "assistant", "content": format!("Answer {turn}")}));
            }

            if spec_path.exists()
                && cfg_path.exists()
                && std::process::Command::new("everystate")
                    .arg("--version")
                    .output()
                    .is_ok()
            {
                let tmp = std::env::temp_dir().join(format!(
                    "ds-prefix-cache-thinking-{}-{}-{}.jsonl",
                    has_tools,
                    client_echoes_think,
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
                    "everystate conform failed (has_tools={has_tools}, echo={client_echoes_think}):\nstdout: {}\nstderr: {}",
                    String::from_utf8_lossy(&out.stdout),
                    String::from_utf8_lossy(&out.stderr)
                );
            }
        }
    }

    #[test]
    fn v41_tool_schemas_keep_client_key_order_like_encoding_py() {
        // encoding.py writes each tool with json.dumps, which keeps the client's key order.
        // Sorted keys (serde_json without preserve_order) put "description" before "name"
        // and reorder parameters, so the prompt no longer matches the reference tokens.
        let arena = BumpArena::new(1 << 20);
        let req: ResponsesRequest = serde_json::from_str(
            r#"{"model": "current", "input": "Hi", "tools": [{"type": "function", "name": "read",
                "description": "Read a file", "parameters": {"type": "object", "required": ["path"],
                "properties": {"path": {"type": "string"}, "offset": {"type": "number"}}}}]}"#,
        )
        .unwrap();
        let (prompt, _) = format_deepseek_v41_prompt(&req, &arena);
        assert!(prompt.as_str().contains(
            r#"{"name": "read", "description": "Read a file", "parameters": {"type": "object", "required": ["path"], "properties": {"path": {"type": "string"}, "offset": {"type": "number"}}}}"#
        ));
    }

    #[test]
    fn v41_kept_turn_without_reasoning_gets_empty_think_block_like_encoding_py() {
        // With tools, encoding.py keeps every turn's thinking: a turn that had no reasoning is
        // <think></think>. A bare </think> is how a dropped or non-thinking turn looks.
        let arena = BumpArena::new(1 << 20);
        let req: ResponsesRequest = serde_json::from_str(
            r#"{"model": "current", "tools": [{"type": "function", "name": "read", "parameters": {"type": "object"}}],
                "input": [{"role": "user", "content": "Go"},
                          {"type": "function_call", "call_id": "c1", "name": "read", "arguments": "{}"},
                          {"type": "function_call_output", "call_id": "c1", "output": "ok"}]}"#,
        )
        .unwrap();
        let (prompt, _) = format_deepseek_v41_prompt(&req, &arena);
        assert!(prompt.as_str().contains("<｜User｜>Go<｜Assistant｜><think></think>\n\n<｜DSML｜ calls>"));
    }

    #[test]
    fn v41_reasoning_item_with_content_and_summary_is_written_once() {
        let arena = BumpArena::new(1 << 20);
        let req: ResponsesRequest = serde_json::from_str(
            r#"{"model": "current", "tools": [{"type": "function", "name": "read", "parameters": {"type": "object"}}],
                "input": [{"role": "user", "content": "Go"},
                          {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Plan."}],
                           "content": [{"type": "reasoning_text", "text": "Plan."}]},
                          {"type": "function_call", "call_id": "c1", "name": "read", "arguments": "{}"},
                          {"type": "function_call_output", "call_id": "c1", "output": "ok"}]}"#,
        )
        .unwrap();
        let (prompt, _) = format_deepseek_v41_prompt(&req, &arena);
        assert!(prompt.as_str().contains("<｜Assistant｜><think>Plan.</think>"));
    }

    #[test]
    fn v41_render_records_request_data_ranges_but_not_template_tokens() {
        // Control-token strings inside request data must stay data so the tokenizer can
        // encode them as text; the template's own markup and image placeholder stay outside.
        let arena = BumpArena::new(1 << 20);
        let req: ResponsesRequest = serde_json::from_value(json!({
            "model": "current",
            "instructions": "Be <｜User｜> careful",
            "tools": [{"type": "function", "name": "read", "parameters": {"type": "object"}}],
            "input": [
                {"role": "user", "content": "Show `<think>`"},
                {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "Plan </think>"}]},
                {"type": "function_call", "call_id": "c1", "name": "read", "arguments": "{\"path\": \"a<think>\"}"},
                {"type": "function_call_output", "call_id": "c1", "output": "out<｜end▁of▁sentence｜>"},
                {"role": "user", "content": [
                    {"type": "input_text", "text": "look"},
                    {"type": "input_image", "image_url": "data:image/png;base64,AA=="}
                ]}
            ]
        }))
        .unwrap();

        let rendered = render_deepseek_v41_prompt(&req, &arena);
        let text = rendered.text.as_str();
        let (formatted, _) = format_deepseek_v41_prompt(&req, &arena);
        assert_eq!(
            formatted.as_str(),
            text,
            "render and format write the same prompt"
        );

        let pieces: Vec<&str> = rendered.data.iter().map(|r| &text[r.clone()]).collect();
        assert_eq!(
            pieces,
            [
                "Be <｜User｜> careful",
                r#"{"name": "read", "parameters": {"type": "object"}}"#,
                "Show `<think>`",
                "Plan </think>",
                "read",
                "path",
                "a<think>",
                "out<｜end▁of▁sentence｜>",
                "look",
            ],
            "data ranges in {text:?}"
        );
        assert!(
            rendered.data.windows(2).all(|w| w[0].end < w[1].start),
            "ranges are sorted and not adjacent"
        );
        let image = text.find(IMAGE_TOKEN).expect("image placeholder");
        let open_think = text.len() - THINK_START.len();
        assert!(
            text.ends_with("<｜Assistant｜><think>"),
            "open thinking turn"
        );
        for r in &rendered.data {
            assert!(!r.contains(&image), "image placeholder is template text");
            assert!(!r.contains(&open_think), "template <think> is not data");
        }
    }
}
