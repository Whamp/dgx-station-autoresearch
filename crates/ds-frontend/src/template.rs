//! Direct hardcoded DeepSeek-V4.1-Flash prompt formatter writing straight into an
//! [`ds_arena::ArenaString`] (`std::alloc::Allocator`) — zero Jinja or template parser overhead.

use std::fmt::Write as _;

use ds_arena::{ArenaString, BumpArena};
use serde_json::{Map, Value};

use crate::types::{ResponseInputItem, ResponseTool, ResponsesInput, ResponsesRequest};

pub const BOS_TOKEN: &str = "<｜begin▁of▁sentence｜>";
pub const EOS_TOKEN: &str = "<｜end▁of▁sentence｜>";
pub const SYSTEM_TOKEN: &str = "<｜System｜>";
pub const USER_TOKEN: &str = "<｜User｜>";
pub const ASSISTANT_TOKEN: &str = "<｜Assistant｜>";
pub const THINK_START: &str = "<think>";
pub const THINK_END: &str = "</think>";
pub const DSML_TOKEN: &str = "｜DSML｜";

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

/// Format an OpenAI Responses API request directly into DeepSeek-V4.1 prompt text
/// inside the caller's reusable [`BumpArena`], matching `encoding/encoding.py`.
///
/// Returns `(prompt, thinking_enabled)`.
pub fn format_deepseek_v41_prompt<'a>(
    req: &ResponsesRequest,
    arena: &'a BumpArena,
) -> (ArenaString<'a>, bool) {
    let (thinking_enabled, effort_budget) = resolve_v41_reasoning_effort(
        req.reasoning.as_ref().and_then(|r| r.effort.as_deref()),
    );

    let mut out = arena.new_string(8192);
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
        out.push_str(instr);
        wrote_system = true;
    }

    if let ResponsesInput::Items(items) = &req.input {
        for item in &items[..start_idx] {
            if let ResponseInputItem::Message { content, .. } = item {
                if wrote_system {
                    out.push_str("\n\n");
                }
                let _ = content.write_text(&mut out);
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
            out.push_str(text);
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
                        let _ = content.write_text(&mut out);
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
                                    let _ = content.write_text(&mut out);
                                    first = false;
                                    i += 1;
                                }
                                ResponseInputItem::FunctionCallOutput { output, .. } => {
                                    if !first {
                                        out.push_str("\n\n");
                                    }
                                    out.push_str("<tool_result>");
                                    let _ = output.write_text(&mut out);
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
                                    let _ = output.write_text(&mut out);
                                    out.push_str("</tool_result>");
                                    first = false;
                                    i += 1;
                                }
                                ResponseInputItem::Message { role, content } if role == "user" => {
                                    if !first {
                                        out.push_str("\n\n");
                                    }
                                    let _ = content.write_text(&mut out);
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
                        let mut has_reasoning = false;
                        while i < slice.len() {
                            match &slice[i] {
                                ResponseInputItem::Reasoning { .. }
                                | ResponseInputItem::FunctionCall { .. } => {
                                    if matches!(slice[i], ResponseInputItem::Reasoning { .. }) {
                                        has_reasoning = true;
                                    }
                                    i += 1;
                                }
                                ResponseInputItem::Message { role, .. } if role == "assistant" => {
                                    i += 1;
                                }
                                _ => break,
                            }
                        }
                        let turn = &slice[turn_start..i];
                        let keep_turn_thinking =
                            thinking_enabled && has_reasoning && (!drop_thinking || turn_start > last_user_idx);
                        if keep_turn_thinking {
                            out.push_str(THINK_START);
                            for item in turn {
                                if let ResponseInputItem::Reasoning { content, summary, .. } = item {
                                    for p in content.iter().chain(summary.iter()) {
                                        out.push_str(&p.text);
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
                                let _ = content.write_text(&mut out);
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

    (out, thinking_enabled)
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

fn write_v41_tools_block(out: &mut ArenaString<'_>, tools: &[ResponseTool]) {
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
        write_py_json_value(out, &Value::Object(obj));
        wrote_any = true;
    }

    out.push_str(
        "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n",
    );
}

fn write_v41_dsml_invoke(out: &mut ArenaString<'_>, name: &str, arguments: &str) {
    let _ = writeln!(out, "<{DSML_TOKEN} invoke name=\"{name}\">");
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
        let _ = write!(
            out,
            "<{DSML_TOKEN} parameter name=\"{k}\" string=\"{}\">",
            if is_str { "true" } else { "false" }
        );
        match v {
            Value::String(s) => out.push_str(s),
            other => {
                if let Ok(j) = serde_json::to_string(other) {
                    out.push_str(&j);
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
}
