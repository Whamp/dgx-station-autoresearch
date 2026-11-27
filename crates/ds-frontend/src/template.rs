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

const REASONING_EFFORT_HIGH: &str = concat!(
    "Reasoning Effort: Absolute maximum with no shortcuts permitted.\n",
    "You MUST be very thorough in your thinking and comprehensively decompose the problem to resolve the root cause, rigorously stress-testing your logic against all potential paths, edge cases, and adversarial scenarios.\n",
    "Explicitly write out your entire deliberation process, documenting every intermediate step, considered alternative, and rejected hypothesis to ensure absolutely no assumption is left unchecked.\n\n",
);

const REASONING_EFFORT_MAX: &str = concat!(
    "Reasoning Effort: Beyond maximum — exhaustive, relentless, and uncompromising.\n",
    "You MUST reason with the utmost depth and rigor, leaving absolutely nothing to chance: exhaustively decompose the problem into its most fundamental components, trace every causal chain to its root, and resolve the underlying cause rather than any surface symptom.\n",
    "Do not stop reasoning until you have independently verified the solution from multiple angles and are certain that no assumption remains unchecked and no error remains undiscovered.\n\n",
);

/// Format an OpenAI Responses API request directly into DeepSeek-V4.1 prompt text
/// inside the caller's reusable [`BumpArena`].
///
/// Returns `(prompt, thinking_enabled)`.
pub fn format_deepseek_v41_prompt<'a>(
    req: &ResponsesRequest,
    arena: &'a BumpArena,
) -> (ArenaString<'a>, bool) {
    let effort = req
        .reasoning
        .as_ref()
        .and_then(|r| r.effort.as_deref())
        .unwrap_or("medium");
    let thinking_enabled = !matches!(effort, "none" | "off" | "disabled");

    let mut out = arena.new_string(8192);
    out.push_str(BOS_TOKEN);

    // 1. System / instructions + reasoning effort preamble + tools block
    let mut wrote_system = false;
    if let Some(instr) = req.instructions.as_deref().filter(|s| !s.is_empty()) {
        out.push_str(instr);
        wrote_system = true;
    }

    // Also include leading system/developer messages from `input` items if present
    let mut start_idx = 0usize;
    if let ResponsesInput::Items(items) = &req.input {
        while start_idx < items.len() {
            match &items[start_idx] {
                ResponseInputItem::Message { role, content }
                    if role == "system" || role == "developer" =>
                {
                    if wrote_system {
                        out.push_str("\n\n");
                    }
                    let _ = content.write_text(&mut out);
                    wrote_system = true;
                    start_idx += 1;
                }
                _ => break,
            }
        }
    }

    if thinking_enabled {
        let effort_preamble = match effort {
            "high" => Some(REASONING_EFFORT_HIGH),
            "max" | "xhigh" => Some(REASONING_EFFORT_MAX),
            _ => None,
        };
        if let Some(preamble) = effort_preamble {
            if wrote_system {
                out.push_str("\n\n");
            }
            out.push_str(preamble);
            wrote_system = true;
        }
    }

    if !req.tools.is_empty() {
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
                        if thinking_enabled && has_reasoning {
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
</{DSML_TOKEN} calls>\n\n\
String parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n\
If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\n\
### Available Tools\n"
    );

    for tool in tools {
        let Some(name) = tool.resolved_name() else {
            continue;
        };
        let mut obj = Map::new();
        obj.insert("name".into(), Value::String(name.to_string()));
        if let Some(desc) = tool.resolved_description() {
            obj.insert("description".into(), Value::String(desc.to_string()));
        }
        if let Some(params) = tool.resolved_parameters() {
            obj.insert("parameters".into(), params.clone());
        }
        out.push_str("\n");
        if let Ok(json) = serde_json::to_string(&Value::Object(obj)) {
            out.push_str(&json);
        }
    }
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
        assert!(s.starts_with(BOS_TOKEN));
        assert!(s.contains("You are a Rust coding agent."));
        assert!(s.contains("<｜DSML｜ calls>"));
        assert!(s.contains("<｜DSML｜ invoke name=\"read_file\">"));
        assert!(s.contains("<｜DSML｜ parameter name=\"path\" string=\"true\">src/main.rs</｜DSML｜ parameter>"));
        assert!(s.contains("<tool_result>fn main() {}</tool_result>"));
        assert!(s.ends_with("<｜Assistant｜><think>"));
    }
}
