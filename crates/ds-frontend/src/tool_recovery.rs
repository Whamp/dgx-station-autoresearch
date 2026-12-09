//! Recovery of tool calls that DeepSeek-V4.1 wrote as plain text instead of DSML.
//!
//! The model sometimes writes a tool call in a made-up format instead of a
//! `<｜DSML｜ calls>` block. Three forms seen in real agent sessions on this rig:
//!
//! - `<read>\n<path>…</path>\n</read>` (the tool name as a tag, one child tag per parameter);
//! - `<bash_k2_INPUT>[ "{\"tool\":\"bash\",…,\"arguments\":{…}}" }, … ]</bash_k2_INPUT>`
//!   (a tag that starts with the tool name, holding call objects in broken JSON);
//! - `<tool call:write path="…">` followed by the file body and a run of stray closing tags.
//!
//! Without recovery the client sees a final answer and ends the agent session.
//! [`ToolCatalog`] turns such text into calls only when all of these hold, so ordinary
//! prose and examples stay text:
//!
//! - the opening tag is alone on a line of visible text outside a fenced code block;
//! - the tag names a declared tool (or is a generic call word such as `tool_call` whose
//!   body names one);
//! - each call is closed, and only stray tag lines follow the last call;
//! - every argument is a declared parameter and every required parameter is present.

use serde_json::{Map, Value};

use crate::types::{ResponseTool, ResponsesRequest};

/// Longest opening tag, in bytes, that can start a plain-text tool call.
pub(crate) const MAX_HEADER_LEN: usize = 256;
/// Tag words that announce a call without naming a tool, as in `<tool call:write …>`.
const CALL_WORDS: [&str; 6] = [
    "tool",
    "tool_call",
    "function",
    "function_call",
    "invoke",
    "call",
];
/// Closing tags from other tool-call formats. At a line start one ends a free-text argument,
/// as `</parameter>` does in `<tool call:write path="…">body\n</parameter>`.
const FORMAT_CLOSERS: [&str; 6] = [
    "parameter",
    "tool_call",
    "tool_name",
    "arg_value",
    "invoke",
    "function",
];
/// Keys that name the tool in a JSON call object.
const NAME_KEYS: [&str; 2] = ["tool", "name"];
/// Keys that hold the arguments in a JSON call object.
const ARGUMENT_KEYS: [&str; 3] = ["arguments", "parameters", "input"];

/// The tools a request declared, used to recognise tool calls written as plain text.
///
/// An empty catalog recognises nothing, so a parser without tools never holds back text.
#[derive(Debug, Clone, Default)]
pub struct ToolCatalog {
    tools: Vec<ToolSpec>,
}

#[derive(Debug, Clone)]
struct ToolSpec {
    name: String,
    /// Declared parameters and whether each is a string; `None` when the schema lists none.
    params: Option<Vec<(String, bool)>>,
    required: Vec<String>,
}

/// A recovered call: tool name and arguments as a JSON object string.
pub(crate) type RecoveredCall = (String, String);

/// Where a plain-text tool call may start in a piece of visible text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CallStart {
    /// No line in the text can start a call.
    None,
    /// The last line starts like a call, but its opening tag is not complete yet.
    Pending(usize),
    /// This line opens a call candidate.
    Found(usize),
}

/// Position within the visible text, so calls are only seen at line starts outside code fences.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LineState {
    in_fence: bool,
    col: LineCol,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LineCol {
    /// Column 0.
    Start,
    /// Only spaces or tabs so far.
    Indent,
    /// A run of backticks or tildes that may open or close a fence.
    Fence(char, u8),
    /// Anywhere else in the line.
    Inside,
}

impl LineState {
    /// The state at the start of the visible text.
    pub(crate) const fn new() -> Self {
        Self {
            in_fence: false,
            col: LineCol::Start,
        }
    }

    /// Move past `text`. A line whose first non-blank characters are three backticks or
    /// three tildes opens or closes a fenced code block.
    pub(crate) fn advance(&mut self, text: &str) {
        for ch in text.chars() {
            self.col = match (self.col, ch) {
                (_, '\n') => LineCol::Start,
                (LineCol::Start | LineCol::Indent, ' ' | '\t') => LineCol::Indent,
                (LineCol::Start | LineCol::Indent, '`' | '~') => LineCol::Fence(ch, 1),
                (LineCol::Fence(c, 2), _) if c == ch => {
                    self.in_fence = !self.in_fence;
                    LineCol::Inside
                }
                (LineCol::Fence(c, n), _) if c == ch => LineCol::Fence(c, n + 1),
                _ => LineCol::Inside,
            };
        }
    }

    const fn at_open_line_start(self) -> bool {
        !self.in_fence && matches!(self.col, LineCol::Start)
    }
}

/// An opening tag that may start a plain-text tool call.
#[derive(Debug)]
struct Header<'a> {
    /// First word of the tag; its closing tag ends the call.
    ident: &'a str,
    /// The tool the tag names, if any. A generic call word may leave the body to name it.
    tool: Option<&'a ToolSpec>,
    /// `key="value"` attributes after the first word.
    attrs: Vec<(&'a str, &'a str)>,
}

impl ToolCatalog {
    /// Catalog of the tools the model may call in `req`; empty when `tool_choice` is `"none"`.
    pub fn for_request(req: &ResponsesRequest) -> Self {
        Self::new(req.callable_tools())
    }

    /// Catalog of `tools`, skipping any tool without a name.
    pub fn new(tools: &[ResponseTool]) -> Self {
        let tools = tools
            .iter()
            .filter_map(|tool| {
                let name = tool.resolved_name()?.to_string();
                let schema = tool.resolved_parameters();
                let params = schema
                    .and_then(|s| s.get("properties"))
                    .and_then(Value::as_object)
                    .map(|props| {
                        props
                            .iter()
                            .map(|(k, v)| {
                                (
                                    k.clone(),
                                    v.get("type").and_then(Value::as_str) == Some("string"),
                                )
                            })
                            .collect()
                    });
                let required = schema
                    .and_then(|s| s.get("required"))
                    .and_then(Value::as_array)
                    .map_or_else(Vec::new, |r| {
                        r.iter()
                            .filter_map(Value::as_str)
                            .map(str::to_string)
                            .collect()
                    });
                Some(ToolSpec {
                    name,
                    params,
                    required,
                })
            })
            .collect();
        Self { tools }
    }

    /// Whether the catalog has no tools.
    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }

    fn get(&self, name: &str) -> Option<&ToolSpec> {
        self.tools.iter().find(|t| t.name == name)
    }

    /// Find the first line in `text` that may open a plain-text tool call. `state` is the line
    /// state at the start of `text`.
    pub(crate) fn find_call_start(&self, text: &str, mut state: LineState) -> CallStart {
        if self.is_empty() {
            return CallStart::None;
        }
        let mut pos = 0;
        while pos < text.len() {
            let line = &text[pos..];
            if state.at_open_line_start() && line.starts_with('<') {
                match line.find('\n') {
                    Some(end) => {
                        if opening_tag(&line[..end]).is_some_and(|h| self.header(h).is_some()) {
                            return CallStart::Found(pos);
                        }
                    }
                    // Wait for the end of a line that can still be a lone opening tag.
                    None if line.len() <= MAX_HEADER_LEN + 2
                        && line
                            .split_once('>')
                            .is_none_or(|(_, after)| after.trim().is_empty()) =>
                    {
                        return CallStart::Pending(pos);
                    }
                    None => {}
                }
            }
            let Some(nl) = line.find('\n') else {
                return CallStart::None;
            };
            state.advance(&line[..=nl]);
            pos += nl + 1;
        }
        CallStart::None
    }

    /// Parse `text`, which starts at a line from [`Self::find_call_start`], as one or more
    /// tool calls followed only by stray tag lines. `None` when any check fails.
    pub(crate) fn recover(&self, text: &str) -> Option<Vec<RecoveredCall>> {
        let mut calls = Vec::new();
        let mut rest = text.trim_start();
        while let Some((block, after)) = self.parse_block(rest) {
            calls.extend(block);
            rest = after.trim_start();
        }
        (!calls.is_empty() && only_tag_lines(rest)).then_some(calls)
    }

    /// Read an opening tag's contents, such as `read` or `tool call:write path="a.py"`.
    fn header<'a>(&'a self, text: &'a str) -> Option<Header<'a>> {
        let mut words = Vec::new();
        let mut attrs = Vec::new();
        let mut rest = text.trim();
        while !rest.is_empty() {
            let token_end = rest.find(char::is_whitespace).unwrap_or(rest.len());
            if let Some(eq) = rest[..token_end].find("=\"") {
                let value_and_after = &rest[eq + 2..];
                let close = value_and_after.find('"')?;
                attrs.push((&rest[..eq], &value_and_after[..close]));
                rest = value_and_after[close + 1..].trim_start();
            } else {
                words.push(&rest[..token_end]);
                rest = rest[token_end..].trim_start();
            }
        }
        let ident = *words.first()?;
        let mut parts = words.iter().flat_map(|w| w.split(':'));
        let first = parts.next()?;
        let tool = if let Some(tool) = self.get(first) {
            Some(tool)
        } else if CALL_WORDS.contains(&first) {
            parts.find_map(|p| self.get(p))
        } else {
            // A tag that starts with a tool name, such as `bash_k2_INPUT`; take the longest.
            let tool = self
                .tools
                .iter()
                .filter(|t| {
                    first
                        .strip_prefix(t.name.as_str())
                        .is_some_and(|rest| rest.starts_with('_'))
                })
                .max_by_key(|t| t.name.len())?;
            Some(tool)
        };
        Some(Header { ident, tool, attrs })
    }

    /// Parse one call block at the start of `s` and return its calls and the text after it.
    fn parse_block<'a>(&self, s: &'a str) -> Option<(Vec<RecoveredCall>, &'a str)> {
        let (first_line, after_tag) = s.split_once('\n')?;
        let header = self.header(opening_tag(first_line)?)?;
        let (body, after) = split_body(after_tag, &header)?;
        Some((self.interpret(&header, body)?, after))
    }

    /// Turn a block body into calls: JSON call objects, child parameter tags, or free text.
    fn interpret(&self, header: &Header<'_>, body: &str) -> Option<Vec<RecoveredCall>> {
        if let Some(calls) = self.json_calls(body) {
            return header.attrs.is_empty().then_some(calls);
        }
        let tool = header.tool?;
        let mut args = Map::new();
        for &(key, raw) in &header.attrs {
            args.insert(key.to_string(), tool.value(key, raw));
        }
        if !body.trim().is_empty() {
            if let Some(children) = child_tags(body.trim()) {
                for (key, raw) in children {
                    let raw = raw.strip_prefix('\n').unwrap_or(raw);
                    if args.insert(key.to_string(), tool.value(key, raw)).is_some() {
                        return None;
                    }
                }
            } else {
                let key = tool.free_text_param(&args)?;
                args.insert(key.to_string(), Value::String(body.to_string()));
            }
        }
        tool.accepts(&args).then_some(())?;
        let arguments = serde_json::to_string(&Value::Object(args)).ok()?;
        Some(vec![(tool.name.clone(), arguments)])
    }

    /// Read `body` as JSON call objects, written directly or inside JSON strings, separated
    /// only by JSON punctuation. Stray brackets and commas are skipped.
    fn json_calls(&self, body: &str) -> Option<Vec<RecoveredCall>> {
        let mut calls = Vec::new();
        let mut pos = 0;
        while let Some(ch) = body[pos..].chars().next() {
            if ch == '{' || ch == '"' {
                let mut values =
                    serde_json::Deserializer::from_str(&body[pos..]).into_iter::<Value>();
                if let Some(Ok(value)) = values.next() {
                    self.collect_json_calls(value, &mut calls)?;
                    pos += values.byte_offset();
                    continue;
                }
                if ch == '"' {
                    return None;
                }
            } else if !(ch.is_whitespace() || "[]},:".contains(ch)) {
                return None;
            }
            pos += ch.len_utf8();
        }
        (!calls.is_empty()).then_some(calls)
    }

    fn collect_json_calls(&self, value: Value, calls: &mut Vec<RecoveredCall>) -> Option<()> {
        match value {
            Value::String(s) => self.collect_json_calls(parse_closing_brackets(&s)?, calls),
            Value::Array(items) => items
                .into_iter()
                .try_for_each(|item| self.collect_json_calls(item, calls)),
            Value::Object(obj) => {
                let name = NAME_KEYS.iter().find_map(|k| obj.get(*k)?.as_str())?;
                let tool = self.get(name)?;
                let args = match ARGUMENT_KEYS.iter().find_map(|k| obj.get(*k))? {
                    Value::Object(args) => args.clone(),
                    Value::String(s) => match serde_json::from_str(s).ok()? {
                        Value::Object(args) => args,
                        _ => return None,
                    },
                    _ => return None,
                };
                tool.accepts(&args).then_some(())?;
                calls.push((tool.name.clone(), serde_json::to_string(&args).ok()?));
                Some(())
            }
            _ => None,
        }
    }
}

impl ToolSpec {
    fn param_is_string(&self, key: &str) -> Option<bool> {
        self.params
            .as_ref()?
            .iter()
            .find(|(name, _)| name == key)
            .map(|&(_, is_string)| is_string)
    }

    /// A raw argument as JSON: a string for string parameters, parsed JSON otherwise when it
    /// parses, as the DSML `string="false"` path does.
    fn value(&self, key: &str, raw: &str) -> Value {
        if self.param_is_string(key) == Some(false)
            && let Ok(value) = serde_json::from_str(raw)
        {
            return value;
        }
        Value::String(raw.to_string())
    }

    /// The one required string parameter still missing from `args`, which free text fills.
    fn free_text_param(&self, args: &Map<String, Value>) -> Option<&str> {
        let mut missing = self
            .required
            .iter()
            .filter(|r| !args.contains_key(r.as_str()) && self.param_is_string(r) == Some(true));
        let key = missing.next()?;
        missing.next().is_none().then_some(key.as_str())
    }

    /// Whether `args` uses only declared parameters and has every required one.
    fn accepts(&self, args: &Map<String, Value>) -> bool {
        self.required.iter().all(|r| args.contains_key(r))
            && self.params.as_ref().is_none_or(|params| {
                args.keys()
                    .all(|k| params.iter().any(|(name, _)| name == k))
            })
    }
}

/// The contents of `line` when it is a lone opening tag, such as `read` for `<read>`.
fn opening_tag(line: &str) -> Option<&str> {
    let header = line.trim_end().strip_prefix('<')?.strip_suffix('>')?;
    (header.len() <= MAX_HEADER_LEN && !header.contains(['<', '>'])).then_some(header)
}

/// Parse `text` as JSON, closing any objects and arrays it leaves open. The model has written
/// `"{\"tool\":\"bash\",\"arguments\":{…}"` with the outer object's `}` after the string.
fn parse_closing_brackets(text: &str) -> Option<Value> {
    if let Ok(value) = serde_json::from_str(text) {
        return Some(value);
    }
    let mut open = Vec::new();
    let mut in_string = false;
    let mut escaped = false;
    for ch in text.chars() {
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        match ch {
            '"' => in_string = true,
            '{' => open.push('}'),
            '[' => open.push(']'),
            '}' | ']' if open.pop() != Some(ch) => return None,
            _ => {}
        }
    }
    if in_string || open.is_empty() {
        return None;
    }
    let closed: String = text.chars().chain(open.into_iter().rev()).collect();
    serde_json::from_str(&closed).ok()
}

/// Split the text after an opening tag into the call body and the text after the call.
///
/// The body ends at the tag's own closing tag (`</read>`), or else at the first line that
/// starts with a closing tag from another tool-call format (`</parameter>`). An unclosed call
/// is not recovered, so output cut off at the token limit never becomes a partial call.
fn split_body<'a>(text: &'a str, header: &Header<'_>) -> Option<(&'a str, &'a str)> {
    let own = format!("</{}>", header.ident);
    if let Some(pos) = text.find(&own) {
        return Some((&text[..pos], &text[pos + own.len()..]));
    }
    let tool_name = header.tool.map(|t| t.name.as_str());
    let mut pos = 0;
    while pos < text.len() {
        let line = &text[pos..];
        if let Some(name) = line
            .strip_prefix("</")
            .and_then(|r| r.split_once('>'))
            .map(|(n, _)| n)
            && (FORMAT_CLOSERS.contains(&name) || Some(name) == tool_name)
        {
            return Some((&text[..pos], line));
        }
        pos += line.find('\n')? + 1;
    }
    None
}

/// Read `body` as a sequence of `<key>value</key>` elements separated by whitespace.
fn child_tags(body: &str) -> Option<Vec<(&str, &str)>> {
    let mut children = Vec::new();
    let mut rest = body;
    while !rest.is_empty() {
        let open = rest.strip_prefix('<')?;
        let (key, inner) = open.split_once('>')?;
        if key.is_empty()
            || !key
                .chars()
                .all(|c| c.is_alphanumeric() || c == '_' || c == '-')
        {
            return None;
        }
        let close = format!("</{key}>");
        let end = inner.find(&close)?;
        children.push((key, &inner[..end]));
        rest = inner[end + close.len()..].trim_start();
    }
    Some(children)
}

/// Whether every non-blank line of `text` starts with a tag, like the stray closers the model
/// writes after a plain-text call.
fn only_tag_lines(text: &str) -> bool {
    text.lines().all(|line| {
        let line = line.trim();
        line.is_empty() || line.starts_with('<')
    })
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::ToolCatalog;
    use crate::parser::{DeepSeekV41OutputParser, ParsedEvent};
    use crate::types::{ResponseTool, ResponsesRequest};

    /// Maya C=1, `cron_next` turn 1: tool name as a tag, one child tag per parameter.
    const MAYA_TAGS: &str = include_str!("testdata/maya_tag_per_parameter_calls.txt");
    /// Native C=2, `cron_next` turn 1: calls in broken JSON inside `<bash_k2_INPUT>`.
    const NATIVE_K2: &str = include_str!("testdata/native_bash_k2_input_calls.txt");
    /// Its reasoning, which ended before the visible text.
    const NATIVE_K2_REASONING: &str = "Let me read the task and existing files.";
    /// Maya chat replay of the `cron_next` cut: `<tool call:write path="…">`, the file, junk tags.
    const MAYA_WRITE: &str = include_str!("testdata/maya_tool_call_write.txt");

    /// Pi's `read`, `bash`, `edit` and `write` parameter schemas, as Pi sent them.
    fn pi_tools() -> ToolCatalog {
        let tools: Vec<ResponseTool> = serde_json::from_value(json!([
            {"type": "function", "name": "read", "parameters": {"type": "object", "required": ["path"],
                "properties": {"path": {"type": "string"}, "offset": {"type": "number"}, "limit": {"type": "number"}}}},
            {"type": "function", "name": "bash", "parameters": {"type": "object", "required": ["command"],
                "properties": {"command": {"type": "string"}, "timeout": {"type": "number"}}}},
            {"type": "function", "name": "edit", "parameters": {"type": "object", "required": ["path", "edits"],
                "properties": {"path": {"type": "string"}, "edits": {"type": "array"}}}},
            {"type": "function", "name": "write", "parameters": {"type": "object", "required": ["path", "content"],
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}}}}
        ]))
        .unwrap();
        ToolCatalog::new(&tools)
    }

    /// What a parser emitted: before `finish`, and in total.
    struct Run {
        streamed: Vec<ParsedEvent>,
        all: Vec<ParsedEvent>,
    }

    impl Run {
        fn text(&self) -> String {
            text_of(&self.all)
        }

        fn reasoning(&self) -> String {
            self.all
                .iter()
                .filter_map(|e| match e {
                    ParsedEvent::ReasoningDelta(s) => Some(s.as_str()),
                    _ => None,
                })
                .collect()
        }

        /// Calls as (name, parsed arguments).
        fn calls(&self) -> Vec<(String, Value)> {
            self.all
                .iter()
                .filter_map(|e| match e {
                    ParsedEvent::ToolCall {
                        name, arguments, ..
                    } => Some((name.clone(), serde_json::from_str(arguments).unwrap())),
                    _ => None,
                })
                .collect()
        }
    }

    fn text_of(events: &[ParsedEvent]) -> String {
        events
            .iter()
            .filter_map(|e| match e {
                ParsedEvent::TextDelta(s) => Some(s.as_str()),
                _ => None,
            })
            .collect()
    }

    /// A parser without reasoning, as when thinking is off.
    fn chat(tools: ToolCatalog) -> DeepSeekV41OutputParser {
        DeepSeekV41OutputParser::new(false).with_tool_catalog(tools)
    }

    /// A parser that starts in reasoning, as when thinking is on.
    fn thinking(tools: ToolCatalog) -> DeepSeekV41OutputParser {
        DeepSeekV41OutputParser::new(true).with_tool_catalog(tools)
    }

    const NO_CALLS: Vec<(String, Value)> = Vec::new();

    /// Builds a parser over a tool catalog: [`chat`] or [`thinking`].
    type ParserFor = fn(ToolCatalog) -> DeepSeekV41OutputParser;

    fn run(mut parser: DeepSeekV41OutputParser, chunks: &[&str]) -> Run {
        let mut streamed = Vec::new();
        for chunk in chunks {
            parser.push(chunk, &mut streamed);
        }
        let mut all = streamed.clone();
        parser.finish(&mut all);
        Run { streamed, all }
    }

    fn run_chars(parser: DeepSeekV41OutputParser, text: &str) -> Run {
        let chars: Vec<String> = text.chars().map(String::from).collect();
        let chunks: Vec<&str> = chars.iter().map(String::as_str).collect();
        run(parser, &chunks)
    }

    #[test]
    fn recovers_tag_per_parameter_calls_from_maya() {
        let run = run(chat(pi_tools()), &[MAYA_TAGS]);
        assert_eq!(
            run.text(),
            "I'll start by reading the task and existing code in the specified directory."
        );
        assert_eq!(
            run.calls(),
            vec![
                (
                    "read".to_string(),
                    json!({"path": "/home/will/tmp/agent-coding/2026-12-05-c1-maya/cron_next/TASK.md"})
                ),
                (
                    "bash".to_string(),
                    json!({"command": "find /home/will/tmp/agent-coding/2026-12-05-c1-maya/cron_next -maxdepth 2 -type f | sort"})
                ),
            ]
        );
    }

    #[test]
    fn recovers_json_calls_inside_a_tool_prefixed_tag_from_native() {
        let reply = format!("{NATIVE_K2_REASONING}</think>{NATIVE_K2}");
        let run = run(thinking(pi_tools()), &[&reply]);
        assert_eq!(run.reasoning(), NATIVE_K2_REASONING);
        assert_eq!(
            run.text(),
            "I'll read the task file and inspect the directory."
        );
        let dir = "/home/will/tmp/agent-coding/2026-12-06-c2-native";
        assert_eq!(
            run.calls(),
            vec![
                (
                    "bash".to_string(),
                    json!({"command": format!("ls -la {dir}/cron_next")})
                ),
                (
                    "bash".to_string(),
                    json!({"command": format!("ls -la {dir}")})
                ),
                (
                    "bash".to_string(),
                    json!({"command": format!("cat {dir}/cron_next/TASK.md")})
                ),
            ]
        );
    }

    #[test]
    fn recovers_the_final_write_and_keeps_the_abandoned_attempt_as_text() {
        // The reply writes the file, closes it with stray tags, reasons in prose, then writes a
        // corrected file followed by a run of junk tags. Only the last call runs to the end.
        let run = run(chat(pi_tools()), &[MAYA_WRITE]);
        let text = run.text();
        assert_eq!(text.len(), 9_015, "text byte length");
        assert!(text.starts_with("\n\n<tool call:write path="));
        assert!(text.ends_with("Let's write full corrected code."));
        let calls = run.calls();
        assert_eq!(calls.len(), 1, "one write call");
        let (name, args) = &calls[0];
        assert_eq!(name, "write");
        assert_eq!(
            args["path"],
            "/home/will/tmp/agent-coding/2026-12-05-c1-native/cron_next/cron.py"
        );
        // Oracle computed separately in Python: lines 266 to 473 of the reply, between the
        // second opening tag and the first `</parameter>` line, with the final newline.
        let content = args["content"].as_str().unwrap();
        assert_eq!(content.len(), 6_362, "content byte length");
        assert!(content.starts_with("from datetime import date, datetime, timedelta\n"));
        assert!(content.ends_with("    raise ValueError(\"cron expression can never match\")\n"));
    }

    #[test]
    fn every_split_point_gives_the_same_events_and_leaks_no_call_text() {
        let native = format!("{NATIVE_K2_REASONING}</think>{NATIVE_K2}");
        let cases: [(ParserFor, &str); 2] = [(chat, MAYA_TAGS), (thinking, native.as_str())];
        for (parser, reply) in cases {
            let whole = run(parser(pi_tools()), &[reply]);
            for split in (1..reply.len()).filter(|&i| reply.is_char_boundary(i)) {
                let parts = run(parser(pi_tools()), &[&reply[..split], &reply[split..]]);
                assert_eq!(parts.text(), whole.text(), "text at split {split}");
                assert_eq!(parts.calls(), whole.calls(), "calls at split {split}");
            }
            let chars = run_chars(parser(pi_tools()), reply);
            assert_eq!(chars.text(), whole.text(), "text one char at a time");
            assert_eq!(chars.calls(), whole.calls(), "calls one char at a time");
            assert!(
                !chars.text().contains('<'),
                "no call text reaches the client"
            );
            // The sentence before the call streams before the end, not all at once.
            assert_eq!(
                text_of(&chars.streamed),
                whole.text(),
                "text streamed before finish"
            );
        }
        let write = run(chat(pi_tools()), &[MAYA_WRITE]);
        let chars: Vec<char> = MAYA_WRITE.chars().collect();
        for size in [1, 3, 7, 64] {
            let owned: Vec<String> = chars.chunks(size).map(|c| c.iter().collect()).collect();
            let chunks: Vec<&str> = owned.iter().map(String::as_str).collect();
            let parts = run(chat(pi_tools()), &chunks);
            assert_eq!(parts.calls(), write.calls(), "calls at chunk size {size}");
            assert_eq!(parts.text(), write.text(), "text at chunk size {size}");
        }
    }

    #[test]
    fn look_alike_text_stays_text_exactly() {
        let cases = [
            (
                "fenced example",
                "The read tool looks like this:\n\n\x60\x60\x60xml\n<read>\n<path>a.md</path>\n</read>\n\x60\x60\x60",
            ),
            (
                "prose after the call",
                "<read>\n<path>a.md</path>\n</read>\nThat is how a read call looks.",
            ),
            (
                "inline mention",
                "Use \x60<read>\x60 with a <path> child to read a file.",
            ),
            (
                "undeclared tool",
                "<search>\n<query>cron</query>\n</search>",
            ),
            ("unknown parameter", "<read>\n<file>a.md</file>\n</read>"),
            (
                "missing required parameter",
                "<bash>\n<timeout>5</timeout>\n</bash>",
            ),
            (
                "unclosed call cut off at the token limit",
                "<tool call:write path=\"a.py\">\nprint(1)\n",
            ),
            (
                "call word without a call",
                "<tool_call>\nI would run bash here.\n</tool_call>",
            ),
            ("not a tag", "Steps:\n<- start here\n<= 3 items\ndone"),
            (
                "reply that ends inside an unclosed code block",
                "Example:\n\x60\x60\x60\n<read>\n<path>a.md</path>\n</read>\n",
            ),
            (
                "text after the opening tag",
                "<bash> runs a shell command, as in\n<command>ls</command>\n</bash>",
            ),
        ];
        for (name, text) in cases {
            let whole = run(chat(pi_tools()), &[text]);
            assert_eq!(whole.text(), text, "{name}: text unchanged");
            assert_eq!(whole.calls(), NO_CALLS, "{name}: no calls");
            let chars = run_chars(chat(pi_tools()), text);
            assert_eq!(
                chars.text(),
                text,
                "{name}: text unchanged one char at a time"
            );
            assert_eq!(
                chars.calls(),
                NO_CALLS,
                "{name}: no calls one char at a time"
            );
        }
    }

    #[test]
    fn ordinary_lines_starting_with_a_bracket_are_not_held() {
        let text = "Steps:\n<- start here\nthen continue";
        let run = run_chars(chat(pi_tools()), text);
        assert_eq!(
            text_of(&run.streamed),
            text,
            "all text streamed before finish"
        );
    }

    #[test]
    fn tags_inside_a_code_block_stream_without_holding() {
        let text =
            "Example:\n\x60\x60\x60xml\n<read>\n<path>a.md</path>\n</read>\n\x60\x60\x60\nDone";
        let run = run_chars(chat(pi_tools()), text);
        assert_eq!(
            text_of(&run.streamed),
            text,
            "all text streamed before finish"
        );
    }

    #[test]
    fn calls_inside_reasoning_are_never_recovered() {
        let reasoning = "I could call\n<read>\n<path>a.md</path>\n</read>\n";
        let run = run(thinking(pi_tools()), &[reasoning, "</think>Done."]);
        assert_eq!(run.reasoning(), reasoning);
        assert_eq!(run.text(), "Done.");
        assert_eq!(run.calls(), NO_CALLS);
    }

    #[test]
    fn no_declared_tools_means_no_recovery_and_no_holding() {
        let run = run_chars(chat(ToolCatalog::default()), MAYA_TAGS);
        assert_eq!(run.text(), MAYA_TAGS);
        assert_eq!(run.calls(), NO_CALLS);
        assert_eq!(text_of(&run.streamed), MAYA_TAGS.trim_end_matches('\n'));
    }

    #[test]
    fn tool_choice_none_declares_no_tools() {
        let req: ResponsesRequest = serde_json::from_value(json!({
            "input": "Hi", "tool_choice": "none",
            "tools": [{"type": "function", "name": "read", "parameters": {"type": "object"}}]
        }))
        .unwrap();
        assert!(ToolCatalog::for_request(&req).is_empty());
    }

    #[test]
    fn held_text_before_a_real_dsml_call_is_released_as_text() {
        let reply = "<read>\n<path>a.md</path>\n</read>\nis the wrong format, so:\n\n\
<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"read\">\n\
<｜DSML｜ parameter name=\"path\" string=\"true\">b.md</｜DSML｜ parameter>\n\
</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        let run = run_chars(chat(pi_tools()), reply);
        assert_eq!(
            run.text(),
            "<read>\n<path>a.md</path>\n</read>\nis the wrong format, so:"
        );
        assert_eq!(
            run.calls(),
            vec![("read".to_string(), json!({"path": "b.md"}))]
        );
    }

    #[test]
    fn calls_followed_by_prose_stay_text_and_the_final_call_is_recovered() {
        let reply = "<bash>\n<command>ls</command>\n</bash>\nThat did not run, so:\n\n\
<read>\n<path>a.md</path>\n</read>\n";
        let run = run_chars(chat(pi_tools()), reply);
        assert_eq!(
            run.text(),
            "<bash>\n<command>ls</command>\n</bash>\nThat did not run, so:"
        );
        assert_eq!(
            run.calls(),
            vec![("read".to_string(), json!({"path": "a.md"}))]
        );
    }

    #[test]
    fn a_line_with_text_after_the_tag_does_not_start_a_call() {
        let reply = "<bash> tags appear below.\n<bash>\n<command>ls</command>\n</bash>";
        let run = run_chars(chat(pi_tools()), reply);
        assert_eq!(run.text(), "<bash> tags appear below.");
        assert_eq!(
            run.calls(),
            vec![("bash".to_string(), json!({"command": "ls"}))]
        );
    }

    #[test]
    fn non_string_parameters_are_parsed_as_json() {
        let reply = "<read>\n<path>a.md</path>\n<limit>20</limit>\n</read>";
        let run = run(chat(pi_tools()), &[reply]);
        assert_eq!(
            run.calls(),
            vec![("read".to_string(), json!({"path": "a.md", "limit": 20}))]
        );
    }
}
