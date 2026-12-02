//! Pure `State`/`Event`/`Effect`/`step` machine for `OpenAI` `/v1/responses` SSE streaming.
//!
//! Formally verified against `specs/ResponsesSse.tla` via `everystate`:
//!   - `SingleOpenItem`: `OpenItem` enum makes simultaneous open reasoning + message items
//!     unrepresentable (fixes the legacy dual-open bug when `ReasoningDelta` followed `TextDelta`).
//!   - `AllItemsClosedOnTerminal`: `Finish` atomically closes any open item before emitting the
//!     terminal `response.{completed,incomplete,failed}` event.
//!   - `NoEmitAfterTerminal`: any delta/item event received after terminal is ignored cleanly.
//!   - `IndexAccounting`: monotonic `output_index` with `closed_count + open == next_output_index`.

use ds_frontend::{
    IncompleteDetails, OutputTextPart, ReasoningTextPart, ResponseOutputItem, ResponseUsage,
    ResponsesReasoning, ResponsesResponse,
};
use serde::Serialize;
use serde_json::{Value, json};
use uuid::Uuid;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lifecycle {
    Init,
    Created,
    InProgress,
    Completed,
    Incomplete,
    Failed,
    Done,
}

impl Lifecycle {
    pub fn as_tla_str(self) -> &'static str {
        match self {
            Self::Init => "init",
            Self::Created => "created",
            Self::InProgress => "in_progress",
            Self::Completed => "completed",
            Self::Incomplete => "incomplete",
            Self::Failed => "failed",
            Self::Done => "done",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TerminalStatus {
    Completed,
    Incomplete,
    Failed,
}

impl TerminalStatus {
    pub fn response_status(self) -> &'static str {
        match self {
            Self::Completed => "completed",
            Self::Incomplete => "incomplete",
            Self::Failed => "failed",
        }
    }

    pub fn sse_event_type(self) -> &'static str {
        match self {
            Self::Completed => "response.completed",
            Self::Incomplete => "response.incomplete",
            Self::Failed => "response.failed",
        }
    }

    fn lifecycle(self) -> Lifecycle {
        match self {
            Self::Completed => Lifecycle::Completed,
            Self::Incomplete => Lifecycle::Incomplete,
            Self::Failed => Lifecycle::Failed,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OpenItem {
    None,
    Reasoning {
        output_index: u32,
        item_id: String,
        text: String,
    },
    Message {
        output_index: u32,
        item_id: String,
        text: String,
    },
}

/// Pure input events driving `SseMachine`.
#[derive(Debug, Clone)]
pub enum SseInput {
    EmitCreated,
    EmitInProgress,
    ReasoningDelta(String),
    ReasoningDone,
    TextDelta(String),
    ToolCall {
        call_id: String,
        name: String,
        arguments: String,
    },
    Finish {
        status: TerminalStatus,
        usage: Option<ResponseUsage>,
        incomplete_details: Option<IncompleteDetails>,
        error: Option<Value>,
    },
    EmitDone,
}

/// Pure output effects produced by `SseMachine::step`.
#[derive(Debug, Clone)]
pub enum SseEffect {
    Event {
        event_type: &'static str,
        sequence_number: u64,
        body: Value,
    },
    DoneFrame,
}

#[derive(Serialize)]
pub struct SequencedSsePayload<'a> {
    #[serde(rename = "type")]
    pub event_type: &'static str,
    pub sequence_number: u64,
    #[serde(flatten)]
    pub body: &'a Value,
}

impl SseEffect {
    pub fn serialize_event_data(
        event_type: &'static str,
        sequence_number: u64,
        body: &Value,
    ) -> Result<String, sonic_rs::Error> {
        sonic_rs::to_string(&SequencedSsePayload {
            event_type,
            sequence_number,
            body,
        })
    }
}

pub struct SseMachine {
    response_id: String,
    created_at: u64,
    model: String,
    reasoning_cfg: Option<ResponsesReasoning>,
    lifecycle: Lifecycle,
    open_item: OpenItem,
    output_items: Vec<ResponseOutputItem>,
    final_text: String,
    next_output_index: u32,
    closed_count: u32,
    seq_num: u64,
}

impl SseMachine {
    pub fn new(
        response_id: String,
        created_at: u64,
        model: String,
        reasoning_cfg: Option<ResponsesReasoning>,
    ) -> Self {
        Self {
            response_id,
            created_at,
            model,
            reasoning_cfg,
            lifecycle: Lifecycle::Init,
            open_item: OpenItem::None,
            output_items: Vec::new(),
            final_text: String::new(),
            next_output_index: 0,
            closed_count: 0,
            seq_num: 0,
        }
    }

    pub fn lifecycle(&self) -> Lifecycle {
        self.lifecycle
    }

    pub fn open_item(&self) -> &OpenItem {
        &self.open_item
    }

    pub fn next_output_index(&self) -> u32 {
        self.next_output_index
    }

    pub fn closed_count(&self) -> u32 {
        self.closed_count
    }

    pub fn seq_num(&self) -> u64 {
        self.seq_num
    }

    pub fn final_text(&self) -> &str {
        &self.final_text
    }

    /// Snapshot matching `specs/ResponsesSse.tla` variables for `everystate conform`.
    pub fn conform_state(&self) -> Value {
        json!({
            "lifecycle": self.lifecycle.as_tla_str(),
            "reasoningOpen": matches!(self.open_item, OpenItem::Reasoning { .. }),
            "messageOpen": matches!(self.open_item, OpenItem::Message { .. }),
            "nextIndex": self.next_output_index,
            "closedCount": self.closed_count,
            "seqNum": self.seq_num,
            "emitAfterTerminal": false,
        })
    }

    fn base_resp(
        &self,
        status: &'static str,
        output: Vec<ResponseOutputItem>,
        output_text: String,
        usage: Option<ResponseUsage>,
        incomplete_details: Option<IncompleteDetails>,
        error: Option<Value>,
    ) -> ResponsesResponse {
        ResponsesResponse {
            id: self.response_id.clone(),
            object: "response",
            created_at: self.created_at,
            status,
            model: self.model.clone(),
            output,
            output_text,
            usage,
            reasoning: self.reasoning_cfg.clone(),
            incomplete_details,
            error,
        }
    }

    fn push_event(&mut self, out: &mut Vec<SseEffect>, event_type: &'static str, body: Value) {
        let seq = self.seq_num;
        self.seq_num += 1;
        out.push(SseEffect::Event {
            event_type,
            sequence_number: seq,
            body,
        });
    }

    fn close_open_item(&mut self, out: &mut Vec<SseEffect>) {
        match std::mem::replace(&mut self.open_item, OpenItem::None) {
            OpenItem::None => {}
            OpenItem::Reasoning {
                output_index,
                item_id,
                text,
            } => {
                self.push_event(
                    out,
                    "response.reasoning_text.done",
                    json!({
                        "item_id": item_id,
                        "output_index": output_index,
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
                self.push_event(
                    out,
                    "response.output_item.done",
                    json!({"output_index": output_index, "item": item}),
                );
                self.output_items.push(item);
                self.closed_count += 1;
            }
            OpenItem::Message {
                output_index,
                item_id,
                text,
            } => {
                self.push_event(
                    out,
                    "response.output_text.done",
                    json!({
                        "item_id": item_id,
                        "output_index": output_index,
                        "content_index": 0,
                        "text": text,
                        "logprobs": [],
                    }),
                );
                let part = OutputTextPart::new(text.clone());
                self.push_event(
                    out,
                    "response.content_part.done",
                    json!({
                        "item_id": item_id,
                        "output_index": output_index,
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
                self.push_event(
                    out,
                    "response.output_item.done",
                    json!({"output_index": output_index, "item": item}),
                );
                self.output_items.push(item);
                self.closed_count += 1;
            }
        }
    }

    /// Pure deterministic transition: mutates internal state and returns ordered `SseEffect`s.
    pub fn step(&mut self, input: SseInput) -> Vec<SseEffect> {
        let mut out = Vec::new();
        match input {
            SseInput::EmitCreated => {
                if self.lifecycle != Lifecycle::Init {
                    return out;
                }
                let resp = self.base_resp("in_progress", vec![], String::new(), None, None, None);
                self.push_event(&mut out, "response.created", json!({ "response": resp }));
                self.lifecycle = Lifecycle::Created;
            }
            SseInput::EmitInProgress => {
                if self.lifecycle != Lifecycle::Created {
                    return out;
                }
                let resp = self.base_resp("in_progress", vec![], String::new(), None, None, None);
                self.push_event(
                    &mut out,
                    "response.in_progress",
                    json!({ "response": resp }),
                );
                self.lifecycle = Lifecycle::InProgress;
            }
            SseInput::ReasoningDelta(delta) => {
                if self.lifecycle != Lifecycle::InProgress || delta.is_empty() {
                    return out;
                }
                if !matches!(self.open_item, OpenItem::Reasoning { .. }) {
                    // Enforce `SingleOpenItem`: close any open assistant message first.
                    self.close_open_item(&mut out);
                    let output_index = self.next_output_index;
                    self.next_output_index += 1;
                    let item_id = format!("rs_{}", &Uuid::new_v4().simple().to_string()[..16]);
                    let item = ResponseOutputItem::Reasoning {
                        id: item_id.clone(),
                        status: "in_progress",
                        content: vec![],
                        summary: vec![],
                    };
                    self.push_event(
                        &mut out,
                        "response.output_item.added",
                        json!({"output_index": output_index, "item": item}),
                    );
                    self.open_item = OpenItem::Reasoning {
                        output_index,
                        item_id,
                        text: String::new(),
                    };
                }
                if let OpenItem::Reasoning {
                    output_index,
                    ref item_id,
                    ref mut text,
                } = self.open_item
                {
                    text.push_str(&delta);
                    let iid = item_id.clone();
                    self.push_event(
                        &mut out,
                        "response.reasoning_text.delta",
                        json!({
                            "item_id": iid,
                            "output_index": output_index,
                            "content_index": 0,
                            "delta": delta,
                        }),
                    );
                }
            }
            SseInput::ReasoningDone => {
                if self.lifecycle != Lifecycle::InProgress {
                    return out;
                }
                if matches!(self.open_item, OpenItem::Reasoning { .. }) {
                    self.close_open_item(&mut out);
                }
            }
            SseInput::TextDelta(delta) => {
                if self.lifecycle != Lifecycle::InProgress || delta.is_empty() {
                    return out;
                }
                if !matches!(self.open_item, OpenItem::Message { .. }) {
                    self.close_open_item(&mut out);
                    let output_index = self.next_output_index;
                    self.next_output_index += 1;
                    let item_id = format!("msg_{}", &Uuid::new_v4().simple().to_string()[..16]);
                    let item = ResponseOutputItem::Message {
                        id: item_id.clone(),
                        status: "in_progress",
                        role: "assistant",
                        content: vec![],
                    };
                    self.push_event(
                        &mut out,
                        "response.output_item.added",
                        json!({"output_index": output_index, "item": item}),
                    );
                    self.push_event(
                        &mut out,
                        "response.content_part.added",
                        json!({
                            "item_id": item_id,
                            "output_index": output_index,
                            "content_index": 0,
                            "part": OutputTextPart::new(String::new()),
                        }),
                    );
                    self.open_item = OpenItem::Message {
                        output_index,
                        item_id,
                        text: String::new(),
                    };
                }
                if let OpenItem::Message {
                    output_index,
                    ref item_id,
                    ref mut text,
                } = self.open_item
                {
                    text.push_str(&delta);
                    self.final_text.push_str(&delta);
                    let iid = item_id.clone();
                    self.push_event(
                        &mut out,
                        "response.output_text.delta",
                        json!({
                            "item_id": iid,
                            "output_index": output_index,
                            "content_index": 0,
                            "delta": delta,
                            "logprobs": [],
                        }),
                    );
                }
            }
            SseInput::ToolCall {
                call_id,
                name,
                arguments,
            } => {
                if self.lifecycle != Lifecycle::InProgress {
                    return out;
                }
                self.close_open_item(&mut out);
                let output_index = self.next_output_index;
                self.next_output_index += 1;
                let item_id = format!("fc_{}", &Uuid::new_v4().simple().to_string()[..16]);
                let added = ResponseOutputItem::FunctionCall {
                    id: item_id.clone(),
                    status: "in_progress",
                    call_id: call_id.clone(),
                    name: name.clone(),
                    arguments: String::new(),
                };
                self.push_event(
                    &mut out,
                    "response.output_item.added",
                    json!({"output_index": output_index, "item": added}),
                );
                self.push_event(
                    &mut out,
                    "response.function_call_arguments.delta",
                    json!({
                        "item_id": item_id,
                        "output_index": output_index,
                        "delta": arguments,
                    }),
                );
                self.push_event(
                    &mut out,
                    "response.function_call_arguments.done",
                    json!({
                        "item_id": item_id,
                        "output_index": output_index,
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
                self.push_event(
                    &mut out,
                    "response.output_item.done",
                    json!({"output_index": output_index, "item": done_item}),
                );
                self.output_items.push(done_item);
                self.closed_count += 1;
            }
            SseInput::Finish {
                status,
                usage,
                incomplete_details,
                error,
            } => {
                if self.lifecycle != Lifecycle::InProgress {
                    return out;
                }
                self.close_open_item(&mut out);
                let items = std::mem::take(&mut self.output_items);
                let text = self.final_text.clone();
                let resp = self.base_resp(
                    status.response_status(),
                    items,
                    text,
                    usage,
                    incomplete_details,
                    error,
                );
                self.push_event(&mut out, status.sse_event_type(), json!({ "response": resp }));
                self.lifecycle = status.lifecycle();
            }
            SseInput::EmitDone => {
                if matches!(
                    self.lifecycle,
                    Lifecycle::Completed | Lifecycle::Incomplete | Lifecycle::Failed
                ) {
                    self.lifecycle = Lifecycle::Done;
                    out.push(SseEffect::DoneFrame);
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write as _;

    #[test]
    fn closes_open_message_before_reasoning_and_ignores_post_terminal_deltas() {
        let mut m = SseMachine::new("resp_1".into(), 100, "current".into(), None);
        assert_eq!(m.step(SseInput::EmitCreated).len(), 1);
        assert_eq!(m.step(SseInput::EmitInProgress).len(), 1);

        // Open a message item, then receive ReasoningDelta -> must close message FIRST (SingleOpenItem).
        let e1 = m.step(SseInput::TextDelta("hello".into()));
        assert!(matches!(m.open_item(), OpenItem::Message { output_index: 0, .. }));
        assert_eq!(e1.len(), 3); // item.added, content_part.added, text.delta

        let e2 = m.step(SseInput::ReasoningDelta("hmm".into()));
        assert!(matches!(m.open_item(), OpenItem::Reasoning { output_index: 1, .. }));
        let names: Vec<&str> = e2
            .iter()
            .filter_map(|e| match e {
                SseEffect::Event { event_type, .. } => Some(*event_type),
                SseEffect::DoneFrame => None,
            })
            .collect();
        assert_eq!(
            names,
            vec![
                "response.output_text.done",
                "response.content_part.done",
                "response.output_item.done",
                "response.output_item.added",
                "response.reasoning_text.delta",
            ]
        );
        assert_eq!(m.closed_count(), 1);
        assert_eq!(m.next_output_index(), 2);

        // Finish closes reasoning atomically, then ignores any late delta.
        let ef = m.step(SseInput::Finish {
            status: TerminalStatus::Completed,
            usage: None,
            incomplete_details: None,
            error: None,
        });
        assert_eq!(ef.len(), 3); // reasoning_text.done, output_item.done, response.completed
        assert_eq!(m.open_item(), &OpenItem::None);
        assert_eq!(m.closed_count(), 2);
        assert!(m.step(SseInput::TextDelta("late".into())).is_empty());

        let ed = m.step(SseInput::EmitDone);
        assert!(matches!(ed.as_slice(), [SseEffect::DoneFrame]));
        assert_eq!(m.lifecycle(), Lifecycle::Done);
    }

    #[test]
    fn everystate_conform_responses_sse_trace() {
        let mut m = SseMachine::new("resp_conform".into(), 100, "current".into(), None);
        let mut trace = Vec::new();
        trace.push(json!({ "state": m.conform_state() }));

        let mut record = |action: &str, input: SseInput, m: &mut SseMachine| {
            let _ = m.step(input);
            trace.push(json!({ "action": action, "state": m.conform_state() }));
        };
        record("EmitCreated", SseInput::EmitCreated, &mut m);
        record("EmitInProgress", SseInput::EmitInProgress, &mut m);
        record("ReasoningDelta", SseInput::ReasoningDelta("step1".into()), &mut m);
        record("ReasoningDelta", SseInput::ReasoningDelta("step2".into()), &mut m);
        record("ReasoningDone", SseInput::ReasoningDone, &mut m);
        record("TextDelta", SseInput::TextDelta("hi".into()), &mut m);
        record("TextDelta", SseInput::TextDelta(" there".into()), &mut m);
        record(
            "ToolCall",
            SseInput::ToolCall {
                call_id: "call_1".into(),
                name: "ls".into(),
                arguments: "{}".into(),
            },
            &mut m,
        );
        record("ReasoningDelta", SseInput::ReasoningDelta("after tool".into()), &mut m);
        record(
            "Finish",
            SseInput::Finish {
                status: TerminalStatus::Completed,
                usage: None,
                incomplete_details: None,
                error: None,
            },
            &mut m,
        );
        record("EmitDone", SseInput::EmitDone, &mut m);

        // If `everystate` is installed on PATH, verify conformance against `specs/ResponsesSse.tla`!
        let spec_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../specs/ResponsesSse.tla");
        if spec_path.exists()
            && std::process::Command::new("everystate")
                .arg("--version")
                .output()
                .is_ok()
        {
            let tmp = std::env::temp_dir().join(format!(
                "ds-responses-sse-conform-{}.jsonl",
                std::process::id()
            ));
            {
                let mut f = std::fs::File::create(&tmp).unwrap();
                for line in &trace {
                    writeln!(f, "{line}").unwrap();
                }
            }
            let out = std::process::Command::new("everystate")
                .args(["conform", "-trace"])
                .arg(&tmp)
                .arg(&spec_path)
                .output()
                .expect("run everystate conform");
            let _ = std::fs::remove_file(&tmp);
            assert!(
                out.status.success(),
                "everystate conform failed:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }
}
