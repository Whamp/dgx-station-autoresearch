//! Optional per-turn thinking budget, following Project Maya's rule.
//!
//! A request with a budget of `B` reasoning tokens keeps thinking freely up to `B` tokens.
//! From then on, the first reasoning token that ends a sentence or a line is followed by
//! `</think>`, and the model goes on to its answer or tool call. Reasoning with no such end
//! still closes `THINK_GRACE` (512) tokens later. An output limit of
//! `THINK_TINY_LIMIT` (1,024) tokens or fewer instead lowers the budget, with no grace, so
//! the answer keeps a reserve. These numbers and conditions are Maya's
//! (`serve/server.py`, `lowered_think_budget` and `think_boundary`).
//!
//! The engine forces `</think>` only as the single token of a one-token decode step. The
//! sampled token it replaces has no KV row yet, so the next step reads `</think>` exactly as
//! if the model had sampled it. [`ThinkingCap::emit_limit`] ends every speculative step at
//! or before the token that decides the close, so no forced token ever replaces a token whose
//! KV row was already written.

use std::sync::Arc;

use ds_config::ds41;
use ds_frontend::DeepSeekTokenizer;

/// Tokens past the budget within which the reasoning closes even without a sentence end.
pub const THINK_GRACE: usize = 512;

/// An output limit at or below this many tokens lowers the budget so the answer keeps room.
pub const THINK_TINY_LIMIT: usize = 1024;

/// Preferred answer reserve under a tiny output limit (Maya's `MAYA_GLM_THINK_RESERVE`).
const THINK_RESERVE_FLOOR: usize = 1024;

/// Characters of recent reasoning text kept for the sentence-end check (Maya keeps 16).
const TAIL_CHARS: usize = 16;

/// The `</think>` text, as the scripted mock engine writes it.
pub(crate) const THINK_END_TEXT: &str = "</think>";

/// Reasoning limits of one request, from its budget and its output limit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThinkLimits {
    /// From this many reasoning tokens on, a sentence or line end closes the reasoning.
    pub soft: Option<usize>,
    /// After this many reasoning tokens, the next token is `</think>`.
    pub hard: usize,
}

impl ThinkLimits {
    /// Limits for `budget` reasoning tokens under an output limit of `max_output_tokens`.
    ///
    /// The forced `</think>` counts toward the output limit.
    pub fn new(budget: usize, max_output_tokens: usize) -> Self {
        const FORCED: usize = 1;
        if max_output_tokens <= THINK_TINY_LIMIT {
            let half = (max_output_tokens / 2).max(1);
            let reserve = (max_output_tokens / 4).max(THINK_RESERVE_FLOOR.min(half));
            let room = max_output_tokens.saturating_sub(reserve + FORCED);
            return Self {
                soft: None,
                hard: budget.min(room).max(1),
            };
        }
        let room = max_output_tokens.saturating_sub(budget.saturating_add(FORCED)) / 2;
        match THINK_GRACE.min(room) {
            0 => Self {
                soft: None,
                hard: budget,
            },
            grace => Self {
                soft: Some(budget),
                hard: budget + grace,
            },
        }
    }
}

/// Where a capped sequence stands in its reasoning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ThinkState {
    /// Still reasoning.
    Open,
    /// The budget is spent: the next emitted token must be `</think>`.
    CloseNext,
    /// The reasoning block has ended.
    Closed,
}

/// Tracks one sequence's reasoning against its [`ThinkLimits`].
pub(crate) struct ThinkingCap {
    limits: ThinkLimits,
    max_output_tokens: usize,
    /// Reasoning tokens emitted so far.
    reasoning: usize,
    /// The last characters of the reasoning, kept from one token before the soft limit on.
    tail: String,
    state: ThinkState,
    /// Decodes a token's text for the sentence-end check; without it only `hard` applies.
    tokenizer: Option<Arc<DeepSeekTokenizer>>,
}

impl std::fmt::Debug for ThinkingCap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ThinkingCap")
            .field("limits", &self.limits)
            .field("reasoning", &self.reasoning)
            .field("state", &self.state)
            .finish_non_exhaustive()
    }
}

impl ThinkingCap {
    /// A cap for a request that starts inside its reasoning block.
    pub(crate) fn new(
        budget: usize,
        max_output_tokens: usize,
        tokenizer: Option<Arc<DeepSeekTokenizer>>,
    ) -> Self {
        Self {
            limits: ThinkLimits::new(budget, max_output_tokens),
            max_output_tokens,
            reasoning: 0,
            tail: String::new(),
            state: ThinkState::Open,
            tokenizer,
        }
    }

    /// Reasoning tokens emitted so far.
    pub(crate) fn reasoning_tokens(&self) -> usize {
        self.reasoning
    }

    /// The most tokens the next decode step may emit.
    ///
    /// A step stops at the token whose count or text decides the close, so the close always
    /// falls on the first token of a later step. Values below 2 keep the sequence off the
    /// speculative paths, which need room for at least two tokens.
    pub(crate) fn emit_limit(&self) -> usize {
        match self.state {
            ThinkState::Closed => usize::MAX,
            ThinkState::CloseNext => 1,
            ThinkState::Open => {
                let start = self.limits.soft.unwrap_or(self.limits.hard);
                start.saturating_sub(self.reasoning).max(1)
            }
        }
    }

    /// Whether the first token of a step that emitted `step_len` tokens must become
    /// `</think>`. Returns `true` once, and only for a one-token step.
    pub(crate) fn close_now(&mut self, step_len: usize) -> bool {
        if self.state == ThinkState::CloseNext && step_len == 1 {
            self.state = ThinkState::Closed;
            return true;
        }
        false
    }

    /// Counts one emitted token. `text` is the token's text when the caller has it; otherwise
    /// the tokenizer decodes it when the sentence-end check needs it.
    pub(crate) fn observe(&mut self, token: u32, text: Option<&str>) {
        if self.state == ThinkState::Closed {
            return;
        }
        if token == ds41::THINK_END_TOKEN_ID {
            self.state = ThinkState::Closed;
            return;
        }
        self.reasoning += 1;
        if self.reasoning >= self.limits.hard {
            self.state = ThinkState::CloseNext;
            return;
        }
        let Some(soft) = self.limits.soft else {
            return;
        };
        if self.state != ThinkState::Open || self.reasoning + 1 < soft {
            return;
        }
        if let Some(text) = text {
            self.push_tail(text);
        } else {
            let decoded = self
                .tokenizer
                .as_ref()
                .and_then(|t| t.decode_all(&[token], true).ok())
                .unwrap_or_default();
            self.push_tail(&decoded);
        }
        if self.reasoning >= soft
            && self.reasoning + 1 < self.max_output_tokens
            && ends_sentence_or_line(&self.tail)
        {
            self.state = ThinkState::CloseNext;
        }
    }

    fn push_tail(&mut self, text: &str) {
        self.tail.push_str(text);
        let extra = self.tail.chars().count().saturating_sub(TAIL_CHARS);
        if let Some((cut, _)) = self.tail.char_indices().nth(extra) {
            self.tail.drain(..cut);
        }
    }
}

/// Whether reasoning text ends a line or a sentence: a newline, or `.`, `!` or `?` after
/// something other than a digit or another dot, optionally followed by closing quotes or
/// brackets, or a full-width `。！？`; trailing spaces and tabs are ignored. This is Maya's
/// `think_boundary` pattern `(?:\n|(?<![\d.])[.!?]["')\]]*|[。！？])[ \t]*$`.
pub(crate) fn ends_sentence_or_line(text: &str) -> bool {
    let mut chars = text.trim_end_matches([' ', '\t']).chars().rev();
    let Some(last) = chars.next() else {
        return false;
    };
    if matches!(last, '\n' | '。' | '！' | '？') {
        return true;
    }
    let mut mark = last;
    while matches!(mark, '"' | '\'' | ')' | ']') {
        match chars.next() {
            Some(c) => mark = c,
            None => return false,
        }
    }
    matches!(mark, '.' | '!' | '?') && !chars.next().is_some_and(|c| c.is_numeric() || c == '.')
}

#[cfg(test)]
mod tests {
    use super::*;

    const ANSWER: u32 = 7;
    const WORD: u32 = 11;

    /// A cap that reads token text from the test, not a tokenizer.
    fn cap(budget: usize, max_output_tokens: usize) -> ThinkingCap {
        ThinkingCap::new(budget, max_output_tokens, None)
    }

    #[test]
    fn limits_match_maya_lowered_think_budget() {
        // Expected values worked by hand from Maya's lowered_think_budget(budget, max_new, 1).
        let cases = [
            // Large output limit: soft at the budget, hard 512 tokens later.
            (32_768, 1_048_576, Some(32_768), 32_768 + 512),
            (32_768, 65_536, Some(32_768), 32_768 + 512),
            // Room for only part of the grace: half of what the limit leaves after the budget.
            (2_000, 2_201, Some(2_000), 2_100),
            // No room past the budget: a hard close at the budget itself.
            (4_000, 4_001, None, 4_000),
            (4_000, 2_000, None, 4_000),
            // Tiny limits keep a reserve: max(limit / 4, min(1024, max(1, limit / 2))).
            (32_768, 1_024, None, 1_024 - 512 - 1),
            (100, 1_024, None, 100),
            (32_768, 64, None, 64 - 32 - 1),
            (32_768, 1, None, 1),
            (0, 64, None, 1),
            // Budget zero under a large limit: close at the first sentence end.
            (0, 4_096, Some(0), 512),
        ];
        for (budget, limit, soft, hard) in cases {
            assert_eq!(
                ThinkLimits::new(budget, limit),
                ThinkLimits { soft, hard },
                "budget {budget}, output limit {limit}"
            );
        }
    }

    #[test]
    fn sentence_and_line_ends_match_maya_think_boundary() {
        let ends = [
            "plan the patch.",
            "Done!",
            "is it?",
            "quoted.\"",
            "(see above.)",
            "list.']",
            "next line\n",
            "trailing.  \t",
            "line\n  ",
            "完成。",
            "好！",
            "吗？",
            "e.g.",
            ".",
        ];
        for text in ends {
            assert!(
                ends_sentence_or_line(text),
                "{text:?} ends a sentence or line"
            );
        }
        let open = [
            "",
            "  ",
            "version 3.",
            "wait...",
            "still going",
            "a quote\"",
            "(aside)",
            "完成。)",
            "x = 1.5",
        ];
        for text in open {
            assert!(
                !ends_sentence_or_line(text),
                "{text:?} does not end a sentence"
            );
        }
    }

    #[test]
    fn hard_limit_forces_think_end_after_exactly_hard_reasoning_tokens() {
        // Tiny limit: hard = 1, no soft close.
        let mut c = cap(1, 64);
        assert_eq!(c.emit_limit(), 1);
        assert!(!c.close_now(1));
        c.observe(WORD, Some("Thinking hard"));
        assert_eq!(c.emit_limit(), 1, "the next step must be a one-token step");
        assert!(
            c.close_now(1),
            "the token after the budget becomes </think>"
        );
        c.observe(ds41::THINK_END_TOKEN_ID, None);
        assert_eq!(c.reasoning_tokens(), 1);
        assert_eq!(c.emit_limit(), usize::MAX, "the answer is not limited");
        assert!(!c.close_now(1), "the close happens once");
    }

    #[test]
    fn soft_limit_closes_after_the_first_sentence_end_past_the_budget() {
        let mut c = cap(3, 1_048_576);
        assert_eq!(c.emit_limit(), 3, "speculation may run up to the budget");
        for text in ["One. ", "Two ", "three"] {
            assert!(!c.close_now(1));
            c.observe(WORD, Some(text));
        }
        assert_eq!(c.emit_limit(), 1, "past the budget every token is checked");
        c.observe(WORD, Some(" four"));
        assert!(!c.close_now(1), "no sentence end yet");
        c.observe(WORD, Some("."));
        assert!(
            c.close_now(1),
            "the token after the sentence end becomes </think>"
        );
        assert_eq!(c.reasoning_tokens(), 5);
    }

    #[test]
    fn a_sentence_end_at_the_budget_token_itself_closes() {
        let mut c = cap(2, 1_048_576);
        c.observe(WORD, Some("First"));
        c.observe(WORD, Some(" step.\n"));
        assert!(c.close_now(1));
    }

    #[test]
    fn the_model_closing_its_own_reasoning_ends_the_cap() {
        let mut c = cap(2, 64);
        c.observe(WORD, Some("Short"));
        c.observe(ds41::THINK_END_TOKEN_ID, None);
        c.observe(ANSWER, Some("answer"));
        c.observe(ANSWER, Some("answer"));
        assert!(!c.close_now(1));
        assert_eq!(c.reasoning_tokens(), 1);
        assert_eq!(c.emit_limit(), usize::MAX);
    }

    #[test]
    fn no_soft_close_when_the_answer_would_have_no_room() {
        // Maya closes softly only while len(produced) < max_new - 1.
        let mut c = cap(1, 1_200);
        c.observe(WORD, Some("Ok."));
        assert!(c.close_now(1), "1 + 1 < 1200: closes");
        let mut tight = ThinkingCap {
            max_output_tokens: 2,
            ..cap(1, 1_200)
        };
        tight.observe(WORD, Some("Ok."));
        assert!(!tight.close_now(1), "1 + 1 is not below 2: no soft close");
    }

    #[test]
    fn a_pending_close_waits_for_a_one_token_step() {
        let mut c = cap(1, 64);
        c.observe(WORD, Some("x"));
        assert!(
            !c.close_now(3),
            "a multi-token step must never be rewritten"
        );
        for _ in 0..3 {
            c.observe(WORD, Some("y"));
        }
        assert!(c.close_now(1));
    }

    /// Feeds the cap steps of the sizes `steps` cycles through, each clipped to the cap's
    /// emit limit, with a sentence end on every token in `ends`, like the scheduler does.
    /// Returns the reasoning token count at the close, or `None` if it never closed.
    fn run(budget: usize, limit: usize, steps: &[usize], ends: &[usize]) -> Option<usize> {
        let mut c = cap(budget, limit);
        let mut emitted = 0usize;
        for &want in steps.iter().cycle().take(4 * (budget + THINK_GRACE + 8)) {
            let n = want.min(c.emit_limit()).min(limit - emitted);
            if n == 0 {
                return None;
            }
            let forced = c.close_now(n);
            if forced {
                assert_eq!(n, 1, "a forced </think> replaces only a one-token step");
                return Some(c.reasoning_tokens());
            }
            for _ in 0..n {
                emitted += 1;
                let text = if ends.contains(&(c.reasoning_tokens() + 1)) {
                    "."
                } else {
                    "w"
                };
                c.observe(WORD, Some(text));
            }
        }
        None
    }

    #[test]
    fn every_step_pattern_closes_where_one_token_steps_would() {
        // Exhaustive over small budgets, output limits, step-size patterns (speculation emits
        // up to six tokens a step) and sentence-end positions: the close point never depends
        // on how the steps were sized, and the forced token is always a one-token step.
        let patterns: [&[usize]; 5] = [&[1], &[6], &[2, 5], &[6, 1, 3], &[4]];
        for budget in 0..6 {
            for limit in [8, 40, 2_000, 1_048_576] {
                let end_sets: [&[usize]; 5] = [
                    &[],
                    &[2],
                    &[budget],
                    &[budget + 1],
                    &[budget + 3, budget + 9],
                ];
                for ends in end_sets {
                    let expected = run(budget, limit, &[1], ends);
                    for steps in patterns {
                        assert_eq!(
                            run(budget, limit, steps, ends),
                            expected,
                            "budget {budget}, limit {limit}, steps {steps:?}, ends {ends:?}"
                        );
                    }
                    let ThinkLimits { soft, hard } = ThinkLimits::new(budget, limit);
                    if let Some(at) = expected {
                        assert!(at <= hard, "closed at {at}, past the hard limit {hard}");
                        let first_end = soft
                            .and_then(|s| ends.iter().copied().filter(|&e| e >= s.max(1)).min());
                        let want = first_end
                            .filter(|&e| e + 1 < limit)
                            .map_or(hard, |e| e.min(hard));
                        assert_eq!(at, want, "budget {budget}, limit {limit}, ends {ends:?}");
                    }
                }
            }
        }
    }
}
