//! Explicit lane-selection machine for the continuous-batching scheduler loop.
//!
//! Before this module the scheduler's per-iteration choice between the chunked
//! prefill lane, the decode lane, and the batched mixed step was implicit: a bare
//! `let mut prefill_turn = true` boolean flipped in two separate places ~110 lines
//! apart, read inside a compound condition
//! (`if has_prefill && (!has_decode || prefill_turn)`), while `has_prefill` /
//! `has_decode` were re-derived by four independent scans of `active` and by two
//! `prefill_idx < promt_tokens.len()` filters.
//!
//! The machine below states the same policy in one place: one `State` (which lane
//! ran last), one `Event` (what work exists this iteration), one pure `step`. The
//! chosen lane is part of the returned state, so the transition function keeps the
//! `fn step(State, Event) -> State` shape — no effects are needed because the lane
//! bodies still run their own GPU work in the loop.
//!
//! Behavior is preserved exactly, including the fall-through to the batched mixed
//! step when neither lane has work and the tie rule "decode wins on the iteration
//! after a prefill chunk". See the tests at the bottom.

/// The lane one scheduler iteration runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lane {
    /// One chunked prefill for the sequence furthest into its prompt.
    Prefill,
    /// One decode step (DSpark-5 fast path for a single stream, else batched decode).
    Decode,
    /// Neither lane has work: fall through to the batched mixed `forward_real_step`.
    Batched,
}

/// Which lane gets the tie when both lanes have work.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Turn {
    PrefillNext,
    DecodeNext,
}

/// Everything the machine remembers between iterations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct State {
    pub turn: Turn,
    pub chosen: Lane,
}

impl State {
    /// Initial state of one engine loop: prefill first, nothing chosen yet.
    #[inline]
    pub fn new() -> Self {
        Self {
            turn: Turn::PrefillNext,
            chosen: Lane::Batched,
        }
    }
}

/// What work exists this iteration. Passed in, never read inside `step`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Event {
    pub has_prefill: bool,
    pub has_decode: bool,
}

/// The one atomic scheduling transition: pure, deterministic, no I/O, no clock.
///
/// Ordering: a prefill chunk yields the next iteration to decode (`Turn::DecodeNext`)
/// so a long prompt cannot starve active decodes; a decode step yields back to
/// prefill. An iteration with no work leaves `turn` untouched, so a late arrival
/// keeps the fairness position it had.
pub fn step(state: State, event: Event) -> State {
    if event.has_prefill && (!event.has_decode || state.turn == Turn::PrefillNext) {
        State {
            turn: Turn::DecodeNext,
            chosen: Lane::Prefill,
        }
    } else if event.has_decode {
        State {
            turn: Turn::PrefillNext,
            chosen: Lane::Decode,
        }
    } else {
        State {
            turn: state.turn,
            chosen: Lane::Batched,
        }
    }
}

/// Phase of one sequence, derived from the same two fields the loop already had.
///
/// This replaces four scattered `prefill_idx < promt_tokens.len()` comparisons so
/// "is this request still prefilling?" has one answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeqPhase {
    /// Prompt tokens are still being written into the KV window.
    Prefilling,
    /// Prompt is fully in KV; the sequence is generating.
    Decoding,
}

#[inline]
pub fn seq_phase(prefill_idx: usize, promt_tokens: usize) -> SeqPhase {
    if prefill_idx < promt_tokens {
        SeqPhase::Prefilling
    } else {
        SeqPhase::Decoding
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ev(has_prefill: bool, has_decode: bool) -> Event {
        Event {
            has_prefill,
            has_decode,
        }
    }

    #[test]
    fn new_state_prefills_first() {
        let state = State::new();
        assert_eq!(state.turn, Turn::PrefillNext);
        assert_eq!(state.chosen, Lane::Batched);
    }

    #[test]
    fn prefill_only_work_keeps_prefilling() {
        let mut state = State::new();
        for _ in 0..3 {
            state = step(state, ev(true, false));
            assert_eq!(state.chosen, Lane::Prefill);
        }
        assert_eq!(state.turn, Turn::DecodeNext, "turn is set even with no decoder present");
    }

    #[test]
    fn decode_only_work_keeps_decoding() {
        let mut state = State::new();
        for _ in 0..3 {
            state = step(state, ev(false, true));
            assert_eq!(state.chosen, Lane::Decode);
        }
        assert_eq!(state.turn, Turn::PrefillNext);
    }

    #[test]
    fn both_lanes_alternate_one_prefill_then_one_decode() {
        let mut state = State::new();
        let mut lanes = Vec::new();
        for _ in 0..6 {
            state = step(state, ev(true, true));
            lanes.push(state.chosen);
        }
        assert_eq!(
            lanes,
            vec![
                Lane::Prefill,
                Lane::Decode,
                Lane::Prefill,
                Lane::Decode,
                Lane::Prefill,
                Lane::Decode
            ]
        );
    }

    #[test]
    fn no_work_falls_through_to_the_batched_step_and_keeps_turn() {
        let after_prefill = step(State::new(), ev(true, false));
        let idled = step(after_prefill, ev(false, false));
        assert_eq!(idled.chosen, Lane::Batched);
        assert_eq!(idled.turn, Turn::DecodeNext, "an idle iteration must not steal fairness");

        // A decoder arriving after the idle iteration is served immediately.
        let next = step(idled, ev(true, true));
        assert_eq!(next.chosen, Lane::Decode);
    }

    #[test]
    fn seq_phase_maches_the_loops_previous_predicate() {
        assert_eq!(seq_phase(0, 5), SeqPhase::Prefilling);
        assert_eq!(seq_phase(4, 5), SeqPhase::Prefilling);
        assert_eq!(seq_phase(5, 5), SeqPhase::Decoding);
        assert_eq!(seq_phase(6, 5), SeqPhase::Decoding);
        assert_eq!(seq_phase(0, 0), SeqPhase::Decoding, "an empty prompt decodes immediately");
    }
}
