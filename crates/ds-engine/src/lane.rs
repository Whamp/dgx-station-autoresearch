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
    /// Advance one pending prompt, alternating short and long work at chunk boundaries.
    Prefill,
    /// Advance ready streams using single-stream, paired speculative, or batched decode.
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

pub(crate) const SHORT_PREFILL_TOKENS: usize = 64;

/// Pick an active slot for a prefill turn. Within each class, finish the most
/// advanced prompt first so its siblings can reuse the resulting snapshot.
pub(crate) fn next_prefill_slot(
    short_next: &mut bool,
    prompts: impl Iterator<Item = (usize, usize)>,
) -> Option<usize> {
    let (index, (done, total)) = prompts
        .enumerate()
        .filter(|(_, (done, total))| done < total)
        .max_by_key(|(_, (done, total))| {
            let short = total - done <= SHORT_PREFILL_TOKENS;
            (short == *short_next, *done)
        })?;
    *short_next = total - done > SHORT_PREFILL_TOKENS;
    Some(index)
}

/// Per-slot sliding-window acceptance gate for paired C=2 DSpark speculation.
///
/// Tracks the last `WINDOW` (6) paired DSpark steps instead of frozen lifetime
/// totals. When a pair's recent acceptance dips below the measured 40% break-even,
/// it pauses for `128` (then `256`) AR tokens before running a 2-step mini-probe,
/// and wakes immediately with a fresh 6-step trial whenever either stream emits
/// `</think>` to enter high-acceptance code or tool output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PairDraftWindow {
    hits: [u8; Self::WINDOW],
    count: u8,
    cursor: u8,
    cooldown: u16,
    next_cooldown: u16,
    probe_left: u8,
}

impl PairDraftWindow {
    pub(crate) const WINDOW: usize = 6;
    pub(crate) const INITIAL_TRIAL: u8 = 6;
    pub(crate) const REPROBE_STEPS: u8 = 2;
    pub(crate) const BASE_COOLDOWN: u16 = 128;
    pub(crate) const MAX_COOLDOWN: u16 = 256;

    pub(crate) const fn new() -> Self {
        Self {
            hits: [0; Self::WINDOW],
            count: 0,
            cursor: 0,
            cooldown: 0,
            next_cooldown: Self::BASE_COOLDOWN,
            probe_left: Self::INITIAL_TRIAL,
        }
    }

    #[inline]
    fn reset_window(&mut self) {
        self.hits = [0; Self::WINDOW];
        self.count = 0;
        self.cursor = 0;
    }

    #[inline]
    fn window_hits(&self) -> usize {
        self.hits[..self.count as usize]
            .iter()
            .map(|&h| usize::from(h))
            .sum()
    }

    /// Record one paired DSpark step's accepted draft count for this slot.
    pub(crate) fn record_step(&mut self, accepted: usize) {
        if self.cooldown > 0 {
            self.cooldown = 0;
            self.reset_window();
        }
        self.hits[self.cursor as usize] = accepted.min(u8::MAX as usize) as u8;
        self.cursor = (self.cursor + 1) % Self::WINDOW as u8;
        self.count = (self.count + 1).min(Self::WINDOW as u8);
        self.probe_left = self.probe_left.saturating_sub(1);
    }

    fn enter_cooldown(&mut self) {
        let cd = self.next_cooldown.max(Self::BASE_COOLDOWN);
        self.cooldown = cd;
        self.next_cooldown = cd.saturating_mul(2).min(Self::MAX_COOLDOWN);
    }

    /// Advance AR cooldown on one pipelined decode token. Returns `true` when
    /// paired speculation should wake immediately (on `</think>` or cooldown expiry).
    pub(crate) fn on_ar_token(&mut self, is_think_end: bool) -> bool {
        if is_think_end {
            let was_paused = self.cooldown > 0;
            self.reset_window();
            self.cooldown = 0;
            self.next_cooldown = Self::BASE_COOLDOWN;
            self.probe_left = Self::INITIAL_TRIAL;
            return was_paused;
        }
        if self.cooldown > 0 {
            self.cooldown -= 1;
            if self.cooldown == 0 {
                self.reset_window();
                self.probe_left = Self::REPROBE_STEPS;
                return true;
            }
        }
        false
    }
}

impl Default for PairDraftWindow {
    fn default() -> Self {
        Self::new()
    }
}

/// Decide whether two active C=2 slots should run paired `M=2` DSpark speculation.
pub(crate) fn pair_draft_pays(pair: [PairDraftWindow; 2]) -> bool {
    pair[0].probe_left > 0
        || pair[1].probe_left > 0
        || (pair[0].cooldown == 0 && pair[1].cooldown == 0)
}

/// Evaluate the two slots' sliding windows after a paired DSpark step and enter
/// cooldown when neither slot is still probing and combined acceptance is `< 40%`.
pub(crate) fn finish_pair_draft_step(
    proposals: usize,
    a: &mut PairDraftWindow,
    b: &mut PairDraftWindow,
) {
    if a.probe_left > 0 || b.probe_left > 0 {
        return;
    }
    let steps = usize::from(a.count) + usize::from(b.count);
    if steps == 0 {
        return;
    }
    let hits = a.window_hits() + b.window_hits();
    if 5 * hits < 2 * proposals * steps {
        a.enter_cooldown();
        b.enter_cooldown();
    } else {
        a.next_cooldown = PairDraftWindow::BASE_COOLDOWN;
        b.next_cooldown = PairDraftWindow::BASE_COOLDOWN;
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

    #[test]
    fn pair_draft_window_tracks_trials_cooldown_reprobe_and_think_end() {
        let mut a = super::PairDraftWindow::new();
        let mut b = super::PairDraftWindow::new();
        // Initial 6-step trial stays enabled even with 0 hits on steps 0..5.
        for _ in 0..5 {
            assert!(super::pair_draft_pays([a, b]));
            a.record_step(1);
            b.record_step(1);
            super::finish_pair_draft_step(5, &mut a, &mut b);
            assert!(super::pair_draft_pays([a, b]));
        }
        // Step 6 finishes with 12/60 = 20% < 40% -> pauses for 128 AR tokens.
        a.record_step(1);
        b.record_step(1);
        super::finish_pair_draft_step(5, &mut a, &mut b);
        assert!(!super::pair_draft_pays([a, b]));

        // 127 AR tokens keep it paused; token 128 wakes for a 2-step mini-probe.
        for _ in 0..127 {
            assert!(!a.on_ar_token(false));
            assert!(!b.on_ar_token(false));
            assert!(!super::pair_draft_pays([a, b]));
        }
        assert!(a.on_ar_token(false));
        assert!(b.on_ar_token(false));
        assert!(super::pair_draft_pays([a, b]));

        // Failing the 2-step mini-probe (2/20 = 10%) backs off to 256 AR tokens.
        a.record_step(0);
        b.record_step(1);
        super::finish_pair_draft_step(5, &mut a, &mut b);
        assert!(super::pair_draft_pays([a, b]), "second mini-probe step still runs");
        a.record_step(1);
        b.record_step(0);
        super::finish_pair_draft_step(5, &mut a, &mut b);
        assert!(!super::pair_draft_pays([a, b]));

        // Emitting </think> wakes immediately with a fresh 6-step trial.
        assert!(a.on_ar_token(true));
        assert!(super::pair_draft_pays([a, b]));
        for _ in 0..6 {
            a.record_step(3);
            b.record_step(2);
            super::finish_pair_draft_step(5, &mut a, &mut b);
        }
        assert!(super::pair_draft_pays([a, b]), "50% post-think acceptance stays enabled");
    }

    #[test]
    fn everystate_conform_prefill_priority() -> anyhow::Result<()> {
        use std::io::Write;

        let mut short_next = true;
        let path =
            std::env::temp_dir().join(format!("ds-prefill-priority-{}.jsonl", std::process::id()));
        let mut trace = std::fs::File::create(&path)?;
        writeln!(
            trace,
            r#"{{"state":{{"shortNext":true,"chosenShort":false}}}}"#
        )?;
        // Completed slots never enter selection. Exactly 64 rows qualify as
        // short. Within one class the larger completed prefix still wins.
        let both = &[(9, 9), (2048, 8192), (1, 65), (7, 72)][..];
        let cases: &[(&[(usize, usize)], usize, bool, bool)] = &[
            (both, 2, true, true),
            (both, 1, true, true),
            (&[(3, 67), (19, 21)], 1, true, false),
            (&[(9, 9), (3, 68)], 1, false, true),
            (both, 2, true, true),
        ];
        for &(prompts, expected, has_short, has_long) in cases {
            let slot = super::next_prefill_slot(&mut short_next, prompts.iter().copied());
            assert_eq!(slot, Some(expected));
            let (done, total) = prompts[expected];
            let chosen_short = total - done <= 64;
            writeln!(
                trace,
                r#"{{"action":"Select","params":[{has_short},{has_long}],"state":{{"shortNext":{short_next},"chosenShort":{chosen_short}}}}}"#
            )?;
        }
        let saved = short_next;
        assert_eq!(
            super::next_prefill_slot(&mut short_next, [(8, 8)].into_iter()),
            None
        );
        assert_eq!(short_next, saved);
        drop(trace);
        let specs = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../specs");
        let output = std::process::Command::new("everystate")
            .arg("conform")
            .arg("-config")
            .arg(specs.join("PrefillPriority.cfg"))
            .arg("-trace")
            .arg(&path)
            .arg(specs.join("PrefillPriority.tla"))
            .output();
        std::fs::remove_file(path)?;
        let output = output?;
        anyhow::ensure!(
            output.status.success(),
            "prefill priority trace diverged: {} {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        Ok(())
    }

    #[test]
    fn everystate_conform_scheduler_lane_trace() {
        use std::io::Write as _;

        let turn_str = |t: Turn| match t {
            Turn::PrefillNext => "prefill",
            Turn::DecodeNext => "decode",
        };
        let lane_str = |l: Lane| match l {
            Lane::Prefill => "prefill",
            Lane::Decode => "decode",
            Lane::Batched => "batched",
        };

        // Drive real `lane::step` across a 2-slot interleaved prefill + decode + abort sequence
        // and verify every state transition conforms to `specs/SchedulerLane.tla`.
        let mut s = State::new();
        let mut lines = vec![format!(
            r#"{{"state":{{"laneTurn":"{}","lastLane":"{}","prefillStreak":0,"dsparkViolation":false}}}}"#,
            turn_str(s.turn),
            lane_str(s.chosen),
        )];
        // Admit slot 1 (leaves laneTurn/lastLane unchanged)
        lines.push(format!(
            r#"{{"action":"Admit","params":[1],"state":{{"laneTurn":"{}","lastLane":"{}"}}}}"#,
            turn_str(s.turn),
            lane_str(s.chosen),
        ));
        // PrefillFinish slot 1 (synced=true)
        s = step(s, ev(true, false));
        assert_eq!(s.chosen, Lane::Prefill);
        lines.push(format!(
            r#"{{"action":"PrefillFinish","params":[1,true],"state":{{"laneTurn":"{}","lastLane":"{}","prefillStreak":0}}}}"#,
            turn_str(s.turn),
            lane_str(s.chosen),
        ));
        // DecodeDsparkB1 slot 1 (only active slot, dsparkSynced=true)
        s = step(s, ev(false, true));
        assert_eq!(s.chosen, Lane::Decode);
        lines.push(format!(
            r#"{{"action":"DecodeDsparkB1","params":[1],"state":{{"laneTurn":"{}","lastLane":"{}","prefillStreak":0,"dsparkViolation":false}}}}"#,
            turn_str(s.turn),
            lane_str(s.chosen),
        ));
        // Admit slot 2 while slot 1 is decoding
        lines.push(format!(
            r#"{{"action":"Admit","params":[2],"state":{{"laneTurn":"{}","lastLane":"{}"}}}}"#,
            turn_str(s.turn),
            lane_str(s.chosen),
        ));
        // Both slots have valid draft seeds after the second prompt finishes.
        s = step(s, ev(true, true));
        assert_eq!(s.chosen, Lane::Prefill);
        lines.push(format!(
            r#"{{"action":"PrefillFinish","params":[2,true],"state":{{"laneTurn":"{}","lastLane":"{}"}}}}"#,
            turn_str(s.turn), lane_str(s.chosen),
        ));
        s = step(s, ev(false, true));
        assert_eq!(s.chosen, Lane::Decode);
        lines.push(format!(
            r#"{{"action":"DecodeDsparkB2","params":[1,2],"state":{{"laneTurn":"{}","lastLane":"{}","dsparkViolation":false}}}}"#,
            turn_str(s.turn), lane_str(s.chosen),
        ));
        // Both target-only rows also write their DSpark seed. After slot 2
        // finishes, slot 1 can resume single-stream verification immediately.
        s = step(s, ev(false, true));
        assert_eq!(s.chosen, Lane::Decode);
        lines.push(r#"{"action":"DecodePipelined","state":{"lastLane":"decode","dsparkViolation":false}}"#.into());
        lines
            .push(r#"{"action":"CompleteDecode","params":[2],"state":{"prefillStreak":0}}"#.into());
        s = step(s, ev(false, true));
        assert_eq!(s.chosen, Lane::Decode);
        lines.push(r#"{"action":"DecodeDsparkB1","params":[1],"state":{"dsparkViolation":false}}"#.into());
        lines.push(r#"{"action":"Admit","params":[2],"state":{"prefillStreak":0}}"#.into());
        // Interleaved: PrefillChunk slot 2 -> yields turn to Decode
        s = step(s, ev(true, true));
        assert_eq!(s.chosen, Lane::Prefill);
        lines.push(format!(
            r#"{{"action":"PrefillChunk","params":[2],"state":{{"laneTurn":"{}","lastLane":"{}","prefillStreak":1}}}}"#,
            turn_str(s.turn),
            lane_str(s.chosen),
        ));
        // Next tick MUST serve DecodeBatched -> resets prefillStreak to 0
        s = step(s, ev(true, true));
        assert_eq!(s.chosen, Lane::Decode);
        lines.push(format!(
            r#"{{"action":"DecodeBatched","state":{{"laneTurn":"{}","lastLane":"{}","prefillStreak":0}}}}"#,
            turn_str(s.turn),
            lane_str(s.chosen),
        ));
        // Abort slot 2 mid-prefill, then complete slot 1
        lines.push(r#"{"action":"AbortSlot","params":[2],"state":{"prefillStreak":0}}"#.into());
        lines.push(r#"{"action":"CompleteDecode","params":[1],"state":{"kvFree":6,"totalReserved":0}}"#.into());

        let spec_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../specs/SchedulerLane.tla");
        if spec_path.exists()
            && std::process::Command::new("everystate")
                .arg("--version")
                .output()
                .is_ok()
        {
            let tmp = std::env::temp_dir().join(format!(
                "ds-scheduler-lane-conform-{}.jsonl",
                std::process::id()
            ));
            {
                let mut f = std::fs::File::create(&tmp).unwrap();
                for l in &lines {
                    writeln!(f, "{l}").unwrap();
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
