//! Prompt and decoded-output lookup drafting.
//!
//! A lookup draft copies the tokens that followed the newest earlier occurrence of the
//! stream's last [`ANCHOR_TOKENS`] output tokens. The scheduler verifies the copy with exact
//! one-hot rejection sampling, so the target distribution is preserved. The same rule backs
//! the offline `lookup_sim` simulator in `ds-bench`, which replays recorded agent traffic.

/// Number of trailing output tokens that must match an earlier occurrence.
pub const ANCHOR_TOKENS: usize = 8;
/// Number of trailing prompt tokens searched when the decoded output has no match.
pub const PROMPT_TAIL: usize = 32_768;
/// Number of trailing decoded-output tokens searched first.
pub const DECODED_TAIL: usize = 16_384;

/// Where a lookup draft was copied from.
#[expect(
    clippy::exhaustive_enums,
    reason = "closed set: lookup searches exactly the decoded output and the prompt"
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LookupSource {
    /// The stream's own decoded output, such as reasoning copied into a tool call.
    Decoded,
    /// The prompt, such as file contents copied into an edit.
    Prompt,
}

/// The `K` tokens after the newest occurrence of `recent` inside the last `max_tail` tokens
/// of `haystack` that has a complete `K`-token continuation.
fn tail_continuation<const K: usize>(
    haystack: &[u32],
    recent: &[u32; ANCHOR_TOKENS],
    max_tail: usize,
) -> Option<[u32; K]> {
    let tail = &haystack[haystack.len().saturating_sub(max_tail)..];
    let last = recent[ANCHOR_TOKENS - 1];
    let found = tail
        .windows(ANCHOR_TOKENS + K)
        .rfind(|w| w[ANCHOR_TOKENS - 1] == last && w[..ANCHOR_TOKENS] == recent[..])?;
    found[ANCHOR_TOKENS..].try_into().ok()
}

/// Propose `K` draft tokens for a stream whose newest output tokens are `recent`.
///
/// Searches the decoded output first (which catches reasoning copied into a tool call or an
/// answer), then the prompt tail (which catches file contents copied into an edit). `decoded`
/// holds the output tokens already fed into KV, so it excludes `recent[ANCHOR_TOKENS - 1]`.
/// Returns `None` when neither range holds the anchor with `K` tokens after it.
pub fn continuation<const K: usize>(
    prompt: &[u32],
    decoded: &[u32],
    recent: &[u32; ANCHOR_TOKENS],
) -> Option<([u32; K], LookupSource)> {
    tail_continuation(decoded, recent, DECODED_TAIL)
        .map(|draft| (draft, LookupSource::Decoded))
        .or_else(|| {
            tail_continuation(prompt, recent, PROMPT_TAIL)
                .map(|draft| (draft, LookupSource::Prompt))
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    const ANCHOR: [u32; ANCHOR_TOKENS] = [1, 2, 3, 4, 5, 6, 7, 8];

    fn draft<const K: usize>(
        prompt: &[u32],
        decoded: &[u32],
        recent: &[u32; 8],
    ) -> Option<[u32; K]> {
        continuation::<K>(prompt, decoded, recent).map(|(d, _)| d)
    }

    /// `ANCHOR`, five 10s, `ANCHOR`, five 20s, `ANCHOR`, four 30s.
    fn three_anchor_prompt() -> Vec<u32> {
        let mut prompt = ANCHOR.to_vec();
        prompt.extend([10; 5]);
        prompt.extend(ANCHOR);
        prompt.extend([20; 5]);
        prompt.extend(ANCHOR);
        prompt.extend([30; 4]);
        prompt
    }

    #[test]
    fn uses_the_latest_complete_continuation_in_the_search_range() {
        let mut prompt = three_anchor_prompt();

        // The newest anchor has only four tokens after it, so the middle one wins.
        assert_eq!(draft::<5>(&prompt, &[], &ANCHOR), Some([20; 5]));
        assert_eq!(draft::<5>(&ANCHOR, &[], &ANCHOR), None);
        assert_eq!(draft::<5>(&prompt, &[], &[9; 8]), None);

        // Decoded output takes priority over prompt matches, while a trailing incomplete
        // anchor in decoded output falls back cleanly to the prompt.
        let mut decoded = ANCHOR.to_vec();
        decoded.extend([40; 5]);
        decoded.extend([99; 8]);
        assert_eq!(
            continuation::<5>(&prompt, &decoded, &ANCHOR),
            Some(([40; 5], LookupSource::Decoded))
        );
        assert_eq!(
            continuation::<5>(&prompt, &ANCHOR[..7], &ANCHOR),
            Some(([20; 5], LookupSource::Prompt))
        );

        // Matches beyond 8,192 tokens (up to 32,768) still hit in the prompt tail (appending
        // zeros completes the trailing [30; 4] continuation into [30, 30, 30, 30, 0]), while
        // matches older than 32,768 tokens are outside the bounded scan window.
        prompt.extend(std::iter::repeat_n(0, 12_000));
        assert_eq!(draft::<5>(&prompt, &[], &ANCHOR), Some([30, 30, 30, 30, 0]));
        prompt.extend(std::iter::repeat_n(0, PROMPT_TAIL));
        assert_eq!(draft::<5>(&prompt, &[], &ANCHOR), None);
    }

    #[test]
    fn longer_drafts_need_a_complete_longer_continuation() {
        let prompt = three_anchor_prompt();
        // The newest anchor has four tokens after it, so an eight-token draft comes from the
        // middle anchor: five 20s, then the start of the newest anchor.
        assert_eq!(
            draft::<8>(&prompt, &[], &ANCHOR),
            Some([20, 20, 20, 20, 20, 1, 2, 3])
        );
        // The middle anchor has exactly 17 tokens after it, ending with the four 30s.
        let seventeen = draft::<17>(&prompt, &[], &ANCHOR).map(|d| d[12..].to_vec());
        assert_eq!(seventeen, Some(vec![8, 30, 30, 30, 30]));
        // One more token reaches back to the oldest anchor, followed by five 10s.
        let eighteen = draft::<18>(&prompt, &[], &ANCHOR).map(|d| d[..6].to_vec());
        assert_eq!(eighteen, Some(vec![10, 10, 10, 10, 10, 1]));
        // No anchor has 31 tokens after it.
        assert_eq!(draft::<31>(&prompt, &[], &ANCHOR), None);
    }
}
