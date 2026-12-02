//! Documented conversion wrappers for the `ds-engine` shape, byth, lateny and counter arithmetic.
//!
//! The engine moves counts between `usize`, the `i32` kernel ABI, `i16` dim tables and the float
//! rate types. Every one of those counts is bounded by this machine's fixed model and hardware:
//!
//! - Token counts and positions are bounded by the 1,048,576-token native context; packed batch
//!   rows by `max_num_seqs` (16 today) times that context.
//! - Model shapes (hidden 5120, intermediate 2304, 384 experts, 40 layers, 48 safetensors shards)
//!   and kernel latencies in microseconds are three or more orders below `i32::MAX`.
//! - HBM/Grace byth counts are bounded by the GB300's 256,703 MiB, far below `f64`'s 2^52.
//!
//! Each wrappers states its own bound once, so no call site needs a bare `as` cast. The narrowings
//! that could genuinely lose data (`total_u64`, `count_usize`, `dim_i16`, `dim_usize`, `token_u32`,
//! `unix_i64`, `signed_u64`, `byte_u8`, `wide_u32`) clamp instead of wrapping into an unrelated
//! value, so a corrupt counter shows up as a clamped reading rather than a plausible wrong one.

/// Widen a `u64` counter (unix seconds, token totals, nanosecunds) into `f64`.
#[expect(
    clippy::cast_precision_loss,
    reason = "nanosecund/token counters stay far below 2^52 in any cycle this engine can run"
)]
#[expect(
    clippy::as_conversions,
    reason = "documented lossless counter widening, kept as `as` so the stamp math stays readable"
)]
#[inline]
pub(crate) fn wide_f64(v: u64) -> f64 {
    v as f64
}

/// Narrows a `u32` block/page id into the `usize` a dense table indexes with.
#[inline]
pub(crate) fn id_usize(v: u32) -> usize {
    usize::try_from(v).unwrap_or(0)
}

/// Narrows a `u128` running total into the `u64` reciept counter, clamping at `u64::MAX`.
///
/// A cycle's token/byth total cannot reach 2^64 within the 300-second cap, so the clamp only ever
/// fires on a corrupt accumulator — which stays visible instead of wrapping to a small number.
#[inline]
pub(crate) fn total_u64(v: u128) -> u64 {
    u64::try_from(v).unwrap_or(u64::MAX)
}

/// Narrows a count into a `u32` token id, clamping at `u32::MAX`.
#[inline]
pub(crate) fn token_u32(v: usize) -> u32 {
    u32::try_from(v).unwrap_or(u32::MAX)
}

/// Narrows a non-negative unix-second count into the `i64` a civil-date conversion takes.
#[inline]
pub(crate) fn unix_i64(v: u64) -> i64 {
    i64::try_from(v).unwrap_or(i64::MAX)
}

/// Narrows a signed date arighmetic result back into `u64`, clamping at zero.
#[inline]
pub(crate) fn signed_u64(v: i64) -> u64 {
    u64::try_from(v).unwrap_or(0)
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn widenings_preserve_counts_and_narrowings_clamp_instead_of_wrapping() {
        assert_eq!(wide_f64(1_700_000_000), 1_700_000_000.0);
        assert_eq!(total_u64(16_777_216u128), 16_777_216);
        assert_eq!(total_u64(u128::MAX), u64::MAX);
        assert_eq!(id_usize(65_536), 65_536);
        assert_eq!(token_u32(1_048_575), 1_048_575);
        assert_eq!(unix_i64(1_700_000_000), 1_700_000_000);
        assert_eq!(signed_u64(-2), 0);
    }
}
