//! Documented numeric conversions for the `ds` CLI.
//!
//! The CLI converts token, byte and request counts between integer widths and to `f64` for
//! display. These counts are bounded by the 1,048,576-token context and the rig's memory, far
//! below the limits where these conversions could lose information. Narrowing helpers clamp
//! instead of wrapping.

/// Widens a count into `u64`; lossless on this 64-bit host, clamping only in theory.
#[inline]
pub(crate) fn count_u64(v: usize) -> u64 {
    u64::try_from(v).unwrap_or(u64::MAX)
}

/// Widens a count into `u128`; lossless on this 64-bit host, clamping only in theory.
#[inline]
pub(crate) fn count_u128(v: usize) -> u128 {
    u128::try_from(v).unwrap_or(u128::MAX)
}

/// Narrows a count into `u16` terminal rows or columns, clamping at `u16::MAX`.
#[inline]
pub(crate) fn count_u16(v: usize) -> u16 {
    u16::try_from(v).unwrap_or(u16::MAX)
}

/// Narrows a `u64` from JSON or a counter into `usize`; lossless on this 64-bit host.
#[inline]
pub(crate) fn len_usize(v: u64) -> usize {
    usize::try_from(v).unwrap_or(usize::MAX)
}

/// Converts a count to `f64` for rates and percentages shown to the user.
///
/// Counts on this rig stay far below 2^52, so the conversion is exact.
#[expect(
    clippy::cast_precision_loss,
    clippy::as_conversions,
    reason = "documented conversion: the counts converted here stay below 2^52"
)]
#[inline]
pub(crate) fn count_f64(v: usize) -> f64 {
    v as f64
}

/// Converts a `u64` counter or byte count to `f64` for rates and percentages shown to the user.
///
/// Counters and byte counts on this rig stay far below 2^52, so the conversion is exact.
#[expect(
    clippy::cast_precision_loss,
    clippy::as_conversions,
    reason = "documented conversion: the counters converted here stay below 2^52"
)]
#[inline]
pub(crate) fn u64_f64(v: u64) -> f64 {
    v as f64
}

/// Converts a `u128` running total to `f64` for percentages shown to the user.
///
/// Session totals stay far below 2^52 in practice; above that the result is rounded, which only
/// affects a displayed percentage.
#[expect(
    clippy::cast_precision_loss,
    clippy::as_conversions,
    reason = "documented conversion: display-only percentages of totals far below 2^52"
)]
#[inline]
pub(crate) fn total_f64(v: u128) -> f64 {
    v as f64
}
