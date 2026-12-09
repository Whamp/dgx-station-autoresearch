//! Documented numeric conversions for `ds-cuda`.
//!
//! Each helper wraps one `as` conversion and states why it is exact for the values this crate
//! passes, so call sites stay free of bare casts.

/// Converts a count or index to `f32` for scales and angles.
///
/// The counts converted here (`RoPE` dimensions, positions inside the 1,048,576-token context)
/// stay below 2^24, so the conversion is exact.
#[expect(
    clippy::cast_precision_loss,
    clippy::as_conversions,
    reason = "documented conversion: the counts converted here stay below 2^24"
)]
#[inline]
pub(crate) fn size_f32(v: usize) -> f32 {
    v as f32
}
