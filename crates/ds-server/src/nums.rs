//! Documented numeric conversions for `ds-server`.

/// Converts a byte count to `f64` for human-readable reports.
///
/// Byte counts on this rig (4 × 24 GiB of VRAM, 123 GiB of host RAM) stay far below 2^52, so
/// the conversion is exact.
#[expect(
    clippy::cast_precision_loss,
    clippy::as_conversions,
    reason = "documented conversion: byte counts converted here stay below 2^52"
)]
#[inline]
pub(crate) fn bytes_f64(v: u64) -> f64 {
    v as f64
}
