//! Documented numeric conversions for `ds-bench`.
//!
//! The benchmark converts token, byte, row and iteration counts between integer widths, to the
//! `i32` CUDA kernel ABI, and to `f64` for rates and reports. These counts are bounded by the
//! 1,048,576-token context, the fixed model shapes and the rig's memory, far below the limits
//! where these conversions could lose information. Narrowing helpers clamp instead of wrapping.

use ds_cuda::DsGgufType;

/// Converts a count to `f64` for rates, means and reports.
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

/// Converts a `u64` counter, byte count or duration in seconds to `f64` for reports.
///
/// These values stay far below 2^52, so the conversion is exact.
#[expect(
    clippy::cast_precision_loss,
    clippy::as_conversions,
    reason = "documented conversion: the values converted here stay below 2^52"
)]
#[inline]
pub(crate) fn u64_f64(v: u64) -> f64 {
    v as f64
}

/// Narrows a `u64` from JSON into `usize`; lossless on this 64-bit host.
#[inline]
pub(crate) fn len_usize(v: u64) -> usize {
    usize::try_from(v).unwrap_or(usize::MAX)
}

/// Widens a `u32` token ID into `usize`; lossless on this 64-bit host.
#[inline]
pub(crate) fn id_usize(v: u32) -> usize {
    usize::try_from(v).unwrap_or(usize::MAX)
}

/// Narrows a row or shape count into the `i32` CUDA kernel ABI, clamping at `i32::MAX`.
#[inline]
pub(crate) fn count_i32(v: usize) -> i32 {
    i32::try_from(v).unwrap_or(i32::MAX)
}

/// Widens a positive `i32` kernel-ABI shape into `usize`, clamping negatives to zero.
#[inline]
pub(crate) fn idx_usize(v: i32) -> usize {
    usize::try_from(v).unwrap_or(0)
}

/// Converts a whole, non-negative `f64` index (the result of `floor` or `ceil` on a position
/// inside a slice) to `usize`.
///
/// The value is a small whole number, so the conversion is exact; `as` saturates out of range.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::as_conversions,
    reason = "documented conversion: whole, non-negative slice indexes far below 2^52"
)]
#[inline]
pub(crate) fn whole_index(v: f64) -> usize {
    v as usize
}

/// Returns the FFI format code of a GGUF block format (its `#[repr(i32)]` discriminant).
#[expect(
    clippy::as_conversions,
    reason = "reads the #[repr(i32)] discriminant that the CUDA kernels take as the format code"
)]
#[inline]
pub(crate) fn gguf_format_code(format: DsGgufType) -> i32 {
    format as i32
}
