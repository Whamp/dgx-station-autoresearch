//! Documented numeric conversions for `ds-frontend`.
//!
//! Image preprocessing moves pixel sizes and patch counts between `u32` image dimensions,
//! `usize` grid sizes and `f64` resize ratios. These values are bounded by the decoded image
//! (`u32` width and height) and by the vision grid (at most
//! `ds41::VISION_MAX_IMAGE_TOKENS` tokens of `VISION_PATCH_SIZE * VISION_DOWNSAMPLE_RATIO`
//! pixels), far below `f64`'s 2^52 exact-integer range.
//!
//! The float-to-int helpers keep Rust's saturating `as` semantics exactly, so the resize
//! arithmetic matches the reference image processor bit for bit. The integer narrowing helper
//! clamps instead of wrapping.

/// Converts a pixel size or patch count to `f64` for resize ratios.
///
/// The values converted here stay far below 2^52, so the conversion is exact.
#[expect(
    clippy::cast_precision_loss,
    clippy::as_conversions,
    reason = "documented conversion: pixel sizes and patch counts stay below 2^52"
)]
#[inline]
pub(crate) fn size_f64(v: usize) -> f64 {
    v as f64
}

/// Converts a float to `usize` with Rust's saturating float-to-int semantics.
///
/// The fraction is truncated toward zero, `NaN` and negative values become `0`, and values
/// above `usize::MAX` saturate. This is exactly what a bare `as usize` does, made explicit.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::as_conversions,
    reason = "documented saturating float-to-int conversion, identical to a bare cast"
)]
#[inline]
pub(crate) fn sat_usize(v: f64) -> usize {
    v as usize
}

/// Converts a float to `u32` with Rust's saturating float-to-int semantics.
///
/// The fraction is truncated toward zero, `NaN` and negative values become `0`, and values
/// above `u32::MAX` saturate. This is exactly what a bare `as u32` does, made explicit.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::as_conversions,
    reason = "documented saturating float-to-int conversion, identical to a bare cast"
)]
#[inline]
pub(crate) fn sat_u32(v: f64) -> u32 {
    v as u32
}

/// Narrows a pixel coordinate or image size into `u32`, clamping at `u32::MAX`.
#[inline]
pub(crate) fn count_u32(v: usize) -> u32 {
    u32::try_from(v).unwrap_or(u32::MAX)
}

/// Widens a `u32` image dimension or token id into `usize`; lossless on this 64-bit host.
#[inline]
pub(crate) fn id_usize(v: u32) -> usize {
    usize::try_from(v).unwrap_or(usize::MAX)
}
