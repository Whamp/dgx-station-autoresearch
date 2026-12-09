//! Documented numeric conversions for `ds-engine`.
//!
//! The engine moves counts between `usize`, the `i32` CUDA kernel ABI, `u32` token IDs and the
//! float types used for rates and scales. Every such count is bounded by this rig's fixed model
//! and hardware:
//!
//! - Token counts and positions are bounded by the 1,048,576-token native context, and packed
//!   batch rows by the slot count times that context.
//! - Model shapes (hidden 5,120, expert intermediate 2,304, 384 experts, 40 layers) are far
//!   below `i32::MAX`.
//! - Byte counts are bounded by the 4 × 24 GiB of VRAM and 123 GiB of host RAM, far below
//!   `f64`'s 2^52 exact-integer range.
//!
//! Narrowing helpers clamp instead of wrapping, so a corrupt value shows up as a clamped reading
//! rather than a plausible wrong one. Widening helpers to floating point document why the value
//! stays inside the float's exact-integer range.
//!
//! Group-specific helpers added during the lint sweep live in clearly marked sections at the end
//! of this file.

/// Narrows a row, token, byte or shape count into the `i32` CUDA kernel ABI, clamping at
/// `i32::MAX`.
#[inline]
pub(crate) fn count_i32(v: usize) -> i32 {
    i32::try_from(v).unwrap_or(i32::MAX)
}

/// Narrows a count into `u32`, clamping at `u32::MAX`.
#[inline]
pub(crate) fn count_u32(v: usize) -> u32 {
    u32::try_from(v).unwrap_or(u32::MAX)
}

/// Widens a count into `u64`; lossless on this 64-bit host, clamping only in theory.
#[inline]
pub(crate) fn count_u64(v: usize) -> u64 {
    u64::try_from(v).unwrap_or(u64::MAX)
}

/// Narrows a signed kernel-ABI index or count back into `usize`, clamping negatives to zero.
#[inline]
pub(crate) fn idx_usize(v: i32) -> usize {
    usize::try_from(v).unwrap_or(0)
}

/// Widens a `u32` token or block ID into `usize`; lossless on this 64-bit host.
#[inline]
pub(crate) fn id_usize(v: u32) -> usize {
    usize::try_from(v).unwrap_or(usize::MAX)
}

/// Narrows a `u64` counter or byte length into `usize`; lossless on this 64-bit host.
#[inline]
pub(crate) fn len_usize(v: u64) -> usize {
    usize::try_from(v).unwrap_or(usize::MAX)
}

/// Narrows a `u128` running total into `u64`, clamping at `u64::MAX`.
#[inline]
pub(crate) fn total_u64(v: u128) -> u64 {
    u64::try_from(v).unwrap_or(u64::MAX)
}

/// Converts a count to `f32` for scales, rates and ratios.
///
/// Counts that feed `f32` math (shapes, token counts in a step, expert counts) stay below
/// 2^24, so the conversion is exact.
#[expect(
    clippy::cast_precision_loss,
    clippy::as_conversions,
    reason = "documented conversion: the counts converted here stay below 2^24"
)]
#[inline]
pub(crate) fn size_f32(v: usize) -> f32 {
    v as f32
}

/// Converts a count or byte length to `f64` for rates, ratios and reports.
///
/// Byte and token counts on this rig stay far below 2^52, so the conversion is exact.
#[expect(
    clippy::cast_precision_loss,
    clippy::as_conversions,
    reason = "documented conversion: the counts converted here stay below 2^52"
)]
#[inline]
pub(crate) fn size_f64(v: usize) -> f64 {
    v as f64
}

/// Converts a `u64` counter (nanoseconds, bytes, tokens) to `f64` for rates and reports.
#[expect(
    clippy::cast_precision_loss,
    clippy::as_conversions,
    reason = "documented conversion: counters in one process lifetime stay below 2^52"
)]
#[inline]
pub(crate) fn wide_f64(v: u64) -> f64 {
    v as f64
}

/// Converts a non-negative float to `usize` with Rust's saturating float-to-int semantics.
///
/// `NaN` and negative values become `0`; values above `usize::MAX` saturate. This is exactly
/// what a bare `as usize` does, made explicit.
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

// ---- lint group engA ----

/// Narrows an expert slot index into the `i16` slot tables (`hbm_slot_of`,
/// `uva_backing_slot`), clamping at `i16::MAX`.
///
/// Slot indices are bounded by the 384 routed experts plus 16 spare slots per layer.
#[inline]
pub(crate) fn slot_i16(v: usize) -> i16 {
    i16::try_from(v).unwrap_or(i16::MAX)
}

// ---- lint group engB ----

/// Returns the `i32` kernel ABI ID of a native GGUF block format.
///
/// `DsGgufType` is `#[repr(i32)]` and its discriminants are the IDs the CUDA kernels expect.
#[expect(
    clippy::as_conversions,
    reason = "reads the #[repr(i32)] discriminant, which is the kernel ABI ID"
)]
#[inline]
pub(crate) fn gguf_abi_id(format: ds_cuda::DsGgufType) -> i32 {
    format as i32
}

/// Rounds an `f64` to the nearest `f32`, exactly as a bare `as f32` cast does.
#[expect(
    clippy::cast_possible_truncation,
    clippy::as_conversions,
    reason = "documented f64-to-f32 rounding, identical to a bare cast"
)]
#[inline]
pub(crate) fn round_to_f32(v: f64) -> f32 {
    v as f32
}

/// Converts a `u64` below 2^24, such as the top 24 bits of a random word, to `f32`.
///
/// Every integer below 2^24 has an exact `f32` representation.
#[expect(
    clippy::cast_precision_loss,
    clippy::as_conversions,
    reason = "callers pass values below 2^24, which f32 represents exactly"
)]
#[inline]
pub(crate) fn exact_f32_u24(v: u64) -> f32 {
    v as f32
}

// ---- lint group engC ----

/// Returns the `i32` discriminant of a GGUF block format, as the kernel ABI expects.
///
/// `DsGgufType` is a fieldless `#[repr(i32)]` enum, so the cast reads its declared
/// discriminant and cannot lose information.
#[expect(
    clippy::as_conversions,
    reason = "reads the declared discriminant of a fieldless #[repr(i32)] enum"
)]
#[inline]
pub(crate) fn gguf_type_code(t: ds_cuda::DsGgufType) -> i32 {
    t as i32
}

// ---- lint group engD ----

/// Converts a non-negative float to `u64` with Rust's saturating float-to-int semantics.
///
/// `NaN` and negative values become `0`; values above `u64::MAX` saturate. This is exactly
/// what a bare `as u64` does, made explicit.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::as_conversions,
    reason = "documented saturating float-to-int conversion, identical to a bare cast"
)]
#[inline]
pub(crate) fn sat_u64(v: f64) -> u64 {
    v as u64
}
