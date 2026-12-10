//! Precision and storage of attention state: compressed KV rows, index keys and the sliding
//! window.
//!
//! DeepSeek-V4.1's reference `inference/model.py` rounds this state before attention reads it.
//! Compressed KV rows become FP4 (E2M1) with an E4M3 scale per 16 values. Index keys, and the
//! indexer queries scored against them, become FP4 with a power-of-two (E8M0) scale per 32
//! values. Sliding-window KV becomes FP8 (E4M3) with a power-of-two scale per 32 values. That
//! rounding is part of the model definition, so the reference format is the native one.

use anyhow::{Result, bail};

/// Environment variable that selects the format.
pub const KV_FORMAT_ENV: &str = "DS_GGUF_KV_FORMAT";

/// How the engine rounds and stores attention state.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub enum KvFormat {
    /// Unrounded BF16 values in BF16 storage: the engine's original path, kept for A/B checks
    /// and for the `DFly2` drafter, which reads BF16 compressed rows.
    Bf16,
    /// Values rounded as the reference rounds them, still stored as BF16. Every rounded value
    /// is exact in BF16, so this isolates the numerics change from the storage change.
    ReferenceBf16,
    /// The reference rounding, with compressed KV rows and index keys stored as their FP4 codes
    /// and scales. Readers decode the same BF16 values `ReferenceBf16` stores. The window ring
    /// stays in rounded BF16. This is the default.
    #[default]
    Packed,
}

/// Bytes of one packed compressed KV row: 256 bytes of E2M1 code pairs, then 32 E4M3 scales.
const PACKED_KV_ROW_BYTES: usize = 288;
/// Bytes of one packed index key row: 64 bytes of E2M1 code pairs, then 4 E8M0 scales.
const PACKED_INDEX_ROW_BYTES: usize = 68;

impl KvFormat {
    /// Reads `DS_GGUF_KV_FORMAT`: `bf16`, `reference-bf16` or `packed`. Unset selects the
    /// default.
    ///
    /// # Errors
    ///
    /// Returns an error for any other value.
    pub fn from_env() -> Result<Self> {
        match std::env::var(KV_FORMAT_ENV) {
            Err(std::env::VarError::NotPresent) => Ok(Self::default()),
            Ok(value) => Self::parse(&value),
            Err(std::env::VarError::NotUnicode(_)) => bail!("{KV_FORMAT_ENV} must be UTF-8"),
        }
    }

    fn parse(value: &str) -> Result<Self> {
        match value {
            "bf16" => Ok(Self::Bf16),
            "reference-bf16" => Ok(Self::ReferenceBf16),
            "packed" => Ok(Self::Packed),
            _ => bail!("{KV_FORMAT_ENV} must be bf16, reference-bf16 or packed, not {value:?}"),
        }
    }

    /// Name used in logs and receipts; `parse` accepts it back.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::ReferenceBf16 => "reference-bf16",
            Self::Packed => "packed",
        }
    }

    /// Whether writers round values to the reference formats.
    #[must_use]
    pub const fn rounds(self) -> bool {
        matches!(self, Self::ReferenceBf16 | Self::Packed)
    }

    /// Whether compressed KV rows and index keys hold packed FP4 codes and scales.
    #[must_use]
    pub const fn packed(self) -> bool {
        matches!(self, Self::Packed)
    }

    /// The `reference_round` argument of the window writer kernels.
    #[must_use]
    pub(crate) const fn kernel_flag(self) -> i32 {
        if self.rounds() { 1 } else { 0 }
    }

    /// The `kv_format` argument of the compressed-row writer: 0 BF16, 1 rounded BF16, 2 packed.
    #[must_use]
    pub(crate) const fn compressed_writer_flag(self) -> i32 {
        match self {
            Self::Bf16 => 0,
            Self::ReferenceBf16 => 1,
            Self::Packed => 2,
        }
    }

    /// The `comp_packed` and `keys_packed` arguments of the attention and indexer readers.
    #[must_use]
    pub(crate) const fn packed_flag(self) -> i32 {
        if self.packed() { 1 } else { 0 }
    }

    /// `u16` words per compressed KV row in host and device storage.
    #[must_use]
    pub const fn compressed_row_words(self) -> usize {
        if self.packed() { PACKED_KV_ROW_BYTES / 2 } else { ds_config::ds41::HEAD_DIM }
    }

    /// `u16` words per index key row in host and device storage.
    #[must_use]
    pub const fn index_row_words(self) -> usize {
        if self.packed() { PACKED_INDEX_ROW_BYTES / 2 } else { ds_config::ds41::INDEX_HEAD_DIM }
    }
}

#[cfg(test)]
mod tests {
    use super::KvFormat;

    #[test]
    fn names_round_trip_through_parse() {
        for format in [KvFormat::Bf16, KvFormat::ReferenceBf16, KvFormat::Packed] {
            assert_eq!(KvFormat::parse(format.name()).ok(), Some(format));
        }
    }

    #[test]
    fn defaults_to_the_packed_reference_format() {
        assert_eq!(KvFormat::default(), KvFormat::Packed);
    }

    #[test]
    fn rejects_unknown_names() {
        assert!(KvFormat::parse("fp4").is_err());
        assert!(KvFormat::parse("").is_err());
    }

    #[test]
    fn only_the_reference_formats_round() {
        assert_eq!(KvFormat::Bf16.kernel_flag(), 0);
        assert_eq!(KvFormat::ReferenceBf16.kernel_flag(), 1);
        assert_eq!(KvFormat::Packed.kernel_flag(), 1);
    }

    #[test]
    fn packed_rows_hold_codes_and_scales() {
        // 512 FP4 values (256 code bytes) and 32 one-byte scales; 128 values and 4 scales.
        assert_eq!(KvFormat::Packed.compressed_row_words() * 2, 256 + 32);
        assert_eq!(KvFormat::Packed.index_row_words() * 2, 64 + 4);
        assert_eq!(KvFormat::ReferenceBf16.compressed_row_words(), 512);
        assert_eq!(KvFormat::ReferenceBf16.index_row_words(), 128);
    }
}
