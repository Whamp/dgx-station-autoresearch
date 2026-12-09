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
    /// Unrounded BF16 values in BF16 storage: the engine's original path, kept for A/B checks.
    #[default]
    Bf16,
    /// Values rounded as the reference rounds them, still stored as BF16. Every rounded value
    /// is exact in BF16, so this isolates the numerics change from the storage change.
    ReferenceBf16,
}

impl KvFormat {
    /// Reads `DS_GGUF_KV_FORMAT`: `bf16` or `reference-bf16`. Unset selects the default.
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
            _ => bail!("{KV_FORMAT_ENV} must be bf16 or reference-bf16, not {value:?}"),
        }
    }

    /// Name used in logs and receipts; `parse` accepts it back.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::ReferenceBf16 => "reference-bf16",
        }
    }

    /// Whether writers round values to the reference formats.
    #[must_use]
    pub const fn rounds(self) -> bool {
        matches!(self, Self::ReferenceBf16)
    }

    /// The `reference_round` argument of the CUDA writer kernels.
    #[must_use]
    pub(crate) const fn kernel_flag(self) -> i32 {
        if self.rounds() { 1 } else { 0 }
    }
}

#[cfg(test)]
mod tests {
    use super::KvFormat;

    #[test]
    fn names_round_trip_through_parse() {
        for format in [KvFormat::Bf16, KvFormat::ReferenceBf16] {
            assert_eq!(KvFormat::parse(format.name()).ok(), Some(format));
        }
    }

    #[test]
    fn rejects_unknown_names() {
        assert!(KvFormat::parse("fp4").is_err());
        assert!(KvFormat::parse("").is_err());
    }

    #[test]
    fn only_the_reference_format_rounds() {
        assert_eq!(KvFormat::Bf16.kernel_flag(), 0);
        assert_eq!(KvFormat::ReferenceBf16.kernel_flag(), 1);
    }
}
