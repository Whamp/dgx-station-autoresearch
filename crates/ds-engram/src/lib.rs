//! DeepSeek-V4.1 Engram n-gram hashing and CPU row gathering on server60.
//!
//! The Threadripper PRO 3945WX hashes tokens and gathers NVMe-backed `Q6_K` rows
//! directly from the checkpoint mmap. The 24-thread CPU dequantizes rows to BF16
//! for `engram.wkv` without allocating GPU memory for the tables.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::ErrorKind;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use ds_arena::BumpArena;
use ds_config::{ds41, hw};
use ds_weights::{DType, GgufWeightStore, dequant_q6_k_block};
use half::bf16;
use rayon::prelude::{
    IndexedParallelIterator, IntoParallelRefIterator, IntoParallelRefMutIterator, ParallelIterator,
    ParallelSlice, ParallelSliceMut,
};
use tokenizers::Tokenizer;
use unicode_normalization::UnicodeNormalization;

/// Integer width conversions for ids, lengths and row counts.
///
/// This engine only runs on a 64-bit host, where `usize` and `u64` have the same width, so
/// every conversion here is lossless. The fallbacks saturate instead of wrapping and are
/// unreachable on that host.
mod nums {
    /// Widen a `u32` token id to a `usize` index.
    #[inline]
    pub(crate) fn usize_from_u32(value: u32) -> usize {
        usize::try_from(value).unwrap_or(usize::MAX)
    }

    /// Convert a `u64` row id to a `usize` index.
    #[inline]
    pub(crate) fn usize_from_u64(value: u64) -> usize {
        usize::try_from(value).unwrap_or(usize::MAX)
    }

    /// Convert a `usize` count to `u64`.
    #[inline]
    pub(crate) fn u64_from_usize(value: usize) -> u64 {
        u64::try_from(value).unwrap_or(u64::MAX)
    }

    /// Convert a `usize` count to `i64`.
    #[inline]
    pub(crate) fn i64_from_usize(value: usize) -> i64 {
        i64::try_from(value).unwrap_or(i64::MAX)
    }
}

/// Exact hash multipliers matching `engram.py` (`np.random.default_rng(10007 * layer_id)`)
/// for DeepSeek-V4.1-Flash-1017 (`engram_layer_ids = [1, 14]`, `engram_compressed_vocab_size = 99092`).
pub const ENGRAM_MULTIPLIERS: [[i64; ds41::ENGRAM_MAX_NGRAM_SIZE]; 2] = [
    [
        76_632_096_046_245,
        4_839_876_093_313,
        35_959_672_319_349,
        73_987_337_458_391,
    ],
    [
        67_716_810_739_261,
        51_510_806_800_915,
        30_921_347_202_721,
        82_619_226_485_591,
    ],
];

/// Precomputed 256-entry FP8 E4M3FN -> f32 lookup table.
pub fn fp8_e4m3_to_f32_lut() -> [f32; 256] {
    let mut lut = [0.0f32; 256];
    for (b, slot) in (0..=u8::MAX).zip(lut.iter_mut()) {
        let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
        let exp = i32::from((b >> 3) & 0x0F);
        let mant_bits = b & 0x07;
        let mant = f32::from(mant_bits);
        let val = if exp == 0 {
            // Subnormal: (-1)^s * 2^-6 * (mant / 8)
            sign * (mant / 8.0) * 2.0f32.powi(-6)
        } else if exp == 15 && mant_bits == 7 {
            // NaN in E4M3FN -> treat as 0 for safety
            0.0
        } else {
            // Normal: (-1)^s * 2^(exp - 7) * (1 + mant / 8)
            sign * (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
        };
        *slot = val;
    }
    lut
}

/// Decode UE8M0 scale byte (`float8_e8m0fnu`) to f32 via IEEE-754 exponent shift.
#[expect(
    clippy::inline_always,
    reason = "per-block dequant helper; keep the existing forced inlining on the gather path"
)]
#[inline(always)]
pub fn ue8m0_to_f32(byte: u8) -> f32 {
    if byte == 0xFF {
        0.0
    } else if byte == 0 {
        f32::from_bits(1u32 << 23) * 0.5 // 2^-127
    } else {
        f32::from_bits(u32::from(byte) << 23)
    }
}

fn is_prime(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    if n == 2 || n == 3 {
        return true;
    }
    if n.is_multiple_of(2) || n.is_multiple_of(3) {
        return false;
    }
    let mut i = 5u64;
    while i * i <= n {
        if n.is_multiple_of(i) || n.is_multiple_of(i + 2) {
            return false;
        }
        i += 6;
    }
    true
}

fn find_next_prime(start: u64, seen: &mut HashSet<u64>) -> u64 {
    let mut cand = start + 1;
    while !is_prime(cand) || seen.contains(&cand) {
        cand += 1;
    }
    seen.insert(cand);
    cand
}

/// Prime bucket layout for both Engram layers (1 and 14), 3 n-gram sizes (2,3,4), 8 heads = 24 cols.
#[derive(Debug, Clone)]
pub struct EngramLayout {
    /// `primes[layer_idx][ngram_idx][head]` where `ngram_idx` in `0..3` corresponds to 2/3/4-gram.
    pub primes: [[[u64; ds41::ENGRAM_N_HEADS]; ds41::ENGRAM_MAX_NGRAM_SIZE - 1]; 2],
    /// Cumulative bucket offsets `[layer_idx][col]` for `col` in `0..24`.
    pub offsets: [[u64; ds41::ENGRAM_HASH_COLS]; 2],
    /// Total rows of each layer's Engram table (sum of its 24 prime bucket sizes).
    pub total_rows: [u64; 2],
}

impl EngramLayout {
    /// Build the layout: each column takes the next unused prime above
    /// `ENGRAM_VOCAB_SIZE - 1`, and columns are packed back to back.
    pub fn deepseek_v41() -> Self {
        let mut seen = HashSet::new();
        let mut primes = [[[0u64; ds41::ENGRAM_N_HEADS]; ds41::ENGRAM_MAX_NGRAM_SIZE - 1]; 2];
        let mut offsets = [[0u64; ds41::ENGRAM_HASH_COLS]; 2];
        let mut total_rows = [0u64; 2];

        for l in 0..2 {
            let mut acc = 0u64;
            let mut col = 0usize;
            for ngram_primes in &mut primes[l] {
                let mut cur = nums::u64_from_usize(ds41::ENGRAM_VOCAB_SIZE - 1);
                for prime in ngram_primes.iter_mut() {
                    cur = find_next_prime(cur, &mut seen);
                    *prime = cur;
                    offsets[l][col] = acc;
                    acc += cur;
                    col += 1;
                }
            }
            total_rows[l] = acc;
        }

        Self {
            primes,
            offsets,
            total_rows,
        }
    }
}

/// Normalize one decoded token string identically to `engram.py::build_compressed_token_map`.
fn normalize_engram_token(text: &str) -> String {
    // 1. NFKC -> 2. NFD -> 3. Strip combining marks (Unicode Mn) -> 4. Lowercase
    let mut s = String::with_capacity(text.len());
    for ch in text.nfkc().nfd() {
        // Unicode general category Mn (Nonspacing_Mark): common ranges + combining diacriticals
        if is_combining_mark(ch) {
            continue;
        }
        for lc in ch.to_lowercase() {
            s.push(lc);
        }
    }
    // 5. Collapse [ \t\r\n]+ into a single space
    let mut collapsed = String::with_capacity(s.len());
    let mut in_ws = false;
    for ch in s.chars() {
        if matches!(ch, ' ' | '\t' | '\r' | '\n') {
            if !in_ws {
                collapsed.push(' ');
                in_ws = true;
            }
        } else {
            in_ws = false;
            collapsed.push(ch);
        }
    }
    // 6. Preserve exact single space, otherwise trim leading/trailing whitespace
    if collapsed == " " {
        collapsed
    } else {
        collapsed.trim().to_string()
    }
}

#[inline]
fn is_combining_mark(c: char) -> bool {
    let cp = u32::from(c);
    matches!(
        cp,
        0x0300..=0x036F
            | 0x1AB0..=0x1AFF
            | 0x1DC0..=0x1DFF
            | 0x20D0..=0x20FF
            | 0xFE20..=0xFE2F
    )
}

/// Precomputed 256-entry FP8 E4M3FN -> BF16 bit-pattern lookup table (512 bytes, L1D-pinned).
pub fn fp8_e4m3_to_bf16_bits_lut(f32_lut: &[f32; 256]) -> [u16; 256] {
    let mut lut = [0u16; 256];
    for b in 0..256usize {
        lut[b] = bf16::from_f32(f32_lut[b]).to_bits();
    }
    lut
}

fn prefetch_engram_bytes(bytes: &[u8]) {
    #[cfg(target_arch = "x86_64")]
    {
        use core::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
        for line in bytes.chunks(64) {
            // SAFETY: The cache hint uses a pointer to the first byte of a nonempty slice.
            unsafe { _mm_prefetch::<_MM_HINT_T0>(line.as_ptr().cast()) };
        }
        if let Some(last) = bytes.last() {
            // An unaligned row can end in a cache line that the loop did not cover.
            // SAFETY: `last` borrows a byte of `bytes`, so the pointer is valid; SSE is part of
            // the `x86_64` baseline and a prefetch is only a cache hint.
            unsafe { _mm_prefetch::<_MM_HINT_T0>(std::ptr::from_ref(last).cast()) };
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = bytes;
}

/// Bit-exact FP8 E4M3FN + UE8M0 -> BF16 dequantization for one 32-element block.
///
/// For `s_byte in 10..=245`, multiplying any nonzero FP8 E4M3FN value (exponent in [-9, +8],
/// 3-bit mantissa) by `2^(s_byte - 127)` produces a normal BF16 value with zero mantissa rounding,
/// so adding `(s_byte - 127) << 7` to nonzero BF16 bit patterns is 100% bit-exact to
/// `bf16::from_f32(fp8_lut[w] * ue8m0_to_f32(s_byte))`.
#[inline]
fn dequant_block32(
    w_blk: &[u8],
    s_byte: u8,
    dst_blk: &mut [bf16],
    f32_lut: &[f32; 256],
    bf16_lut: &[u16; 256],
) {
    debug_assert_eq!(w_blk.len(), 32, "FP8 block length");
    debug_assert_eq!(dst_blk.len(), 32, "BF16 block length");

    if (10..=245).contains(&s_byte) {
        let exp_delta = u16::from_ne_bytes(((i16::from(s_byte) - 127) << 7).to_ne_bytes());
        for (dst, &w) in dst_blk.iter_mut().zip(w_blk) {
            let bits = bf16_lut[usize::from(w)];
            *dst = bf16::from_bits(if bits == 0 || bits == 0x8000 {
                bits
            } else {
                bits.wrapping_add(exp_delta)
            });
        }
        return;
    }

    let scale = ue8m0_to_f32(s_byte);
    for (dst, &w) in dst_blk.iter_mut().zip(w_blk) {
        *dst = bf16::from_f32(f32_lut[usize::from(w)] * scale);
    }
}

/// Compressed token lookup table and Engram hasher for DeepSeek-V4.1.
#[derive(Debug)]
pub struct EngramHasher {
    /// Prime bucket layout of both Engram tables.
    pub layout: EngramLayout,
    /// Compressed id of each tokenizer token id.
    pub token_map: Vec<i64>,
    /// Number of distinct compressed ids.
    pub compressed_vocab_size: usize,
    /// Compressed id of the Engram pad token.
    pub pad_compressed_id: i64,
    /// FP8 E4M3FN to `f32` lookup table.
    pub fp8_lut: [f32; 256],
    /// FP8 E4M3FN to BF16 bit-pattern lookup table.
    pub fp8_bf16_lut: [u16; 256],
}

impl EngramHasher {
    /// Load the checkpoint's Engram token map or derive it from a legacy tokenizer.
    ///
    /// # Errors
    /// Returns an error if the checkpoint's Engram geometry or tokenizer is invalid.
    pub fn from_model_dir(model_dir: impl AsRef<Path>) -> Result<Self> {
        let dir = model_dir.as_ref();
        let tokenizer_path = ds_config::resolve_tokenizer_path(dir)?;
        let path = dir.join("maya-ds4/engram.bin");
        match fs::read(&path) {
            Ok(bytes) => Self::from_maya_engram(&bytes)
                .with_context(|| format!("load Engram metadata from {}", path.display())),
            Err(err) if err.kind() == ErrorKind::NotFound => {
                let tokenizer = Tokenizer::from_file(&tokenizer_path).map_err(|err| {
                    anyhow::anyhow!("load tokenizer {}: {err}", tokenizer_path.display())
                })?;
                Ok(Self::from_tokenizer(&tokenizer))
            }
            Err(err) => Err(err).with_context(|| format!("read {}", path.display())),
        }
    }

    fn from_maya_engram(bytes: &[u8]) -> Result<Self> {
        let layout = EngramLayout::deepseek_v41();
        let (header, body) = bytes
            .split_at_checked(28)
            .context("truncated DSE1 Engram header")?;
        let (magic, header) = header.split_at(4);
        ensure!(magic == b"DSE1", "invalid DSE1 Engram magic");
        let dims = [
            ds41::VOCAB_SIZE,
            ds41::ENGRAM_LAYER_IDS.len(),
            ds41::ENGRAM_MAX_NGRAM_SIZE,
            ds41::ENGRAM_N_HEADS,
            ds41::ENGRAM_HEAD_DIM,
        ];
        let mut fields = header
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes);
        ensure!(
            fields
                .by_ref()
                .take(dims.len())
                .map(usize::try_from)
                .eq(dims.map(Ok)),
            "DSE1 Engram dimensions differ from DeepSeek-V4.1"
        );
        let pad = i64::from(fields.next().context("missing DSE1 Engram pad ID")?);
        let (map, geometry) = body
            .split_at_checked(ds41::VOCAB_SIZE * 4)
            .context("truncated DSE1 Engram token map")?;
        let token_map: Vec<_> = map
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&bytes| i64::from(i32::from_le_bytes(bytes)))
            .collect();
        let vocab_size = ds41::ENGRAM_COMPRESSED_VOCAB_SIZE;
        let vocab_limit = i64::try_from(vocab_size)?;
        ensure!(
            token_map.iter().all(|id| (0..vocab_limit).contains(id)),
            "DSE1 Engram token map contains an out-of-range ID"
        );
        ensure!(
            token_map.get(usize::try_from(ds41::ENGRAM_PAD_TOKEN_ID)?) == Some(&pad),
            "DSE1 Engram pad ID differs from its token map"
        );

        let expected = ENGRAM_MULTIPLIERS
            .into_iter()
            .flatten()
            .map(i64::to_le_bytes)
            .chain(
                layout
                    .primes
                    .iter()
                    .flatten()
                    .flatten()
                    .copied()
                    .map(u64::to_le_bytes),
            )
            .chain(
                layout
                    .offsets
                    .iter()
                    .flatten()
                    .copied()
                    .map(u64::to_le_bytes),
            );
        ensure!(
            geometry.iter().copied().eq(expected.flatten()),
            "DSE1 Engram hash geometry differs from DeepSeek-V4.1"
        );
        Ok(Self::with_token_map(layout, token_map, vocab_size, pad))
    }

    /// Build compressed token map directly from `tokenizer.json`.
    pub fn from_tokenizer(tokenizer: &Tokenizer) -> Self {
        let vocab_size = tokenizer.get_vocab_size(true);
        let mut key_to_new: HashMap<String, i64> = HashMap::with_capacity(100_000);
        let mut token_map = vec![0i64; vocab_size];

        for (tid, slot) in (0u32..).zip(token_map.iter_mut()) {
            let decoded = tokenizer.decode(&[tid], false).unwrap_or_default();
            let key = if decoded.contains('\u{FFFD}') {
                tokenizer
                    .id_to_token(tid)
                    .unwrap_or_else(|| decoded.clone())
            } else {
                let norm = normalize_engram_token(&decoded);
                if norm.is_empty() { decoded } else { norm }
            };
            let next_id = nums::i64_from_usize(key_to_new.len());
            let new_id = *key_to_new.entry(key).or_insert(next_id);
            *slot = new_id;
        }

        let compressed_vocab_size = key_to_new.len();
        let pad_compressed_id = token_map
            .get(nums::usize_from_u32(ds41::ENGRAM_PAD_TOKEN_ID))
            .copied()
            .unwrap_or(0);

        Self::with_token_map(
            EngramLayout::deepseek_v41(),
            token_map,
            compressed_vocab_size,
            pad_compressed_id,
        )
    }

    fn with_token_map(
        layout: EngramLayout,
        token_map: Vec<i64>,
        compressed_vocab_size: usize,
        pad_compressed_id: i64,
    ) -> Self {
        let fp8_lut = fp8_e4m3_to_f32_lut();
        let fp8_bf16_lut = fp8_e4m3_to_bf16_bits_lut(&fp8_lut);

        Self {
            layout,
            token_map,
            compressed_vocab_size,
            pad_compressed_id,
            fp8_lut,
            fp8_bf16_lut,
        }
    }

    /// Compressed id of token `tid`, or the pad id for an unknown token.
    #[inline]
    pub fn compress_id(&self, tid: u32) -> i64 {
        self.token_map
            .get(nums::usize_from_u32(tid))
            .copied()
            .unwrap_or(self.pad_compressed_id)
    }

    /// Compressed id of the Engram pad token.
    #[inline]
    pub fn pad_compressed_id(&self) -> i64 {
        self.pad_compressed_id
    }

    /// Compute 24 Engram row indices for a single token given its 3 preceding compressed IDs `[t-3, t-2, t-1]`.
    #[inline]
    pub fn hash_single(&self, layer_idx: usize, history: &[i64; 3], tid: u32, out: &mut [u64; 24]) {
        let mult = &ENGRAM_MULTIPLIERS[layer_idx];
        let primes = &self.layout.primes[layer_idx];
        let offsets = &self.layout.offsets[layer_idx];
        let ring = [self.compress_id(tid), history[2], history[1], history[0]];
        let mut rolling = ring[0].wrapping_mul(mult[0]);
        let mut col = 0usize;
        for ng in 1..ds41::ENGRAM_MAX_NGRAM_SIZE {
            rolling ^= ring[ng].wrapping_mul(mult[ng]);
            let rolling_u = rolling.cast_unsigned();
            for &prime in &primes[ng - 1] {
                out[col] = (rolling_u % prime) + offsets[col];
                col += 1;
            }
        }
    }

    /// Compute `[tokens.len(), 24]` Engram table row indices for one Engram layer (`layer_idx` 0 or 1)
    /// into an arena-backed `Vec<u64, &BumpArena>` (zero global heap allocation!).
    ///
    /// `history` contains the previous up to `ENGRAM_MAX_NGRAM_SIZE - 1` compressed token IDs
    /// immediately preceding `tokens[0]` (padded with `self.pad_compressed_id`).
    pub fn hash_sequence_in<'a>(
        &self,
        layer_idx: usize,
        history: &[i64; ds41::ENGRAM_MAX_NGRAM_SIZE - 1],
        tokens: &[u32],
        arena: &'a BumpArena,
    ) -> Vec<u64, &'a BumpArena> {
        let n = tokens.len();
        let mut out = arena.new_vec_with_capacity(n * ds41::ENGRAM_HASH_COLS);
        let mult = &ENGRAM_MULTIPLIERS[layer_idx];
        let primes = &self.layout.primes[layer_idx];
        let offsets = &self.layout.offsets[layer_idx];

        let mut ring = [self.pad_compressed_id; ds41::ENGRAM_MAX_NGRAM_SIZE];
        // ring[1] = t-1, ring[2] = t-2, ring[3] = t-3
        ring[1] = history[2];
        ring[2] = history[1];
        ring[3] = history[0];

        for &tid in tokens {
            let cid = self
                .token_map
                .get(nums::usize_from_u32(tid))
                .copied()
                .unwrap_or(self.pad_compressed_id);
            ring[0] = cid;

            let mut rolling = ring[0].wrapping_mul(mult[0]);
            let mut col = 0usize;
            for ng in 1..ds41::ENGRAM_MAX_NGRAM_SIZE {
                rolling ^= ring[ng].wrapping_mul(mult[ng]);
                // Python `%` on non-negative int64: `ring[k] >= 0`, `mult[k] > 0`, bounded so product >= 0.
                let rolling_u = rolling.cast_unsigned();
                for &prime in &primes[ng - 1] {
                    let row = (rolling_u % prime) + offsets[col];
                    out.push(row);
                    col += 1;
                }
            }

            // Shift lookback history
            ring[3] = ring[2];
            ring[2] = ring[1];
            ring[1] = ring[0];
        }

        out
    }

    fn dequant_engram_row(&self, table: &EngramTableView<'_>, row_id: u64, dst: &mut [bf16]) {
        if table
            .row_cache
            .as_ref()
            .is_some_and(|cache| cache.copy_row(row_id, dst))
        {
            return;
        }
        self.decode_engram_row(table, row_id, dst);
    }

    fn decode_engram_row(&self, table: &EngramTableView<'_>, row_id: u64, dst: &mut [bf16]) {
        let Some(weight) = table.weight_row(row_id) else {
            dst.fill(bf16::ZERO);
            return;
        };
        if let Some(scales) = table.scales {
            let Some(scale) = engram_row(scales, FP8_SCALES_PER_ROW, row_id) else {
                dst.fill(bf16::ZERO);
                return;
            };
            for ((output, weight), &scale) in dst
                .as_chunks_mut::<{ ds41::FP8_BLOCK_SIZE }>()
                .0
                .iter_mut()
                .zip(weight.as_chunks::<{ ds41::FP8_BLOCK_SIZE }>().0)
                .zip(scale)
            {
                dequant_block32(weight, scale, output, &self.fp8_lut, &self.fp8_bf16_lut);
            }
        } else if let Ok(block) = <&[u8; Q6_K_ROW_BYTES]>::try_from(weight) {
            for (value, f32_value) in dst.iter_mut().zip(dequant_q6_k_block(block)) {
                *value = bf16::from_f32(f32_value);
            }
            if let Some(cache) = &table.row_cache {
                cache.store_row(row_id, dst);
            }
        }
    }

    fn gather_decode_rows(
        &self,
        table: &EngramTableView<'_>,
        rows: &[u64; ds41::ENGRAM_HASH_COLS],
        output: &mut [bf16],
    ) {
        let Some(cache) = &table.row_cache else {
            self.gather_rows_prefetched(table, rows, output);
            return;
        };
        let mut misses = [false; ds41::ENGRAM_HASH_COLS];
        let (output_rows, _) = output.as_chunks_mut::<HEAD_DIM>();
        for ((dst, &row), miss) in output_rows.iter_mut().zip(rows).zip(&mut misses) {
            *miss = !cache.copy_row(row, dst);
        }
        if misses.contains(&true) {
            // Independent rows can fault on different NVMe pages. Keep full
            // cache hits local to the Engram worker and parallelize only misses.
            output
                .par_chunks_exact_mut(HEAD_DIM)
                .zip(rows)
                .zip(misses)
                .filter(|(_, miss)| *miss)
                .for_each(|((dst, &row), _)| self.decode_engram_row(table, row, dst));
        }
    }

    fn gather_rows_prefetched(
        &self,
        table: &EngramTableView<'_>,
        row_ids: &[u64],
        out_bf16: &mut [bf16],
    ) {
        const PREFETCH_DISTANCE: usize = 4;
        for &row in row_ids.iter().take(PREFETCH_DISTANCE) {
            table.prefetch_row(row);
        }
        for (i, (dst, &row)) in out_bf16
            .as_chunks_mut::<HEAD_DIM>()
            .0
            .iter_mut()
            .zip(row_ids)
            .enumerate()
        {
            if let Some(&ahead) = row_ids.get(i + PREFETCH_DISTANCE) {
                table.prefetch_row(ahead);
            }
            self.dequant_engram_row(table, row, dst);
        }
    }

    /// Gather Engram rows from a memory-mapped table into a flat BF16 buffer.
    /// Each row has 256 elements. An out-of-range row ID yields zeros.
    ///
    /// # Errors
    /// Returns an error if the output length does not match the row count.
    pub fn gather_dequant_table_bf16(
        &self,
        table: &EngramTableView<'_>,
        row_ids: &[u64],
        out_bf16: &mut [bf16],
    ) -> Result<()> {
        validate_engram_output(out_bf16, row_ids.len(), HEAD_DIM)?;
        if row_ids.len() < 32 * ds41::ENGRAM_HASH_COLS {
            self.gather_rows_prefetched(table, row_ids, out_bf16);
        } else {
            let rows_per_task = (row_ids.len() / (2 * hw::CPU_THREADS)).max(12);
            out_bf16
                .par_chunks_mut(rows_per_task * HEAD_DIM)
                .zip(row_ids.par_chunks(rows_per_task))
                .for_each(|(dst, rows)| self.gather_rows_prefetched(table, rows, dst));
        }
        Ok(())
    }

    /// Gather and dequantize legacy FP8/UE8M0 rows.
    ///
    /// # Errors
    /// Returns an error if the output length does not match the row count.
    pub fn gather_dequant_bf16(
        &self,
        weight_bytes: &[u8],
        scale_bytes: &[u8],
        row_ids: &[u64],
        out_bf16: &mut [bf16],
    ) -> Result<()> {
        let table = EngramTableView {
            weights: weight_bytes,
            scales: Some(scale_bytes),
            row_cache: None,
        };
        self.gather_dequant_table_bf16(&table, row_ids, out_bf16)
    }

    /// Hash tokens and gather their 24 Engram rows directly into a flat BF16 buffer.
    ///
    /// # Errors
    /// Returns an error for an invalid layer index, history count, or output length.
    pub fn hash_and_gather_table_bf16(
        &self,
        layer_idx: usize,
        token_ids: &[u32],
        engram_histories: &[[i64; 3]],
        table: &EngramTableView<'_>,
        out_bf16: &mut [bf16],
    ) -> Result<()> {
        const COLS: usize = ds41::ENGRAM_HASH_COLS;
        const TOK_ELEMS: usize = COLS * HEAD_DIM;
        let n_tokens = token_ids.len();
        ensure!(
            layer_idx < ds41::ENGRAM_LAYER_IDS.len(),
            "invalid Engram layer index {layer_idx}"
        );
        ensure!(
            engram_histories.len() == n_tokens,
            "engram histories length mismatch: got {}, expected {n_tokens}",
            engram_histories.len()
        );
        validate_engram_output(out_bf16, n_tokens, TOK_ELEMS)?;

        let gather_token = |(i, dst): (usize, &mut [bf16; TOK_ELEMS])| {
            let mut rows = [0; COLS];
            self.hash_single(layer_idx, &engram_histories[i], token_ids[i], &mut rows);
            if n_tokens == 1 {
                self.gather_decode_rows(table, &rows, dst);
            } else {
                self.gather_rows_prefetched(table, &rows, dst);
            }
        };
        match n_tokens {
            0 | 1 => out_bf16
                .as_chunks_mut::<TOK_ELEMS>()
                .0
                .iter_mut()
                .enumerate()
                .for_each(gather_token),
            2..32 => {
                // Expose parallel NVMe page faults for small multi-token batches.
                let mut rows = [[0; COLS]; 31];
                for ((row, history), &token) in rows.iter_mut().zip(engram_histories).zip(token_ids)
                {
                    self.hash_single(layer_idx, history, token, row);
                }
                out_bf16
                    .par_chunks_exact_mut(HEAD_DIM)
                    .zip(rows[..n_tokens].as_flattened().par_iter())
                    .for_each(|(dst, &row)| self.dequant_engram_row(table, row, dst));
            }
            _ => out_bf16
                .as_chunks_mut::<TOK_ELEMS>()
                .0
                .par_iter_mut()
                .with_min_len((n_tokens / (2 * hw::CPU_THREADS)).max(1))
                .enumerate()
                .for_each(gather_token),
        }
        Ok(())
    }

    /// Hash and gather legacy FP8/UE8M0 rows.
    ///
    /// # Errors
    /// Returns an error for an invalid layer index, history count, or output length.
    pub fn hash_and_gather_dequant_bf16(
        &self,
        layer_idx: usize,
        token_ids: &[u32],
        engram_histories: &[[i64; 3]],
        weight_bytes: &[u8],
        scale_bytes: &[u8],
        out_bf16: &mut [bf16],
    ) -> Result<()> {
        let table = EngramTableView {
            weights: weight_bytes,
            scales: Some(scale_bytes),
            row_cache: None,
        };
        self.hash_and_gather_table_bf16(layer_idx, token_ids, engram_histories, &table, out_bf16)
    }
}

const HEAD_DIM: usize = ds41::ENGRAM_HEAD_DIM;
const FP8_SCALES_PER_ROW: usize = HEAD_DIM / ds41::FP8_BLOCK_SIZE;
const Q6_K_ROW_BYTES: usize = DType::Q6_K.block_bytes();

fn validate_engram_output(output: &[bf16], items: usize, width: usize) -> Result<()> {
    ensure!(
        items.checked_mul(width) == Some(output.len()),
        "engram output buffer mismatch: got {} values for {items} items of width {width}",
        output.len()
    );
    Ok(())
}

fn engram_row(bytes: &[u8], row_bytes: usize, row_id: u64) -> Option<&[u8]> {
    let row = usize::try_from(row_id).ok()?;
    let start = row.checked_mul(row_bytes)?;
    let end = start.checked_add(row_bytes)?;
    bytes.get(start..end)
}

/// On-disk format for a 256-element Engram row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum EngramFormat {
    /// GGML `Q6_K` with signed scales inside a 210-byte block.
    Q6K,
    /// Legacy FP8 E4M3 with a separate UE8M0 scale tensor.
    Fp8Block32,
}

// A layer keeps 65,536 entries (32 MiB of BF16 plus row IDs). Shards
// allow parallel prefill gathers. The mmap decode runs outside the lock.
const ENGRAM_CACHE_SHARDS: usize = 256;
const ENGRAM_CACHE_ROWS_PER_SHARD: usize = 256;

#[derive(Debug)]
struct CachedEngramRow {
    id: u64,
    values: [bf16; HEAD_DIM],
}

struct EngramRowCache {
    shards: Box<[std::sync::Mutex<Box<[CachedEngramRow]>>]>,
}

impl std::fmt::Debug for EngramRowCache {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("EngramRowCache")
            .field("shards", &self.shards.len())
            .finish_non_exhaustive()
    }
}

impl EngramRowCache {
    fn new() -> Self {
        let shards = (0..ENGRAM_CACHE_SHARDS)
            .map(|_| {
                let rows = (0..ENGRAM_CACHE_ROWS_PER_SHARD)
                    .map(|_| CachedEngramRow {
                        id: u64::MAX,
                        values: [bf16::ZERO; HEAD_DIM],
                    })
                    .collect();
                std::sync::Mutex::new(rows)
            })
            .collect();
        Self { shards }
    }

    fn with_row<T>(&self, id: u64, access: impl FnOnce(&mut CachedEngramRow) -> T) -> T {
        let index = nums::usize_from_u64(id);
        let shard = index % ENGRAM_CACHE_SHARDS;
        let slot = (index / ENGRAM_CACHE_SHARDS) % ENGRAM_CACHE_ROWS_PER_SHARD;
        let mut rows = self.shards[shard]
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        access(&mut rows[slot])
    }

    fn copy_row(&self, id: u64, dst: &mut [bf16]) -> bool {
        self.with_row(id, |row| {
            if row.id == u64::MAX || row.id != id {
                return false;
            }
            dst.copy_from_slice(&row.values);
            true
        })
    }

    fn store_row(&self, id: u64, values: &[bf16]) {
        self.with_row(id, |row| {
            row.values.copy_from_slice(values);
            row.id = id;
        });
    }
}

/// Borrowed mmap view of one Engram embedding table.
#[derive(Debug)]
pub struct EngramTableView<'a> {
    weights: &'a [u8],
    scales: Option<&'a [u8]>,
    row_cache: Option<EngramRowCache>,
}

impl EngramTableView<'_> {
    /// Return the encoding used by this view's rows.
    pub const fn format(&self) -> EngramFormat {
        if self.scales.is_some() {
            EngramFormat::Fp8Block32
        } else {
            EngramFormat::Q6K
        }
    }

    fn weight_row(&self, row_id: u64) -> Option<&[u8]> {
        let row_bytes = match self.format() {
            EngramFormat::Q6K => Q6_K_ROW_BYTES,
            EngramFormat::Fp8Block32 => HEAD_DIM,
        };
        engram_row(self.weights, row_bytes, row_id)
    }

    fn prefetch_row(&self, row_id: u64) {
        if self.row_cache.is_some() {
            return;
        }
        if let Some(row) = self.weight_row(row_id) {
            prefetch_engram_bytes(row);
        }
        if let Some(scale) = self
            .scales
            .and_then(|bytes| engram_row(bytes, FP8_SCALES_PER_ROW, row_id))
        {
            prefetch_engram_bytes(scale);
        }
    }
}

/// Zero-copy views of the two Engram tables, in layer 1 then layer 14 order.
#[derive(Debug)]
pub struct EngramTables<'a> {
    /// Embedding table views in the same order as `ds41::ENGRAM_LAYER_IDS`.
    pub tables: [EngramTableView<'a>; 2],
}

impl<'a> EngramTables<'a> {
    /// Resolve both Engram tables and validate their encodings and shapes.
    ///
    /// # Errors
    /// Returns an error if either table is missing, unsupported, or has mismatched scales.
    pub fn from_store(store: &'a GgufWeightStore) -> Result<Self> {
        Ok(Self {
            tables: [Self::load_table(store, 0)?, Self::load_table(store, 1)?],
        })
    }

    /// Enable a bounded decoded-row cache for each mapped `Q6_K` table.
    #[must_use]
    pub fn with_row_caches(mut self) -> Self {
        for table in &mut self.tables {
            if table.format() == EngramFormat::Q6K && table.row_cache.is_none() {
                table.row_cache = Some(EngramRowCache::new());
            }
        }
        self
    }

    fn load_table(store: &'a GgufWeightStore, idx: usize) -> Result<EngramTableView<'a>> {
        let layer = ds41::ENGRAM_LAYER_IDS[idx];
        let rows = ds41::ENGRAM_NUM_EMBEDDINGS[idx];
        let mut name = format!("layers.{layer}.engram.embed.weight");
        if store.get_meta(&name).is_none() {
            name = format!("blk.{layer}.engram_embd.weight");
        }
        let meta = store
            .get_meta(&name)
            .with_context(|| format!("missing Engram tensor {name}"))?;
        ensure!(
            meta.shape == [rows, HEAD_DIM],
            "invalid Engram shape for {name}: {:?}",
            meta.shape
        );
        ensure!(
            !meta.big_endian || meta.dtype == DType::F8E4M3,
            "big-endian Q6_K Engram is unsupported"
        );
        let scales = match meta.dtype {
            DType::Q6_K => None,
            DType::F8E4M3 => {
                let scale_name = format!("layers.{layer}.engram.embed.scale");
                let scale_meta = store
                    .get_meta(&scale_name)
                    .with_context(|| format!("missing Engram scale tensor {scale_name}"))?;
                ensure!(
                    scale_meta.dtype == DType::F8E8M0
                        && scale_meta.shape == [rows, FP8_SCALES_PER_ROW],
                    "invalid Engram scale dtype or shape for {scale_name}"
                );
                Some(store.tensor_bytes(&scale_name)?)
            }
            dtype => anyhow::bail!("unsupported Engram dtype {dtype:?} for {name}"),
        };
        Ok(EngramTableView {
            weights: store.tensor_bytes(&name)?,
            scales,
            row_cache: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engram_prime_layout_matches_checkpoint_rows() {
        let layout = EngramLayout::deepseek_v41();
        // Verify exact row counts match DeepSeek-V4.1-Flash-1017 config.json!
        assert_eq!(
            layout.total_rows[0],
            u64::try_from(ds41::ENGRAM_NUM_EMBEDDINGS[0]).unwrap()
        );
        assert_eq!(
            layout.total_rows[1],
            u64::try_from(ds41::ENGRAM_NUM_EMBEDDINGS[1]).unwrap()
        );
    }

    #[test]
    fn dequant_block32_is_bit_exact_for_all_65536_fp8_ue8m0_pairs() {
        let f32_lut = fp8_e4m3_to_f32_lut();
        let bf16_lut = fp8_e4m3_to_bf16_bits_lut(&f32_lut);
        let mut w_blk = [0u8; 32];
        let mut dst_blk = [bf16::ZERO; 32];

        for s_byte in 0u8..=255u8 {
            let scale = ue8m0_to_f32(s_byte);
            for chunk in 0..8u8 {
                for (w, i) in w_blk.iter_mut().zip(0u8..) {
                    *w = chunk * 32 + i;
                }
                dequant_block32(&w_blk, s_byte, &mut dst_blk, &f32_lut, &bf16_lut);
                for (&w, dst) in w_blk.iter().zip(&dst_blk) {
                    let expected = bf16::from_f32(f32_lut[usize::from(w)] * scale);
                    assert_eq!(
                        dst.to_bits(),
                        expected.to_bits(),
                        "mismatch for w={w:#04x}, s={s_byte:#04x}: got {:#06x}, expected {:#06x}",
                        dst.to_bits(),
                        expected.to_bits()
                    );
                }
            }
        }
    }

    fn scalar_q6_k_reference(block: &[u8]) -> [bf16; HEAD_DIM] {
        // GGML's reference loop in Project Maya's ds4_q6k.cuh walks halves and lanes.
        let d = half::f16::from_le_bytes([block[208], block[209]]).to_f32();
        let mut output = [bf16::ZERO; HEAD_DIM];
        for half in 0..2 {
            for lane in 0..32 {
                let lo1 = block[half * 64 + lane];
                let lo2 = block[half * 64 + lane + 32];
                let hi = block[128 + half * 32 + lane];
                let quants = [
                    (lo1 & 15) | ((hi & 3) << 4),
                    (lo2 & 15) | (((hi >> 2) & 3) << 4),
                    (lo1 >> 4) | (((hi >> 4) & 3) << 4),
                    (lo2 >> 4) | ((hi >> 6) << 4),
                ];
                for (quarter, &q) in quants.iter().enumerate() {
                    let scale = f32::from(i8::from_ne_bytes([
                        block[192 + half * 8 + quarter * 2 + lane / 16]
                    ]));
                    output[half * 128 + quarter * 32 + lane] =
                        bf16::from_f32(d * scale * (f32::from(q) - 32.0));
                }
            }
        }
        output
    }

    #[test]
    fn cached_q6_k_rows_match_scalar_bits_after_direct_mapped_collision() {
        let collision = ENGRAM_CACHE_SHARDS * ENGRAM_CACHE_ROWS_PER_SHARD;
        let collision_id = u64::try_from(collision).unwrap();
        let mut weights = vec![0; (collision + 1) * Q6_K_ROW_BYTES];
        let mut first = [0x55; Q6_K_ROW_BYTES];
        let mut second = [0x33; Q6_K_ROW_BYTES];
        first[208..].copy_from_slice(&0x3c00u16.to_le_bytes());
        second[208..].copy_from_slice(&0x3c00u16.to_le_bytes());
        weights[..Q6_K_ROW_BYTES].copy_from_slice(&first);
        weights[collision * Q6_K_ROW_BYTES..].copy_from_slice(&second);
        let table = EngramTableView {
            weights: &weights,
            scales: None,
            row_cache: Some(EngramRowCache::new()),
        };
        let hasher = EngramHasher::with_token_map(EngramLayout::deepseek_v41(), vec![0], 1, 0);
        let mut output = [bf16::ZERO; HEAD_DIM];

        for (id, block) in [(0, first), (0, first), (collision_id, second), (0, first)] {
            hasher
                .gather_dequant_table_bf16(&table, &[id], &mut output)
                .expect("gather cached Q6_K row");
            let expected = scalar_q6_k_reference(&block).map(bf16::to_bits);
            assert_eq!(output.map(bf16::to_bits), expected);
            let cache = table.row_cache.as_ref().expect("row cache enabled");
            output.fill(bf16::ZERO);
            assert!(cache.copy_row(id, &mut output), "cached row {id} present");
            assert_eq!(output.map(bf16::to_bits), expected);
        }
    }

    #[test]
    fn real_q6_k_engram_matches_scalar_gather_across_batch_sizes() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(ds_config::DEFAULT_MODEL_DIR);
        if !dir.exists() {
            return;
        }
        let hasher = EngramHasher::from_model_dir(&dir).expect("load checkpoint Engram token map");
        let store = GgufWeightStore::open(&dir, hw::DEFAULT_HOT_EXPERTS_PER_LAYER)
            .expect("open real Maya pack");
        let tables = EngramTables::from_store(&store)
            .expect("load real Engram tables")
            .with_row_caches();
        let mut arena = BumpArena::new(1024 * 1024);

        for (layer_idx, table) in tables.tables.iter().enumerate() {
            assert_eq!(
                table.format(),
                EngramFormat::Q6K,
                "Engram table {layer_idx}"
            );
            for m in [1usize, 2, 6, 16, 32, 64] {
                let tokens: Vec<_> = (0..m)
                    .map(|i| u32::try_from(i * 131 + 42).expect("test token ID"))
                    .collect();
                let mut histories = Vec::with_capacity(m);
                let mut history = [hasher.pad_compressed_id(); 3];
                for &token in &tokens {
                    histories.push(history);
                    history = [history[1], history[2], hasher.compress_id(token)];
                }
                let row_ids = hasher.hash_sequence_in(layer_idx, &histories[0], &tokens, &arena);
                let expected: Vec<_> = row_ids
                    .iter()
                    .flat_map(|&id| {
                        assert!(
                            id < hasher.layout.total_rows[layer_idx],
                            "hash out of range"
                        );
                        let start =
                            usize::try_from(id).expect("row id fits usize") * Q6_K_ROW_BYTES;
                        scalar_q6_k_reference(&table.weights[start..start + Q6_K_ROW_BYTES])
                    })
                    .map(bf16::to_bits)
                    .collect();
                let mut actual = vec![bf16::ZERO; expected.len()];
                hasher
                    .gather_dequant_table_bf16(table, &row_ids, &mut actual)
                    .expect("gather Q6_K rows");
                assert!(
                    actual
                        .iter()
                        .copied()
                        .map(bf16::to_bits)
                        .eq(expected.iter().copied()),
                    "row gather differed for Engram table {layer_idx}, M={m}"
                );
                actual.fill(bf16::ZERO);
                hasher
                    .hash_and_gather_table_bf16(layer_idx, &tokens, &histories, table, &mut actual)
                    .expect("fused hash and Q6_K gather");
                assert!(
                    actual
                        .iter()
                        .copied()
                        .map(bf16::to_bits)
                        .eq(expected.iter().copied()),
                    "fused gather differed for Engram table {layer_idx}, M={m}"
                );
                drop(row_ids);
                arena.reset();
            }
        }
    }
}
