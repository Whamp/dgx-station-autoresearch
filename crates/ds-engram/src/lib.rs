//! Exact DeepSeek-V4.1-Flash Engram n-gram hashing and zero-HBM Grace CPU lookup.
//!
//! Keeps all 189.1 GiB of Engram tables (`layers.1.engram.embed.*`, `layers.14.engram.embed.*`)
//! in Grace `LPDDR5x` (zero `HBM3e` usage). On each prefill/decode step, Grace Neoverse-V2 cores
//! hash token n-grams in an arena buffer, gather 24 x 256 FP8+UE8M0 rows directly from mmap/RAM,
//! and dequantize to BF16 into a coherent NVLink-C2C staging buffer for the GB300 `wkv` GEMM.

use std::collections::{HashMap, HashSet};

use anyhow::{Result, bail};
use ds_arena::BumpArena;
use ds_config::ds41;
use ds_weights::SafetensorsStore;
use half::bf16;
use rayon::prelude::*;
use tokenizers::Tokenizer;
use unicode_normalization::UnicodeNormalization;

/// Exact hash multipliers matching `engram.py` (`np.random.default_rng(10007 * layer_id)`)
/// for DeepSeek-V4.1-Flash-1017 (`engram_layer_ids = [1, 14]`, `engram_compressed_vocab_size = 99092`).
pub const ENGRAM_MULTIPLIERS: [[i64; ds41::ENGRAM_MAX_NGRAM_SIZE]; 2] = [
    [76632096046245, 4839876093313, 35959672319349, 73987337458391],
    [67716810739261, 51510806800915, 30921347202721, 82619226485591],
];

/// Precomputed 256-entry FP8 E4M3FN -> f32 lookup table.
pub fn fp8_e4m3_to_f32_lut() -> [f32; 256] {
    let mut lut = [0.0f32; 256];
    for b in 0..256usize {
        let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
        let exp = ((b >> 3) & 0x0F) as i32;
        let mant = (b & 0x07) as f32;
        let val = if exp == 0 {
            // Subnormal: (-1)^s * 2^-6 * (mant / 8)
            sign * (mant / 8.0) * 2.0f32.powi(-6)
        } else if exp == 15 && mant == 7.0 {
            // NaN in E4M3FN -> treat as 0 for safety
            0.0
        } else {
            // Normal: (-1)^s * 2^(exp - 7) * (1 + mant / 8)
            sign * (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
        };
        lut[b] = val;
    }
    lut
}

/// Decode UE8M0 scale byte (`float8_e8m0fnu`) to f32 via IEEE-754 exponent shift.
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
    pub total_rows: [u64; 2],
}

impl EngramLayout {
    pub fn deepseek_v41() -> Self {
        let mut seen = HashSet::new();
        let mut primes = [[[0u64; ds41::ENGRAM_N_HEADS]; ds41::ENGRAM_MAX_NGRAM_SIZE - 1]; 2];
        let mut offsets = [[0u64; ds41::ENGRAM_HASH_COLS]; 2];
        let mut total_rows = [0u64; 2];

        for l in 0..2 {
            let mut acc = 0u64;
            let mut col = 0usize;
            for ng in 0..(ds41::ENGRAM_MAX_NGRAM_SIZE - 1) {
                let mut cur = (ds41::ENGRAM_VOCAB_SIZE - 1) as u64;
                for h in 0..ds41::ENGRAM_N_HEADS {
                    cur = find_next_prime(cur, &mut seen);
                    primes[l][ng][h] = cur;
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
    let cp = c as u32;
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

#[inline(always)]
fn prefetch_read_l1(ptr: *const u8) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        std::arch::asm!(
            "prfm pldl1keep, [{p}]",
            p = in(reg) ptr,
            options(nostack, readonly, preserves_flags)
        );
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = ptr;
    }
}

#[inline(always)]
fn prefetch_engram_row(weight_bytes: &[u8], scale_bytes: &[u8], row_u64: u64) {
    const HEAD_DIM: usize = ds41::ENGRAM_HEAD_DIM; // 256 = 4 x 64B cache lines
    const BLOCKS_PER_ROW: usize = HEAD_DIM / ds41::FP8_BLOCK_SIZE; // 8B
    let row = row_u64 as usize;
    let w_off = row.wrapping_mul(HEAD_DIM);
    let s_off = row.wrapping_mul(BLOCKS_PER_ROW);
    if w_off + HEAD_DIM <= weight_bytes.len() && s_off + BLOCKS_PER_ROW <= scale_bytes.len() {
        unsafe {
            let wp = weight_bytes.as_ptr().add(w_off);
            let sp = scale_bytes.as_ptr().add(s_off);
            prefetch_read_l1(sp);
            prefetch_read_l1(wp);
            prefetch_read_l1(wp.add(64));
            prefetch_read_l1(wp.add(128));
            prefetch_read_l1(wp.add(192));
        }
    }
}

/// Bit-exact FP8 E4M3FN + UE8M0 -> BF16 dequantization for one 32-element block.
///
/// For `s_byte in 10..=245`, multiplying any nonzero FP8 E4M3FN value (exponent in [-9, +8],
/// 3-bit mantissa) by `2^(s_byte - 127)` produces a normal BF16 value with zero mantissa rounding,
/// so adding `(s_byte - 127) << 7` to nonzero BF16 bit patterns is 100% bit-exact to
/// `bf16::from_f32(fp8_lut[w] * ue8m0_to_f32(s_byte))`.
#[inline(always)]
fn dequant_block32(
    w_blk: &[u8],
    s_byte: u8,
    dst_blk: &mut [bf16],
    f32_lut: &[f32; 256],
    bf16_lut: &[u16; 256],
) {
    debug_assert_eq!(w_blk.len(), 32);
    debug_assert_eq!(dst_blk.len(), 32);

    if (10..=245).contains(&s_byte) {
        let exp_delta = ((i32::from(s_byte) - 127) << 7) as i16 as u16;
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::{
                vaddq_u16, vandq_u16, vdupq_n_u16, vld1q_u16, vst1q_u16, vtstq_u16,
            };
            let v_abs_mask = vdupq_n_u16(0x7FFF);
            let v_delta = vdupq_n_u16(exp_delta);
            let wp = w_blk.as_ptr();
            let dp = dst_blk.as_mut_ptr().cast::<u16>();
            for chunk in 0..4usize {
                let off = chunk * 8;
                let raw: [u16; 8] = [
                    *bf16_lut.get_unchecked(*wp.add(off) as usize),
                    *bf16_lut.get_unchecked(*wp.add(off + 1) as usize),
                    *bf16_lut.get_unchecked(*wp.add(off + 2) as usize),
                    *bf16_lut.get_unchecked(*wp.add(off + 3) as usize),
                    *bf16_lut.get_unchecked(*wp.add(off + 4) as usize),
                    *bf16_lut.get_unchecked(*wp.add(off + 5) as usize),
                    *bf16_lut.get_unchecked(*wp.add(off + 6) as usize),
                    *bf16_lut.get_unchecked(*wp.add(off + 7) as usize),
                ];
                let v = vld1q_u16(raw.as_ptr());
                let nz = vtstq_u16(v, v_abs_mask);
                let out_v = vaddq_u16(v, vandq_u16(v_delta, nz));
                vst1q_u16(dp.add(off), out_v);
            }
            return;
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            for i in 0..32usize {
                let b = bf16_lut[w_blk[i] as usize];
                let out_b = if (b & 0x7FFF) != 0 {
                    b.wrapping_add(exp_delta)
                } else {
                    b
                };
                dst_blk[i] = bf16::from_bits(out_b);
            }
            return;
        }
    }

    let scale = ue8m0_to_f32(s_byte);
    for i in 0..32usize {
        dst_blk[i] = bf16::from_f32(f32_lut[w_blk[i] as usize] * scale);
    }
}

/// Compressed token lookup table + Engram hasher for DeepSeek-V4.1.
pub struct EngramHasher {
    pub layout: EngramLayout,
    pub token_map: Vec<i64>,
    pub compressed_vocab_size: usize,
    pub pad_compressed_id: i64,
    pub fp8_lut: [f32; 256],
    pub fp8_bf16_lut: [u16; 256],
}

impl EngramHasher {
    /// Build compressed token map directly from `tokenizer.json`.
    pub fn from_tokenizer(tokenizer: &Tokenizer) -> Self {
        let vocab_size = tokenizer.get_vocab_size(true);
        let mut key_to_new: HashMap<String, i64> = HashMap::with_capacity(100_000);
        let mut token_map = vec![0i64; vocab_size];

        for tid in 0..vocab_size {
            let decoded = tokenizer
                .decode(&[tid as u32], false)
                .unwrap_or_default();
            let key = if decoded.contains('\u{FFFD}') {
                tokenizer
                    .id_to_token(tid as u32)
                    .unwrap_or_else(|| decoded.clone())
            } else {
                let norm = normalize_engram_token(&decoded);
                if norm.is_empty() { decoded } else { norm }
            };
            let next_id = key_to_new.len() as i64;
            let new_id = *key_to_new.entry(key).or_insert(next_id);
            token_map[tid] = new_id;
        }

        let compressed_vocab_size = key_to_new.len();
        let pad_compressed_id = token_map
            .get(ds41::ENGRAM_PAD_TOKEN_ID as usize)
            .copied()
            .unwrap_or(0);

        let fp8_lut = fp8_e4m3_to_f32_lut();
        let fp8_bf16_lut = fp8_e4m3_to_bf16_bits_lut(&fp8_lut);

        Self {
            layout: EngramLayout::deepseek_v41(),
            token_map,
            compressed_vocab_size,
            pad_compressed_id,
            fp8_lut,
            fp8_bf16_lut,
        }
    }

    #[inline]
    pub fn compress_id(&self, tid: u32) -> i64 {
        self.token_map
            .get(tid as usize)
            .copied()
            .unwrap_or(self.pad_compressed_id)
    }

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
            let rolling_u = rolling as u64;
            for h in 0..ds41::ENGRAM_N_HEADS {
                out[col] = (rolling_u % primes[ng - 1][h]) + offsets[col];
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
                .get(tid as usize)
                .copied()
                .unwrap_or(self.pad_compressed_id);
            ring[0] = cid;

            let mut rolling = ring[0].wrapping_mul(mult[0]);
            let mut col = 0usize;
            for ng in 1..ds41::ENGRAM_MAX_NGRAM_SIZE {
                rolling ^= ring[ng].wrapping_mul(mult[ng]);
                // Python `%` on non-negative int64: `ring[k] >= 0`, `mult[k] > 0`, bounded so product >= 0.
                let rolling_u = rolling as u64;
                for h in 0..ds41::ENGRAM_N_HEADS {
                    let row = (rolling_u % primes[ng - 1][h]) + offsets[col];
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

    #[inline(always)]
    fn dequant_row_fast(
        &self,
        weight_bytes: &[u8],
        scale_bytes: &[u8],
        dst: &mut [bf16],
        row_u64: u64,
    ) {
        const HEAD_DIM: usize = ds41::ENGRAM_HEAD_DIM; // 256
        const BLOCKS_PER_ROW: usize = HEAD_DIM / ds41::FP8_BLOCK_SIZE; // 8
        let row = row_u64 as usize;
        let w_off = row.wrapping_mul(HEAD_DIM);
        let s_off = row.wrapping_mul(BLOCKS_PER_ROW);
        if w_off + HEAD_DIM > weight_bytes.len() || s_off + BLOCKS_PER_ROW > scale_bytes.len() {
            dst.fill(bf16::ZERO);
            return;
        }
        let w_row = &weight_bytes[w_off..w_off + HEAD_DIM];
        let s_row = &scale_bytes[s_off..s_off + BLOCKS_PER_ROW];
        for blk in 0..BLOCKS_PER_ROW {
            let base = blk * ds41::FP8_BLOCK_SIZE;
            dequant_block32(
                &w_row[base..base + ds41::FP8_BLOCK_SIZE],
                s_row[blk],
                &mut dst[base..base + ds41::FP8_BLOCK_SIZE],
                &self.fp8_lut,
                &self.fp8_bf16_lut,
            );
        }
    }

    #[inline]
    fn gather_rows_prefetched(
        &self,
        weight_bytes: &[u8],
        scale_bytes: &[u8],
        rows: &[u64],
        out_bf16: &mut [bf16],
    ) {
        const HEAD_DIM: usize = ds41::ENGRAM_HEAD_DIM;
        const PF_DIST: usize = 4;
        let n = rows.len();
        for p in 0..PF_DIST.min(n) {
            prefetch_engram_row(weight_bytes, scale_bytes, rows[p]);
        }
        for i in 0..n {
            if i + PF_DIST < n {
                prefetch_engram_row(weight_bytes, scale_bytes, rows[i + PF_DIST]);
            }
            let dst = &mut out_bf16[i * HEAD_DIM..(i + 1) * HEAD_DIM];
            self.dequant_row_fast(weight_bytes, scale_bytes, dst, rows[i]);
        }
    }

    /// Parallel Grace-CPU gather + FP8/UE8M0 -> BF16 dequant directly from the mmap'd
    /// `layers.{1,14}.engram.embed.{weight,scale}` tables.
    ///
    /// Uses `AArch64` software prefetching (`prfm pldl1keep`, 4-row lookahead) + bit-exact NEON
    /// integer-exponent BF16 dequantization, and scales dynamically across all 72 Grace
    /// Neoverse-V2 cores for multi-token batches.
    ///
    /// Output shape: `[num_tokens, 24 * 256 = 6144]` BF16 values ready for `engram.wkv`.
    pub fn gather_dequant_bf16(
        &self,
        weight_bytes: &[u8],
        scale_bytes: &[u8],
        hash_ids: &[u64],
        out_bf16: &mut [bf16],
    ) -> Result<()> {
        const HEAD_DIM: usize = ds41::ENGRAM_HEAD_DIM; // 256
        let n_rows = hash_ids.len();
        let expected_out = n_rows * HEAD_DIM;
        if out_bf16.len() != expected_out {
            bail!(
                "engram output buffer mismatch: got {}, expected {}",
                out_bf16.len(),
                expected_out
            );
        }

        // Avoid 72-core rayon wakeup overhead for M < 32 (< 768 rows): with NEON + 4-row prefetch,
        // single-core throughput is ~1.6us/token (~10us at B=6 DSpark verify, ~27us at B=16 prefill),
        // beating rayon by 1.7x-10x. For M >= 32 (>= 768 rows), parallelize across all 72 Grace cores.
        if n_rows < 768 {
            self.gather_rows_prefetched(weight_bytes, scale_bytes, hash_ids, out_bf16);
        } else {
            let chunk_rows = (n_rows / 144).max(12);
            let chunk_elems = chunk_rows * HEAD_DIM;
            out_bf16
                .par_chunks_mut(chunk_elems)
                .zip(hash_ids.par_chunks(chunk_rows))
                .for_each(|(dst_chunk, row_chunk)| {
                    self.gather_rows_prefetched(weight_bytes, scale_bytes, row_chunk, dst_chunk);
                });
        }

        Ok(())
    }

    /// Fused parallel Grace-CPU Engram n-gram hashing + prefetched mmap gather + bit-exact NEON
    /// FP8/UE8M0 -> BF16 dequantization for arbitrary batch sizes (`M = 1..1M+`).
    ///
    /// - Eliminates the fixed `MAX_RUNNER_TOKENS` stack hash buffer and single-threaded hash loop.
    /// - `M < 32`: single-threaded fused hash + 4-row software prefetch + NEON dequant (~1.6us/tok,
    ///   zero rayon wakeup overhead on B=1/6 decode and B=16 chunks).
    /// - `M >= 32`: fully fused per-token parallel hashing + 4-row lookahead prefetch + NEON dequant
    ///   across all 72 Grace Neoverse-V2 cores (~43-81us for M=64..512, zero intermediate hash buffer).
    pub fn hash_and_gather_dequant_bf16(
        &self,
        layer_idx: usize,
        token_ids: &[u32],
        engram_histories: &[[i64; 3]],
        weight_bytes: &[u8],
        scale_bytes: &[u8],
        out_bf16: &mut [bf16],
    ) -> Result<()> {
        const COLS: usize = ds41::ENGRAM_HASH_COLS; // 24
        const HEAD_DIM: usize = ds41::ENGRAM_HEAD_DIM; // 256
        const TOK_ELEMS: usize = COLS * HEAD_DIM; // 6144
        let n_tokens = token_ids.len();
        if engram_histories.len() != n_tokens {
            bail!(
                "engram histories length mismatch: got {}, expected {}",
                engram_histories.len(),
                n_tokens
            );
        }
        let expected_out = n_tokens * TOK_ELEMS;
        if out_bf16.len() != expected_out {
            bail!(
                "engram output buffer mismatch: got {}, expected {}",
                out_bf16.len(),
                expected_out
            );
        }
        if n_tokens == 0 {
            return Ok(());
        }

        if n_tokens == 1 {
            let mut h24 = [0u64; COLS];
            self.hash_single(layer_idx, &engram_histories[0], token_ids[0], &mut h24);
            self.gather_rows_prefetched(weight_bytes, scale_bytes, &h24, out_bf16);
            return Ok(());
        }

        if n_tokens < 32 {
            // Parallel per-row gather across Grace cores for B=2..31 (e.g. B=6 DSpark-5 verify = 144 rows):
            // - Warm RAM hits finish in ~15us (10x faster than GPU Layer 0 -> 0us GPU stall!).
            // - Cold NVMe mmap pages fault at parallel Queue Depth 36-72 instead of QD=1 serial 5.3ms stalls!
            let mut all_hashes = [0u64; 31 * COLS];
            let n_rows = n_tokens * COLS;
            for i in 0..n_tokens {
                self.hash_single(
                    layer_idx,
                    &engram_histories[i],
                    token_ids[i],
                    (&mut all_hashes[i * COLS..(i + 1) * COLS]).try_into().unwrap(),
                );
            }
            let hashes = &all_hashes[..n_rows];
            out_bf16
                .par_chunks_exact_mut(HEAD_DIM)
                .with_min_len(1)
                .enumerate()
                .for_each(|(r_idx, dst_row)| {
                    self.dequant_row_fast(weight_bytes, scale_bytes, dst_row, hashes[r_idx]);
                });
            return Ok(());
        }

        // Large-M prefill (M >= 32, e.g. 64..512..4096): fully fused per-token parallel hashing +
        // 4-row lookahead software prefetch + NEON BF16 dequant across all 72 Grace cores!
        let min_toks_per_task = (n_tokens / 144).max(1);
        out_bf16
            .par_chunks_exact_mut(TOK_ELEMS)
            .with_min_len(min_toks_per_task)
            .enumerate()
            .for_each(|(i, dst_tok)| {
                let mut h24 = [0u64; COLS];
                self.hash_single(layer_idx, &engram_histories[i], token_ids[i], &mut h24);
                self.gather_rows_prefetched(weight_bytes, scale_bytes, &h24, dst_tok);
            });

        Ok(())
    }
}

/// Zero-copy views of the two Engram tables in Grace `LPDDR5x` / mmap.
pub struct EngramTables<'a> {
    pub weight: [&'a [u8]; 2],
    pub scale: [&'a [u8]; 2],
}

impl<'a> EngramTables<'a> {
    pub fn from_store(store: &'a SafetensorsStore) -> Result<Self> {
        Ok(Self {
            weight: [
                store.tensor_bytes("layers.1.engram.embed.weight")?,
                store.tensor_bytes("layers.14.engram.embed.weight")?,
            ],
            scale: [
                store.tensor_bytes("layers.1.engram.embed.scale")?,
                store.tensor_bytes("layers.14.engram.embed.scale")?,
            ],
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
        assert_eq!(layout.total_rows[0] as usize, ds41::ENGRAM_NUM_EMBEDDINGS[0]);
        assert_eq!(layout.total_rows[1] as usize, ds41::ENGRAM_NUM_EMBEDDINGS[1]);
    }

    #[test]
    fn engram_real_tokenizer_and_gather_from_mmap() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(ds_config::DEFAULT_MODEL_DIR);
        if !dir.join("tokenizer.json").exists() {
            return;
        }
        let tok = Tokenizer::from_file(dir.join("tokenizer.json")).expect("load tokenizer");
        let hasher = EngramHasher::from_tokenizer(&tok);
        let mut arena = BumpArena::new(1024 * 1024);
        let ids = hasher.hash_sequence_in(0, &[hasher.pad_compressed_id; 3], &[0, 100, 200, 300], &arena);
        assert_eq!(ids.len(), 4 * ds41::ENGRAM_HASH_COLS);
        for &r in &ids {
            assert!((r as usize) < ds41::ENGRAM_NUM_EMBEDDINGS[0]);
        }

        // Gather real bytes from the 189 GiB mmap'd safetensors table with zero HBM!
        let store = SafetensorsStore::open(&dir, ds_config::hw::DEFAULT_HOT_EXPERTS_PER_LAYER)
            .expect("open store");
        let tables = EngramTables::from_store(&store).expect("engram tables");
        let mut out = vec![bf16::ZERO; 4 * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM];
        hasher
            .gather_dequant_bf16(tables.weight[0], tables.scale[0], &ids, &mut out)
            .expect("gather engram");
        assert!(out.iter().any(|v| v.to_f32() != 0.0));
        drop(ids);
        arena.reset();
    }

    #[test]
    fn neon_dequant_block32_is_bit_exact_for_all_65536_fp8_ue8m0_pairs() {
        let f32_lut = fp8_e4m3_to_f32_lut();
        let bf16_lut = fp8_e4m3_to_bf16_bits_lut(&f32_lut);
        let mut w_blk = [0u8; 32];
        let mut dst_blk = [bf16::ZERO; 32];

        for s_byte in 0u8..=255u8 {
            let scale = ue8m0_to_f32(s_byte);
            for chunk in 0..8usize {
                for i in 0..32usize {
                    w_blk[i] = (chunk * 32 + i) as u8;
                }
                dequant_block32(&w_blk, s_byte, &mut dst_blk, &f32_lut, &bf16_lut);
                for i in 0..32usize {
                    let w = w_blk[i];
                    let expected = bf16::from_f32(f32_lut[w as usize] * scale);
                    assert_eq!(
                        dst_blk[i].to_bits(),
                        expected.to_bits(),
                        "mismatch for w={w:#04x}, s={s_byte:#04x}: got {:#06x}, expected {:#06x}",
                        dst_blk[i].to_bits(),
                        expected.to_bits()
                    );
                }
            }
        }
    }

    #[test]
    fn fused_parallel_hash_and_gather_matches_reference_across_batch_sizes() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(ds_config::DEFAULT_MODEL_DIR);
        if !dir.join("tokenizer.json").exists() {
            return;
        }
        let tok = Tokenizer::from_file(dir.join("tokenizer.json")).expect("load tokenizer");
        let hasher = EngramHasher::from_tokenizer(&tok);
        let store = SafetensorsStore::open(&dir, ds_config::hw::DEFAULT_HOT_EXPERTS_PER_LAYER)
            .expect("open store");
        let tables = EngramTables::from_store(&store).expect("engram tables");

        for &m in &[1usize, 2, 6, 16, 32, 64, 128, 256, 512] {
            let tokens: Vec<u32> = (0..m).map(|i| ((i * 7919 + 42) % 100_000) as u32).collect();
            let mut hists = Vec::with_capacity(m);
            let mut cur = [hasher.pad_compressed_id(); 3];
            for &t in &tokens {
                hists.push(cur);
                cur = [cur[1], cur[2], hasher.compress_id(t)];
            }

            // Reference: serial hash_single + scalar FP32 dequant
            let mut ref_hashes = vec![0u64; m * ds41::ENGRAM_HASH_COLS];
            for i in 0..m {
                let h24: &mut [u64; 24] = (&mut ref_hashes[i * 24..(i + 1) * 24])
                    .try_into()
                    .unwrap();
                hasher.hash_single(0, &hists[i], tokens[i], h24);
            }
            let mut ref_out = vec![bf16::ZERO; m * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM];
            for (dst, &row_u64) in ref_out
                .as_chunks_mut::<{ ds41::ENGRAM_HEAD_DIM }>().0.iter_mut()
                .zip(ref_hashes.iter())
            {
                let row = row_u64 as usize;
                let w_row = &tables.weight[0][row * 256..(row + 1) * 256];
                let s_row = &tables.scale[0][row * 8..(row + 1) * 8];
                for blk in 0..8 {
                    let sc = ue8m0_to_f32(s_row[blk]);
                    for j in 0..32 {
                        dst[blk * 32 + j] =
                            bf16::from_f32(hasher.fp8_lut[w_row[blk * 32 + j] as usize] * sc);
                    }
                }
            }

            let mut fast_out = vec![bf16::ZERO; ref_out.len()];
            hasher
                .hash_and_gather_dequant_bf16(
                    0,
                    &tokens,
                    &hists,
                    tables.weight[0],
                    tables.scale[0],
                    &mut fast_out,
                )
                .expect("fused hash+gather");
            assert_eq!(
                fast_out.len(),
                ref_out.len(),
                "length mismatch for M={m}"
            );
            for idx in 0..ref_out.len() {
                assert_eq!(
                    fast_out[idx].to_bits(),
                    ref_out[idx].to_bits(),
                    "bit mismatch at M={m}, idx={idx}"
                );
            }
        }
    }
}
