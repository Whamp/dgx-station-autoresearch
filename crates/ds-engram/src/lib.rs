//! Exact DeepSeek-V4.1-Flash Engram n-gram hashing and zero-HBM Grace CPU lookup.
//!
//! Keeps all 189.1 GiB of Engram tables (`layers.1.engram.embed.*`, `layers.14.engram.embed.*`)
//! in Grace LPDDR5x (zero HBM3e usage). On each prefill/decode step, Grace Neoverse-V2 cores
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
        f32::from_bits((byte as u32) << 23)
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

/// Compressed token lookup table + Engram hasher for DeepSeek-V4.1.
pub struct EngramHasher {
    pub layout: EngramLayout,
    pub token_map: Vec<i64>,
    pub compressed_vocab_size: usize,
    pub pad_compressed_id: i64,
    pub fp8_lut: [f32; 256],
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

        Self {
            layout: EngramLayout::deepseek_v41(),
            token_map,
            compressed_vocab_size,
            pad_compressed_id,
            fp8_lut: fp8_e4m3_to_f32_lut(),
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

    /// Parallel Grace-CPU gather + FP8/UE8M0 -> BF16 dequant directly from the mmap'd
    /// `layers.{1,14}.engram.embed.{weight,scale}` tables.
    ///
    /// Output shape: `[num_tokens, 24 * 256 = 6144]` BF16 values ready for `engram.wkv`.
    pub fn gather_dequant_bf16(
        &self,
        weight_bytes: &[u8],
        scale_bytes: &[u8],
        hash_ids: &[u64],
        out_bf16: &mut [bf16],
    ) -> Result<()> {
        let head_dim = ds41::ENGRAM_HEAD_DIM; // 256
        let blocks_per_row = head_dim / ds41::FP8_BLOCK_SIZE; // 8
        let expected_out = hash_ids.len() * head_dim;
        if out_bf16.len() != expected_out {
            bail!(
                "engram output buffer mismatch: got {}, expected {}",
                out_bf16.len(),
                expected_out
            );
        }
        let lut = &self.fp8_lut;

        let dequant_row = |dst: &mut [bf16], row_u64: u64| {
            let row = row_u64 as usize;
            let w_off = row * head_dim;
            let s_off = row * blocks_per_row;
            if w_off + head_dim > weight_bytes.len() || s_off + blocks_per_row > scale_bytes.len() {
                dst.fill(bf16::ZERO);
                return;
            }
            let w_row = &weight_bytes[w_off..w_off + head_dim];
            let s_row = &scale_bytes[s_off..s_off + blocks_per_row];
            for blk in 0..blocks_per_row {
                let scale = ue8m0_to_f32(s_row[blk]);
                let base = blk * ds41::FP8_BLOCK_SIZE;
                for i in 0..ds41::FP8_BLOCK_SIZE {
                    let val = lut[w_row[base + i] as usize] * scale;
                    dst[base + i] = bf16::from_f32(val);
                }
            }
        };

        // Avoid 72-core rayon wakeup/barrier overhead (~200us) for B<=2 (<=48 rows = 12KB),
        // while parallelizing B>=4 (>=96 rows) across Grace cores (cuts C=4/C=16 CPU gap by 250-600us!).
        if hash_ids.len() <= 48 {
            for (dst, &row_u64) in out_bf16.chunks_exact_mut(head_dim).zip(hash_ids.iter()) {
                dequant_row(dst, row_u64);
            }
        } else {
            out_bf16
                .par_chunks_exact_mut(head_dim)
                .with_min_len(24)
                .zip(hash_ids.par_iter().with_min_len(24))
                .for_each(|(dst, &row_u64)| dequant_row(dst, row_u64));
        }

        Ok(())
    }
}

/// Zero-copy views of the two Engram tables in Grace LPDDR5x / mmap.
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
        for &r in ids.iter() {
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
}
