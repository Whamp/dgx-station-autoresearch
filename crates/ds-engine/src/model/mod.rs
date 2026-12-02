//! DeepSeek-V4.1-Flash-1017 GPU model loader and SM103 forward executor on DGX Station GB300.
//!
//! Uses `ds_cuda::PinnedArena` (`std::alloc::Allocator` over coherent Grace NVLink-C2C UVA RAM)
//! for zero-churn per-step metadata staging, `HBM3e` for dense + hot experts, Grace UVA for cold
//! MXFP4 experts, and Grace CPU mmap for the 189 GiB Engram tables.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::time::Instant;

use crate::metrics::{EngineMetrics, FlightPhase, FlightSubop};

struct FlightGuard {
    metrics: Option<Arc<EngineMetrics>>,
}

impl FlightGuard {
    #[inline]
    fn enter(metrics: Option<&Arc<EngineMetrics>>, phase: FlightPhase, batch: usize) -> Self {
        let cloned = metrics.cloned();
        if let Some(ref m) = cloned {
            m.enter_flight(phase, batch);
        }
        Self { metrics: cloned }
    }

    #[inline]
    fn set_layer(&self, layer: Option<u8>) {
        if let Some(ref m) = self.metrics {
            m.set_flight_layer(layer);
        }
    }

    #[inline]
    fn set_subop(&self, subop: FlightSubop) {
        if let Some(ref m) = self.metrics {
            m.set_flight_subop(subop);
        }
    }
}

impl Drop for FlightGuard {
    #[inline]
    fn drop(&mut self) {
        if let Some(ref m) = self.metrics {
            m.leave_flight();
        }
    }
}

#[inline]
unsafe fn uva_store_release(ptr: *mut u32, val: u32) {
    unsafe {
        (&*(ptr as *const AtomicU32)).store(val, Ordering::Release);
    }
}

struct EngramFlagGuard {
    ready_ptr: *mut u32,
    epoch: u32,
    done0: bool,
    done1: bool,
}

impl Drop for EngramFlagGuard {
    fn drop(&mut self) {
        unsafe {
            if !self.done0 {
                uva_store_release(self.ready_ptr, self.epoch);
            }
            if !self.done1 {
                uva_store_release(self.ready_ptr.add(1), self.epoch);
            }
        }
    }
}

use anyhow::{Context, Result, bail, ensure};
use ds_config::ds41;
use ds_engram::EngramHasher;
use rayon::prelude::*;
use ds_cuda::{
    CudaEvent, CudaGraphExec, CudaStream, DeviceBuf, Gb300Device, PinnedArena, StreamPriority,
    UvaAtsBuf, UvaPinnedBuf, check_cuda, ffi,
};
use ds_weights::SafetensorsStore;
use half::bf16;
use tracing::info;

/// Hard SM103 kernel batch bound (`ARGMAX_MAX_M = 64` in `ds_moe.cu` and 64-entry
/// shared-memory grouping tables in `ds_moe.cu` / `ds_megakernel.cu` / `ds_cublaslt.cu`).
pub const MAX_RUNNER_TOKENS: usize = 64;

/// Maximum tokens per large-chunk prefill step (`PrefillScratch` sized up to M=8192 with graceful
/// HBM-checked fallback to 4096/2048/512, keeping >= 384 MiB reserve & >= 2x4 cold-staging banks!).
pub const PREFILL_MAX_M: usize = 8192;

/// Sub-strip token width for attention, Engram, shared expert, and cuBLASLt GEMMs inside
/// `forward_real_prefill_large` so strip buffers (`q_or_shared`, `act_fp8`, `HC_PARTIALS_CAP`,
/// `sub_out`, `gate_logits`) run at 1024 tokens (8 strips per M=8192 chunk -> higher cuBLASLt
/// MFU & 2x fewer launches) while routed MXFP4 `MoE` executes across the full `M <= 8192` chunk!
pub const PREFILL_ATTN_STRIP_M: usize = 8192;
/// Trailing token cap for `DSpark` KV seeding on large prefill chunks (covers `WINDOW_RING_CAP=256`).
const PREFILL_DSPARK_TAIL_M: usize = 512;

/// Compact rolling per-layer prefill sliding-window ring capacity (`8448 >= SLIDING_WINDOW (128)
/// + PREFILL_ATTN_STRIP_M (8192) = 8320`, exact multiple of both `128` (`PREFIX_WIN_BLOCK`) and
/// `256` (`WINDOW_RING_CAP`)). Inline WindowBlock D2H capture saves 128-token blocks cleanly
/// with `prefill_win_kv` at only 8.25 MiB!
const PREFILL_WIN_RING: usize = 8448;

/// Maximum cold Grace-UVA experts staged per HBM ping-pong bank (`up to 3 ring banks x 16 experts`).
const PREFILL_STAGE_MAX_PER_BANK: usize = 16;
const PREFILL_STAGE_MAX_BANKS: usize = 3;
/// HBM safety headroom kept strictly free after `PrefillScratch` + cold staging for CUDA graphs/runtime.
const PREFILL_HBM_RESERVE_BYTES: usize = 384 * 1024 * 1024;

/// Sliding-window KV ring capacity (`256 >= SLIDING_WINDOW (128) + MAX_RUNNER_TOKENS (64)`).
/// Prevents ring-slot overwrite collisions during causal multi-token prefill/verify chunks!
pub const WINDOW_RING_CAP: usize = 256;

/// Even-pair compressor state ring capacity (`32` even pairs = `64` consecutive tokens).
/// Enables race-free causal multi-token compressor pooling and zero-cost `DSpark` rollback!
pub const COMP_STATE_RING: usize = 32;

/// Full native DeepSeek-V4.1-Flash-1017 per-request context window (`1,048,576` tokens = 1M).
/// Backed by demand-paged ATS-coherent Grace-C2C UVA native BF16 compressed MLA KV + Indexer K
/// (4 KV source layers `[2, 8, 14, 20]`, ratios `[2, 2, 2, 1]` = 3.125 GiB per full 1M stream,
/// 50.0 GiB virtual across 16 concurrent slots, 0 `HBM3e` cost, zero extra quantization), full 1M
/// `YaRN` + SW `RoPE` tables, and exact Layer-20 two-level candidate block pre-filtering.
pub const GB300_ACTUAL_MAX_CONTEXT_TOKENS: usize = 1_048_576;

/// Parallel in-place `YaRN` `RoPE` interleaved `(cos, sin)` builder directly into a `UvaAtsBuf<f32>`
/// with hot positions `[0..32_768)` GPU-first-touched onto 5 TB/s `HBM3e` (NUMA Node 1) and
/// bit-exact CPU `cos`/`sin` populated via DMA (0-ULP identical to CPU reference!), while tail
/// positions `[32_768..1M)` live in Grace `LPDDR5x` (NUMA Node 0).
fn precompute_yarn_cos_sin_ats_hbm_hot(
    rope_dim: usize,
    max_pos: usize,
    original_seq_len: usize,
    base: f32,
    factor: f32,
    beta_fast: f32,
    beta_slow: f32,
    stream: &CudaStream,
) -> Result<UvaAtsBuf<f32>> {
    let half = rope_dim / 2;
    let mut freqs = vec![0.0f32; half];
    for i in 0..half {
        freqs[i] = 1.0 / base.powf((2 * i) as f32 / rope_dim as f32);
    }
    if original_seq_len > 0 {
        let corrected_dim = |rotations: f32| -> f32 {
            (rope_dim as f32)
                * ((original_seq_len as f32) / (rotations * 2.0 * std::f32::consts::PI)).ln()
                / (2.0 * base.ln())
        };
        let low = corrected_dim(beta_fast).floor().max(0.0);
        let high = corrected_dim(beta_slow).ceil().min((rope_dim - 1) as f32);
        let span = (high - low).max(1e-3);
        for (i, f) in freqs.iter_mut().enumerate() {
            let ramp = (((i as f32) - low) / span).clamp(0.0, 1.0);
            let smooth = 1.0 - ramp;
            *f = (*f / factor) * (1.0 - smooth) + (*f) * smooth;
        }
    }

    let mut buf = UvaAtsBuf::<f32>::alloc(max_pos * rope_dim)?;
    let gpu_hot = max_pos.min(32_768);
    if max_pos > gpu_hot {
        buf.as_mut_slice()[gpu_hot * rope_dim..]
            .par_chunks_exact_mut(rope_dim)
            .enumerate()
            .for_each(|(off, row)| {
                let p = (gpu_hot + off) as f32;
                for i in 0..half {
                    let theta = p * freqs[i];
                    row[i * 2] = theta.cos();
                    row[i * 2 + 1] = theta.sin();
                }
            });
    }
    check_cuda(
        unsafe {
            ffi::ds_zero_u16_strided(
                buf.as_mut_ptr().cast::<u16>(),
                gpu_hot * rope_dim * 2,
                gpu_hot * rope_dim * 2,
                1,
                stream.raw(),
            )
        },
        "gpu_prefault_rope",
    )?;
    let mut hot_stage = UvaPinnedBuf::<f32>::alloc(gpu_hot * rope_dim)?;
    hot_stage
        .as_mut_slice()
        .par_chunks_exact_mut(rope_dim)
        .enumerate()
        .for_each(|(pos, row)| {
            let p = pos as f32;
            for i in 0..half {
                let theta = p * freqs[i];
                row[i * 2] = theta.cos();
                row[i * 2 + 1] = theta.sin();
            }
        });
    check_cuda(
        unsafe {
            ffi::ds_cuda_memcpy_default(
                buf.as_mut_ptr().cast(),
                hot_stage.as_ptr().cast(),
                gpu_hot * rope_dim * std::mem::size_of::<f32>(),
                stream.raw(),
            )
        },
        "dma_hot_rope",
    )?;
    stream.sync()?;
    Ok(buf)
}

pub(crate) fn validate_forward_step_inputs(
    token_ids: &[u32],
    pos_ids: &[i32],
    max_batch: usize,
    max_pos_len: usize,
) -> Result<()> {
    let n_tokens = token_ids.len();
    ensure!(
        n_tokens > 0,
        "runner forward_step requires n_tokens > 0 (got 0)"
    );
    ensure!(
        n_tokens <= MAX_RUNNER_TOKENS,
        "runner forward_step n_tokens ({n_tokens}) exceeds SM103 kernel bound ({MAX_RUNNER_TOKENS})"
    );
    ensure!(
        n_tokens <= max_batch,
        "runner forward_step n_tokens ({n_tokens}) exceeds runner max_batch ({max_batch})"
    );
    ensure!(
        pos_ids.len() == n_tokens,
        "runner forward_step pos_ids.len() ({}) != token_ids.len() ({n_tokens})",
        pos_ids.len()
    );
    for (i, &tid) in token_ids.iter().enumerate() {
        ensure!(
            (tid as usize) < ds41::VOCAB_SIZE,
            "runner forward_step token_ids[{i}] ({tid:#x}) out of vocab bounds [0, {})",
            ds41::VOCAB_SIZE
        );
    }
    for (i, &pos) in pos_ids.iter().enumerate() {
        ensure!(
            pos >= 0 && (pos as usize) < max_pos_len,
            "runner forward_step pos_ids[{i}] ({pos}) out of bounds [0, {max_pos_len})"
        );
    }
    Ok(())
}

#[expect(clippy::too_many_arguments)]
pub(crate) fn validate_forward_real_step_inputs(
    token_ids: &[u32],
    pos_ids: &[i32],
    seq_slots: &[i32],
    engram_histories: &[[i64; 3]],
    temperatures: &[f32],
    top_ps: &[f32],
    max_batch: usize,
    max_seq_len: usize,
) -> Result<()> {
    let n_tokens = token_ids.len();
    ensure!(
        n_tokens > 0,
        "runner forward_real_step requires n_tokens > 0 (got 0)"
    );
    ensure!(
        n_tokens <= MAX_RUNNER_TOKENS,
        "runner forward_real_step n_tokens ({n_tokens}) exceeds SM103 kernel bound ({MAX_RUNNER_TOKENS})"
    );
    ensure!(
        n_tokens <= max_batch,
        "runner forward_real_step n_tokens ({n_tokens}) exceeds runner max_batch ({max_batch})"
    );
    ensure!(
        pos_ids.len() == n_tokens,
        "runner forward_real_step pos_ids.len() ({}) != token_ids.len() ({n_tokens})",
        pos_ids.len()
    );
    ensure!(
        seq_slots.len() == n_tokens,
        "runner forward_real_step seq_slots.len() ({}) != token_ids.len() ({n_tokens})",
        seq_slots.len()
    );
    ensure!(
        engram_histories.len() == n_tokens,
        "runner forward_real_step engram_histories.len() ({}) != token_ids.len() ({n_tokens})",
        engram_histories.len()
    );
    ensure!(
        temperatures.len() == n_tokens,
        "runner forward_real_step temperatures.len() ({}) != token_ids.len() ({n_tokens})",
        temperatures.len()
    );
    ensure!(
        top_ps.len() == n_tokens,
        "runner forward_real_step top_ps.len() ({}) != token_ids.len() ({n_tokens})",
        top_ps.len()
    );
    for (i, &tid) in token_ids.iter().enumerate() {
        ensure!(
            (tid as usize) < ds41::VOCAB_SIZE,
            "runner forward_real_step token_ids[{i}] ({tid:#x}) out of vocab bounds [0, {})",
            ds41::VOCAB_SIZE
        );
    }
    for (i, &slot) in seq_slots.iter().enumerate() {
        ensure!(
            slot >= 0 && (slot as usize) < max_batch,
            "runner forward_real_step seq_slots[{i}] ({slot}) out of bounds [0, {max_batch})"
        );
    }
    for (i, &pos) in pos_ids.iter().enumerate() {
        ensure!(
            pos >= 0 && (pos as usize) < max_seq_len,
            "runner forward_real_step pos_ids[{i}] ({pos}) out of bounds [0, {max_seq_len})"
        );
    }
    Ok(())
}

pub struct Fp8Weight {
    pub weight: DeviceBuf<u8>,         // [N, K] F8_E4M3
    pub scale: DeviceBuf<u8>,          // [N/32, K/32] F8_E8M0
    pub scale_swizzled: DeviceBuf<u8>, // Blackwell 128x4 swizzled VEC32_UE8M0 for cuBLASLt tcgen05!
    pub n: usize,
    pub k: usize,
}

// Exact 256-byte-aligned contiguous layout for ONE MXFP4 routed expert (18,800,640 bytes, 0 padding!)
const EXP_W1_BYTES: usize = ds41::MOE_INTERMEDIATE_SIZE * (ds41::HIDDEN_SIZE / 2); // 5,898,240
const EXP_W1_SC_BYTES: usize = ds41::MOE_INTERMEDIATE_SIZE * (ds41::HIDDEN_SIZE / 32); // 368,640
const EXP_W2_BYTES: usize = ds41::HIDDEN_SIZE * (ds41::MOE_INTERMEDIATE_SIZE / 2); // 5,898,240
const EXP_W2_SC_BYTES: usize = ds41::HIDDEN_SIZE * (ds41::MOE_INTERMEDIATE_SIZE / 32); // 368,640
const EXP_W3_BYTES: usize = EXP_W1_BYTES;
const EXP_W3_SC_BYTES: usize = EXP_W1_SC_BYTES;

const EXP_W1_OFF: usize = 0;
const EXP_W1_SC_OFF: usize = EXP_W1_OFF + EXP_W1_BYTES;
const EXP_W2_OFF: usize = EXP_W1_SC_OFF + EXP_W1_SC_BYTES;
const EXP_W2_SC_OFF: usize = EXP_W2_OFF + EXP_W2_BYTES;
const EXP_W3_OFF: usize = EXP_W2_SC_OFF + EXP_W2_SC_BYTES;
const EXP_W3_SC_OFF: usize = EXP_W3_OFF + EXP_W3_BYTES;
const EXP_STRIDE: usize = EXP_W3_SC_OFF + EXP_W3_SC_BYTES; // 18,800,640 B

pub struct EngramLayerWeights {
    pub layer_hash_idx: usize, // 0 for layer 1, 1 for layer 14
    pub wkv: Fp8Weight,        // [25600, 6144] F8_E4M3
    pub q_weight: DeviceBuf<u16>, // [4, 5120] BF16
    pub k_weight: DeviceBuf<u16>, // [4, 5120] BF16
}

pub struct CompressorWeights {
    pub ratio: usize,                 // 2 for layers 2,8,14; 1 for layer 20
    pub kv_src_idx: usize,            // 0..3
    pub wkv: DeviceBuf<u16>,          // [512, 5120] BF16
    pub wgate: Option<DeviceBuf<u16>>,// [512, 5120] BF16 (when ratio == 2)
    pub norm: DeviceBuf<u16>,         // [512] BF16
}

pub struct IndexerWeights {
    pub wq_b: Fp8Weight,              // [4096, 1280] F8_E4M3
    pub weights_proj: DeviceBuf<u16>, // [32, 5120] BF16
    pub wk: Option<DeviceBuf<u16>>,   // [128, 512] BF16 (owns_k layers 2,8,14,20)
    pub k_norm: Option<DeviceBuf<u16>>,// [128] BF16
    pub kv_src_idx: usize,            // 0..3
    pub ratio: usize,
}

pub struct LayerWeights {
    pub layer_id: usize,
    pub compress_ratio: usize,        // 0 for L0..1, 2 for L2..19, 1 for L20..39
    pub kv_src_idx: Option<usize>,    // None for L0..1, Some(0..3) for L2..39
    pub engram: Option<EngramLayerWeights>,
    pub compressor: Option<CompressorWeights>,
    pub indexer: Option<IndexerWeights>,
    pub attn_norm: DeviceBuf<u16>,
    pub ffn_norm: DeviceBuf<u16>,
    pub hc_attn_fn: DeviceBuf<f32>,
    pub hc_attn_scale: DeviceBuf<f32>,
    pub hc_attn_base: DeviceBuf<f32>,
    pub hc_ffn_fn: DeviceBuf<f32>,
    pub hc_ffn_scale: DeviceBuf<f32>,
    pub hc_ffn_base: DeviceBuf<f32>,
    // Attention
    pub wq_a_kv: Fp8Weight, // Stacked [1792, 5120] = [wq_a(1280); wkv(512)] for ONE contention-free GEMM!
    pub q_norm: DeviceBuf<u16>,
    pub wq_b: Fp8Weight,
    pub kv_norm: DeviceBuf<u16>,
    pub attn_sink: DeviceBuf<f32>,
    pub wo_a: Fp8Weight,
    pub wo_b: Fp8Weight,
    // MoE
    pub gate_weight: DeviceBuf<u16>, // [384, 5120] BF16
    pub gate_bias: DeviceBuf<f32>,   // [384] F32
    pub shared_w2: Fp8Weight,
    pub shared_w13: Fp8Weight, // Stacked [4608, 5120] for ONE cuBLASLt MXFP8 call!
    // ONE contiguous HBM slab + ONE contiguous Grace-C2C UVA slab per layer (zero cudaMalloc fragmentation!)
    pub hbm_expert_slab: Option<DeviceBuf<u8>>,
    pub uva_expert_slab: Option<UvaPinnedBuf<u8>>,
    pub n_routed_experts: usize,
    pub expert_ptr_table: DeviceBuf<ffi::DsMxfp4ExpertPtrs>,
    pub expert_hbm_mask: DeviceBuf<u64>, // 6 x u64 = 48B (384-bit HBM residency mask!)
    // Zero-stall 2-phase async DMA hot-swap residency state (immutable Grace-UVA shadow backing!)
    pub hbm_ids: Vec<usize>,
    pub hbm_slot_of: Vec<i16>,       // [n_routed_experts] >=0 if currently in HBM slot, -1 if in UVA
    pub uva_backing_slot: Vec<i16>,  // [n_routed_experts] immutable Grace-UVA slot for cold+shadow experts (-1 for unbacked hot)
    pub uva_next_spare_slot: usize,  // next lazy spare UVA slot for on-demand evicted hot expert backing
    pub uva_total_slots: usize,      // total slots allocated in `uva_expert_slab` (cold + spare)
    pub hbm_mask_host: [u64; 6],
    pub uva_miss_hits: Vec<u16>,
    pub expert_activity: Vec<u16>,
    pub expert_last_seen: Vec<u32>,
    pub swap_floor_slot: usize,
    pub evict_cursor: usize,
}

/// Reusable GPU activation scratch buffers (allocated once at startup -> zero runtime `cudaMalloc`!).
pub struct ScratchBuffers {
    pub max_batch: usize,
    pub h_hc: DeviceBuf<u16>,        // [B, 4, 5120]
    pub h_hc_alt: DeviceBuf<u16>,    // [B, 4, 5120]
    pub h_flat: DeviceBuf<u16>,      // [B, 5120]
    pub h_norm: DeviceBuf<u16>,      // [B, 5120]
    pub pre_mix: DeviceBuf<f32>,     // [B, 4]
    pub post_mix: DeviceBuf<f32>,    // [B, 4]
    pub comb_mix: DeviceBuf<f32>,    // [B, 16]
    pub next_pre_mix: DeviceBuf<f32>,// [B, 4]
    pub qr: DeviceBuf<u16>,          // [B, 1280]
    pub q: DeviceBuf<u16>,           // [B, 64 * 512 = 32768]
    pub kv_cur: DeviceBuf<u16>,      // [B, 512]
    pub attn_out: DeviceBuf<u16>,    // [B, 32768]
    pub o_lora: DeviceBuf<u16>,      // [B, 8192]
    pub sub_out: DeviceBuf<u16>,     // [B, 5120]
    pub gate_logits: DeviceBuf<f32>, // [B, 384]
    pub moe_weights: DeviceBuf<f32>, // [B, 6] HBM3e (zero NVLink-C2C round-trip!)
    pub moe_indices: DeviceBuf<i32>, // [B, 6] HBM3e (zero NVLink-C2C round-trip!)
    pub ffn_gate: DeviceBuf<u16>,    // [B, 4608] (holds stacked w13 output!)
    pub ffn_up: DeviceBuf<u16>,      // [B, 2304]
    pub ffn_act: DeviceBuf<u16>,     // [B, 2304]
    pub moe_act: DeviceBuf<u16>,     // [B, 6, 2304]
    pub sub_out_f32: DeviceBuf<f32>, // [B, 5120]
    pub moe_w2_partial_f32: DeviceBuf<f32>, // [max_batch * 6, 5120] deterministic zero-atomic W2 partials
    pub moe_group_ws: DeviceBuf<i32>,// [4096]
    pub expert_out: DeviceBuf<u16>,  // [B, 5120]
    pub window_kv: DeviceBuf<u16>,   // [num_layers, max_batch, 128, 512]
    pub logits: DeviceBuf<f32>,      // [B, vocab]
    // ATS-coherent Grace-Blackwell NVLink-C2C UVA buffers (ZERO cudaMemcpyAsync per step!)
    pub out_ids: UvaPinnedBuf<u32>,         // [B]
    pub d_sample_temps: UvaPinnedBuf<f32>,  // [B] on-GPU top-p/temperature sampler params (0 HBM)
    pub d_sample_top_ps: UvaPinnedBuf<f32>, // [B]
    pub d_sample_rng_u: UvaPinnedBuf<f32>,  // [B]
    pub d_token_ids: UvaPinnedBuf<u32>,     // [B]
    pub d_pos_ids: UvaPinnedBuf<i32>,   // [B]
    pub d_init_pre: DeviceBuf<f32>,  // [B, 4]
    pub d_win_idxs: DeviceBuf<i32>,  // [B, 8]
    pub d_layer_uva_miss: UvaPinnedBuf<i32>, // [num_layers * 8] ATS Grace-UVA cold miss telemetry
    pub d_layer_used_mask: UvaPinnedBuf<u64>, // [num_layers * 6] ATS 384-bit expert activity mask/layer
    // Real full-model inference KV, Engram, Compressor & Indexer buffers
    pub max_seq_len: usize,
    pub d_seq_slots: UvaPinnedBuf<i32>,           // [B]
    pub d_active_topk_idxs: DeviceBuf<i32>,       // [B, 128 + 512 = 640]
    pub engram_emb_uva: [UvaPinnedBuf<u16>; 2],   // [B, 6144] x 2 (layers 1 & 14, Grace UVA!)
    pub d_engram_ready: UvaPinnedBuf<u32>,        // [2] ATS-coherent epoch flags for overlapped Engram
    pub d_engram_expected: UvaPinnedBuf<u32>,     // [1] ATS-coherent expected epoch
    pub engram_kv_proj: DeviceBuf<u16>,           // [B, 25600]
    pub qr_norm: DeviceBuf<u16>,                  // [B, 1280]
    pub comp_kv_f32: DeviceBuf<f32>,              // [B, 512]
    pub comp_sc_f32: DeviceBuf<f32>,              // [B, 512]
    pub comp_latent: DeviceBuf<u16>,              // [B, 512]
    pub idx_k_raw_f32: DeviceBuf<f32>,            // [B, 128]
    pub idx_q_bf16: DeviceBuf<u16>,               // [B, 4096]
    pub idx_w_f32: DeviceBuf<f32>,                // [B, 32]
    pub idx_score_scratch: DeviceBuf<f32>,        // [B, max_seq_len] (64 MiB HBM at B=16, 1M)
    pub cand_block_scores: DeviceBuf<f32>,        // [B, max_seq_len / 8] (8 MiB HBM for Layer 20)
    pub cand_blocks: DeviceBuf<i32>,              // [B, 2048] (128 KiB HBM for Layers 24/28/32/36)
    pub compress_kv: Vec<UvaAtsBuf<u16>>,         // 4 KV sources in ATS Grace UVA: [B, max_comp_len[src], 512]
    pub compress_max_lens: [usize; 4],            // [524288, 524288, 524288, 1048576]
    pub index_k: Vec<UvaAtsBuf<u16>>,             // 4 owners in ATS Grace UVA: [B, max_comp_len[src], 128]
    pub comp_kv_state: Vec<DeviceBuf<f32>>,       // 3 ratio=2 sources: [B, 32, 512]
    pub comp_sc_state: Vec<DeviceBuf<f32>>,       // 3 ratio=2 sources: [B, 32, 512]
}

impl ScratchBuffers {
    pub fn alloc(num_layers: usize, max_batch: usize, vocab_size: usize) -> Result<Self> {
        ensure!(
            max_batch > 0 && max_batch <= MAX_RUNNER_TOKENS,
            "ScratchBuffers::alloc max_batch ({max_batch}) must be in 1..={MAX_RUNNER_TOKENS}"
        );
        let d = ds41::HIDDEN_SIZE;
        let hc = ds41::HC_MULT;
        let inter = ds41::MOE_INTERMEDIATE_SIZE;
        let q_dim = ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM;
        let o_dim = ds41::O_GROUPS * ds41::O_LORA_RANK;
        let full = num_layers > 1;
        let max_seq_len = if full { GB300_ACTUAL_MAX_CONTEXT_TOKENS } else { 128 };
        let compress_max_lens = [
            max_seq_len / 2,
            max_seq_len / 2,
            max_seq_len / 2,
            max_seq_len,
        ];
        let mut compress_kv = Vec::new();
        let mut index_k = Vec::new();
        let mut comp_kv_state = Vec::new();
        let mut comp_sc_state = Vec::new();
        if full {
            for (src, &clen) in compress_max_lens.iter().enumerate() {
                compress_kv.push(UvaAtsBuf::alloc(max_batch * clen * ds41::HEAD_DIM)?);
                index_k.push(UvaAtsBuf::alloc(max_batch * clen * ds41::INDEX_HEAD_DIM)?);
                if src < 3 {
                    comp_kv_state.push(DeviceBuf::alloc(max_batch * COMP_STATE_RING * ds41::HEAD_DIM)?);
                    comp_sc_state.push(DeviceBuf::alloc(max_batch * COMP_STATE_RING * ds41::HEAD_DIM)?);
                }
            }
        }
        let max_cand_blocks = if full {
            max_seq_len.div_ceil(ds41::CANDIDATE_BLOCK_SIZE)
        } else {
            1
        };

        Ok(Self {
            max_batch,
            h_hc: DeviceBuf::alloc(max_batch * hc * d)?,
            h_hc_alt: DeviceBuf::alloc(max_batch * hc * d)?,
            h_flat: DeviceBuf::alloc(max_batch * d)?,
            h_norm: DeviceBuf::alloc(max_batch * d)?,
            pre_mix: DeviceBuf::alloc(max_batch * hc)?,
            post_mix: DeviceBuf::alloc(max_batch * hc)?,
            comb_mix: DeviceBuf::alloc(max_batch * hc * hc)?,
            next_pre_mix: DeviceBuf::alloc(max_batch * hc)?,
            qr: DeviceBuf::alloc(max_batch * (ds41::Q_LORA_RANK + ds41::HEAD_DIM))?,
            q: DeviceBuf::alloc(max_batch * q_dim)?,
            kv_cur: DeviceBuf::alloc(max_batch * ds41::HEAD_DIM)?,
            attn_out: DeviceBuf::alloc(max_batch * q_dim)?,
            o_lora: DeviceBuf::alloc(max_batch * o_dim)?,
            sub_out: DeviceBuf::alloc(max_batch * d)?,
            gate_logits: DeviceBuf::alloc(max_batch * ds41::N_ROUTED_EXPERTS)?,
            moe_weights: DeviceBuf::alloc(max_batch * ds41::NUM_EXPERTS_PER_TOK)?,
            moe_indices: DeviceBuf::alloc(max_batch * ds41::NUM_EXPERTS_PER_TOK)?,
            ffn_gate: DeviceBuf::alloc(max_batch * inter * 2)?,
            ffn_up: DeviceBuf::alloc(max_batch * inter)?,
            ffn_act: DeviceBuf::alloc(max_batch * inter)?,
            moe_act: DeviceBuf::alloc(max_batch * ds41::NUM_EXPERTS_PER_TOK * inter)?,
            sub_out_f32: DeviceBuf::alloc(max_batch * d)?,
            moe_w2_partial_f32: DeviceBuf::alloc(max_batch * ds41::NUM_EXPERTS_PER_TOK * d)?,
            moe_group_ws: DeviceBuf::alloc(4096)?,
            expert_out: DeviceBuf::alloc(max_batch * d)?,
            window_kv: DeviceBuf::alloc(
                num_layers * max_batch * WINDOW_RING_CAP * ds41::HEAD_DIM,
            )?,
            logits: DeviceBuf::alloc(max_batch * vocab_size)?,
            out_ids: UvaPinnedBuf::alloc(max_batch)?,
            d_sample_temps: UvaPinnedBuf::alloc(max_batch)?,
            d_sample_top_ps: UvaPinnedBuf::alloc(max_batch)?,
            d_sample_rng_u: UvaPinnedBuf::alloc(max_batch)?,
            d_token_ids: UvaPinnedBuf::alloc(max_batch)?,
            d_pos_ids: UvaPinnedBuf::alloc(max_batch)?,
            d_init_pre: DeviceBuf::alloc(max_batch * hc)?,
            d_win_idxs: DeviceBuf::alloc(max_batch * 8)?,
            d_layer_uva_miss: {
                let mut m = UvaPinnedBuf::alloc(num_layers.max(1) * 8)?;
                m.as_mut_slice().fill(-1);
                m
            },
            d_layer_used_mask: {
                let mut u = UvaPinnedBuf::alloc(num_layers.max(1) * 6)?;
                u.as_mut_slice().fill(0);
                u
            },
            max_seq_len,
            d_seq_slots: UvaPinnedBuf::alloc(max_batch)?,
            d_active_topk_idxs: DeviceBuf::alloc(max_batch * (ds41::SLIDING_WINDOW + ds41::INDEX_TOPK))?,
            engram_emb_uva: [
                UvaPinnedBuf::alloc(if full { max_batch * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM } else { 1 })?,
                UvaPinnedBuf::alloc(if full { max_batch * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM } else { 1 })?,
            ],
            d_engram_ready: {
                let mut f = UvaPinnedBuf::alloc(2)?;
                f.as_mut_slice().fill(0);
                f
            },
            d_engram_expected: {
                let mut f = UvaPinnedBuf::alloc(1)?;
                f.as_mut_slice().fill(0);
                f
            },
            engram_kv_proj: DeviceBuf::alloc(if full { max_batch * (hc + 1) * d } else { 1 })?,
            qr_norm: DeviceBuf::alloc(max_batch * ds41::Q_LORA_RANK)?,
            comp_kv_f32: DeviceBuf::alloc(max_batch * ds41::HEAD_DIM)?,
            comp_sc_f32: DeviceBuf::alloc(max_batch * ds41::HEAD_DIM)?,
            comp_latent: DeviceBuf::alloc(max_batch * ds41::HEAD_DIM)?,
            idx_k_raw_f32: DeviceBuf::alloc(max_batch * ds41::INDEX_HEAD_DIM)?,
            idx_q_bf16: DeviceBuf::alloc(max_batch * ds41::INDEX_N_HEADS * ds41::INDEX_HEAD_DIM)?,
            idx_w_f32: DeviceBuf::alloc(max_batch * ds41::INDEX_N_HEADS)?,
            idx_score_scratch: DeviceBuf::alloc(max_batch * max_seq_len)?,
            cand_block_scores: DeviceBuf::alloc(max_batch * max_cand_blocks)?,
            cand_blocks: DeviceBuf::alloc(if full {
                max_batch * ds41::CANDIDATE_TOPK_BLOCKS
            } else {
                1
            })?,
            compress_kv,
            compress_max_lens,
            index_k,
            comp_kv_state,
            comp_sc_state,
        })
    }
}

/// Double-buffered Grace UVA pinned input bank for zero-bubble pipelined large-chunk prefill (0 HBM).
pub struct PrefillInputBank {
    pub d_token_ids: UvaPinnedBuf<u32>,         // [max_m]
    pub d_pos_ids: UvaPinnedBuf<i32>,           // [max_m]
    pub d_seq_slots: UvaPinnedBuf<i32>,         // [max_m]
    pub engram_emb_uva: [UvaPinnedBuf<u16>; 2], // [max_m * 6144] x 2
    pub done_ev: CudaEvent,
    pub in_flight: bool,
}

impl PrefillInputBank {
    fn alloc(max_m: usize) -> Result<Self> {
        Ok(Self {
            d_token_ids: UvaPinnedBuf::alloc(max_m)?,
            d_pos_ids: UvaPinnedBuf::alloc(max_m)?,
            d_seq_slots: UvaPinnedBuf::alloc(max_m)?,
            engram_emb_uva: [
                UvaPinnedBuf::alloc(max_m * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM)?,
                UvaPinnedBuf::alloc(max_m * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM)?,
            ],
            done_ev: CudaEvent::new()?,
            in_flight: false,
        })
    }
}

/// Dedicated reusable large-chunk prefill scratch (`PREFILL_MAX_M = 4096`, `PREFILL_ATTN_STRIP_M = 512`).
/// Uses ~588 MiB `HBM3e` for activations (aliasing `moe_a_f16`+`moe_act_f16` inside dead `h_hc` during `MoE`
/// and `dspark_main_hidden` inside dead `cand_blocks` at layers 37..39) plus an adaptive multi-bank
/// Copy-Engine HBM staging ring (`2..=12` banks x `4` experts, dynamically sized from free HBM while
/// always leaving >= 384 MiB safety headroom) so cold Grace-C2C copies hide deeply behind HBM `MoE`!
pub struct PrefillScratch {
    pub max_m: usize,
    pub strip_m: usize,
    /// `[max_m, 4, 5120]` BF16 (160 MiB at M=4096). Also aliases `moe_a_f16` `[0..max_m*5120)` and
    /// `moe_act_f16` `[max_m*5120..max_m*(5120+6*2304))` during routed `MoE` when `h_a` is dead!
    pub h_hc: DeviceBuf<u16>,
    pub h_hc_alt: DeviceBuf<u16>,         // [4096, 4, 5120] (160.0 MiB)
    pub h_norm: DeviceBuf<u16>,           // [4096, 5120]    (40.0 MiB)
    pub pre_mix: DeviceBuf<f32>,          // [4096, 4]
    pub post_mix: DeviceBuf<f32>,         // [4096, 4]
    pub comb_mix: DeviceBuf<f32>,         // [4096, 16]
    pub next_pre_mix: DeviceBuf<f32>,     // [4096, 4]
    pub d_init_pre: DeviceBuf<f32>,       // [4096, 4]
    // 512-token strip-sized attention/Engram/shared buffers (0 extra HBM vs M=512!):
    pub qr: DeviceBuf<u16>,               // [512, 1792]     (1.75 MiB)
    pub qr_norm: DeviceBuf<u16>,          // [512, 1280]     (1.25 MiB)
    pub q_or_shared: DeviceBuf<u16>,      // [512, 32768]    (32.0 MiB: attn Q or Engram kv_proj)
    pub o_lora: DeviceBuf<u16>,           // [512, 8192]     (8.0 MiB)
    pub ffn_gate: DeviceBuf<u16>,         // [512, 4608]     (4.5 MiB)
    pub comp_kv_f32: DeviceBuf<f32>,      // [512, 512]
    pub comp_sc_f32: DeviceBuf<f32>,      // [512, 512]
    pub comp_latent: DeviceBuf<u16>,      // [512, 512]
    pub idx_k_raw_f32: DeviceBuf<f32>,    // [512, 128]
    pub idx_q_bf16: DeviceBuf<u16>,       // [512, 4096]     (4.0 MiB)
    pub idx_w_f32: DeviceBuf<f32>,        // [512, 32]
    // Full-chunk M<=8192 MoE & cross-layer attention index buffers (sub_out & gate_logits stay strip-sized!):
    pub sub_out: DeviceBuf<u16>,          // [512, 5120]     (5.0 MiB; shared expert streams into sub_out_f32!)
    pub sub_out_f32: DeviceBuf<f32>,      // [8192, 5120]    (160.0 MiB)
    pub gate_logits: DeviceBuf<f32>,      // [512, 384]      (0.75 MiB; router runs in <=512 strips!)
    pub moe_weights: DeviceBuf<f32>,      // [8192, 6]
    pub moe_indices: DeviceBuf<i32>,      // [8192, 6]
    pub moe_group_ws: DeviceBuf<i32>,     // [65536]
    pub prefill_win_kv: DeviceBuf<u16>,   // [1024, 512]     (1.0 MiB rolling ring!)
    pub d_active_topk_idxs: DeviceBuf<i32>, // [8192, 640]   (20.0 MiB)
    /// `[8192, 2048]` i32 (64.0 MiB, live L20..L36). Also aliases `dspark_main_hidden`
    /// (`[512, 3, 5120]` BF16 = 15.0 MiB) at layers 37..39 after L36 finishes!
    pub cand_blocks: DeviceBuf<i32>,
    // Adaptive multi-bank HBM cold-expert Copy-Engine staging ring (`cold_stage_banks * cold_stage_per_bank * EXP_STRIDE`)
    pub cold_stage_slab: Option<DeviceBuf<u8>>,
    pub cold_stage_banks: usize,
    pub cold_stage_per_bank: usize,
    pub ev_routes_ready: CudaEvent,
    pub ev_stage_dma_done: Vec<CudaEvent>,
    pub ev_stage_comp_done: Vec<CudaEvent>,
    /// Monotonic cross-layer & cross-chunk cold-stage ring cursor + per-bank armed flags
    /// (verified by `specs/Gb300Engine.tla`: prevents L+1 `swap_stream` overwriting L's bank).
    pub stage_bank_cursor: AtomicUsize,
    pub stage_bank_used: Vec<AtomicBool>,
    // Grace UVA pinned staging (0 HBM! 2-bank ping-pong removes inter-chunk stream.sync stalls!)
    pub d_cold_meta_uva: UvaPinnedBuf<i32>, // [1 + 3 * 384] ATS cold-expert tile metadata
    pub d_zero_slots: UvaPinnedBuf<i32>,    // [512] (all zeros)
    pub input_banks: [PrefillInputBank; 2],
    pub input_bank_idx: usize,
    pub prefetched_engram: Option<PrefetchedEngram>,
    pub approx_hbm_bytes: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefetchedEngram {
    pub bank_idx: usize,
    pub seq_slot: i32,
    pub start_pos: usize,
    pub len: usize,
    pub init_hist: [i64; 3],
    pub tokens_hash: u64,
}

#[inline]
fn hash_prefill_tokens(tokens: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &t in tokens {
        h ^= u64::from(t);
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

impl PrefillScratch {
    pub fn alloc(max_m: usize, stream: &CudaStream) -> Result<Self> {
        ensure!(
            max_m > 0 && max_m <= PREFILL_MAX_M,
            "PrefillScratch::alloc max_m ({max_m}) must be in 1..={PREFILL_MAX_M}"
        );
        let strip_m = max_m.min(PREFILL_ATTN_STRIP_M);
        let d = ds41::HIDDEN_SIZE;
        let hc = ds41::HC_MULT;
        let inter = ds41::MOE_INTERMEDIATE_SIZE;
        let q_dim = ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM;
        let o_dim = ds41::O_GROUPS * ds41::O_LORA_RANK;
        let shared_elems = (strip_m * q_dim).max(strip_m * (hc + 1) * d);

        // Verify non-overlapping alias capacities at allocation time.
        let hc_elems = max_m * hc * d;
        let moe_alias_elems = max_m * d + max_m * ds41::NUM_EXPERTS_PER_TOK * inter;
        ensure!(
            moe_alias_elems <= hc_elems,
            "h_hc alias overflow: moe_alias_elems={moe_alias_elems} > hc_elems={hc_elems}"
        );
        let cand_bytes = max_m * ds41::CANDIDATE_TOPK_BLOCKS * std::mem::size_of::<i32>();
        let dspark_hidden_bytes = PREFILL_DSPARK_TAIL_M.min(max_m) * 3 * d * std::mem::size_of::<u16>();
        let cand_elems = cand_bytes.max(dspark_hidden_bytes).div_ceil(std::mem::size_of::<i32>());
        let group_ws_elems = 65_536usize;

        let est_act_bytes =
            (hc_elems * 2) * 2
            + max_m * d * 2       // h_norm
            + strip_m * d * 2     // sub_out (strip-sized!)
            + max_m * d * 4       // sub_out_f32
            + max_m * (4 + 4 + 16 + 4 + 4) * 4
            + strip_m * (ds41::Q_LORA_RANK + ds41::HEAD_DIM + ds41::Q_LORA_RANK) * 2
            + shared_elems * 2
            + strip_m * o_dim * 2
            + strip_m * inter * 2 * 2
            + strip_m * ds41::N_ROUTED_EXPERTS * 4 // gate_logits (strip-sized!)
            + max_m * ds41::NUM_EXPERTS_PER_TOK * 8
            + group_ws_elems * 4
            + PREFILL_WIN_RING * ds41::HEAD_DIM * 2
            + strip_m * (ds41::HEAD_DIM * 10 + ds41::INDEX_HEAD_DIM * 4 + ds41::INDEX_N_HEADS * ds41::INDEX_HEAD_DIM * 2 + ds41::INDEX_N_HEADS * 4)
            + max_m * (ds41::SLIDING_WINDOW + ds41::INDEX_TOPK) * 4
            + cand_elems * 4;

        // Pre-check free HBM before allocating large M (> 4096) so we strictly preserve
        // >= PREFILL_HBM_RESERVE_BYTES (384 MiB) + at least 2 full 4-expert Copy-Engine staging banks!
        if max_m > 4096 {
            let mut free_pre = 0usize;
            let mut total_pre = 0usize;
            let _ = unsafe { ffi::ds_cuda_mem_info(&raw mut free_pre, &raw mut total_pre) };
            let min_stage = 2 * PREFILL_STAGE_MAX_PER_BANK * EXP_STRIDE;
            let need = est_act_bytes + min_stage + PREFILL_HBM_RESERVE_BYTES;
            ensure!(
                free_pre >= need,
                "PrefillScratch max_m={max_m} requires {:.1} MiB (act={:.1} + 2x4 stage={:.1} + reserve=384) > free {:.1} MiB",
                need as f64 / (1024.0 * 1024.0),
                est_act_bytes as f64 / (1024.0 * 1024.0),
                min_stage as f64 / (1024.0 * 1024.0),
                free_pre as f64 / (1024.0 * 1024.0),
            );
        }

        let mut d_init_pre = DeviceBuf::<f32>::alloc(max_m * hc)?;
        let mut init_pre = Vec::with_capacity(max_m * hc);
        for _ in 0..max_m {
            init_pre.extend_from_slice(&[1.0f32, 0.0, 0.0, 0.0]);
        }
        d_init_pre.copy_from_host(&init_pre, stream)?;

        let mut d_zero_slots = UvaPinnedBuf::<i32>::alloc(strip_m)?;
        d_zero_slots.as_mut_slice().fill(0);
        let mut d_cold_meta_uva = UvaPinnedBuf::<i32>::alloc(1 + 3 * ds41::N_ROUTED_EXPERTS)?;
        d_cold_meta_uva.as_mut_slice().fill(0);

        let h_hc = DeviceBuf::alloc(hc_elems)?;
        let h_hc_alt = DeviceBuf::alloc(hc_elems)?;
        let h_norm = DeviceBuf::alloc(max_m * d)?;
        let pre_mix = DeviceBuf::alloc(max_m * hc)?;
        let post_mix = DeviceBuf::alloc(max_m * hc)?;
        let comb_mix = DeviceBuf::alloc(max_m * hc * hc)?;
        let next_pre_mix = DeviceBuf::alloc(max_m * hc)?;
        let qr = DeviceBuf::alloc(strip_m * (ds41::Q_LORA_RANK + ds41::HEAD_DIM))?;
        let qr_norm = DeviceBuf::alloc(strip_m * ds41::Q_LORA_RANK)?;
        let q_or_shared = DeviceBuf::alloc(shared_elems)?;
        let o_lora = DeviceBuf::alloc(strip_m * o_dim)?;
        let ffn_gate = DeviceBuf::alloc(strip_m * inter * 2)?;
        let comp_kv_f32 = DeviceBuf::alloc(strip_m * ds41::HEAD_DIM)?;
        let comp_sc_f32 = DeviceBuf::alloc(strip_m * ds41::HEAD_DIM)?;
        let comp_latent = DeviceBuf::alloc(strip_m * ds41::HEAD_DIM)?;
        let idx_k_raw_f32 = DeviceBuf::alloc(strip_m * ds41::INDEX_HEAD_DIM)?;
        let idx_q_bf16 = DeviceBuf::alloc(strip_m * ds41::INDEX_N_HEADS * ds41::INDEX_HEAD_DIM)?;
        let idx_w_f32 = DeviceBuf::alloc(strip_m * ds41::INDEX_N_HEADS)?;
        let sub_out = DeviceBuf::alloc(strip_m * d)?;
        let sub_out_f32 = DeviceBuf::alloc(max_m * d)?;
        let gate_logits = DeviceBuf::alloc(strip_m * ds41::N_ROUTED_EXPERTS)?;
        let moe_weights = DeviceBuf::alloc(max_m * ds41::NUM_EXPERTS_PER_TOK)?;
        let moe_indices = DeviceBuf::alloc(max_m * ds41::NUM_EXPERTS_PER_TOK)?;
        let moe_group_ws = DeviceBuf::alloc(group_ws_elems)?;
        let prefill_win_kv = DeviceBuf::alloc(PREFILL_WIN_RING * ds41::HEAD_DIM)?;
        let d_active_topk_idxs = DeviceBuf::alloc(max_m * (ds41::SLIDING_WINDOW + ds41::INDEX_TOPK))?;
        let cand_blocks = DeviceBuf::alloc(cand_elems)?;

        // Adaptive multi-bank HBM cold-expert Copy-Engine staging ring:
        // Query live free HBM, strictly keep PREFILL_HBM_RESERVE_BYTES (384 MiB) free, and size
        // 2..=12 ring banks of 4 experts each so swap_stream stays saturated across the full HBM MoE phase!
        let mut free_b = 0usize;
        let mut total_b = 0usize;
        let _ = unsafe { ffi::ds_cuda_mem_info(&raw mut free_b, &raw mut total_b) };
        let avail_stage = free_b.saturating_sub(PREFILL_HBM_RESERVE_BYTES);
        let mut cold_stage_slab = None;
        let mut cold_stage_banks = 0usize;
        let mut cold_stage_per_bank = 0usize;

        let bank8_bytes = PREFILL_STAGE_MAX_PER_BANK * EXP_STRIDE;
        let target_banks8 = (avail_stage / bank8_bytes).min(PREFILL_STAGE_MAX_BANKS);
        if target_banks8 >= 2 {
            for nb in (2..=target_banks8).rev() {
                if let Ok(buf) = DeviceBuf::<u8>::alloc(nb * bank8_bytes) {
                    cold_stage_slab = Some(buf);
                    cold_stage_banks = nb;
                    cold_stage_per_bank = PREFILL_STAGE_MAX_PER_BANK;
                    break;
                }
            }
        }
        if cold_stage_slab.is_none() {
            for &per_bank in &[8usize, 4usize, 2usize, 1usize] {
                let bytes = 2 * per_bank * EXP_STRIDE;
                if bytes <= avail_stage
                    && let Ok(buf) = DeviceBuf::<u8>::alloc(bytes) {
                        cold_stage_slab = Some(buf);
                        cold_stage_banks = 2;
                        cold_stage_per_bank = per_bank;
                        break;
                    }
            }
        }

        let mut ev_stage_dma_done = Vec::with_capacity(cold_stage_banks);
        let mut ev_stage_comp_done = Vec::with_capacity(cold_stage_banks);
        for _ in 0..cold_stage_banks {
            ev_stage_dma_done.push(CudaEvent::new()?);
            ev_stage_comp_done.push(CudaEvent::new()?);
        }

        let approx_hbm_bytes = est_act_bytes + cold_stage_banks * cold_stage_per_bank * EXP_STRIDE;

        Ok(Self {
            max_m,
            strip_m,
            h_hc,
            h_hc_alt,
            h_norm,
            pre_mix,
            post_mix,
            comb_mix,
            next_pre_mix,
            d_init_pre,
            qr,
            qr_norm,
            q_or_shared,
            o_lora,
            ffn_gate,
            comp_kv_f32,
            comp_sc_f32,
            comp_latent,
            idx_k_raw_f32,
            idx_q_bf16,
            idx_w_f32,
            sub_out,
            sub_out_f32,
            gate_logits,
            moe_weights,
            moe_indices,
            moe_group_ws,
            prefill_win_kv,
            d_active_topk_idxs,
            cand_blocks,
            cold_stage_slab,
            cold_stage_banks,
            cold_stage_per_bank,
            ev_routes_ready: CudaEvent::new()?,
            ev_stage_dma_done,
            ev_stage_comp_done,
            stage_bank_cursor: AtomicUsize::new(0),
            stage_bank_used: (0..cold_stage_banks)
                .map(|_| AtomicBool::new(false))
                .collect(),
            d_cold_meta_uva,
            d_zero_slots,
            input_banks: [PrefillInputBank::alloc(max_m)?, PrefillInputBank::alloc(max_m)?],
            input_bank_idx: 0,
            prefetched_engram: None,
            approx_hbm_bytes,
        })
    }

    #[inline]
    pub fn moe_a_f16_ptr(&self) -> *mut u16 {
        self.h_hc.as_ptr().cast_mut()
    }

    #[inline]
    pub fn moe_act_f16_ptr(&self) -> *mut u16 {
        unsafe { self.h_hc.as_ptr().cast_mut().add(self.max_m * ds41::HIDDEN_SIZE) }
    }

    #[inline]
    pub fn dspark_main_hidden_ptr(&self) -> *mut u16 {
        self.cand_blocks.as_ptr() as *mut u16
    }
}

/// Compute compact `(score_stride, cand_block_stride, batch_tokens)` so large-chunk prefill strips
/// pack up to full `sub_m` (512) tokens into the existing `idx_score_scratch` (64 MiB) and
/// `cand_block_scores` (8 MiB) with zero extra `HBM3e`, while scaling down cleanly to 16 at 1M context.
pub(crate) fn prefill_indexer_compact_plan(
    max_pos_in_strip: usize,
    sub_m: usize,
    compress_ratio: usize,
    max_comp_len: usize,
    cand_mode: i32,
    score_scratch_elems: usize,
    cand_block_scores_elems: usize,
) -> (usize, usize, usize) {
    let comp_needed = ((max_pos_in_strip + 1) / compress_ratio.max(1))
        .min(max_comp_len)
        .max(1);
    let cand_span = ds41::CANDIDATE_TOPK_BLOCKS * ds41::CANDIDATE_BLOCK_SIZE;
    // Up to 40k compressed len, keep score_stride = comp_needed even in cand_mode == 2 so
    // native Blackwell tcgen05 M=128xN=256 shared-K scoring (3.85x faster than scattered
    // per-token candidate reads!) runs across 8 tokens/CTA while Stage 2 filters exact
    // candidate blocks; above 40k (incl. 64k..1M), cap to cand_span for O(1) scaling.
    let raw_score_stride = if cand_mode == 2 && comp_needed > 40_960 {
        cand_span
    } else {
        comp_needed
    };
    let score_stride = raw_score_stride
        .next_multiple_of(16)
        .min(max_comp_len.max(16));
    let raw_cand_stride = comp_needed.div_ceil(ds41::CANDIDATE_BLOCK_SIZE).max(1);
    let max_cand_blocks = max_comp_len.div_ceil(ds41::CANDIDATE_BLOCK_SIZE).max(1);
    let cand_block_stride = raw_cand_stride
        .next_multiple_of(16)
        .min(max_cand_blocks.max(16));

    let cap_scores = (score_scratch_elems / score_stride).max(1);
    let cap_cands = if cand_mode == 1 {
        (cand_block_scores_elems / cand_block_stride).max(1)
    } else {
        usize::MAX
    };
    let raw_batch = sub_m.min(cap_scores).min(cap_cands).max(1);
    let batch = if raw_batch == sub_m || raw_batch < 16 {
        raw_batch
    } else {
        raw_batch & !15
    };
    (score_stride, cand_block_stride, batch)
}

/// Decompose a count `rem` into power-of-2 strips capped at `cap` (matching pre-warmed cuBLASLt sizes).
#[inline]
pub(crate) fn prefill_strip_pow2(rem: usize, cap: usize) -> usize {
    let c = rem.min(cap);
    if c == 0 {
        return 0;
    }
    1usize << (usize::BITS - 1 - c.leading_zeros())
}

/// Compute which 128-token `WindowBlock` indices complete during a prefill chunk `[start_pos .. start_pos + k)`
/// strictly before `prompt_len` (matching `capture_prefill_window_block` semantics).
pub(crate) fn prefill_completed_window_blocks(
    existing_blocks: usize,
    start_pos: usize,
    k: usize,
    prompt_len: usize,
    max_blocks: usize,
) -> Vec<usize> {
    let end_pos = start_pos.saturating_add(k);
    let mut blocks = Vec::new();
    let mut b_idx = existing_blocks;
    while b_idx < max_blocks {
        let b_end = (b_idx + 1) * PREFIX_WIN_BLOCK;
        let b_start = b_idx * PREFIX_WIN_BLOCK;
        if b_end > end_pos || b_end >= prompt_len {
            break;
        }
        // Only capture if all tokens in `[b_start .. b_end)` are available in `prefill_win_kv`
        // (either copied from the prior 128-token sliding window or computed in this chunk).
        if b_start < start_pos.saturating_sub(ds41::SLIDING_WINDOW) {
            break;
        }
        blocks.push(b_idx);
        b_idx += 1;
    }
    blocks
}

/// Determine whether a large-chunk prefill step `[start_pos .. start_pos + k)` needs `DSpark` KV seeding.
/// Needed when capturing 128-token prefix blocks (`mtp_window_kv`), when approaching `prompt_len`
/// (within `WINDOW_RING_CAP = 256` tokens), when approaching a shared-prefix `target`, or on final chunk.
#[cfg(test)]
pub(crate) fn prefill_needs_dspark_seed(
    start_pos: usize,
    k: usize,
    prompt_len: usize,
    target: Option<usize>,
    is_final: bool,
    has_pending_blocks: bool,
) -> bool {
    if is_final || has_pending_blocks {
        return true;
    }
    let end_pos = start_pos.saturating_add(k);
    if end_pos.saturating_add(WINDOW_RING_CAP) >= prompt_len {
        return true;
    }
    if let Some(t) = target
        && end_pos.saturating_add(WINDOW_RING_CAP) >= t {
            return true;
        }
    false
}

/// One DSpark-5 MTP draft transformer layer (`mtp.{0,1,2}`: dense weights + top-80 hot MXFP4 experts in `HBM3e`, 48 cold in Grace UVA).
pub struct DsparkLayerWeights {
    pub attn_norm: DeviceBuf<u16>,
    pub ffn_norm: DeviceBuf<u16>,
    pub hc_attn_fn: DeviceBuf<f32>,
    pub hc_attn_scale: DeviceBuf<f32>,
    pub hc_attn_base: DeviceBuf<f32>,
    pub hc_ffn_fn: DeviceBuf<f32>,
    pub hc_ffn_scale: DeviceBuf<f32>,
    pub hc_ffn_base: DeviceBuf<f32>,
    pub wq_a_kv: Fp8Weight,
    pub wkv: Fp8Weight,
    pub q_norm: DeviceBuf<u16>,
    pub wq_b: Fp8Weight,
    pub kv_norm: DeviceBuf<u16>,
    pub attn_sink: DeviceBuf<f32>,
    pub wo_a: Fp8Weight,
    pub wo_b: Fp8Weight,
    pub gate_weight: DeviceBuf<u16>,
    pub gate_bias: DeviceBuf<f32>,
    pub shared_w13: Fp8Weight,
    pub shared_w2: Fp8Weight,
    pub hbm_expert_slab: Option<DeviceBuf<u8>>,
    pub uva_expert_slab: Option<UvaPinnedBuf<u8>>,
    pub expert_ptr_table: DeviceBuf<ffi::DsMxfp4ExpertPtrs>,
}

/// Input descriptor for one sequence participating in batched multi-stream `DSpark` decode (`B = 2..=4`).
pub struct DsparkBatchItem {
    pub seq_slot: i32,
    pub pos: usize,
    pub tok_cur: u32,
    pub init_hist: [i64; 3],
    pub max_emit: usize,
    pub ignore_eos: bool,
    pub temperature: f32,
    pub top_p: f32,
    pub rng_state: u64,
}

/// Complete DeepSeek-V4.1 DSpark-5 (3-layer MTP) native draft engine on GB300 SM103.
pub struct DsparkState {
    pub main_proj: Fp8Weight,            // [5120, 15360] FP8
    pub main_norm: DeviceBuf<u16>,       // [5120] BF16
    pub final_norm: DeviceBuf<u16>,      // [5120] BF16
    pub markov_embed: DeviceBuf<u16>,    // [129280, 256] BF16
    pub markov_head: DeviceBuf<u16>,     // [129280, 256] BF16
    pub layers: Vec<DsparkLayerWeights>, // 3 MTP layers
    pub main_hidden: DeviceBuf<u16>,     // [max_batch, 3 * 5120] BF16
    pub main_x_raw: DeviceBuf<u16>,      // [max_batch, 5120] BF16
    pub main_x: DeviceBuf<u16>,          // [max_batch, 5120] BF16
    pub main_kv_raw: DeviceBuf<u16>,     // [max_batch, 512] BF16
    pub window_kv: DeviceBuf<u16>,       // [3, max_batch, 256, 512] BF16
    pub self_kv: DeviceBuf<u16>,         // [5, 512] BF16
    pub d_seed_pos: UvaPinnedBuf<i32>,   // [max_batch]
    pub d_seed_slots: UvaPinnedBuf<i32>, // [max_batch]
    pub d_draft_tids: UvaPinnedBuf<u32>, // [5]
    pub d_draft_pos: UvaPinnedBuf<i32>,  // [5]
    pub d_draft_slots: UvaPinnedBuf<i32>,// [5]
    pub d_start_pos: UvaPinnedBuf<i32>,  // [1]
    pub d_topk_idxs: DeviceBuf<i32>,       // [5, 128 + 5]
    pub d_out_ids: UvaPinnedBuf<u32>,      // [6]: [0]=first_tok, [1..6]=draft[0..5]
    /// Persistent Markov-augmented draft logits `[5, vocab]` (2.47 MiB HBM) for B=1 rejection sampling.
    pub draft_logits: DeviceBuf<f32>,
    /// Multi-stream batched draft logits `[12, vocab]` (5.93 MiB HBM) for B=2..=4 (2x5=10, 3x4=12, 4x3=12).
    pub draft_logits_batch: DeviceBuf<f32>,
    pub d_batch_draft_ids: UvaPinnedBuf<u32>, // [12]
    pub d_prob_temp: UvaPinnedBuf<f32>,    // [1]
    pub d_prob_top_p: UvaPinnedBuf<f32>,   // [1]
    pub d_prob_rng_u: UvaPinnedBuf<f32>,   // [5]
    pub d_reject_params: UvaPinnedBuf<f32>,// [8]: temp, top_p, u_acc[0..5], u_tail
    pub d_reject_tokens: UvaPinnedBuf<u32>,// [6]
    pub d_reject_count: UvaPinnedBuf<u32>, // [1]
    pub draft_graph: Option<CudaGraphExec>,
    pub draft_prob_graph: Option<CudaGraphExec>,
    pub draft_prob_graph_k3: Option<CudaGraphExec>,
    pub draft_prob_graph_k2: Option<CudaGraphExec>,
    pub draft_prob_graph_k1: Option<CudaGraphExec>,
    /// Dedicated B=6 stochastic verify CUDA Graph: L0..L39 + `lm_head` + fused `ds_dspark_reject_sample_f32`
    /// overlapped with `aux_stream` `DSpark` KV seeding (skips dead `argmax` + eliminates 1 CPU sync + 9 ungraphed launches!).
    pub verify_prob_graph_b6: Option<CudaGraphExec>,
    pub seed_graphs: HashMap<usize, CudaGraphExec>,
}

/// One 128-token block of sliding-window KV (40 backbone + 3 MTP layers) stored in plain Grace RAM.
/// `Arc`-shared across derived `PrefixSnapshot`s so multi-turn conversations never duplicate history,
/// and populated from a pre-allocated 2-bank pinned bounce pool (ZERO per-block `cudaHostAlloc`!).
const PREFIX_WIN_BLOCK: usize = 128; // matches SLIDING_WINDOW (half of WINDOW_RING_CAP = 256)
const MAX_PREFIX_WIN_BLOCKS_PER_SNAP: usize = 1024; // up to 131,072 tokens of partial-prefix reuse (0 HBM, Grace LRU cap)
const MAX_WIN_BOUNCE_SLOTS: usize = PREFILL_MAX_M / PREFIX_WIN_BLOCK; // 64 blocks per M<=8192 chunk
const MAX_MTP_BOUNCE_SLOTS: usize = PREFILL_DSPARK_TAIL_M / PREFIX_WIN_BLOCK; // 4 blocks in trailing 512

struct WindowBlock {
    window_kv: Vec<u16>,             // [40, 128, 512] = 5.24 MiB plain Grace RAM (0 cudaHostAlloc!)
    mtp_window_kv: Option<Vec<u16>>, // [3, 128, 512] = 0.39 MiB plain Grace RAM
    approx_bytes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PendingWinBlock {
    seq_slot: usize,
    block_idx: usize,
    bounce_slot: usize,
    mtp_bounce_slot: Option<usize>,
}

/// One ping-pong bank of pre-allocated pinned Grace UVA bounce buffers for async D2H `WindowBlock` capture.
struct WinBlockBounceBank {
    window_kv: UvaPinnedBuf<u16>,     // [MAX_WIN_BOUNCE_SLOTS, n_layers, 128, 512] (~168 MiB Grace RAM)
    mtp_window_kv: UvaPinnedBuf<u16>, // [MAX_MTP_BOUNCE_SLOTS, 3, 128, 512] (~1.6 MiB Grace RAM)
    ready_ev: CudaEvent,
    dma_in_flight: bool,
    pending: Vec<PendingWinBlock>,
}

/// Reusable 2-bank pinned bounce pool allocated ONCE at model load (0 HBM, ~339 MiB Grace RAM).
struct WinBlockBouncePool {
    banks: [WinBlockBounceBank; 2],
    next_bank: usize,
    n_layers: usize,
    blk_elems: usize,
    /// Recycled already-faulted hugepage `window_kv` buffers (capped at 256 blocks ~1.3 GiB Grace RAM).
    free_win_bufs: Vec<Vec<u16>>,
}

const MAX_RECYCLED_WIN_BUFS: usize = 256;

impl WinBlockBouncePool {
    fn alloc(n_layers: usize) -> Result<Self> {
        let blk_elems = PREFIX_WIN_BLOCK * ds41::HEAD_DIM;
        let win_total = MAX_WIN_BOUNCE_SLOTS * n_layers * blk_elems;
        let mtp_total = MAX_MTP_BOUNCE_SLOTS * ds41::NUM_MTP_LAYERS * blk_elems;
        let make_bank = || -> Result<WinBlockBounceBank> {
            Ok(WinBlockBounceBank {
                window_kv: UvaPinnedBuf::alloc(win_total)?,
                mtp_window_kv: UvaPinnedBuf::alloc(mtp_total)?,
                ready_ev: CudaEvent::new()?,
                dma_in_flight: false,
                pending: Vec::with_capacity(MAX_WIN_BOUNCE_SLOTS),
            })
        };
        Ok(Self {
            banks: [make_bank()?, make_bank()?],
            next_bank: 0,
            n_layers,
            blk_elems,
            free_win_bufs: Vec::with_capacity(MAX_RECYCLED_WIN_BUFS),
        })
    }

    #[inline]
    fn recycle_blocks(&mut self, blocks: impl IntoIterator<Item = Arc<WindowBlock>>) {
        let want_elems = self.n_layers * self.blk_elems;
        for blk in blocks {
            if self.free_win_bufs.len() >= MAX_RECYCLED_WIN_BUFS {
                break;
            }
            if let Ok(wb) = Arc::try_unwrap(blk)
                && wb.window_kv.len() == want_elems
            {
                self.free_win_bufs.push(wb.window_kv);
            }
        }
    }

    fn drain_bank(
        &mut self,
        bank_idx: usize,
        slot_win_blocks: &mut [Vec<Arc<WindowBlock>>],
    ) -> Result<()> {
        let bank = &mut self.banks[bank_idx];
        if bank.dma_in_flight {
            bank.ready_ev.sync()?;
            bank.dma_in_flight = false;
        }
        if bank.pending.is_empty() {
            return Ok(());
        }
        let win_blk_elems = self.n_layers * self.blk_elems;
        let mtp_blk_elems = ds41::NUM_MTP_LAYERS * self.blk_elems;

        // Track per-slot expected block_idx and allocate/pop destination buffers sequentially on
        // the calling thread (zero mmap_lock contention across threads, 2 MiB THP, zero zero-fill).
        let mut expected_len = [0usize; 64];
        for (i, v) in slot_win_blocks.iter().enumerate() {
            if i < expected_len.len() {
                expected_len[i] = v.len();
            }
        }
        let mut jobs: Vec<(PendingWinBlock, Vec<u16>, Option<Vec<u16>>)> =
            Vec::with_capacity(bank.pending.len());
        for p in bank.pending.drain(..) {
            if p.seq_slot >= slot_win_blocks.len() {
                continue;
            }
            let cur_len = if p.seq_slot < expected_len.len() {
                expected_len[p.seq_slot]
            } else {
                slot_win_blocks[p.seq_slot].len()
            };
            if p.block_idx != cur_len {
                continue;
            }
            if p.seq_slot < expected_len.len() {
                expected_len[p.seq_slot] = cur_len + 1;
            }
            let window_kv = self
                .free_win_bufs
                .pop()
                .unwrap_or_else(|| alloc_u16_uninit_thp(win_blk_elems));
            let mtp_window_kv = p
                .mtp_bounce_slot
                .map(|_| alloc_u16_uninit_thp(mtp_blk_elems));
            jobs.push((p, window_kv, mtp_window_kv));
        }

        // Copy all pending WindowBlocks in parallel across all 72 Grace Neoverse-V2 cores!
        let win_sl = bank.window_kv.as_slice();
        let mtp_sl = bank.mtp_window_kv.as_slice();
        if jobs.len() >= 2 {
            jobs.par_iter_mut().for_each(|(p, window_kv, mtp_window_kv)| {
                let w_off = p.bounce_slot * win_blk_elems;
                window_kv.copy_from_slice(&win_sl[w_off..w_off + win_blk_elems]);
                if let (Some(ms), Some(buf)) = (p.mtp_bounce_slot, mtp_window_kv.as_mut()) {
                    let m_off = ms * mtp_blk_elems;
                    buf.copy_from_slice(&mtp_sl[m_off..m_off + mtp_blk_elems]);
                }
            });
        } else if let Some((p, window_kv, mtp_window_kv)) = jobs.first_mut() {
            let w_off = p.bounce_slot * win_blk_elems;
            par_copy_u16(window_kv, &win_sl[w_off..w_off + win_blk_elems]);
            if let (Some(ms), Some(buf)) = (p.mtp_bounce_slot, mtp_window_kv.as_mut()) {
                let m_off = ms * mtp_blk_elems;
                buf.copy_from_slice(&mtp_sl[m_off..m_off + mtp_blk_elems]);
            }
        }

        for (p, window_kv, mtp_window_kv) in jobs {
            let approx_bytes = win_blk_elems * 2
                + if mtp_window_kv.is_some() {
                    mtp_blk_elems * 2
                } else {
                    0
                };
            slot_win_blocks[p.seq_slot].push(Arc::new(WindowBlock {
                window_kv,
                mtp_window_kv,
                approx_bytes,
            }));
        }
        Ok(())
    }

    /// Drain both banks in strict chronological order (oldest `next_bank` first, newest `next_bank ^ 1` second).
    fn drain_all(&mut self, slot_win_blocks: &mut [Vec<Arc<WindowBlock>>]) -> Result<()> {
        let oldest = self.next_bank;
        let newest = oldest ^ 1;
        self.drain_bank(oldest, slot_win_blocks)?;
        self.drain_bank(newest, slot_win_blocks)?;
        Ok(())
    }

    fn count_pending_for_slot(&self, seq_slot: usize) -> usize {
        self.banks
            .iter()
            .flat_map(|b| b.pending.iter())
            .filter(|p| p.seq_slot == seq_slot)
            .count()
    }

    fn discard_slot(&mut self, seq_slot: usize) {
        for bank in &mut self.banks {
            bank.pending.retain(|p| p.seq_slot != seq_slot);
        }
    }
}

/// Allocate an uninitialized `Vec<u16>` backed by 2 MiB transparent hugepages (`MADV_HUGEPAGE`)
/// for buffers >= 2 MiB, eliminating single-threaded zero-fill and 4 KiB page-fault churn before
/// full-buffer parallel memcpy.
#[inline]
fn alloc_u16_uninit_thp(len: usize) -> Vec<u16> {
    if len == 0 {
        return Vec::new();
    }
    let mut v = Vec::with_capacity(len);
    let bytes = len * std::mem::size_of::<u16>();
    if bytes >= 2 * 1024 * 1024 {
        unsafe extern "C" {
            fn madvise(addr: *mut core::ffi::c_void, len: usize, advice: i32) -> i32;
        }
        const MADV_HUGEPAGE: i32 = 14;
        let ptr = v.as_mut_ptr() as usize;
        let page_aligned = ptr & !4095usize;
        let adj_len = bytes + (ptr - page_aligned);
        unsafe {
            let _ = madvise(page_aligned as *mut core::ffi::c_void, adj_len, MADV_HUGEPAGE);
        }
    }
    // SAFETY: Caller overwrites every element before reading; `u16` has no invalid bit patterns.
    unsafe {
        v.set_len(len);
    }
    v
}

/// Complete, bit-exact KV + `DSpark` + Engram snapshot for a shared prompt prefix stored in Grace UVA (0 HBM!).
/// 72-core parallel Grace memcpy for large ATS KV buffers (`>= 1 MiB` -> ~400 GB/s, zero CUDA calls).
#[inline]
fn par_copy_u16(dst: &mut [u16], src: &[u16]) {
    debug_assert_eq!(dst.len(), src.len());
    const PAR_THRESHOLD: usize = 512 * 1024; // 1 MiB
    if dst.len() < PAR_THRESHOLD {
        dst.copy_from_slice(src);
    } else {
        const CHUNK: usize = 128 * 1024; // 256 KiB per rayon task
        dst.par_chunks_mut(CHUNK)
            .zip(src.par_chunks(CHUNK))
            .for_each(|(d, s)| d.copy_from_slice(s));
    }
}

/// Zero-`cudaHostAlloc` Grace-RAM prefix snapshot!
/// `compress_kv` & `index_k` copy directly between plain Grace `Vec<u16>` and ATS `UvaAtsBuf<u16>`
/// via 72-core `par_copy_u16` (~0.4 ms at 50k tokens vs ~1,000 ms with per-turn `cudaHostAlloc`!).
/// `window_kv`, `mtp_window_kv`, and `comp_*_state` transfer through one pre-allocated pinned bounce buffer.
struct PrefixSnapshot {
    prefix_tokens: Vec<u32>,
    engram_hist: [i64; 3],
    window_kv: Vec<u16>,             // [40, 256, 512] (exact tail ring at prefix_tokens.len())
    mtp_window_kv: Option<Vec<u16>>, // [3, 256, 512]
    /// 128-token block history covering `[0 .. window_blocks.len() * 128)` for arbitrary partial-prefix reuse!
    window_blocks: Vec<Arc<WindowBlock>>,
    compress_kv: Vec<Vec<u16>>,      // 4 x [comp_len, 512]
    index_k: Vec<Vec<u16>>,          // 4 x [comp_len, 128]
    comp_kv_state: Vec<Vec<f32>>,    // 3 x [32, 512]
    comp_sc_state: Vec<Vec<f32>>,    // 3 x [32, 512]
    approx_bytes: usize,
    last_used: u64,
}

const MAX_PREFIX_SNAPSHOTS: usize = 64;
const MAX_PREFIX_SNAPSHOT_BYTES: usize = 16 * 1024 * 1024 * 1024; // 16 GiB Grace UVA LRU cap

/// Whether a prefill chunk `[cur .. cur + k)` must seed `DSpark`'s 128-token sliding-window KV cache.
///
/// `DSpark` attends only to the trailing `SLIDING_WINDOW` (128) tokens at decode time, while
/// tail-ring partial-prefix snapshots (`WINDOW_RING_CAP = 256`) can restore any strict prefix
/// within the trailing 256 tokens of `plen - 1`. Seeding chunks that overlap
/// `[plen - 257 .. plen)` (or `[target - 256 .. target)` for an explicit shared-prefix snapshot)
/// keeps decode and tail-ring partial-prefix snapshots 100% bit-exact while skipping >98% of
/// redundant `dspark_seed_kv` calls on long prompts.
pub(crate) fn prefill_chunk_needs_dspark_seed(
    cur: usize,
    k: usize,
    plen: usize,
    shared_target: Option<usize>,
) -> bool {
    let end = cur.saturating_add(k);
    if end > plen.saturating_sub(WINDOW_RING_CAP + 1) {
        return true;
    }
    if let Some(t) = shared_target
        && cur < t && end > t.saturating_sub(WINDOW_RING_CAP) {
            return true;
        }
    false
}

/// Whether the entire 128-token `WindowBlock` `[end_pos - 128 .. end_pos)` has valid `DSpark` KV
/// seeded in `dsp.window_kv` (so `capture_prefill_window_block` never copies unseeded state and
/// skips wasted `cudaHostAlloc` + D2H traffic on unseeded blocks).
pub(crate) fn prefill_block_has_dspark_seed(
    end_pos: usize,
    plen: usize,
    shared_target: Option<usize>,
    cached_tokens: usize,
    slot_dspark_synced: bool,
) -> bool {
    if end_pos < PREFIX_WIN_BLOCK {
        return false;
    }
    let blk_start = end_pos - PREFIX_WIN_BLOCK;
    if blk_start < cached_tokens && !slot_dspark_synced {
        return false;
    }
    if blk_start >= plen.saturating_sub(WINDOW_RING_CAP + 1) {
        return true;
    }
    if let Some(t) = shared_target
        && end_pos <= t && blk_start >= t.saturating_sub(WINDOW_RING_CAP) {
            return true;
        }
    false
}

#[derive(Debug, Clone, Copy)]
enum IdleWarmupTask {
    DsparkSeed(usize),
    DecodeGraph(usize),
    PrefillSmallGraph(usize),
    PrefillLargeStrip(usize),
}

/// Real DeepSeek-V4.1-Flash-1017 runner on NVIDIA GB300 SM103.
pub struct Gb300ModelRunner {
    pub device: Gb300Device,
    pub stream: CudaStream,
    pub aux_stream: CudaStream,
    /// Low-priority DMA Copy-Engine stream for zero-stall 2-phase async HBM<->UVA hot-swap promotion.
    pub swap_stream: CudaStream,
    /// Pending Phase-1 async H2D copies: (`layer_id`, `expert_id`, `dest_hbm_slot`, `swap_event_idx`).
    pub pending_swaps: VecDeque<(usize, usize, usize, usize)>,
    /// Per-swap completion events on `swap_stream` for zero-blocking immediate pre-verify commits.
    swap_events: Vec<CudaEvent>,
    swap_ev_cursor: usize,
    /// Pinned 2-bank commit + 1-bank evict patch staging for 1-launch Compute-Engine patching (0 H2D CE blocking!).
    commit_ptr_stage: [UvaPinnedBuf<ffi::DsExpertPtrPatch>; 2],
    commit_mask_stage: [UvaPinnedBuf<ffi::DsMaskPatch>; 2],
    commit_stage_bank: usize,
    evict_ptr_stage: UvaPinnedBuf<ffi::DsExpertPtrPatch>,
    evict_mask_stage: UvaPinnedBuf<ffi::DsMaskPatch>,
    /// Round-robin starting layer for fair cross-layer hot-swap promotion.
    pub swap_layer_cursor: usize,
    pub ev_fork_attn: CudaEvent,
    pub ev_join_kv: CudaEvent,
    pub ev_join_attn: CudaEvent,
    pub ev_fork_ffn: CudaEvent,
    pub ev_fork_shared: CudaEvent,
    pub ev_join_ffn: CudaEvent,
    pub step_arena: PinnedArena,
    pub embed_weight: Option<UvaPinnedBuf<u16>>,
    pub final_norm: DeviceBuf<u16>,
    pub head_weight: Option<DeviceBuf<u16>>,
    pub rope_cos_sin: UvaAtsBuf<f32>,    // Full 1M Compressed YaRN RoPE (160k theta, layers 2..39)
    pub rope_cos_sin_sw: UvaAtsBuf<f32>, // Full 1M Sliding-window base RoPE (10k theta, layers 0..1 & DSpark)
    pub layers: Vec<LayerWeights>,
    pub scratch: ScratchBuffers,
    /// Dedicated large-chunk (M<=512) reusable prefill scratch (~180 MiB `HBM3e`).
    pub prefill_scratch: Option<PrefillScratch>,
    /// Whole-step captured CUDA Graph per batch size (benchmark path).
    pub graphs: HashMap<usize, CudaGraphExec>,
    /// Whole-step captured CUDA Graph per batch size (full real-KV + Engram + Indexer path!).
    pub real_graphs: HashMap<usize, CudaGraphExec>,
    /// Intermediate-prefill CUDA Graph per chunk size (skips dead Layer 39 post-KV + LM head + argmax).
    pub real_prefill_graphs: HashMap<usize, CudaGraphExec>,
    /// Counter for throttling hot-swap scans during intermediate prefill chunks.
    prefill_swap_tick: u32,
    /// Grace-CPU mmap store + Engram hasher (0 HBM for 189.1 GiB n-gram tables!).
    pub store: Option<Arc<SafetensorsStore>>,
    pub engram_hasher: Option<Arc<EngramHasher>>,
    /// Cached raw mmap byte views for layers.{1,14}.engram.embed.{weight,scale} (kept alive by `store`).
    engram_table_ptrs: Option<[(usize, usize, usize, usize); 2]>,
    engram_epoch: u32,
    /// Native DeepSeek-V4.1 DSpark-5 (3-layer MTP) speculative draft state.
    pub dspark: Option<DsparkState>,
    pub vision: Option<crate::vision::VisionState>,
    /// Bounded LRU Grace-UVA shared-prefix KV cache (0 HBM, ~35us NVLink-C2C restore!).
    prefix_cache: Vec<PrefixSnapshot>,
    prefix_cache_clock: u64,
    /// Per-slot incremental 128-token window blocks captured during prefill for arbitrary-prefix reuse.
    slot_win_blocks: Vec<Vec<Arc<WindowBlock>>>,
    /// Pre-allocated 2-bank pinned bounce pool for zero-cudaHostAlloc async `WindowBlock` capture (0 HBM).
    win_bounce: Option<WinBlockBouncePool>,
    /// Pre-allocated ~11.2 MiB pinned bounce buffer for zero-cudaHostAlloc `save/restore_prefix_snapshot`
    /// (`window_kv` 10 MiB + `mtp_window_kv` 0.75 MiB + `6 x comp_state` 0.38 MiB; 0 HBM).
    prefix_bounce_u16: Option<UvaPinnedBuf<u16>>,
    /// TRUE when an intermediate (`!is_final`) `forward_real_prefill_large` chunk is still executing
    /// asynchronously on `main_stream`/`swap_stream`; must be flushed before switching lanes to
    /// decode, hot-swap, or prefix snapshot (verified by `specs/Gb300Engine.tla`).
    prefill_async_in_flight: bool,
    /// Optional lock-free telemetry metrics handle for live flight-recorder & stall watchdog.
    metrics: Option<Arc<EngineMetrics>>,
    pub is_probe_mode: bool,
    pub in_warmup: bool,
    pub swap_step_clock: u32,
    /// Deferred post-boot CUDA Graph / cuBLASLt warmup queue drained incrementally on idle ticks.
    idle_warmup_queue: VecDeque<IdleWarmupTask>,
    /// Cumulative observed GPU expert hits `[num_layers][384]` persisted to
    /// `$HOME/.cache/deepseek-scratch/hot-experts-v1.bin` to seed warm-boot residency (Card AR6).
    cumulative_expert_hits: Vec<Vec<u64>>,
    pub loaded_hbm_experts: usize,
    pub loaded_uva_experts: usize,
}

const HOT_EXPERT_CACHE_MAGIC: &[u8; 8] = b"DSHOTEX1";

fn hot_expert_cache_path() -> Option<std::path::PathBuf> {
    let home = std::env::var_os("HOME")?;
    Some(
        std::path::PathBuf::from(home)
            .join(".cache")
            .join("deepseek-scratch")
            .join("hot-experts-v1.bin"),
    )
}

fn load_hot_expert_cache(n_layers: usize, n_experts: usize) -> Option<Vec<Vec<u64>>> {
    let path = hot_expert_cache_path()?;
    let bytes = std::fs::read(&path).ok()?;
    let expected_len = 16 + n_layers * n_experts * 8;
    if bytes.len() != expected_len || &bytes[0..8] != HOT_EXPERT_CACHE_MAGIC {
        return None;
    }
    let layers = u32::from_le_bytes(bytes[8..12].try_into().ok()?) as usize;
    let experts = u32::from_le_bytes(bytes[12..16].try_into().ok()?) as usize;
    if layers != n_layers || experts != n_experts {
        return None;
    }
    let mut out = vec![vec![0u64; n_experts]; n_layers];
    let mut off = 16usize;
    for row in &mut out {
        for v in row.iter_mut() {
            *v = u64::from_le_bytes(bytes[off..off + 8].try_into().ok()?);
            off += 8;
        }
    }
    Some(out)
}

fn save_hot_expert_cache(counts: &[Vec<u64>]) {
    let Some(path) = hot_expert_cache_path() else {
        return;
    };
    if counts.is_empty() || counts[0].is_empty() {
        return;
    }
    let n_layers = counts.len();
    let n_experts = counts[0].len();
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let mut buf = Vec::with_capacity(16 + n_layers * n_experts * 8);
    buf.extend_from_slice(HOT_EXPERT_CACHE_MAGIC);
    buf.extend_from_slice(&(n_layers as u32).to_le_bytes());
    buf.extend_from_slice(&(n_experts as u32).to_le_bytes());
    for row in counts {
        for &v in row {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }
    let tmp = path.with_extension(format!("bin.tmp.{}", std::process::id()));
    if std::fs::write(&tmp, &buf).is_ok() {
        let _ = std::fs::rename(&tmp, &path);
    }
}

impl Drop for Gb300ModelRunner {
    fn drop(&mut self) {
        if !self.is_probe_mode
            && self
                .cumulative_expert_hits
                .iter()
                .any(|r| r.iter().any(|&v| v > 0))
        {
            save_hot_expert_cache(&self.cumulative_expert_hits);
        }
    }
}

fn load_u16_hbm(store: &SafetensorsStore, name: &str, stream: &CudaStream) -> Result<DeviceBuf<u16>> {
    let bytes = store.tensor_bytes(name)?;
    let slice: &[u16] = unsafe {
        std::slice::from_raw_parts(bytes.as_ptr().cast::<u16>(), bytes.len() / 2)
    };
    DeviceBuf::from_slice(slice, stream)
}

fn load_u16_uva(store: &SafetensorsStore, name: &str) -> Result<UvaPinnedBuf<u16>> {
    let bytes = store.tensor_bytes(name)?;
    let n = bytes.len() / 2;
    let mut buf = UvaPinnedBuf::<u16>::alloc(n)?;
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf.as_mut_ptr().cast::<u8>(), bytes.len());
    }
    Ok(buf)
}

fn load_f32_hbm(store: &SafetensorsStore, name: &str, stream: &CudaStream) -> Result<DeviceBuf<f32>> {
    let bytes = store.tensor_bytes(name)?;
    let slice: &[f32] = unsafe {
        std::slice::from_raw_parts(bytes.as_ptr().cast::<f32>(), bytes.len() / 4)
    };
    DeviceBuf::from_slice(slice, stream)
}

fn load_fp8_hbm(store: &SafetensorsStore, prefix: &str, stream: &CudaStream) -> Result<Fp8Weight> {
    let w_name = format!("{prefix}.weight");
    let s_name = format!("{prefix}.scale");
    let w_meta = store
        .get_meta(&w_name)
        .with_context(|| format!("missing {w_name}"))?;
    let n = w_meta.shape[0];
    let k = w_meta.shape[1];
    let weight = DeviceBuf::from_slice(store.tensor_bytes(&w_name)?, stream)?;
    let scale = DeviceBuf::from_slice(store.tensor_bytes(&s_name)?, stream)?;
    let sw_bytes = unsafe { ffi::ds_fp8_swizzled_scale_bytes(n as i32, k as i32) };
    let mut scale_swizzled = DeviceBuf::<u8>::alloc(sw_bytes)?;
    check_cuda(
        unsafe {
            ffi::ds_swizzle_fp8_blk32_scales(
                scale.as_ptr(),
                scale_swizzled.as_mut_ptr(),
                n as i32,
                k as i32,
                stream.raw(),
            )
        },
        "swizzle_fp8_scales",
    )?;
    Ok(Fp8Weight {
        weight,
        scale,
        scale_swizzled,
        n,
        k,
    })
}

fn pack_expert_into_slot(store: &SafetensorsStore, ep: &str, dst: &mut [u8]) -> Result<()> {
    let w1 = store.tensor_bytes(&format!("{ep}.w1.weight"))?;
    let s1 = store.tensor_bytes(&format!("{ep}.w1.scale"))?;
    let w2 = store.tensor_bytes(&format!("{ep}.w2.weight"))?;
    let s2 = store.tensor_bytes(&format!("{ep}.w2.scale"))?;
    let w3 = store.tensor_bytes(&format!("{ep}.w3.weight"))?;
    let s3 = store.tensor_bytes(&format!("{ep}.w3.scale"))?;
    dst[EXP_W1_OFF..EXP_W1_OFF + EXP_W1_BYTES].copy_from_slice(w1);
    dst[EXP_W1_SC_OFF..EXP_W1_SC_OFF + EXP_W1_SC_BYTES].copy_from_slice(s1);
    dst[EXP_W2_OFF..EXP_W2_OFF + EXP_W2_BYTES].copy_from_slice(w2);
    dst[EXP_W2_SC_OFF..EXP_W2_SC_OFF + EXP_W2_SC_BYTES].copy_from_slice(s2);
    dst[EXP_W3_OFF..EXP_W3_OFF + EXP_W3_BYTES].copy_from_slice(w3);
    dst[EXP_W3_SC_OFF..EXP_W3_SC_OFF + EXP_W3_SC_BYTES].copy_from_slice(s3);
    Ok(())
}

fn load_stacked_fp8_w13_hbm(
    store: &SafetensorsStore,
    p1: &str,
    p3: &str,
    stream: &CudaStream,
) -> Result<Fp8Weight> {
    let w1_b = store.tensor_bytes(&format!("{p1}.weight"))?;
    let s1_b = store.tensor_bytes(&format!("{p1}.scale"))?;
    let w3_b = store.tensor_bytes(&format!("{p3}.weight"))?;
    let s3_b = store.tensor_bytes(&format!("{p3}.scale"))?;
    let m1 = store.get_meta(&format!("{p1}.weight")).context("stacked fp8 p1")?;
    let m3 = store.get_meta(&format!("{p3}.weight")).context("stacked fp8 p2")?;
    let n = m1.shape[0] + m3.shape[0];
    let k = m1.shape[1];
    let mut w_all = Vec::with_capacity(w1_b.len() + w3_b.len());
    w_all.extend_from_slice(w1_b);
    w_all.extend_from_slice(w3_b);
    let mut s_all = Vec::with_capacity(s1_b.len() + s3_b.len());
    s_all.extend_from_slice(s1_b);
    s_all.extend_from_slice(s3_b);

    let weight = DeviceBuf::from_slice(&w_all, stream)?;
    let scale = DeviceBuf::from_slice(&s_all, stream)?;
    let sw_bytes = unsafe { ffi::ds_fp8_swizzled_scale_bytes(n as i32, k as i32) };
    let mut scale_swizzled = DeviceBuf::<u8>::alloc(sw_bytes)?;
    check_cuda(
        unsafe {
            ffi::ds_swizzle_fp8_blk32_scales(
                scale.as_ptr(),
                scale_swizzled.as_mut_ptr(),
                n as i32,
                k as i32,
                stream.raw(),
            )
        },
        "swizzle_shared_w13",
    )?;
    Ok(Fp8Weight {
        weight,
        scale,
        scale_swizzled,
        n,
        k,
    })
}

fn load_layer_slabs(
    store: &SafetensorsStore,
    layer_id: usize,
    max_experts: usize,
    hot_hbm_experts: usize,
    seed_hits: Option<&[u64]>,
    staging: &mut UvaPinnedBuf<u8>,
    stream: &CudaStream,
    on_phase: &mut dyn FnMut(&str),
) -> Result<(LayerWeights, usize, usize)> {
    let p = format!("layers.{layer_id}");
    let hbm_exp = hot_hbm_experts.min(max_experts);
    let uva_exp = max_experts.saturating_sub(hbm_exp);

    on_phase("Ranking experts for HBM / Grace placement");
    // Rank experts for HBM3e placement: prefer observed live-traffic seed counts when cached
    // (J-M-Recipes v26 Card AR6: eliminates cold-boot penalty on request #1), falling back to
    // first-principles extreme-value top-6 quantile score on clean boot!
    let mut ranked_ids: Vec<usize> = (0..max_experts).collect();
    if max_experts == ds41::N_ROUTED_EXPERTS
        && let (Ok(bias_bytes), Ok(w_bytes)) = (
            store.tensor_bytes(&format!("{p}.ffn.gate.bias")),
            store.tensor_bytes(&format!("{p}.ffn.gate.weight")),
        ) {
            let biases: &[f32] = unsafe {
                std::slice::from_raw_parts(bias_bytes.as_ptr().cast::<f32>(), bias_bytes.len() / 4)
            };
            let w_u16: &[u16] = unsafe {
                std::slice::from_raw_parts(w_bytes.as_ptr().cast::<u16>(), w_bytes.len() / 2)
            };
            let d = ds41::HIDDEN_SIZE;
            let scores: Vec<f32> = (0..max_experts)
                .into_par_iter()
                .map(|e| {
                    let row = &w_u16[e * d..(e + 1) * d];
                    let mut s2 = 0.0f32;
                    for &bits in row {
                        let v = f32::from_bits(u32::from(bits) << 16);
                        s2 += v * v;
                    }
                    let z = 2.15f32 * s2.sqrt();
                    let sp = if z > 20.0 { z } else { z.exp().ln_1p() };
                    sp.sqrt() + biases[e]
                })
                .collect();
            if let Some(hits) = seed_hits {
                ranked_ids.sort_by(|&a, &b| {
                    hits[b]
                        .cmp(&hits[a])
                        .then_with(|| {
                            scores[b]
                                .partial_cmp(&scores[a])
                                .unwrap_or(std::cmp::Ordering::Equal)
                        })
                });
            } else {
                ranked_ids.sort_by(|&a, &b| {
                    scores[b]
                        .partial_cmp(&scores[a])
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
            }
        }
    let hbm_ids = &ranked_ids[..hbm_exp];
    let uva_ids = &ranked_ids[hbm_exp..max_experts];

    // 1. Pack hot HBM experts in sequential NVMe disk order `(shard_idx, file_offset)` across 72 Grace cores
    //    into their target `slot_idx` inside pinned staging, then ONE NVLink-C2C H2D copy!
    let hbm_expert_slab = if hbm_exp > 0 {
        let hbm_bytes = hbm_exp * EXP_STRIDE;
        on_phase("Reading / packing hot checkpoint weights (Grace staging)");
        let mut hbm_work: Vec<(usize, usize, (usize, usize))> = hbm_ids
            .iter()
            .enumerate()
            .map(|(slot_idx, &orig_e)| {
                let ord = store.tensor_disk_order(&format!("{p}.ffn.experts.{orig_e}.w1.weight"));
                (slot_idx, orig_e, ord)
            })
            .collect();
        hbm_work.sort_unstable_by_key(|&(_, _, ord)| ord);
        let stage_base = staging.as_mut_ptr() as usize;
        hbm_work.into_par_iter().try_for_each(|(slot_idx, orig_e, _)| {
            let ep = format!("{p}.ffn.experts.{orig_e}");
            let slot = unsafe {
                std::slice::from_raw_parts_mut(
                    (stage_base as *mut u8).add(slot_idx * EXP_STRIDE),
                    EXP_STRIDE,
                )
            };
            pack_expert_into_slot(store, &ep, slot)
        })?;
        // This measures allocation/enqueue on the host, not isolated GPU copy latency:
        // the H2D transfer still overlaps cold packing, and we keep the existing sync below.
        on_phase("Allocating HBM / enqueueing hot-weight transfers");
        let mut dev_slab = DeviceBuf::<u8>::alloc(hbm_bytes)?;
        check_cuda(
            unsafe {
                ffi::ds_cuda_memcpy_h2d(
                    dev_slab.as_mut_ptr().cast(),
                    staging.as_ptr().cast(),
                    hbm_bytes,
                    stream.raw(),
                )
            },
            "hbm_expert_slab_h2d",
        )?;
        Some(dev_slab)
    } else {
        None
    };

    // 2. Pack ONLY the 54 cold Grace-C2C UVA experts in sequential disk order, plus reserve 16 lazy
    //    spare slots/layer for on-demand evicted hot experts (saves ~60 GiB cudaHostAlloc + ~72 GiB
    //    boot memcpy while keeping full LFU hot-swap headroom across the bottom 96 HBM experts!).
    let shadow_floor_span = if max_experts == ds41::N_ROUTED_EXPERTS && uva_exp > 0 {
        96usize.min(hbm_exp)
    } else {
        0
    };
    let spare_uva_cnt = if max_experts == ds41::N_ROUTED_EXPERTS && uva_exp > 0 {
        16usize
    } else {
        0
    };
    let swap_floor_slot = hbm_exp.saturating_sub(shadow_floor_span);
    let mut uva_backing_slot = vec![-1i16; max_experts];
    let mut hbm_slot_of = vec![-1i16; max_experts];
    for (slot_idx, &orig_e) in hbm_ids.iter().enumerate() {
        hbm_slot_of[orig_e] = slot_idx as i16;
    }
    let uva_total_slots = if uva_exp > 0 { uva_exp + spare_uva_cnt } else { 0 };
    let uva_next_spare_slot = uva_exp;
    let uva_expert_slab = if uva_exp > 0 {
        on_phase("Allocating Grace cold weight slabs");
        let mut uva_slab = UvaPinnedBuf::<u8>::alloc(uva_total_slots * EXP_STRIDE)?;
        on_phase("Reading / packing cold checkpoint weights (Grace UVA)");
        let mut uva_work: Vec<(usize, usize, (usize, usize))> = uva_ids
            .iter()
            .enumerate()
            .map(|(slot_idx, &orig_e)| {
                let ord = store.tensor_disk_order(&format!("{p}.ffn.experts.{orig_e}.w1.weight"));
                (slot_idx, orig_e, ord)
            })
            .collect();
        uva_work.sort_unstable_by_key(|&(_, _, ord)| ord);
        let uva_base = uva_slab.as_mut_ptr() as usize;
        uva_work.into_par_iter().try_for_each(|(slot_idx, orig_e, _)| {
            let ep = format!("{p}.ffn.experts.{orig_e}");
            let slot = unsafe {
                std::slice::from_raw_parts_mut(
                    (uva_base as *mut u8).add(slot_idx * EXP_STRIDE),
                    EXP_STRIDE,
                )
            };
            pack_expert_into_slot(store, &ep, slot)
        })?;
        for (slot_idx, &orig_e) in uva_ids.iter().enumerate() {
            uva_backing_slot[orig_e] = slot_idx as i16;
        }
        Some(uva_slab)
    } else {
        None
    };

    on_phase("Building HBM / Grace expert pointer tables");
    // 3. Build device expert pointer table indexed by ORIGINAL expert id `orig_e`!
    let mut ptrs = vec![
        ffi::DsMxfp4ExpertPtrs {
            w1: std::ptr::null(),
            w1_scale: std::ptr::null(),
            w2: std::ptr::null(),
            w2_scale: std::ptr::null(),
            w3: std::ptr::null(),
            w3_scale: std::ptr::null(),
            is_hbm: 0,
        };
        max_experts
    ];
    if let Some(ref hbm_slab) = hbm_expert_slab {
        let base = hbm_slab.as_ptr();
        for (slot_idx, &orig_e) in hbm_ids.iter().enumerate() {
            let base_ptr = unsafe { base.add(slot_idx * EXP_STRIDE) };
            ptrs[orig_e] = ffi::DsMxfp4ExpertPtrs {
                w1: unsafe { base_ptr.add(EXP_W1_OFF) },
                w1_scale: unsafe { base_ptr.add(EXP_W1_SC_OFF) },
                w2: unsafe { base_ptr.add(EXP_W2_OFF) },
                w2_scale: unsafe { base_ptr.add(EXP_W2_SC_OFF) },
                w3: unsafe { base_ptr.add(EXP_W3_OFF) },
                w3_scale: unsafe { base_ptr.add(EXP_W3_SC_OFF) },
                is_hbm: 1,
            };
        }
    }
    if let Some(ref uva_slab) = uva_expert_slab {
        let base = uva_slab.as_ptr();
        for (slot_idx, &orig_e) in uva_ids.iter().enumerate() {
            let base_ptr = unsafe { base.add(slot_idx * EXP_STRIDE) };
            ptrs[orig_e] = ffi::DsMxfp4ExpertPtrs {
                w1: unsafe { base_ptr.add(EXP_W1_OFF) },
                w1_scale: unsafe { base_ptr.add(EXP_W1_SC_OFF) },
                w2: unsafe { base_ptr.add(EXP_W2_OFF) },
                w2_scale: unsafe { base_ptr.add(EXP_W2_SC_OFF) },
                w3: unsafe { base_ptr.add(EXP_W3_OFF) },
                w3_scale: unsafe { base_ptr.add(EXP_W3_SC_OFF) },
                is_hbm: 0,
            };
        }
    }
    let expert_ptr_table = DeviceBuf::from_slice(&ptrs, stream)?;
    let mut hbm_mask_host = [0u64; 6];
    for (e, p) in ptrs.iter().enumerate() {
        if p.is_hbm != 0 && e < 384 {
            hbm_mask_host[e >> 6] |= 1u64 << (e & 63);
        }
    }
    let expert_hbm_mask = DeviceBuf::from_slice(&hbm_mask_host, stream)?;

    let compress_ratio = if layer_id < 2 {
        0
    } else if layer_id < 20 {
        2
    } else {
        1
    };
    let kv_src_idx = if layer_id < 2 {
        None
    } else if layer_id < 8 {
        Some(0)
    } else if layer_id < 14 {
        Some(1)
    } else if layer_id < 20 {
        Some(2)
    } else {
        Some(3)
    };

    on_phase("Loading dense checkpoint weights & FP8 scale layouts");
    let engram = if max_experts == ds41::N_ROUTED_EXPERTS
        && (layer_id == 1 || layer_id == 14)
    {
        Some(EngramLayerWeights {
            layer_hash_idx: usize::from(layer_id != 1),
            wkv: load_fp8_hbm(store, &format!("{p}.engram.wkv"), stream)?,
            q_weight: load_u16_hbm(store, &format!("{p}.engram.q_weight"), stream)?,
            k_weight: load_u16_hbm(store, &format!("{p}.engram.k_weight"), stream)?,
        })
    } else {
        None
    };

    let compressor = if max_experts == ds41::N_ROUTED_EXPERTS
        && matches!(layer_id, 2 | 8 | 14 | 20)
    {
        let src_i = kv_src_idx.unwrap();
        Some(CompressorWeights {
            ratio: compress_ratio,
            kv_src_idx: src_i,
            wkv: load_u16_hbm(store, &format!("{p}.attn.compressor.wkv.weight"), stream)?,
            wgate: if compress_ratio > 1 {
                Some(load_u16_hbm(
                    store,
                    &format!("{p}.attn.compressor.wgate.weight"),
                    stream,
                )?)
            } else {
                None
            },
            norm: load_u16_hbm(store, &format!("{p}.attn.compressor.norm.weight"), stream)?,
        })
    } else {
        None
    };

    let indexer = if max_experts == ds41::N_ROUTED_EXPERTS
        && matches!(layer_id, 2 | 8 | 14 | 20 | 24 | 28 | 32 | 36)
    {
        let owns_k = matches!(layer_id, 2 | 8 | 14 | 20);
        Some(IndexerWeights {
            wq_b: load_fp8_hbm(store, &format!("{p}.attn.indexer.wq_b"), stream)?,
            weights_proj: load_u16_hbm(
                store,
                &format!("{p}.attn.indexer.weights_proj.weight"),
                stream,
            )?,
            wk: if owns_k {
                Some(load_u16_hbm(
                    store,
                    &format!("{p}.attn.indexer.wk.weight"),
                    stream,
                )?)
            } else {
                None
            },
            k_norm: if owns_k {
                Some(load_u16_hbm(
                    store,
                    &format!("{p}.attn.indexer.k_norm.weight"),
                    stream,
                )?)
            } else {
                None
            },
            kv_src_idx: kv_src_idx.unwrap(),
            ratio: compress_ratio,
        })
    } else {
        None
    };

    let lw = LayerWeights {
        layer_id,
        compress_ratio,
        kv_src_idx,
        engram,
        compressor,
        indexer,
        attn_norm: load_u16_hbm(store, &format!("{p}.attn_norm.weight"), stream)?,
        ffn_norm: load_u16_hbm(store, &format!("{p}.ffn_norm.weight"), stream)?,
        hc_attn_fn: load_f32_hbm(store, &format!("{p}.hc_attn_fn"), stream)?,
        hc_attn_scale: load_f32_hbm(store, &format!("{p}.hc_attn_scale"), stream)?,
        hc_attn_base: load_f32_hbm(store, &format!("{p}.hc_attn_base"), stream)?,
        hc_ffn_fn: load_f32_hbm(store, &format!("{p}.hc_ffn_fn"), stream)?,
        hc_ffn_scale: load_f32_hbm(store, &format!("{p}.hc_ffn_scale"), stream)?,
        hc_ffn_base: load_f32_hbm(store, &format!("{p}.hc_ffn_base"), stream)?,
        wq_a_kv: load_stacked_fp8_w13_hbm(
            store,
            &format!("{p}.attn.wq_a"),
            &format!("{p}.attn.wkv"),
            stream,
        )?,
        q_norm: load_u16_hbm(store, &format!("{p}.attn.q_norm.weight"), stream)?,
        wq_b: load_fp8_hbm(store, &format!("{p}.attn.wq_b"), stream)?,
        kv_norm: load_u16_hbm(store, &format!("{p}.attn.kv_norm.weight"), stream)?,
        attn_sink: load_f32_hbm(store, &format!("{p}.attn.attn_sink"), stream)?,
        wo_a: load_fp8_hbm(store, &format!("{p}.attn.wo_a"), stream)?,
        wo_b: load_fp8_hbm(store, &format!("{p}.attn.wo_b"), stream)?,
        gate_weight: load_u16_hbm(store, &format!("{p}.ffn.gate.weight"), stream)?,
        gate_bias: load_f32_hbm(store, &format!("{p}.ffn.gate.bias"), stream)?,
        shared_w2: load_fp8_hbm(store, &format!("{p}.ffn.shared_experts.w2"), stream)?,
        shared_w13: load_stacked_fp8_w13_hbm(
            store,
            &format!("{p}.ffn.shared_experts.w1"),
            &format!("{p}.ffn.shared_experts.w3"),
            stream,
        )?,
        hbm_expert_slab,
        uva_expert_slab,
        n_routed_experts: max_experts,
        expert_ptr_table,
        expert_hbm_mask,
        hbm_ids: hbm_ids.to_vec(),
        hbm_slot_of,
        uva_backing_slot,
        uva_next_spare_slot,
        uva_total_slots,
        hbm_mask_host,
        uva_miss_hits: vec![0u16; max_experts],
        expert_activity: vec![0u16; max_experts],
        expert_last_seen: vec![0u32; max_experts],
        swap_floor_slot,
        evict_cursor: hbm_exp.saturating_sub(1),
    };
    on_phase("Finishing layer transfers & layout kernels (GPU wait)");
    stream.sync()?;

    Ok((lw, hbm_exp, uva_exp))
}

impl DsparkState {
    fn load(store: &SafetensorsStore, max_batch: usize, stream: &CudaStream) -> Result<Self> {
        let main_proj = load_fp8_hbm(store, "mtp.0.main_proj", stream)?;
        let main_norm = load_u16_hbm(store, "mtp.0.main_norm.weight", stream)?;
        let final_norm = load_u16_hbm(store, "mtp.2.norm.weight", stream)?;
        let markov_embed = load_u16_hbm(store, "mtp.2.markov_head.embed.weight", stream)?;
        let markov_head = load_u16_hbm(store, "mtp.2.markov_head.head.weight", stream)?;

        let n_exp = ds41::DSPARK_N_ROUTED_EXPERTS; // 128
        let mut free_b = 0usize;
        let mut total_b = 0usize;
        let _ = unsafe { ffi::ds_cuda_mem_info(&raw mut free_b, &raw mut total_b) };
        // Reserve 4.7 GiB HBM safety headroom because DSpark loads BEFORE dual 1M RoPE (~0.1 GiB),
        // 32k/slot HBM3e MLA KV + decode scratch (~3.1 GiB), and M=8192 prefill scratch + headroom (~1.5 GiB).
        // With 328 backbone experts/layer this still fits ALL 128/128 (100%) DSpark MTP experts in HBM3e!
        let reserve_b: usize = 5_046_586_572; // 4.7 GiB
        let avail_for_exp = free_b.saturating_sub(reserve_b);
        let hbm_exp = (avail_for_exp / (ds41::NUM_MTP_LAYERS * EXP_STRIDE)).min(n_exp);
        let uva_exp = n_exp - hbm_exp;
        info!(
            free_gib = free_b as f64 / (1024.0 * 1024.0 * 1024.0),
            hbm_exp,
            n_exp,
            uva_exp,
            "DSPARK_EXPERT_PLAN"
        );
        let mut hbm_staging = UvaPinnedBuf::<u8>::alloc(hbm_exp.max(1) * EXP_STRIDE)?;
        let mut layers = Vec::with_capacity(ds41::NUM_MTP_LAYERS);
        for m_lid in 0..ds41::NUM_MTP_LAYERS {
            let p = format!("mtp.{m_lid}");
            let mut ranked_ids: Vec<usize> = (0..n_exp).collect();
            if let (Ok(bias_bytes), Ok(w_bytes)) = (
                store.tensor_bytes(&format!("{p}.ffn.gate.bias")),
                store.tensor_bytes(&format!("{p}.ffn.gate.weight")),
            ) {
                let biases: &[f32] = unsafe {
                    std::slice::from_raw_parts(bias_bytes.as_ptr().cast::<f32>(), bias_bytes.len() / 4)
                };
                let w_u16: &[u16] = unsafe {
                    std::slice::from_raw_parts(w_bytes.as_ptr().cast::<u16>(), w_bytes.len() / 2)
                };
                let d = ds41::HIDDEN_SIZE;
                let scores: Vec<f32> = (0..n_exp)
                    .into_par_iter()
                    .map(|e| {
                        let row = &w_u16[e * d..(e + 1) * d];
                        let mut s2 = 0.0f32;
                        for &bits in row {
                            let v = f32::from_bits(u32::from(bits) << 16);
                            s2 += v * v;
                        }
                        let z = 2.15f32 * s2.sqrt();
                        let sp = if z > 20.0 { z } else { z.exp().ln_1p() };
                        sp.sqrt() + biases[e]
                    })
                    .collect();
                ranked_ids.sort_by(|&a, &b| {
                    scores[b]
                        .partial_cmp(&scores[a])
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
            }
            let hbm_ids = &ranked_ids[..hbm_exp];
            let uva_ids = &ranked_ids[hbm_exp..];

            let hbm_slab = if hbm_exp > 0 {
                let hbm_bytes = hbm_exp * EXP_STRIDE;
                hbm_staging.as_mut_slice()[..hbm_bytes]
                    .par_chunks_exact_mut(EXP_STRIDE)
                    .enumerate()
                    .try_for_each(|(slot_idx, slot)| {
                        let orig_e = hbm_ids[slot_idx];
                        let ep = format!("{p}.ffn.experts.{orig_e}");
                        pack_expert_into_slot(store, &ep, slot)
                    })?;
                let mut dev = DeviceBuf::<u8>::alloc(hbm_bytes)?;
                check_cuda(
                    unsafe {
                        ffi::ds_cuda_memcpy_h2d(
                            dev.as_mut_ptr().cast(),
                            hbm_staging.as_ptr().cast(),
                            hbm_bytes,
                            stream.raw(),
                        )
                    },
                    "dspark_hbm_expert_slab_h2d",
                )?;
                stream.sync()?;
                Some(dev)
            } else {
                None
            };

            let uva_slab = if uva_exp > 0 {
                let mut slab = UvaPinnedBuf::<u8>::alloc(uva_exp * EXP_STRIDE)?;
                slab.as_mut_slice()
                    .par_chunks_exact_mut(EXP_STRIDE)
                    .enumerate()
                    .try_for_each(|(slot_idx, slot)| {
                        let orig_e = uva_ids[slot_idx];
                        let ep = format!("{p}.ffn.experts.{orig_e}");
                        pack_expert_into_slot(store, &ep, slot)
                    })?;
                Some(slab)
            } else {
                None
            };

            let mut ptrs = vec![
                ffi::DsMxfp4ExpertPtrs {
                    w1: std::ptr::null(),
                    w1_scale: std::ptr::null(),
                    w2: std::ptr::null(),
                    w2_scale: std::ptr::null(),
                    w3: std::ptr::null(),
                    w3_scale: std::ptr::null(),
                    is_hbm: 0,
                };
                n_exp
            ];
            if let Some(ref dev) = hbm_slab {
                let base = dev.as_ptr();
                for (slot_idx, &orig_e) in hbm_ids.iter().enumerate() {
                    let bp = unsafe { base.add(slot_idx * EXP_STRIDE) };
                    ptrs[orig_e] = ffi::DsMxfp4ExpertPtrs {
                        w1: unsafe { bp.add(EXP_W1_OFF) },
                        w1_scale: unsafe { bp.add(EXP_W1_SC_OFF) },
                        w2: unsafe { bp.add(EXP_W2_OFF) },
                        w2_scale: unsafe { bp.add(EXP_W2_SC_OFF) },
                        w3: unsafe { bp.add(EXP_W3_OFF) },
                        w3_scale: unsafe { bp.add(EXP_W3_SC_OFF) },
                        is_hbm: 1,
                    };
                }
            }
            if let Some(ref slab) = uva_slab {
                let base = slab.as_ptr();
                for (slot_idx, &orig_e) in uva_ids.iter().enumerate() {
                    let bp = unsafe { base.add(slot_idx * EXP_STRIDE) };
                    ptrs[orig_e] = ffi::DsMxfp4ExpertPtrs {
                        w1: unsafe { bp.add(EXP_W1_OFF) },
                        w1_scale: unsafe { bp.add(EXP_W1_SC_OFF) },
                        w2: unsafe { bp.add(EXP_W2_OFF) },
                        w2_scale: unsafe { bp.add(EXP_W2_SC_OFF) },
                        w3: unsafe { bp.add(EXP_W3_OFF) },
                        w3_scale: unsafe { bp.add(EXP_W3_SC_OFF) },
                        is_hbm: 0,
                    };
                }
            }
            let expert_ptr_table = DeviceBuf::from_slice(&ptrs, stream)?;

            layers.push(DsparkLayerWeights {
                attn_norm: load_u16_hbm(store, &format!("{p}.attn_norm.weight"), stream)?,
                ffn_norm: load_u16_hbm(store, &format!("{p}.ffn_norm.weight"), stream)?,
                hc_attn_fn: load_f32_hbm(store, &format!("{p}.hc_attn_fn"), stream)?,
                hc_attn_scale: load_f32_hbm(store, &format!("{p}.hc_attn_scale"), stream)?,
                hc_attn_base: load_f32_hbm(store, &format!("{p}.hc_attn_base"), stream)?,
                hc_ffn_fn: load_f32_hbm(store, &format!("{p}.hc_ffn_fn"), stream)?,
                hc_ffn_scale: load_f32_hbm(store, &format!("{p}.hc_ffn_scale"), stream)?,
                hc_ffn_base: load_f32_hbm(store, &format!("{p}.hc_ffn_base"), stream)?,
                wq_a_kv: load_stacked_fp8_w13_hbm(
                    store,
                    &format!("{p}.attn.wq_a"),
                    &format!("{p}.attn.wkv"),
                    stream,
                )?,
                wkv: load_fp8_hbm(store, &format!("{p}.attn.wkv"), stream)?,
                q_norm: load_u16_hbm(store, &format!("{p}.attn.q_norm.weight"), stream)?,
                wq_b: load_fp8_hbm(store, &format!("{p}.attn.wq_b"), stream)?,
                kv_norm: load_u16_hbm(store, &format!("{p}.attn.kv_norm.weight"), stream)?,
                attn_sink: load_f32_hbm(store, &format!("{p}.attn.attn_sink"), stream)?,
                wo_a: load_fp8_hbm(store, &format!("{p}.attn.wo_a"), stream)?,
                wo_b: load_fp8_hbm(store, &format!("{p}.attn.wo_b"), stream)?,
                gate_weight: load_u16_hbm(store, &format!("{p}.ffn.gate.weight"), stream)?,
                gate_bias: load_f32_hbm(store, &format!("{p}.ffn.gate.bias"), stream)?,
                shared_w13: load_stacked_fp8_w13_hbm(
                    store,
                    &format!("{p}.ffn.shared_experts.w1"),
                    &format!("{p}.ffn.shared_experts.w3"),
                    stream,
                )?,
                shared_w2: load_fp8_hbm(store, &format!("{p}.ffn.shared_experts.w2"), stream)?,
                hbm_expert_slab: hbm_slab,
                uva_expert_slab: uva_slab,
                expert_ptr_table,
            });
        }

        let mut window_kv = DeviceBuf::alloc(
            ds41::NUM_MTP_LAYERS * max_batch * WINDOW_RING_CAP * ds41::HEAD_DIM,
        )?;
        window_kv.zero_async(stream)?;

        Ok(Self {
            main_proj,
            main_norm,
            final_norm,
            markov_embed,
            markov_head,
            layers,
            main_hidden: DeviceBuf::alloc(max_batch * 3 * ds41::HIDDEN_SIZE)?,
            main_x_raw: DeviceBuf::alloc(max_batch * ds41::HIDDEN_SIZE)?,
            main_x: DeviceBuf::alloc(max_batch * ds41::HIDDEN_SIZE)?,
            main_kv_raw: DeviceBuf::alloc(max_batch * ds41::HEAD_DIM)?,
            window_kv,
            self_kv: DeviceBuf::alloc(ds41::DSPARK_BLOCK_SIZE * ds41::HEAD_DIM)?,
            d_seed_pos: UvaPinnedBuf::alloc(max_batch)?,
            d_seed_slots: UvaPinnedBuf::alloc(max_batch)?,
            d_draft_tids: UvaPinnedBuf::alloc(ds41::DSPARK_BLOCK_SIZE)?,
            d_draft_pos: UvaPinnedBuf::alloc(ds41::DSPARK_BLOCK_SIZE)?,
            d_draft_slots: UvaPinnedBuf::alloc(ds41::DSPARK_BLOCK_SIZE)?,
            d_start_pos: UvaPinnedBuf::alloc(1)?,
            d_topk_idxs: DeviceBuf::alloc(
                ds41::DSPARK_BLOCK_SIZE * (ds41::SLIDING_WINDOW + ds41::DSPARK_BLOCK_SIZE),
            )?,
            d_out_ids: UvaPinnedBuf::alloc(ds41::DSPARK_BLOCK_SIZE + 1)?,
            draft_logits: DeviceBuf::alloc(ds41::DSPARK_BLOCK_SIZE * ds41::VOCAB_SIZE)?,
            draft_logits_batch: DeviceBuf::alloc(12 * ds41::VOCAB_SIZE)?,
            d_batch_draft_ids: UvaPinnedBuf::alloc(12)?,
            d_prob_temp: UvaPinnedBuf::alloc(1)?,
            d_prob_top_p: UvaPinnedBuf::alloc(1)?,
            d_prob_rng_u: UvaPinnedBuf::alloc(ds41::DSPARK_BLOCK_SIZE)?,
            d_reject_params: UvaPinnedBuf::alloc(6 * 8)?,
            d_reject_tokens: UvaPinnedBuf::alloc(6 * (ds41::DSPARK_BLOCK_SIZE + 1))?,
            d_reject_count: UvaPinnedBuf::alloc(6)?,
            draft_graph: None,
            draft_prob_graph: None,
            draft_prob_graph_k3: None,
            draft_prob_graph_k2: None,
            draft_prob_graph_k1: None,
            verify_prob_graph_b6: None,
            seed_graphs: HashMap::new(),
        })
    }
}

impl Gb300ModelRunner {
    /// Load a single real DeepSeek-V4.1-Flash-1017 layer (Layer 0, full attention + shared expert +
    /// 16 real MXFP4 experts: 12 in `HBM3e` + 4 in Grace `LPDDR5x` C2C UVA = 75%/25%) using <1.5 GiB HBM!
    /// That 12/4 split is a fixed probe fixture, not a mirror of production residency: production is
    /// `hw::DEFAULT_HOT_EXPERTS_PER_LAYER` = 330/384 (85.9%) and is dynamic at runtime.
    /// Safe to run alongside live `vllm-current.service` (~5.8 GiB free HBM).
    pub fn load_single_layer_probe(store: &SafetensorsStore, max_batch: usize) -> Result<Self> {
        let t0 = Instant::now();
        let device = Gb300Device::init()?;
        check_cuda(unsafe { ffi::ds_cublaslt_init() }, "cublaslt_init")?;
        let stream = device.create_stream_with_priority(StreamPriority::High)?;
        let aux_stream = device.create_stream_with_priority(StreamPriority::Normal)?;
        let swap_stream = device.create_stream_with_priority(StreamPriority::Normal)?;
        let step_arena = PinnedArena::new(16 * 1024 * 1024)?;

        let mut staging = UvaPinnedBuf::<u8>::alloc(12 * EXP_STRIDE)?;
        let (l0, hbm_exp, uva_exp) = load_layer_slabs(
            store, 0, 16, 12, None, &mut staging, &stream, &mut |_| {},
        )?;
        assert_eq!(hbm_exp, 12, "probe must have 12 HBM3e experts (75%)");
        assert_eq!(uva_exp, 4, "probe must have 4 Grace-C2C UVA experts (25%)");

        let final_norm = load_u16_hbm(store, "norm.weight", &stream)?;
        let rope_cos_sin = precompute_yarn_cos_sin_ats_hbm_hot(
            ds41::QK_ROPE_HEAD_DIM,
            GB300_ACTUAL_MAX_CONTEXT_TOKENS,
            0,
            10_000.0,
            16.0,
            32.0,
            1.0,
            &stream,
        )?;
        let rope_cos_sin_sw = precompute_yarn_cos_sin_ats_hbm_hot(
            ds41::QK_ROPE_HEAD_DIM,
            GB300_ACTUAL_MAX_CONTEXT_TOKENS,
            0,
            10_000.0,
            16.0,
            32.0,
            1.0,
            &stream,
        )?;
        let mut scratch = ScratchBuffers::alloc(1, max_batch, 1024)?;
        // Pre-seed h_hc & identity pre_mix & window indices once on GPU (CUDA Graph friendly!)
        let seed_h: Vec<u16> = (0..max_batch * ds41::HC_MULT * ds41::HIDDEN_SIZE)
            .map(|i| bf16::from_f32(((i % 31) as f32 - 15.0) * 0.05).to_bits())
            .collect();
        scratch.h_hc.copy_from_host(&seed_h, &stream)?;
        let mut init_pre = Vec::with_capacity(max_batch * ds41::HC_MULT);
        let mut win_idxs = Vec::with_capacity(max_batch * 8);
        for _ in 0..max_batch {
            init_pre.extend_from_slice(&[1.0f32, 0.0, 0.0, 0.0]);
            for t in 0..8i32 {
                win_idxs.push(t);
            }
        }
        scratch.d_init_pre.copy_from_host(&init_pre, &stream)?;
        scratch.d_win_idxs.copy_from_host(&win_idxs, &stream)?;
        scratch.window_kv.zero_async(&stream)?;
        scratch.sub_out_f32.zero_async(&stream)?;
        stream.sync()?;

        info!(
            elapsed_ms = t0.elapsed().as_millis(),
            hbm_experts = hbm_exp,
            uva_experts = uva_exp,
            "Loaded real DeepSeek-V4.1 Layer-0 probe on GB300 SM103"
        );

        Ok(Self {
            device,
            aux_stream,
            swap_stream,
            pending_swaps: VecDeque::new(),
            swap_events: Vec::new(),
            swap_ev_cursor: 0,
            commit_ptr_stage: [UvaPinnedBuf::alloc(1)?, UvaPinnedBuf::alloc(1)?],
            commit_mask_stage: [UvaPinnedBuf::alloc(1)?, UvaPinnedBuf::alloc(1)?],
            commit_stage_bank: 0,
            evict_ptr_stage: UvaPinnedBuf::alloc(1)?,
            evict_mask_stage: UvaPinnedBuf::alloc(1)?,
            swap_layer_cursor: 0,
            ev_fork_attn: CudaEvent::new()?,
            ev_join_kv: CudaEvent::new()?,
            ev_join_attn: CudaEvent::new()?,
            ev_fork_ffn: CudaEvent::new()?,
            ev_fork_shared: CudaEvent::new()?,
            ev_join_ffn: CudaEvent::new()?,
            stream,
            step_arena,
            embed_weight: None,
            final_norm,
            head_weight: None,
            rope_cos_sin,
            rope_cos_sin_sw,
            layers: vec![l0],
            scratch,
            prefill_scratch: None,
            graphs: HashMap::new(),
            real_graphs: HashMap::new(),
            real_prefill_graphs: HashMap::new(),
            prefill_swap_tick: 0,
            store: None,
            engram_hasher: None,
            engram_table_ptrs: None,
            engram_epoch: 0,
            dspark: None,
            vision: None,
            prefix_cache: Vec::new(),
            prefix_cache_clock: 0,
            slot_win_blocks: vec![Vec::new(); max_batch],
            win_bounce: None,
            prefix_bounce_u16: None,
            prefill_async_in_flight: false,
            metrics: None,
            is_probe_mode: true,
            in_warmup: false,
            swap_step_clock: 0,
            idle_warmup_queue: VecDeque::new(),
            cumulative_expert_hits: Vec::new(),
            loaded_hbm_experts: hbm_exp,
            loaded_uva_experts: uva_exp,
        })
    }

    /// Load the full 40-layer DeepSeek-V4.1-Flash-1017 checkpoint onto GB300 `HBM3e` + Grace C2C UVA.
    /// Requires >= 220 GiB free `HBM3e` (stop `vllm-current.service` first).
    pub fn load_full(store: &SafetensorsStore, max_batch: usize) -> Result<Self> {
        Self::load_full_inner(store, None, None, max_batch, &mut |_| {})
    }

    /// Load the full 40-layer model WITH Engram Grace-CPU tables + live startup phase callbacks.
    pub fn load_full_with_engram<F: FnMut(&str)>(
        store: Arc<SafetensorsStore>,
        engram_hasher: Option<Arc<EngramHasher>>,
        max_batch: usize,
        mut on_phase: F,
    ) -> Result<Self> {
        let store_ref: &SafetensorsStore = &store;
        Self::load_full_inner(
            store_ref,
            Some(Arc::clone(&store)),
            engram_hasher,
            max_batch,
            &mut on_phase,
        )
    }

    fn load_full_inner(
        store: &SafetensorsStore,
        owned_store: Option<Arc<SafetensorsStore>>,
        engram_hasher: Option<Arc<EngramHasher>>,
        max_batch: usize,
        on_phase: &mut dyn FnMut(&str),
    ) -> Result<Self> {
        let t0 = Instant::now();
        on_phase("Initializing GB300 SM103 (ATS NVLink-C2C)");
        let device = Gb300Device::init()?;
        let (free_b, total_b) = device.mem_info()?;
        let free_gib = free_b as f64 / (1024.0 * 1024.0 * 1024.0);
        if free_gib < 215.0 {
            bail!(
                "Full DeepSeek-V4.1-Flash-1017 requires >=215 GiB free HBM3e on GB300, but only {:.2}/{:.2} GiB is free (another process such as vllm-current.service is holding HBM). Use `--engine probe` or free GB300 HBM first.",
                free_gib,
                total_b as f64 / (1024.0 * 1024.0 * 1024.0)
            );
        }

        check_cuda(unsafe { ffi::ds_cublaslt_init() }, "cublaslt_init")?;
        let stream = device.create_stream_with_priority(StreamPriority::High)?;
        let aux_stream = device.create_stream_with_priority(StreamPriority::Normal)?;
        let swap_stream = device.create_stream_with_priority(StreamPriority::Normal)?;
        let step_arena = PinnedArena::new(64 * 1024 * 1024)?;

        on_phase("Loading embeddings (Grace UVA) & LM head weights");
        let embed_weight = Some(load_u16_uva(store, "embed.weight")?);
        let final_norm = load_u16_hbm(store, "norm.weight", &stream)?;
        let head_weight = Some(load_u16_hbm(store, "head.weight", &stream)?);

        on_phase("Preparing 40-layer weight staging (HBM + Grace UVA)");
        store.advise_engram_random();
        // Global-optimal water-filling per-layer HBM expert budget from `hot-experts-v1.bin`:
        // ranks all 40*384 experts globally by observed hit count and pins the top `total_hbm_budget`
        // (12,880 = same HBM as flat 40x322, clamped to [256, 384] per layer -> mathematically
        // minimizes total cold Grace-C2C expert misses across all 40 layers, 100% lossless!).
        let total_hbm_budget: usize = ds41::NUM_HIDDEN_LAYERS
            * ds_config::hw::DEFAULT_HOT_EXPERTS_PER_LAYER.saturating_sub(8);
        let seed_cache = load_hot_expert_cache(ds41::NUM_HIDDEN_LAYERS, ds41::N_ROUTED_EXPERTS);
        let mut per_layer_hot = [ds_config::hw::DEFAULT_HOT_EXPERTS_PER_LAYER.saturating_sub(8);
            ds41::NUM_HIDDEN_LAYERS];
        if let Some(ref counts) = seed_cache {
            const MIN_HOT: usize = 256;
            per_layer_hot = [MIN_HOT; ds41::NUM_HIDDEN_LAYERS];
            let mut extra: Vec<(u64, usize)> = Vec::with_capacity(
                ds41::NUM_HIDDEN_LAYERS * (ds41::N_ROUTED_EXPERTS - MIN_HOT),
            );
            for (lid, row) in counts.iter().enumerate() {
                let mut sorted = row.clone();
                sorted.sort_unstable_by(|a, b| b.cmp(a));
                for &hits in &sorted[MIN_HOT..ds41::N_ROUTED_EXPERTS] {
                    extra.push((hits, lid));
                }
            }
            extra.sort_unstable_by(|a, b| b.0.cmp(&a.0));
            let rem_budget = total_hbm_budget.saturating_sub(ds41::NUM_HIDDEN_LAYERS * MIN_HOT);
            for &(_, lid) in extra.iter().take(rem_budget) {
                per_layer_hot[lid] += 1;
            }
            let full_cnt = per_layer_hot
                .iter()
                .filter(|&&h| h == ds41::N_ROUTED_EXPERTS)
                .count();
            info!(
                total_hbm_budget,
                full_384_layers = full_cnt,
                min_layer_hot = per_layer_hot.iter().copied().min().unwrap_or(0),
                "Seeding global-optimal water-filling HBM hot-expert placement from hot-experts-v1.bin"
            );
        }
        let mut staging = UvaPinnedBuf::<u8>::alloc(ds41::N_ROUTED_EXPERTS * EXP_STRIDE)?;
        let mut layers = Vec::with_capacity(ds41::NUM_HIDDEN_LAYERS);
        let mut hbm_total = 0usize;
        let mut uva_total = 0usize;
        for lid in 0..ds41::NUM_HIDDEN_LAYERS {
            // Asynchronous NVMe lookahead 2 layers ahead keeps all 4 KIOXIA Gen5 queues saturated!
            if lid + 2 < ds41::NUM_HIDDEN_LAYERS {
                store.prefetch_layer(lid + 2);
            }
            let layer_hot = per_layer_hot[lid];
            let (lw, h, u) = load_layer_slabs(
                store,
                lid,
                ds41::N_ROUTED_EXPERTS,
                layer_hot,
                seed_cache.as_ref().map(|c| c[lid].as_slice()),
                &mut staging,
                &stream,
                on_phase,
            )?;
            hbm_total += h;
            uva_total += u;
            layers.push(lw);
            if (lid + 1) % 4 == 0 {
                store.drop_non_engram_page_cache();
            }
            if lid % 10 == 0 || lid == ds41::NUM_HIDDEN_LAYERS - 1 {
                info!(layer = lid, hbm_experts = hbm_total, uva_experts = uva_total, "loaded layer");
            }
        }
        drop(staging);

        let max_batch = max_batch.max(8);
        on_phase("Loading DSpark-5 MTP draft head (3 layers + 128 HBM experts)");
        let dspark = match DsparkState::load(store, max_batch, &stream) {
            Ok(ds) => {
                info!("Loaded native DSpark-5 (3-layer MTP) draft engine");
                Some(ds)
            }
            Err(e) => {
                tracing::warn!(error = %e, "DSPARK_LOAD_FAILED; continuing with AR=1");
                None
            }
        };
        store.drop_non_engram_page_cache();
        store.warm_engram_page_cache_bg();
        stream.sync()?;

        // === All weights are now resident in HBM3e + Grace UVA. Now set up runtime memory! ===
        on_phase("Building dual YaRN RoPE tables in memory");
        // Layers 2..39: full 1,048,576-position compressed YaRN RoPE (theta=160000, orig=65536, factor=16)
        let rope_cos_sin = precompute_yarn_cos_sin_ats_hbm_hot(
            ds41::QK_ROPE_HEAD_DIM,
            GB300_ACTUAL_MAX_CONTEXT_TOKENS,
            65_536,
            160_000.0,
            16.0,
            32.0,
            1.0,
            &stream,
        )?;
        // Layers 0..1 & DSpark: full 1,048,576-position sliding-window base RoPE (theta=10000, no YaRN)
        let rope_cos_sin_sw = precompute_yarn_cos_sin_ats_hbm_hot(
            ds41::QK_ROPE_HEAD_DIM,
            GB300_ACTUAL_MAX_CONTEXT_TOKENS,
            0,
            10_000.0,
            16.0,
            32.0,
            1.0,
            &stream,
        )?;

        on_phase("Allocating MLA KV caches & SM103 scratch buffers");
        let mut scratch = ScratchBuffers::alloc(ds41::NUM_HIDDEN_LAYERS, max_batch, ds41::VOCAB_SIZE)?;
        let mut init_pre = Vec::with_capacity(max_batch * ds41::HC_MULT);
        let mut win_idxs = Vec::with_capacity(max_batch * 8);
        for _ in 0..max_batch {
            init_pre.extend_from_slice(&[1.0f32, 0.0, 0.0, 0.0]);
            for t in 0..8i32 {
                win_idxs.push(t);
            }
        }
        scratch.d_init_pre.copy_from_host(&init_pre, &stream)?;
        scratch.d_win_idxs.copy_from_host(&win_idxs, &stream)?;
        scratch.window_kv.zero_async(&stream)?;
        scratch.sub_out_f32.zero_async(&stream)?;
        on_phase("Placing hot KV pages in HBM / binding overflow to Grace");
        // GPU-first-touch the first 32,768 tokens/slot (~1.56 GiB total across 16 slots = 524k HBM KV tokens)
        // of ATS compress_kv/index_k so GB300 ATS places hot KV pages in 8 TB/s HBM3e + 114 MiB GPU L2
        // (NUMA Node 1), while tokens 32k..1M transparently bind to 494 GiB Grace LPDDR5x (NUMA Node 0)!
        const GPU_PREFAULT_TOKS: usize = 32_768;
        for src in 0..4 {
            let ratio = if src < 3 { 2 } else { 1 };
            let clen = scratch.compress_max_lens[src];
            let pf_comp = (GPU_PREFAULT_TOKS / ratio).min(clen);
            check_cuda(
                unsafe {
                    ffi::ds_zero_u16_strided(
                        scratch.compress_kv[src].as_mut_ptr(),
                        clen * ds41::HEAD_DIM,
                        pf_comp * ds41::HEAD_DIM,
                        max_batch as i32,
                        stream.raw(),
                    )
                },
                "gpu_prefault_compress_kv",
            )?;
            check_cuda(
                unsafe {
                    ffi::ds_zero_u16_strided(
                        scratch.index_k[src].as_mut_ptr(),
                        clen * ds41::INDEX_HEAD_DIM,
                        pf_comp * ds41::INDEX_HEAD_DIM,
                        max_batch as i32,
                        stream.raw(),
                    )
                },
                "gpu_prefault_index_k",
            )?;
        }
        // Bind overflow KV tail `[GPU_PREFAULT_TOKS .. max_seq_len)` of every slot strictly to
        // Linux NUMA Node 0 (494 GiB Grace LPDDR5x) via `mbind(MPOL_BIND)` so ATS GPU first-touch
        // on long contexts (>8k tokens) NEVER drains GB300 HBM3e (NUMA Node 1) to exhaustion!
        // Verified by `specs/Gb300Engine.tla` (`NoHbmExhaustion`).
        let mut bound_overflow_bytes = 0usize;
        for src in 0..4 {
            let ratio = if src < 3 { 2 } else { 1 };
            let clen = scratch.compress_max_lens[src];
            let pf_comp = (GPU_PREFAULT_TOKS / ratio).min(clen);
            if pf_comp < clen {
                let tail = clen - pf_comp;
                for slot in 0..max_batch {
                    let comp_off = (slot * clen + pf_comp) * ds41::HEAD_DIM;
                    let idx_off = (slot * clen + pf_comp) * ds41::INDEX_HEAD_DIM;
                    match scratch.compress_kv[src].bind_range_node0(comp_off, tail * ds41::HEAD_DIM) {
                        Ok(b) => bound_overflow_bytes += b,
                        Err(e) => tracing::warn!(src, slot, error = %e, "mbind(node0) compress_kv overflow failed"),
                    }
                    match scratch.index_k[src].bind_range_node0(idx_off, tail * ds41::INDEX_HEAD_DIM) {
                        Ok(b) => bound_overflow_bytes += b,
                        Err(e) => tracing::warn!(src, slot, error = %e, "mbind(node0) index_k overflow failed"),
                    }
                }
            }
        }
        info!(
            bound_overflow_gib = format_args!("{:.2}", bound_overflow_bytes as f64 / (1024.0 * 1024.0 * 1024.0)),
            gpu_prefault_toks = GPU_PREFAULT_TOKS,
            "Bound ATS KV overflow tail [8k..1M) strictly to Grace NUMA Node 0 (HBM3e protected)"
        );
        for buf in &mut scratch.comp_kv_state { buf.zero_async(&stream)?; }
        for buf in &mut scratch.comp_sc_state { buf.zero_async(&stream)?; }
        stream.sync()?;

        on_phase("Allocating reusable M=8192 large-chunk prefill scratch");
        let prefill_scratch = {
            let mut chosen = None;
            for &try_m in &[PREFILL_MAX_M, 4096usize, 2048usize, 512usize] {
                match PrefillScratch::alloc(try_m, &stream) {
                    Ok(ps) => {
                        info!(
                            max_m = ps.max_m,
                            strip_m = ps.strip_m,
                            cold_stage_banks = ps.cold_stage_banks,
                            cold_stage_per_bank = ps.cold_stage_per_bank,
                            approx_mib = ps.approx_hbm_bytes as f64 / (1024.0 * 1024.0),
                            "Allocated dedicated large-chunk prefill scratch in HBM3e"
                        );
                        chosen = Some(ps);
                        break;
                    }
                    Err(e) => {
                        tracing::warn!(
                            try_m,
                            error = %e,
                            "PREFILL_SCRATCH_ALLOC_FAILED; trying smaller M"
                        );
                    }
                }
            }
            chosen
        };
        let win_bounce = Some(WinBlockBouncePool::alloc(layers.len())?);
        // Pre-allocate ~11.2 MiB pinned bounce buffer ONCE for zero-cudaHostAlloc prefix save/restore!
        let prefix_bounce_elems = (layers.len() + ds41::NUM_MTP_LAYERS)
            * WINDOW_RING_CAP
            * ds41::HEAD_DIM
            + 6 * COMP_STATE_RING * ds41::HEAD_DIM * 2;
        let prefix_bounce_u16 = Some(UvaPinnedBuf::<u16>::alloc(prefix_bounce_elems)?);
        stream.sync()?;

        if let Ok((free_b, total_b)) = device.mem_info() {
            info!(
                free_gib = free_b as f64 / (1024.0 * 1024.0 * 1024.0),
                total_gib = total_b as f64 / (1024.0 * 1024.0 * 1024.0),
                hbm_experts = hbm_total,
                uva_experts = uva_total,
                dspark = dspark.is_some(),
                prefill_max_m = prefill_scratch.as_ref().map_or(16, |p| p.max_m),
                "HBM_AFTER_LOAD"
            );
        }
        info!(
            elapsed_s = t0.elapsed().as_secs_f32(),
            hbm_experts = hbm_total,
            uva_experts = uva_total,
            dspark_enabled = dspark.is_some(),
            "Loaded full 40-layer DeepSeek-V4.1-Flash-1017 on GB300 SM103"
        );

        let engram_table_ptrs = if let Some(ref st) = owned_store {
            let w0 = st.tensor_bytes("layers.1.engram.embed.weight")?;
            let s0 = st.tensor_bytes("layers.1.engram.embed.scale")?;
            let w1 = st.tensor_bytes("layers.14.engram.embed.weight")?;
            let s1 = st.tensor_bytes("layers.14.engram.embed.scale")?;
            Some([
                (w0.as_ptr() as usize, w0.len(), s0.as_ptr() as usize, s0.len()),
                (w1.as_ptr() as usize, w1.len(), s1.as_ptr() as usize, s1.len()),
            ])
        } else {
            None
        };

        let mut swap_events = Vec::with_capacity(32);
        for _ in 0..32 {
            swap_events.push(CudaEvent::new()?);
        }

        Ok(Self {
            device,
            aux_stream,
            swap_stream,
            pending_swaps: VecDeque::with_capacity(32),
            swap_events,
            swap_ev_cursor: 0,
            commit_ptr_stage: [UvaPinnedBuf::alloc(32)?, UvaPinnedBuf::alloc(32)?],
            commit_mask_stage: [
                UvaPinnedBuf::alloc(ds41::NUM_HIDDEN_LAYERS)?,
                UvaPinnedBuf::alloc(ds41::NUM_HIDDEN_LAYERS)?,
            ],
            commit_stage_bank: 0,
            evict_ptr_stage: UvaPinnedBuf::alloc(32)?,
            evict_mask_stage: UvaPinnedBuf::alloc(ds41::NUM_HIDDEN_LAYERS)?,
            swap_layer_cursor: 0,
            ev_fork_attn: CudaEvent::new()?,
            ev_join_kv: CudaEvent::new()?,
            ev_join_attn: CudaEvent::new()?,
            ev_fork_ffn: CudaEvent::new()?,
            ev_fork_shared: CudaEvent::new()?,
            ev_join_ffn: CudaEvent::new()?,
            stream,
            step_arena,
            embed_weight,
            final_norm,
            head_weight,
            rope_cos_sin,
            rope_cos_sin_sw,
            layers,
            scratch,
            prefill_scratch,
            graphs: HashMap::new(),
            real_graphs: HashMap::new(),
            real_prefill_graphs: HashMap::new(),
            prefill_swap_tick: 0,
            store: owned_store,
            engram_hasher,
            engram_table_ptrs,
            engram_epoch: 0,
            dspark,
            vision: match crate::vision::VisionState::load(store) {
                Ok(Some(v)) => {
                    info!("Loaded native DeepSeek-V4.1 ViT + 3x3 Aligner vision encoder (Grace UVA, 0 HBM)");
                    Some(v)
                }
                Ok(None) => None,
                Err(e) => {
                    tracing::warn!(error = %e, "Vision encoder load skipped; running text-only");
                    None
                }
            },
            prefix_cache: Vec::new(),
            prefix_cache_clock: 0,
            slot_win_blocks: vec![Vec::new(); max_batch],
            win_bounce,
            prefix_bounce_u16,
            prefill_async_in_flight: false,
            metrics: None,
            is_probe_mode: false,
            in_warmup: false,
            swap_step_clock: 0,
            idle_warmup_queue: VecDeque::new(),
            cumulative_expert_hits: seed_cache
                .unwrap_or_else(|| vec![vec![0u64; ds41::N_ROUTED_EXPERTS]; ds41::NUM_HIDDEN_LAYERS]),
            loaded_hbm_experts: hbm_total,
            loaded_uva_experts: uva_total,
        })
    }

    /// Attach shared lock-free `EngineMetrics` for live flight-recorder & stall watchdog telemetry.
    pub fn set_metrics(&mut self, metrics: Arc<EngineMetrics>) {
        self.metrics = Some(metrics);
    }

    /// Synchronize any in-flight asynchronous intermediate prefill chunk (`!is_final`) before
    /// switching lanes to batched decode, DSpark-5, async hot-swap, or prefix snapshot operations.
    /// No-op when consecutive large prefill chunks pipeline back-to-back or when already synced.
    pub fn flush_async_prefill(&mut self) -> Result<()> {
        if !self.prefill_async_in_flight {
            return Ok(());
        }
        let fg = FlightGuard::enter(self.metrics.as_ref(), FlightPhase::FlushAsyncPrefill, 0);
        fg.set_subop(FlightSubop::StreamSync);
        self.stream.sync()?;
        if let Some(ref mut ps) = self.prefill_scratch {
            for bank in &mut ps.input_banks {
                bank.in_flight = false;
            }
        }
        fg.set_subop(FlightSubop::WinBounceDrain);
        self.flush_pending_win_blocks()?;
        self.prefill_async_in_flight = false;
        Ok(())
    }

    /// Record the pre-MoE portion of layer `lid` (static pointers -> 100% CUDA Graph capturable!).
    /// When `real_kv == true`, executes exact DeepSeek-V4.1 Engram (L1/L14), dual `RoPE` (10k SW / 160k `YaRN`),
    /// per-sequence sliding-window KV scatter, 4-source Compressor, 8-source Lightning Indexer, and dual-KV MLA!
    fn record_layer_pre_moe(&self, lid: usize, b: usize, real_kv: bool, stream: &CudaStream) -> Result<()> {
        let d = ds41::HIDDEN_SIZE as i32;
        let hc = ds41::HC_MULT as i32;
        let s = stream.raw();
        let layer = &self.layers[lid];

        let h_a = self.scratch.h_hc.as_ptr().cast_mut();
        let h_b = self.scratch.h_hc_alt.as_ptr().cast_mut();
        let pm_a = self.scratch.pre_mix.as_ptr().cast_mut();
        let pm_b = self.scratch.next_pre_mix.as_ptr().cast_mut();

        if lid == 0 {
            check_cuda(
                unsafe {
                    ffi::ds_cuda_memcpy_d2d(
                        pm_a.cast(),
                        self.scratch.d_init_pre.as_ptr().cast(),
                        b * ds41::HC_MULT * 4,
                        s,
                    )
                },
                "init_pre_mix_d2d",
            )?;
            if let Some(ref embed) = self.embed_weight {
                check_cuda(
                    unsafe {
                        ffi::ds_embed_expand_hc_bf16(
                            self.scratch.d_token_ids.as_ptr(),
                            embed.as_ptr(),
                            h_a,
                            b as i32,
                            d,
                            hc,
                            s,
                        )
                    },
                    "embed_expand_hc",
                )?;
            }
        }

        // 0. DeepSeek-V4.1 Engram n-gram gating at layers 1 & 14 (0 HBM for 189 GiB Grace mmap tables!)
        if real_kv
            && let Some(ref eng) = layer.engram {
                if self.engram_table_ptrs.is_some() {
                    check_cuda(
                        unsafe {
                            ffi::ds_wait_uva_flag_u32(
                                self.scratch.d_engram_ready.as_ptr().add(eng.layer_hash_idx),
                                self.scratch.d_engram_expected.as_ptr(),
                                s,
                            )
                        },
                        "engram_wait_uva_flag",
                    )?;
                }
                check_cuda(
                    unsafe {
                        if b == 1 {
                            ffi::ds_fp8_block32_gemm_bf16(
                                self.scratch.engram_emb_uva[eng.layer_hash_idx].as_ptr(),
                                eng.wkv.weight.as_ptr(),
                                eng.wkv.scale.as_ptr(),
                                self.scratch.engram_kv_proj.as_ptr().cast_mut(),
                                b as i32,
                                eng.wkv.n as i32,
                                eng.wkv.k as i32,
                                s,
                            )
                        } else {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16(
                                self.scratch.engram_emb_uva[eng.layer_hash_idx].as_ptr(),
                                eng.wkv.weight.as_ptr(),
                                eng.wkv.scale_swizzled.as_ptr(),
                                self.scratch.engram_kv_proj.as_ptr().cast_mut(),
                                b as i32,
                                eng.wkv.n as i32,
                                eng.wkv.k as i32,
                                s,
                            )
                        }
                    },
                    "engram_wkv",
                )?;
                check_cuda(
                    unsafe {
                        ffi::ds_engram_gate_bf16(
                            h_a,
                            self.scratch.engram_kv_proj.as_ptr(),
                            eng.q_weight.as_ptr(),
                            eng.k_weight.as_ptr(),
                            b as i32,
                            d,
                            hc,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    },
                    "engram_gate",
                )?;
            }

        // 0b. Extract DSpark target hidden h.mean(dim=2) right before layers 37, 38, 39!
        if real_kv
            && let Some(ref dsp) = self.dspark
                && (37..=39).contains(&lid) {
                    check_cuda(
                        unsafe {
                            ffi::ds_extract_hc_mean_bf16(
                                h_a,
                                dsp.main_hidden.as_ptr().cast_mut(),
                                (lid - 37) as i32,
                                3,
                                b as i32,
                                d,
                                hc,
                                s,
                            )
                        },
                        "dspark_extract_hc_mean",
                    )?;
                }

        // 1. Fused hc_pre + attn_norm (skipped when already cross-layer fused into previous layer's hc_post_ffn!).
        let attn_norm_prefused = lid > 0 && !(real_kv && layer.engram.is_some());
        if !attn_norm_prefused {
            check_cuda(
                unsafe {
                    if b >= 2 {
                        ffi::ds_hc_pre_rmsnorm_mxfp8_bf16(
                            h_a,
                            pm_a,
                            layer.attn_norm.as_ptr(),
                            self.scratch.h_norm.as_ptr().cast_mut(),
                            b as i32,
                            d,
                            hc,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    } else {
                        ffi::ds_hc_pre_rmsnorm_bf16(
                            h_a,
                            pm_a,
                            layer.attn_norm.as_ptr(),
                            self.scratch.h_norm.as_ptr().cast_mut(),
                            b as i32,
                            d,
                            hc,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    }
                },
                "hc_pre_attn_norm",
            )?;
        }

        // 2. ONE contention-free stacked wq_a_kv [1792, 5120] GEMM (B=1: 160t FP8 ~4.8us; B>=2: pre-quantized cuBLASLt!),
        //    then FORK aux_stream for fused 1.4us kv_norm+rope+write (ev_join_kv) + hc_attn_mixes behind MLA+wo_a+wo_b!
        let win_layer_off = lid * self.scratch.max_batch * WINDOW_RING_CAP * ds41::HEAD_DIM;
        let qr_kv_stride = (ds41::Q_LORA_RANK + ds41::HEAD_DIM) as i32;
        let rope_ptr = if real_kv && layer.compress_ratio == 0 {
            self.rope_cos_sin_sw.as_ptr()
        } else {
            self.rope_cos_sin.as_ptr()
        };
        check_cuda(
            unsafe {
                if b == 1 {
                    ffi::ds_fp8_wqa_160t_bf16(
                        self.scratch.h_norm.as_ptr(),
                        layer.wq_a_kv.weight.as_ptr(),
                        layer.wq_a_kv.scale.as_ptr(),
                        self.scratch.qr.as_ptr().cast_mut(),
                        b as i32,
                        layer.wq_a_kv.n as i32,
                        layer.wq_a_kv.k as i32,
                        s,
                    )
                } else {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                        layer.wq_a_kv.weight.as_ptr(),
                        layer.wq_a_kv.scale_swizzled.as_ptr(),
                        self.scratch.qr.as_ptr().cast_mut(),
                        b as i32,
                        layer.wq_a_kv.n as i32,
                        layer.wq_a_kv.k as i32,
                        s,
                    )
                }
            },
            "wq_a_kv",
        )?;
        self.ev_fork_attn.record(stream)?;
        self.ev_fork_attn.wait_on(&self.aux_stream)?;
        if real_kv {
            check_cuda(
                unsafe {
                    ffi::ds_kv_norm_rope_scatter_strided_bf16(
                        self.scratch.qr.as_ptr().add(ds41::Q_LORA_RANK),
                        qr_kv_stride,
                        layer.kv_norm.as_ptr(),
                        rope_ptr,
                        self.scratch.d_pos_ids.as_ptr(),
                        self.scratch.d_seq_slots.as_ptr(),
                        self.scratch.window_kv.as_ptr().cast_mut().add(win_layer_off),
                        WINDOW_RING_CAP as i32,
                        b as i32,
                        ds41::HEAD_DIM as i32,
                        ds41::QK_ROPE_HEAD_DIM as i32,
                        ds41::RMS_NORM_EPS,
                        self.aux_stream.raw(),
                    )
                },
                "kv_norm_rope_scatter_aux",
            )?;
            // Run Compressor + Indexer K-append + weights_proj on aux_stream (workspace[1]) CONCURRENTLY
            // with q_norm + wq_b + indexer_wq_b + indexer_rope_q on main_stream (workspace[0])!
            if let Some(ref idx) = layer.indexer {
                if let Some(ref comp) = layer.compressor {
                    check_cuda(
                        unsafe {
                            ffi::ds_cublaslt_bf16_gemm_f32(
                                self.scratch.h_norm.as_ptr(),
                                comp.wkv.as_ptr(),
                                self.scratch.comp_kv_f32.as_ptr().cast_mut(),
                                b as i32,
                                ds41::HEAD_DIM as i32,
                                d,
                                self.aux_stream.raw(),
                            )
                        },
                        "comp_wkv_aux",
                    )?;
                    let (sc_ptr, kv_st_ptr, sc_st_ptr) = if let Some(ref wg) = comp.wgate {
                        check_cuda(
                            unsafe {
                                ffi::ds_cublaslt_bf16_gemm_f32(
                                    self.scratch.h_norm.as_ptr(),
                                    wg.as_ptr(),
                                    self.scratch.comp_sc_f32.as_ptr().cast_mut(),
                                    b as i32,
                                    ds41::HEAD_DIM as i32,
                                    d,
                                    self.aux_stream.raw(),
                                )
                            },
                            "comp_wgate_aux",
                        )?;
                        (
                            self.scratch.comp_sc_f32.as_ptr(),
                            self.scratch.comp_kv_state[comp.kv_src_idx].as_ptr().cast_mut(),
                            self.scratch.comp_sc_state[comp.kv_src_idx].as_ptr().cast_mut(),
                        )
                    } else {
                        (std::ptr::null(), std::ptr::null_mut(), std::ptr::null_mut())
                    };
                    check_cuda(
                        unsafe {
                            ffi::ds_compressor_pool_norm_bf16(
                                self.scratch.comp_kv_f32.as_ptr(),
                                sc_ptr,
                                comp.norm.as_ptr(),
                                kv_st_ptr,
                                sc_st_ptr,
                                self.scratch.d_pos_ids.as_ptr(),
                                self.scratch.d_seq_slots.as_ptr(),
                                self.scratch.comp_latent.as_ptr().cast_mut(),
                                b as i32,
                                ds41::HEAD_DIM as i32,
                                comp.ratio as i32,
                                ds41::RMS_NORM_EPS,
                                self.aux_stream.raw(),
                            )
                        },
                        "compressor_pool_norm_aux",
                    )?;
                    let wk = idx.wk.as_ref().expect("kv source indexer owns wk");
                    let kn = idx.k_norm.as_ref().expect("kv source indexer owns k_norm");
                    check_cuda(
                        unsafe {
                            ffi::ds_cublaslt_bf16_gemm_f32(
                                self.scratch.comp_latent.as_ptr(),
                                wk.as_ptr(),
                                self.scratch.idx_k_raw_f32.as_ptr().cast_mut(),
                                b as i32,
                                ds41::INDEX_HEAD_DIM as i32,
                                ds41::HEAD_DIM as i32,
                                self.aux_stream.raw(),
                            )
                        },
                        "indexer_wk_aux",
                    )?;
                    check_cuda(
                        unsafe {
                            ffi::ds_indexer_append_k_and_rope_latent_bf16(
                                self.scratch.idx_k_raw_f32.as_ptr(),
                                kn.as_ptr(),
                                self.scratch.comp_latent.as_ptr(),
                                rope_ptr,
                                self.scratch.d_pos_ids.as_ptr(),
                                self.scratch.d_seq_slots.as_ptr(),
                                self.scratch.index_k[comp.kv_src_idx].as_ptr().cast_mut(),
                                self.scratch.compress_kv[comp.kv_src_idx].as_ptr().cast_mut(),
                                self.scratch.compress_max_lens[comp.kv_src_idx] as i32,
                                b as i32,
                                comp.ratio as i32,
                                ds41::HEAD_DIM as i32,
                                ds41::INDEX_HEAD_DIM as i32,
                                ds41::QK_ROPE_HEAD_DIM as i32,
                                ds41::RMS_NORM_EPS,
                                self.aux_stream.raw(),
                            )
                        },
                        "indexer_append_k_and_rope_latent_aux",
                    )?;
                }
                check_cuda(
                    unsafe {
                        ffi::ds_cublaslt_bf16_gemm_f32(
                            self.scratch.h_norm.as_ptr(),
                            idx.weights_proj.as_ptr(),
                            self.scratch.idx_w_f32.as_ptr().cast_mut(),
                            b as i32,
                            ds41::INDEX_N_HEADS as i32,
                            d,
                            self.aux_stream.raw(),
                        )
                    },
                    "indexer_weights_proj_aux",
                )?;
            }
        } else {
            check_cuda(
                unsafe {
                    ffi::ds_kv_norm_rope_write_strided_bf16(
                        self.scratch.qr.as_ptr().add(ds41::Q_LORA_RANK),
                        qr_kv_stride,
                        layer.kv_norm.as_ptr(),
                        rope_ptr,
                        self.scratch.d_pos_ids.as_ptr(),
                        self.scratch.kv_cur.as_ptr().cast_mut(),
                        self.scratch.window_kv.as_ptr().cast_mut().add(win_layer_off),
                        b as i32,
                        ds41::HEAD_DIM as i32,
                        ds41::QK_ROPE_HEAD_DIM as i32,
                        ds41::RMS_NORM_EPS,
                        self.aux_stream.raw(),
                    )
                },
                "kv_norm_rope_write_aux",
            )?;
        }
        self.ev_join_kv.record(&self.aux_stream)?;

        // 3. Q projection + (when real_kv) Lightning Indexer (100% bit-exact BF16 qr_norm, reusing MXFP8 quant!).
        if real_kv && layer.indexer.is_some() {
            let idx = layer.indexer.as_ref().unwrap();
            check_cuda(
                unsafe {
                    ffi::ds_rmsnorm_strided_bf16(
                        self.scratch.qr.as_ptr(),
                        qr_kv_stride,
                        layer.q_norm.as_ptr(),
                        self.scratch.qr_norm.as_ptr().cast_mut(),
                        b as i32,
                        ds41::Q_LORA_RANK as i32,
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "q_norm_strided",
            )?;
            if b == 1 {
                check_cuda(
                    unsafe {
                        ffi::ds_fp8_block32_gemm_bf16(
                            self.scratch.qr_norm.as_ptr(),
                            layer.wq_b.weight.as_ptr(),
                            layer.wq_b.scale.as_ptr(),
                            self.scratch.q.as_ptr().cast_mut(),
                            b as i32,
                            layer.wq_b.n as i32,
                            layer.wq_b.k as i32,
                            s,
                        )
                    },
                    "wq_b_post_qnorm",
                )?;
                check_cuda(
                    unsafe {
                        ffi::ds_fp8_block32_gemm_bf16(
                            self.scratch.qr_norm.as_ptr(),
                            idx.wq_b.weight.as_ptr(),
                            idx.wq_b.scale.as_ptr(),
                            self.scratch.idx_q_bf16.as_ptr().cast_mut(),
                            b as i32,
                            idx.wq_b.n as i32,
                            idx.wq_b.k as i32,
                            s,
                        )
                    },
                    "indexer_wq_b",
                )?;
            } else {
                check_cuda(
                    unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16(
                            self.scratch.qr_norm.as_ptr(),
                            layer.wq_b.weight.as_ptr(),
                            layer.wq_b.scale_swizzled.as_ptr(),
                            self.scratch.q.as_ptr().cast_mut(),
                            b as i32,
                            layer.wq_b.n as i32,
                            layer.wq_b.k as i32,
                            s,
                        )
                    },
                    "wq_b_post_qnorm",
                )?;
                check_cuda(
                    unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                            idx.wq_b.weight.as_ptr(),
                            idx.wq_b.scale_swizzled.as_ptr(),
                            self.scratch.idx_q_bf16.as_ptr().cast_mut(),
                            b as i32,
                            idx.wq_b.n as i32,
                            idx.wq_b.k as i32,
                            s,
                        )
                    },
                    "indexer_wq_b_prequant",
                )?;
            }
            check_cuda(
                unsafe {
                    ffi::ds_rope_bf16(
                        self.scratch.idx_q_bf16.as_ptr().cast_mut(),
                        rope_ptr,
                        self.scratch.d_pos_ids.as_ptr(),
                        b as i32,
                        ds41::INDEX_N_HEADS as i32,
                        ds41::INDEX_HEAD_DIM as i32,
                        ds41::QK_ROPE_HEAD_DIM as i32,
                        0,
                        s,
                    )
                },
                "indexer_rope_q",
            )?;
            // Join aux_stream (kv_norm_rope_scatter + compressor + indexer_append_k + weights_proj) before scoring!
            self.ev_join_kv.wait_on(stream)?;
            let cand_mode = if lid == ds41::CANDIDATE_SOURCE_LAYER_ID {
                1
            } else if lid > ds41::CANDIDATE_SOURCE_LAYER_ID {
                2
            } else {
                0
            };
            let max_cand_blocks = self
                .scratch
                .max_seq_len
                .div_ceil(ds41::CANDIDATE_BLOCK_SIZE);
            check_cuda(
                unsafe {
                    ffi::ds_indexer_score_topk_candidates_ring_bf16(
                        self.scratch.idx_q_bf16.as_ptr(),
                        self.scratch.idx_w_f32.as_ptr(),
                        self.scratch.index_k[idx.kv_src_idx].as_ptr(),
                        self.scratch.d_pos_ids.as_ptr(),
                        self.scratch.d_seq_slots.as_ptr(),
                        self.scratch.idx_score_scratch.as_ptr().cast_mut(),
                        self.scratch.cand_block_scores.as_ptr().cast_mut(),
                        self.scratch.cand_blocks.as_ptr().cast_mut(),
                        self.scratch.d_active_topk_idxs.as_ptr().cast_mut(),
                        b as i32,
                        ds41::SLIDING_WINDOW as i32,
                        WINDOW_RING_CAP as i32,
                        ds41::INDEX_TOPK as i32,
                        idx.ratio as i32,
                        self.scratch.compress_max_lens[idx.kv_src_idx] as i32,
                        max_cand_blocks as i32,
                        ds41::CANDIDATE_TOPK_BLOCKS as i32,
                        ds41::CANDIDATE_BLOCK_SIZE as i32,
                        cand_mode,
                        ds41::INDEX_N_HEADS as i32,
                        ds41::INDEX_HEAD_DIM as i32,
                        s,
                    )
                },
                "indexer_score_topk_candidates",
            )?;
        } else {
            check_cuda(
                unsafe {
                    if b == 1 {
                        ffi::ds_rmsnorm_fp8_block32_gemm_bf16_strided(
                            self.scratch.qr.as_ptr(),
                            qr_kv_stride,
                            layer.q_norm.as_ptr(),
                            layer.wq_b.weight.as_ptr(),
                            layer.wq_b.scale.as_ptr(),
                            self.scratch.q.as_ptr().cast_mut(),
                            b as i32,
                            layer.wq_b.n as i32,
                            layer.wq_b.k as i32,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    } else {
                        ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
                            self.scratch.qr.as_ptr(),
                            qr_kv_stride,
                            layer.q_norm.as_ptr(),
                            layer.wq_b.weight.as_ptr(),
                            layer.wq_b.scale_swizzled.as_ptr(),
                            self.scratch.q.as_ptr().cast_mut(),
                            b as i32,
                            layer.wq_b.n as i32,
                            layer.wq_b.k as i32,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    }
                },
                "q_norm_wq_b",
            )?;
            if real_kv && layer.compress_ratio == 0 {
                check_cuda(
                    unsafe {
                        ffi::ds_build_window_topk_idxs_ring(
                            self.scratch.d_pos_ids.as_ptr(),
                            self.scratch.d_active_topk_idxs.as_ptr().cast_mut(),
                            b as i32,
                            ds41::SLIDING_WINDOW as i32,
                            WINDOW_RING_CAP as i32,
                            s,
                        )
                    },
                    "build_window_topk_idxs",
                )?;
            }
            // Wait ONLY for kv_ring_write (already finished!) before fused RoPE+MLA+invRoPE+direct MXFP8!
            self.ev_join_kv.wait_on(stream)?;
        }

        // Record fork BEFORE launching MLA, then launch critical-path MLA FIRST on HIGH-priority stream
        // before queuing low-priority hc_attn_mixes_aux so aux_stream NEVER preempts MLA!
        self.ev_fork_shared.record(stream)?;
        self.ev_fork_shared.wait_on(&self.aux_stream)?;
        if real_kv {
            let (comp_ptr, max_comp, topk) = if let Some(src) = layer.kv_src_idx {
                (
                    self.scratch.compress_kv[src].as_ptr(),
                    self.scratch.compress_max_lens[src] as i32,
                    (ds41::SLIDING_WINDOW + ds41::INDEX_TOPK) as i32,
                )
            } else {
                (std::ptr::null(), 0, ds41::SLIDING_WINDOW as i32)
            };
            check_cuda(
                unsafe {
                    if b == 1 {
                        ffi::ds_sparse_mla_attn_rope_dual_bf16(
                            self.scratch.q.as_ptr(),
                            self.scratch.window_kv.as_ptr().add(win_layer_off),
                            comp_ptr,
                            self.scratch.d_seq_slots.as_ptr(),
                            layer.attn_sink.as_ptr(),
                            self.scratch.d_active_topk_idxs.as_ptr(),
                            rope_ptr,
                            self.scratch.d_pos_ids.as_ptr(),
                            self.scratch.attn_out.as_ptr().cast_mut(),
                            b as i32,
                            ds41::NUM_ATTENTION_HEADS as i32,
                            ds41::HEAD_DIM as i32,
                            ds41::QK_ROPE_HEAD_DIM as i32,
                            WINDOW_RING_CAP as i32,
                            max_comp,
                            topk,
                            (ds41::HEAD_DIM as f32).sqrt().recip(),
                            s,
                        )
                    } else {
                        ffi::ds_sparse_mla_attn_rope_dual_mxfp8(
                            self.scratch.q.as_ptr(),
                            self.scratch.window_kv.as_ptr().add(win_layer_off),
                            comp_ptr,
                            self.scratch.d_seq_slots.as_ptr(),
                            layer.attn_sink.as_ptr(),
                            self.scratch.d_active_topk_idxs.as_ptr(),
                            rope_ptr,
                            self.scratch.d_pos_ids.as_ptr(),
                            b as i32,
                            ds41::NUM_ATTENTION_HEADS as i32,
                            ds41::HEAD_DIM as i32,
                            ds41::QK_ROPE_HEAD_DIM as i32,
                            ds41::O_GROUPS as i32,
                            WINDOW_RING_CAP as i32,
                            max_comp,
                            topk,
                            (ds41::HEAD_DIM as f32).sqrt().recip(),
                            s,
                        )
                    }
                },
                "sparse_mla_attn_rope_dual",
            )?;
        } else {
            check_cuda(
                unsafe {
                    ffi::ds_sparse_mla_attn_rope_mxfp8(
                        self.scratch.q.as_ptr(),
                        self.scratch.window_kv.as_ptr().add(win_layer_off),
                        layer.attn_sink.as_ptr(),
                        self.scratch.d_win_idxs.as_ptr(),
                        rope_ptr,
                        self.scratch.d_pos_ids.as_ptr(),
                        b as i32,
                        ds41::NUM_ATTENTION_HEADS as i32,
                        ds41::HEAD_DIM as i32,
                        ds41::QK_ROPE_HEAD_DIM as i32,
                        ds41::O_GROUPS as i32,
                        8,
                        (ds41::HEAD_DIM as f32).sqrt().recip(),
                        s,
                    )
                },
                "sparse_mla_attn_rope_mxfp8",
            )?;
        }
        check_cuda(
            unsafe {
                if b <= 16 {
                    ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                        h_a,
                        layer.hc_attn_fn.as_ptr(),
                        layer.hc_attn_scale.as_ptr(),
                        layer.hc_attn_base.as_ptr(),
                        pm_b,
                        self.scratch.post_mix.as_ptr().cast_mut(),
                        self.scratch.comb_mix.as_ptr().cast_mut(),
                        lid as i32,
                        b as i32,
                        ds41::RMS_NORM_EPS,
                        ds41::HC_EPS,
                        self.aux_stream.raw(),
                    )
                } else {
                    ffi::ds_hc_mixes_sinkhorn_bf16(
                        h_a,
                        layer.hc_attn_fn.as_ptr(),
                        layer.hc_attn_scale.as_ptr(),
                        layer.hc_attn_base.as_ptr(),
                        pm_b,
                        self.scratch.post_mix.as_ptr().cast_mut(),
                        self.scratch.comb_mix.as_ptr().cast_mut(),
                        b as i32,
                        d,
                        hc,
                        ds41::HC_SINKHORN_ITERS as i32,
                        ds41::RMS_NORM_EPS,
                        ds41::HC_EPS,
                        self.aux_stream.raw(),
                    )
                }
            },
            "hc_attn_mixes_aux",
        )?;
        self.ev_join_attn.record(&self.aux_stream)?;
        // ONE-CALL grouped_wo_a: zero-barrier SM103 FP8 GEMV at B=1 (zero act_quant!), cuBLASLt MXFP8 at B>=2!
        check_cuda(
            unsafe {
                if b == 1 && real_kv {
                    ffi::ds_grouped_wo_a_fp8_bf16(
                        self.scratch.attn_out.as_ptr(),
                        layer.wo_a.weight.as_ptr(),
                        layer.wo_a.scale.as_ptr(),
                        self.scratch.o_lora.as_ptr().cast_mut(),
                        b as i32,
                        ds41::O_GROUPS as i32,
                        ds41::O_LORA_RANK as i32,
                        (ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM / ds41::O_GROUPS) as i32,
                        s,
                    )
                } else {
                    ffi::ds_cublaslt_grouped_wo_a_mxfp8_prequant(
                        layer.wo_a.weight.as_ptr(),
                        layer.wo_a.scale_swizzled.as_ptr(),
                        self.scratch.o_lora.as_ptr().cast_mut(),
                        b as i32,
                        ds41::O_GROUPS as i32,
                        ds41::O_LORA_RANK as i32,
                        (ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM / ds41::O_GROUPS) as i32,
                        s,
                    )
                }
            },
            "grouped_wo_a",
        )?;
        check_cuda(
            unsafe {
                if b == 1 {
                    ffi::ds_fp8_block32_gemm_bf16(
                        self.scratch.o_lora.as_ptr(),
                        layer.wo_b.weight.as_ptr(),
                        layer.wo_b.scale.as_ptr(),
                        self.scratch.sub_out.as_ptr().cast_mut(),
                        b as i32,
                        layer.wo_b.n as i32,
                        layer.wo_b.k as i32,
                        s,
                    )
                } else {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16(
                        self.scratch.o_lora.as_ptr(),
                        layer.wo_b.weight.as_ptr(),
                        layer.wo_b.scale_swizzled.as_ptr(),
                        self.scratch.sub_out.as_ptr().cast_mut(),
                        b as i32,
                        layer.wo_b.n as i32,
                        layer.wo_b.k as i32,
                        s,
                    )
                }
            },
            "wo_b",
        )?;

        // Wait for hc_attn_mixes (finished ~28us ago!) before hc_post_attn
        self.ev_join_attn.wait_on(stream)?;

        let n_loaded = layer.n_routed_experts as i32;
        let use_router_hc_mega = b <= 16 && n_loaded == ds41::N_ROUTED_EXPERTS as i32;

        // 4+5. Fused hc_post_attn + hc_pre_ffn_norm when use_router_hc_mega (saves 40 launches + 40x 40KB*B round-trips!)
        if use_router_hc_mega {
            check_cuda(
                unsafe {
                    ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                        self.scratch.sub_out.as_ptr(),
                        std::ptr::null_mut(),
                        h_a,
                        self.scratch.post_mix.as_ptr(),
                        self.scratch.comb_mix.as_ptr(),
                        h_b,
                        pm_b,
                        layer.ffn_norm.as_ptr(),
                        self.scratch.h_norm.as_ptr().cast_mut(),
                        b as i32,
                        0,
                        0,
                        if b >= 2 { 3 } else { 0 },
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "hc_post_attn_pre_ffn_norm",
            )?;
        } else {
            check_cuda(
                unsafe {
                    ffi::ds_hc_post_bf16(
                        self.scratch.sub_out.as_ptr(),
                        h_a,
                        self.scratch.post_mix.as_ptr(),
                        self.scratch.comb_mix.as_ptr(),
                        h_b,
                        b as i32,
                        d,
                        hc,
                        s,
                    )
                },
                "hc_post_attn",
            )?;
            self.ev_fork_ffn.record(stream)?;
            self.ev_fork_ffn.wait_on(&self.aux_stream)?;
            check_cuda(
                unsafe {
                    if (2..=16).contains(&b) {
                        ffi::ds_hc_pre_rmsnorm_bf16_and_moe_f16(
                            h_b,
                            pm_b,
                            layer.ffn_norm.as_ptr(),
                            self.scratch.h_norm.as_ptr().cast_mut(),
                            b as i32,
                            d,
                            hc,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    } else {
                        ffi::ds_hc_pre_rmsnorm_bf16(
                            h_b,
                            pm_b,
                            layer.ffn_norm.as_ptr(),
                            self.scratch.h_norm.as_ptr().cast_mut(),
                            b as i32,
                            d,
                            hc,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    }
                },
                "hc_pre_ffn_norm",
            )?;
            check_cuda(
                unsafe {
                    ffi::ds_hc_mixes_sinkhorn_bf16(
                        h_b,
                        layer.hc_ffn_fn.as_ptr(),
                        layer.hc_ffn_scale.as_ptr(),
                        layer.hc_ffn_base.as_ptr(),
                        pm_a,
                        self.scratch.post_mix.as_ptr().cast_mut(),
                        self.scratch.comb_mix.as_ptr().cast_mut(),
                        b as i32,
                        d,
                        hc,
                        ds41::HC_SINKHORN_ITERS as i32,
                        ds41::RMS_NORM_EPS,
                        ds41::HC_EPS,
                        self.aux_stream.raw(),
                    )
                },
                "hc_ffn_mixes_aux",
            )?;
        }

        self.ev_fork_shared.record(stream)?;
        self.ev_fork_shared.wait_on(&self.aux_stream)?;

        if use_router_hc_mega {
            // Launch router-only (384 CTAs, h_b_hc=null) on high-priority main stream so MoE starts ~5-11us earlier,
            // while hc_ffn_mixes_sinkhorn (200 CTAs) runs completely hidden on aux_stream behind MoE w13+w2!
            check_cuda(
                unsafe {
                    let miss_ptr = self.scratch.d_layer_uva_miss.as_ptr().cast_mut().add(lid * 8);
                    let used_ptr = self.scratch.d_layer_used_mask.as_ptr().cast_mut().add(lid * 6);
                    ffi::ds_ffn_router_hc_megakernel(
                        self.scratch.h_norm.as_ptr(),
                        layer.gate_weight.as_ptr(),
                        layer.gate_bias.as_ptr(),
                        layer.expert_ptr_table.as_ptr(),
                        layer.expert_hbm_mask.as_ptr(),
                        miss_ptr,
                        used_ptr,
                        self.scratch.gate_logits.as_ptr().cast_mut(),
                        self.scratch.moe_weights.as_ptr().cast_mut(),
                        self.scratch.moe_indices.as_ptr().cast_mut(),
                        self.scratch.moe_group_ws.as_ptr().cast_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        lid as i32,
                        b as i32,
                        ds41::ROUTED_SCALING_FACTOR,
                        ds41::RMS_NORM_EPS,
                        ds41::HC_EPS,
                        s,
                    )
                },
                "ffn_router_only_megakernel",
            )?;
        }

        check_cuda(
            unsafe {
                if b == 1 {
                    ffi::ds_fp8_block32_gemm_bf16(
                        self.scratch.h_norm.as_ptr(),
                        layer.shared_w13.weight.as_ptr(),
                        layer.shared_w13.scale.as_ptr(),
                        self.scratch.ffn_gate.as_ptr().cast_mut(),
                        b as i32,
                        layer.shared_w13.n as i32,
                        layer.shared_w13.k as i32,
                        self.aux_stream.raw(),
                    )
                } else if use_router_hc_mega {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                        layer.shared_w13.weight.as_ptr(),
                        layer.shared_w13.scale_swizzled.as_ptr(),
                        self.scratch.ffn_gate.as_ptr().cast_mut(),
                        b as i32,
                        layer.shared_w13.n as i32,
                        layer.shared_w13.k as i32,
                        self.aux_stream.raw(),
                    )
                } else {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_aux(
                        self.scratch.h_norm.as_ptr(),
                        layer.shared_w13.weight.as_ptr(),
                        layer.shared_w13.scale_swizzled.as_ptr(),
                        self.scratch.ffn_gate.as_ptr().cast_mut(),
                        b as i32,
                        layer.shared_w13.n as i32,
                        layer.shared_w13.k as i32,
                        self.aux_stream.raw(),
                    )
                }
            },
            "shared_w13_aux",
        )?;
        check_cuda(
            unsafe {
                if b == 1 {
                    ffi::ds_swiglu_stacked_bf16(
                        self.scratch.ffn_gate.as_ptr(),
                        self.scratch.ffn_act.as_ptr().cast_mut(),
                        b as i32,
                        ds41::MOE_INTERMEDIATE_SIZE as i32,
                        ds41::SWIGLU_LIMIT,
                        self.aux_stream.raw(),
                    )
                } else {
                    ffi::ds_swiglu_stacked_mxfp8_aux(
                        self.scratch.ffn_gate.as_ptr(),
                        b as i32,
                        ds41::MOE_INTERMEDIATE_SIZE as i32,
                        ds41::SWIGLU_LIMIT,
                        self.aux_stream.raw(),
                    )
                }
            },
            "shared_swiglu_aux",
        )?;
        check_cuda(
            unsafe {
                if b == 1 {
                    ffi::ds_fp8_block32_gemm_bf16(
                        self.scratch.ffn_act.as_ptr(),
                        layer.shared_w2.weight.as_ptr(),
                        layer.shared_w2.scale.as_ptr(),
                        self.scratch.sub_out.as_ptr().cast_mut(),
                        b as i32,
                        layer.shared_w2.n as i32,
                        layer.shared_w2.k as i32,
                        self.aux_stream.raw(),
                    )
                } else {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                        layer.shared_w2.weight.as_ptr(),
                        layer.shared_w2.scale_swizzled.as_ptr(),
                        self.scratch.sub_out.as_ptr().cast_mut(),
                        b as i32,
                        layer.shared_w2.n as i32,
                        layer.shared_w2.k as i32,
                        self.aux_stream.raw(),
                    )
                }
            },
            "shared_w2_aux",
        )?;
        if use_router_hc_mega {
            check_cuda(
                unsafe {
                    ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                        h_b,
                        layer.hc_ffn_fn.as_ptr(),
                        layer.hc_ffn_scale.as_ptr(),
                        layer.hc_ffn_base.as_ptr(),
                        pm_a,
                        self.scratch.post_mix.as_ptr().cast_mut(),
                        self.scratch.comb_mix.as_ptr().cast_mut(),
                        lid as i32,
                        b as i32,
                        ds41::RMS_NORM_EPS,
                        ds41::HC_EPS,
                        self.aux_stream.raw(),
                    )
                },
                "hc_ffn_mixes_aux",
            )?;
        }
        self.ev_join_ffn.record(&self.aux_stream)?;

        if !use_router_hc_mega {
            check_cuda(
                unsafe {
                    if b <= 8 {
                        ffi::ds_bf16_gate_coop_f32(
                            self.scratch.h_norm.as_ptr(),
                            layer.gate_weight.as_ptr(),
                            self.scratch.gate_logits.as_ptr().cast_mut(),
                            b as i32,
                            ds41::N_ROUTED_EXPERTS as i32,
                            d,
                            s,
                        )
                    } else {
                        ffi::ds_cublaslt_bf16_gemm_f32(
                            self.scratch.h_norm.as_ptr(),
                            layer.gate_weight.as_ptr(),
                            self.scratch.gate_logits.as_ptr().cast_mut(),
                            b as i32,
                            ds41::N_ROUTED_EXPERTS as i32,
                            d,
                            s,
                        )
                    }
                },
                "moe_gate_proj",
            )?;
            if (2..=16).contains(&b) {
                check_cuda(
                    unsafe {
                        let miss_ptr = self.scratch.d_layer_uva_miss.as_ptr().cast_mut().add(lid * 8);
                        ffi::ds_moe_gate_topk_and_group(
                            self.scratch.gate_logits.as_ptr(),
                            layer.gate_bias.as_ptr(),
                            layer.expert_ptr_table.as_ptr().cast(),
                            layer.expert_hbm_mask.as_ptr(),
                            miss_ptr,
                            self.scratch.moe_weights.as_ptr().cast_mut(),
                            self.scratch.moe_indices.as_ptr().cast_mut(),
                            self.scratch.moe_group_ws.as_ptr().cast_mut(),
                            b as i32,
                            ds41::N_ROUTED_EXPERTS as i32,
                            n_loaded,
                            ds41::NUM_EXPERTS_PER_TOK as i32,
                            ds41::ROUTED_SCALING_FACTOR,
                            s,
                        )
                    },
                    "moe_gate_topk_and_group",
                )?;
            } else {
                check_cuda(
                    unsafe {
                        ffi::ds_moe_gate_topk(
                            self.scratch.gate_logits.as_ptr(),
                            layer.gate_bias.as_ptr(),
                            self.scratch.moe_weights.as_ptr().cast_mut(),
                            self.scratch.moe_indices.as_ptr().cast_mut(),
                            b as i32,
                            ds41::N_ROUTED_EXPERTS as i32,
                            ds41::NUM_EXPERTS_PER_TOK as i32,
                            ds41::ROUTED_SCALING_FACTOR,
                            s,
                        )
                    },
                    "moe_gate_topk",
                )?;
            }
        }
        check_cuda(
            unsafe {
                ffi::ds_moe_grouped_mxfp4_forward(
                    if (2..=16).contains(&b) { std::ptr::null() } else { self.scratch.h_norm.as_ptr() },
                    layer.expert_ptr_table.as_ptr(),
                    if (2..=16).contains(&b) { std::ptr::null() } else { self.scratch.moe_indices.as_ptr() },
                    self.scratch.moe_weights.as_ptr(),
                    self.scratch.moe_act.as_ptr().cast_mut(),
                    if b <= 16 { std::ptr::null_mut() } else { self.scratch.sub_out_f32.as_ptr().cast_mut() },
                    self.scratch.moe_w2_partial_f32.as_ptr().cast_mut(),
                    self.scratch.moe_group_ws.as_ptr().cast_mut(),
                    std::ptr::null_mut(),
                    b as i32,
                    ds41::NUM_EXPERTS_PER_TOK as i32,
                    n_loaded,
                    d,
                    ds41::MOE_INTERMEDIATE_SIZE as i32,
                    ds41::SWIGLU_LIMIT,
                    s,
                )
            },
            "moe_grouped_mxfp4_forward",
        )?;
        self.ev_join_ffn.wait_on(stream)?;
        Ok(())
    }

    /// Record the post-MoE portion of layer `lid` (cross-layer fused `hc_post` + `next_attn_norm` / `final_norm`!).
    fn record_layer_post_moe(&self, lid: usize, b: usize, real_kv: bool, stream: &CudaStream) -> Result<()> {
        self.record_layer_post_moe_opts(lid, b, real_kv, false, stream)
    }

    fn record_layer_post_moe_opts(
        &self,
        lid: usize,
        b: usize,
        real_kv: bool,
        fuse_dspark_reject_b6: bool,
        stream: &CudaStream,
    ) -> Result<()> {
        let d = ds41::HIDDEN_SIZE as i32;
        let hc = ds41::HC_MULT as i32;
        let s = stream.raw();
        let h_a = self.scratch.h_hc.as_ptr().cast_mut();
        let h_b = self.scratch.h_hc_alt.as_ptr().cast_mut();
        let pm_a = self.scratch.pre_mix.as_ptr().cast_mut();

        let is_last = lid + 1 == self.layers.len();
        let fuse_next_attn = !is_last && !(real_kv && self.layers[lid + 1].engram.is_some());
        let (f32_ptr, add_mode, topk_p) = if b <= 16 {
            (
                self.scratch.moe_w2_partial_f32.as_ptr().cast_mut(),
                2,
                ds41::NUM_EXPERTS_PER_TOK as i32,
            )
        } else {
            (self.scratch.sub_out_f32.as_ptr().cast_mut(), 1, 0)
        };

        if is_last || fuse_next_attn {
            let norm_w = if is_last {
                self.final_norm.as_ptr()
            } else {
                self.layers[lid + 1].attn_norm.as_ptr()
            };
            let out_extra = if fuse_next_attn && b >= 2 { 2 } else { 0 };
            check_cuda(
                unsafe {
                    ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                        self.scratch.sub_out.as_ptr(),
                        f32_ptr,
                        h_b,
                        self.scratch.post_mix.as_ptr(),
                        self.scratch.comb_mix.as_ptr(),
                        h_a,
                        pm_a,
                        norm_w,
                        self.scratch.h_norm.as_ptr().cast_mut(),
                        b as i32,
                        add_mode,
                        topk_p,
                        out_extra,
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "hc_post_ffn_pre_next_norm",
            )?;
        } else {
            check_cuda(
                unsafe {
                    if b <= 16 {
                        ffi::ds_hc_post_add_moe_partials_batch_bf16(
                            self.scratch.sub_out.as_ptr(),
                            self.scratch.moe_w2_partial_f32.as_ptr(),
                            h_b,
                            self.scratch.post_mix.as_ptr(),
                            self.scratch.comb_mix.as_ptr(),
                            h_a,
                            b as i32,
                            ds41::NUM_EXPERTS_PER_TOK as i32,
                            d,
                            hc,
                            s,
                        )
                    } else {
                        ffi::ds_hc_post_add_f32_bf16(
                            self.scratch.sub_out.as_ptr(),
                            self.scratch.sub_out_f32.as_ptr().cast_mut(),
                            h_b,
                            self.scratch.post_mix.as_ptr(),
                            self.scratch.comb_mix.as_ptr(),
                            h_a,
                            b as i32,
                            d,
                            hc,
                            s,
                        )
                    }
                },
                "hc_post_ffn_add_f32",
            )?;
        }

        if is_last {
            // Overlap DSpark-5 KV seeding on aux_stream completely behind Layer 39 lm_head (~207us)!
            // Gated to b in {1, 2, 3, 4, 6, 12, 15, 16} (B=1..4 decode + B=1..4 DSpark verify) so
            // B=1..4 transitions NEVER lose DSpark sync (`not_synced=0`)!
            let overlap_dspark_seed =
                real_kv && self.dspark.is_some() && matches!(b, 1 | 2 | 3 | 4 | 6 | 12 | 15 | 16);
            if overlap_dspark_seed {
                let dsp = self.dspark.as_ref().unwrap();
                let aux = self.aux_stream.raw();
                self.ev_fork_shared.record(stream)?;
                self.ev_fork_shared.wait_on(&self.aux_stream)?;
                check_cuda(
                    unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16_aux(
                            dsp.main_hidden.as_ptr(),
                            dsp.main_proj.weight.as_ptr(),
                            dsp.main_proj.scale_swizzled.as_ptr(),
                            dsp.main_x_raw.as_ptr().cast_mut(),
                            b as i32,
                            dsp.main_proj.n as i32,
                            dsp.main_proj.k as i32,
                            aux,
                        )
                    },
                    "dspark_main_proj_aux",
                )?;
                check_cuda(
                    unsafe {
                        ffi::ds_rmsnorm_bf16(
                            dsp.main_x_raw.as_ptr(),
                            dsp.main_norm.as_ptr(),
                            dsp.main_x.as_ptr().cast_mut(),
                            b as i32,
                            d,
                            ds41::RMS_NORM_EPS,
                            aux,
                        )
                    },
                    "dspark_main_norm_aux",
                )?;
                for (m_lid, dlayer) in dsp.layers.iter().enumerate() {
                    let win_off = m_lid * self.scratch.max_batch * WINDOW_RING_CAP * ds41::HEAD_DIM;
                    check_cuda(
                        unsafe {
                            if m_lid == 0 {
                                ffi::ds_cublaslt_mxfp8_gemm_bf16_aux(
                                    dsp.main_x.as_ptr(),
                                    dlayer.wkv.weight.as_ptr(),
                                    dlayer.wkv.scale_swizzled.as_ptr(),
                                    dsp.main_kv_raw.as_ptr().cast_mut(),
                                    b as i32,
                                    dlayer.wkv.n as i32,
                                    dlayer.wkv.k as i32,
                                    aux,
                                )
                            } else {
                                ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                                    dlayer.wkv.weight.as_ptr(),
                                    dlayer.wkv.scale_swizzled.as_ptr(),
                                    dsp.main_kv_raw.as_ptr().cast_mut(),
                                    b as i32,
                                    dlayer.wkv.n as i32,
                                    dlayer.wkv.k as i32,
                                    aux,
                                )
                            }
                        },
                        "dspark_seed_wkv_aux",
                    )?;
                    check_cuda(
                        unsafe {
                            ffi::ds_kv_norm_rope_scatter_strided_bf16(
                                dsp.main_kv_raw.as_ptr(),
                                ds41::HEAD_DIM as i32,
                                dlayer.kv_norm.as_ptr(),
                                self.rope_cos_sin_sw.as_ptr(),
                                self.scratch.d_pos_ids.as_ptr(),
                                self.scratch.d_seq_slots.as_ptr(),
                                dsp.window_kv.as_ptr().cast_mut().add(win_off),
                                WINDOW_RING_CAP as i32,
                                b as i32,
                                ds41::HEAD_DIM as i32,
                                ds41::QK_ROPE_HEAD_DIM as i32,
                                ds41::RMS_NORM_EPS,
                                aux,
                            )
                        },
                        "dspark_seed_kv_scatter_aux",
                    )?;
                }
                self.ev_join_ffn.record(&self.aux_stream)?;
            }
            if let Some(ref head) = self.head_weight {
                check_cuda(
                    unsafe {
                        ffi::ds_cublaslt_bf16_gemm_f32(
                            self.scratch.h_norm.as_ptr(),
                            head.as_ptr(),
                            self.scratch.logits.as_ptr().cast_mut(),
                            b as i32,
                            ds41::VOCAB_SIZE as i32,
                            d,
                            s,
                        )
                    },
                    "lm_head",
                )?;
                if fuse_dspark_reject_b6 {
                    if let Some(ref dsp) = self.dspark {
                        check_cuda(
                            unsafe {
                                ffi::ds_dspark_reject_sample_b6_reuse_f32(
                                    self.scratch.logits.as_ptr(),
                                    dsp.draft_logits.as_ptr(),
                                    dsp.d_out_ids.as_ptr().add(1),
                                    dsp.d_reject_params.as_ptr(),
                                    dsp.d_reject_tokens.as_ptr().cast_mut(),
                                    dsp.d_reject_count.as_ptr().cast_mut(),
                                    ds41::VOCAB_SIZE as i32,
                                    s,
                                )
                            },
                            "ds_dspark_reject_sample_b6_reuse_fused",
                        )?;
                    }
                } else {
                    check_cuda(
                        unsafe {
                            ffi::ds_argmax_f32(
                                self.scratch.logits.as_ptr(),
                                self.scratch.out_ids.as_ptr().cast_mut(),
                                b as i32,
                                ds41::VOCAB_SIZE as i32,
                                s,
                            )
                        },
                        "argmax",
                    )?;
                }
            }
            if overlap_dspark_seed {
                self.ev_join_ffn.wait_on(stream)?;
            }
        }
        Ok(())
    }

    /// Record the last layer (Layer 39) for intermediate prefill chunks (`!is_final`):
    /// writes ONLY the persistent state needed by later tokens / `DSpark` (`dsp.main_hidden[2]`
    /// and `window_kv[lid]`), skipping dead Layer-39 attention, shared expert, `MoE` (including
    /// Grace-C2C cold experts), `hc_post_ffn`, `final_norm`, `lm_head`, and `argmax`.
    /// 100% bit-identical for all subsequent tokens and final logits!
    fn record_last_layer_kv_only(
        &self,
        lid: usize,
        b: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let d = ds41::HIDDEN_SIZE as i32;
        let hc = ds41::HC_MULT as i32;
        let s = stream.raw();
        let layer = &self.layers[lid];
        let h_a = self.scratch.h_hc.as_ptr().cast_mut();
        let pm_a = self.scratch.pre_mix.as_ptr().cast_mut();

        if lid == 0 {
            check_cuda(
                unsafe {
                    ffi::ds_cuda_memcpy_d2d(
                        pm_a.cast(),
                        self.scratch.d_init_pre.as_ptr().cast(),
                        b * ds41::HC_MULT * 4,
                        s,
                    )
                },
                "init_pre_mix_d2d",
            )?;
            if let Some(ref embed) = self.embed_weight {
                check_cuda(
                    unsafe {
                        ffi::ds_embed_expand_hc_bf16(
                            self.scratch.d_token_ids.as_ptr(),
                            embed.as_ptr(),
                            h_a,
                            b as i32,
                            d,
                            hc,
                            s,
                        )
                    },
                    "embed_expand_hc",
                )?;
            }
        }

        if let Some(ref eng) = layer.engram {
            if self.engram_table_ptrs.is_some() {
                check_cuda(
                    unsafe {
                        ffi::ds_wait_uva_flag_u32(
                            self.scratch.d_engram_ready.as_ptr().add(eng.layer_hash_idx),
                            self.scratch.d_engram_expected.as_ptr(),
                            s,
                        )
                    },
                    "engram_wait_uva_flag",
                )?;
            }
            check_cuda(
                unsafe {
                    if b == 1 {
                        ffi::ds_fp8_block32_gemm_bf16(
                            self.scratch.engram_emb_uva[eng.layer_hash_idx].as_ptr(),
                            eng.wkv.weight.as_ptr(),
                            eng.wkv.scale.as_ptr(),
                            self.scratch.engram_kv_proj.as_ptr().cast_mut(),
                            b as i32,
                            eng.wkv.n as i32,
                            eng.wkv.k as i32,
                            s,
                        )
                    } else {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16(
                            self.scratch.engram_emb_uva[eng.layer_hash_idx].as_ptr(),
                            eng.wkv.weight.as_ptr(),
                            eng.wkv.scale_swizzled.as_ptr(),
                            self.scratch.engram_kv_proj.as_ptr().cast_mut(),
                            b as i32,
                            eng.wkv.n as i32,
                            eng.wkv.k as i32,
                            s,
                        )
                    }
                },
                "engram_wkv",
            )?;
            check_cuda(
                unsafe {
                    ffi::ds_engram_gate_bf16(
                        h_a,
                        self.scratch.engram_kv_proj.as_ptr(),
                        eng.q_weight.as_ptr(),
                        eng.k_weight.as_ptr(),
                        b as i32,
                        d,
                        hc,
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "engram_gate",
            )?;
        }

        if let Some(ref dsp) = self.dspark
            && (37..=39).contains(&lid) {
                check_cuda(
                    unsafe {
                        ffi::ds_extract_hc_mean_bf16(
                            h_a,
                            dsp.main_hidden.as_ptr().cast_mut(),
                            (lid - 37) as i32,
                            3,
                            b as i32,
                            d,
                            hc,
                            s,
                        )
                    },
                    "dspark_extract_hc_mean",
                )?;
            }

        let attn_norm_prefused = lid > 0 && layer.engram.is_none();
        if !attn_norm_prefused {
            check_cuda(
                unsafe {
                    if b >= 2 {
                        ffi::ds_hc_pre_rmsnorm_mxfp8_bf16(
                            h_a,
                            pm_a,
                            layer.attn_norm.as_ptr(),
                            self.scratch.h_norm.as_ptr().cast_mut(),
                            b as i32,
                            d,
                            hc,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    } else {
                        ffi::ds_hc_pre_rmsnorm_bf16(
                            h_a,
                            pm_a,
                            layer.attn_norm.as_ptr(),
                            self.scratch.h_norm.as_ptr().cast_mut(),
                            b as i32,
                            d,
                            hc,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    }
                },
                "hc_pre_attn_norm",
            )?;
        }

        let win_layer_off = lid * self.scratch.max_batch * WINDOW_RING_CAP * ds41::HEAD_DIM;
        let qr_kv_stride = (ds41::Q_LORA_RANK + ds41::HEAD_DIM) as i32;
        let rope_ptr = if layer.compress_ratio == 0 {
            self.rope_cos_sin_sw.as_ptr()
        } else {
            self.rope_cos_sin.as_ptr()
        };
        check_cuda(
            unsafe {
                if b == 1 {
                    ffi::ds_fp8_wqa_160t_bf16(
                        self.scratch.h_norm.as_ptr(),
                        layer.wq_a_kv.weight.as_ptr(),
                        layer.wq_a_kv.scale.as_ptr(),
                        self.scratch.qr.as_ptr().cast_mut(),
                        b as i32,
                        layer.wq_a_kv.n as i32,
                        layer.wq_a_kv.k as i32,
                        s,
                    )
                } else {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                        layer.wq_a_kv.weight.as_ptr(),
                        layer.wq_a_kv.scale_swizzled.as_ptr(),
                        self.scratch.qr.as_ptr().cast_mut(),
                        b as i32,
                        layer.wq_a_kv.n as i32,
                        layer.wq_a_kv.k as i32,
                        s,
                    )
                }
            },
            "wq_a_kv_last_prefill",
        )?;
        check_cuda(
            unsafe {
                ffi::ds_kv_norm_rope_scatter_strided_bf16(
                    self.scratch.qr.as_ptr().add(ds41::Q_LORA_RANK),
                    qr_kv_stride,
                    layer.kv_norm.as_ptr(),
                    rope_ptr,
                    self.scratch.d_pos_ids.as_ptr(),
                    self.scratch.d_seq_slots.as_ptr(),
                    self.scratch.window_kv.as_ptr().cast_mut().add(win_layer_off),
                    WINDOW_RING_CAP as i32,
                    b as i32,
                    ds41::HEAD_DIM as i32,
                    ds41::QK_ROPE_HEAD_DIM as i32,
                    ds41::RMS_NORM_EPS,
                    s,
                )
            },
            "kv_norm_rope_scatter_last_prefill",
        )?;
        Ok(())
    }

    /// Record a complete intermediate-prefill step (layers 0..N-2 full, layer N-1 KV-only;
    /// skips `final_norm` + LM head + argmax).
    fn record_real_prefill_step(&self, b: usize, stream: &CudaStream) -> Result<()> {
        let n_layers = self.layers.len();
        for lid in 0..n_layers {
            if lid + 1 == n_layers {
                if self.layers[lid].compressor.is_none() {
                    self.record_last_layer_kv_only(lid, b, stream)?;
                } else {
                    self.record_layer_pre_moe(lid, b, true, stream)?;
                }
            } else {
                self.record_layer_pre_moe(lid, b, true, stream)?;
                self.record_layer_post_moe(lid, b, true, stream)?;
            }
        }
        Ok(())
    }

    /// Commit any Phase-1 background H2D expert copies whose per-swap `CudaEvent` has completed.
    /// Uses 1-launch Compute-Engine `ds_patch_expert_tables` over ATS UVA: ZERO H2D Copy-Engine blocking,
    /// ZERO pageable-memory stalls, 100% race-free 2-bank ping-pong!
    fn commit_completed_hot_swaps(&mut self) -> Result<()> {
        if self.is_probe_mode || self.pending_swaps.is_empty() {
            return Ok(());
        }
        let n_layers = self.layers.len();
        let bank = self.commit_stage_bank;
        let mut mask_dirty = [false; ds41::NUM_HIDDEN_LAYERS];
        let mut committed = 0usize;

        while let Some(&(_, _, _, ev_idx)) = self.pending_swaps.front() {
            if committed >= 32 || !self.swap_events[ev_idx].is_complete()? {
                break;
            }
            let (lid, e_cold, hbm_slot, _) = self.pending_swaps.pop_front().unwrap();
            let layer = &mut self.layers[lid];
            let Some(hbm_slab) = layer.hbm_expert_slab.as_ref() else {
                continue;
            };
            let hbm_base_ro = unsafe { hbm_slab.as_ptr().add(hbm_slot * EXP_STRIDE) };
            let ptr_hbm = ffi::DsMxfp4ExpertPtrs {
                w1: unsafe { hbm_base_ro.add(EXP_W1_OFF) },
                w1_scale: unsafe { hbm_base_ro.add(EXP_W1_SC_OFF) },
                w2: unsafe { hbm_base_ro.add(EXP_W2_OFF) },
                w2_scale: unsafe { hbm_base_ro.add(EXP_W2_SC_OFF) },
                w3: unsafe { hbm_base_ro.add(EXP_W3_OFF) },
                w3_scale: unsafe { hbm_base_ro.add(EXP_W3_SC_OFF) },
                is_hbm: 1,
            };
            unsafe {
                self.commit_ptr_stage[bank].as_mut_ptr().add(committed).write(
                    ffi::DsExpertPtrPatch {
                        dst: layer.expert_ptr_table.as_mut_ptr().add(e_cold),
                        val: ptr_hbm,
                    },
                );
            }
            layer.hbm_ids[hbm_slot] = e_cold;
            layer.hbm_slot_of[e_cold] = hbm_slot as i16;
            layer.hbm_mask_host[e_cold >> 6] |= 1u64 << (e_cold & 63);
            if lid < mask_dirty.len() {
                mask_dirty[lid] = true;
            }
            committed += 1;
        }

        if committed > 0 {
            let mut n_mask = 0usize;
            let mask_stage_ptr = self.commit_mask_stage[bank].as_mut_ptr();
            for lid in 0..n_layers.min(mask_dirty.len()) {
                if mask_dirty[lid] {
                    let layer = &self.layers[lid];
                    unsafe {
                        mask_stage_ptr.add(n_mask).write(ffi::DsMaskPatch {
                            dst: layer.expert_hbm_mask.as_ptr().cast_mut(),
                            bits: layer.hbm_mask_host,
                        });
                    }
                    n_mask += 1;
                }
            }
            check_cuda(
                unsafe {
                    ffi::ds_patch_expert_tables(
                        self.commit_ptr_stage[bank].as_ptr(),
                        committed as i32,
                        self.commit_mask_stage[bank].as_ptr(),
                        n_mask as i32,
                        self.stream.raw(),
                    )
                },
                "async_swap_commit_patch",
            )?;
            self.commit_stage_bank ^= 1;
        }
        Ok(())
    }

    /// Zero-stall 2-phase async DMA hot-swap promotion (hardware Copy Engine, ZERO D2H, ZERO CPU memcpy,
    /// ZERO CUDA Graph recapture, ZERO H2D Copy-Engine head-of-line blocking, 100% bit-exact!).
    /// Phase 2 finalizes any remaining completed background H2D copies via per-swap `CudaEvent`.
    /// Phase 1 patches evicted victims on the Compute Engine FIRST (~1.5us), then queues `max_swaps`
    /// async H2D DMA copies on `swap_stream` so `draft_graph` starts IMMEDIATELY with 0us CE stall!
    fn step_async_hot_swap(&mut self, max_swaps: usize, min_hits: u16) -> Result<()> {
        if self.is_probe_mode || self.in_warmup {
            return Ok(());
        }
        self.swap_step_clock = self.swap_step_clock.wrapping_add(1);
        let now_step = self.swap_step_clock;
        // Per J-M-Recipes gracetier Card A5 & v26 Card AR6: ~500-step EWMA memory + 3.0x hysteresis
        // eliminates swap-barrier ping-pong thrashing on mixed multi-stream traffic.
        const STALE_AGE: u32 = 512;
        const SWAP_HYSTERESIS_NUM: u16 = 3;
        self.commit_completed_hot_swaps()?;
        let n_layers = self.layers.len();
        let mut mask_dirty = [false; ds41::NUM_HIDDEN_LAYERS];

        // Update per-expert true activity counts from GPU 384-bit used_mask (1,920B total, ~2us on Grace!)
        {
            let used_masks = self.scratch.d_layer_used_mask.as_mut_slice();
            for lid in 0..n_layers {
                let layer = &mut self.layers[lid];
                let mut need_decay = false;
                for w in 0..6 {
                    let mut bits = used_masks[lid * 6 + w];
                    used_masks[lid * 6 + w] = 0;
                    while bits != 0 {
                        let b_idx = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let e = w * 64 + b_idx;
                        if e < layer.expert_activity.len() {
                            let v = layer.expert_activity[e].saturating_add(1);
                            layer.expert_activity[e] = v;
                            layer.expert_last_seen[e] = now_step;
                            if lid < self.cumulative_expert_hits.len()
                                && e < self.cumulative_expert_hits[lid].len()
                            {
                                self.cumulative_expert_hits[lid][e] =
                                    self.cumulative_expert_hits[lid][e].saturating_add(1);
                            }
                            if v >= 256 {
                                need_decay = true;
                            }
                        }
                    }
                }
                if need_decay {
                    for a in &mut layer.expert_activity {
                        *a >>= 1;
                    }
                    for m in &mut layer.uva_miss_hits {
                        *m >>= 1;
                    }
                }
            }
        }

        if now_step.is_multiple_of(2048) && !self.cumulative_expert_hits.is_empty() {
            save_hot_expert_cache(&self.cumulative_expert_hits);
        }
        let max_sw = max_swaps.min(32usize.saturating_sub(self.pending_swaps.len()));
        let allow_new_swaps = self.pending_swaps.is_empty() && max_sw > 0;
        let misses = self.scratch.d_layer_uva_miss.as_mut_slice();
        let mut started = 0usize;
        let mut dma_jobs: [(*mut u8, *const u8, usize, usize, usize); 32] =
            [(std::ptr::null_mut(), std::ptr::null(), 0, 0, 0); 32];
        let start_lid = if n_layers > 0 { self.swap_layer_cursor % n_layers } else { 0 };
        for off in 0..n_layers {
            let lid = (start_lid + off) % n_layers;
            for slot_m in 0..8 {
                let e_i32 = misses[lid * 8 + slot_m];
                misses[lid * 8 + slot_m] = -1;
                if e_i32 < 0 {
                    continue;
                }
                let e_cold = e_i32 as usize;
                let layer = &mut self.layers[lid];
                if e_cold >= layer.uva_miss_hits.len() {
                    continue;
                }
                layer.uva_miss_hits[e_cold] = layer.uva_miss_hits[e_cold].saturating_add(1);
                if !allow_new_swaps || started >= max_sw || layer.uva_miss_hits[e_cold] < min_hits {
                    continue;
                }
                if layer.hbm_slot_of[e_cold] >= 0 || layer.uva_backing_slot[e_cold] < 0 {
                    continue;
                }
                if self.pending_swaps.iter().any(|&(pl, pe, _, _)| pl == lid && pe == e_cold) {
                    continue;
                }
                let hbm_len = layer.hbm_ids.len();
                let floor = layer.swap_floor_slot;
                if floor >= hbm_len {
                    continue;
                }

                // True LFU victim selection across all 96 swappable slots: never evict a hot coding expert!
                let span = hbm_len - floor;
                let cold_act = layer.expert_activity[e_cold].max(layer.uva_miss_hits[e_cold]);
                let mut best_slot = 0usize;
                let mut best_act = u16::MAX;
                let mut found = false;
                let mut scan_slot = layer.evict_cursor.clamp(floor, hbm_len - 1);
                let can_lazy_back =
                    layer.uva_next_spare_slot < layer.uva_total_slots && self.store.is_some();
                for _ in 0..span {
                    let cand_e = layer.hbm_ids[scan_slot];
                    let in_flight = self
                        .pending_swaps
                        .iter()
                        .any(|&(pl, _, ps, _)| pl == lid && ps == scan_slot)
                        || dma_jobs[..started]
                            .iter()
                            .any(|&(_, _, jl, _, js)| jl == lid && js == scan_slot);
                    if !in_flight && (layer.uva_backing_slot[cand_e] >= 0 || can_lazy_back) {
                        let age = now_step.wrapping_sub(layer.expert_last_seen[cand_e]);
                        let act = if age > STALE_AGE { 0 } else { layer.expert_activity[cand_e] };
                        if act < best_act {
                            best_act = act;
                            best_slot = scan_slot;
                            found = true;
                            if act == 0 {
                                break;
                            }
                        }
                    }
                    scan_slot = if scan_slot > floor { scan_slot - 1 } else { hbm_len - 1 };
                }
                if !found || (best_act > 0 && cold_act < best_act.saturating_mul(SWAP_HYSTERESIS_NUM)) {
                    continue;
                }
                let hbm_slot = best_slot;
                let e_evict = layer.hbm_ids[hbm_slot];
                layer.evict_cursor = if hbm_slot > floor { hbm_slot - 1 } else { hbm_len - 1 };

                // Lazy on-demand shadow packing: if `e_evict` has no UVA backing yet, pack it from
                // the immutable mmap store into the next spare UVA slot (~0.1 ms, zero boot cost!).
                if layer.uva_backing_slot[e_evict] < 0 {
                    let Some(ref store) = self.store else {
                        continue;
                    };
                    if layer.uva_next_spare_slot >= layer.uva_total_slots {
                        continue;
                    }
                    let spare_slot = layer.uva_next_spare_slot;
                    let Some(ref mut uva_slab_mut) = layer.uva_expert_slab else {
                        continue;
                    };
                    let dst_sl = &mut uva_slab_mut.as_mut_slice()
                        [spare_slot * EXP_STRIDE..(spare_slot + 1) * EXP_STRIDE];
                    let ep = format!("layers.{lid}.ffn.experts.{e_evict}");
                    if pack_expert_into_slot(store, &ep, dst_sl).is_err() {
                        continue;
                    }
                    layer.uva_backing_slot[e_evict] = spare_slot as i16;
                    layer.uva_next_spare_slot += 1;
                }

                let (Some(hbm_slab), Some(uva_slab)) =
                    (&mut layer.hbm_expert_slab, &layer.uva_expert_slab)
                else {
                    continue;
                };
                let evict_uva_slot = layer.uva_backing_slot[e_evict] as usize;
                let cold_uva_slot = layer.uva_backing_slot[e_cold] as usize;

                let evict_uva_base = unsafe { uva_slab.as_ptr().add(evict_uva_slot * EXP_STRIDE) };
                let ptr_uva = ffi::DsMxfp4ExpertPtrs {
                    w1: unsafe { evict_uva_base.add(EXP_W1_OFF) },
                    w1_scale: unsafe { evict_uva_base.add(EXP_W1_SC_OFF) },
                    w2: unsafe { evict_uva_base.add(EXP_W2_OFF) },
                    w2_scale: unsafe { evict_uva_base.add(EXP_W2_SC_OFF) },
                    w3: unsafe { evict_uva_base.add(EXP_W3_OFF) },
                    w3_scale: unsafe { evict_uva_base.add(EXP_W3_SC_OFF) },
                    is_hbm: 0,
                };
                unsafe {
                    self.evict_ptr_stage.as_mut_ptr().add(started).write(
                        ffi::DsExpertPtrPatch {
                            dst: layer.expert_ptr_table.as_mut_ptr().add(e_evict),
                            val: ptr_uva,
                        },
                    );
                }
                layer.hbm_slot_of[e_evict] = -1;
                layer.hbm_mask_host[e_evict >> 6] &= !(1u64 << (e_evict & 63));
                if lid < mask_dirty.len() {
                    mask_dirty[lid] = true;
                }

                let dst_hbm_ptr = unsafe { hbm_slab.as_mut_ptr().add(hbm_slot * EXP_STRIDE) };
                let src_uva_ptr = unsafe { uva_slab.as_ptr().add(cold_uva_slot * EXP_STRIDE) };
                layer.uva_miss_hits[e_cold] = 0;
                dma_jobs[started] = (dst_hbm_ptr, src_uva_ptr, lid, e_cold, hbm_slot);
                started += 1;
            }
        }
        if started > 0 {
            if n_layers > 0 {
                self.swap_layer_cursor = (start_lid + 7) % n_layers;
            }
            let mut n_mask = 0usize;
            let mask_stage_ptr = self.evict_mask_stage.as_mut_ptr();
            for lid in 0..n_layers.min(mask_dirty.len()) {
                if mask_dirty[lid] {
                    let layer = &self.layers[lid];
                    unsafe {
                        mask_stage_ptr.add(n_mask).write(ffi::DsMaskPatch {
                            dst: layer.expert_hbm_mask.as_ptr().cast_mut(),
                            bits: layer.hbm_mask_host,
                        });
                    }
                    n_mask += 1;
                }
            }
            // 1. Patch evicted pointers & masks on Compute Engine FIRST (~1.5us, ZERO Copy-Engine traffic!)
            check_cuda(
                unsafe {
                    ffi::ds_patch_expert_tables(
                        self.evict_ptr_stage.as_ptr(),
                        started as i32,
                        self.evict_mask_stage.as_ptr(),
                        n_mask as i32,
                        self.stream.raw(),
                    )
                },
                "async_swap_evict_patch",
            )?;
            // 2. Now launch all 18.8MB H2D copies on swap_stream completely decoupled from self.stream!
            for &(dst_hbm_ptr, src_uva_ptr, lid, e_cold, hbm_slot) in &dma_jobs[..started] {
                check_cuda(
                    unsafe {
                        ffi::ds_cuda_memcpy_h2d(
                            dst_hbm_ptr.cast(),
                            src_uva_ptr.cast(),
                            EXP_STRIDE,
                            self.swap_stream.raw(),
                        )
                    },
                    "async_swap_dma_h2d",
                )?;
                let ev_idx = self.swap_ev_cursor % self.swap_events.len();
                self.swap_ev_cursor = self.swap_ev_cursor.wrapping_add(1);
                self.swap_events[ev_idx].record(&self.swap_stream)?;
                self.pending_swaps.push_back((lid, e_cold, hbm_slot, ev_idx));
            }
        }
        Ok(())
    }

    /// Execute one real SM103 forward pass using ONE whole-step CUDA Graph (benchmark path).
    pub fn forward_step(&mut self, token_ids: &[u32], pos_ids: &[i32]) -> Result<Vec<u32>> {
        let max_pos_len = if self.is_probe_mode {
            GB300_ACTUAL_MAX_CONTEXT_TOKENS
        } else {
            self.scratch.max_seq_len
        };
        validate_forward_step_inputs(token_ids, pos_ids, self.scratch.max_batch, max_pos_len)?;
        let b = token_ids.len();
        let mut next_tokens = vec![0u32; b];

        // Write validated ATS-coherent UVA inputs BEFORE any cold-graph warm-up/capture
        // so RoPE/KV indexing never reads uninitialized pinned host memory.
        self.scratch.d_token_ids.as_mut_slice()[..b].copy_from_slice(token_ids);
        self.scratch.d_pos_ids.as_mut_slice()[..b].copy_from_slice(pos_ids);

        if !self.graphs.contains_key(&b) {
            let n_layers = self.layers.len();
            for lid in 0..n_layers {
                self.record_layer_pre_moe(lid, b, false, &self.stream)?;
                self.record_layer_post_moe(lid, b, false, &self.stream)?;
            }
            self.stream.sync()?;
            let graph = CudaGraphExec::capture(&self.stream, |st| {
                for lid in 0..n_layers {
                    self.record_layer_pre_moe(lid, b, false, st)?;
                    self.record_layer_post_moe(lid, b, false, st)?;
                }
                Ok(())
            })?;
            self.graphs.insert(b, graph);
            self.scratch.d_layer_uva_miss.as_mut_slice().fill(-1);
        }

        {
            self.graphs[&b].launch(&self.stream)?;
            self.stream.sync()?;

            if self.head_weight.is_some() {
                next_tokens.copy_from_slice(&self.scratch.out_ids.as_slice()[..b]);
                self.validate_output_tokens("forward_step", &next_tokens)?;
            }
            if !self.pending_swaps.is_empty() || b <= 16 {
                self.step_async_hot_swap(if b <= 16 { 10 } else { 0 }, 2)?;
            }
        }

        self.step_arena.reset();
        Ok(next_tokens)
    }

    /// Execute ONE 100%-exact DeepSeek-V4.1-Flash-1017 inference step with:
    /// - Grace-CPU Engram n-gram lookup at layers 1 & 14 (189.1 GiB mmap, 0 HBM!)
    /// - Exact dual `RoPE` (10k SW for L0..1, 160k `YaRN` for L2..39)
    /// - Per-sequence sliding-window KV (`128`), 4-source Compressor, 8-source Lightning Indexer & dual-KV MLA
    /// - Whole-step CUDA Graph capture & replay per batch size!
    #[expect(clippy::too_many_arguments)]
    pub fn forward_real_step(
        &mut self,
        token_ids: &[u32],
        pos_ids: &[i32],
        seq_slots: &[i32],
        engram_histories: &[[i64; 3]],
        temperatures: &[f32],
        top_ps: &[f32],
        rng_state: &mut u64,
    ) -> Result<Vec<u32>> {
        let mut per_row = vec![0u64; token_ids.len()];
        for r in &mut per_row {
            *r = init_rng_state(None, rng_state);
        }
        self.forward_real_step_per_seq_rng(
            token_ids,
            pos_ids,
            seq_slots,
            engram_histories,
            temperatures,
            top_ps,
            &mut per_row,
        )
    }

    /// Per-sequence-RNG variant of [`Self::forward_real_step`] so concurrent requests with
    /// explicit `seed` values draw independent, deterministic RNG streams regardless of batching.
    #[expect(clippy::too_many_arguments)]
    pub fn forward_real_step_per_seq_rng(
        &mut self,
        token_ids: &[u32],
        pos_ids: &[i32],
        seq_slots: &[i32],
        engram_histories: &[[i64; 3]],
        temperatures: &[f32],
        top_ps: &[f32],
        rng_states: &mut [u64],
    ) -> Result<Vec<u32>> {
        ensure!(
            rng_states.len() == token_ids.len(),
            "rng_states len {} != token_ids len {}",
            rng_states.len(),
            token_ids.len()
        );
        validate_forward_real_step_inputs(
            token_ids,
            pos_ids,
            seq_slots,
            engram_histories,
            temperatures,
            top_ps,
            self.scratch.max_batch,
            self.scratch.max_seq_len,
        )?;
        let b = token_ids.len();
        self.flush_async_prefill()?;
        let _flight = FlightGuard::enter(self.metrics.as_ref(), FlightPhase::DecodeBatched, b);
        _flight.set_subop(FlightSubop::GpuExec);

        // 1. Write ATS-coherent UVA inputs & epoch BEFORE graph launch/capture!
        self.engram_epoch = self.engram_epoch.wrapping_add(1);
        if self.engram_epoch == 0 {
            self.engram_epoch = 1;
        }
        let epoch = self.engram_epoch;
        self.scratch.d_token_ids.as_mut_slice()[..b].copy_from_slice(token_ids);
        self.scratch.d_pos_ids.as_mut_slice()[..b].copy_from_slice(pos_ids);
        self.scratch.d_seq_slots.as_mut_slice()[..b].copy_from_slice(seq_slots);
        unsafe {
            uva_store_release(self.scratch.d_engram_expected.as_mut_ptr(), epoch);
        }

        let gather_engram = |eng_idx: usize,
                             ptrs: [(usize, usize, usize, usize); 2],
                             hasher: &EngramHasher,
                             engram_emb_uva: &mut [UvaPinnedBuf<u16>; 2]|
         -> Result<()> {
            let (w_addr, w_len, s_addr, s_len) = ptrs[eng_idx];
            // SAFETY: `self.store` owns the underlying immutable mmaps for the full lifetime of `self`.
            let (w_bytes, s_bytes) = unsafe {
                (
                    std::slice::from_raw_parts(w_addr as *const u8, w_len),
                    std::slice::from_raw_parts(s_addr as *const u8, s_len),
                )
            };
            let out_u16 = &mut engram_emb_uva[eng_idx].as_mut_slice()
                [..b * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM];
            let out_bf16: &mut [bf16] = unsafe {
                std::slice::from_raw_parts_mut(out_u16.as_mut_ptr().cast::<bf16>(), out_u16.len())
            };
            hasher.hash_and_gather_dequant_bf16(
                eng_idx,
                token_ids,
                engram_histories,
                w_bytes,
                s_bytes,
                out_bf16,
            )
        };

        // 2. Lazily capture whole-step real-KV CUDA Graph per batch size, OR launch warm graph FIRST
        //    and overlap Grace-CPU Engram gathers (L1 ~90us, L14 ~90us) completely behind GPU L0..L13!
        if self.real_graphs.contains_key(&b) {
            // Commit any hot-swaps that already completed (e.g., all 14 swaps copied during 770us draft_graph!)
            // BEFORE launching the verify graph -> 1-step commit latency & 0 dead HBM slots!
            if !self.pending_swaps.is_empty() {
                self.commit_completed_hot_swaps()?;
            }
            self.real_graphs[&b].launch(&self.stream)?;
            // Flush graph pushbuffer doorbell immediately so GPU starts Layer 0 before CPU gathers Engram!
            let _ = self.stream.is_idle();
            _flight.set_subop(FlightSubop::EngramGather);
            if let (Some(ptrs), Some(hasher)) = (self.engram_table_ptrs, self.engram_hasher.as_deref()) {
                let rp = self.scratch.d_engram_ready.as_mut_ptr();
                let mut guard = EngramFlagGuard {
                    ready_ptr: rp,
                    epoch,
                    done0: false,
                    done1: false,
                };
                gather_engram(0, ptrs, hasher, &mut self.scratch.engram_emb_uva)?;
                unsafe {
                    uva_store_release(rp, epoch);
                }
                guard.done0 = true;
                gather_engram(1, ptrs, hasher, &mut self.scratch.engram_emb_uva)?;
                unsafe {
                    uva_store_release(rp.add(1), epoch);
                }
                guard.done1 = true;
            }
            _flight.set_subop(FlightSubop::StreamSync);
            self.stream.sync()?;
        } else {
            if let (Some(ptrs), Some(hasher)) = (self.engram_table_ptrs, self.engram_hasher.as_deref()) {
                gather_engram(0, ptrs, hasher, &mut self.scratch.engram_emb_uva)?;
                gather_engram(1, ptrs, hasher, &mut self.scratch.engram_emb_uva)?;
            }
            unsafe {
                let rp = self.scratch.d_engram_ready.as_mut_ptr();
                uva_store_release(rp, epoch);
                uva_store_release(rp.add(1), epoch);
            }
            let n_layers = self.layers.len();
            for lid in 0..n_layers {
                self.record_layer_pre_moe(lid, b, true, &self.stream)?;
                self.record_layer_post_moe(lid, b, true, &self.stream)?;
            }
            self.stream.sync()?;
            let graph = CudaGraphExec::capture(&self.stream, |st| {
                for lid in 0..n_layers {
                    self.record_layer_pre_moe(lid, b, true, st)?;
                    self.record_layer_post_moe(lid, b, true, st)?;
                }
                Ok(())
            })?;
            self.real_graphs.insert(b, graph);
        }
        if !self.pending_swaps.is_empty() || b <= 16 {
            _flight.set_subop(FlightSubop::HotSwap);
            // 12 swaps * 18.8MB = 225MB / 275GB/s = 0.82ms -> finishes 100% inside 0.82ms draft_graph
            // with ZERO Copy-Engine spillover into verify_graph!
            let max_sw = if b == 6 {
                12
            } else if b <= 8 {
                4
            } else if b <= 16 {
                20
            } else {
                0
            };
            let min_h = if b <= 6 { 1 } else { 2 };
            self.step_async_hot_swap(max_sw, min_h)?;
        }

        let mut next_tokens = vec![0u32; b];
        if self.head_weight.is_some() {
            if temperatures.iter().all(|&t| t <= 1e-4) {
                next_tokens.copy_from_slice(&self.scratch.out_ids.as_slice()[..b]);
                self.validate_output_tokens("forward_real_step", &next_tokens)?;
            } else {
                self.sample_logits_on_gpu(b, temperatures, top_ps, rng_states, &mut next_tokens)?;
                self.validate_output_tokens("forward_real_step_sample", &next_tokens)?;
            }
        }
        self.step_arena.reset();
        Ok(next_tokens)
    }

    /// Execute ONE fused B=6 stochastic verify + on-GPU exact DSpark-5 rejection-sampling step in
    /// ONE CUDA Graph launch (`verify_prob_graph_b6`):
    /// - Skips dead `argmax` on Layer 39
    /// - Overlaps `ds_dspark_reject_sample_f32` on `stream` with `dspark_seed_wkv_aux` on `aux_stream`
    /// - Eliminates 1 full CPU-GPU `stream.sync()` + 9 ungraphed kernel launches per decode step!
    #[expect(clippy::too_many_arguments)]
    fn forward_real_verify_prob_b6(
        &mut self,
        token_ids: &[u32; 6],
        pos_ids: &[i32; 6],
        seq_slots: &[i32; 6],
        engram_histories: &[[i64; 3]; 6],
        temperature: f32,
        top_p: f32,
        rng_state: &mut u64,
    ) -> Result<(usize, [u32; 6])> {
        let b = 6usize;
        let dummy_temps = [0.0f32; 6];
        let dummy_top_ps = [1.0f32; 6];
        validate_forward_real_step_inputs(
            token_ids,
            pos_ids,
            seq_slots,
            engram_histories,
            &dummy_temps,
            &dummy_top_ps,
            self.scratch.max_batch,
            self.scratch.max_seq_len,
        )?;
        self.flush_async_prefill()?;
        let _flight = FlightGuard::enter(self.metrics.as_ref(), FlightPhase::DecodeDspark, b);
        _flight.set_subop(FlightSubop::GpuExec);

        // 1. Write ATS-coherent UVA inputs, epoch, AND rejection sampler params BEFORE graph launch!
        self.engram_epoch = self.engram_epoch.wrapping_add(1);
        if self.engram_epoch == 0 {
            self.engram_epoch = 1;
        }
        let epoch = self.engram_epoch;
        self.scratch.d_token_ids.as_mut_slice()[..b].copy_from_slice(token_ids);
        self.scratch.d_pos_ids.as_mut_slice()[..b].copy_from_slice(pos_ids);
        self.scratch.d_seq_slots.as_mut_slice()[..b].copy_from_slice(seq_slots);
        {
            let dsp = self.dspark.as_mut().context("dspark not loaded")?;
            let p = dsp.d_reject_params.as_mut_slice();
            p[0] = temperature;
            p[1] = top_p;
            for i in 0..5 {
                p[2 + i] = next_uniform_f32(rng_state);
            }
            p[7] = next_uniform_f32(rng_state);
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        unsafe {
            uva_store_release(self.scratch.d_engram_expected.as_mut_ptr(), epoch);
        }

        let gather_engram = |eng_idx: usize,
                             ptrs: [(usize, usize, usize, usize); 2],
                             hasher: &EngramHasher,
                             engram_emb_uva: &mut [UvaPinnedBuf<u16>; 2]|
         -> Result<()> {
            let (w_addr, w_len, s_addr, s_len) = ptrs[eng_idx];
            let (w_bytes, s_bytes) = unsafe {
                (
                    std::slice::from_raw_parts(w_addr as *const u8, w_len),
                    std::slice::from_raw_parts(s_addr as *const u8, s_len),
                )
            };
            let out_u16 = &mut engram_emb_uva[eng_idx].as_mut_slice()
                [..b * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM];
            let out_bf16: &mut [bf16] = unsafe {
                std::slice::from_raw_parts_mut(out_u16.as_mut_ptr().cast::<bf16>(), out_u16.len())
            };
            hasher.hash_and_gather_dequant_bf16(
                eng_idx,
                token_ids,
                engram_histories,
                w_bytes,
                s_bytes,
                out_bf16,
            )
        };

        let has_graph = self
            .dspark
            .as_ref()
            .is_some_and(|d| d.verify_prob_graph_b6.is_some());
        if has_graph {
            if !self.pending_swaps.is_empty() {
                self.commit_completed_hot_swaps()?;
            }
            self.dspark
                .as_ref()
                .unwrap()
                .verify_prob_graph_b6
                .as_ref()
                .unwrap()
                .launch(&self.stream)?;
            let _ = self.stream.is_idle();
            _flight.set_subop(FlightSubop::EngramGather);
            if let (Some(ptrs), Some(hasher)) = (self.engram_table_ptrs, self.engram_hasher.as_deref()) {
                let rp = self.scratch.d_engram_ready.as_mut_ptr();
                let mut guard = EngramFlagGuard {
                    ready_ptr: rp,
                    epoch,
                    done0: false,
                    done1: false,
                };
                gather_engram(0, ptrs, hasher, &mut self.scratch.engram_emb_uva)?;
                unsafe {
                    uva_store_release(rp, epoch);
                }
                guard.done0 = true;
                gather_engram(1, ptrs, hasher, &mut self.scratch.engram_emb_uva)?;
                unsafe {
                    uva_store_release(rp.add(1), epoch);
                }
                guard.done1 = true;
            }
            _flight.set_subop(FlightSubop::StreamSync);
            self.stream.sync()?;
        } else {
            if let (Some(ptrs), Some(hasher)) = (self.engram_table_ptrs, self.engram_hasher.as_deref()) {
                gather_engram(0, ptrs, hasher, &mut self.scratch.engram_emb_uva)?;
                gather_engram(1, ptrs, hasher, &mut self.scratch.engram_emb_uva)?;
            }
            unsafe {
                let rp = self.scratch.d_engram_ready.as_mut_ptr();
                uva_store_release(rp, epoch);
                uva_store_release(rp.add(1), epoch);
            }
            let n_layers = self.layers.len();
            for lid in 0..n_layers {
                self.record_layer_pre_moe(lid, b, true, &self.stream)?;
                self.record_layer_post_moe_opts(lid, b, true, true, &self.stream)?;
            }
            self.stream.sync()?;
            let graph = CudaGraphExec::capture(&self.stream, |st| {
                for lid in 0..n_layers {
                    self.record_layer_pre_moe(lid, b, true, st)?;
                    self.record_layer_post_moe_opts(lid, b, true, true, st)?;
                }
                Ok(())
            })?;
            self.dspark.as_mut().unwrap().verify_prob_graph_b6 = Some(graph);
        }

        // Kick async hot-swaps AFTER sync so DMA overlaps behind next step's draft_prob_graph!
        _flight.set_subop(FlightSubop::HotSwap);
        self.step_async_hot_swap(12, 1)?;

        let (cnt, toks) = {
            let dsp = self.dspark.as_ref().unwrap();
            let cnt = (dsp.d_reject_count.as_slice()[0] as usize).clamp(1, 6);
            let mut toks = [0u32; 6];
            toks.copy_from_slice(&dsp.d_reject_tokens.as_slice()[..6]);
            (cnt, toks)
        };
        self.validate_output_tokens("dspark_verify_prob_b6", &toks[..cnt])?;
        self.step_arena.reset();
        Ok((cnt, toks))
    }

    /// Execute ONE intermediate prompt-prefill chunk (`!is_final`):
    /// - Replays `real_prefill_graphs[&b]` (skips dead Layer-39 attention/MoE, `final_norm`,
    ///   `[b, 129280]` LM head, and `argmax` while populating exact KV/compressor/indexer/DSpark-hidden state)
    /// - Overlaps Grace-CPU Engram gathers (L1 & L14) behind GPU L0..L13
    /// - Commits completed hot-swaps promptly and throttles new hot-swap scans to every 4th chunk
    ///   (`max_sw = 12, min_h = 2`) to eliminate per-chunk NVLink-C2C DMA thrashing & host scans
    /// - Skips `out_ids` / `logits` readback and sampling completely!
    pub fn forward_real_prefill_step(
        &mut self,
        token_ids: &[u32],
        pos_ids: &[i32],
        seq_slots: &[i32],
        engram_histories: &[[i64; 3]],
    ) -> Result<()> {
        let b = token_ids.len();
        let dummy_temps = [0.0f32; MAX_RUNNER_TOKENS];
        let dummy_top_ps = [1.0f32; MAX_RUNNER_TOKENS];
        validate_forward_real_step_inputs(
            token_ids,
            pos_ids,
            seq_slots,
            engram_histories,
            &dummy_temps[..b.min(MAX_RUNNER_TOKENS)],
            &dummy_top_ps[..b.min(MAX_RUNNER_TOKENS)],
            self.scratch.max_batch,
            self.scratch.max_seq_len,
        )?;
        self.flush_async_prefill()?;
        let _flight = FlightGuard::enter(self.metrics.as_ref(), FlightPhase::PrefillSmall, b);
        _flight.set_subop(FlightSubop::GpuExec);

        self.engram_epoch = self.engram_epoch.wrapping_add(1);
        if self.engram_epoch == 0 {
            self.engram_epoch = 1;
        }
        let epoch = self.engram_epoch;
        self.scratch.d_token_ids.as_mut_slice()[..b].copy_from_slice(token_ids);
        self.scratch.d_pos_ids.as_mut_slice()[..b].copy_from_slice(pos_ids);
        self.scratch.d_seq_slots.as_mut_slice()[..b].copy_from_slice(seq_slots);
        unsafe {
            uva_store_release(self.scratch.d_engram_expected.as_mut_ptr(), epoch);
        }

        let gather_engram = |eng_idx: usize,
                             ptrs: [(usize, usize, usize, usize); 2],
                             hasher: &EngramHasher,
                             engram_emb_uva: &mut [UvaPinnedBuf<u16>; 2]|
         -> Result<()> {
            let (w_addr, w_len, s_addr, s_len) = ptrs[eng_idx];
            // SAFETY: `self.store` owns the underlying immutable mmaps for the full lifetime of `self`.
            let (w_bytes, s_bytes) = unsafe {
                (
                    std::slice::from_raw_parts(w_addr as *const u8, w_len),
                    std::slice::from_raw_parts(s_addr as *const u8, s_len),
                )
            };
            let out_u16 = &mut engram_emb_uva[eng_idx].as_mut_slice()
                [..b * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM];
            let out_bf16: &mut [bf16] = unsafe {
                std::slice::from_raw_parts_mut(out_u16.as_mut_ptr().cast::<bf16>(), out_u16.len())
            };
            hasher.hash_and_gather_dequant_bf16(
                eng_idx,
                token_ids,
                engram_histories,
                w_bytes,
                s_bytes,
                out_bf16,
            )
        };

        if self.real_prefill_graphs.contains_key(&b) {
            if !self.pending_swaps.is_empty() {
                self.commit_completed_hot_swaps()?;
            }
            self.real_prefill_graphs[&b].launch(&self.stream)?;
            let _ = self.stream.is_idle();
            if let (Some(ptrs), Some(hasher)) =
                (self.engram_table_ptrs, self.engram_hasher.as_deref())
            {
                let rp = self.scratch.d_engram_ready.as_mut_ptr();
                let mut guard = EngramFlagGuard {
                    ready_ptr: rp,
                    epoch,
                    done0: false,
                    done1: false,
                };
                gather_engram(0, ptrs, hasher, &mut self.scratch.engram_emb_uva)?;
                unsafe {
                    uva_store_release(rp, epoch);
                }
                guard.done0 = true;
                gather_engram(1, ptrs, hasher, &mut self.scratch.engram_emb_uva)?;
                unsafe {
                    uva_store_release(rp.add(1), epoch);
                }
                guard.done1 = true;
            }
            self.stream.sync()?;
        } else {
            if let (Some(ptrs), Some(hasher)) =
                (self.engram_table_ptrs, self.engram_hasher.as_deref())
            {
                gather_engram(0, ptrs, hasher, &mut self.scratch.engram_emb_uva)?;
                gather_engram(1, ptrs, hasher, &mut self.scratch.engram_emb_uva)?;
            }
            unsafe {
                let rp = self.scratch.d_engram_ready.as_mut_ptr();
                uva_store_release(rp, epoch);
                uva_store_release(rp.add(1), epoch);
            }
            self.record_real_prefill_step(b, &self.stream)?;
            self.stream.sync()?;
            let graph =
                CudaGraphExec::capture(&self.stream, |st| self.record_real_prefill_step(b, st))?;
            self.real_prefill_graphs.insert(b, graph);
        }

        if !self.is_probe_mode && !self.in_warmup {
            if !self.pending_swaps.is_empty() {
                self.commit_completed_hot_swaps()?;
            }
            self.prefill_swap_tick = self.prefill_swap_tick.wrapping_add(1);
            if b <= 16 && self.prefill_swap_tick.is_multiple_of(4) {
                self.step_async_hot_swap(12, 2)?;
            }
        }

        self.step_arena.reset();
        Ok(())
    }

    /// Record `DSpark` KV seeding (`main_proj + main_norm + 3x (wkv + kv_norm_rope_scatter)`).
    fn record_dspark_seed(&self, n_tokens: usize, stream: &CudaStream) -> Result<()> {
        let Some(ref dsp) = self.dspark else {
            return Ok(());
        };
        let s = stream.raw();
        let d = ds41::HIDDEN_SIZE as i32;
        check_cuda(
            unsafe {
                ffi::ds_cublaslt_mxfp8_gemm_bf16(
                    dsp.main_hidden.as_ptr(),
                    dsp.main_proj.weight.as_ptr(),
                    dsp.main_proj.scale_swizzled.as_ptr(),
                    dsp.main_x_raw.as_ptr().cast_mut(),
                    n_tokens as i32,
                    dsp.main_proj.n as i32,
                    dsp.main_proj.k as i32,
                    s,
                )
            },
            "dspark_main_proj",
        )?;
        check_cuda(
            unsafe {
                ffi::ds_rmsnorm_bf16(
                    dsp.main_x_raw.as_ptr(),
                    dsp.main_norm.as_ptr(),
                    dsp.main_x.as_ptr().cast_mut(),
                    n_tokens as i32,
                    d,
                    ds41::RMS_NORM_EPS,
                    s,
                )
            },
            "dspark_main_norm",
        )?;
        for (m_lid, layer) in dsp.layers.iter().enumerate() {
            let win_off = m_lid * self.scratch.max_batch * WINDOW_RING_CAP * ds41::HEAD_DIM;
            check_cuda(
                unsafe {
                    if m_lid == 0 {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16(
                            dsp.main_x.as_ptr(),
                            layer.wkv.weight.as_ptr(),
                            layer.wkv.scale_swizzled.as_ptr(),
                            dsp.main_kv_raw.as_ptr().cast_mut(),
                            n_tokens as i32,
                            layer.wkv.n as i32,
                            layer.wkv.k as i32,
                            s,
                        )
                    } else {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                            layer.wkv.weight.as_ptr(),
                            layer.wkv.scale_swizzled.as_ptr(),
                            dsp.main_kv_raw.as_ptr().cast_mut(),
                            n_tokens as i32,
                            layer.wkv.n as i32,
                            layer.wkv.k as i32,
                            s,
                        )
                    }
                },
                "dspark_seed_wkv",
            )?;
            check_cuda(
                unsafe {
                    ffi::ds_kv_norm_rope_scatter_strided_bf16(
                        dsp.main_kv_raw.as_ptr(),
                        ds41::HEAD_DIM as i32,
                        layer.kv_norm.as_ptr(),
                        self.rope_cos_sin_sw.as_ptr(),
                        dsp.d_seed_pos.as_ptr(),
                        dsp.d_seed_slots.as_ptr(),
                        dsp.window_kv.as_ptr().cast_mut().add(win_off),
                        WINDOW_RING_CAP as i32,
                        n_tokens as i32,
                        ds41::HEAD_DIM as i32,
                        ds41::QK_ROPE_HEAD_DIM as i32,
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "dspark_seed_kv_scatter",
            )?;
        }
        Ok(())
    }

}


#[cfg(test)]
fn sample_top_p(logits: &[f32], temperature: f32, top_p: f32, rng_state: &mut u64) -> Result<u32> {
    let top_p = if top_p.is_finite() {
        top_p.clamp(0.0, 1.0)
    } else {
        1.0
    };
    if top_p <= 0.0 {
        return argmax_logits(logits);
    }

    let inv_t = 1.0 / temperature.max(1e-5);
    let mut max_l = f32::NEG_INFINITY;
    for &v in logits {
        if v.is_finite() && v > max_l {
            max_l = v;
        }
    }
    if !max_l.is_finite() {
        let nan = logits.iter().filter(|v| v.is_nan()).count();
        let inf = logits.iter().filter(|v| v.is_infinite()).count();
        bail!(
            "no finite logits for top_p sampling (vocab={}, nan={nan}, inf={inf})",
            logits.len()
        );
    }

    let mut sum = 0.0f64;
    let mut probs: Vec<(f32, u32)> = Vec::new();
    for (idx, &v) in logits.iter().enumerate() {
        if v.is_finite() {
            let p = ((v - max_l) * inv_t).exp();
            if p > 0.0 {
                sum += f64::from(p);
                probs.push((p, idx as u32));
            }
        }
    }
    if probs.is_empty() || sum <= 0.0 {
        return argmax_logits(logits);
    }

    let (keep, norm_sum) = if top_p >= 1.0 {
        (probs.len(), sum)
    } else {
        probs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let p_lim = f64::from(top_p) * sum;
        let mut cum = 0.0f64;
        let mut keep = 0usize;
        for &(p, _) in &probs {
            cum += f64::from(p);
            keep += 1;
            if cum >= p_lim {
                break;
            }
        }
        (keep.max(1), cum)
    };

    // SplitMix64 PRNG
    *rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *rng_state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    let u = ((z >> 40) as f64 / f64::from(1u32 << 24)) * norm_sum;
    let mut acc = 0.0f64;
    for &(p, idx) in &probs[..keep] {
        acc += f64::from(p);
        if acc >= u {
            return Ok(idx);
        }
    }
    Ok(probs[keep - 1].1)
}

/// Initialize an independent per-sequence `SplitMix64` RNG state from an optional explicit `seed`
/// (deterministic across runs and batch orders) or advance `fallback_rng` when unseeded.
#[inline]
pub fn init_rng_state(seed: Option<u64>, fallback_rng: &mut u64) -> u64 {
    let raw = if let Some(s) = seed { s.wrapping_add(0x9E37_79B9_7F4A_7C15) } else {
        *fallback_rng = fallback_rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        *fallback_rng
    };
    let mut z = raw;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn next_uniform_f32(rng_state: &mut u64) -> f32 {
    *rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *rng_state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 40) as f32) / ((1u32 << 24) as f32)
}

#[cfg(test)]
fn argmax_logits(logits: &[f32]) -> Result<u32> {
    let mut best_idx: Option<u32> = None;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v.is_finite() && (best_idx.is_none() || v > best_val) {
            best_val = v;
            best_idx = Some(i as u32);
        }
    }
    if let Some(idx) = best_idx { Ok(idx) } else {
        let nan = logits.iter().filter(|v| v.is_nan()).count();
        let inf = logits.iter().filter(|v| v.is_infinite()).count();
        bail!(
            "no finite logits for argmax (vocab={}, nan={nan}, inf={inf})",
            logits.len()
        )
    }
}

#[cfg(test)]
pub(crate) fn sample_batch_logits(
    logits: &[f32],
    vocab: usize,
    temperatures: &[f32],
    top_ps: &[f32],
    rng_state: &mut u64,
) -> Result<Vec<u32>> {
    let b = temperatures.len();
    assert_eq!(top_ps.len(), b);
    assert_eq!(logits.len(), b * vocab);
    let mut out = Vec::with_capacity(b);
    for i in 0..b {
        let row = &logits[i * vocab..(i + 1) * vocab];
        let tok = if temperatures[i] <= 1e-4 {
            argmax_logits(row).with_context(|| format!("sample_batch_logits row={i}"))?
        } else {
            sample_top_p(row, temperatures[i], top_ps[i], rng_state)
                .with_context(|| format!("sample_batch_logits row={i}"))?
        };
        out.push(tok);
    }
    Ok(out)
}


mod dspark;
mod prefill;
mod prefix_cache;
#[cfg(test)]
mod tests;
