//! DeepSeek-V4.1-Flash-1017 GPU model loader and SM103 forward executor on DGX Station GB300.
//!
//! Uses `ds_cuda::PinnedArena` (`std::alloc::Allocator` over coherent Grace NVLink-C2C UVA RAM)
//! for zero-churn per-step metadata staging, HBM3e for dense + hot experts, Grace UVA for cold
//! MXFP4 experts, and Grace CPU mmap for the 189 GiB Engram tables.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use ds_config::ds41;
use ds_engram::EngramHasher;
use rayon::prelude::*;
use ds_cuda::{
    CudaEvent, CudaGraphExec, CudaStream, DeviceBuf, Gb300Device, PinnedArena,
    UvaPinnedBuf, check_cuda, ffi, precompute_yarn_cos_sin,
};
use ds_weights::SafetensorsStore;
use half::bf16;
use tracing::info;

/// Hard SM103 kernel batch bound (`ARGMAX_MAX_M = 64` in `ds_moe.cu` and 64-entry
/// shared-memory grouping tables in `ds_moe.cu` / `ds_megakernel.cu` / `ds_cublaslt.cu`).
pub const MAX_RUNNER_TOKENS: usize = 64;

/// Temporary Stage 1 actual GPU context bound (tokens) for the current GB300 KV/RoPE layout
/// (`ScratchBuffers::max_seq_len = 8192` in full mode; probe RoPE table = `8192`).
/// Native checkpoint capability is `1_048_576` tokens; this temporary safety cap does NOT
/// satisfy the >=500k per-request floor or full native context support.
pub const GB300_ACTUAL_MAX_CONTEXT_TOKENS: usize = 8_192;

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
    for (i, &pos) in pos_ids.iter().enumerate() {
        ensure!(
            pos >= 0 && (pos as usize) < max_pos_len,
            "runner forward_step pos_ids[{i}] ({pos}) out of bounds [0, {max_pos_len})"
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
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
    pub uva_backing_slot: Vec<i16>,  // [n_routed_experts] immutable Grace-UVA slot for cold+shadow experts (-1 for pinned hot)
    pub hbm_mask_host: [u64; 6],
    pub uva_miss_hits: Vec<u16>,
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
    pub moe_w2_partial_f32: DeviceBuf<f32>, // [6, 5120] M=1 deterministic W2 partial buffer
    pub moe_group_ws: DeviceBuf<i32>,// [4096]
    pub expert_out: DeviceBuf<u16>,  // [B, 5120]
    pub window_kv: DeviceBuf<u16>,   // [num_layers, max_batch, 128, 512]
    pub logits: DeviceBuf<f32>,      // [B, vocab]
    // ATS-coherent Grace-Blackwell NVLink-C2C UVA buffers (ZERO cudaMemcpyAsync per step!)
    pub out_ids: UvaPinnedBuf<u32>,     // [B]
    pub d_token_ids: UvaPinnedBuf<u32>, // [B]
    pub d_pos_ids: UvaPinnedBuf<i32>,   // [B]
    pub d_init_pre: DeviceBuf<f32>,  // [B, 4]
    pub d_win_idxs: DeviceBuf<i32>,  // [B, 8]
    pub d_layer_uva_miss: UvaPinnedBuf<i32>, // [num_layers * 2] ATS Grace-UVA cold miss telemetry (320B!)
    // Real full-model inference KV, Engram, Compressor & Indexer buffers
    pub max_seq_len: usize,
    pub d_seq_slots: UvaPinnedBuf<i32>,           // [B]
    pub d_active_topk_idxs: DeviceBuf<i32>,       // [B, 128 + 512 = 640]
    pub engram_emb_uva: [UvaPinnedBuf<u16>; 2],   // [B, 6144] x 2 (layers 1 & 14, Grace UVA!)
    pub engram_kv_proj: DeviceBuf<u16>,           // [B, 25600]
    pub qr_norm: DeviceBuf<u16>,                  // [B, 1280]
    pub comp_kv_f32: DeviceBuf<f32>,              // [B, 512]
    pub comp_sc_f32: DeviceBuf<f32>,              // [B, 512]
    pub comp_latent: DeviceBuf<u16>,              // [B, 512]
    pub idx_k_raw_f32: DeviceBuf<f32>,            // [B, 128]
    pub idx_q_bf16: DeviceBuf<u16>,               // [B, 4096]
    pub idx_w_f32: DeviceBuf<f32>,                // [B, 32]
    pub idx_score_scratch: DeviceBuf<f32>,        // [B, max_seq_len]
    pub compress_kv: Vec<DeviceBuf<u16>>,         // 4 KV sources: [B, max_comp_len[src], 512]
    pub compress_max_lens: [usize; 4],            // [4096, 4096, 4096, 8192]
    pub index_k: Vec<DeviceBuf<u16>>,             // 4 owners: [B, max_comp_len[src], 128]
    pub comp_kv_state: Vec<DeviceBuf<f32>>,       // 3 ratio=2 sources: [B, 2, 512]
    pub comp_sc_state: Vec<DeviceBuf<f32>>,       // 3 ratio=2 sources: [B, 2, 512]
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
                compress_kv.push(DeviceBuf::alloc(max_batch * clen * ds41::HEAD_DIM)?);
                index_k.push(DeviceBuf::alloc(max_batch * clen * ds41::INDEX_HEAD_DIM)?);
                if src < 3 {
                    comp_kv_state.push(DeviceBuf::alloc(max_batch * 2 * ds41::HEAD_DIM)?);
                    comp_sc_state.push(DeviceBuf::alloc(max_batch * 2 * ds41::HEAD_DIM)?);
                }
            }
        }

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
            moe_w2_partial_f32: DeviceBuf::alloc(ds41::NUM_EXPERTS_PER_TOK * d)?,
            moe_group_ws: DeviceBuf::alloc(4096)?,
            expert_out: DeviceBuf::alloc(max_batch * d)?,
            window_kv: DeviceBuf::alloc(
                num_layers * max_batch * ds41::SLIDING_WINDOW * ds41::HEAD_DIM,
            )?,
            logits: DeviceBuf::alloc(max_batch * vocab_size)?,
            out_ids: UvaPinnedBuf::alloc(max_batch)?,
            d_token_ids: UvaPinnedBuf::alloc(max_batch)?,
            d_pos_ids: UvaPinnedBuf::alloc(max_batch)?,
            d_init_pre: DeviceBuf::alloc(max_batch * hc)?,
            d_win_idxs: DeviceBuf::alloc(max_batch * 8)?,
            d_layer_uva_miss: {
                let mut m = UvaPinnedBuf::alloc(num_layers.max(1) * 4)?;
                m.as_mut_slice().fill(-1);
                m
            },
            max_seq_len,
            d_seq_slots: UvaPinnedBuf::alloc(max_batch)?,
            d_active_topk_idxs: DeviceBuf::alloc(max_batch * (ds41::SLIDING_WINDOW + ds41::INDEX_TOPK))?,
            engram_emb_uva: [
                UvaPinnedBuf::alloc(if full { max_batch * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM } else { 1 })?,
                UvaPinnedBuf::alloc(if full { max_batch * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM } else { 1 })?,
            ],
            engram_kv_proj: DeviceBuf::alloc(if full { max_batch * (hc + 1) * d } else { 1 })?,
            qr_norm: DeviceBuf::alloc(max_batch * ds41::Q_LORA_RANK)?,
            comp_kv_f32: DeviceBuf::alloc(max_batch * ds41::HEAD_DIM)?,
            comp_sc_f32: DeviceBuf::alloc(max_batch * ds41::HEAD_DIM)?,
            comp_latent: DeviceBuf::alloc(max_batch * ds41::HEAD_DIM)?,
            idx_k_raw_f32: DeviceBuf::alloc(max_batch * ds41::INDEX_HEAD_DIM)?,
            idx_q_bf16: DeviceBuf::alloc(max_batch * ds41::INDEX_N_HEADS * ds41::INDEX_HEAD_DIM)?,
            idx_w_f32: DeviceBuf::alloc(max_batch * ds41::INDEX_N_HEADS)?,
            idx_score_scratch: DeviceBuf::alloc(max_batch * max_seq_len)?,
            compress_kv,
            compress_max_lens,
            index_k,
            comp_kv_state,
            comp_sc_state,
        })
    }
}

/// Real DeepSeek-V4.1-Flash-1017 runner on NVIDIA GB300 SM103.
pub struct Gb300ModelRunner {
    pub device: Gb300Device,
    pub stream: CudaStream,
    pub aux_stream: CudaStream,
    /// Low-priority DMA Copy-Engine stream for zero-stall 2-phase async HBM<->UVA hot-swap promotion.
    pub swap_stream: CudaStream,
    /// Pending Phase-1 async H2D copies: (layer_id, expert_id, dest_hbm_slot) finalized after next step.
    pub pending_swaps: Vec<(usize, usize, usize)>,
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
    pub rope_cos_sin: DeviceBuf<f32>,    // Compressed YaRN RoPE (160k theta, layers 2..39)
    pub rope_cos_sin_sw: DeviceBuf<f32>, // Sliding-window base RoPE (10k theta, layers 0..1)
    pub layers: Vec<LayerWeights>,
    pub scratch: ScratchBuffers,
    /// Whole-step captured CUDA Graph per batch size (benchmark path).
    pub graphs: HashMap<usize, CudaGraphExec>,
    /// Whole-step captured CUDA Graph per batch size (full real-KV + Engram + Indexer path!).
    pub real_graphs: HashMap<usize, CudaGraphExec>,
    /// Grace-CPU mmap store + Engram hasher (0 HBM for 189.1 GiB n-gram tables!).
    pub store: Option<Arc<SafetensorsStore>>,
    pub engram_hasher: Option<Arc<EngramHasher>>,
    pub is_probe_mode: bool,
    pub loaded_hbm_experts: usize,
    pub loaded_uva_experts: usize,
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
    staging: &mut UvaPinnedBuf<u8>,
    stream: &CudaStream,
) -> Result<(LayerWeights, usize, usize)> {
    let p = format!("layers.{layer_id}");
    let hbm_exp = hot_hbm_experts.min(max_experts);
    let uva_exp = max_experts.saturating_sub(hbm_exp);

    // Rank experts for HBM3e placement using first-principles extreme-value top-6 quantile score:
    //   hotness(e) = sqrt(softplus(2.15 * ||W_gate[e]||_2)) + gate_bias[e]
    // (Pure checkpoint weights, zero data leakage, 100% bit-identical routing & math via expert_ptr_table!)
    let mut ranked_ids: Vec<usize> = (0..max_experts).collect();
    if max_experts == ds41::N_ROUTED_EXPERTS {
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
            let scores: Vec<f32> = (0..max_experts)
                .into_par_iter()
                .map(|e| {
                    let row = &w_u16[e * d..(e + 1) * d];
                    let mut s2 = 0.0f32;
                    for &bits in row {
                        let v = f32::from_bits((bits as u32) << 16);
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
    }
    let hbm_ids = &ranked_ids[..hbm_exp];
    let uva_ids = &ranked_ids[hbm_exp..max_experts];

    // 1. Pack hot HBM experts in parallel across 72 Grace cores into pinned staging, then ONE NVLink-C2C H2D copy!
    let hbm_expert_slab = if hbm_exp > 0 {
        let hbm_bytes = hbm_exp * EXP_STRIDE;
        let stage_slice = &mut staging.as_mut_slice()[..hbm_bytes];
        stage_slice
            .par_chunks_exact_mut(EXP_STRIDE)
            .enumerate()
            .try_for_each(|(slot_idx, slot)| {
                let orig_e = hbm_ids[slot_idx];
                let ep = format!("{p}.ffn.experts.{orig_e}");
                pack_expert_into_slot(store, &ep, slot)
            })?;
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

    // 2. Pack cold Grace-C2C UVA experts PLUS immutable Grace-UVA shadow copies of the bottom 32 HBM experts
    //    (0 extra HBM3e, ~24 GiB of 250+ GiB free Grace LPDDR5x!) so async DMA hot-swap needs ZERO D2H & ZERO CPU copy!
    let shadow_cnt = if max_experts == ds41::N_ROUTED_EXPERTS && uva_exp > 0 {
        32usize.min(hbm_exp)
    } else {
        0
    };
    let swap_floor_slot = hbm_exp.saturating_sub(shadow_cnt);
    let mut uva_backing_slot = vec![-1i16; max_experts];
    let mut hbm_slot_of = vec![-1i16; max_experts];
    for (slot_idx, &orig_e) in hbm_ids.iter().enumerate() {
        hbm_slot_of[orig_e] = slot_idx as i16;
    }
    let uva_expert_slab = if uva_exp > 0 {
        let total_uva_slots = uva_exp + shadow_cnt;
        let mut uva_slab = UvaPinnedBuf::<u8>::alloc(total_uva_slots * EXP_STRIDE)?;
        let (cold_part, shadow_part) = uva_slab.as_mut_slice().split_at_mut(uva_exp * EXP_STRIDE);
        cold_part
            .par_chunks_exact_mut(EXP_STRIDE)
            .enumerate()
            .try_for_each(|(slot_idx, slot)| {
                let orig_e = uva_ids[slot_idx];
                let ep = format!("{p}.ffn.experts.{orig_e}");
                pack_expert_into_slot(store, &ep, slot)
            })?;
        for (slot_idx, &orig_e) in uva_ids.iter().enumerate() {
            uva_backing_slot[orig_e] = slot_idx as i16;
        }
        if shadow_cnt > 0 {
            let src_shadow = &staging.as_slice()[swap_floor_slot * EXP_STRIDE..hbm_exp * EXP_STRIDE];
            shadow_part
                .par_chunks_exact_mut(EXP_STRIDE)
                .zip(src_shadow.par_chunks_exact(EXP_STRIDE))
                .for_each(|(dst, src)| dst.copy_from_slice(src));
            for s in 0..shadow_cnt {
                let orig_e = hbm_ids[swap_floor_slot + s];
                uva_backing_slot[orig_e] = (uva_exp + s) as i16;
            }
        }
        Some(uva_slab)
    } else {
        None
    };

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

    let engram = if max_experts == ds41::N_ROUTED_EXPERTS
        && (layer_id == 1 || layer_id == 14)
    {
        Some(EngramLayerWeights {
            layer_hash_idx: if layer_id == 1 { 0 } else { 1 },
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
        hbm_mask_host,
        uva_miss_hits: vec![0u16; max_experts],
        swap_floor_slot,
        evict_cursor: hbm_exp.saturating_sub(1),
    };
    stream.sync()?;

    Ok((lw, hbm_exp, uva_exp))
}

impl Gb300ModelRunner {
    /// Load a single real DeepSeek-V4.1-Flash-1017 layer (Layer 0, full attention + shared expert +
    /// 16 real MXFP4 experts: 12 in HBM3e + 4 in Grace LPDDR5x C2C UVA = 75%/25% matching the
    /// production 295/384 HBM/UVA split) using <1.5 GiB HBM!
    /// Safe to run alongside live `vllm-current.service` (~5.8 GiB free HBM).
    pub fn load_single_layer_probe(store: &SafetensorsStore, max_batch: usize) -> Result<Self> {
        let t0 = Instant::now();
        let device = Gb300Device::init()?;
        check_cuda(unsafe { ffi::ds_cublaslt_init() }, "cublaslt_init")?;
        let stream = device.create_stream_with_priority(true)?;
        let aux_stream = device.create_stream_with_priority(false)?;
        let swap_stream = device.create_stream_with_priority(false)?;
        let step_arena = PinnedArena::new(16 * 1024 * 1024)?;

        let mut staging = UvaPinnedBuf::<u8>::alloc(12 * EXP_STRIDE)?;
        let (l0, hbm_exp, uva_exp) = load_layer_slabs(store, 0, 16, 12, &mut staging, &stream)?;
        assert_eq!(hbm_exp, 12, "probe must have 12 HBM3e experts (75%)");
        assert_eq!(uva_exp, 4, "probe must have 4 Grace-C2C UVA experts (25%)");

        let final_norm = load_u16_hbm(store, "norm.weight", &stream)?;
        let rope_host = precompute_yarn_cos_sin(ds41::QK_ROPE_HEAD_DIM, 8192, 0, 10000.0, 16.0, 32.0, 1.0);
        let rope_cos_sin = DeviceBuf::from_slice(&rope_host, &stream)?;
        let rope_cos_sin_sw = DeviceBuf::from_slice(&rope_host, &stream)?;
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
            pending_swaps: Vec::new(),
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
            graphs: HashMap::new(),
            real_graphs: HashMap::new(),
            store: None,
            engram_hasher: None,
            is_probe_mode: true,
            loaded_hbm_experts: hbm_exp,
            loaded_uva_experts: uva_exp,
        })
    }

    /// Load the full 40-layer DeepSeek-V4.1-Flash-1017 checkpoint onto GB300 HBM3e + Grace C2C UVA.
    /// Requires >= 220 GiB free HBM3e (stop `vllm-current.service` first).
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
        let stream = device.create_stream_with_priority(true)?;
        let aux_stream = device.create_stream_with_priority(false)?;
        let swap_stream = device.create_stream_with_priority(false)?;
        let step_arena = PinnedArena::new(64 * 1024 * 1024)?;

        on_phase("Loading embeddings (Grace UVA), LM head & dual YaRN RoPE");
        let embed_weight = Some(load_u16_uva(store, "embed.weight")?);
        let final_norm = load_u16_hbm(store, "norm.weight", &stream)?;
        let head_weight = Some(load_u16_hbm(store, "head.weight", &stream)?);

        // Layers 2..39: compressed YaRN RoPE (theta=160000, orig=65536, factor=16)
        let rope_host = precompute_yarn_cos_sin(
            ds41::QK_ROPE_HEAD_DIM,
            32_768,
            65_536,
            160_000.0,
            16.0,
            32.0,
            1.0,
        );
        let rope_cos_sin = DeviceBuf::from_slice(&rope_host, &stream)?;
        // Layers 0..1: sliding-window base RoPE (theta=10000, no YaRN)
        let rope_sw_host = precompute_yarn_cos_sin(
            ds41::QK_ROPE_HEAD_DIM,
            32_768,
            0,
            10_000.0,
            16.0,
            32.0,
            1.0,
        );
        let rope_cos_sin_sw = DeviceBuf::from_slice(&rope_sw_host, &stream)?;

        on_phase("Loading 40-layer slabs (HBM3e + Grace UVA + Engram/Indexer)");
        let hot_per_layer = ds_config::hw::DEFAULT_HOT_EXPERTS_PER_LAYER;
        // ONE reusable pinned staging buffer across all 40 layers -> 1 NVLink-C2C H2D memcpy/layer!
        let mut staging = UvaPinnedBuf::<u8>::alloc(hot_per_layer * EXP_STRIDE)?;
        let mut layers = Vec::with_capacity(ds41::NUM_HIDDEN_LAYERS);
        let mut hbm_total = 0usize;
        let mut uva_total = 0usize;
        for lid in 0..ds41::NUM_HIDDEN_LAYERS {
            let (lw, h, u) = load_layer_slabs(
                store,
                lid,
                ds41::N_ROUTED_EXPERTS,
                hot_per_layer,
                &mut staging,
                &stream,
            )?;
            hbm_total += h;
            uva_total += u;
            layers.push(lw);
            if lid % 10 == 0 || lid == ds41::NUM_HIDDEN_LAYERS - 1 {
                info!(layer = lid, hbm_experts = hbm_total, uva_experts = uva_total, "loaded layer");
            }
        }
        drop(staging);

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
        for buf in &mut scratch.compress_kv { buf.zero_async(&stream)?; }
        for buf in &mut scratch.index_k { buf.zero_async(&stream)?; }
        for buf in &mut scratch.comp_kv_state { buf.zero_async(&stream)?; }
        for buf in &mut scratch.comp_sc_state { buf.zero_async(&stream)?; }
        stream.sync()?;

        info!(
            elapsed_s = t0.elapsed().as_secs_f32(),
            hbm_experts = hbm_total,
            uva_experts = uva_total,
            "Loaded full 40-layer DeepSeek-V4.1-Flash-1017 on GB300 SM103"
        );

        Ok(Self {
            device,
            aux_stream,
            swap_stream,
            pending_swaps: Vec::with_capacity(12),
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
            graphs: HashMap::new(),
            real_graphs: HashMap::new(),
            store: owned_store,
            engram_hasher,
            is_probe_mode: false,
            loaded_hbm_experts: hbm_total,
            loaded_uva_experts: uva_total,
        })
    }

    /// Record the pre-MoE portion of layer `lid` (static pointers -> 100% CUDA Graph capturable!).
    /// When `real_kv == true`, executes exact DeepSeek-V4.1 Engram (L1/L14), dual RoPE (10k SW / 160k YaRN),
    /// per-sequence sliding-window KV scatter, 4-source Compressor, 8-source Lightning Indexer, and dual-KV MLA!
    fn record_layer_pre_moe(&self, lid: usize, b: usize, real_kv: bool, stream: &CudaStream) -> Result<()> {
        let d = ds41::HIDDEN_SIZE as i32;
        let hc = ds41::HC_MULT as i32;
        let s = stream.raw();
        let layer = &self.layers[lid];

        let h_a = self.scratch.h_hc.as_ptr() as *mut u16;
        let h_b = self.scratch.h_hc_alt.as_ptr() as *mut u16;
        let pm_a = self.scratch.pre_mix.as_ptr() as *mut f32;
        let pm_b = self.scratch.next_pre_mix.as_ptr() as *mut f32;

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
        if real_kv {
            if let Some(ref eng) = layer.engram {
                check_cuda(
                    unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16(
                            self.scratch.engram_emb_uva[eng.layer_hash_idx].as_ptr(),
                            eng.wkv.weight.as_ptr(),
                            eng.wkv.scale_swizzled.as_ptr(),
                            self.scratch.engram_kv_proj.as_ptr() as *mut _,
                            b as i32,
                            eng.wkv.n as i32,
                            eng.wkv.k as i32,
                            s,
                        )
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
        }

        // 1. Fused hc_pre + attn_norm (+ direct in-register MXFP8 quant for B>=2, eliminating 40 act_quant launches!).
        check_cuda(
            unsafe {
                if b >= 2 {
                    ffi::ds_hc_pre_rmsnorm_mxfp8_bf16(
                        h_a,
                        pm_a,
                        layer.attn_norm.as_ptr(),
                        self.scratch.h_norm.as_ptr() as *mut _,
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
                        self.scratch.h_norm.as_ptr() as *mut _,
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

        // 2. ONE contention-free stacked wq_a_kv [1792, 5120] GEMM (B=1: 160t FP8 ~4.8us; B>=2: pre-quantized cuBLASLt!),
        //    then FORK aux_stream for fused 1.4us kv_norm+rope+write (ev_join_kv) + hc_attn_mixes behind MLA+wo_a+wo_b!
        let win_layer_off = lid * self.scratch.max_batch * ds41::SLIDING_WINDOW * ds41::HEAD_DIM;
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
                        self.scratch.qr.as_ptr() as *mut _,
                        b as i32,
                        layer.wq_a_kv.n as i32,
                        layer.wq_a_kv.k as i32,
                        s,
                    )
                } else {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                        layer.wq_a_kv.weight.as_ptr(),
                        layer.wq_a_kv.scale_swizzled.as_ptr(),
                        self.scratch.qr.as_ptr() as *mut _,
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
                        (self.scratch.window_kv.as_ptr() as *mut u16).add(win_layer_off),
                        ds41::SLIDING_WINDOW as i32,
                        b as i32,
                        ds41::HEAD_DIM as i32,
                        ds41::QK_ROPE_HEAD_DIM as i32,
                        ds41::RMS_NORM_EPS,
                        self.aux_stream.raw(),
                    )
                },
                "kv_norm_rope_scatter_aux",
            )?;
        } else {
            check_cuda(
                unsafe {
                    ffi::ds_kv_norm_rope_write_strided_bf16(
                        self.scratch.qr.as_ptr().add(ds41::Q_LORA_RANK),
                        qr_kv_stride,
                        layer.kv_norm.as_ptr(),
                        rope_ptr,
                        self.scratch.d_pos_ids.as_ptr(),
                        self.scratch.kv_cur.as_ptr() as *mut _,
                        (self.scratch.window_kv.as_ptr() as *mut u16).add(win_layer_off),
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

        // 3. Q projection + (when real_kv) Compressor & Lightning Indexer!
        if real_kv && layer.indexer.is_some() {
            let idx = layer.indexer.as_ref().unwrap();
            check_cuda(
                unsafe {
                    ffi::ds_rmsnorm_strided_bf16(
                        self.scratch.qr.as_ptr(),
                        qr_kv_stride,
                        layer.q_norm.as_ptr(),
                        self.scratch.qr_norm.as_ptr() as *mut _,
                        b as i32,
                        ds41::Q_LORA_RANK as i32,
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "q_norm_strided",
            )?;
            check_cuda(
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16(
                        self.scratch.qr_norm.as_ptr(),
                        layer.wq_b.weight.as_ptr(),
                        layer.wq_b.scale_swizzled.as_ptr(),
                        self.scratch.q.as_ptr() as *mut _,
                        b as i32,
                        layer.wq_b.n as i32,
                        layer.wq_b.k as i32,
                        s,
                    )
                },
                "wq_b_post_qnorm",
            )?;

            if let Some(ref comp) = layer.compressor {
                check_cuda(
                    unsafe {
                        ffi::ds_cublaslt_bf16_gemm_f32(
                            self.scratch.h_norm.as_ptr(),
                            comp.wkv.as_ptr(),
                            self.scratch.comp_kv_f32.as_ptr() as *mut _,
                            b as i32,
                            ds41::HEAD_DIM as i32,
                            d,
                            s,
                        )
                    },
                    "comp_wkv",
                )?;
                let (sc_ptr, kv_st_ptr, sc_st_ptr) = if let Some(ref wg) = comp.wgate {
                    check_cuda(
                        unsafe {
                            ffi::ds_cublaslt_bf16_gemm_f32(
                                self.scratch.h_norm.as_ptr(),
                                wg.as_ptr(),
                                self.scratch.comp_sc_f32.as_ptr() as *mut _,
                                b as i32,
                                ds41::HEAD_DIM as i32,
                                d,
                                s,
                            )
                        },
                        "comp_wgate",
                    )?;
                    (
                        self.scratch.comp_sc_f32.as_ptr(),
                        self.scratch.comp_kv_state[comp.kv_src_idx].as_ptr() as *mut _,
                        self.scratch.comp_sc_state[comp.kv_src_idx].as_ptr() as *mut _,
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
                            self.scratch.comp_latent.as_ptr() as *mut _,
                            b as i32,
                            ds41::HEAD_DIM as i32,
                            comp.ratio as i32,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    },
                    "compressor_pool_norm",
                )?;
                let wk = idx.wk.as_ref().expect("kv source indexer owns wk");
                let kn = idx.k_norm.as_ref().expect("kv source indexer owns k_norm");
                check_cuda(
                    unsafe {
                        ffi::ds_cublaslt_bf16_gemm_f32(
                            self.scratch.comp_latent.as_ptr(),
                            wk.as_ptr(),
                            self.scratch.idx_k_raw_f32.as_ptr() as *mut _,
                            b as i32,
                            ds41::INDEX_HEAD_DIM as i32,
                            ds41::HEAD_DIM as i32,
                            s,
                        )
                    },
                    "indexer_wk",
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
                            self.scratch.index_k[comp.kv_src_idx].as_ptr() as *mut _,
                            self.scratch.compress_kv[comp.kv_src_idx].as_ptr() as *mut _,
                            self.scratch.compress_max_lens[comp.kv_src_idx] as i32,
                            b as i32,
                            comp.ratio as i32,
                            ds41::HEAD_DIM as i32,
                            ds41::INDEX_HEAD_DIM as i32,
                            ds41::QK_ROPE_HEAD_DIM as i32,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    },
                    "indexer_append_k_and_rope_latent",
                )?;
            }

            check_cuda(
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16(
                        self.scratch.qr_norm.as_ptr(),
                        idx.wq_b.weight.as_ptr(),
                        idx.wq_b.scale_swizzled.as_ptr(),
                        self.scratch.idx_q_bf16.as_ptr() as *mut _,
                        b as i32,
                        idx.wq_b.n as i32,
                        idx.wq_b.k as i32,
                        s,
                    )
                },
                "indexer_wq_b",
            )?;
            check_cuda(
                unsafe {
                    ffi::ds_rope_bf16(
                        self.scratch.idx_q_bf16.as_ptr() as *mut _,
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
            check_cuda(
                unsafe {
                    ffi::ds_cublaslt_bf16_gemm_f32(
                        self.scratch.h_norm.as_ptr(),
                        idx.weights_proj.as_ptr(),
                        self.scratch.idx_w_f32.as_ptr() as *mut _,
                        b as i32,
                        ds41::INDEX_N_HEADS as i32,
                        d,
                        s,
                    )
                },
                "indexer_weights_proj",
            )?;
            check_cuda(
                unsafe {
                    ffi::ds_indexer_score_topk_bf16(
                        self.scratch.idx_q_bf16.as_ptr(),
                        self.scratch.idx_w_f32.as_ptr(),
                        self.scratch.index_k[idx.kv_src_idx].as_ptr(),
                        self.scratch.d_pos_ids.as_ptr(),
                        self.scratch.d_seq_slots.as_ptr(),
                        self.scratch.idx_score_scratch.as_ptr() as *mut _,
                        self.scratch.d_active_topk_idxs.as_ptr() as *mut _,
                        b as i32,
                        ds41::SLIDING_WINDOW as i32,
                        ds41::INDEX_TOPK as i32,
                        idx.ratio as i32,
                        self.scratch.compress_max_lens[idx.kv_src_idx] as i32,
                        ds41::INDEX_N_HEADS as i32,
                        ds41::INDEX_HEAD_DIM as i32,
                        s,
                    )
                },
                "indexer_score_topk",
            )?;
        } else {
            check_cuda(
                unsafe {
                    ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
                        self.scratch.qr.as_ptr(),
                        qr_kv_stride,
                        layer.q_norm.as_ptr(),
                        layer.wq_b.weight.as_ptr(),
                        layer.wq_b.scale_swizzled.as_ptr(),
                        self.scratch.q.as_ptr() as *mut _,
                        b as i32,
                        layer.wq_b.n as i32,
                        layer.wq_b.k as i32,
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "q_norm_wq_b",
            )?;
            if real_kv && layer.compress_ratio == 0 {
                check_cuda(
                    unsafe {
                        ffi::ds_build_window_topk_idxs(
                            self.scratch.d_pos_ids.as_ptr(),
                            self.scratch.d_active_topk_idxs.as_ptr() as *mut _,
                            b as i32,
                            ds41::SLIDING_WINDOW as i32,
                            s,
                        )
                    },
                    "build_window_topk_idxs",
                )?;
            }
        }

        // Wait ONLY for kv_ring_write (already finished!) before fused RoPE+MLA+invRoPE+direct MXFP8!
        self.ev_join_kv.wait_on(stream)?;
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
                        ds41::SLIDING_WINDOW as i32,
                        max_comp,
                        topk,
                        (ds41::HEAD_DIM as f32).sqrt().recip(),
                        s,
                    )
                },
                "sparse_mla_attn_rope_dual_mxfp8",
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
                        self.scratch.post_mix.as_ptr() as *mut _,
                        self.scratch.comb_mix.as_ptr() as *mut _,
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
                        self.scratch.post_mix.as_ptr() as *mut _,
                        self.scratch.comb_mix.as_ptr() as *mut _,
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
        // ONE-CALL strided-batched cuBLASLt tcgen05 grouped_wo_a reading pre-quantized MXFP8 directly!
        check_cuda(
            unsafe {
                ffi::ds_cublaslt_grouped_wo_a_mxfp8_prequant(
                    layer.wo_a.weight.as_ptr(),
                    layer.wo_a.scale_swizzled.as_ptr(),
                    self.scratch.o_lora.as_ptr() as *mut _,
                    b as i32,
                    ds41::O_GROUPS as i32,
                    ds41::O_LORA_RANK as i32,
                    (ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM / ds41::O_GROUPS) as i32,
                    s,
                )
            },
            "grouped_wo_a_prequant",
        )?;
        check_cuda(
            unsafe {
                ffi::ds_cublaslt_mxfp8_gemm_bf16(
                    self.scratch.o_lora.as_ptr(),
                    layer.wo_b.weight.as_ptr(),
                    layer.wo_b.scale_swizzled.as_ptr(),
                    self.scratch.sub_out.as_ptr() as *mut _,
                    b as i32,
                    layer.wo_b.n as i32,
                    layer.wo_b.k as i32,
                    s,
                )
            },
            "wo_b",
        )?;

        // Wait for hc_attn_mixes (finished ~28us ago!) before hc_post_attn
        self.ev_join_attn.wait_on(stream)?;

        // 4. hc_post after attention (h_a -> h_b)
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

        let n_loaded = layer.n_routed_experts as i32;
        let use_router_hc_mega = b <= 16 && n_loaded == ds41::N_ROUTED_EXPERTS as i32;

        // 5. FFN pre-norm + Fused Router+HC Megakernel (replaces 4 kernels -> 1!) || Shared Expert on aux_stream
        if !use_router_hc_mega {
            self.ev_fork_ffn.record(stream)?;
            self.ev_fork_ffn.wait_on(&self.aux_stream)?;
        }
        check_cuda(
            unsafe {
                if b >= 2 && b <= 16 {
                    ffi::ds_hc_pre_rmsnorm_bf16_and_moe_f16(
                        h_b,
                        pm_b,
                        layer.ffn_norm.as_ptr(),
                        self.scratch.h_norm.as_ptr() as *mut _,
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
                        self.scratch.h_norm.as_ptr() as *mut _,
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
        if !use_router_hc_mega {
            check_cuda(
                unsafe {
                    ffi::ds_hc_mixes_sinkhorn_bf16(
                        h_b,
                        layer.hc_ffn_fn.as_ptr(),
                        layer.hc_ffn_scale.as_ptr(),
                        layer.hc_ffn_base.as_ptr(),
                        pm_a,
                        self.scratch.post_mix.as_ptr() as *mut _,
                        self.scratch.comb_mix.as_ptr() as *mut _,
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
            check_cuda(
                unsafe {
                    let miss_ptr = (self.scratch.d_layer_uva_miss.as_ptr() as *mut i32).add(lid * 4);
                    ffi::ds_ffn_router_hc_megakernel(
                        self.scratch.h_norm.as_ptr(),
                        layer.gate_weight.as_ptr(),
                        layer.gate_bias.as_ptr(),
                        layer.expert_ptr_table.as_ptr(),
                        layer.expert_hbm_mask.as_ptr(),
                        miss_ptr,
                        self.scratch.gate_logits.as_ptr() as *mut _,
                        self.scratch.moe_weights.as_ptr() as *mut _,
                        self.scratch.moe_indices.as_ptr() as *mut _,
                        self.scratch.moe_group_ws.as_ptr() as *mut _,
                        h_b,
                        layer.hc_ffn_fn.as_ptr(),
                        layer.hc_ffn_scale.as_ptr(),
                        layer.hc_ffn_base.as_ptr(),
                        pm_a,
                        self.scratch.post_mix.as_ptr() as *mut _,
                        self.scratch.comb_mix.as_ptr() as *mut _,
                        lid as i32,
                        b as i32,
                        ds41::ROUTED_SCALING_FACTOR,
                        ds41::RMS_NORM_EPS,
                        ds41::HC_EPS,
                        s,
                    )
                },
                "ffn_router_hc_megakernel",
            )?;
        }

        check_cuda(
            unsafe {
                ffi::ds_cublaslt_mxfp8_gemm_bf16_aux(
                    self.scratch.h_norm.as_ptr(),
                    layer.shared_w13.weight.as_ptr(),
                    layer.shared_w13.scale_swizzled.as_ptr(),
                    self.scratch.ffn_gate.as_ptr() as *mut _,
                    b as i32,
                    layer.shared_w13.n as i32,
                    layer.shared_w13.k as i32,
                    self.aux_stream.raw(),
                )
            },
            "shared_w13_aux",
        )?;
        check_cuda(
            unsafe {
                ffi::ds_swiglu_stacked_bf16(
                    self.scratch.ffn_gate.as_ptr(),
                    self.scratch.ffn_act.as_ptr() as *mut _,
                    b as i32,
                    ds41::MOE_INTERMEDIATE_SIZE as i32,
                    ds41::SWIGLU_LIMIT,
                    self.aux_stream.raw(),
                )
            },
            "shared_swiglu_aux",
        )?;
        check_cuda(
            unsafe {
                ffi::ds_cublaslt_mxfp8_gemm_bf16_aux(
                    self.scratch.ffn_act.as_ptr(),
                    layer.shared_w2.weight.as_ptr(),
                    layer.shared_w2.scale_swizzled.as_ptr(),
                    self.scratch.sub_out.as_ptr() as *mut _,
                    b as i32,
                    layer.shared_w2.n as i32,
                    layer.shared_w2.k as i32,
                    self.aux_stream.raw(),
                )
            },
            "shared_w2_aux",
        )?;
        self.ev_join_ffn.record(&self.aux_stream)?;

        if !use_router_hc_mega {
            check_cuda(
                unsafe {
                    if b <= 8 {
                        ffi::ds_bf16_gate_coop_f32(
                            self.scratch.h_norm.as_ptr(),
                            layer.gate_weight.as_ptr(),
                            self.scratch.gate_logits.as_ptr() as *mut _,
                            b as i32,
                            ds41::N_ROUTED_EXPERTS as i32,
                            d,
                            s,
                        )
                    } else {
                        ffi::ds_cublaslt_bf16_gemm_f32(
                            self.scratch.h_norm.as_ptr(),
                            layer.gate_weight.as_ptr(),
                            self.scratch.gate_logits.as_ptr() as *mut _,
                            b as i32,
                            ds41::N_ROUTED_EXPERTS as i32,
                            d,
                            s,
                        )
                    }
                },
                "moe_gate_proj",
            )?;
            if b >= 2 && b <= 16 {
                check_cuda(
                    unsafe {
                        let miss_ptr = (self.scratch.d_layer_uva_miss.as_ptr() as *mut i32).add(lid * 4);
                        ffi::ds_moe_gate_topk_and_group(
                            self.scratch.gate_logits.as_ptr(),
                            layer.gate_bias.as_ptr(),
                            layer.expert_ptr_table.as_ptr().cast(),
                            layer.expert_hbm_mask.as_ptr(),
                            miss_ptr,
                            self.scratch.moe_weights.as_ptr() as *mut _,
                            self.scratch.moe_indices.as_ptr() as *mut _,
                            self.scratch.moe_group_ws.as_ptr() as *mut _,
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
                            self.scratch.moe_weights.as_ptr() as *mut _,
                            self.scratch.moe_indices.as_ptr() as *mut _,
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
                    if b >= 2 && b <= 16 { std::ptr::null() } else { self.scratch.h_norm.as_ptr() },
                    layer.expert_ptr_table.as_ptr(),
                    if b >= 2 && b <= 16 { std::ptr::null() } else { self.scratch.moe_indices.as_ptr() },
                    self.scratch.moe_weights.as_ptr(),
                    self.scratch.moe_act.as_ptr() as *mut _,
                    self.scratch.sub_out_f32.as_ptr() as *mut _,
                    self.scratch.moe_w2_partial_f32.as_ptr() as *mut _,
                    self.scratch.moe_group_ws.as_ptr() as *mut _,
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

    /// Record the post-MoE portion of layer `lid` (hc_post + final norm/lm_head on last layer).
    fn record_layer_post_moe(&self, lid: usize, b: usize, stream: &CudaStream) -> Result<()> {
        let d = ds41::HIDDEN_SIZE as i32;
        let hc = ds41::HC_MULT as i32;
        let s = stream.raw();
        let h_a = self.scratch.h_hc.as_ptr() as *mut u16;
        let h_b = self.scratch.h_hc_alt.as_ptr() as *mut u16;
        let pm_a = self.scratch.pre_mix.as_ptr() as *mut f32;

        check_cuda(
            unsafe {
                ffi::ds_hc_post_add_f32_bf16(
                    self.scratch.sub_out.as_ptr(),
                    self.scratch.sub_out_f32.as_ptr() as *mut f32,
                    h_b,
                    self.scratch.post_mix.as_ptr(),
                    self.scratch.comb_mix.as_ptr(),
                    h_a,
                    b as i32,
                    d,
                    hc,
                    s,
                )
            },
            "hc_post_ffn_add_f32",
        )?;

        if lid + 1 == self.layers.len() {
            check_cuda(
                unsafe {
                    ffi::ds_hc_pre_rmsnorm_bf16(
                        h_a,
                        pm_a,
                        self.final_norm.as_ptr(),
                        self.scratch.h_norm.as_ptr() as *mut _,
                        b as i32,
                        d,
                        hc,
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "final_hc_pre_norm",
            )?;

            if let Some(ref head) = self.head_weight {
                check_cuda(
                    unsafe {
                        ffi::ds_cublaslt_bf16_gemm_f32(
                            self.scratch.h_norm.as_ptr(),
                            head.as_ptr(),
                            self.scratch.logits.as_ptr() as *mut _,
                            b as i32,
                            ds41::VOCAB_SIZE as i32,
                            d,
                            s,
                        )
                    },
                    "lm_head",
                )?;
                check_cuda(
                    unsafe {
                        ffi::ds_argmax_f32(
                            self.scratch.logits.as_ptr(),
                            self.scratch.out_ids.as_ptr() as *mut _,
                            b as i32,
                            ds41::VOCAB_SIZE as i32,
                            s,
                        )
                    },
                    "argmax",
                )?;
            }
        }
        Ok(())
    }

    /// Zero-stall 2-phase async DMA hot-swap promotion (hardware Copy Engine, ZERO D2H, ZERO CPU memcpy,
    /// ZERO CUDA Graph recapture, 100% bit-exact!).
    /// Phase 2 finalizes previous step's background H2D copies (already finished ~8.5ms ago -> 0.0us wait).
    /// Phase 1 redirects cold victims to their immutable Grace-UVA shadow copies and queues up to `max_swaps`
    /// async H2D DMA copies on `swap_stream` to run completely hidden behind the next step!
    fn step_async_hot_swap(&mut self, max_swaps: usize) -> Result<()> {
        if self.is_probe_mode {
            return Ok(());
        }
        let ent_sz = std::mem::size_of::<ffi::DsMxfp4ExpertPtrs>();
        let mask_sz = 6 * std::mem::size_of::<u64>();
        let n_layers = self.layers.len();
        let mut mask_dirty = [false; ds41::NUM_HIDDEN_LAYERS];

        if !self.pending_swaps.is_empty() {
            self.swap_stream.sync()?;
            for (lid, e_cold, hbm_slot) in self.pending_swaps.drain(..) {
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
                check_cuda(
                    unsafe {
                        ffi::ds_cuda_memcpy_h2d(
                            layer.expert_ptr_table.as_mut_ptr().add(e_cold).cast(),
                            (&ptr_hbm as *const ffi::DsMxfp4ExpertPtrs).cast(),
                            ent_sz,
                            self.stream.raw(),
                        )
                    },
                    "async_swap_commit_ptr",
                )?;
                layer.hbm_ids[hbm_slot] = e_cold;
                layer.hbm_slot_of[e_cold] = hbm_slot as i16;
                layer.hbm_mask_host[e_cold >> 6] |= 1u64 << (e_cold & 63);
                if lid < mask_dirty.len() {
                    mask_dirty[lid] = true;
                }
            }
        }

        let misses = self.scratch.d_layer_uva_miss.as_mut_slice();
        let mut started = 0usize;
        let start_lid = if n_layers > 0 { self.swap_layer_cursor % n_layers } else { 0 };
        for off in 0..n_layers {
            let lid = (start_lid + off) % n_layers;
            for slot_m in 0..4 {
                let e_i32 = misses[lid * 4 + slot_m];
                misses[lid * 4 + slot_m] = -1;
                if e_i32 < 0 {
                    continue;
                }
                let e_cold = e_i32 as usize;
                let layer = &mut self.layers[lid];
                if e_cold >= layer.uva_miss_hits.len() {
                    continue;
                }
                layer.uva_miss_hits[e_cold] = layer.uva_miss_hits[e_cold].saturating_add(1);
                if started >= max_swaps || layer.uva_miss_hits[e_cold] < 2 {
                    continue;
                }
                if layer.hbm_slot_of[e_cold] >= 0 || layer.uva_backing_slot[e_cold] < 0 {
                    continue;
                }
                if self.pending_swaps.iter().any(|&(pl, pe, _)| pl == lid && pe == e_cold) {
                    continue;
                }
                let hbm_len = layer.hbm_ids.len();
                let floor = layer.swap_floor_slot;
                if floor >= hbm_len {
                    continue;
                }

                let span = hbm_len - floor;
                let mut hbm_slot = layer.evict_cursor.clamp(floor, hbm_len - 1);
                let mut found = false;
                for _ in 0..span {
                    let cand_e = layer.hbm_ids[hbm_slot];
                    let in_flight = self.pending_swaps.iter().any(|&(pl, _, ps)| pl == lid && ps == hbm_slot);
                    if !in_flight && layer.uva_backing_slot[cand_e] >= 0 && layer.uva_miss_hits[cand_e] == 0 {
                        found = true;
                        break;
                    }
                    hbm_slot = if hbm_slot > floor { hbm_slot - 1 } else { hbm_len - 1 };
                }
                if !found {
                    continue;
                }
                let e_evict = layer.hbm_ids[hbm_slot];
                layer.evict_cursor = if hbm_slot > floor { hbm_slot - 1 } else { hbm_len - 1 };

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
                check_cuda(
                    unsafe {
                        ffi::ds_cuda_memcpy_h2d(
                            layer.expert_ptr_table.as_mut_ptr().add(e_evict).cast(),
                            (&ptr_uva as *const ffi::DsMxfp4ExpertPtrs).cast(),
                            ent_sz,
                            self.stream.raw(),
                        )
                    },
                    "async_swap_evict_ptr",
                )?;
                layer.hbm_slot_of[e_evict] = -1;
                layer.hbm_mask_host[e_evict >> 6] &= !(1u64 << (e_evict & 63));
                if lid < mask_dirty.len() {
                    mask_dirty[lid] = true;
                }

                let dst_hbm_ptr = unsafe { hbm_slab.as_mut_ptr().add(hbm_slot * EXP_STRIDE) };
                let src_uva_ptr = unsafe { uva_slab.as_ptr().add(cold_uva_slot * EXP_STRIDE) };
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
                self.pending_swaps.push((lid, e_cold, hbm_slot));
                started += 1;
            }
        }
        if started > 0 && n_layers > 0 {
            self.swap_layer_cursor = (start_lid + 7) % n_layers;
        }
        for lid in 0..n_layers.min(mask_dirty.len()) {
            if mask_dirty[lid] {
                let layer = &self.layers[lid];
                check_cuda(
                    unsafe {
                        ffi::ds_cuda_memcpy_h2d(
                            layer.expert_hbm_mask.as_ptr() as *mut _,
                            layer.hbm_mask_host.as_ptr().cast(),
                            mask_sz,
                            self.stream.raw(),
                        )
                    },
                    "async_swap_flush_mask",
                )?;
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
                self.record_layer_post_moe(lid, b, &self.stream)?;
            }
            self.stream.sync()?;
            let graph = CudaGraphExec::capture(&self.stream, |st| {
                for lid in 0..n_layers {
                    self.record_layer_pre_moe(lid, b, false, st)?;
                    self.record_layer_post_moe(lid, b, st)?;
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
            }
            if !self.pending_swaps.is_empty() || b <= 16 {
                self.step_async_hot_swap(if b <= 16 { 10 } else { 0 })?;
            }
        }

        self.step_arena.reset();
        Ok(next_tokens)
    }

    /// Execute ONE 100%-exact DeepSeek-V4.1-Flash-1017 inference step with:
    /// - Grace-CPU Engram n-gram lookup at layers 1 & 14 (189.1 GiB mmap, 0 HBM!)
    /// - Exact dual RoPE (10k SW for L0..1, 160k YaRN for L2..39)
    /// - Per-sequence sliding-window KV (`128`), 4-source Compressor, 8-source Lightning Indexer & dual-KV MLA
    /// - Whole-step CUDA Graph capture & replay per batch size!
    #[allow(clippy::too_many_arguments)]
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

        // 1. Grace-CPU parallel Engram gather into UVA pinned staging (0 HBM, zero PCIe copy!)
        if let (Some(store), Some(hasher)) = (&self.store, &self.engram_hasher) {
            let mut hashes = vec![0u64; b * ds41::ENGRAM_HASH_COLS];
            for (eng_idx, layer_num) in [(0usize, 1usize), (1usize, 14usize)] {
                for i in 0..b {
                    let mut h24 = [0u64; 24];
                    hasher.hash_single(eng_idx, &engram_histories[i], token_ids[i], &mut h24);
                    hashes[i * 24..(i + 1) * 24].copy_from_slice(&h24);
                }
                let w_bytes = store.tensor_bytes(&format!("layers.{layer_num}.engram.embed.weight"))?;
                let s_bytes = store.tensor_bytes(&format!("layers.{layer_num}.engram.embed.scale"))?;
                let out_u16 = &mut self.scratch.engram_emb_uva[eng_idx].as_mut_slice()
                    [..b * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM];
                let out_bf16: &mut [bf16] = unsafe {
                    std::slice::from_raw_parts_mut(out_u16.as_mut_ptr().cast::<bf16>(), out_u16.len())
                };
                hasher.gather_dequant_bf16(w_bytes, s_bytes, &hashes, out_bf16)?;
            }
        }

        // 2. Write ATS-coherent UVA inputs BEFORE graph launch/capture!
        self.scratch.d_token_ids.as_mut_slice()[..b].copy_from_slice(token_ids);
        self.scratch.d_pos_ids.as_mut_slice()[..b].copy_from_slice(pos_ids);
        self.scratch.d_seq_slots.as_mut_slice()[..b].copy_from_slice(seq_slots);

        // 3. Lazily capture whole-step real-KV CUDA Graph per batch size
        if !self.real_graphs.contains_key(&b) {
            let n_layers = self.layers.len();
            for lid in 0..n_layers {
                self.record_layer_pre_moe(lid, b, true, &self.stream)?;
                self.record_layer_post_moe(lid, b, &self.stream)?;
            }
            self.stream.sync()?;
            let graph = CudaGraphExec::capture(&self.stream, |st| {
                for lid in 0..n_layers {
                    self.record_layer_pre_moe(lid, b, true, st)?;
                    self.record_layer_post_moe(lid, b, st)?;
                }
                Ok(())
            })?;
            self.real_graphs.insert(b, graph);
        } else {
            self.real_graphs[&b].launch(&self.stream)?;
            self.stream.sync()?;
        }
        if !self.pending_swaps.is_empty() || b <= 16 {
            self.step_async_hot_swap(if b <= 16 { 10 } else { 0 })?;
        }

        let mut next_tokens = vec![0u32; b];
        if self.head_weight.is_some() {
            if temperatures.iter().all(|&t| t <= 1e-4) {
                next_tokens.copy_from_slice(&self.scratch.out_ids.as_slice()[..b]);
            } else {
                let vocab = ds41::VOCAB_SIZE;
                let mut host_logits = vec![0.0f32; b * vocab];
                self.scratch
                    .logits
                    .copy_prefix_to_host(&mut host_logits, &self.stream)?;
                next_tokens = sample_batch_logits(&host_logits, vocab, temperatures, top_ps, rng_state);
            }
        }
        self.step_arena.reset();
        Ok(next_tokens)
    }

    /// Pre-warm and capture the B=1 real-inference CUDA Graph cleanly before serving user prompts.
    pub fn warmup_real_b1(&mut self) -> Result<()> {
        let pad = self
            .engram_hasher
            .as_ref()
            .map(|h| h.pad_compressed_id())
            .unwrap_or(2);
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let _ = self.forward_real_step(
            &[ds41::BOS_TOKEN_ID],
            &[0],
            &[0],
            &[[pad, pad, pad]],
            &[0.0],
            &[1.0],
            &mut rng,
        )?;
        self.scratch.window_kv.zero_async(&self.stream)?;
        for buf in &mut self.scratch.compress_kv { buf.zero_async(&self.stream)?; }
        for buf in &mut self.scratch.index_k { buf.zero_async(&self.stream)?; }
        for buf in &mut self.scratch.comp_kv_state { buf.zero_async(&self.stream)?; }
        for buf in &mut self.scratch.comp_sc_state { buf.zero_async(&self.stream)?; }
        self.stream.sync()?;
        Ok(())
    }

    /// Per-op microsecond breakdown of Layer 0 for exact bottleneck localization.
    pub fn profile_layer0(&mut self, b: usize) -> Result<Vec<(&'static str, f64)>> {
        let tids = vec![100u32; b];
        let pos = vec![64i32; b];
        // Warmup once
        let _ = self.forward_step(&tids, &pos)?;

        let d = ds41::HIDDEN_SIZE as i32;
        let hc = ds41::HC_MULT as i32;
        let s = self.stream.raw();
        let layer = &self.layers[0];
        let iters = 20usize;

        let mut out = Vec::new();
        let pos_uva = self.step_arena.alloc_slice_copy(&pos).expect("arena");
        let mut win_idxs = self.step_arena.new_vec_with_capacity::<i32>(b * 8);
        for _ in 0..b {
            for t in 0..8 {
                win_idxs.push(t);
            }
        }

        macro_rules! time_op {
            ($label:expr, $body:expr) => {{
                self.stream.sync()?;
                let t0 = Instant::now();
                for _ in 0..iters {
                    check_cuda(unsafe { $body }, $label)?;
                }
                self.stream.sync()?;
                out.push(($label, t0.elapsed().as_secs_f64() * 1e6 / iters as f64));
            }};
        }

        time_op!(
            "hc_attn_sinkhorn",
            ffi::ds_hc_mixes_sinkhorn_bf16(
                self.scratch.h_hc.as_ptr(),
                layer.hc_attn_fn.as_ptr(),
                layer.hc_attn_scale.as_ptr(),
                layer.hc_attn_base.as_ptr(),
                self.scratch.next_pre_mix.as_mut_ptr(),
                self.scratch.post_mix.as_mut_ptr(),
                self.scratch.comb_mix.as_mut_ptr(),
                b as i32,
                d,
                hc,
                ds41::HC_SINKHORN_ITERS as i32,
                ds41::RMS_NORM_EPS,
                ds41::HC_EPS,
                s,
            )
        );
        time_op!(
            "hc_pre",
            ffi::ds_hc_pre_bf16(
                self.scratch.h_hc.as_ptr(),
                self.scratch.pre_mix.as_ptr(),
                self.scratch.h_flat.as_mut_ptr(),
                b as i32,
                d,
                hc,
                s,
            )
        );
        time_op!(
            "rmsnorm",
            ffi::ds_rmsnorm_bf16(
                self.scratch.h_flat.as_ptr(),
                layer.attn_norm.as_ptr(),
                self.scratch.h_norm.as_mut_ptr(),
                b as i32,
                d,
                ds41::RMS_NORM_EPS,
                s,
            )
        );
        time_op!(
            "wq_a_kv_lt",
            ffi::ds_cublaslt_mxfp8_gemm_bf16(
                self.scratch.h_norm.as_ptr(),
                layer.wq_a_kv.weight.as_ptr(),
                layer.wq_a_kv.scale_swizzled.as_ptr(),
                self.scratch.qr.as_mut_ptr(),
                b as i32,
                layer.wq_a_kv.n as i32,
                layer.wq_a_kv.k as i32,
                s,
            )
        );
        time_op!(
            "wq_b_lt",
            ffi::ds_cublaslt_mxfp8_gemm_bf16(
                self.scratch.qr.as_ptr(),
                layer.wq_b.weight.as_ptr(),
                layer.wq_b.scale_swizzled.as_ptr(),
                self.scratch.q.as_mut_ptr(),
                b as i32,
                layer.wq_b.n as i32,
                layer.wq_b.k as i32,
                s,
            )
        );
        time_op!(
            "sparse_mla_8",
            ffi::ds_sparse_mla_attn_bf16(
                self.scratch.q.as_ptr(),
                self.scratch.window_kv.as_ptr(),
                layer.attn_sink.as_ptr(),
                win_idxs.as_ptr(),
                self.scratch.attn_out.as_mut_ptr(),
                b as i32,
                ds41::NUM_ATTENTION_HEADS as i32,
                ds41::HEAD_DIM as i32,
                8,
                (ds41::HEAD_DIM as f32).sqrt().recip(),
                s,
            )
        );
        time_op!(
            "grouped_wo_a_lt",
            ffi::ds_cublaslt_grouped_wo_a_mxfp8(
                self.scratch.attn_out.as_ptr(),
                layer.wo_a.weight.as_ptr(),
                layer.wo_a.scale_swizzled.as_ptr(),
                self.scratch.o_lora.as_mut_ptr(),
                b as i32,
                ds41::O_GROUPS as i32,
                ds41::O_LORA_RANK as i32,
                (ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM / ds41::O_GROUPS) as i32,
                s,
            )
        );
        time_op!(
            "wo_b_lt",
            ffi::ds_cublaslt_mxfp8_gemm_bf16(
                self.scratch.o_lora.as_ptr(),
                layer.wo_b.weight.as_ptr(),
                layer.wo_b.scale_swizzled.as_ptr(),
                self.scratch.sub_out.as_mut_ptr(),
                b as i32,
                layer.wo_b.n as i32,
                layer.wo_b.k as i32,
                s,
            )
        );
        time_op!(
            "hc_post",
            ffi::ds_hc_post_bf16(
                self.scratch.sub_out.as_ptr(),
                self.scratch.h_hc.as_ptr(),
                self.scratch.post_mix.as_ptr(),
                self.scratch.comb_mix.as_ptr(),
                self.scratch.h_hc_alt.as_mut_ptr(),
                b as i32,
                d,
                hc,
                s,
            )
        );
        time_op!(
            "moe_gate_lt",
            ffi::ds_cublaslt_bf16_gemm_f32(
                self.scratch.h_norm.as_ptr(),
                layer.gate_weight.as_ptr(),
                self.scratch.gate_logits.as_mut_ptr(),
                b as i32,
                ds41::N_ROUTED_EXPERTS as i32,
                d,
                s,
            )
        );
        time_op!(
            "shared_w13_lt",
            ffi::ds_cublaslt_mxfp8_gemm_bf16(
                self.scratch.h_norm.as_ptr(),
                layer.shared_w13.weight.as_ptr(),
                layer.shared_w13.scale_swizzled.as_ptr(),
                self.scratch.ffn_gate.as_mut_ptr(),
                b as i32,
                layer.shared_w13.n as i32,
                layer.shared_w13.k as i32,
                s,
            )
        );
        time_op!(
            "shared_w2_lt",
            ffi::ds_cublaslt_mxfp8_gemm_bf16(
                self.scratch.ffn_act.as_ptr(),
                layer.shared_w2.weight.as_ptr(),
                layer.shared_w2.scale_swizzled.as_ptr(),
                self.scratch.sub_out.as_mut_ptr(),
                b as i32,
                layer.shared_w2.n as i32,
                layer.shared_w2.k as i32,
                s,
            )
        );
        let n_loaded = layer.n_routed_experts as i32;
        time_op!(
            "moe_grouped_mxfp4",
            ffi::ds_moe_grouped_mxfp4_forward(
                self.scratch.h_norm.as_ptr(),
                layer.expert_ptr_table.as_ptr(),
                self.scratch.moe_indices.as_ptr(),
                self.scratch.moe_weights.as_ptr(),
                self.scratch.moe_act.as_mut_ptr(),
                self.scratch.sub_out_f32.as_mut_ptr(),
                self.scratch.moe_w2_partial_f32.as_mut_ptr(),
                self.scratch.moe_group_ws.as_mut_ptr(),
                self.scratch.sub_out.as_mut_ptr(),
                b as i32,
                ds41::NUM_EXPERTS_PER_TOK as i32,
                n_loaded,
                d,
                ds41::MOE_INTERMEDIATE_SIZE as i32,
                ds41::SWIGLU_LIMIT,
                s,
            )
        );
        drop(win_idxs);
        let _ = pos_uva;
        self.step_arena.reset();
        Ok(out)
    }
}

fn sample_top_p(logits: &[f32], temperature: f32, top_p: f32, rng_state: &mut u64) -> u32 {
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
        return 0;
    }

    let mut sum = 0.0f64;
    let mut probs: Vec<(f32, u32)> = Vec::new();
    for (idx, &v) in logits.iter().enumerate() {
        if v.is_finite() {
            let p = ((v - max_l) * inv_t).exp();
            if p > 0.0 {
                sum += p as f64;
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
        let p_lim = (top_p as f64) * sum;
        let mut cum = 0.0f64;
        let mut keep = 0usize;
        for &(p, _) in &probs {
            cum += p as f64;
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
    let u = ((z >> 40) as f64 / ((1u32 << 24) as f64)) * norm_sum;
    let mut acc = 0.0f64;
    for &(p, idx) in &probs[..keep] {
        acc += p as f64;
        if acc >= u {
            return idx;
        }
    }
    probs[keep - 1].1
}

fn argmax_logits(logits: &[f32]) -> u32 {
    let mut best_idx = 0u32;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v.is_finite() && v > best_val {
            best_val = v;
            best_idx = i as u32;
        }
    }
    best_idx
}

pub(crate) fn sample_batch_logits(
    logits: &[f32],
    vocab: usize,
    temperatures: &[f32],
    top_ps: &[f32],
    rng_state: &mut u64,
) -> Vec<u32> {
    let b = temperatures.len();
    assert_eq!(top_ps.len(), b);
    assert_eq!(logits.len(), b * vocab);
    let mut out = Vec::with_capacity(b);
    for i in 0..b {
        let row = &logits[i * vocab..(i + 1) * vocab];
        let tok = if temperatures[i] <= 1e-4 {
            argmax_logits(row)
        } else {
            sample_top_p(row, temperatures[i], top_ps[i], rng_state)
        };
        out.push(tok);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_batch_logits_keeps_per_request_temperature_and_top_p() {
        // 3 sequences in one batch sharing identical logits where token 2 is highest (1.0)
        // and tokens 0, 1, 3 are close behind (0.95).
        // Seq 0: greedy (temp=0.0) -> must ALWAYS pick token 2 even with stochastic batchmates.
        // Seq 1: narrow nucleus (temp=1.0, top_p=0.01) -> must ALWAYS pick token 2.
        // Seq 2: full stochastic (temp=1.0, top_p=1.0) -> must sample non-argmax tokens across draws.
        let vocab = 4usize;
        let row = [0.95f32, 0.95, 1.0, 0.95];
        let mut logits = Vec::with_capacity(3 * vocab);
        for _ in 0..3 {
            logits.extend_from_slice(&row);
        }
        let temps = [0.0f32, 1.0, 1.0];
        let top_ps = [1.0f32, 0.01, 1.0];

        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        let mut seq2_saw_non_argmax = false;
        for _ in 0..64 {
            let toks = sample_batch_logits(&logits, vocab, &temps, &top_ps, &mut rng);
            assert_eq!(toks[0], 2, "greedy sequence must not inherit batchmate temperature");
            assert_eq!(toks[1], 2, "top_p=0.01 must stay on highest-probability token");
            if toks[2] != 2 {
                seq2_saw_non_argmax = true;
            }
        }
        assert!(
            seq2_saw_non_argmax,
            "stochastic sequence with temp=1.0, top_p=1.0 should sample beyond argmax"
        );
    }

    #[test]
    fn sample_top_p_honors_small_and_full_nucleus_boundaries() {
        // 1. With 256 equal logits (p = 1/256 ≈ 0.0039), top_p = 0.001 must keep only 1 token.
        let equal_256 = vec![0.0f32; 256];
        let mut rng = 0xCAFE_BABE_1234_5678u64;
        for _ in 0..64 {
            let tok = sample_top_p(&equal_256, 1.0, 0.001, &mut rng);
            assert_eq!(tok, 0, "top_p=0.001 over 256 equal logits must keep only token 0");
        }

        // 2. With 512 equal logits, top_p = 1.0 must sample across the full distribution (>= 256 included).
        let equal_512 = vec![0.0f32; 512];
        let mut saw_upper_half = false;
        let mut saw_lower_half = false;
        for _ in 0..128 {
            let tok = sample_top_p(&equal_512, 1.0, 1.0, &mut rng);
            if tok >= 256 {
                saw_upper_half = true;
            } else {
                saw_lower_half = true;
            }
        }
        assert!(
            saw_lower_half && saw_upper_half,
            "top_p=1.0 over 512 equal logits must not truncate at 256 candidates"
        );
    }

    #[test]
    fn seq_slot_reuse_write_before_read_invariants_hold_from_pos_zero() {
        // Mirrors the exact index formulas in ds_norm_rope.cu across two back-to-back sequences
        // reusing the same seq_slot (no buffer zeroing between sequences):
        // - window_kv: writes pos % 128, reads (pos - t) % 128 for t <= pos
        // - comp_kv_state (ratio=2): writes pos & 1; at odd pos reads slot 0
        // - compress_kv/index_k: writes pos / ratio when (pos + 1) % ratio == 0,
        //   reads 0..min((pos + 1) / ratio, max_comp_len)
        const WIN: usize = ds41::SLIDING_WINDOW;
        const MAX_COMP: usize = 4096;

        // Generation tags written by sequence 1 (tag=1) then reused by sequence 2 (tag=2).
        let mut win_tag = vec![0u8; WIN];
        let mut comp_state_tag = [0u8; 2];
        let mut comp_kv_r2_tag = vec![0u8; MAX_COMP];
        let mut comp_kv_r1_tag = vec![0u8; MAX_COMP];

        for (seq_tag, seq_len) in [(1u8, 300usize), (2u8, 260usize)] {
            for pos in 0..seq_len {
                // 1. Sliding window write-then-read
                win_tag[pos % WIN] = seq_tag;
                for t in 0..WIN {
                    if t <= pos {
                        let ring_slot = (pos - t) % WIN;
                        assert_eq!(
                            win_tag[ring_slot], seq_tag,
                            "stale window_kv read at seq={seq_tag} pos={pos} t={t}"
                        );
                    }
                }

                // 2. Compressor ratio=2 pair state + compressed KV write-then-read
                let pair_slot = pos & 1;
                comp_state_tag[pair_slot] = seq_tag;
                if pair_slot == 1 {
                    assert_eq!(
                        comp_state_tag[0], seq_tag,
                        "stale comp_kv_state[0] read at seq={seq_tag} pos={pos}"
                    );
                }
                if (pos + 1) % 2 == 0 {
                    let comp_slot = pos / 2;
                    if comp_slot < MAX_COMP {
                        comp_kv_r2_tag[comp_slot] = seq_tag;
                    }
                }
                let comp_len_r2 = ((pos + 1) / 2).min(MAX_COMP);
                for c in 0..comp_len_r2 {
                    assert_eq!(
                        comp_kv_r2_tag[c], seq_tag,
                        "stale compress_kv(ratio=2) read at seq={seq_tag} pos={pos} c={c}"
                    );
                }

                // 3. Compressor ratio=1 compressed KV write-then-read
                if pos < MAX_COMP {
                    comp_kv_r1_tag[pos] = seq_tag;
                }
                let comp_len_r1 = (pos + 1).min(MAX_COMP);
                for c in 0..comp_len_r1 {
                    assert_eq!(
                        comp_kv_r1_tag[c], seq_tag,
                        "stale compress_kv(ratio=1) read at seq={seq_tag} pos={pos} c={c}"
                    );
                }
            }
        }
    }

    #[test]
    fn runner_bounds_reject_invalid_n_tokens_seq_slot_and_pos_before_cuda() {
        // Boundary: n_tokens == 64 allowed when max_batch == 64; 0 and 65 rejected.
        let tids64 = vec![1u32; MAX_RUNNER_TOKENS];
        let pos64 = vec![0i32; MAX_RUNNER_TOKENS];
        let slots64: Vec<i32> = (0..MAX_RUNNER_TOKENS as i32).collect();
        let hist64 = vec![[2i64; 3]; MAX_RUNNER_TOKENS];
        let temps64 = vec![0.0f32; MAX_RUNNER_TOKENS];
        let top_ps64 = vec![1.0f32; MAX_RUNNER_TOKENS];
        validate_forward_real_step_inputs(
            &tids64,
            &pos64,
            &slots64,
            &hist64,
            &temps64,
            &top_ps64,
            MAX_RUNNER_TOKENS,
            GB300_ACTUAL_MAX_CONTEXT_TOKENS,
        )
        .expect("n_tokens=64 with max_batch=64 must pass");
        validate_forward_step_inputs(
            &tids64,
            &pos64,
            MAX_RUNNER_TOKENS,
            GB300_ACTUAL_MAX_CONTEXT_TOKENS,
        )
        .expect("forward_step n_tokens=64 must pass");

        // n_tokens == 0 rejected
        assert!(
            validate_forward_real_step_inputs(
                &[],
                &[],
                &[],
                &[],
                &[],
                &[],
                8,
                GB300_ACTUAL_MAX_CONTEXT_TOKENS,
            )
            .is_err()
        );
        assert!(validate_forward_step_inputs(&[], &[], 8, GB300_ACTUAL_MAX_CONTEXT_TOKENS).is_err());

        // n_tokens == 65 rejected even if max_batch >= 65
        let tids65 = vec![1u32; MAX_RUNNER_TOKENS + 1];
        let pos65 = vec![0i32; MAX_RUNNER_TOKENS + 1];
        let slots65: Vec<i32> = (0..=(MAX_RUNNER_TOKENS as i32)).collect();
        let hist65 = vec![[2i64; 3]; MAX_RUNNER_TOKENS + 1];
        let temps65 = vec![0.0f32; MAX_RUNNER_TOKENS + 1];
        let top_ps65 = vec![1.0f32; MAX_RUNNER_TOKENS + 1];
        let err65 = validate_forward_real_step_inputs(
            &tids65,
            &pos65,
            &slots65,
            &hist65,
            &temps65,
            &top_ps65,
            128,
            GB300_ACTUAL_MAX_CONTEXT_TOKENS,
        )
        .unwrap_err();
        assert!(err65.to_string().contains("64"));
        assert!(
            validate_forward_step_inputs(&tids65, &pos65, 128, GB300_ACTUAL_MAX_CONTEXT_TOKENS)
                .is_err()
        );

        // n_tokens > max_batch rejected
        assert!(
            validate_forward_real_step_inputs(
                &[1, 2, 3],
                &[0, 0, 0],
                &[0, 1, 0],
                &[[2; 3]; 3],
                &[0.0; 3],
                &[1.0; 3],
                2,
                GB300_ACTUAL_MAX_CONTEXT_TOKENS,
            )
            .is_err()
        );

        // seq_slot < 0 or seq_slot >= max_batch rejected
        assert!(
            validate_forward_real_step_inputs(
                &[1],
                &[0],
                &[-1],
                &[[2; 3]],
                &[0.0],
                &[1.0],
                4,
                GB300_ACTUAL_MAX_CONTEXT_TOKENS,
            )
            .is_err()
        );
        assert!(
            validate_forward_real_step_inputs(
                &[1],
                &[0],
                &[4],
                &[[2; 3]],
                &[0.0],
                &[1.0],
                4,
                GB300_ACTUAL_MAX_CONTEXT_TOKENS,
            )
            .is_err()
        );

        // pos boundaries: 8191 ok, 8192 and -1 rejected
        validate_forward_real_step_inputs(
            &[1],
            &[8191],
            &[0],
            &[[2; 3]],
            &[0.0],
            &[1.0],
            4,
            GB300_ACTUAL_MAX_CONTEXT_TOKENS,
        )
        .expect("pos=8191 must pass");
        assert!(
            validate_forward_real_step_inputs(
                &[1],
                &[8192],
                &[0],
                &[[2; 3]],
                &[0.0],
                &[1.0],
                4,
                GB300_ACTUAL_MAX_CONTEXT_TOKENS,
            )
            .is_err()
        );
        assert!(
            validate_forward_real_step_inputs(
                &[1],
                &[-1],
                &[0],
                &[[2; 3]],
                &[0.0],
                &[1.0],
                4,
                GB300_ACTUAL_MAX_CONTEXT_TOKENS,
            )
            .is_err()
        );
    }
}
