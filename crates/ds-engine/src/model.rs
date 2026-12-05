//! DeepSeek-V4.1-Flash-1017 model execution on the server60 RTX 3090 rig.
//!
//! Device buffers hold activations and resident weights. Mapped pinned DDR4
//! holds GPU-accessible staging and compressed KV. Engram tables remain on NVMe.

use std::cell::{Cell, RefCell, RefMut};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use crate::metrics::{EngineMetrics, FlightPhase, FlightSubop};
pub use crate::router_audit::GgufRouterAudit;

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
use ds_config::{ds41, hw::DSPARK_STAGE_GPUS};
use ds_cuda::{
    CudaEvent, CudaGraphExec, CudaStream, DeviceBuf, PinnedArena, PinnedHostBuf, RigCluster,
    DsGgufType, check_cuda, ffi,
};
use ds_engram::{EngramHasher, EngramTableView, EngramTables};
use ds_weights::{DType, GgufWeightStore, TensorMeta};
use half::bf16;
use rayon::prelude::*;
use tracing::info;

/// Hard sm_86 kernel batch bound (`ARGMAX_MAX_M = 64` in `ds_moe.cu` and 64-entry
/// shared-memory grouping tables in `ds_moe.cu` / `ds_megakernel.cu` / `ds_cublaslt.cu`).
pub const MAX_RUNNER_TOKENS: usize = 64;

/// Maximum tokens per large-chunk prefill step (`PrefillScratch` sized up to M=8192 with graceful
/// HBM-checked fallback to 4096/2048/512, keeping >= 768 MiB reserve & >= 2x4 cold-staging banks!).
pub const PREFILL_MAX_M: usize = 8192;

/// Sub-strip token width for attention, Engram, shared expert, and cuBLASLt GEMMs inside
/// `forward_real_prefill_large` so strip buffers (`q_or_shared`, `act_fp8`, `HC_PARTIALS_CAP`,
/// `sub_out`, `gate_logits`) run at 1024 tokens (8 strips per M=8192 chunk -> higher cuBLASLt
/// MFU & 2x fewer launches) while routed MXFP4 `MoE` executes across the full `M <= 8192` chunk!
pub const PREFILL_ATTN_STRIP_M: usize = 8192;
/// Trailing token cap for `DSpark` KV seeding on large prefill chunks.
const PREFILL_DSPARK_TAIL_M: usize = 512;

/// The large MXFP4 prefill ring has space for a full strip and the preceding window.
const PREFILL_WIN_RING: usize =
    (PREFILL_ATTN_STRIP_M + ds41::SLIDING_WINDOW).next_multiple_of(WINDOW_RING_CAP);

/// Maximum cold pinned DDR4 experts staged per HBM ping-pong bank (`up to 3 ring banks x 16 experts`).
const PREFILL_STAGE_MAX_PER_BANK: usize = 16;
const PREFILL_STAGE_MAX_BANKS: usize = 3;
/// HBM safety headroom kept strictly free after `PrefillScratch` + cold staging for CUDA graphs/runtime.
const PREFILL_VRAM_RESERVE_BYTES: usize = ds_config::hw::VRAM_SAFETY_RESERVE_MIB * 1024 * 1024;

/// Sliding-window KV ring capacity for the legacy decode and draft paths.
pub const WINDOW_RING_CAP: usize = 256;

/// Even-pair compressor state ring capacity (`32` even pairs = `64` consecutive tokens).
/// Enables race-free causal multi-token compressor pooling and zero-cost `DSpark` rollback!
pub const COMP_STATE_RING: usize = 32;

/// Native per-request context window, including output tokens.
pub const RIG_ACTUAL_MAX_CONTEXT_TOKENS: usize = ds_config::hw::MAX_CONTEXT_TOKENS;

/// Build interleaved FP32 cosines and sines in GPU-mapped pinned memory.
fn precompute_yarn_cos_sin(
    rope_dim: usize,
    max_pos: usize,
    original_seq_len: usize,
    base: f32,
    factor: f32,
    beta_fast: f32,
    beta_slow: f32,
) -> Result<PinnedHostBuf<f32>> {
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

    let mut buf = PinnedHostBuf::<f32>::alloc(max_pos * rope_dim)?;
    buf.as_mut_slice()
        .par_chunks_exact_mut(rope_dim)
        .enumerate()
        .for_each(|(pos, row)| {
            for (freq, pair) in freqs.iter().zip(row.chunks_exact_mut(2)) {
                let theta = pos as f32 * freq;
                pair[0] = theta.cos();
                pair[1] = theta.sin();
            }
        });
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
        "runner forward_step n_tokens ({n_tokens}) exceeds sm_86 kernel bound ({MAX_RUNNER_TOKENS})"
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
        "runner forward_real_step n_tokens ({n_tokens}) exceeds sm_86 kernel bound ({MAX_RUNNER_TOKENS})"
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

/// Dense projection stored in its checkpoint encoding.
#[derive(Debug)]
pub struct ProjectionWeight {
    weight: DeviceBuf<u8>,
    scale: DeviceBuf<u8>,
    dtype: DType,
    n: i32,
    k: i32,
    row_bytes: usize,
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

enum EngramGateWeights {
    Folded(DeviceBuf<f32>),
    Separate {
        query: DeviceBuf<u16>,
        key: DeviceBuf<u16>,
    },
}

pub struct EngramLayerWeights {
    pub layer_hash_idx: usize,
    pub wkv: ProjectionWeight,
    gate: EngramGateWeights,
}

impl EngramLayerWeights {
    unsafe fn apply_gate(
        &self,
        hidden: *mut u16,
        kv: *const u16,
        rows: i32,
        stream: ffi::DsStream,
    ) -> i32 {
        let dim = ds41::HIDDEN_SIZE as i32;
        let hc = ds41::HC_MULT as i32;
        // SAFETY: The caller owns both activation ranges and the gate weights
        // were loaded on the same GPU with the model's HC and hidden dimensions.
        unsafe {
            match &self.gate {
                EngramGateWeights::Folded(weight) => ffi::ds_engram_gate_folded_f32(
                    hidden,
                    kv,
                    weight.as_ptr(),
                    rows,
                    dim,
                    hc,
                    ds41::RMS_NORM_EPS,
                    stream,
                ),
                EngramGateWeights::Separate { query, key } => ffi::ds_engram_gate_bf16(
                    hidden,
                    kv,
                    query.as_ptr(),
                    key.as_ptr(),
                    rows,
                    dim,
                    hc,
                    ds41::RMS_NORM_EPS,
                    stream,
                ),
            }
        }
    }
}

pub struct CompressorWeights {
    pub ratio: usize,                    // 2 for layers 2,8,14; 1 for layer 20
    pub kv_src_idx: usize,               // 0..3
    pub wkv: ProjectionWeight,           // [512, 5120]
    pub wgate: Option<ProjectionWeight>, // [512, 5120] BF16 (when ratio == 2)
    pub norm: DeviceBuf<u16>,            // [512] BF16
}

pub struct IndexerWeights {
    pub wq_b: ProjectionWeight,         // [4096, 1280] F8_E4M3
    pub weights_proj: DeviceBuf<u16>,   // [32, 5120] BF16
    pub wk: Option<DeviceBuf<u16>>,     // [128, 512] BF16 (owns_k layers 2,8,14,20)
    pub k_norm: Option<DeviceBuf<u16>>, // [128] BF16
    pub kv_src_idx: usize,              // 0..3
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
    pub wq_a_kv: ProjectionWeight, // Stacked [1792, 5120] = [wq_a(1280); wkv(512)] for ONE contention-free GEMM!
    pub q_norm: DeviceBuf<u16>,
    pub wq_b: ProjectionWeight,
    pub kv_norm: DeviceBuf<u16>,
    pub attn_sink: DeviceBuf<f32>,
    pub wo_a: ProjectionWeight,
    pub wo_b: ProjectionWeight,
    // MoE
    pub gate_weight: DeviceBuf<u16>, // [384, 5120] BF16
    pub gate_bias: DeviceBuf<f32>,   // [384] F32
    gate_bias_vl: Option<DeviceBuf<f32>>,
    pub shared_w2: ProjectionWeight,
    pub shared_w13: ProjectionWeight, // Stacked gate and up projections [4608, 5120].
    // ONE contiguous HBM slab + ONE contiguous mapped pinned DDR4 slab per layer (zero cudaMalloc fragmentation!)
    pub hbm_expert_slab: Option<DeviceBuf<u8>>,
    pub uva_expert_slab: Option<PinnedHostBuf<u8>>,
    pub n_routed_experts: usize,
    gguf_experts: Option<GgufExperts>,
    pub expert_ptr_table: DeviceBuf<ffi::DsMxfp4ExpertPtrs>,
    pub expert_hbm_mask: DeviceBuf<u64>, // 6 x u64 = 48B (384-bit HBM residency mask!)
    // Zero-stall 2-phase async DMA hot-swap residency state (immutable pinned DDR4 shadow backing!)
    pub hbm_ids: Vec<usize>,
    pub hbm_slot_of: Vec<i16>, // [n_routed_experts] >=0 if currently in HBM slot, -1 if in UVA
    pub uva_backing_slot: Vec<i16>, // [n_routed_experts] immutable pinned DDR4 slot for cold+shadow experts (-1 for unbacked hot)
    pub uva_next_spare_slot: usize, // next lazy spare UVA slot for on-demand evicted hot expert backing
    pub uva_total_slots: usize,     // total slots allocated in `uva_expert_slab` (cold + spare)
    pub hbm_mask_host: [u64; 6],
    pub uva_miss_hits: Vec<u16>,
    pub expert_activity: Vec<u16>,
    pub expert_last_seen: Vec<u32>,
    pub swap_floor_slot: usize,
    pub evict_cursor: usize,
}

/// Reusable GPU activation scratch buffers (allocated once at startup -> zero runtime `cudaMalloc`!).
pub struct ScratchBuffers {
    window_ring_cap: usize,
    pub max_batch: usize,
    pub h_hc: DeviceBuf<u16>,               // [B, 4, 5120]
    pub h_hc_alt: DeviceBuf<u16>,           // [B, 4, 5120]
    pub h_flat: DeviceBuf<u16>,             // [B, 5120]
    pub h_norm: DeviceBuf<u16>,             // [B, 5120]
    pub pre_mix: DeviceBuf<f32>,            // [B, 4]
    pub post_mix: DeviceBuf<f32>,           // [B, 4]
    pub comb_mix: DeviceBuf<f32>,           // [B, 16]
    pub next_pre_mix: DeviceBuf<f32>,       // [B, 4]
    pub qr: DeviceBuf<u16>,                 // [B, 1280]
    pub q: DeviceBuf<u16>,                  // [B, 64 * 512 = 32768]
    pub kv_cur: DeviceBuf<u16>,             // [B, 512]
    pub attn_out: DeviceBuf<u16>,           // [B, 32768]
    pub o_lora: DeviceBuf<u16>,             // [B, 8192]
    pub sub_out: DeviceBuf<u16>,            // [B, 5120]
    pub gate_logits: DeviceBuf<f32>,        // [B, 384]
    pub moe_weights: DeviceBuf<f32>,        // [B, 6] VRAM (zero PCIe round-trip!)
    pub moe_indices: DeviceBuf<i32>,        // [B, 6] VRAM (zero PCIe round-trip!)
    pub ffn_gate: DeviceBuf<u16>,           // [B, 4608] (holds stacked w13 output!)
    pub ffn_up: DeviceBuf<u16>,             // [B, 2304]
    pub ffn_act: DeviceBuf<u16>,            // [B, 2304]
    pub moe_act: DeviceBuf<u16>,            // [B, 6, 2304]
    pub sub_out_f32: DeviceBuf<f32>,        // [B, 5120]
    pub moe_w2_partial_f32: DeviceBuf<f32>, // [max_batch * 6, 5120] deterministic zero-atomic W2 partials
    pub moe_group_ws: DeviceBuf<i32>,// [4096]
    pub expert_out: DeviceBuf<u16>,  // [B, 5120]
    pub window_kv: DeviceBuf<u16>,   // [num_layers, max_batch, 128, 512]
    pub logits: DeviceBuf<f32>,      // [B, vocab]
    // GPU-mapped pinned host buffers (ZERO cudaMemcpyAsync per step!)
    pub out_ids: PinnedHostBuf<u32>,           // [B]
    pub d_sample_temps: PinnedHostBuf<f32>, // [B] on-GPU top-p/temperature sampler params (0 HBM)
    pub d_sample_top_ps: PinnedHostBuf<f32>, // [B]
    pub d_sample_rng_u: PinnedHostBuf<f32>, // [B]
    pub d_token_ids: PinnedHostBuf<u32>,    // [B]
    pub d_pos_ids: PinnedHostBuf<i32>,      // [B]
    pub d_init_pre: DeviceBuf<f32>,         // [B, 4]
    pub d_win_idxs: DeviceBuf<i32>,         // [B, 8]
    pub d_layer_uva_miss: PinnedHostBuf<i32>, // [num_layers * 8] mapped pinned DDR4 cold miss telemetry
    pub d_layer_used_mask: PinnedHostBuf<u64>, // [num_layers * 6] mapped 384-bit expert activity mask/layer
    // Real full-model inference KV, Engram, Compressor & Indexer buffers
    pub max_seq_len: usize,
    pub d_seq_slots: PinnedHostBuf<i32>,         // [B]
    pub d_active_topk_idxs: DeviceBuf<i32>,      // [B, 128 + 512 = 640]
    pub engram_emb_uva: [PinnedHostBuf<u16>; 2], // [B, 6144] x 2 (layers 1 & 14, pinned DDR4!)
    pub d_engram_ready: PinnedHostBuf<u32>,      // [2] mapped epoch flags for overlapped Engram
    pub d_engram_expected: PinnedHostBuf<u32>,   // [1] mapped expected epoch
    pub engram_kv_proj: DeviceBuf<u16>,          // [B, 25600]
    pub qr_norm: DeviceBuf<u16>,                 // [B, 1280]
    pub comp_kv_f32: DeviceBuf<f32>,             // [B, 512]
    pub comp_sc_f32: DeviceBuf<f32>,             // [B, 512]
    pub comp_latent: DeviceBuf<u16>,             // [B, 512]
    pub idx_k_raw_f32: DeviceBuf<f32>,           // [B, 128]
    pub idx_q_bf16: DeviceBuf<u16>,              // [B, 4096]
    pub idx_w_f32: DeviceBuf<f32>,               // [B, 32]
    pub idx_score_scratch: DeviceBuf<f32>,       // [B, max_seq_len] (64 MiB HBM at B=16, 1M)
    pub cand_block_scores: DeviceBuf<f32>,       // [B, max_seq_len / 8] (8 MiB HBM for Layer 20)
    pub cand_blocks: DeviceBuf<i32>,             // [B, 2048] (128 KiB HBM for Layers 24/28/32/36)
    pub compress_kv: Vec<PinnedHostBuf<u16>>, // 4 KV sources in mapped pinned DDR4: [B, max_comp_len[src], 512]
    pub compress_max_lens: [usize; 4],        // [524288, 524288, 524288, 1048576]
    // When present these hold the live index. The pinned arrays below stage snapshots.
    device_index_keys: Vec<DeviceBuf<u16>>,
    pub index_k: Vec<PinnedHostBuf<u16>>, // 4 owners in mapped pinned DDR4: [B, max_comp_len[src], 128]
    pub comp_kv_state: Vec<DeviceBuf<f32>>, // 3 ratio=2 sources: [B, 32, 512]
    pub comp_sc_state: Vec<DeviceBuf<f32>>, // 3 ratio=2 sources: [B, 32, 512]
}

#[derive(Clone, Copy)]
enum ScratchPlacement {
    SingleDevice,
    PipelineShared { window_rows: usize, device_index: bool },
    PipelineDevice { gpu: usize, prefill_rows: usize },
}

// A chunk scatters its KV before attending, so the ring must also hold
// one sliding window of older keys for the first token in the chunk.
const GGUF_MAX_STAGE_ROWS: usize = 4096;
const DSPARK_GPU: usize = DSPARK_STAGE_GPUS[ds41::NUM_MTP_LAYERS - 1];
const GGUF_HEAD_GPU: usize = ds_config::hw::NUM_GPUS - 1;

const fn dspark_layer_gpu(layer: usize) -> usize {
    DSPARK_STAGE_GPUS[layer]
}
#[cfg(test)]
const GGUF_WINDOW_RING_CAP: usize = ds41::SLIDING_WINDOW + 1024;
// Indexer strips share scratch without shrinking the per-token score range.
const GGUF_INDEXER_ROWS: usize = 64;
const GGUF_DEQUANT_ELEMS: usize = 4096 * 8192;
const CUDA_ERROR_NOT_SUPPORTED: i32 = 801;
const GGUF_DEFAULT_BF16_EXPERT_MIN_ROUTES: i32 = 64;
const GGUF_DEFAULT_BF16_MIN_ROWS: usize = 256;
const GGUF_TRIAL_BF16_MIN_ROWS: usize = 64;
const GGUF_DECODE_ROWS: usize = 8;
const GGUF_UPLOAD_CHUNK_BYTES: usize = 256 * 1024 * 1024;
// Whole-slab DMA is only worthwhile for a full prefill chunk.
const GGUF_COLD_SLAB_MIN_ROWS: usize = 1024;
// Leave room for graph instances, index-key mirror, and runtime allocations after packing experts.
const GGUF_EXPERT_RESERVE_BYTES: usize = 320 * 1024 * 1024;
const GGUF_GRAPH_HEADROOM_BYTES: usize = 32 * 1024 * 1024;
// Host-backed KV and index staging cover a 128K prefix. Remote device-backed
// index consumers reserve a full single-slot view before expert placement.
const GGUF_PREFILL_DEVICE_KV_CONTEXT: usize = 128 * 1024;
// CUDA rounds the expert slab and descriptor allocations up from their payload sizes.
const EXPERT_ALLOC_PADDING_BYTES: usize = 64 * 1024 * 1024;

#[derive(Clone, Copy)]
struct GgufPrefillLayout {
    stage_rows: usize,
    chunks: usize,
    wave_chunks: usize,
    adaptive: bool,
}

impl GgufPrefillLayout {
    fn from_env() -> Result<Self> {
        let pipeline = std::env::var_os("DS_GGUF_PIPELINE_PREFILL").as_deref()
            != Some(std::ffi::OsStr::new("0"));
        let (stage_rows, adaptive) = match std::env::var("DS_GGUF_PREFILL_STAGE_ROWS").as_deref() {
            Ok("256") => (256, false),
            Ok("512") => (512, false),
            Ok("1024") | Err(std::env::VarError::NotPresent) => (1024, false),
            Ok("2048") => (2048, false),
            Ok("4096") => (4096, false),
            Ok("adaptive") => (GGUF_MAX_STAGE_ROWS, true),
            _ => {
                bail!("DS_GGUF_PREFILL_STAGE_ROWS must be 256, 512, 1024, 2048, 4096, or adaptive")
            }
        };
        let wave_chunks = match std::env::var("DS_GGUF_PREFILL_WAVE_CHUNKS").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("1") => 1,
            Ok("4") if pipeline => 4,
            _ => bail!("DS_GGUF_PREFILL_WAVE_CHUNKS must be 1, or 4 with pipelined prefill"),
        };
        let chunks = if pipeline {
            match std::env::var("DS_GGUF_PREFILL_CHUNKS").as_deref() {
                Ok("1") => 1,
                Ok("2") => 2,
                Ok("4") => 4,
                Err(std::env::VarError::NotPresent) if stage_rows == 1024 && wave_chunks == 1 => 16,
                Err(std::env::VarError::NotPresent) => 4,
                Ok("16") => 16,
                Ok("32") => 32,
                Ok("64") => 64,
                Ok("128") => 128,
                _ => bail!("DS_GGUF_PREFILL_CHUNKS must be 1, 2, 4, 16, 32, 64, or 128"),
            }
        } else {
            1
        };
        ensure!(
            chunks <= 4 || (stage_rows == 1024 && !adaptive && wave_chunks == 1),
            "More than four prefill chunks require fixed 1,024-row stages and chunk-major execution"
        );
        Ok(Self {
            stage_rows,
            chunks,
            wave_chunks,
            adaptive,
        })
    }

    const fn batch_rows(self) -> usize {
        self.stage_rows * self.chunks * self.wave_chunks
    }

    fn device_kv_rows(self, gpu: usize) -> usize {
        if self.batch_rows() <= self.stage_rows {
            return 0;
        }
        let (_, end) = ds_config::hw::PIPELINE_LAYER_RANGES[gpu];
        let min_ratio = if end <= ds41::KV_SOURCE_LAYER_IDS[3] {
            2
        } else {
            1
        };
        GGUF_PREFILL_DEVICE_KV_CONTEXT / min_ratio
    }

    fn index_mirror_rows(self, gpu: usize, device_lens: Option<&[usize; 4]>) -> usize {
        let host_view_rows = self.device_kv_rows(gpu);
        let Some(lens) = device_lens else {
            return host_view_rows;
        };
        if host_view_rows == 0 {
            return 0;
        }
        // Local producers already own a full index. A remote consumer needs a
        // full single-slot view so long bulk prefills avoid uncached PCIe reads.
        ds41::INDEX_SOURCE_LAYER_IDS
            .into_iter()
            .filter(|&layer| ds_config::hw::layer_gpu_index(layer) == gpu)
            .filter_map(kv_source_for_layer)
            .filter(|&source| compressor_gpu(source) != gpu)
            .map(|source| lens[source])
            .max()
            .unwrap_or(0)
    }

    fn segment_rows(self, rows: usize) -> usize {
        if self.adaptive {
            (rows
                .div_ceil(self.chunks * self.wave_chunks)
                .next_power_of_two())
            .clamp(1024, self.stage_rows)
        } else {
            self.stage_rows
        }
    }

    fn segments(self, rows: usize) -> Vec<std::ops::Range<usize>> {
        let stage_rows = self.segment_rows(rows);
        let mut chunks: Vec<_> = (0..rows)
            .step_by(stage_rows)
            .map(|first| first..(first + stage_rows).min(rows))
            .collect();
        // Keep the whole DSpark seed window in the last stage's output.
        let len = chunks.len();
        if len > 1 && chunks[len - 1].len() < WINDOW_RING_CAP {
            let moved = WINDOW_RING_CAP - chunks[len - 1].len();
            chunks[len - 2].end -= moved;
            chunks[len - 1].start -= moved;
        }
        chunks
    }
}

// Each wave issues chunk c on stage g when wave = c + g.
fn prefill_chunk_for_stage(wave: usize, gpu: usize, chunks: usize) -> Option<usize> {
    wave.checked_sub(gpu).filter(|&chunk| chunk < chunks)
}

fn window_snapshot_covers(prefix_len: usize, snapshot_len: usize, ring_len: usize) -> bool {
    prefix_len.saturating_sub(ds41::SLIDING_WINDOW) >= snapshot_len.saturating_sub(ring_len)
}

const fn compressor_gpu(source: usize) -> usize {
    ds_config::hw::layer_gpu_index(ds41::KV_SOURCE_LAYER_IDS[source])
}

fn kv_source_for_layer(layer: usize) -> Option<usize> {
    ds41::KV_SOURCE_LAYER_IDS
        .iter()
        .rposition(|&producer| producer <= layer)
}

/// A ready decode row retains its KV slot until its last stage completes.
pub(crate) struct GgufDecodeRow {
    pub(crate) token: u32,
    pub(crate) position: i32,
    pub(crate) slot: usize,
    pub(crate) history: [i64; 3],
    pub(crate) temperature: f32,
    pub(crate) top_p: f32,
    pub(crate) rng_state: u64,
}

enum GgufMicrobatchPass {
    Decode,
    Verify,
}

struct GgufMicrobatch {
    rows: Vec<GgufDecodeRow>,
    next_engram: Vec<u16>,
}

const GGUF_MICROBATCH_ROWS: usize = 2;
const ENGRAM_ROW_ELEMS: usize = ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM;

type PeerTransfer = (
    *const std::ffi::c_void,
    *const std::ffi::c_void,
    *const std::ffi::c_void,
    usize,
);

struct GgufStageBuffers {
    token_ids: PinnedHostBuf<u32>,
    positions: PinnedHostBuf<i32>,
    slots: PinnedHostBuf<i32>,
    engram: PinnedHostBuf<u16>,
    hidden_rx: DeviceBuf<u16>,
    pre_mix_rx: DeviceBuf<f32>,
    topk_rx: DeviceBuf<i32>,
    candidates_rx: DeviceBuf<i32>,
}

impl GgufStageBuffers {
    fn alloc(gpu: usize) -> Result<Self> {
        let receive_rows = if gpu == 0 { 0 } else { GGUF_MICROBATCH_ROWS };
        Ok(Self {
            token_ids: PinnedHostBuf::alloc(GGUF_MICROBATCH_ROWS)?,
            positions: PinnedHostBuf::alloc(GGUF_MICROBATCH_ROWS)?,
            slots: PinnedHostBuf::alloc(GGUF_MICROBATCH_ROWS)?,
            engram: PinnedHostBuf::alloc(
                usize::from(gpu <= 1) * GGUF_MICROBATCH_ROWS * ENGRAM_ROW_ELEMS,
            )?,
            hidden_rx: DeviceBuf::alloc(receive_rows * ds41::HC_MULT * ds41::HIDDEN_SIZE)?,
            pre_mix_rx: DeviceBuf::alloc(receive_rows * ds41::HC_MULT)?,
            topk_rx: DeviceBuf::alloc(receive_rows * (ds41::SLIDING_WINDOW + ds41::INDEX_TOPK))?,
            candidates_rx: DeviceBuf::alloc(receive_rows * ds41::CANDIDATE_TOPK_BLOCKS)?,
        })
    }

    fn write_inputs(&self, rows: &[GgufDecodeRow], embeddings: &[u16]) {
        debug_assert!(rows.len() <= GGUF_MICROBATCH_ROWS);
        debug_assert!(embeddings.len() <= self.engram.len());
        // SAFETY: Every reader on this stage completed in the preceding tick.
        unsafe {
            for (i, row) in rows.iter().enumerate() {
                self.token_ids.as_ptr().cast_mut().add(i).write(row.token);
                self.positions
                    .as_ptr()
                    .cast_mut()
                    .add(i)
                    .write(row.position);
                self.slots.as_ptr().cast_mut().add(i).write(row.slot as i32);
            }
            std::ptr::copy_nonoverlapping(
                embeddings.as_ptr(),
                self.engram.as_ptr().cast_mut(),
                embeddings.len(),
            );
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
    }
}

struct GgufPrefillDma {
    ready: [CudaEvent; 2],
    consumed: [CudaEvent; 2],
}

impl GgufPrefillDma {
    fn new() -> Result<Self> {
        Ok(Self {
            ready: [CudaEvent::new()?, CudaEvent::new()?],
            consumed: [CudaEvent::new()?, CudaEvent::new()?],
        })
    }

    fn transfer(&self, stream: &CudaStream) -> ffi::DsGgufPrefillTransfer {
        ffi::DsGgufPrefillTransfer {
            stream: stream.raw(),
            ready: [self.ready[0].raw(), self.ready[1].raw()],
            consumed: [self.consumed[0].raw(), self.consumed[1].raw()],
        }
    }
}

struct GgufColdExpertBank {
    bytes: DeviceBuf<u8>,
    ready: CudaEvent,
    consumed: CudaEvent,
}

struct GgufColdExpertSlabs {
    banks: Vec<GgufColdExpertBank>,
    transfer: CudaStream,
}

impl GgufColdExpertSlabs {
    fn from_env() -> Result<usize> {
        match std::env::var("DS_GGUF_PREFILL_COLD_BANKS").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("0") => Ok(0),
            Ok("1") => Ok(1),
            Ok("2") => Ok(2),
            _ => bail!("DS_GGUF_PREFILL_COLD_BANKS must be 0, 1, or 2"),
        }
    }

    fn allocate(device: &RigCluster, count: usize, bytes: usize) -> Result<Self> {
        let transfer = device.create_stream_with_priority(false)?;
        let banks = (0..count)
            .map(|_| {
                Ok(GgufColdExpertBank {
                    bytes: DeviceBuf::alloc(bytes)?,
                    ready: CudaEvent::new()?,
                    consumed: CudaEvent::new()?,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self { banks, transfer })
    }

    fn bank(&self, lid: usize) -> &GgufColdExpertBank {
        &self.banks[lid % self.banks.len()]
    }

    fn enqueue_layer(&self, lid: usize, experts: &GgufExperts) -> Result<()> {
        let bank = self.bank(lid);
        // The transfer stream owns every write to the bank. Each wait binds
        // the latest consumption when issued, including across chunks.
        bank.consumed.wait_on(&self.transfer)?;
        if !experts.cold_host.is_empty() {
            // SAFETY: Placement reserved the full immutable slab. Both buffers
            // outlive DMA and the ready event orders the next reader.
            check_cuda(
                unsafe {
                    ffi::ds_cuda_memcpy_h2d(
                        bank.bytes.as_ptr().cast_mut().cast(),
                        experts.cold_host.as_ptr().cast(),
                        experts.cold_host.len(),
                        self.transfer.raw(),
                    )
                },
                "stage packed GGUF cold experts",
            )?;
        }
        bank.ready.record(&self.transfer)
    }

    fn enqueue_next(
        &self,
        lid: usize,
        first: usize,
        end: usize,
        layers: &[LayerWeights],
    ) -> Result<&GgufColdExpertBank> {
        let enqueue = |lid: usize| {
            let experts = layers[lid]
                .gguf_experts
                .as_ref()
                .context("cold expert staging requires native GGUF experts")?;
            self.enqueue_layer(lid, experts)
        };
        for copy_layer in cold_slab_copy_layers(lid, first, end, self.banks.len()) {
            enqueue(copy_layer)?;
        }
        Ok(self.bank(lid))
    }
}

fn cold_slab_copy_layers(
    lid: usize,
    first: usize,
    end: usize,
    banks: usize,
) -> std::ops::Range<usize> {
    let start = lid + usize::from(banks == 2 && lid != first);
    start..(lid + banks).min(end)
}

// Retain one chunk's cross-layer activations while the shared stage scratch
// processes other chunks in the same wave. KV and compressor state stay put.
struct GgufPrefillResidual {
    hidden: DeviceBuf<u16>,
    norm: DeviceBuf<u16>,
    pre_mix: DeviceBuf<f32>,
    topk: DeviceBuf<i32>,
    candidates: DeviceBuf<i32>,
}

impl GgufPrefillResidual {
    fn allocate(gpu: usize, rows: usize) -> Result<Self> {
        let (_, end) = ds_config::hw::PIPELINE_LAYER_RANGES[gpu];
        Ok(Self {
            hidden: DeviceBuf::alloc(rows * ds41::HC_MULT * ds41::HIDDEN_SIZE)?,
            norm: DeviceBuf::alloc(rows * ds41::HIDDEN_SIZE)?,
            pre_mix: DeviceBuf::alloc(rows * ds41::HC_MULT)?,
            topk: DeviceBuf::alloc(rows * (ds41::SLIDING_WINDOW + ds41::INDEX_TOPK))?,
            candidates: DeviceBuf::alloc(
                rows * usize::from(end > ds41::CANDIDATE_SOURCE_LAYER_ID)
                    * ds41::CANDIDATE_TOPK_BLOCKS,
            )?,
        })
    }

    fn buffers(&self) -> GgufPrefillResidualBuffers<'_> {
        GgufPrefillResidualBuffers {
            hidden: &self.hidden,
            norm: &self.norm,
            pre_mix: &self.pre_mix,
            topk: &self.topk,
            candidates: &self.candidates,
        }
    }
}

struct GgufPrefillResidualBuffers<'a> {
    hidden: &'a DeviceBuf<u16>,
    norm: &'a DeviceBuf<u16>,
    pre_mix: &'a DeviceBuf<f32>,
    topk: &'a DeviceBuf<i32>,
    candidates: &'a DeviceBuf<i32>,
}

impl<'a> GgufPrefillResidualBuffers<'a> {
    fn stage(scratch: &'a ScratchBuffers) -> Self {
        Self {
            hidden: &scratch.h_hc,
            norm: &scratch.h_norm,
            pre_mix: &scratch.pre_mix,
            topk: &scratch.d_active_topk_idxs,
            candidates: &scratch.cand_blocks,
        }
    }

    fn copy_from(
        &self,
        src: &Self,
        rows: usize,
        leading_layer: usize,
        within_stage: bool,
        copy: impl Fn(*mut std::ffi::c_void, *const std::ffi::c_void, usize) -> Result<()>,
    ) -> Result<()> {
        copy(
            self.hidden.as_ptr().cast_mut().cast(),
            src.hidden.as_ptr().cast(),
            rows * ds41::HC_MULT * ds41::HIDDEN_SIZE * size_of::<u16>(),
        )?;
        if within_stage {
            copy(
                self.norm.as_ptr().cast_mut().cast(),
                src.norm.as_ptr().cast(),
                rows * ds41::HIDDEN_SIZE * size_of::<u16>(),
            )?;
        }
        copy(
            self.pre_mix.as_ptr().cast_mut().cast(),
            src.pre_mix.as_ptr().cast(),
            rows * ds41::HC_MULT * size_of::<f32>(),
        )?;
        copy(
            self.topk.as_ptr().cast_mut().cast(),
            src.topk.as_ptr().cast(),
            rows * (ds41::SLIDING_WINDOW + ds41::INDEX_TOPK) * size_of::<i32>(),
        )?;
        if leading_layer > ds41::CANDIDATE_SOURCE_LAYER_ID {
            copy(
                self.candidates.as_ptr().cast_mut().cast(),
                src.candidates.as_ptr().cast(),
                rows * ds41::CANDIDATE_TOPK_BLOCKS * size_of::<i32>(),
            )?;
        }
        Ok(())
    }
}

struct PrefillIndexKeyMirror {
    keys: DeviceBuf<u16>,
    zero_slots: DeviceBuf<i32>,
}

#[derive(Default)]
struct PrefillKvViews {
    compressed_kv: Option<(usize, usize)>,
    index_keys: Option<(usize, usize)>,
}

struct PrefillChunk<'a> {
    offset: usize,
    kv_views: &'a mut PrefillKvViews,
}

struct DecodeSelectedValues {
    values: DeviceBuf<u16>,
    indices: DeviceBuf<i32>,
}

struct GpuExecCtx {
    peer_rows: Option<peer_rows::PeerRows>,
    selected_values: Option<DecodeSelectedValues>,
    live_transfer: Option<CudaStream>,
    scratch: ScratchBuffers,
    prefill_compressed_kv: DeviceBuf<u16>,
    prefill_index_keys: Option<PrefillIndexKeyMirror>,
    microbatch: GgufStageBuffers,
    dequant_bf16_scratch: DeviceBuf<u16>,
    moe_route_plan: DeviceBuf<i32>,
    moe_busy_groups: PinnedHostBuf<u32>,
    prefill_dma: Option<GgufPrefillDma>,
    cold_expert_slabs: Option<GgufColdExpertSlabs>,
    prefill_residuals: Vec<GgufPrefillResidual>,
    stream: CudaStream,
    aux_stream: CudaStream,
    ev_handoff: CudaEvent,
    ev_prefill_received: CudaEvent,
    ev_fork_attn: CudaEvent,
    ev_join_kv: CudaEvent,
    ev_join_attn: CudaEvent,
    ev_fork_ffn: CudaEvent,
    ev_fork_shared: CudaEvent,
    ev_join_ffn: CudaEvent,
}

impl GpuExecCtx {
    fn new(
        device: &RigCluster,
        gpu: usize,
        max_batch: usize,
        prefill: GgufPrefillLayout,
    ) -> Result<Self> {
        device.set_device(gpu)?;
        // The CUDA implementation keeps a cuBLASLt context per device ordinal.
        check_cuda(unsafe { ffi::ds_cublaslt_init() }, "cublaslt_init")?;
        let stream = device.create_stream_with_priority(true)?;
        let (first, end) = ds_config::hw::PIPELINE_LAYER_RANGES[gpu];
        let mut scratch = ScratchBuffers::alloc_for_device(
            end - first,
            max_batch,
            prefill.stage_rows,
            if end == ds41::NUM_HIDDEN_LAYERS {
                ds41::VOCAB_SIZE
            } else {
                0
            },
            ScratchPlacement::PipelineDevice {
                gpu,
                prefill_rows: prefill.batch_rows(),
            },
        )?;
        {
            let init_pre: Vec<_> = (0..prefill.stage_rows)
                .flat_map(|_| [1.0f32, 0.0, 0.0, 0.0])
                .collect();
            scratch.d_init_pre.copy_from_host(&init_pre, &stream)?;
            stream.sync()?;
        }
        scratch.window_kv.zero_async(&stream)?;
        for state in scratch
            .comp_kv_state
            .iter_mut()
            .chain(&mut scratch.comp_sc_state)
        {
            state.zero_async(&stream)?;
        }
        stream.sync()?;
        let prefill_kv_rows =
            if std::env::var_os("DS_GGUF_PREFILL_KV_DEVICE").as_deref() != Some("0".as_ref()) {
                prefill.device_kv_rows(gpu)
            } else {
                0
            };
        Ok(Self {
            peer_rows: None,
            selected_values: None,
            live_transfer: gguf_bool_env("DS_GGUF_LIVE_EXPERTS")?
                .unwrap_or(true)
                .then(|| device.create_stream_with_priority(false))
                .transpose()?,
            scratch,
            prefill_compressed_kv: DeviceBuf::alloc(prefill_kv_rows * ds41::HEAD_DIM)?,
            prefill_index_keys: None,
            microbatch: GgufStageBuffers::alloc(gpu)?,
            dequant_bf16_scratch: DeviceBuf::alloc(GGUF_DEQUANT_ELEMS)?,
            moe_route_plan: DeviceBuf::alloc(unsafe {
                ffi::ds_gguf_moe_route_plan_elems(
                    prefill.stage_rows as i32,
                    ds41::NUM_EXPERTS_PER_TOK as i32,
                    ds41::N_ROUTED_EXPERTS as i32,
                )
            })?,
            moe_busy_groups: PinnedHostBuf::alloc(ds41::N_ROUTED_EXPERTS)?,
            // Mapped expert weights pass the serial/pipeline logit gate.
            prefill_dma: (std::env::var_os("DS_GGUF_PREFILL_DMA").as_deref()
                == Some(std::ffi::OsStr::new("1")))
            .then(GgufPrefillDma::new)
            .transpose()?,
            cold_expert_slabs: None,
            prefill_residuals: (0..prefill.wave_chunks)
                .filter(|_| prefill.wave_chunks > 1)
                .map(|_| GgufPrefillResidual::allocate(gpu, prefill.stage_rows))
                .collect::<Result<_>>()?,
            stream,
            aux_stream: device.create_stream_with_priority(false)?,
            ev_handoff: CudaEvent::new()?,
            ev_prefill_received: CudaEvent::new()?,
            ev_fork_attn: CudaEvent::new()?,
            ev_join_kv: CudaEvent::new()?,
            ev_join_attn: CudaEvent::new()?,
            ev_fork_ffn: CudaEvent::new()?,
            ev_fork_shared: CudaEvent::new()?,
            ev_join_ffn: CudaEvent::new()?,
        })
    }
}

struct GgufEngramBuffers {
    embeddings: [PinnedHostBuf<u16>; 2],
    ready: PinnedHostBuf<u32>,
    chunk_ready: bool,
    stage_input: bool,
}

impl GgufEngramBuffers {
    fn ready_for_row(&self, first_row: usize) -> *mut u32 {
        // Pipeline segments use their actual row offsets, including a
        // shortened penultimate segment when the last one needs draft rows.
        let row = if self.chunk_ready { first_row } else { 0 };
        self.ready.as_ptr().cast_mut().wrapping_add(2 * row)
    }
}

struct GgufEngramJob {
    epoch: u32,
    tokens: Vec<u32>,
    histories: Vec<[i64; 3]>,
    segments: Option<Vec<std::ops::Range<usize>>>,
}

struct GgufEngramFailureFlags<'a> {
    buffers: &'a GgufEngramBuffers,
    epoch: u32,
    pending: &'a [std::ops::Range<usize>],
}

impl Drop for GgufEngramFailureFlags<'_> {
    fn drop(&mut self) {
        // Release waiters so the runner can drain a failed pass before
        // reporting it. Successful gathers advance past their segments.
        for rows in self.pending {
            let ready = self.buffers.ready_for_row(rows.start);
            // SAFETY: These are the two aligned flags for this segment.
            unsafe {
                uva_store_release(ready, self.epoch);
                uva_store_release(ready.add(1), self.epoch);
            }
        }
    }
}

/// One job at a time. The runner drains both the GPU and worker before
/// starting another job, so mapped destinations are never read during reuse.
struct GgufEngramWorker {
    buffers: Arc<GgufEngramBuffers>,
    send: Option<mpsc::SyncSender<GgufEngramJob>>,
    completed: mpsc::Receiver<Result<()>>,
    thread: Option<JoinHandle<()>>,
}

impl GgufEngramWorker {
    fn start(store: Arc<GgufWeightStore>, hasher: Arc<EngramHasher>, rows: usize) -> Result<Self> {
        let elems = rows * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM;
        let chunk_ready = gguf_bool_env("DS_GGUF_CHUNK_ENGRAM")?.unwrap_or(true);
        let buffers = Arc::new(GgufEngramBuffers {
            embeddings: [PinnedHostBuf::alloc(elems)?, PinnedHostBuf::alloc(elems)?],
            ready: PinnedHostBuf::alloc(if chunk_ready { 2 * rows } else { 2 })?,
            chunk_ready,
            stage_input: gguf_bool_env("DS_GGUF_ENGRAM_DEVICE_INPUT")?.unwrap_or(true),
        });
        let (send, jobs) = mpsc::sync_channel::<GgufEngramJob>(1);
        let (complete, completed) = mpsc::sync_channel(1);
        let destinations = Arc::clone(&buffers);
        let thread = thread::Builder::new()
            .name("gguf-engram".into())
            .spawn(move || {
                let tables = EngramTables::from_store(&store).map(EngramTables::with_row_caches);
                while let Ok(job) = jobs.recv() {
                    let result = Self::gather(&job, &destinations, tables.as_ref(), &hasher);
                    if complete.send(result).is_err() {
                        break;
                    }
                }
            })?;
        Ok(Self {
            buffers,
            send: Some(send),
            completed,
            thread: Some(thread),
        })
    }

    fn gather(
        job: &GgufEngramJob,
        buffers: &GgufEngramBuffers,
        tables: Result<&EngramTables<'_>, &anyhow::Error>,
        hasher: &EngramHasher,
    ) -> Result<()> {
        let full_pass = 0..job.tokens.len();
        let segments = job
            .segments
            .as_deref()
            .unwrap_or(std::slice::from_ref(&full_pass));
        let mut failed = GgufEngramFailureFlags {
            buffers,
            epoch: job.epoch,
            pending: segments,
        };
        let tables =
            tables.map_err(|err| anyhow::anyhow!("resolve GGUF Engram tables: {err:#}"))?;
        while let Some((rows, remaining)) = failed.pending.split_first() {
            let offset = rows.start * ENGRAM_ROW_ELEMS;
            let elems = rows.len() * ENGRAM_ROW_ELEMS;
            let ready = buffers.ready_for_row(rows.start);
            for (layer, table) in tables.tables.iter().enumerate() {
                // SAFETY: The worker owns these disjoint mapped ranges.
                // Readers acquire the segment flag after this borrow ends.
                let out = unsafe {
                    std::slice::from_raw_parts_mut(
                        buffers.embeddings[layer]
                            .as_ptr()
                            .add(offset)
                            .cast_mut()
                            .cast::<bf16>(),
                        elems,
                    )
                };
                hasher.hash_and_gather_table_bf16(
                    layer,
                    &job.tokens[rows.clone()],
                    &job.histories[rows.clone()],
                    table,
                    out,
                )?;
                // SAFETY: The aligned flag belongs to this segment and layer.
                unsafe { uva_store_release(ready.add(layer), job.epoch) };
            }
            failed.pending = remaining;
        }
        Ok(())
    }

    fn submit(
        &self,
        epoch: u32,
        tokens: &[u32],
        histories: &[[i64; 3]],
        segments: Option<&[std::ops::Range<usize>]>,
    ) -> Result<()> {
        self.send
            .as_ref()
            .context("GGUF Engram worker stopped")?
            .send(GgufEngramJob {
                epoch,
                tokens: tokens.to_vec(),
                histories: histories.to_vec(),
                segments: segments
                    .filter(|_| self.buffers.chunk_ready)
                    .map(<[_]>::to_vec),
            })
            .map_err(|_| anyhow::anyhow!("GGUF Engram worker stopped"))
    }

    fn finish(&self) -> Result<()> {
        self.completed
            .recv()
            .context("GGUF Engram worker stopped before completing its gather")?
    }
}

impl Drop for GgufEngramWorker {
    fn drop(&mut self) {
        drop(self.send.take());
        if let Some(thread) = self.thread.take()
            && thread.join().is_err()
        {
            tracing::error!("GGUF Engram worker panicked");
        }
    }
}

// The normal CUDA events disable timing. These runtime calls are used only
// for the opt-in profile, which needs timing enabled on same-device event pairs.
unsafe extern "C" {
    fn cudaEventCreate(event: *mut ffi::DsEvent) -> i32;
    fn cudaEventElapsedTime(ms: *mut f32, start: ffi::DsEvent, end: ffi::DsEvent) -> i32;
}

struct GgufTimingEvent(ffi::DsEvent);

// SAFETY: The runtime supports moving CUDA events between host threads.
// Each event has one owner and is recorded and queried on its stream's device.
unsafe impl Send for GgufTimingEvent {}

impl GgufTimingEvent {
    fn record(stream: &CudaStream) -> Result<Self> {
        let mut raw = std::ptr::null_mut();
        // SAFETY: CUDA initializes the handle on the stream's current device.
        check_cuda(
            unsafe { cudaEventCreate(&raw mut raw) },
            "create GGUF timing event",
        )?;
        let event = Self(raw);
        check_cuda(
            unsafe { ffi::ds_cuda_event_record(event.0, stream.raw()) },
            "record GGUF timing event",
        )?;
        Ok(event)
    }

    fn elapsed_ms(&self, end: &Self) -> Result<f32> {
        let mut ms = 0.0;
        // SAFETY: Both timing events were recorded on the same device and all
        // profiling work is complete when the runner requests elapsed time.
        check_cuda(
            unsafe { cudaEventElapsedTime(&raw mut ms, self.0, end.0) },
            "read GGUF event duration",
        )?;
        Ok(ms)
    }
}

impl Drop for GgufTimingEvent {
    fn drop(&mut self) {
        // SAFETY: This is the uniquely owned CUDA event handle.
        unsafe { ffi::ds_cuda_event_destroy(self.0) };
    }
}

#[derive(Clone, Copy)]
enum GgufProfilePhase {
    Total,
    Dense,
    Attention,
    SharedFfn,
    RoutedMoe,
    EngramWait,
    PeerCopy,
    Sample,
    Indexer,
    EngramProjection,
}

impl GgufProfilePhase {
    const NAMES: [&str; 10] = [
        "total",
        "dense_attn_norms_hc",
        "sparse_mla",
        "shared_ffn",
        "routed_moe",
        "engram_wait",
        "p2p_handoff",
        "lm_head_sample",
        "indexer_score_topk_in_dense",
        "engram_projection_in_dense",
    ];
}

struct GgufProfileSpan {
    gpu: usize,
    phase: GgufProfilePhase,
    start: GgufTimingEvent,
    end: GgufTimingEvent,
}

struct GgufStepProfile {
    rows: usize,
    spans: Mutex<Vec<GgufProfileSpan>>,
    routes: PinnedHostBuf<i32>,
}

impl GgufStepProfile {
    fn new(rows: usize) -> Result<Self> {
        Ok(Self {
            rows,
            spans: Mutex::new(Vec::new()),
            routes: PinnedHostBuf::alloc(
                rows * ds41::NUM_EXPERTS_PER_TOK * ds41::NUM_HIDDEN_LAYERS,
            )?,
        })
    }

    fn start(profile: Option<&Self>, stream: &CudaStream) -> Result<Option<GgufTimingEvent>> {
        profile.map(|_| GgufTimingEvent::record(stream)).transpose()
    }

    fn finish(
        profile: Option<&Self>,
        start: Option<GgufTimingEvent>,
        phase: GgufProfilePhase,
        stream: &CudaStream,
    ) -> Result<()> {
        if let Some((profile, start)) = profile.zip(start) {
            profile
                .spans
                .lock()
                .map_err(|_| anyhow::anyhow!("GGUF profile lock poisoned"))?
                .push(GgufProfileSpan {
                    gpu: stream.device_id() as usize,
                    phase,
                    start,
                    end: GgufTimingEvent::record(stream)?,
                });
        }
        Ok(())
    }

    fn copy_routes(
        &self,
        layer: usize,
        scratch: &ScratchBuffers,
        stream: &CudaStream,
    ) -> Result<()> {
        let count = self.rows * ds41::NUM_EXPERTS_PER_TOK;
        // SAFETY: Each copy writes a disjoint layer range in mapped storage.
        // The runner drains the pipeline before accessing the host slice.
        check_cuda(
            unsafe {
                ffi::ds_cuda_memcpy_d2h(
                    self.routes.as_ptr().add(layer * count).cast_mut().cast(),
                    scratch.moe_indices.as_ptr().cast(),
                    count * size_of::<i32>(),
                    stream.raw(),
                )
            },
            "copy GGUF profile routes",
        )
    }

    fn report(&self, layers: &[LayerWeights], device: &RigCluster, decode: bool) -> Result<()> {
        let count = self.rows * ds41::NUM_EXPERTS_PER_TOK;
        let mut hits = 0;
        for (layer, ids) in layers
            .iter()
            .zip(self.routes.as_slice().chunks_exact(count))
        {
            let experts = layer
                .gguf_experts
                .as_ref()
                .context("GGUF profile needs resident map")?;
            for &id in ids {
                let is_resident = experts
                    .resident
                    .get(id as usize)
                    .context("invalid expert ID in GGUF profile")?;
                let hit = if let Some(live) = experts.live.as_ref().filter(|_| {
                    (decode && self.rows <= GGUF_DECODE_ROWS)
                        || (!decode && experts.staged_table.is_none())
                }) {
                    live.resident(id as usize)?
                } else {
                    *is_resident
                };
                hits += usize::from(hit);
            }
        }
        let spans = self
            .spans
            .lock()
            .map_err(|_| anyhow::anyhow!("GGUF profile lock poisoned"))?;
        let routes = self.routes.len();
        eprintln!(
            "DS_PROFILE_STEP rows={} vram_hits={hits}/{routes} ({:.2}%)",
            self.rows,
            100.0 * hits as f64 / routes as f64,
        );
        for gpu in 0..ds_config::hw::NUM_GPUS {
            device.set_device(gpu)?;
            let mut times = [0.0f32; GgufProfilePhase::NAMES.len()];
            for span in spans.iter().filter(|span| span.gpu == gpu) {
                times[span.phase as usize] += span.start.elapsed_ms(&span.end)?;
            }
            times[GgufProfilePhase::Total as usize] += times[GgufProfilePhase::Sample as usize];
            let durations = GgufProfilePhase::NAMES
                .iter()
                .zip(times)
                .map(|(name, time)| format!("{name}={time:.3}"))
                .collect::<Vec<_>>()
                .join(" ");
            eprintln!("DS_PROFILE_STEP gpu{gpu} {durations} ms");
        }
        Ok(())
    }
}

enum GgufDecodeGraph {
    Cold,
    Warm,
    Captured(CudaGraphExec),
}

impl GgufDecodeGraph {
    fn enqueue(
        &mut self,
        stream: &CudaStream,
        record: impl FnOnce(&CudaStream) -> Result<()>,
    ) -> Result<()> {
        match self {
            Self::Cold => {
                // Some kernels allocate per-device workspace on first use.
                record(stream)?;
                *self = Self::Warm;
            }
            Self::Warm => {
                let graph = CudaGraphExec::capture(stream, record)?;
                graph.launch(stream)?;
                *self = Self::Captured(graph);
            }
            Self::Captured(graph) => graph.launch(stream)?,
        }
        Ok(())
    }
}

struct GgufEmbedding {
    packed: PinnedHostBuf<u8>,
    format: DsGgufType,
}

impl GgufEmbedding {
    fn load(store: &GgufWeightStore) -> Result<Self> {
        let meta = tensor_meta(store, "embed.weight")?;
        let format = gguf_format(meta.dtype).context("unsupported GGUF embedding")?;
        // A decode reads a few rows. Keep the packed table mapped so GPU 0 can
        // spend its VRAM on routed experts touched by every layer.
        let packed = PinnedHostBuf::from_slice(store.tensor_bytes("embed.weight")?)?;
        Ok(Self { packed, format })
    }
}

/// Buffers and weights used by a layer recorder. A prefill worker only
/// enqueues layers on its own device. Request, graph, and cache state stays
/// on the scheduler thread.
struct LayerExecution<'a> {
    prefill: bool,
    gguf_gpus: Option<&'a [GpuExecCtx; ds_config::hw::NUM_GPUS]>,
    router_audit: Option<&'a GgufRouterAudit>,
    bf16_expert_prefill: GgufBf16ExpertPrefill,
    attention_matmul: GgufMatmul,
    shared_matmul: GgufMatmul,
    routed_matmul: GgufMatmul,
    gguf_embed: Option<&'a GgufEmbedding>,
    gguf_engram: Option<&'a GgufEngramBuffers>,
    scratch: &'a ScratchBuffers,
    layers: &'a [LayerWeights],
    aux_stream: &'a CudaStream,
    ev_fork_attn: &'a CudaEvent,
    ev_join_kv: &'a CudaEvent,
    ev_join_attn: &'a CudaEvent,
    ev_fork_ffn: &'a CudaEvent,
    ev_fork_shared: &'a CudaEvent,
    ev_join_ffn: &'a CudaEvent,
    embed_weight: Option<&'a PinnedHostBuf<u16>>,
    final_norm: &'a DeviceBuf<u16>,
    head_weight: Option<&'a DeviceBuf<u16>>,
    dspark: Option<&'a DsparkState>,
    dfly2_capture: Option<&'a dfly2::TargetCapture>,
    rope_cos_sin: &'a PinnedHostBuf<f32>,
    rope_cos_sin_sw: &'a PinnedHostBuf<f32>,
    legacy_engram: bool,
}

/// Activation precision for native GGUF backbone projections.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GgufActivationMode {
    /// Use q8_1 INT8 Tensor Cores during prompt prefill.
    pub prefill: bool,
    /// Use q8_1 DP4A during generation and speculative verification.
    pub decode: bool,
}

fn gguf_bool_env(name: &str) -> Result<Option<bool>> {
    match std::env::var(name).as_deref() {
        Ok("0") => Ok(Some(false)),
        Ok("1") => Ok(Some(true)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        _ => bail!("{name} must be 0 or 1"),
    }
}

#[derive(Clone, Copy, Default)]
struct GgufBf16ExpertPrefill {
    min_rows: usize,
    min_routes: i32,
}

impl GgufBf16ExpertPrefill {
    fn from_env(exact_reference: bool) -> Result<Self> {
        if exact_reference {
            return Ok(Self::default());
        }
        match std::env::var("DS_GGUF_BF16_EXPERT_MIN_ROUTES") {
            Ok(value) => {
                let min_routes = value
                    .parse::<i32>()
                    .context("invalid DS_GGUF_BF16_EXPERT_MIN_ROUTES")?;
                ensure!(
                    min_routes == 0 || (4..=512).contains(&min_routes),
                    "DS_GGUF_BF16_EXPERT_MIN_ROUTES must be 0 or between 4 and 512"
                );
                Ok(Self {
                    min_rows: GGUF_TRIAL_BF16_MIN_ROWS,
                    min_routes,
                })
            }
            Err(std::env::VarError::NotPresent) => Ok(Self {
                min_rows: GGUF_DEFAULT_BF16_MIN_ROWS,
                min_routes: GGUF_DEFAULT_BF16_EXPERT_MIN_ROUTES,
            }),
            Err(error) => Err(error).context("invalid DS_GGUF_BF16_EXPERT_MIN_ROUTES"),
        }
    }

    fn minimum_routes(self, rows: usize) -> i32 {
        if rows >= self.min_rows { self.min_routes } else { 0 }
    }
}

impl GgufActivationMode {
    fn from_env() -> Result<Self> {
        if gguf_bool_env("DS_GGUF_EXACT_REF")? == Some(true) {
            return Ok(Self::default());
        }
        let both = gguf_bool_env("DS_GGUF_Q8_ACT")?.unwrap_or(false);
        Ok(Self {
            prefill: gguf_bool_env("DS_GGUF_Q8_PREFILL")?.unwrap_or(both),
            decode: gguf_bool_env("DS_GGUF_Q8_DECODE")?.unwrap_or(both),
        })
    }

    fn kernel(self, prefill: bool) -> GgufMatmul {
        match (prefill, self.prefill, self.decode) {
            (true, true, _) => GgufMatmul::Q8Mma,
            (false, _, true) => GgufMatmul::Q8Dp4a,
            _ => GgufMatmul::Native,
        }
    }
}

#[derive(Clone, Copy)]
struct GgufQ8Projections {
    attention: bool,
    shared: bool,
    routed: bool,
}

impl GgufQ8Projections {
    fn from_env() -> Result<Self> {
        Ok(Self {
            attention: gguf_bool_env("DS_GGUF_Q8_ATTENTION")?.unwrap_or(true),
            shared: gguf_bool_env("DS_GGUF_Q8_SHARED")?.unwrap_or(true),
            routed: gguf_bool_env("DS_GGUF_Q8_ROUTED")?.unwrap_or(true),
        })
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum GgufMatmul {
    Native,
    Bf16Weights(usize),
    Q8Mma,
    Q8Dp4a,
}

impl GgufMatmul {
    fn stages_bf16_weights(self, rows: i32) -> bool {
        matches!(self, Self::Bf16Weights(min_rows) if rows >= min_rows as i32)
    }

    fn supports(
        self,
        format: DsGgufType,
        activation_elems: usize,
        scratch: &DeviceBuf<u16>,
    ) -> bool {
        const Q8_BLOCK_BYTES: usize = 40;
        matches!(self, Self::Q8Mma | Self::Q8Dp4a)
            && format != DsGgufType::MXFP4
            && (activation_elems / 32) * Q8_BLOCK_BYTES <= scratch.len() * size_of::<u16>()
    }

    fn tensor(self) -> i32 {
        i32::from(self == Self::Q8Mma)
    }

    fn enabled(self, enabled: bool) -> Self {
        if enabled { self } else { Self::Native }
    }
}

struct GgufPipeline {
    decode_graphs: RefCell<[[GgufDecodeGraph; GGUF_DECODE_ROWS]; ds_config::hw::NUM_GPUS]>,
    microbatch_graphs: RefCell<[[GgufDecodeGraph; GGUF_MICROBATCH_ROWS]; ds_config::hw::NUM_GPUS]>,
    greedy_head_graphs: RefCell<[GgufDecodeGraph; GGUF_DECODE_ROWS]>,
    engram: GgufEngramWorker,
    prefetch_draft_engram: bool,
    pipeline_verify: bool,
    pair_verify: Option<bool>,
    profile_batches: Option<Cell<[bool; GGUF_DECODE_ROWS]>>,
    profile_prefill: Cell<bool>,
    prefill: GgufPrefillLayout,
    activation_mode: GgufActivationMode,
    q8_projections: GgufQ8Projections,
    bf16_dense_min_rows: Option<usize>,
    bf16_expert_prefill: GgufBf16ExpertPrefill,
    router_audit: Option<GgufRouterAudit>,
    gpus: [GpuExecCtx; ds_config::hw::NUM_GPUS],
    embed: GgufEmbedding,
    head: ProjectionWeight,
    head_shards: Option<head_shards::HeadShards>,
}

#[derive(Clone, Copy)]
struct GgufVisionInput<'a> {
    images: &'a [crate::vision::EncodedImage],
    start_pos: usize,
}

enum GgufForwardPass {
    Decode,
    Prefill {
        seed_draft: bool,
        capture: Option<PrefillWindowCapture>,
    },
}

#[derive(Clone, Copy)]
struct PrefillWindowCapture {
    slot: usize,
    first_block: usize,
    end_block: usize,
    start_pos: usize,
}

impl PrefillWindowCapture {
    fn copy_layer(
        self,
        buffer: &PinnedHostBuf<u16>,
        scratch: &ScratchBuffers,
        stream: &CudaStream,
        layer: usize,
        chunk: &std::ops::Range<usize>,
    ) -> Result<()> {
        let first = ((self.start_pos + chunk.start) / PREFIX_WIN_BLOCK).max(self.first_block);
        let end = ((self.start_pos + chunk.end) / PREFIX_WIN_BLOCK).min(self.end_block);
        let block_elems = PREFIX_WIN_BLOCK * ds41::HEAD_DIM;
        let ring_blocks = scratch.window_ring_cap / PREFIX_WIN_BLOCK;
        let slot_offset = (RigModelRunner::local_window_layer(true, layer) * scratch.max_batch
            + self.slot)
            * scratch.window_ring_cap
            * ds41::HEAD_DIM;
        for block in first..end {
            let src = slot_offset + block % ring_blocks * block_elems;
            let dst = ((block - self.first_block) * ds41::NUM_HIDDEN_LAYERS + layer) * block_elems;
            // SAFETY: Each stage writes disjoint layers in the pinned buffer.
            // The layer's scatter and its next ring write are ordered on this stream.
            check_cuda(
                unsafe {
                    ffi::ds_cuda_memcpy_d2h(
                        buffer.as_ptr().add(dst).cast_mut().cast(),
                        scratch.window_kv.as_ptr().add(src).cast(),
                        block_elems * size_of::<u16>(),
                        stream.raw(),
                    )
                },
                "capture rolling GGUF prefix window",
            )?;
        }
        Ok(())
    }
}

struct GgufSampling<'a> {
    first_row: usize,
    temperatures: &'a [f32],
    top_ps: &'a [f32],
    rng_states: &'a mut [u64],
}

impl ScratchBuffers {
    fn attention_output(&self) -> *const u16 {
        if self.attn_out.is_empty() {
            // Attention output is consumed before routed MoE needs its FP32
            // partials. This allocation is suitably aligned for both views.
            self.moe_w2_partial_f32.as_ptr().cast()
        } else {
            self.attn_out.as_ptr()
        }
    }

    fn index_key_ptr(&self, source: usize) -> *const u16 {
        self.device_index_keys
            .get(source)
            .map_or_else(|| self.index_k[source].as_ptr(), DeviceBuf::as_ptr)
    }

    fn host_index_range(&self, range: std::ops::Range<usize>) -> std::ops::Range<usize> {
        if self.device_index_keys.is_empty() {
            range
        } else {
            0..range.len()
        }
    }

    fn prefix_compressed_ranges(
        &self,
        source: usize,
        slot: usize,
        prefix_len: usize,
    ) -> (std::ops::Range<usize>, std::ops::Range<usize>) {
        let ratio = if source < 3 { 2 } else { 1 };
        let stride = self.compress_max_lens[source];
        let populated = (prefix_len / ratio).min(stride);
        let rows = |width| {
            let start = slot * stride * width;
            start..start + populated * width
        };
        (rows(ds41::HEAD_DIM), rows(ds41::INDEX_HEAD_DIM))
    }

    pub fn alloc(num_layers: usize, max_batch: usize, vocab_size: usize) -> Result<Self> {
        Self::alloc_for_device(
            num_layers,
            max_batch,
            max_batch,
            vocab_size,
            ScratchPlacement::SingleDevice,
        )
    }

    fn alloc_for_device(
        num_layers: usize,
        max_batch: usize,
        rows: usize,
        vocab_size: usize,
        placement: ScratchPlacement,
    ) -> Result<Self> {
        ensure!(
            max_batch > 0 && max_batch <= MAX_RUNNER_TOKENS,
            "ScratchBuffers::alloc max_batch ({max_batch}) must be in 1..={MAX_RUNNER_TOKENS}"
        );
        let d = ds41::HIDDEN_SIZE;
        let hc = ds41::HC_MULT;
        let inter = ds41::MOE_INTERMEDIATE_SIZE;
        let q_dim = ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM;
        let o_dim = ds41::O_GROUPS * ds41::O_LORA_RANK;
        let full = !matches!(placement, ScratchPlacement::SingleDevice) || num_layers > 1;
        let shared = !matches!(placement, ScratchPlacement::PipelineDevice { .. });
        let host_rows = match placement {
            ScratchPlacement::PipelineDevice { prefill_rows, .. } => prefill_rows,
            _ => rows,
        };
        // The native GGUF pipeline has one Engram worker with its own pinned
        // embeddings. Only the single-device path gathers into these buffers.
        let legacy_engram_elems = match placement {
            ScratchPlacement::SingleDevice if full => host_rows * ENGRAM_ROW_ELEMS,
            ScratchPlacement::SingleDevice => 1,
            _ => 0,
        };
        // A stage keeps the current chunk plus the preceding attention window.
        // Completed prefix blocks leave the ring before the next scatter.
        let window_ring_cap = match placement {
            ScratchPlacement::PipelineDevice { .. } => ds41::SLIDING_WINDOW + rows,
            ScratchPlacement::PipelineShared { window_rows, .. } => ds41::SLIDING_WINDOW + window_rows,
            ScratchPlacement::SingleDevice => WINDOW_RING_CAP,
        };
        let device_rows = if matches!(placement, ScratchPlacement::PipelineShared { .. }) {
            0
        } else {
            rows
        };
        let pipeline_device = matches!(placement, ScratchPlacement::PipelineDevice { .. });
        if pipeline_device {
            ensure!(
                q_dim * size_of::<u16>() <= ds41::NUM_EXPERTS_PER_TOK * d * size_of::<f32>()
                    && q_dim >= ds41::NUM_EXPERTS_PER_TOK * inter
                    && q_dim >= (hc + 1) * d,
                "native GGUF pipeline activations exceed their shared scratch capacity"
            );
        }
        let max_seq_len = if full {
            RIG_ACTUAL_MAX_CONTEXT_TOKENS
        } else {
            128
        };
        let compress_max_lens = [
            max_seq_len / 2,
            max_seq_len / 2,
            max_seq_len / 2,
            max_seq_len,
        ];
        // Device-owned indices need host space for only one synchronous prefix transfer.
        let host_index_slots = if matches!(placement, ScratchPlacement::PipelineShared { device_index: true, .. }) {
            1
        } else {
            max_batch
        };
        let mut compress_kv = Vec::new();
        let mut index_k = Vec::new();
        let mut comp_kv_state = Vec::new();
        let mut comp_sc_state = Vec::new();
        if full {
            for (src, &clen) in compress_max_lens.iter().enumerate() {
                if shared {
                    compress_kv.push(PinnedHostBuf::alloc(max_batch * clen * ds41::HEAD_DIM)?);
                    index_k.push(PinnedHostBuf::alloc(
                        host_index_slots * clen * ds41::INDEX_HEAD_DIM,
                    )?);
                }
                if src < 3 && !matches!(placement, ScratchPlacement::PipelineShared { .. }) {
                    let owns_source = match placement {
                        ScratchPlacement::PipelineDevice { gpu, .. } => gpu == compressor_gpu(src),
                        _ => true,
                    };
                    let elements =
                        usize::from(owns_source) * max_batch * COMP_STATE_RING * ds41::HEAD_DIM;
                    comp_kv_state.push(DeviceBuf::alloc(elements)?);
                    comp_sc_state.push(DeviceBuf::alloc(elements)?);
                }
            }
        }
        let score_rows = match placement {
            ScratchPlacement::PipelineDevice { .. } => device_rows.min(GGUF_INDEXER_ROWS),
            _ => device_rows,
        };
        // Pipeline prefill samples only the final row. The largest simultaneous
        // projection of the vocabulary is an eight-row decode.
        let logit_rows = match placement {
            ScratchPlacement::PipelineDevice { .. } => device_rows.min(GGUF_DECODE_ROWS),
            _ => device_rows,
        };
        let max_cand_blocks = if full {
            max_seq_len.div_ceil(ds41::CANDIDATE_BLOCK_SIZE)
        } else {
            1
        };

        Ok(Self {
            max_batch,
            window_ring_cap,
            h_hc: DeviceBuf::alloc(device_rows * hc * d)?,
            h_hc_alt: DeviceBuf::alloc(device_rows * hc * d)?,
            h_flat: DeviceBuf::alloc(device_rows * d)?,
            h_norm: DeviceBuf::alloc(device_rows * d)?,
            pre_mix: DeviceBuf::alloc(device_rows * hc)?,
            post_mix: DeviceBuf::alloc(device_rows * hc)?,
            comb_mix: DeviceBuf::alloc(device_rows * hc * hc)?,
            next_pre_mix: DeviceBuf::alloc(device_rows * hc)?,
            qr: DeviceBuf::alloc(device_rows * (ds41::Q_LORA_RANK + ds41::HEAD_DIM))?,
            q: DeviceBuf::alloc(device_rows * q_dim)?,
            kv_cur: DeviceBuf::alloc(device_rows * ds41::HEAD_DIM)?,
            attn_out: DeviceBuf::alloc(usize::from(!pipeline_device) * device_rows * q_dim)?,
            o_lora: DeviceBuf::alloc(device_rows * o_dim)?,
            sub_out: DeviceBuf::alloc(device_rows * d)?,
            gate_logits: DeviceBuf::alloc(device_rows * ds41::N_ROUTED_EXPERTS)?,
            moe_weights: DeviceBuf::alloc(device_rows * ds41::NUM_EXPERTS_PER_TOK)?,
            moe_indices: DeviceBuf::alloc(device_rows * ds41::NUM_EXPERTS_PER_TOK)?,
            ffn_gate: DeviceBuf::alloc(device_rows * inter * 2)?,
            ffn_up: DeviceBuf::alloc(device_rows * inter)?,
            ffn_act: DeviceBuf::alloc(device_rows * inter)?,
            // Pipeline attention finishes using Q before routed MoE writes its
            // smaller BF16 activations into the same allocation.
            moe_act: DeviceBuf::alloc(
                usize::from(!pipeline_device) * device_rows * ds41::NUM_EXPERTS_PER_TOK * inter,
            )?,
            sub_out_f32: DeviceBuf::alloc(device_rows * d)?,
            moe_w2_partial_f32: DeviceBuf::alloc(device_rows * ds41::NUM_EXPERTS_PER_TOK * d)?,
            moe_group_ws: DeviceBuf::alloc(4096)?,
            expert_out: DeviceBuf::alloc(device_rows * d)?,
            window_kv: DeviceBuf::alloc(num_layers * max_batch * ds41::HEAD_DIM * window_ring_cap)?,
            logits: DeviceBuf::alloc(logit_rows * vocab_size)?,
            out_ids: PinnedHostBuf::alloc(host_rows)?,
            d_sample_temps: PinnedHostBuf::alloc(host_rows)?,
            d_sample_top_ps: PinnedHostBuf::alloc(host_rows)?,
            d_sample_rng_u: PinnedHostBuf::alloc(host_rows)?,
            d_token_ids: PinnedHostBuf::alloc(host_rows)?,
            d_pos_ids: PinnedHostBuf::alloc(host_rows)?,
            d_init_pre: DeviceBuf::alloc(device_rows * hc)?,
            d_win_idxs: DeviceBuf::alloc(device_rows * 8)?,
            d_layer_uva_miss: {
                let mut m = PinnedHostBuf::alloc(num_layers.max(1) * 8)?;
                m.as_mut_slice().fill(-1);
                m
            },
            d_layer_used_mask: {
                let mut u = PinnedHostBuf::alloc(num_layers.max(1) * 6)?;
                u.as_mut_slice().fill(0);
                u
            },
            max_seq_len,
            d_seq_slots: PinnedHostBuf::alloc(host_rows)?,
            d_active_topk_idxs: DeviceBuf::alloc(
                device_rows * (ds41::SLIDING_WINDOW + ds41::INDEX_TOPK),
            )?,
            engram_emb_uva: [
                PinnedHostBuf::alloc(legacy_engram_elems)?,
                PinnedHostBuf::alloc(legacy_engram_elems)?,
            ],
            d_engram_ready: {
                let mut f = PinnedHostBuf::alloc(2)?;
                f.as_mut_slice().fill(0);
                f
            },
            d_engram_expected: {
                let mut f = PinnedHostBuf::alloc(1)?;
                f.as_mut_slice().fill(0);
                f
            },
            engram_kv_proj: DeviceBuf::alloc(if full && !pipeline_device {
                device_rows * (hc + 1) * d
            } else {
                0
            })?,
            qr_norm: DeviceBuf::alloc(device_rows * ds41::Q_LORA_RANK)?,
            comp_kv_f32: DeviceBuf::alloc(device_rows * ds41::HEAD_DIM)?,
            comp_sc_f32: DeviceBuf::alloc(device_rows * ds41::HEAD_DIM)?,
            comp_latent: DeviceBuf::alloc(device_rows * ds41::HEAD_DIM)?,
            idx_k_raw_f32: DeviceBuf::alloc(device_rows * ds41::INDEX_HEAD_DIM)?,
            idx_q_bf16: DeviceBuf::alloc(device_rows * ds41::INDEX_N_HEADS * ds41::INDEX_HEAD_DIM)?,
            idx_w_f32: DeviceBuf::alloc(device_rows * ds41::INDEX_N_HEADS)?,
            idx_score_scratch: DeviceBuf::alloc(score_rows * max_seq_len)?,
            cand_block_scores: DeviceBuf::alloc(score_rows * max_cand_blocks)?,
            cand_blocks: DeviceBuf::alloc(if full {
                device_rows * ds41::CANDIDATE_TOPK_BLOCKS
            } else {
                1
            })?,
            compress_kv,
            compress_max_lens,
            index_k,
            device_index_keys: Vec::new(),
            comp_kv_state,
            comp_sc_state,
        })
    }
}

/// Double-buffered pinned DDR4 pinned input bank for zero-bubble pipelined large-chunk prefill (0 HBM).
pub struct PrefillInputBank {
    pub d_token_ids: PinnedHostBuf<u32>,         // [max_m]
    pub d_pos_ids: PinnedHostBuf<i32>,           // [max_m]
    pub d_seq_slots: PinnedHostBuf<i32>,         // [max_m]
    pub engram_emb_uva: [PinnedHostBuf<u16>; 2], // [max_m * 6144] x 2
    pub done_ev: CudaEvent,
    pub in_flight: bool,
}

impl PrefillInputBank {
    fn alloc(max_m: usize) -> Result<Self> {
        Ok(Self {
            d_token_ids: PinnedHostBuf::alloc(max_m)?,
            d_pos_ids: PinnedHostBuf::alloc(max_m)?,
            d_seq_slots: PinnedHostBuf::alloc(max_m)?,
            engram_emb_uva: [
                PinnedHostBuf::alloc(max_m * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM)?,
                PinnedHostBuf::alloc(max_m * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM)?,
            ],
            done_ev: CudaEvent::new()?,
            in_flight: false,
        })
    }
}

/// Dedicated reusable large-chunk prefill scratch (`PREFILL_MAX_M = 4096`, `PREFILL_ATTN_STRIP_M = 512`).
/// Uses ~588 MiB `VRAM` for activations (aliasing `moe_a_f16`+`moe_act_f16` inside dead `h_hc` during `MoE`
/// and `dspark_main_hidden` inside dead `cand_blocks` at layers 37..39) plus an adaptive multi-bank
/// Copy-Engine HBM staging ring (`2..=12` banks x `4` experts, dynamically sized from free HBM while
/// always leaving >= 768 MiB safety headroom) so cold host-resident copies hide deeply behind HBM `MoE`!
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
    pub qr: DeviceBuf<u16>,      // [512, 1792]     (1.75 MiB)
    pub qr_norm: DeviceBuf<u16>, // [512, 1280]     (1.25 MiB)
    attn_out: DeviceBuf<u16>,
    ffn_act: DeviceBuf<u16>,
    pub q_or_shared: DeviceBuf<u16>, // [512, 32768]    (32.0 MiB: attn Q or Engram kv_proj)
    pub o_lora: DeviceBuf<u16>,      // [512, 8192]     (8.0 MiB)
    pub ffn_gate: DeviceBuf<u16>,    // [512, 4608]     (4.5 MiB)
    pub comp_kv_f32: DeviceBuf<f32>, // [512, 512]
    pub comp_sc_f32: DeviceBuf<f32>, // [512, 512]
    pub comp_latent: DeviceBuf<u16>, // [512, 512]
    pub idx_k_raw_f32: DeviceBuf<f32>, // [512, 128]
    pub idx_q_bf16: DeviceBuf<u16>,  // [512, 4096]     (4.0 MiB)
    pub idx_w_f32: DeviceBuf<f32>,   // [512, 32]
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
    /// (verified by `specs/RigEngine.tla`: prevents L+1 `swap_stream` overwriting L's bank).
    pub stage_bank_cursor: AtomicUsize,
    pub stage_bank_used: Vec<AtomicBool>,
    // pinned DDR4 pinned staging (0 HBM! 2-bank ping-pong removes inter-chunk stream.sync stalls!)
    pub d_cold_meta_uva: PinnedHostBuf<i32>, // [1 + 3 * 384] mapped cold-expert tile metadata
    pub d_zero_slots: PinnedHostBuf<i32>,    // [512] (all zeros)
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
            + shared_elems * 4
            + strip_m * o_dim * 2
            + strip_m * inter * 3 * 2
            + strip_m * ds41::N_ROUTED_EXPERTS * 4 // gate_logits (strip-sized!)
            + max_m * ds41::NUM_EXPERTS_PER_TOK * 8
            + group_ws_elems * 4
            + PREFILL_WIN_RING * ds41::HEAD_DIM * 2
            + strip_m * (ds41::HEAD_DIM * 10 + ds41::INDEX_HEAD_DIM * 4 + ds41::INDEX_N_HEADS * ds41::INDEX_HEAD_DIM * 2 + ds41::INDEX_N_HEADS * 4)
            + max_m * (ds41::SLIDING_WINDOW + ds41::INDEX_TOPK) * 4
            + cand_elems * 4;

        // Pre-check free HBM before allocating large M (> 4096) so we strictly preserve
        // >= PREFILL_VRAM_RESERVE_BYTES (768 MiB) + at least 2 full 4-expert Copy-Engine staging banks!
        if max_m > 4096 {
            let mut free_pre = 0usize;
            let mut total_pre = 0usize;
            let _ = unsafe { ffi::ds_cuda_mem_info(&raw mut free_pre, &raw mut total_pre) };
            let min_stage = 2 * PREFILL_STAGE_MAX_PER_BANK * EXP_STRIDE;
            let need = est_act_bytes + min_stage + PREFILL_VRAM_RESERVE_BYTES;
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

        let mut d_zero_slots = PinnedHostBuf::<i32>::alloc(strip_m)?;
        d_zero_slots.as_mut_slice().fill(0);
        let mut d_cold_meta_uva = PinnedHostBuf::<i32>::alloc(1 + 3 * ds41::N_ROUTED_EXPERTS)?;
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
        let attn_out = DeviceBuf::alloc(shared_elems)?;
        let ffn_act = DeviceBuf::alloc(strip_m * inter)?;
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
        // Query live free HBM, strictly keep PREFILL_VRAM_RESERVE_BYTES (768 MiB) free, and size
        // 2..=12 ring banks of 4 experts each so swap_stream stays saturated across the full HBM MoE phase!
        let mut free_b = 0usize;
        let mut total_b = 0usize;
        let _ = unsafe { ffi::ds_cuda_mem_info(&raw mut free_b, &raw mut total_b) };
        let avail_stage = free_b.saturating_sub(PREFILL_VRAM_RESERVE_BYTES);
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
            attn_out,
            ffn_act,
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
/// `cand_block_scores` (8 MiB) with zero extra `VRAM`, while scaling down cleanly to 16 at 1M context.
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
    // Tiled shared-K scoring amortizes key reads across query rows (compared with scattered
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
#[cfg(test)]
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

/// One DSpark-5 draft transformer layer with native GGUF experts.
pub struct DsparkLayerWeights {
    pub attn_norm: DeviceBuf<u16>,
    pub ffn_norm: DeviceBuf<u16>,
    pub hc_attn_fn: DeviceBuf<f32>,
    pub hc_attn_scale: DeviceBuf<f32>,
    pub hc_attn_base: DeviceBuf<f32>,
    pub hc_ffn_fn: DeviceBuf<f32>,
    pub hc_ffn_scale: DeviceBuf<f32>,
    pub hc_ffn_base: DeviceBuf<f32>,
    pub wq_a_kv: ProjectionWeight,
    pub wkv: ProjectionWeight,
    pub q_norm: DeviceBuf<u16>,
    pub wq_b: ProjectionWeight,
    pub kv_norm: DeviceBuf<u16>,
    pub attn_sink: DeviceBuf<f32>,
    pub wo_a: ProjectionWeight,
    pub wo_b: ProjectionWeight,
    pub gate_weight: DeviceBuf<u16>,
    pub gate_bias: DeviceBuf<f32>,
    pub shared_w13: ProjectionWeight,
    pub shared_w2: ProjectionWeight,
    experts: Option<GgufExperts>,
    seed_hidden: DeviceBuf<u16>,
    seed_kv: DeviceBuf<u16>,
    window_kv: DeviceBuf<u16>,
    self_kv: DeviceBuf<u16>,
    topk_indices: DeviceBuf<i32>,
    next_attn_norm: DeviceBuf<u16>,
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

/// Complete DeepSeek-V4.1 DSpark-5 (3-layer MTP) native draft engine on server60.
pub struct DsparkState {
    pub main_proj: ProjectionWeight,       // [5120, 15360] Q8_0
    pub main_norm: DeviceBuf<u16>,         // [5120] BF16
    pub final_norm: DeviceBuf<u16>,        // [5120] BF16 (on DSPARK_GPU)
    prompt_lookup: bool,
    pub markov_embed: DeviceBuf<u16>,      // [129280, 256] BF16 (on GGUF_HEAD_GPU)
    pub markov_head: DeviceBuf<u16>,       // [129280, 256] BF16 (on GGUF_HEAD_GPU)
    pub layers: Vec<DsparkLayerWeights>,   // 3 MTP layers
    pub main_hidden: DeviceBuf<u16>,       // [max_batch, 3 * 5120] BF16
    pub main_x_raw: DeviceBuf<u16>,        // [max_batch, 5120] BF16
    pub main_x: DeviceBuf<u16>,            // [max_batch, 5120] BF16
    pub d_seed_pos: PinnedHostBuf<i32>,    // [max_batch]
    pub d_seed_slots: PinnedHostBuf<i32>,  // [max_batch]
    pub d_draft_tids: PinnedHostBuf<u32>,  // [5]
    pub d_draft_pos: PinnedHostBuf<i32>,   // [5]
    pub d_draft_slots: PinnedHostBuf<i32>, // [5]
    pub d_start_pos: PinnedHostBuf<i32>,   // [1]
    pub d_out_ids: PinnedHostBuf<u32>,     // [6]: [0]=first_tok, [1..6]=draft[0..5]
    /// Persistent Markov-augmented draft logits `[5, vocab]` (2.47 MiB HBM on GGUF_HEAD_GPU) for B=1 rejection sampling.
    pub draft_logits: DeviceBuf<f32>,
    /// Multi-stream batched draft logits `[12, vocab]` (5.93 MiB HBM on GGUF_HEAD_GPU) for B=2..=4 (2x5=10, 3x4=12, 4x3=12).
    pub draft_logits_batch: DeviceBuf<f32>,
    pub d_batch_draft_ids: PinnedHostBuf<u32>, // [12]
    pub d_prob_temp: PinnedHostBuf<f32>,       // [1]
    pub d_prob_top_p: PinnedHostBuf<f32>,      // [1]
    pub d_prob_rng_u: PinnedHostBuf<f32>,      // [5]
    pub d_reject_params: PinnedHostBuf<f32>,   // [8]: temp, top_p, u_acc[0..5], u_tail
    pub d_reject_tokens: PinnedHostBuf<u32>,   // [6]
    pub d_reject_count: PinnedHostBuf<u32>,    // [1]
    draft_stage_graphs: [Option<CudaGraphExec>; ds41::NUM_MTP_LAYERS],
    pub draft_graph: Option<CudaGraphExec>,
    greedy_proposals: usize,
    pub draft_prob_graph: Option<CudaGraphExec>,
    pub draft_prob_graph_k3: Option<CudaGraphExec>,
    pub draft_prob_graph_k2: Option<CudaGraphExec>,
    pub draft_prob_graph_k1: Option<CudaGraphExec>,
    /// Dedicated B=6 stochastic verify CUDA Graph: L0..L39 + `lm_head` + fused `ds_dspark_reject_sample_f32`
    /// overlapped with `aux_stream` `DSpark` KV seeding (skips dead `argmax` + eliminates 1 CPU sync + 9 ungraphed launches!).
    pub verify_prob_graph_b6: Option<CudaGraphExec>,
    pub seed_graphs: HashMap<usize, CudaGraphExec>,
}

/// One 128-token block of sliding-window KV (40 backbone + 3 MTP layers) stored in plain DDR4.
/// `Arc`-shared across derived `PrefixSnapshot`s so multi-turn conversations never duplicate history,
/// and populated from a pre-allocated 2-bank pinned bounce pool (ZERO per-block `cudaHostAlloc`!).
const PREFIX_WIN_BLOCK: usize = 128; // matches SLIDING_WINDOW (half of WINDOW_RING_CAP = 256)
const MAX_PREFIX_WIN_BLOCKS_PER_SNAP: usize = 1024; // up to 131,072 tokens of partial-prefix reuse (0 HBM, host LRU cap)
const MAX_WIN_BOUNCE_SLOTS: usize = PREFILL_MAX_M / PREFIX_WIN_BLOCK; // 64 blocks per M<=8192 chunk
const MAX_MTP_BOUNCE_SLOTS: usize = PREFILL_DSPARK_TAIL_M / PREFIX_WIN_BLOCK; // 4 blocks in trailing 512

struct WindowBlock {
    window_kv: Vec<u16>, // [40, 128, 512] = 5.24 MiB plain DDR4 (0 cudaHostAlloc!)
    mtp_window_kv: Option<Vec<u16>>, // [3, 128, 512] = 0.39 MiB plain DDR4
    approx_bytes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PendingWinBlock {
    seq_slot: usize,
    block_idx: usize,
    bounce_slot: usize,
    mtp_bounce_slot: Option<usize>,
}

/// One ping-pong bank of pre-allocated pinned pinned DDR4 bounce buffers for async D2H `WindowBlock` capture.
struct WinBlockBounceBank {
    window_kv: PinnedHostBuf<u16>, // [MAX_WIN_BOUNCE_SLOTS, n_layers, 128, 512] (~168 MiB DDR4)
    mtp_window_kv: PinnedHostBuf<u16>, // [MAX_MTP_BOUNCE_SLOTS, 3, 128, 512] (~1.6 MiB DDR4)
    ready_ev: CudaEvent,
    dma_in_flight: bool,
    pending: Vec<PendingWinBlock>,
}

/// Reusable 2-bank pinned bounce pool allocated ONCE at model load (0 HBM, ~339 MiB DDR4).
struct WinBlockBouncePool {
    banks: [WinBlockBounceBank; 2],
    next_bank: usize,
    n_layers: usize,
    blk_elems: usize,
    /// Recycled already-faulted hugepage `window_kv` buffers (capped at 256 blocks ~1.3 GiB DDR4).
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
                window_kv: PinnedHostBuf::alloc(win_total)?,
                mtp_window_kv: PinnedHostBuf::alloc(mtp_total)?,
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
                .unwrap_or_else(|| vec![0; win_blk_elems]);
            let mtp_window_kv = p.mtp_bounce_slot.map(|_| vec![0; mtp_blk_elems]);
            jobs.push((p, window_kv, mtp_window_kv));
        }

        let win_sl = bank.window_kv.as_slice();
        let mtp_sl = bank.mtp_window_kv.as_slice();
        for (p, window_kv, mtp_window_kv) in &mut jobs {
            let win_start = p.bounce_slot * win_blk_elems;
            window_kv.copy_from_slice(&win_sl[win_start..win_start + win_blk_elems]);
            if let (Some(slot), Some(buf)) = (p.mtp_bounce_slot, mtp_window_kv) {
                let start = slot * mtp_blk_elems;
                buf.copy_from_slice(&mtp_sl[start..start + mtp_blk_elems]);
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

/// Exact prefix KV in ordinary host RAM. Device-resident rings and compressor state
/// pass through a reusable pinned DMA buffer. Only populated compressed rows are saved.
struct PrefixSnapshot {
    // Complete short text prompts also retain the unsampled final distribution.
    logits: Option<Vec<f32>>,
    prefix_tokens: Vec<u32>,
    engram_hist: [i64; 3],
    window_kv: Vec<u16>,             // [40, min(prefix length, main ring capacity), 512]
    mtp_window_kv: Option<Vec<u16>>, // [3, min(prefix length, draft ring capacity), 512]
    /// 128-token block history covering `[0 .. window_blocks.len() * 128)` for arbitrary partial-prefix reuse!
    window_blocks: Vec<Arc<WindowBlock>>,
    compress_kv: Vec<PrefixWords>,   // 4 x [comp_len, 512]
    index_k: Vec<PrefixWords>,       // 4 x [comp_len, 128]
    comp_kv_state: Vec<Vec<f32>>,    // 3 x [32, 512]
    comp_sc_state: Vec<Vec<f32>>,    // 3 x [32, 512]
    approx_bytes: usize,
    last_used: u64,
}

fn completed_prompt_logits<'a>(
    saved: &[u32],
    logits: Option<&'a [f32]>,
    requested: &[u32],
    draft_required: bool,
    draft_saved: bool,
) -> Option<&'a [f32]> {
    logits.filter(|_| saved == requested && (!draft_required || draft_saved))
}

const MAX_PREFIX_SNAPSHOTS: usize = 64;
const MAX_PREFIX_SNAPSHOT_BYTES: usize = 16 * 1024 * 1024 * 1024; // 16 GiB pinned DDR4 LRU cap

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
/// seeded in the draft layer windows (so `capture_prefill_window_block` never copies unseeded state and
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

/// Real DeepSeek-V4.1-Flash-1017 runner on NVIDIA server60.
pub struct RigModelRunner {
    gguf_pipeline: Option<GgufPipeline>,
    pub device: RigCluster,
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
    commit_ptr_stage: [PinnedHostBuf<ffi::DsExpertPtrPatch>; 2],
    commit_mask_stage: [PinnedHostBuf<ffi::DsMaskPatch>; 2],
    commit_stage_bank: usize,
    evict_ptr_stage: PinnedHostBuf<ffi::DsExpertPtrPatch>,
    evict_mask_stage: PinnedHostBuf<ffi::DsMaskPatch>,
    /// Round-robin starting layer for fair cross-layer hot-swap promotion.
    pub swap_layer_cursor: usize,
    pub ev_fork_attn: CudaEvent,
    pub ev_join_kv: CudaEvent,
    pub ev_join_attn: CudaEvent,
    pub ev_fork_ffn: CudaEvent,
    pub ev_fork_shared: CudaEvent,
    pub ev_join_ffn: CudaEvent,
    pub step_arena: PinnedArena,
    pub embed_weight: Option<PinnedHostBuf<u16>>,
    pub final_norm: DeviceBuf<u16>,
    pub head_weight: Option<DeviceBuf<u16>>,
    pub rope_cos_sin: PinnedHostBuf<f32>, // Full 1M Compressed YaRN RoPE (160k theta, layers 2..39)
    pub rope_cos_sin_sw: PinnedHostBuf<f32>, // Full 1M Sliding-window base RoPE (10k theta, layers 0..1 & DSpark)
    pub layers: Vec<LayerWeights>,
    pub scratch: ScratchBuffers,
    /// Dedicated large-chunk (M<=512) reusable prefill scratch (~180 MiB `VRAM`).
    pub prefill_scratch: Option<PrefillScratch>,
    /// Whole-step captured CUDA Graph per batch size (benchmark path).
    pub graphs: HashMap<usize, CudaGraphExec>,
    /// Whole-step captured CUDA Graph per batch size (full real-KV + Engram + Indexer path!).
    pub real_graphs: HashMap<usize, CudaGraphExec>,
    /// Intermediate-prefill CUDA Graph per chunk size (skips dead Layer 39 post-KV + LM head + argmax).
    pub real_prefill_graphs: HashMap<usize, CudaGraphExec>,
    /// Counter for throttling hot-swap scans during intermediate prefill chunks.
    prefill_swap_tick: u32,
    /// CPU mmap store + Engram hasher (0 HBM for 151 GiB n-gram tables!).
    pub store: Option<Arc<GgufWeightStore>>,
    pub engram_hasher: Option<Arc<EngramHasher>>,
    engram_epoch: u32,
    /// Native DeepSeek-V4.1 DSpark-5 (3-layer MTP) speculative draft state.
    pub dspark: Option<DsparkState>,
    dfly2: Option<dfly2::Dfly2>,
    dfly2_capture: Option<dfly2::TargetCapture>,
    pub vision: Option<crate::vision::VisionState>,
    /// Bounded LRU pinned DDR4 shared-prefix KV cache.
    prefix_cache: Vec<PrefixSnapshot>,
    prefix_cache_clock: u64,
    /// Per-slot incremental 128-token window blocks captured during prefill for arbitrary-prefix reuse.
    slot_win_blocks: Vec<Vec<Arc<WindowBlock>>>,
    /// Pre-allocated 2-bank pinned bounce pool for zero-cudaHostAlloc async `WindowBlock` capture (0 HBM).
    win_bounce: Option<WinBlockBouncePool>,
    /// Pinned DMA staging for the backbone and draft window rings and compressor state.
    /// The backbone's 640-token pipeline rings account for 25 MiB.
    prefix_bounce_u16: Option<PinnedHostBuf<u16>>,
    /// TRUE when an intermediate (`!is_final`) `forward_real_prefill_large` chunk is still executing
    /// asynchronously on `main_stream`/`swap_stream`; must be flushed before switching lanes to
    /// decode, hot-swap, or prefix snapshot (verified by `specs/RigEngine.tla`).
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

impl Drop for RigModelRunner {
    fn drop(&mut self) {
        if let Some(pipeline) = &self.gguf_pipeline {
            for (gpu, stage) in pipeline.gpus.iter().enumerate() {
                if let Some(transfer) = &stage.live_transfer
                    && self.device.set_device(gpu).is_ok()
                {
                    let _ = transfer.sync();
                    let _ = stage.stream.sync();
                }
            }
            let _ = self.device.set_device(0);
        }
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

fn tensor_meta<'a>(store: &'a GgufWeightStore, name: &str) -> Result<&'a TensorMeta> {
    let meta = store
        .get_meta(name)
        .with_context(|| format!("missing tensor {name}"))?;
    ensure!(
        !meta.big_endian,
        "tensor {name} uses unsupported big-endian storage"
    );
    Ok(meta)
}

fn bf16_values(store: &GgufWeightStore, name: &str) -> Result<Vec<u16>> {
    let dtype = tensor_meta(store, name)?.dtype;
    let bytes = store.tensor_bytes(name)?;
    let values = match dtype {
        DType::BF16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(u16::from_le_bytes)
            .collect(),
        DType::F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .map(|x| bf16::from_f32(x).to_bits())
            .collect(),
        _ => bail!("expected BF16 or F32 for {name}, found {dtype:?}"),
    };
    Ok(values)
}

fn load_u16_vram(
    store: &GgufWeightStore,
    name: &str,
    stream: &CudaStream,
) -> Result<DeviceBuf<u16>> {
    let values = bf16_values(store, name)?;
    upload(&values, stream)
}

fn load_f32_vram(
    store: &GgufWeightStore,
    name: &str,
    stream: &CudaStream,
) -> Result<DeviceBuf<f32>> {
    let dtype = tensor_meta(store, name)?.dtype;
    let bytes = store.tensor_bytes(name)?;
    let values: Vec<_> = match dtype {
        DType::F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect(),
        DType::BF16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(u16::from_le_bytes)
            .map(|bits| bf16::from_bits(bits).to_f32())
            .collect(),
        _ => bail!("expected F32 or BF16 for {name}, found {dtype:?}"),
    };
    upload(&values, stream)
}

fn upload<T: Copy>(src: &[T], stream: &CudaStream) -> Result<DeviceBuf<T>> {
    let buf = DeviceBuf::from_slice(src, stream)?;
    // Host conversions and concatenations can be dropped when this function returns.
    stream.sync()?;
    Ok(buf)
}

fn gguf_format(dtype: DType) -> Option<DsGgufType> {
    Some(match dtype {
        DType::Q8_0 => DsGgufType::Q8_0,
        DType::Q6_K => DsGgufType::Q6_K,
        DType::Q5_K => DsGgufType::Q5_K,
        DType::Q4_K => DsGgufType::Q4_K,
        DType::IQ1_S => DsGgufType::IQ1_S,
        DType::IQ1_M => DsGgufType::IQ1_M,
        DType::IQ2_XXS => DsGgufType::IQ2_XXS,
        DType::IQ2_S => DsGgufType::IQ2_S,
        DType::IQ3_XXS => DsGgufType::IQ3_XXS,
        DType::IQ3_S => DsGgufType::IQ3_S,
        DType::MXFP4 => DsGgufType::MXFP4,
        _ => return None,
    })
}

fn load_projection(
    store: &GgufWeightStore,
    prefix: &str,
    stream: &CudaStream,
) -> Result<ProjectionWeight> {
    load_projections(store, &[prefix], stream)
}

fn load_stacked_projections(
    store: &GgufWeightStore,
    p1: &str,
    p2: &str,
    stream: &CudaStream,
) -> Result<ProjectionWeight> {
    load_projections(store, &[p1, p2], stream)
}

fn load_grouped_projection(
    store: &GgufWeightStore,
    prefix: &str,
    stream: &CudaStream,
) -> Result<ProjectionWeight> {
    if store.get_meta(&format!("{prefix}.weight")).is_some() {
        return load_projection(store, prefix, stream);
    }
    let names: Vec<_> = (0..ds41::O_GROUPS)
        .map(|g| format!("{prefix}.slice.{g}"))
        .collect();
    let refs: Vec<_> = names.iter().map(String::as_str).collect();
    load_projections(store, &refs, stream)
}

fn load_projections(
    store: &GgufWeightStore,
    prefixes: &[&str],
    stream: &CudaStream,
) -> Result<ProjectionWeight> {
    let first = prefixes.first().context("missing projection name")?;
    let name = format!("{first}.weight");
    let meta = tensor_meta(store, &name)?;
    let dtype = meta.dtype;
    let k = *meta
        .shape
        .last()
        .context("projection has no input dimension")?;
    ensure!(
        matches!(dtype, DType::F8E4M3 | DType::BF16) || gguf_format(dtype).is_some(),
        "{name}: no sm_86 projection kernel for {dtype:?}"
    );
    let row_bytes = dtype.tensor_byte_len(k)?;
    ensure!(row_bytes > 0, "{name} has an empty input dimension");
    let mut weights = Vec::new();
    let mut scales = Vec::new();
    for prefix in prefixes {
        let name = format!("{prefix}.weight");
        let meta = tensor_meta(store, &name)?;
        ensure!(
            meta.shape.len() >= 2 && meta.shape.last() == Some(&k) && meta.dtype == dtype,
            "{name}: stacked projections must have the same row width and encoding"
        );
        let bytes = store.tensor_bytes(&name)?;
        ensure!(
            bytes.len().is_multiple_of(row_bytes),
            "{name}: incomplete projection row"
        );
        weights.extend_from_slice(bytes);
        if dtype == DType::F8E4M3 {
            let name = format!("{prefix}.scale");
            let scale_meta = tensor_meta(store, &name)?;
            ensure!(
                scale_meta.dtype == DType::F8E8M0,
                "{name}: expected UE8M0 scales"
            );
            let raw = store.tensor_bytes(&name)?;
            ensure!(
                k.is_multiple_of(32) && raw.len() == bytes.len() / 32,
                "{name}: malformed FP8 scales"
            );
            scales.extend_from_slice(raw);
        }
    }
    let n = i32::try_from(weights.len() / row_bytes)?;
    let weight = upload(&weights, stream)?;
    let scale = upload(&scales, stream)?;
    Ok(ProjectionWeight {
        weight,
        scale,
        dtype,
        n,
        k: i32::try_from(k)?,
        row_bytes,
    })
}

impl ProjectionWeight {
    /// Queue a projection over contiguous BF16 input and output rows.
    unsafe fn project(
        &self,
        input: *const u16,
        output: *mut u16,
        m: i32,
        stream: ffi::DsStream,
    ) -> i32 {
        unsafe { self.project_rows(input, output, m, 0, self.n, stream) }
    }

    unsafe fn project_with_staging(
        &self,
        input: *const u16,
        output: *mut u16,
        m: i32,
        staging: Option<&DeviceBuf<u16>>,
        stream: ffi::DsStream,
    ) -> i32 {
        unsafe { self.project_with_mode(input, output, m, staging, GgufMatmul::Native, stream) }
    }

    /// Queue a tiled prefill when the projection has native quantized weights.
    /// The main stream finishes its projections before the shared FFN borrows
    /// the same staging allocation on the auxiliary stream.
    unsafe fn project_with_mode(
        &self,
        input: *const u16,
        output: *mut u16,
        m: i32,
        staging: Option<&DeviceBuf<u16>>,
        matmul: GgufMatmul,
        stream: ffi::DsStream,
    ) -> i32 {
        // SAFETY: The caller provides complete activation rows and orders
        // accesses to the staging allocation on the two streams.
        unsafe {
            if let Some((scratch, format)) = staging.zip(gguf_format(self.dtype))
                && matmul.supports(format, (m * self.k) as usize, scratch)
            {
                let mut slices = [std::ptr::null(); 8];
                slices[0] = self.weight.as_ptr();
                return ffi::ds_gguf_q8_matmul(
                    format as i32,
                    input,
                    ffi::DsGgufSlicePtrs { slices },
                    output,
                    scratch.as_ptr().cast_mut(),
                    scratch.len(),
                    m,
                    self.n,
                    self.k,
                    1,
                    matmul.tensor(),
                    stream,
                );
            }
            if m >= 16
                && let Some((scratch, format)) = staging.zip(gguf_format(self.dtype))
            {
                if matmul.stages_bf16_weights(m) {
                    let status = ffi::ds_gguf_bf16_weight_prefill(
                        format as i32,
                        input,
                        self.weight.as_ptr(),
                        output,
                        scratch.as_ptr().cast_mut(),
                        scratch.len(),
                        m,
                        self.n,
                        self.k,
                        1,
                        stream,
                    );
                    if status != CUDA_ERROR_NOT_SUPPORTED {
                        return status;
                    }
                }
                return ffi::ds_gguf_gemm_bf16_prefill(
                    format as i32,
                    input,
                    self.weight.as_ptr(),
                    output,
                    scratch.as_ptr().cast_mut(),
                    scratch.len(),
                    m,
                    self.n,
                    self.k,
                    stream,
                );
            }
            self.project(input, output, m, stream)
        }
    }

    unsafe fn project_rows(
        &self,
        input: *const u16,
        output: *mut u16,
        m: i32,
        first_row: usize,
        n: i32,
        stream: ffi::DsStream,
    ) -> i32 {
        // SAFETY: Weight row ranges are selected from the verified projection shape.
        // The caller keeps the input and output live and orders their use on the stream.
        unsafe {
            let weight = self.weight.as_ptr().add(first_row * self.row_bytes);
            match self.dtype {
                DType::BF16 => ffi::ds_cublaslt_bf16_gemm_bf16(
                    input,
                    weight.cast(),
                    output,
                    m,
                    n,
                    self.k,
                    stream,
                ),
                DType::F8E4M3 => ffi::ds_fp8_block32_gemm_bf16(
                    input,
                    weight,
                    self.scale.as_ptr().add(first_row * self.k as usize / 32),
                    output,
                    m,
                    n,
                    self.k,
                    stream,
                ),
                dtype => match gguf_format(dtype) {
                    Some(format) => ffi::ds_gguf_gemv_bf16(
                        format as i32,
                        input,
                        weight,
                        output,
                        m,
                        n,
                        self.k,
                        stream,
                    ),
                    None => 801,
                },
            }
        }
    }

    unsafe fn project_f32(
        &self,
        input: *const u16,
        output: *mut f32,
        m: i32,
        stream: ffi::DsStream,
    ) -> i32 {
        // SAFETY: Callers supply complete input and output rows for this projection.
        unsafe {
            if self.dtype == DType::BF16 {
                ffi::ds_cublaslt_bf16_gemm_f32(
                    input,
                    self.weight.as_ptr().cast(),
                    output,
                    m,
                    self.n,
                    self.k,
                    stream,
                )
            } else if let Some(format) = gguf_format(self.dtype) {
                ffi::ds_gguf_gemv_f32(
                    format as i32,
                    input,
                    self.weight.as_ptr(),
                    output,
                    m,
                    self.n,
                    self.k,
                    stream,
                )
            } else {
                801
            }
        }
    }

    unsafe fn project_grouped(
        &self,
        input: *const u16,
        output: *mut u16,
        m: i32,
        stream: ffi::DsStream,
    ) -> i32 {
        unsafe {
            self.project_grouped_with_mode(input, output, m, None, GgufMatmul::Native, stream)
        }
    }

    unsafe fn project_grouped_with_mode(
        &self,
        input: *const u16,
        output: *mut u16,
        m: i32,
        staging: Option<&DeviceBuf<u16>>,
        matmul: GgufMatmul,
        stream: ffi::DsStream,
    ) -> i32 {
        let groups = ds41::O_GROUPS;
        let rank = ds41::O_LORA_RANK;
        let k = ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM / groups;
        if self.n as usize != groups * rank || self.k as usize != k {
            return 1;
        }
        unsafe {
            if self.dtype == DType::F8E4M3 {
                return ffi::ds_grouped_wo_a_fp8_bf16(
                    input,
                    self.weight.as_ptr(),
                    self.scale.as_ptr(),
                    output,
                    m,
                    groups as i32,
                    rank as i32,
                    k as i32,
                    stream,
                );
            }
            if let Some(format) = gguf_format(self.dtype) {
                let slice_bytes = rank * self.row_bytes;
                let slices =
                    std::array::from_fn(|group| self.weight.as_ptr().add(group * slice_bytes));
                if let Some(scratch) = staging
                    && matmul.supports(format, m as usize * groups * k, scratch)
                {
                    return ffi::ds_gguf_q8_matmul(
                        format as i32,
                        input,
                        ffi::DsGgufSlicePtrs { slices },
                        output,
                        scratch.as_ptr().cast_mut(),
                        scratch.len(),
                        m,
                        rank as i32,
                        k as i32,
                        groups as i32,
                        matmul.tensor(),
                        stream,
                    );
                }
                if matmul.stages_bf16_weights(m)
                    && let Some(scratch) = staging
                {
                    let status = ffi::ds_gguf_bf16_weight_prefill(
                        format as i32,
                        input,
                        self.weight.as_ptr(),
                        output,
                        scratch.as_ptr().cast_mut(),
                        scratch.len(),
                        m,
                        rank as i32,
                        k as i32,
                        groups as i32,
                        stream,
                    );
                    if status != CUDA_ERROR_NOT_SUPPORTED {
                        return status;
                    }
                }
                return ffi::ds_gguf_grouped_wo_a_bf16_by_value(
                    format as i32,
                    input,
                    ffi::DsGgufSlicePtrs { slices },
                    output,
                    m,
                    groups as i32,
                    k as i32,
                    rank as i32,
                    stream,
                );
            }
            for row in 0..m as usize {
                for group in 0..groups {
                    let i = row * groups + group;
                    let status = self.project_rows(
                        input.add(i * k),
                        output.add(i * rank),
                        1,
                        group * rank,
                        rank as i32,
                        stream,
                    );
                    if status != 0 {
                        return status;
                    }
                }
            }
        }
        0
    }

    unsafe fn project_normalized(
        &self,
        input: *const u16,
        stride: i32,
        norm: *const u16,
        normalized: *mut u16,
        output: *mut u16,
        m: i32,
        eps: f32,
        staging: Option<&DeviceBuf<u16>>,
        stream: ffi::DsStream,
    ) -> i32 {
        unsafe {
            self.project_normalized_with_mode(
                input,
                stride,
                norm,
                normalized,
                output,
                m,
                eps,
                staging,
                GgufMatmul::Native,
                stream,
            )
        }
    }

    unsafe fn project_normalized_with_mode(
        &self,
        input: *const u16,
        stride: i32,
        norm: *const u16,
        normalized: *mut u16,
        output: *mut u16,
        m: i32,
        eps: f32,
        staging: Option<&DeviceBuf<u16>>,
        matmul: GgufMatmul,
        stream: ffi::DsStream,
    ) -> i32 {
        let status = unsafe {
            ffi::ds_rmsnorm_strided_bf16(input, stride, norm, normalized, m, self.k, eps, stream)
        };
        if status != 0 {
            return status;
        }
        unsafe { self.project_with_mode(normalized, output, m, staging, matmul, stream) }
    }
}

fn pack_expert_into_slot(store: &GgufWeightStore, prefix: &str, dst: &mut [u8]) -> Result<()> {
    for (projection, weight_off, scale_off, len) in [
        (1, EXP_W1_OFF, EXP_W1_SC_OFF, EXP_W1_BYTES),
        (2, EXP_W2_OFF, EXP_W2_SC_OFF, EXP_W2_BYTES),
        (3, EXP_W3_OFF, EXP_W3_SC_OFF, EXP_W3_BYTES),
    ] {
        let name = format!("{prefix}.w{projection}.weight");
        let meta = tensor_meta(store, &name)?;
        ensure!(
            meta.dtype == DType::MXFP4,
            "{name}: expected MXFP4, found {:?}",
            meta.dtype
        );
        let raw = store.tensor_bytes(&name)?;
        let scale_count = len / 16;
        ensure!(
            raw.len() == len + scale_count,
            "{name}: invalid MXFP4 byte length"
        );
        let (packed, tail) = dst[weight_off..scale_off + scale_count].split_at_mut(len);
        unpack_mxfp4(raw, packed, tail);
    }
    Ok(())
}

fn unpack_mxfp4(raw: &[u8], packed: &mut [u8], scales: &mut [u8]) {
    for ((block, dst), scale) in raw
        .as_chunks::<17>()
        .0
        .iter()
        .zip(packed.chunks_exact_mut(16))
        .zip(scales)
    {
        let (ue8m0, nibbles) = block.split_first().unwrap();
        *scale = *ue8m0;
        // GGML stores the first 16 nibbles in the low half of each byte.
        // The native CUDA kernel reads consecutive values from adjacent nibbles.
        for i in 0..8 {
            let a = nibbles[2 * i];
            let b = nibbles[2 * i + 1];
            dst[i] = (a & 15) | (b << 4);
            dst[i + 8] = (a >> 4) | (b & 0xf0);
        }
    }
}

mod dfly2;
mod head_shards;
mod peer_rows;
mod prefix_budget;
mod prefix_words;
mod live_experts;
use live_experts::LiveExperts;
use prefix_words::PrefixWords;

struct GgufExpertMatrix<'a> {
    format: DsGgufType,
    bytes: &'a [u8],
    disk_order: (usize, usize),
}

struct GgufExpertPrefill<'a> {
    decode: bool,
    staging: &'a DeviceBuf<u16>,
    busy_groups: &'a PinnedHostBuf<u32>,
    matmul: GgufMatmul,
    bf16_expert_prefill: GgufBf16ExpertPrefill,
    transfer: Option<ffi::DsGgufPrefillTransfer>,
    profile: bool,
    staged: bool,
}

struct GgufExperts {
    live: Option<LiveExperts>,
    _vram: DeviceBuf<u8>,
    cold_host: PinnedHostBuf<u8>,
    table: DeviceBuf<ffi::DsGgufExpertPtrs>,
    staged_table: Option<(DeviceBuf<ffi::DsGgufExpertPtrs>, Vec<ffi::DsGgufExpertPtrs>)>,
    host_table: Vec<ffi::DsGgufExpertPtrs>,
    uniform_formats: Option<(DsGgufType, DsGgufType)>,
    resident: Vec<bool>,
}

// SAFETY: Prefill workers read a stable placement and immutable weights. Only
// the scheduler updates the decode table, after the owning stage joins. Live
// DMA writes a separate unpublished slot, and the runner drains it on drop.
unsafe impl Send for GgufExperts {}
unsafe impl Sync for GgufExperts {}

fn expert_profile_counts(
    store: &GgufWeightStore,
    profile_layer: usize,
    count: usize,
) -> Option<Vec<u32>> {
    let root = store.model_dir().join("maya-ds4");
    let profile = std::fs::read(root.join("expert-profile.bin")).ok()?;
    let stride = ds41::N_ROUTED_EXPERTS * size_of::<u32>();
    let row = profile.get(profile_layer * stride..profile_layer * stride + count * size_of::<u32>())?;
    let counts = row.as_chunks::<4>().0;
    Some(counts.iter().map(|&bytes| u32::from_le_bytes(bytes)).collect())
}

fn expert_priority_order(store: &GgufWeightStore, layer: usize, count: usize) -> Vec<usize> {
    let mut order: Vec<_> = (0..count).collect();
    if let Some(counts) = expert_profile_counts(store, layer, count) {
        order.sort_by_key(|&expert| (std::cmp::Reverse(counts[expert]), expert));
    }
    order
}

impl GgufExperts {
    fn load(
        store: &GgufWeightStore,
        layer_prefix: &str,
        expert_order: Vec<usize>,
        hot_budget: usize,
        staging: &mut PinnedHostBuf<u8>,
        stream: &CudaStream,
    ) -> Result<(Self, usize, usize)> {
        let entries = Self::checkpoint_entries(store, layer_prefix, expert_order.len())?;
        Self::load_entries(&entries, expert_order, hot_budget, staging, stream)
    }

    fn checkpoint_entries<'a>(
        store: &'a GgufWeightStore,
        layer_prefix: &str,
        count: usize,
    ) -> Result<Vec<[GgufExpertMatrix<'a>; 3]>> {
        let mut entries = Vec::with_capacity(count);
        for expert in 0..count {
            let prefix = format!("{layer_prefix}.ffn.experts.{expert}");
            let matrix = |projection, n, k| -> Result<GgufExpertMatrix<'_>> {
                let name = format!("{prefix}.w{projection}.weight");
                let meta = tensor_meta(store, &name)?;
                ensure!(
                    meta.shape == [n, k],
                    "{name}: expected [{n}, {k}], found {:?}",
                    meta.shape
                );
                let format = gguf_format(meta.dtype).with_context(|| {
                    format!("{name}: no sm_86 routed kernel for {:?}", meta.dtype)
                })?;
                Ok(GgufExpertMatrix {
                    format,
                    bytes: store.tensor_bytes(&name)?,
                    disk_order: (meta.shard_idx, meta.file_offset),
                })
            };
            let d = ds41::HIDDEN_SIZE;
            let inter = ds41::MOE_INTERMEDIATE_SIZE;
            entries.push([
                matrix(1, inter, d)?,
                matrix(2, d, inter)?,
                matrix(3, inter, d)?,
            ]);
        }

        Ok(entries)
    }

    fn select_resident_experts(
        entries: &[[GgufExpertMatrix<'_>; 3]],
        expert_order: &[usize],
        hot_budget: usize,
    ) -> (Vec<bool>, usize, usize) {
        let mut hot = vec![false; entries.len()];
        let mut vram_bytes = 0;
        let mut host_bytes = 0;
        for &expert in expert_order {
            let bytes = entries[expert]
                .iter()
                .map(|m| m.bytes.len().next_multiple_of(16))
                .sum::<usize>();
            if vram_bytes + bytes <= hot_budget {
                hot[expert] = true;
                vram_bytes += bytes;
            } else {
                host_bytes += bytes;
            }
        }
        (hot, vram_bytes, host_bytes)
    }

    fn build_staged_table(&mut self, bank: &GgufColdExpertBank, stream: &CudaStream) -> Result<()> {
        ensure!(
            self.cold_host.len() <= bank.bytes.len(),
            "GGUF cold slab exceeds staging bank"
        );
        let mut descriptors = self.host_table.clone();
        for expert in &mut descriptors {
            if expert.is_vram == 0 {
                let bank_ptr = |src: *const u8| {
                    let offset = (src as usize) - self.cold_host.as_ptr() as usize;
                    bank.bytes.as_ptr().wrapping_add(offset)
                };
                expert.w1 = bank_ptr(expert.w1);
                expert.w2 = bank_ptr(expert.w2);
                expert.w3 = bank_ptr(expert.w3);
                expert.is_vram = 1;
            }
        }
        self.staged_table = Some((upload(&descriptors, stream)?, descriptors));
        Ok(())
    }

    fn load_entries(
        entries: &[[GgufExpertMatrix<'_>; 3]],
        expert_order: Vec<usize>,
        hot_budget: usize,
        staging: &mut PinnedHostBuf<u8>,
        stream: &CudaStream,
    ) -> Result<(Self, usize, usize)> {
        let (hot, _, _) = Self::select_resident_experts(entries, &expert_order, hot_budget);
        Self::load_entries_with_mask(entries, hot, staging, stream)
    }

    fn load_backbone(
        entries: &[[GgufExpertMatrix<'_>; 3]],
        mut hot: Vec<bool>,
        profile: &[u32],
        live_slots: Option<usize>,
        staging: &mut PinnedHostBuf<u8>,
        stream: &CudaStream,
    ) -> Result<(Self, usize, usize)> {
        let slots = if let Some(limit) = live_slots {
            LiveExperts::reserve(entries, &mut hot, profile, limit)
        } else {
            Vec::new()
        };
        let (mut experts, fixed, host_bytes) =
            Self::load_entries_with_mask(entries, hot, staging, stream)?;
        if slots.is_empty() {
            return Ok((experts, fixed, host_bytes));
        }
        let widths = entries[0].each_ref().map(|m| m.bytes.len());
        experts.live = Some(LiveExperts::new(&experts, &slots, widths, profile, stream)?);
        Ok((experts, fixed + slots.len() - 1, host_bytes))
    }

    fn load_entries_with_mask(
        entries: &[[GgufExpertMatrix<'_>; 3]],
        hot: Vec<bool>,
        staging: &mut PinnedHostBuf<u8>,
        stream: &CudaStream,
    ) -> Result<(Self, usize, usize)> {
        let count = entries.len();
        ensure!(hot.len() == count, "expert residency mask length mismatch");
        let uniform_formats = entries.first().and_then(|first| {
            let w13 = first[0].format;
            let w2 = first[1].format;
            entries
                .iter()
                .all(|[gate, down, up]| gate.format == w13 && up.format == w13 && down.format == w2)
                .then_some((w13, w2))
        });
        let mut vram_bytes = 0usize;
        let mut host_bytes = 0usize;
        for (matrices, &is_hot) in entries.iter().zip(&hot) {
            let bytes = matrices
                .iter()
                .map(|m| m.bytes.len().next_multiple_of(16))
                .sum::<usize>();
            if is_hot {
                vram_bytes += bytes;
            } else {
                host_bytes += bytes;
            }
        }

        let vram = DeviceBuf::<u8>::alloc(vram_bytes)?;
        let mut vram_offset = 0;
        let mut staged_bytes = 0;
        let mut host = PinnedHostBuf::<u8>::alloc(host_bytes)?;
        let mut host_offset = 0;
        // The checkpoint groups matrices by projection, so walking experts first
        // jumps between distant regions of the mmap and defeats disk readahead.
        let mut disk_order: Vec<_> = (0..count)
            .flat_map(|expert| (0..3).map(move |projection| (expert, projection)))
            .collect();
        disk_order.sort_unstable_by_key(|&(expert, projection)| entries[expert][projection].disk_order);
        let mut pointers = vec![[std::ptr::null(); 3]; count];
        for (expert, projection) in disk_order {
            let matrix = &entries[expert][projection];
            let padded = matrix.bytes.len().next_multiple_of(16);
            pointers[expert][projection] = if hot[expert] {
                ensure!(
                    padded <= staging.len(),
                    "GGUF expert matrix exceeds upload staging"
                );
                if staged_bytes + padded > staging.len() {
                    Self::upload_expert_chunk(
                        &vram,
                        vram_offset - staged_bytes,
                        staging,
                        staged_bytes,
                        stream,
                    )?;
                    staged_bytes = 0;
                }
                let offset = vram_offset;
                staging.as_mut_slice()[staged_bytes..staged_bytes + matrix.bytes.len()]
                    .copy_from_slice(matrix.bytes);
                staged_bytes += padded;
                vram_offset += padded;
                vram.as_ptr().wrapping_add(offset)
            } else {
                let offset = host_offset;
                host_offset += padded;
                host.as_mut_slice()[offset..offset + matrix.bytes.len()]
                    .copy_from_slice(matrix.bytes);
                host.as_ptr().wrapping_add(offset)
            };
        }
        let descriptors: Vec<_> = entries
            .iter()
            .zip(pointers)
            .zip(hot.iter().copied())
            .map(|((matrices, [w1, w2, w3]), is_hot)| ffi::DsGgufExpertPtrs {
                w1,
                w2,
                w3,
                dtype_w1: matrices[0].format as i32,
                dtype_w2: matrices[1].format as i32,
                dtype_w3: matrices[2].format as i32,
                is_vram: i32::from(is_hot),
            })
            .collect();
        Self::upload_expert_chunk(
            &vram,
            vram_offset - staged_bytes,
            staging,
            staged_bytes,
            stream,
        )?;
        let table = upload(&descriptors, stream)?;
        let hot_count = hot.iter().filter(|&&resident| resident).count();
        Ok((
            Self {
                live: None,
                _vram: vram,
                cold_host: host,
                table,
                staged_table: None,
                host_table: descriptors,
                uniform_formats,
                resident: hot,
            },
            hot_count,
            host_bytes,
        ))
    }

    fn upload_expert_chunk(
        vram: &DeviceBuf<u8>,
        offset: usize,
        staging: &PinnedHostBuf<u8>,
        bytes: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: The chunk fits both buffers. Wait before repacking the staging
        // allocation or returning it to the caller.
        check_cuda(
            unsafe {
                ffi::ds_cuda_memcpy_h2d(
                    vram.as_ptr().add(offset).cast_mut().cast(),
                    staging.as_ptr().cast(),
                    bytes,
                    stream.raw(),
                )
            },
            "upload GGUF expert chunk",
        )?;
        stream.sync()
    }

    fn run(
        &self,
        scratch: &ScratchBuffers,
        batch: usize,
        topk: usize,
        route_plan: Option<&DeviceBuf<i32>>,
        prefill: Option<GgufExpertPrefill<'_>>,
        stream: &CudaStream,
    ) -> Result<()> {
        let d = ds41::HIDDEN_SIZE;
        let inter = ds41::MOE_INTERMEDIATE_SIZE;
        let rows_per_launch = if route_plan.is_some() {
            GGUF_MAX_STAGE_ROWS
        } else {
            batch
        };
        let activations = if scratch.moe_act.is_empty() {
            &scratch.q
        } else {
            &scratch.moe_act
        };
        let live = self.live.as_ref().filter(|_| {
            prefill
                .as_ref()
                .is_some_and(|p| !p.staged && (!p.decode || batch <= GGUF_DECODE_ROWS))
        });
        let host_snapshot = live
            .filter(|_| prefill.as_ref().is_some_and(|p| !p.decode))
            .map(LiveExperts::prefill_descriptors)
            .transpose()?;
        let (table, host_table) = if let Some(live) = live {
            (
                &live.table,
                host_snapshot.as_ref().unwrap_or(&self.host_table),
            )
        } else if prefill.as_ref().is_some_and(|prefill| prefill.staged) {
            let (table, host_table) = self
                .staged_table
                .as_ref()
                .context("missing staged GGUF expert table")?;
            (table, host_table)
        } else {
            (&self.table, &self.host_table)
        };
        for first in (0..batch).step_by(rows_per_launch) {
            let rows = (batch - first).min(rows_per_launch);
            // SAFETY: Each launch handles a disjoint slice of the validated routing
            // and activation buffers. One stream owns the group plan and partials.
            // The stage owns the pinned route buffer until the synchronous host read.
            let status = unsafe {
                let input = scratch.h_norm.as_ptr().add(first * d);
                let ids = scratch.moe_indices.as_ptr().add(first * topk);
                let weights = scratch.moe_weights.as_ptr().add(first * topk);
                let act = activations.as_ptr().cast_mut().add(first * topk * inter);
                let out = scratch.sub_out_f32.as_ptr().cast_mut().add(first * d);
                let (m, topk, d, inter, count) = (
                    rows as i32,
                    topk as i32,
                    d as i32,
                    inter as i32,
                    table.len() as i32,
                );
                if let Some((w13, w2)) = self.uniform_formats {
                    // The grouped public wrapper synchronizes mapped inputs. The
                    // typed FFI uses the same grouped kernels when given workspace.
                    let (plan, partials) = route_plan.filter(|_| rows >= 2).map_or(
                        (std::ptr::null_mut(), std::ptr::null_mut()),
                        |plan| {
                            (
                                plan.as_ptr().cast_mut(),
                                scratch.moe_w2_partial_f32.as_ptr().cast_mut(),
                            )
                        },
                    );
                    if let Some((prefill, q8_plan)) = prefill.as_ref().zip(route_plan)
                        && prefill
                            .matmul
                            .supports(w13, rows * d as usize, prefill.staging)
                        && prefill.matmul.supports(
                            w2,
                            rows * topk as usize * inter as usize,
                            prefill.staging,
                        )
                    {
                        ffi::ds_gguf_q8_moe(
                            input,
                            ids,
                            weights,
                            table.as_ptr(),
                            act,
                            out,
                            m,
                            topk,
                            d,
                            inter,
                            ds41::SWIGLU_LIMIT,
                            count,
                            w13 as i32,
                            w2 as i32,
                            q8_plan.as_ptr().cast_mut(),
                            scratch.moe_w2_partial_f32.as_ptr().cast_mut(),
                            prefill.staging.as_ptr().cast_mut(),
                            prefill.staging.len(),
                            prefill.matmul.tensor(),
                            stream.raw(),
                        )
                    } else if let Some(prefill) =
                        prefill.as_ref().filter(|_| m >= 16 && !plan.is_null())
                    {
                        ffi::ds_gguf_moe_routed_prefill(
                            input,
                            ids,
                            weights,
                            table.as_ptr(),
                            host_table.as_ptr(),
                            act,
                            out,
                            m,
                            topk,
                            d,
                            inter,
                            ds41::SWIGLU_LIMIT,
                            count,
                            w13 as i32,
                            w2 as i32,
                            plan,
                            partials,
                            prefill.staging.as_ptr().cast_mut(),
                            prefill.staging.len(),
                            prefill.bf16_expert_prefill.minimum_routes(rows),
                            prefill.busy_groups.as_ptr().cast_mut(),
                            stream.raw(),
                            prefill.transfer
                                .as_ref()
                                .map_or(std::ptr::null(), std::ptr::from_ref),
                            i32::from(prefill.profile),
                        )
                    } else {
                        let mut selected = table.as_ptr();
                        if rows == 1
                            && topk == 6
                            && matches!(w2, DsGgufType::IQ3_XXS | DsGgufType::IQ3_S)
                            && let Some(work) = prefill.as_ref().filter(|p| p.decode)
                        {
                            check_cuda(
                                ffi::ds_gguf_iq3_decode_table(
                                    ids,
                                    selected,
                                    work.staging.as_ptr().cast_mut().cast(),
                                    work.staging.len() * size_of::<u16>(),
                                    count,
                                    w13 as i32,
                                    w2 as i32,
                                    &mut selected,
                                    stream.raw(),
                                ),
                                "stage selected Maya-S expert matrices",
                            )?;
                        }
                        ffi::ds_gguf_moe_routed_forward_typed(
                            input,
                            ids,
                            weights,
                            selected,
                            act,
                            out,
                            m,
                            topk,
                            d,
                            inter,
                            ds41::SWIGLU_LIMIT,
                            1.0,
                            1,
                            count,
                            w13 as i32,
                            w2 as i32,
                            plan,
                            partials,
                            stream.raw(),
                        )
                    }
                } else {
                    ffi::ds_gguf_moe_routed_forward_checked(
                        input,
                        ids,
                        weights,
                        table.as_ptr(),
                        act,
                        out,
                        m,
                        topk,
                        d,
                        inter,
                        ds41::SWIGLU_LIMIT,
                        1.0,
                        1,
                        count,
                        stream.raw(),
                    )
                }
            };
            check_cuda(status, "GGUF routed MoE forward")?;
        }
        Ok(())
    }
}

fn load_layer_slabs(
    store: &GgufWeightStore,
    layer_id: usize,
    max_experts: usize,
    hot_hbm_experts: usize,
    seed_hits: Option<&[u64]>,
    defer_gguf_experts: bool,
    staging: &mut PinnedHostBuf<u8>,
    stream: &CudaStream,
    on_phase: &mut dyn FnMut(&str),
) -> Result<(LayerWeights, usize, usize)> {
    let p = format!("layers.{layer_id}");
    let first = tensor_meta(store, &format!("{p}.ffn.experts.0.w1.weight"))?;
    let legacy = first.dtype == DType::MXFP4;
    let (gguf_experts, native_hot) = if legacy || defer_gguf_experts {
        (None, 0)
    } else {
        let bytes = (1..=3).try_fold(0usize, |bytes, projection| {
            let name = format!("{p}.ffn.experts.0.w{projection}.weight");
            Ok::<_, anyhow::Error>(bytes + tensor_meta(store, &name)?.byte_len.next_multiple_of(16))
        })?;
        let (experts, hot, _) = GgufExperts::load(
            store,
            &p,
            expert_priority_order(store, layer_id, max_experts),
            bytes * hot_hbm_experts,
            staging,
            stream,
        )?;
        (Some(experts), hot)
    };
    let legacy_experts = if legacy { max_experts } else { 0 };
    let hbm_exp = hot_hbm_experts.min(legacy_experts);
    let uva_exp = legacy_experts.saturating_sub(hbm_exp);

    on_phase("Ranking experts for HBM / host placement");
    // Rank experts for VRAM placement: prefer observed live-traffic seed counts when cached
    // (J-M-Recipes v26 Card AR6: eliminates cold-boot penalty on request #1), falling back to
    // first-principles extreme-value top-6 quantile score on clean boot!
    let mut ranked_ids: Vec<usize> = (0..legacy_experts).collect();
    if legacy_experts == ds41::N_ROUTED_EXPERTS
        && let (Ok(bias_bytes), Ok(w_u16)) = (
            store.tensor_bytes(&format!("{p}.ffn.gate.bias")),
            bf16_values(store, &format!("{p}.ffn.gate.weight")),
        )
    {
        let biases: &[f32] = unsafe {
            std::slice::from_raw_parts(bias_bytes.as_ptr().cast::<f32>(), bias_bytes.len() / 4)
        };
        let d = ds41::HIDDEN_SIZE;
        let scores: Vec<f32> = (0..legacy_experts)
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
                hits[b].cmp(&hits[a]).then_with(|| {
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
    let uva_ids = &ranked_ids[hbm_exp..legacy_experts];

    // 1. Pack hot HBM experts in sequential NVMe disk order `(shard_idx, file_offset)` across Zen 2 host cores
    //    into their target `slot_idx` inside pinned staging, then ONE PCIe H2D copy!
    let hbm_expert_slab = if hbm_exp > 0 {
        let hbm_bytes = hbm_exp * EXP_STRIDE;
        on_phase("Reading / packing hot checkpoint weights (host staging)");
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

    // 2. Pack ONLY the 54 cold mapped pinned DDR4 experts in sequential disk order, plus reserve 16 lazy
    //    spare slots/layer for on-demand evicted hot experts (saves ~60 GiB cudaHostAlloc + ~72 GiB
    //    boot memcpy while keeping full LFU hot-swap headroom across the bottom 96 HBM experts!).
    let shadow_floor_span = if legacy_experts == ds41::N_ROUTED_EXPERTS && uva_exp > 0 {
        96usize.min(hbm_exp)
    } else {
        0
    };
    let spare_uva_cnt = if legacy_experts == ds41::N_ROUTED_EXPERTS && uva_exp > 0 {
        16usize
    } else {
        0
    };
    let swap_floor_slot = hbm_exp.saturating_sub(shadow_floor_span);
    let mut uva_backing_slot = vec![-1i16; legacy_experts];
    let mut hbm_slot_of = vec![-1i16; legacy_experts];
    for (slot_idx, &orig_e) in hbm_ids.iter().enumerate() {
        hbm_slot_of[orig_e] = slot_idx as i16;
    }
    let uva_total_slots = if uva_exp > 0 { uva_exp + spare_uva_cnt } else { 0 };
    let uva_next_spare_slot = uva_exp;
    let uva_expert_slab = if uva_exp > 0 {
        on_phase("Allocating host-resident cold weight slabs");
        let mut uva_slab = PinnedHostBuf::<u8>::alloc(uva_total_slots * EXP_STRIDE)?;
        on_phase("Reading / packing cold checkpoint weights (pinned DDR4)");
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

    on_phase("Building HBM / host expert pointer tables");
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
        legacy_experts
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
    let kv_src_idx = kv_source_for_layer(layer_id);

    on_phase("Loading dense checkpoint weights & FP8 scale layouts");
    let engram = if max_experts == ds41::N_ROUTED_EXPERTS
        && (layer_id == 1 || layer_id == 14)
    {
        let gate_name = format!("{p}.engram.gate.weight");
        let gate = if let Some(meta) = store.get_meta(&gate_name) {
            ensure!(
                meta.shape == [ds41::HC_MULT, ds41::HIDDEN_SIZE],
                "{gate_name}: invalid folded gate shape"
            );
            EngramGateWeights::Folded(load_f32_vram(store, &gate_name, stream)?)
        } else {
            EngramGateWeights::Separate {
                query: load_u16_vram(store, &format!("{p}.engram.q_weight"), stream)?,
                key: load_u16_vram(store, &format!("{p}.engram.k_weight"), stream)?,
            }
        };
        Some(EngramLayerWeights {
            layer_hash_idx: usize::from(layer_id != 1),
            wkv: load_projection(store, &format!("{p}.engram.wkv"), stream)?,
            gate,
        })
    } else {
        None
    };

    let compressor = if max_experts == ds41::N_ROUTED_EXPERTS && matches!(layer_id, 2 | 8 | 14 | 20)
    {
        let src_i = kv_src_idx.unwrap();
        Some(CompressorWeights {
            ratio: compress_ratio,
            kv_src_idx: src_i,
            wkv: load_projection(store, &format!("{p}.attn.compressor.wkv"), stream)?,
            wgate: if compress_ratio > 1 {
                Some(load_projection(
                    store,
                    &format!("{p}.attn.compressor.wgate"),
                    stream,
                )?)
            } else {
                None
            },
            norm: load_u16_vram(store, &format!("{p}.attn.compressor.norm.weight"), stream)?,
        })
    } else {
        None
    };

    let indexer = if max_experts == ds41::N_ROUTED_EXPERTS
        && matches!(layer_id, 2 | 8 | 14 | 20 | 24 | 28 | 32 | 36)
    {
        let owns_k = matches!(layer_id, 2 | 8 | 14 | 20);
        Some(IndexerWeights {
            wq_b: load_projection(store, &format!("{p}.attn.indexer.wq_b"), stream)?,
            weights_proj: load_u16_vram(
                store,
                &format!("{p}.attn.indexer.weights_proj.weight"),
                stream,
            )?,
            wk: if owns_k {
                Some(load_u16_vram(
                    store,
                    &format!("{p}.attn.indexer.wk.weight"),
                    stream,
                )?)
            } else {
                None
            },
            k_norm: if owns_k {
                Some(load_u16_vram(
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

    let vision_bias_name = format!("{p}.ffn.gate.bias_vl");
    let gate_bias_vl = store.get_meta(&vision_bias_name)
        .map(|_| load_f32_vram(store, &vision_bias_name, stream))
        .transpose()?;
    let lw = LayerWeights {
        layer_id,
        compress_ratio,
        kv_src_idx,
        engram,
        compressor,
        indexer,
        attn_norm: load_u16_vram(store, &format!("{p}.attn_norm.weight"), stream)?,
        ffn_norm: load_u16_vram(store, &format!("{p}.ffn_norm.weight"), stream)?,
        hc_attn_fn: load_f32_vram(store, &format!("{p}.hc_attn_fn"), stream)?,
        hc_attn_scale: load_f32_vram(store, &format!("{p}.hc_attn_scale"), stream)?,
        hc_attn_base: load_f32_vram(store, &format!("{p}.hc_attn_base"), stream)?,
        hc_ffn_fn: load_f32_vram(store, &format!("{p}.hc_ffn_fn"), stream)?,
        hc_ffn_scale: load_f32_vram(store, &format!("{p}.hc_ffn_scale"), stream)?,
        hc_ffn_base: load_f32_vram(store, &format!("{p}.hc_ffn_base"), stream)?,
        wq_a_kv: load_stacked_projections(
            store,
            &format!("{p}.attn.wq_a"),
            &format!("{p}.attn.wkv"),
            stream,
        )?,
        q_norm: load_u16_vram(store, &format!("{p}.attn.q_norm.weight"), stream)?,
        wq_b: load_projection(store, &format!("{p}.attn.wq_b"), stream)?,
        kv_norm: load_u16_vram(store, &format!("{p}.attn.kv_norm.weight"), stream)?,
        attn_sink: load_f32_vram(store, &format!("{p}.attn.attn_sink"), stream)?,
        wo_a: load_grouped_projection(store, &format!("{p}.attn.wo_a"), stream)?,
        wo_b: load_projection(store, &format!("{p}.attn.wo_b"), stream)?,
        gate_weight: load_u16_vram(store, &format!("{p}.ffn.gate.weight"), stream)?,
        gate_bias: load_f32_vram(store, &format!("{p}.ffn.gate.bias"), stream)?,
        gate_bias_vl,
        shared_w2: load_projection(store, &format!("{p}.ffn.shared_experts.w2"), stream)?,
        shared_w13: load_stacked_projections(
            store,
            &format!("{p}.ffn.shared_experts.w1"),
            &format!("{p}.ffn.shared_experts.w3"),
            stream,
        )?,
        hbm_expert_slab,
        uva_expert_slab,
        n_routed_experts: max_experts,
        gguf_experts,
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
    let d = ds41::HIDDEN_SIZE;
    let q = ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM;
    let o = ds41::O_GROUPS * ds41::O_LORA_RANK;
    let inter = ds41::MOE_INTERMEDIATE_SIZE;
    for (name, w, n, k) in [
        ("attn.wq_a + attn.wkv", &lw.wq_a_kv, ds41::Q_LORA_RANK + ds41::HEAD_DIM, d),
        ("attn.wq_b", &lw.wq_b, q, ds41::Q_LORA_RANK),
        ("attn.wo_a", &lw.wo_a, o, q / ds41::O_GROUPS),
        ("attn.wo_b", &lw.wo_b, d, o),
        ("ffn.shared_experts.w1 + w3", &lw.shared_w13, 2 * inter, d),
        ("ffn.shared_experts.w2", &lw.shared_w2, d, inter),
    ] {
        ensure!(
            (w.n as usize, w.k as usize) == (n, k),
            "{p}.{name}: expected [{n}, {k}], found [{}, {}]", w.n, w.k
        );
    }
    on_phase("Finishing layer transfers & layout kernels (GPU wait)");
    stream.sync()?;

    let hot = hbm_exp + native_hot;
    Ok((lw, hot, max_experts - hot))
}

impl DsparkState {
    fn load(
        store: &GgufWeightStore,
        max_batch: usize,
        device: &RigCluster,
        stages: &[GpuExecCtx; ds_config::hw::NUM_GPUS],
        stage_rows: usize,
        greedy_proposals: usize,
    ) -> Result<Self> {
        // Reuse the mapped host embedding table on GPU 0 and the backbone LM head
        // on GPU 3 (GGUF_HEAD_GPU) instead of duplicating 873 MiB of weights in VRAM.
        device.set_device(GGUF_HEAD_GPU)?;
        let head_stream = &stages[GGUF_HEAD_GPU].stream;
        let main_proj = load_projection(store, "mtp.0.main_proj", head_stream)?;
        let main_norm = load_u16_vram(store, "mtp.0.main_norm.weight", head_stream)?;
        let main_hidden = DeviceBuf::alloc(stage_rows * 3 * ds41::HIDDEN_SIZE)?;
        let main_x_raw = DeviceBuf::alloc(WINDOW_RING_CAP * ds41::HIDDEN_SIZE)?;
        let main_x = DeviceBuf::alloc(WINDOW_RING_CAP * ds41::HIDDEN_SIZE)?;
        let markov_embed = load_u16_vram(store, "mtp.2.markov_head.embed.weight", head_stream)?;
        let markov_head = load_u16_vram(store, "mtp.2.markov_head.head.weight", head_stream)?;
        let draft_logits = DeviceBuf::alloc(ds41::DSPARK_BLOCK_SIZE * ds41::VOCAB_SIZE)?;
        let draft_logits_batch = DeviceBuf::alloc(12 * ds41::VOCAB_SIZE)?;
        device.set_device(DSPARK_GPU)?;
        let final_norm = load_u16_vram(store, "mtp.2.norm.weight", &stages[DSPARK_GPU].stream)?;
        let mut layers = Vec::with_capacity(ds41::NUM_MTP_LAYERS);
        for m_lid in 0..ds41::NUM_MTP_LAYERS {
            let gpu = dspark_layer_gpu(m_lid);
            device.set_device(gpu)?;
            let stream = &stages[gpu].stream;
            let p = format!("mtp.{m_lid}");
            let mut window_kv = DeviceBuf::alloc(max_batch * WINDOW_RING_CAP * ds41::HEAD_DIM)?;
            window_kv.zero_async(stream)?;

            layers.push(DsparkLayerWeights {
                attn_norm: load_u16_vram(store, &format!("{p}.attn_norm.weight"), stream)?,
                ffn_norm: load_u16_vram(store, &format!("{p}.ffn_norm.weight"), stream)?,
                hc_attn_fn: load_f32_vram(store, &format!("{p}.hc_attn_fn"), stream)?,
                hc_attn_scale: load_f32_vram(store, &format!("{p}.hc_attn_scale"), stream)?,
                hc_attn_base: load_f32_vram(store, &format!("{p}.hc_attn_base"), stream)?,
                hc_ffn_fn: load_f32_vram(store, &format!("{p}.hc_ffn_fn"), stream)?,
                hc_ffn_scale: load_f32_vram(store, &format!("{p}.hc_ffn_scale"), stream)?,
                hc_ffn_base: load_f32_vram(store, &format!("{p}.hc_ffn_base"), stream)?,
                wq_a_kv: load_stacked_projections(
                    store,
                    &format!("{p}.attn.wq_a"),
                    &format!("{p}.attn.wkv"),
                    stream,
                )?,
                wkv: load_projection(store, &format!("{p}.attn.wkv"), stream)?,
                q_norm: load_u16_vram(store, &format!("{p}.attn.q_norm.weight"), stream)?,
                wq_b: load_projection(store, &format!("{p}.attn.wq_b"), stream)?,
                kv_norm: load_u16_vram(store, &format!("{p}.attn.kv_norm.weight"), stream)?,
                attn_sink: load_f32_vram(store, &format!("{p}.attn.attn_sink"), stream)?,
                wo_a: load_grouped_projection(store, &format!("{p}.attn.wo_a"), stream)?,
                wo_b: load_projection(store, &format!("{p}.attn.wo_b"), stream)?,
                gate_weight: load_u16_vram(store, &format!("{p}.ffn.gate.weight"), stream)?,
                gate_bias: load_f32_vram(store, &format!("{p}.ffn.gate.bias"), stream)?,
                shared_w13: load_stacked_projections(
                    store,
                    &format!("{p}.ffn.shared_experts.w1"),
                    &format!("{p}.ffn.shared_experts.w3"),
                    stream,
                )?,
                shared_w2: load_projection(store, &format!("{p}.ffn.shared_experts.w2"), stream)?,
                experts: None,
                seed_hidden: DeviceBuf::alloc(WINDOW_RING_CAP * ds41::HIDDEN_SIZE)?,
                seed_kv: DeviceBuf::alloc(WINDOW_RING_CAP * ds41::HEAD_DIM)?,
                window_kv,
                self_kv: DeviceBuf::alloc(ds41::DSPARK_BLOCK_SIZE * ds41::HEAD_DIM)?,
                topk_indices: DeviceBuf::alloc(
                    ds41::DSPARK_BLOCK_SIZE * (ds41::SLIDING_WINDOW + ds41::DSPARK_BLOCK_SIZE),
                )?,
                next_attn_norm: if gpu == DSPARK_GPU {
                    DeviceBuf::alloc(0)?
                } else {
                    load_u16_vram(
                        store,
                        &format!("mtp.{}.attn_norm.weight", m_lid + 1),
                        stream,
                    )?
                },
            });
            stream.sync()?;
        }
        device.set_device(GGUF_HEAD_GPU)?;

        Ok(Self {
            main_proj,
            main_norm,
            final_norm,
            prompt_lookup: gguf_bool_env("DS_GGUF_EXACT_REF")? != Some(true)
                && gguf_bool_env("DS_DSPARK_PROMPT_LOOKUP")?
                    .unwrap_or(tensor_meta(store, "head.weight")?.dtype == DType::Q6_K),
            markov_embed,
            markov_head,
            layers,
            main_hidden,
            main_x_raw,
            main_x,
            d_seed_pos: PinnedHostBuf::alloc(max_batch)?,
            d_seed_slots: PinnedHostBuf::alloc(max_batch)?,
            d_draft_tids: PinnedHostBuf::alloc(ds41::DSPARK_BLOCK_SIZE)?,
            d_draft_pos: PinnedHostBuf::alloc(ds41::DSPARK_BLOCK_SIZE)?,
            d_draft_slots: PinnedHostBuf::alloc(ds41::DSPARK_BLOCK_SIZE)?,
            d_start_pos: PinnedHostBuf::alloc(1)?,
            d_out_ids: PinnedHostBuf::alloc(ds41::DSPARK_BLOCK_SIZE + 1)?,
            draft_logits,
            draft_logits_batch,
            d_batch_draft_ids: PinnedHostBuf::alloc(12)?,
            d_prob_temp: PinnedHostBuf::alloc(1)?,
            d_prob_top_p: PinnedHostBuf::alloc(1)?,
            d_prob_rng_u: PinnedHostBuf::alloc(ds41::DSPARK_BLOCK_SIZE)?,
            d_reject_params: PinnedHostBuf::alloc(6 * 8)?,
            d_reject_tokens: PinnedHostBuf::alloc(6 * (ds41::DSPARK_BLOCK_SIZE + 1))?,
            d_reject_count: PinnedHostBuf::alloc(6)?,
            draft_stage_graphs: std::array::from_fn(|_| None),
            draft_graph: None,
            greedy_proposals,
            draft_prob_graph: None,
            draft_prob_graph_k3: None,
            draft_prob_graph_k2: None,
            draft_prob_graph_k1: None,
            verify_prob_graph_b6: None,
            seed_graphs: HashMap::new(),
        })
    }
}

fn ptr_patch_stage(len: usize) -> Result<PinnedHostBuf<ffi::DsExpertPtrPatch>> {
    let null = std::ptr::null();
    let patch = ffi::DsExpertPtrPatch {
        dst: std::ptr::null_mut(),
        val: ffi::DsMxfp4ExpertPtrs {
            w1: null,
            w1_scale: null,
            w2: null,
            w2_scale: null,
            w3: null,
            w3_scale: null,
            is_hbm: 0,
        },
    };
    PinnedHostBuf::from_slice(&vec![patch; len])
}

fn mask_patch_stage(len: usize) -> Result<PinnedHostBuf<ffi::DsMaskPatch>> {
    let patch = ffi::DsMaskPatch {
        dst: std::ptr::null_mut(),
        bits: [0; 6],
    };
    PinnedHostBuf::from_slice(&vec![patch; len])
}

#[derive(Clone, Copy)]
enum RigLoad {
    Full,
    Probe,
}

impl RigLoad {
    fn requirements(self) -> (u64, usize) {
        match self {
            Self::Full => (18 * 1024, ds_config::hw::NUM_GPUS),
            Self::Probe => (1536, 1),
        }
    }
}

fn validate_full_checkpoint(store: &GgufWeightStore) -> Result<()> {
    for (name, shape, formats) in [
        (
            "embed.weight",
            [ds41::VOCAB_SIZE, ds41::HIDDEN_SIZE],
            &[DType::Q4_K, DType::Q8_0][..],
        ),
        (
            "head.weight",
            [ds41::VOCAB_SIZE, ds41::HIDDEN_SIZE],
            &[DType::Q6_K, DType::Q8_0][..],
        ),
    ] {
        let meta = tensor_meta(store, name)?;
        ensure!(
            meta.shape == shape && formats.contains(&meta.dtype),
            "{name}: expected {shape:?} in {formats:?}, found {:?} {:?}",
            meta.shape,
            meta.dtype
        );
    }
    let unsupported: std::collections::BTreeSet<_> = store
        .iter_metas()
        .filter(|m| {
            m.name.starts_with("layers.")
                && m.name.contains(".ffn.experts.")
                && m.name.ends_with(".weight")
        })
        .filter(|m| gguf_format(m.dtype).is_none())
        .map(|m| format!("{:?}", m.dtype))
        .collect();
    ensure!(
        unsupported.is_empty(),
        "full runner requires native sm_86 routed kernels for {}",
        unsupported.into_iter().collect::<Vec<_>>().join(", ")
    );
    Ok(())
}

fn check_rig_headroom(max_batch: usize, mode: RigLoad) -> Result<()> {
    use ds_config::hw;
    ensure!(
        (1..=hw::MAX_CONCURRENT_SLOTS).contains(&max_batch),
        "requested {max_batch} slots, expected 1..={}",
        hw::MAX_CONCURRENT_SLOTS
    );
    let processes = std::process::Command::new("ps")
        .args(["-eo", "comm="])
        .output()?;
    ensure!(
        processes.status.success(),
        "could not check project-maya state"
    );
    let live_maya = String::from_utf8_lossy(&processes.stdout)
        .lines()
        .any(|name| {
            matches!(
                name.trim(),
                "project-maya" | "maya-ds4" | "maya" | "maya-ik2" | "maya.py" | "maya-switch"
            )
        });
    ensure!(
        !live_maya,
        "project-maya is running. The rig requires an operator-approved GPU window."
    );

    let (required_mib, gpu_count) = mode.requirements();
    let free = crate::metrics::read_rig_vram_free_mib()
        .context("could not verify free VRAM on the fixed RTX 3090s for the project-maya rig")?;
    for (gpu, &free_mib) in free[..gpu_count].iter().enumerate() {
        ensure!(
            free_mib >= required_mib,
            "RTX 3090 {gpu} has {free_mib} MiB free, needs {required_mib} MiB. Check whether project-maya or another process is using it."
        );
    }
    Ok(())
}

fn init_rig(mode: RigLoad) -> Result<RigCluster> {
    let (required_mib, gpu_count) = mode.requirements();
    if std::env::var_os("CUDA_VISIBLE_DEVICES").is_none() {
        // Setting the process environment is only safe before other threads start.
        let mut tasks = std::fs::read_dir("/proc/self/task")?;
        ensure!(
            tasks.nth(1).is_none(),
            "set CUDA_VISIBLE_DEVICES to the fixed RTX 3090 UUID list before starting worker threads"
        );
    }
    // SAFETY: Real runner loading is a startup operation before CUDA work is launched.
    unsafe { RigCluster::configure_visibility()? };
    let device = RigCluster::init()?;
    for (gpu, &free_bytes) in device.free_bytes_per_gpu[..gpu_count].iter().enumerate() {
        ensure!(
            free_bytes / (1024 * 1024) >= required_mib as usize,
            "RTX 3090 {gpu} no longer has {required_mib} MiB free. Check project-maya and other GPU processes."
        );
    }
    Ok(device)
}

impl RigModelRunner {
    /// Load layer 0 and sixteen routed experts on GPU 0 for kernel profiling.
    ///
    /// # Errors
    /// Returns an error without an idle rig, 1.5 GiB of free VRAM on GPU 0,
    /// or the required layer tensors and kernels.
    pub fn load_single_layer_probe(store: &GgufWeightStore, max_batch: usize) -> Result<Self> {
        let t0 = Instant::now();
        check_rig_headroom(max_batch, RigLoad::Probe)?;
        let first = tensor_meta(store, "layers.0.ffn.experts.0.w1.weight")?;
        let legacy = first.dtype == DType::MXFP4;
        ensure!(
            legacy || gguf_format(first.dtype).is_some(),
            "{}: no sm_86 routed kernel for {:?}", first.name, first.dtype
        );
        let device = init_rig(RigLoad::Probe)?;
        check_cuda(unsafe { ffi::ds_cublaslt_init() }, "cublaslt_init")?;
        let stream = device.create_stream_with_priority(true)?;
        let aux_stream = device.create_stream_with_priority(false)?;
        let swap_stream = device.create_stream_with_priority(false)?;
        let step_arena = PinnedArena::new(16 * 1024 * 1024)?;

        let mut staging = PinnedHostBuf::<u8>::alloc(12 * EXP_STRIDE)?;
        let (l0, hbm_exp, uva_exp) = load_layer_slabs(
            store,
            0,
            16,
            12,
            None,
            false,
            &mut staging,
            &stream,
            &mut |_| {},
        )?;

        let final_norm = load_u16_vram(store, "norm.weight", &stream)?;
        let rope_cos_sin = precompute_yarn_cos_sin(
            ds41::QK_ROPE_HEAD_DIM,
            RIG_ACTUAL_MAX_CONTEXT_TOKENS,
            0,
            10_000.0,
            16.0,
            32.0,
            1.0,
        )?;
        let rope_cos_sin_sw = precompute_yarn_cos_sin(
            ds41::QK_ROPE_HEAD_DIM,
            RIG_ACTUAL_MAX_CONTEXT_TOKENS,
            0,
            10_000.0,
            16.0,
            32.0,
            1.0,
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
            "Loaded real DeepSeek-V4.1 Layer-0 probe on server60"
        );

        Ok(Self {
            gguf_pipeline: None,
            device,
            aux_stream,
            swap_stream,
            pending_swaps: VecDeque::new(),
            swap_events: Vec::new(),
            swap_ev_cursor: 0,
            commit_ptr_stage: [ptr_patch_stage(1)?, ptr_patch_stage(1)?],
            commit_mask_stage: [mask_patch_stage(1)?, mask_patch_stage(1)?],
            commit_stage_bank: 0,
            evict_ptr_stage: ptr_patch_stage(1)?,
            evict_mask_stage: mask_patch_stage(1)?,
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
            engram_epoch: 0,
            dspark: None,
            dfly2: None,
            dfly2_capture: None,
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

    /// Load the forty-layer Project Maya checkpoint and its Engram tables.
    ///
    /// # Errors
    /// Returns an error while Project Maya is active, when any device has less
    /// than 18 GiB free, or when the checkpoint requires unsupported kernels.
    pub fn load_full(store: &GgufWeightStore, max_batch: usize) -> Result<Self> {
        let owned = Arc::new(GgufWeightStore::open(
            store.model_dir(),
            ds_config::hw::DEFAULT_HOT_EXPERTS_PER_LAYER,
        )?);
        Self::load_full_with_engram(owned, None, max_batch, |_| {})
    }

    /// Load the full checkpoint with startup progress and an optional prebuilt Engram hasher.
    ///
    /// # Errors
    /// Returns an error if the checkpoint, rig state, or Engram metadata is incompatible.
    pub fn load_full_with_engram<F: FnMut(&str)>(
        store: Arc<GgufWeightStore>,
        engram_hasher: Option<Arc<EngramHasher>>,
        max_batch: usize,
        mut on_phase: F,
    ) -> Result<Self> {
        let engram_hasher = engram_hasher.map_or_else(
            || EngramHasher::from_model_dir(store.model_dir()).map(Arc::new),
            Ok,
        )?;
        Self::load_full_inner(store, engram_hasher, max_batch, &mut on_phase)
    }

    fn load_gguf_gpu_layers(
        store: &GgufWeightStore,
        device: RigCluster,
        gpu: usize,
        stage: &mut GpuExecCtx,
        cold_banks: usize,
        use_dspark: bool,
        large_layer_slots: usize,
        mut dspark_layer: Option<(usize, &mut DsparkLayerWeights)>,
    ) -> Result<(Vec<LayerWeights>, usize, usize)> {
        device.set_device(gpu)?;
        let (first, end) = ds_config::hw::PIPELINE_LAYER_RANGES[gpu];
        let live_slots = stage.live_transfer.as_ref().map(|_| large_layer_slots);
        let mut staging = PinnedHostBuf::alloc(GGUF_UPLOAD_CHUNK_BYTES)?;
        let mut layers = Vec::with_capacity(end - first);
        // Reserve all dense tensors before dividing the remaining VRAM among experts.
        for lid in first..end {
            let (weights, _, _) = load_layer_slabs(
                store,
                lid,
                ds41::N_ROUTED_EXPERTS,
                0,
                None,
                true,
                &mut staging,
                &stage.stream,
                &mut |_| {},
            )
            .with_context(|| format!("load dense weights for layer {lid} on GPU {gpu}"))?;
            layers.push(weights);
        }

        let (free_before, total) = device.mem_info_dev(gpu)?;
        // Account for the compressed KV view already allocated when the
        // runtime reserve is applied. The index-key view is allocated from
        // the remaining reserve after weight placement.
        let reserve =
            GGUF_EXPERT_RESERVE_BYTES + GGUF_GRAPH_HEADROOM_BYTES + EXPERT_ALLOC_PADDING_BYTES
                - stage.prefill_compressed_kv.len() * size_of::<u16>();
        let matrices = (first..end)
            .map(|lid| {
                GgufExperts::checkpoint_entries(
                    store,
                    &format!("layers.{lid}"),
                    ds41::N_ROUTED_EXPERTS,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let mtp_matrices = if let Some((m_lid, _)) = dspark_layer.as_ref() {
            Some((
                *m_lid,
                GgufExperts::checkpoint_entries(
                    store,
                    &format!("mtp.{m_lid}"),
                    ds41::DSPARK_N_ROUTED_EXPERTS,
                )?,
            ))
        } else {
            None
        };
        let global_knapsack_enabled = cold_banks == 0
            && std::env::var_os("DS_GGUF_GLOBAL_KNAPSACK").as_deref()
                != Some(std::ffi::OsStr::new("0"));
        let bb_profiles: Option<Vec<Vec<u32>>> = if global_knapsack_enabled {
            (first..end)
                .map(|lid| expert_profile_counts(store, lid, ds41::N_ROUTED_EXPERTS))
                .collect()
        } else {
            None
        };
        let mtp_profile = if global_knapsack_enabled {
            mtp_matrices.as_ref().and_then(|(m_lid, _)| {
                expert_profile_counts(
                    store,
                    ds41::NUM_HIDDEN_LAYERS + *m_lid,
                    ds41::DSPARK_N_ROUTED_EXPERTS,
                )
            })
        } else {
            None
        };

        let mut hbm_experts = 0;
        let mut uva_bytes = 0;
        if let Some(bb_counts) = bb_profiles
            && (mtp_matrices.is_none() || mtp_profile.is_some())
        {
            // Global per-GPU knapsack: every MiB of VRAM goes to the expert with
            // the highest probability of being touched per step, which directly
            // maximizes PCIe time saved per byte of VRAM across backbone + DSpark.
            let available = free_before.saturating_sub(reserve);
            let bb_rows: i32 = if use_dspark { 6 } else { 1 };
            // Each mapped MXFP4 draft expert is 18.8 MiB (~3x a backbone expert), so
            // evicting active draft experts costs more in draft latency than it saves
            // in verify. Default weight=1000 keeps all active DSpark experts in VRAM
            // while still reclaiming ~1.7 GiB of zero-count dead DSpark experts.
            let dspark_weight: f64 = std::env::var("DS_DSPARK_EXPERT_WEIGHT")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(1000.0);
            let mut items: Vec<(f64, usize, bool, usize, usize)> =
                Vec::with_capacity(layers.len() * ds41::N_ROUTED_EXPERTS + ds41::DSPARK_N_ROUTED_EXPERTS);
            for (local_idx, (entries, counts)) in matrices.iter().zip(&bb_counts).enumerate() {
                let sum: f64 = counts.iter().map(|&c| f64::from(c)).sum::<f64>().max(1.0);
                for (expert, mats) in entries.iter().enumerate() {
                    let p = f64::from(counts[expert]) / sum;
                    let q = (ds41::NUM_EXPERTS_PER_TOK as f64 * p).min(1.0);
                    let score = 1.0 - (1.0 - q).powi(bb_rows);
                    let bytes = mats
                        .iter()
                        .map(|m| m.bytes.len().next_multiple_of(16))
                        .sum::<usize>();
                    items.push((score, bytes, false, local_idx, expert));
                }
            }
            if let (Some((m_lid, entries)), Some(counts)) = (&mtp_matrices, &mtp_profile) {
                let sum: f64 = counts.iter().map(|&c| f64::from(c)).sum::<f64>().max(1.0);
                for (expert, mats) in entries.iter().enumerate() {
                    let p = f64::from(counts[expert]) / sum;
                    let q = (ds41::DSPARK_NUM_EXPERTS_PER_TOK as f64 * p).min(1.0);
                    let score = dspark_weight * (1.0 - (1.0 - q).powi(ds41::DSPARK_BLOCK_SIZE as i32));
                    let bytes = mats
                        .iter()
                        .map(|m| m.bytes.len().next_multiple_of(16))
                        .sum::<usize>();
                    items.push((score, bytes, true, *m_lid, expert));
                }
            }
            items.sort_by(|a, b| {
                b.0.total_cmp(&a.0)
                    .then_with(|| (a.2, a.3, a.4).cmp(&(b.2, b.3, b.4)))
            });
            let mut bb_masks = vec![vec![false; ds41::N_ROUTED_EXPERTS]; layers.len()];
            let mut mtp_mask = vec![false; ds41::DSPARK_N_ROUTED_EXPERTS];
            let mut used = 0usize;
            for &(_, bytes, is_mtp, idx, expert) in &items {
                if used + bytes <= available {
                    used += bytes;
                    if is_mtp {
                        mtp_mask[expert] = true;
                    } else {
                        bb_masks[idx][expert] = true;
                    }
                }
            }
            if let (Some((m_lid, dspark_l)), Some((_, entries))) =
                (dspark_layer.as_mut(), mtp_matrices.as_ref())
            {
                let (experts, hot, host_bytes) = GgufExperts::load_entries_with_mask(
                    entries,
                    mtp_mask,
                    &mut staging,
                    &stage.stream,
                )
                .with_context(|| format!("load DSpark routed experts for mtp.{m_lid} on GPU {gpu}"))?;
                ensure!(
                    experts.uniform_formats == Some((DsGgufType::MXFP4, DsGgufType::MXFP4)),
                    "mtp.{m_lid}: expected native MXFP4 draft experts"
                );
                info!(
                    layer = *m_lid,
                    gpu,
                    hot_experts = hot,
                    host_bytes,
                    "Loaded GGUF DSpark experts (knapsack)"
                );
                dspark_l.experts = Some(experts);
            }
            for (((lid, layer), entries), mask) in
                (first..end).zip(&mut layers).zip(matrices).zip(bb_masks)
            {
                if lid + 1 < end {
                    store.prefetch_layer(lid + 1);
                }
                let (experts, hot, host_bytes) = GgufExperts::load_backbone(
                    &entries,
                    mask,
                    &bb_counts[lid - first],
                    live_slots,
                    &mut staging,
                    &stage.stream,
                )
                .with_context(|| format!("load routed experts for layer {lid} on GPU {gpu}"))?;
                layer.gguf_experts = Some(experts);
                hbm_experts += hot;
                uva_bytes += host_bytes;
                info!(
                    gpu,
                    layer = lid,
                    hbm_experts = hot,
                    "Loaded native GGUF layer"
                );
            }
        } else {
            if let (Some((m_lid, dspark_l)), Some((_, entries))) =
                (dspark_layer.as_mut(), mtp_matrices.as_ref())
            {
                let n_exp = ds41::DSPARK_N_ROUTED_EXPERTS;
                let total_bytes: usize = entries
                    .iter()
                    .flat_map(|mats| mats.iter())
                    .map(|m| m.bytes.len().next_multiple_of(16))
                    .sum();
                let (experts, hot, host_bytes) = GgufExperts::load_entries(
                    entries,
                    (0..n_exp).collect(),
                    total_bytes,
                    &mut staging,
                    &stage.stream,
                )
                .with_context(|| format!("load DSpark routed experts for mtp.{m_lid} on GPU {gpu}"))?;
                ensure!(
                    experts.uniform_formats == Some((DsGgufType::MXFP4, DsGgufType::MXFP4)),
                    "mtp.{m_lid}: expected native MXFP4 draft experts"
                );
                info!(
                    layer = *m_lid,
                    gpu,
                    hot_experts = hot,
                    host_bytes,
                    "Loaded GGUF DSpark experts"
                );
                dspark_l.experts = Some(experts);
            }
            let (free_for_backbone, _) = device.mem_info_dev(gpu)?;
            let orders: Vec<_> = (first..end)
                .map(|lid| expert_priority_order(store, lid, ds41::N_ROUTED_EXPERTS))
                .collect();
            let profiles: Vec<_> = (first..end)
                .map(|lid| {
                    expert_profile_counts(store, lid, ds41::N_ROUTED_EXPERTS)
                        .unwrap_or_else(|| vec![0; ds41::N_ROUTED_EXPERTS])
                })
                .collect();
            let staged_budget = if cold_banks == 0 {
                None
            } else {
                let available = free_for_backbone.saturating_sub(reserve);
                let mut bank_bytes = 0;
                let budget = loop {
                    let staging_bytes = cold_banks * bank_bytes;
                    ensure!(
                        staging_bytes <= available,
                        "GPU {gpu} cannot reserve {cold_banks} GGUF cold expert banks"
                    );
                    let budget = (available - staging_bytes) / layers.len();
                    let needed = matrices
                        .iter()
                        .zip(&orders)
                        .zip(&profiles)
                        .map(|((entries, order), profile)| {
                            let (mut hot, _, host) =
                                GgufExperts::select_resident_experts(entries, order, budget);
                            let Some(limit) = live_slots else {
                                return host;
                            };
                            let slots = LiveExperts::reserve(entries, &mut hot, profile, limit);
                            host + slots.len()
                                * entries[0]
                                    .iter()
                                    .map(|m| m.bytes.len().next_multiple_of(16))
                                    .sum::<usize>()
                        })
                        .max()
                        .unwrap_or_default();
                    if needed <= bank_bytes {
                        break budget;
                    }
                    bank_bytes = needed.next_multiple_of(2 * 1024 * 1024);
                };
                stage.cold_expert_slabs = Some(GgufColdExpertSlabs::allocate(
                    &device, cold_banks, bank_bytes,
                )?);
                info!(
                    gpu,
                    cold_banks, bank_bytes, "Reserved packed GGUF cold expert banks"
                );
                Some(budget)
            };
            for (((lid, layer), entries), order) in
                (first..end).zip(&mut layers).zip(matrices).zip(orders)
            {
                if lid + 1 < end {
                    store.prefetch_layer(lid + 1);
                }
                let budget = if let Some(budget) = staged_budget {
                    budget
                } else {
                    let (free, _) = device.mem_info_dev(gpu)?;
                    free.saturating_sub(reserve) / (end - lid)
                };
                let (mask, _, _) = GgufExperts::select_resident_experts(&entries, &order, budget);
                let (mut experts, hot, host_bytes) = GgufExperts::load_backbone(
                    &entries,
                    mask,
                    &profiles[lid - first],
                    live_slots,
                    &mut staging,
                    &stage.stream,
                )
                .with_context(|| format!("load routed experts for layer {lid} on GPU {gpu}"))?;
                if let Some(slabs) = &stage.cold_expert_slabs {
                    experts.build_staged_table(slabs.bank(lid), &stage.stream)?;
                }
                layer.gguf_experts = Some(experts);
                hbm_experts += hot;
                uva_bytes += host_bytes;
                info!(
                    gpu,
                    layer = lid,
                    hbm_experts = hot,
                    "Loaded native GGUF layer"
                );
            }
        }
        if stage.live_transfer.is_some() {
            let caches = layers
                .iter()
                .filter_map(|l| l.gguf_experts.as_ref()?.live.as_ref());
            let (count, bytes) =
                caches.fold((0usize, 0usize), |(n, b), c| (n + 1, b + c.capacity()));
            info!(
                gpu,
                layers = count,
                cache_bytes = bytes,
                "GGUF live decode expert placement"
            );
        }
        let uva_experts = (end - first) * ds41::N_ROUTED_EXPERTS - hbm_experts;
        let (free_after, _) = device.mem_info_dev(gpu)?;
        info!(
            gpu,
            total_bytes = total,
            free_before,
            free_after,
            hbm_experts,
            uva_experts,
            uva_bytes,
            "HBM_AFTER_LOAD"
        );
        Ok((layers, hbm_experts, uva_experts))
    }

    fn load_full_inner(
        owned_store: Arc<GgufWeightStore>,
        engram_hasher: Arc<EngramHasher>,
        max_batch: usize,
        on_phase: &mut dyn FnMut(&str),
    ) -> Result<Self> {
        let store = owned_store.as_ref();
        let t0 = Instant::now();
        let drafter = std::env::var_os("DS_DRAFTER");
        let use_dspark = match drafter.as_deref().and_then(std::ffi::OsStr::to_str) {
            Some("dspark") => {
                ensure!(
                    store.get_meta("mtp.0.main_proj.weight").is_some(),
                    "DS_DRAFTER=dspark requires a checkpoint with DSpark weights"
                );
                true
            }
            Some("dfly2" | "none") => false,
            None if drafter.is_none() => {
                std::env::var_os("DS_DISABLE_DSPARK").as_deref()
                    != Some(std::ffi::OsStr::new("1"))
                    && store.get_meta("mtp.0.main_proj.weight").is_some()
            }
            _ => bail!("DS_DRAFTER must be dspark, dfly2, or none"),
        };
        let dfly2_weights = (drafter.as_deref() == Some(std::ffi::OsStr::new("dfly2")))
            .then(GgufWeightStore::open_dfly2)
            .transpose()?;
        on_phase("Checking the four RTX 3090s for VRAM headroom");
        check_rig_headroom(max_batch, RigLoad::Full)?;
        validate_full_checkpoint(store)?;
        EngramTables::from_store(store)?;
        let device = init_rig(RigLoad::Full)?;

        on_phase("Reserving native KV and per-GPU scratch");
        let prefill = GgufPrefillLayout::from_env()?;
        let mirror_index_keys = gguf_bool_env("DS_GGUF_PREFILL_INDEX_KEYS_DEVICE")?.unwrap_or(true);
        let activation_mode = GgufActivationMode::from_env()?;
        let q8_projections = GgufQ8Projections::from_env()?;
        let exact_reference = gguf_bool_env("DS_GGUF_EXACT_REF")? == Some(true);
        let pipeline_verify =
            gguf_bool_env("DS_GGUF_PIPELINE_VERIFY")?.unwrap_or(true) && !exact_reference;
        let bf16_dense_min_rows = if exact_reference {
            None
        } else {
            match gguf_bool_env("DS_GGUF_BF16_DENSE")? {
                Some(true) => Some(GGUF_TRIAL_BF16_MIN_ROWS),
                Some(false) => None,
                // The long-form coherence check regressed with BF16 staging
                // in short prompts. Stage BF16 weights for bulk prefill.
                None => Some(GGUF_DEFAULT_BF16_MIN_ROWS),
            }
        };
        let bf16_expert_prefill = GgufBf16ExpertPrefill::from_env(exact_reference)?;
        let mut gpu_contexts = Vec::with_capacity(ds_config::hw::NUM_GPUS);
        for gpu in 0..ds_config::hw::NUM_GPUS {
            gpu_contexts.push(GpuExecCtx::new(&device, gpu, max_batch, prefill)?);
        }
        let mut gpus: [GpuExecCtx; ds_config::hw::NUM_GPUS] = gpu_contexts
            .try_into()
            .map_err(|_| anyhow::anyhow!("expected four GPU execution contexts"))?;
        let last_gpu = gpus.len() - 1;
        device.set_device(0)?;
        let stream = device.create_stream_with_priority(true)?;
        let aux_stream = device.create_stream_with_priority(false)?;
        let swap_stream = device.create_stream_with_priority(false)?;
        let step_arena = PinnedArena::new(64 * 1024 * 1024)?;
        let device_index = gguf_bool_env("DS_GGUF_DEVICE_INDEX_KEYS")?.unwrap_or(true);
        let mut scratch = ScratchBuffers::alloc_for_device(
            0,
            max_batch,
            prefill.batch_rows(),
            0,
            ScratchPlacement::PipelineShared {
                window_rows: prefill.stage_rows,
                device_index,
            },
        )?;

        // Reserve the canonical BF16 index on each compressor owner before placing experts.
        if device_index {
            for (source, &rows) in scratch.compress_max_lens.iter().enumerate() {
                device.set_device(compressor_gpu(source))?;
                scratch
                    .device_index_keys
                    .push(DeviceBuf::alloc(max_batch * rows * ds41::INDEX_HEAD_DIM)?);
            }
            device.set_device(0)?;
        }

        on_phase("Loading native GGUF weights across the four GPUs");
        if mirror_index_keys {
            for (gpu, stage) in gpus.iter_mut().enumerate() {
                let device_lens =
                    (!scratch.device_index_keys.is_empty()).then_some(&scratch.compress_max_lens);
                let rows = prefill.index_mirror_rows(gpu, device_lens);
                if rows > 0 {
                    device.set_device(gpu)?;
                    let keys = DeviceBuf::alloc(rows * ds41::INDEX_HEAD_DIM)?;
                    let mut zero_slots = DeviceBuf::alloc(GGUF_INDEXER_ROWS)?;
                    zero_slots.zero_async(&stage.stream)?;
                    stage.stream.sync()?;
                    stage.prefill_index_keys = Some(PrefillIndexKeyMirror { keys, zero_slots });
                }
            }
            device.set_device(0)?;
        }
        if gguf_bool_env("DS_GGUF_GATHER_VALUES")?.unwrap_or(true) && !exact_reference {
            for (gpu, stage) in gpus.iter_mut().enumerate() {
                device.set_device(gpu)?;
                stage.selected_values = Some(DecodeSelectedValues {
                    values: DeviceBuf::alloc(GGUF_DECODE_ROWS * ds41::INDEX_TOPK * ds41::HEAD_DIM)?,
                    indices: DeviceBuf::alloc(
                        GGUF_DECODE_ROWS * (ds41::SLIDING_WINDOW + ds41::INDEX_TOPK),
                    )?,
                });
            }
            device.set_device(0)?;
        }
        let split_attention_rows = gguf_bool_env("DS_GGUF_PEER_ROWS")?.unwrap_or(true)
            && !use_dspark
            && dfly2_weights.is_none()
            && !exact_reference
            && !(activation_mode.decode && q8_projections.attention);
        if split_attention_rows {
            for (gpu, stage) in gpus.iter_mut().enumerate() {
                stage.peer_rows = peer_rows::PeerRows::load(gpu, store, &device)?;
            }
            device.set_device(0)?;
        }
        let embed = GgufEmbedding::load(store)?;
        device.set_device(last_gpu)?;
        let final_norm = load_u16_vram(store, "norm.weight", &gpus[last_gpu].stream)?;
        let head = load_projection(store, "head", &gpus[last_gpu].stream)?;
        // The paired-acceptance workload was qualified on the Mix-128G head.
        let pair_verify = gguf_bool_env("DS_GGUF_PAIR_VERIFY")?
            .or((head.dtype != DType::Q6_K).then_some(true));
        let head_shards = if !exact_reference
            && gguf_bool_env("DS_GGUF_SHARD_HEAD")?
                .unwrap_or(head.dtype == DType::Q6_K && dfly2_weights.is_none())
        {
            head_shards::HeadShards::load(store, &device, &head)?
        } else {
            None
        };

        // Reserve draft dense weights after scratch and KV, before the joint
        // per-GPU backbone + DSpark expert knapsack budget.
        let mut dspark = if use_dspark {
            let greedy_proposals = match std::env::var_os("DS_DSPARK_GREEDY_K") {
                Some(value) if value == "5" => 5,
                None if pipeline_verify => 5,
                _ => 4,
            };
            on_phase("Loading native GGUF DSpark layers on GPUs 0, 1, and 2");
            Some(
                DsparkState::load(
                    store,
                    max_batch,
                    &device,
                    &gpus,
                    prefill.stage_rows,
                    greedy_proposals,
                )
                .context("load native GGUF DSpark")?,
            )
        } else {
            None
        };
        let (dfly2, dfly2_capture) = if let Some(weights) = dfly2_weights {
            on_phase("Loading native GGUF DFly2 on GPUs 0, 1, and 2");
            (
                Some(dfly2::Dfly2::load(&weights, &device)?),
                Some(dfly2::TargetCapture::alloc(max_batch)?),
            )
        } else {
            (None, None)
        };
        let cold_banks = GgufColdExpertSlabs::from_env()?;
        store.advise_engram_random();
        // Four extra movable experts on large Maya-S layers cost 1.64 GiB of pinned
        // backing. Four device-owned KV index slots save 1.875 GiB of host staging.
        let large_layer_slots = if device_index && max_batch == 4 && head.dtype == DType::Q8_0
            && !use_dspark && dfly2.is_none() && !exact_reference
        {
            8
        } else {
            4
        };
        let (layers, hbm_total, uva_total) = std::thread::scope(|scope| -> Result<_> {
            let mut dspark_by_gpu: [Option<(usize, &mut DsparkLayerWeights)>; ds_config::hw::NUM_GPUS] =
                std::array::from_fn(|_| None);
            if let Some(dsp) = dspark.as_mut() {
                for (m_lid, layer) in dsp.layers.iter_mut().enumerate() {
                    let gpu = dspark_layer_gpu(m_lid);
                    dspark_by_gpu[gpu] = Some((m_lid, layer));
                }
            }
            let workers: Vec<_> = gpus
                .iter_mut()
                .zip(dspark_by_gpu)
                .enumerate()
                .map(|(gpu, (stage, dspark_layer))| {
                    scope.spawn(move || {
                        Self::load_gguf_gpu_layers(
                            store,
                            device,
                            gpu,
                            stage,
                            cold_banks,
                            use_dspark,
                            large_layer_slots,
                            dspark_layer,
                        )
                    })
                })
                .collect();
            let mut layers = Vec::with_capacity(ds41::NUM_HIDDEN_LAYERS);
            let mut hbm_total = 0;
            let mut uva_total = 0;
            for worker in workers {
                let (loaded, hbm, uva) = worker
                    .join()
                    .map_err(|_| anyhow::anyhow!("GGUF GPU loading worker panicked"))??;
                layers.extend(loaded);
                hbm_total += hbm;
                uva_total += uva;
            }
            Ok((layers, hbm_total, uva_total))
        })?;
        store.drop_non_engram_page_cache();
        device.set_device(0)?;
        on_phase("Building dual YaRN RoPE tables in memory");
        // Layers 2..39: full 1,048,576-position compressed YaRN RoPE (theta=160000, orig=65536, factor=16)
        let rope_cos_sin = precompute_yarn_cos_sin(
            ds41::QK_ROPE_HEAD_DIM,
            RIG_ACTUAL_MAX_CONTEXT_TOKENS,
            65_536,
            160_000.0,
            16.0,
            32.0,
            1.0,
        )?;
        // Layers 0..1 & DSpark: full 1,048,576-position sliding-window base RoPE (theta=10000, no YaRN)
        let rope_cos_sin_sw = precompute_yarn_cos_sin(
            ds41::QK_ROPE_HEAD_DIM,
            RIG_ACTUAL_MAX_CONTEXT_TOKENS,
            0,
            10_000.0,
            16.0,
            32.0,
            1.0,
        )?;

        let host_cache_bytes = scratch
            .compress_kv
            .iter()
            .chain(&scratch.index_k)
            .map(|cache| cache.len() * size_of::<u16>())
            .sum::<usize>();
        let host_index_bytes = scratch.index_k.iter().map(|b| b.len() * size_of::<u16>()).sum::<usize>();
        let device_index_bytes = scratch.device_index_keys.iter().map(|b| b.len() * size_of::<u16>()).sum::<usize>();
        info!(
            slots = max_batch,
            context_tokens = scratch.max_seq_len,
            kv_bytes = host_cache_bytes + device_index_bytes.saturating_sub(host_index_bytes),
            host_cache_bytes,
            host_index_bytes,
            device_index_bytes,
            "Reserved native BF16 KV"
        );
        let win_bounce = Some(WinBlockBouncePool::alloc(layers.len())?);
        let prefix_window_rows = prefill
            .batch_rows()
            .min(MAX_PREFIX_WIN_BLOCKS_PER_SNAP * PREFIX_WIN_BLOCK);
        let prefix_bounce_elems = (layers.len() * (prefix_window_rows + ds41::SLIDING_WINDOW)
            + ds41::NUM_MTP_LAYERS * WINDOW_RING_CAP)
            * ds41::HEAD_DIM
            + 6 * COMP_STATE_RING * ds41::HEAD_DIM * 2;
        let prefix_bounce_u16 = Some(PinnedHostBuf::<u16>::alloc(prefix_bounce_elems)?);
        stream.sync()?;

        info!(
            elapsed_s = t0.elapsed().as_secs_f32(),
            hbm_experts = hbm_total,
            uva_experts = uva_total,
            dspark_enabled = dspark.is_some(),
                dfly2_enabled = dfly2.is_some(),
            "Loaded full 40-layer DeepSeek-V4.1-Flash-1017 on server60"
        );

        let mut swap_events = Vec::with_capacity(32);
        for _ in 0..32 {
            swap_events.push(CudaEvent::new()?);
        }

        let engram = GgufEngramWorker::start(
            Arc::clone(&owned_store),
            Arc::clone(&engram_hasher),
            prefill.batch_rows(),
        )?;
        Ok(Self {
            gguf_pipeline: Some(GgufPipeline {
                decode_graphs: RefCell::new(std::array::from_fn(|_| {
                    std::array::from_fn(|_| GgufDecodeGraph::Cold)
                })),
                microbatch_graphs: RefCell::new(std::array::from_fn(|_| {
                    std::array::from_fn(|_| GgufDecodeGraph::Cold)
                })),
                greedy_head_graphs: RefCell::new(std::array::from_fn(|_| GgufDecodeGraph::Cold)),
                engram,
                pipeline_verify,
                pair_verify,
                prefetch_draft_engram: std::env::var_os("DS_PREFETCH_DSPARK_ENGRAM").as_deref()
                    != Some(std::ffi::OsStr::new("0")),
                profile_batches: (std::env::var_os("DS_PROFILE_STEP").as_deref()
                    == Some(std::ffi::OsStr::new("1")))
                .then(|| Cell::new([false; GGUF_DECODE_ROWS])),
                profile_prefill: Cell::new(
                    std::env::var_os("DS_PROFILE_PREFILL").as_deref()
                        == Some(std::ffi::OsStr::new("1")),
                ),
                prefill,
                activation_mode,
                q8_projections,
                bf16_dense_min_rows,
                bf16_expert_prefill,
                router_audit: None,
                gpus,
                embed,
                head,
                head_shards,
            }),
            device,
            aux_stream,
            swap_stream,
            pending_swaps: VecDeque::with_capacity(32),
            swap_events,
            swap_ev_cursor: 0,
            commit_ptr_stage: [ptr_patch_stage(32)?, ptr_patch_stage(32)?],
            commit_mask_stage: [
                mask_patch_stage(ds41::NUM_HIDDEN_LAYERS)?,
                mask_patch_stage(ds41::NUM_HIDDEN_LAYERS)?,
            ],
            commit_stage_bank: 0,
            evict_ptr_stage: ptr_patch_stage(32)?,
            evict_mask_stage: mask_patch_stage(ds41::NUM_HIDDEN_LAYERS)?,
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
            layers,
            scratch,
            prefill_scratch: None,
            graphs: HashMap::new(),
            real_graphs: HashMap::new(),
            real_prefill_graphs: HashMap::new(),
            prefill_swap_tick: 0,
            store: Some(Arc::clone(&owned_store)),
            engram_hasher: Some(engram_hasher),
            engram_epoch: 0,
            dspark,
            dfly2,
            dfly2_capture,
            vision: match crate::vision::VisionState::load(store) {
                Ok(Some(v)) => {
                    info!(
                        "Loaded native DeepSeek-V4.1 ViT + 3x3 Aligner vision encoder (pinned DDR4, 0 HBM)"
                    );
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
            cumulative_expert_hits: Vec::new(),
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
    fn record_layer_pre_moe(
        &self,
        lid: usize,
        b: usize,
        real_kv: bool,
        stream: &CudaStream,
    ) -> Result<()> {
        self.record_layer_pre_moe_with_images(lid, b, real_kv, stream, None, None, None)
    }

    #[expect(clippy::too_many_arguments)]
    fn record_layer_pre_moe_with_images(
        &self,
        lid: usize,
        b: usize,
        real_kv: bool,
        stream: &CudaStream,
        images: Option<GgufVisionInput<'_>>,
        profile: Option<&GgufStepProfile>,
        microbatch: Option<&GgufStageBuffers>,
    ) -> Result<()> {
        self.layer_execution(false).record_layer_pre_moe_with_images(
            lid,
            b,
            real_kv,
            stream,
            images,
            profile,
            microbatch,
            None,
            self.vision.as_ref(),
            None,
        )
    }

    fn record_layer_post_moe(
        &self,
        lid: usize,
        b: usize,
        real_kv: bool,
        stream: &CudaStream,
    ) -> Result<()> {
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
        self.layer_execution(false).record_layer_post_moe_opts(
            lid,
            b,
            real_kv,
            fuse_dspark_reject_b6,
            stream,
        )
    }

    fn layer_execution(&self, prefill: bool) -> LayerExecution<'_> {
        let pipeline = self.gguf_pipeline.as_ref();
        let matmul = |enabled: fn(GgufQ8Projections) -> bool, dense| {
            pipeline.map_or(GgufMatmul::Native, |p| {
                let mode = p
                    .activation_mode
                    .kernel(prefill)
                    .enabled(enabled(p.q8_projections));
                match p.bf16_dense_min_rows {
                    Some(min_rows) if mode == GgufMatmul::Native && prefill && dense => {
                        GgufMatmul::Bf16Weights(min_rows)
                    }
                    _ => mode,
                }
            })
        };
        LayerExecution {
            prefill,
            gguf_gpus: pipeline.map(|p| &p.gpus),
            router_audit: pipeline.and_then(|p| p.router_audit.as_ref()),
            bf16_expert_prefill: pipeline
                .map_or_else(GgufBf16ExpertPrefill::default, |p| p.bf16_expert_prefill),
            attention_matmul: matmul(|config| config.attention, true),
            shared_matmul: matmul(|config| config.shared, true),
            routed_matmul: matmul(|config| config.routed, false),
            gguf_embed: pipeline.map(|p| &p.embed),
            gguf_engram: pipeline.map(|p| p.engram.buffers.as_ref()),
            scratch: &self.scratch,
            layers: &self.layers,
            aux_stream: &self.aux_stream,
            ev_fork_attn: &self.ev_fork_attn,
            ev_join_kv: &self.ev_join_kv,
            ev_join_attn: &self.ev_join_attn,
            ev_fork_ffn: &self.ev_fork_ffn,
            ev_fork_shared: &self.ev_fork_shared,
            ev_join_ffn: &self.ev_join_ffn,
            embed_weight: self.embed_weight.as_ref(),
            final_norm: &self.final_norm,
            head_weight: self.head_weight.as_ref(),
            dspark: self.dspark.as_ref(),
            dfly2_capture: self.dfly2_capture.as_ref(),
            rope_cos_sin: &self.rope_cos_sin,
            rope_cos_sin_sw: &self.rope_cos_sin_sw,
            legacy_engram: self.engram_hasher.is_some() && self.store.is_some(),
        }
    }
}

impl LayerExecution<'_> {
    /// Queue a copy of the causal prefix for a single slot. Later layers of
    /// this chunk can read the same view until the stream queues another copy.
    #[expect(clippy::too_many_arguments)]
    fn copy_prefill_kv_view(
        stage: &GpuExecCtx,
        device: &DeviceBuf<u16>,
        source_base: *const u16,
        slot_elems: usize,
        row_elems: usize,
        ratio: usize,
        min_compressed_rows: usize,
        rows: std::ops::Range<usize>,
        source: usize,
        staged_view: &mut Option<(usize, usize)>,
        stream: &CudaStream,
    ) -> Result<Option<*const u16>> {
        if device.is_empty() {
            return Ok(None);
        }
        let view = (source, rows.start);
        if *staged_view == Some(view) {
            return Ok(Some(device.as_ptr()));
        }
        let slots = &stage.scratch.d_seq_slots.as_slice()[rows.clone()];
        let slot = slots[0];
        if slots.iter().any(|&row_slot| row_slot != slot) {
            return Ok(None);
        }
        let last_position = stage.scratch.d_pos_ids.as_slice()[rows]
            .iter()
            .copied()
            .max()
            .context("empty native GGUF prefill KV copy")? as usize;
        let compressed_rows = (last_position + 1) / ratio;
        let elems = compressed_rows * row_elems;
        if compressed_rows < min_compressed_rows || elems > device.len() {
            return Ok(None);
        }
        // SAFETY: Slot and positions were validated before submitting the
        // prefill. The producer's event (local KV join or upstream handoff)
        // has been queued on this stream. Later writes target later rows.
        check_cuda(
            unsafe {
                ffi::ds_cuda_memcpy_default(
                    device.as_ptr().cast_mut().cast(),
                    source_base.add(slot as usize * slot_elems).cast(),
                    elems * size_of::<u16>(),
                    stream.raw(),
                )
            },
            "copy causal prefill KV view to device",
        )?;
        *staged_view = Some(view);
        Ok(Some(device.as_ptr()))
    }

    fn record_gguf_prefill_wave(
        &self,
        gpu: usize,
        stage: &GpuExecCtx,
        chunks: &[std::ops::Range<usize>],
        width: usize,
        images: Option<GgufVisionInput<'_>>,
        vision: Option<&crate::vision::VisionState>,
        capture: Option<(PrefillWindowCapture, &PinnedHostBuf<u16>)>,
        profile: Option<&GgufStepProfile>,
    ) -> Result<()> {
        let (first, end) = ds_config::hw::PIPELINE_LAYER_RANGES[gpu];
        let last_gpu = gpu + 1 == ds_config::hw::NUM_GPUS;
        let slabs = stage.cold_expert_slabs.as_ref().filter(|_| {
            chunks
                .iter()
                .any(|rows| rows.len() >= GGUF_COLD_SLAB_MIN_ROWS)
        });
        let scratch = GgufPrefillResidualBuffers::stage(&stage.scratch);
        let profile = profile.filter(|_| chunks[0].start == 0);
        let total_start = GgufStepProfile::start(profile, &stage.stream)?;
        let copy = |dst, src, bytes| {
            // SAFETY: All accesses to per-chunk residuals, including peer
            // transfer waits, are ordered alongside compute on this stream.
            check_cuda(
                unsafe { ffi::ds_cuda_memcpy_d2d(dst, src, bytes, stage.stream.raw()) },
                "copy GGUF prefill wave residual",
            )
        };
        // A wave owns the stream and immutable chunk metadata. Each source
        // publishes its rows once per chunk, before any layer reads that prefix.
        let mut kv_views = PrefillKvViews::default();
        for lid in first..end {
            let bank = slabs
                .map(|slabs| slabs.enqueue_next(lid, first, end, self.layers))
                .transpose()?;
            for (chunk, range) in chunks.iter().enumerate() {
                let offset = range.start;
                let count = range.len();
                let residual = (width > 1).then(|| stage.prefill_residuals[chunk].buffers());
                if let Some(residual) = &residual
                    && (gpu != 0 || lid != first)
                {
                    scratch.copy_from(residual, count, lid, lid != first, copy)?;
                }
                let images = images.map(|input| GgufVisionInput {
                    images: input.images,
                    start_pos: input.start_pos + offset,
                });
                self.record_layer_pre_moe_with_images(
                    lid,
                    count,
                    true,
                    &stage.stream,
                    images,
                    profile,
                    None,
                    Some(PrefillChunk {
                        offset,
                        kv_views: &mut kv_views,
                    }),
                    vision,
                    bank,
                )?;
                let post_start = GgufStepProfile::start(profile, &stage.stream)?;
                self.record_layer_post_moe_opts(lid, count, true, false, &stage.stream)?;
                GgufStepProfile::finish(
                    profile,
                    post_start,
                    GgufProfilePhase::Dense,
                    &stage.stream,
                )?;
                if let Some((capture, target)) = capture {
                    capture.copy_layer(target, &stage.scratch, &stage.stream, lid, range)?;
                }
                if lid + 1 == end && last_gpu {
                    if let Some(capture) = self.dfly2_capture {
                        capture.record_hidden(
                            stage.scratch.h_norm.as_ptr(),
                            stage.scratch.d_pos_ids.as_ptr().wrapping_add(offset),
                            stage.scratch.d_seq_slots.as_ptr().wrapping_add(offset),
                            count,
                            &stage.stream,
                        )?;
                    }
                } else if let Some(residual) = residual {
                    residual.copy_from(&scratch, count, lid + 1, lid + 1 < end, copy)?;
                }
            }
        }
        GgufStepProfile::finish(profile, total_start, GgufProfilePhase::Total, &stage.stream)?;
        stage.ev_handoff.record(&stage.stream)
    }

    #[expect(clippy::too_many_arguments)]
    fn record_layer_pre_moe_with_images(
        &self,
        lid: usize,
        b: usize,
        real_kv: bool,
        stream: &CudaStream,
        images: Option<GgufVisionInput<'_>>,
        profile: Option<&GgufStepProfile>,
        microbatch: Option<&GgufStageBuffers>,
        prefill_chunk: Option<PrefillChunk<'_>>,
        vision: Option<&crate::vision::VisionState>,
        cold_bank: Option<&GgufColdExpertBank>,
    ) -> Result<()> {
        let d = ds41::HIDDEN_SIZE as i32;
        let hc = ds41::HC_MULT as i32;
        let s = stream.raw();
        let layer = &self.layers[lid];
        let stage = self
            .gguf_gpus
            .map(|gpus| &gpus[ds_config::hw::layer_gpu_index(lid)]);
        let staging = stage.map(|gpu| &gpu.dequant_bf16_scratch);
        let scratch = stage.map_or(self.scratch, |gpu| &gpu.scratch);
        let aux_stream = stage.map_or(self.aux_stream, |gpu| &gpu.aux_stream);
        let ev_fork_attn = stage.map_or(self.ev_fork_attn, |gpu| &gpu.ev_fork_attn);
        let ev_join_kv = stage.map_or(self.ev_join_kv, |gpu| &gpu.ev_join_kv);
        let ev_join_attn = stage.map_or(self.ev_join_attn, |gpu| &gpu.ev_join_attn);
        let ev_fork_ffn = stage.map_or(self.ev_fork_ffn, |gpu| &gpu.ev_fork_ffn);
        let ev_fork_shared = stage.map_or(self.ev_fork_shared, |gpu| &gpu.ev_fork_shared);
        let ev_join_ffn = stage.map_or(self.ev_join_ffn, |gpu| &gpu.ev_join_ffn);

        let (pipelined_row_offset, mut kv_views) = match prefill_chunk {
            Some(chunk) => (Some(chunk.offset), Some(chunk.kv_views)),
            None => (None, None),
        };
        let row_offset = pipelined_row_offset.unwrap_or_default();
        let input_scratch = if pipelined_row_offset.is_some() {
            scratch
        } else {
            self.scratch
        };
        let token_ids = microbatch.map_or(
            input_scratch.d_token_ids.as_ptr().wrapping_add(row_offset),
            |input| input.token_ids.as_ptr(),
        );
        let positions = microbatch.map_or(
            input_scratch.d_pos_ids.as_ptr().wrapping_add(row_offset),
            |input| input.positions.as_ptr(),
        );
        let slots = microbatch.map_or(
            input_scratch.d_seq_slots.as_ptr().wrapping_add(row_offset),
            |input| input.slots.as_ptr(),
        );
        let h_a = scratch.h_hc.as_ptr().cast_mut();
        let h_b = scratch.h_hc_alt.as_ptr().cast_mut();
        let pm_a = scratch.pre_mix.as_ptr().cast_mut();
        let pm_b = scratch.next_pre_mix.as_ptr().cast_mut();

        let mut dense_start = GgufStepProfile::start(profile, stream)?;
        if lid == 0 {
            check_cuda(
                unsafe {
                    ffi::ds_cuda_memcpy_d2d(
                        pm_a.cast(),
                        scratch.d_init_pre.as_ptr().cast(),
                        b * ds41::HC_MULT * 4,
                        s,
                    )
                },
                "init_pre_mix_d2d",
            )?;
            if let Some(embed) = self.gguf_embed {
                // SAFETY: IDs were checked against the vocabulary and the embedding shape at load.
                check_cuda(
                    unsafe {
                        ffi::ds_gguf_embed_expand_hc_bf16_checked(
                            embed.format as i32,
                            token_ids,
                            embed.packed.as_ptr(),
                            h_a,
                            b as i32,
                            d,
                            hc,
                            ds41::VOCAB_SIZE as u64,
                            s,
                        )
                    },
                    "gguf_embed_expand_hc",
                )?;
            } else if let Some(ref embed) = self.embed_weight {
                check_cuda(
                    unsafe {
                        ffi::ds_embed_expand_hc_bf16(
                            token_ids,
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
            if let Some(input) = images {
                let vision = vision.context("vision encoder not loaded in this engine")?;
                vision.inject_into_chunk(input.images, input.start_pos, b, h_a, stream)?;
            }
        }

        // 0. DeepSeek-V4.1 Engram n-gram gating at layers 1 & 14 (0 HBM for 151 GiB NVMe-mapped tables!)
        if real_kv && let Some(ref eng) = layer.engram {
            let (ready, embeddings) = self.gguf_engram.map_or(
                (
                    self.scratch.d_engram_ready.as_ptr(),
                    &self.scratch.engram_emb_uva,
                ),
                |engram| {
                    (
                        engram.ready_for_row(row_offset).cast_const(),
                        &engram.embeddings,
                    )
                },
            );
            if microbatch.is_none() && (stage.is_some() || self.legacy_engram) {
                GgufStepProfile::finish(profile, dense_start, GgufProfilePhase::Dense, stream)?;
                let wait_start = GgufStepProfile::start(profile, stream)?;
                check_cuda(
                    unsafe {
                        ffi::ds_wait_uva_flag_u32(
                            ready.add(eng.layer_hash_idx),
                            self.scratch.d_engram_expected.as_ptr(),
                            s,
                        )
                    },
                    "engram_wait_uva_flag",
                )?;
                GgufStepProfile::finish(profile, wait_start, GgufProfilePhase::EngramWait, stream)?;
                dense_start = GgufStepProfile::start(profile, stream)?;
            }
            // Engram projection and gating complete before attention writes Q.
            let engram_start = GgufStepProfile::start(profile, stream)?;
            let engram_projection = if stage.is_some() {
                &scratch.q
            } else {
                &scratch.engram_kv_proj
            };
            let mut input = microbatch.map_or(
                embeddings[eng.layer_hash_idx]
                    .as_ptr()
                    .wrapping_add(row_offset * ENGRAM_ROW_ELEMS),
                |input| input.engram.as_ptr(),
            );
            if self.gguf_engram.is_some_and(|engram| engram.stage_input) {
                let elems = b * ENGRAM_ROW_ELEMS;
                debug_assert!(scratch.o_lora.len() >= elems);
                // SAFETY: Engram input is pinned and ready before the copy.
                // The same stream consumes the copy before attention reuses
                // the output projection workspace.
                check_cuda(
                    unsafe {
                        ffi::ds_cuda_memcpy_h2d(
                            scratch.o_lora.as_ptr().cast_mut().cast(),
                            input.cast(),
                            elems * size_of::<u16>(),
                            s,
                        )
                    },
                    "copy Engram input to device",
                )?;
                input = scratch.o_lora.as_ptr();
            }
            check_cuda(
                unsafe {
                    eng.wkv.project_with_staging(
                        input,
                        engram_projection.as_ptr().cast_mut(),
                        b as i32,
                        staging,
                        s,
                    )
                },
                "engram_wkv",
            )?;
            check_cuda(
                unsafe { eng.apply_gate(h_a, engram_projection.as_ptr(), b as i32, s) },
                "engram_gate",
            )?;
            GgufStepProfile::finish(
                profile,
                engram_start,
                GgufProfilePhase::EngramProjection,
                stream,
            )?;
        }

        // 0b. Extract DSpark target hidden h.mean(dim=2) right before layers 37, 38, 39!
        if real_kv
            && let Some(draft) = &self.dspark
            && let Some(index) = ds41::DSPARK_TARGET_LAYER_IDS
                .iter()
                .position(|&layer| layer == lid)
        {
            check_cuda(
                unsafe {
                    ffi::ds_extract_hc_mean_bf16(
                        h_a,
                        draft.main_hidden.as_ptr().cast_mut(),
                        index as i32,
                        ds41::NUM_MTP_LAYERS as i32,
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
        let begins_stage = stage.is_some()
            && lid == ds_config::hw::PIPELINE_LAYER_RANGES[ds_config::hw::layer_gpu_index(lid)].0;
        let attn_norm_prefused = lid > 0 && !begins_stage && !(real_kv && layer.engram.is_some());
        if !attn_norm_prefused {
            check_cuda(
                unsafe {
                    ffi::ds_hc_pre_rmsnorm_bf16(
                        h_a,
                        pm_a,
                        layer.attn_norm.as_ptr(),
                        scratch.h_norm.as_ptr().cast_mut(),
                        b as i32,
                        d,
                        hc,
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "hc_pre_attn_norm",
            )?;
        }

        // 2. Joint query and KV projection from the normalized input.
        //    then FORK aux_stream for fused 1.4us kv_norm+rope+write (ev_join_kv) + hc_attn_mixes behind MLA+wo_a+wo_b!
        let window_ring_cap = scratch.window_ring_cap;
        let win_layer_off = RigModelRunner::local_window_layer(stage.is_some(), lid)
            * scratch.max_batch
            * window_ring_cap
            * ds41::HEAD_DIM;
        let qr_kv_stride = (ds41::Q_LORA_RANK + ds41::HEAD_DIM) as i32;
        let rope_ptr = if real_kv && layer.compress_ratio == 0 {
            self.rope_cos_sin_sw.as_ptr()
        } else {
            self.rope_cos_sin.as_ptr()
        };
        check_cuda(
            unsafe {
                layer.wq_a_kv.project_with_mode(
                    scratch.h_norm.as_ptr(),
                    scratch.qr.as_ptr().cast_mut(),
                    b as i32,
                    staging,
                    self.attention_matmul,
                    s,
                )
            },
            "wq_a_kv",
        )?;
        ev_fork_attn.record(stream)?;
        ev_fork_attn.wait_on(aux_stream)?;
        if real_kv {
            check_cuda(
                unsafe {
                    ffi::ds_kv_norm_rope_scatter_strided_bf16(
                        scratch.qr.as_ptr().add(ds41::Q_LORA_RANK),
                        qr_kv_stride,
                        layer.kv_norm.as_ptr(),
                        rope_ptr,
                        positions,
                        slots,
                        scratch.window_kv.as_ptr().cast_mut().add(win_layer_off),
                        window_ring_cap as i32,
                        b as i32,
                        ds41::HEAD_DIM as i32,
                        ds41::QK_ROPE_HEAD_DIM as i32,
                        ds41::RMS_NORM_EPS,
                        aux_stream.raw(),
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
                            comp.wkv.project_f32(
                                scratch.h_norm.as_ptr(),
                                scratch.comp_kv_f32.as_ptr().cast_mut(),
                                b as i32,
                                aux_stream.raw(),
                            )
                        },
                        "comp_wkv_aux",
                    )?;
                    let (sc_ptr, kv_st_ptr, sc_st_ptr) = if let Some(ref wg) = comp.wgate {
                        check_cuda(
                            unsafe {
                                wg.project_f32(
                                    scratch.h_norm.as_ptr(),
                                    scratch.comp_sc_f32.as_ptr().cast_mut(),
                                    b as i32,
                                    aux_stream.raw(),
                                )
                            },
                            "comp_wgate_aux",
                        )?;
                        (
                            scratch.comp_sc_f32.as_ptr(),
                            scratch.comp_kv_state[comp.kv_src_idx].as_ptr().cast_mut(),
                            scratch.comp_sc_state[comp.kv_src_idx].as_ptr().cast_mut(),
                        )
                    } else {
                        (std::ptr::null(), std::ptr::null_mut(), std::ptr::null_mut())
                    };
                    let compress = |first: usize, count: usize| {
                        // SAFETY: The input and workspace rows were reserved for
                        // this stage. Both launches use the same compressor stream.
                        check_cuda(
                            unsafe {
                                ffi::ds_compressor_pool_norm_bf16(
                                    scratch.comp_kv_f32.as_ptr().add(first * ds41::HEAD_DIM),
                                    sc_ptr.wrapping_add(first * ds41::HEAD_DIM),
                                    comp.norm.as_ptr(),
                                    kv_st_ptr,
                                    sc_st_ptr,
                                    positions.add(first),
                                    slots.add(first),
                                    scratch
                                        .comp_latent
                                        .as_ptr()
                                        .cast_mut()
                                        .add(first * ds41::HEAD_DIM),
                                    count as i32,
                                    ds41::HEAD_DIM as i32,
                                    comp.ratio as i32,
                                    ds41::RMS_NORM_EPS,
                                    aux_stream.raw(),
                                )
                            },
                            "compressor_pool_norm_aux",
                        )
                    };
                    // A large native prefill is a contiguous sequence. When it
                    // begins at an odd position and spans a whole number of
                    // state-ring turns, its first odd token and last even token
                    // use the same pair slot. Read the old pair before writing it.
                    let starts_with_live_pair = stage.is_some() && comp.ratio == 2
                        && b.is_multiple_of(2 * COMP_STATE_RING)
                        // SAFETY: Native prefill positions are immutable mapped
                        // host data until all stage streams complete.
                        && unsafe { positions.read() } & 1 == 1;
                    if starts_with_live_pair {
                        compress(0, 1)?;
                        compress(1, b - 1)?;
                    } else {
                        compress(0, b)?;
                    }
                    let wk = idx.wk.as_ref().expect("kv source indexer owns wk");
                    let kn = idx.k_norm.as_ref().expect("kv source indexer owns k_norm");
                    check_cuda(
                        unsafe {
                            ffi::ds_cublaslt_bf16_gemm_f32(
                                scratch.comp_latent.as_ptr(),
                                wk.as_ptr(),
                                scratch.idx_k_raw_f32.as_ptr().cast_mut(),
                                b as i32,
                                ds41::INDEX_HEAD_DIM as i32,
                                ds41::HEAD_DIM as i32,
                                aux_stream.raw(),
                            )
                        },
                        "indexer_wk_aux",
                    )?;
                    check_cuda(
                        unsafe {
                            ffi::ds_indexer_append_k_and_rope_latent_bf16(
                                scratch.idx_k_raw_f32.as_ptr(),
                                kn.as_ptr(),
                                scratch.comp_latent.as_ptr(),
                                rope_ptr,
                                positions,
                                slots,
                                self.scratch.index_key_ptr(comp.kv_src_idx).cast_mut(),
                                self.scratch.compress_kv[comp.kv_src_idx]
                                    .as_ptr()
                                    .cast_mut(),
                                self.scratch.compress_max_lens[comp.kv_src_idx] as i32,
                                b as i32,
                                comp.ratio as i32,
                                ds41::HEAD_DIM as i32,
                                ds41::INDEX_HEAD_DIM as i32,
                                ds41::QK_ROPE_HEAD_DIM as i32,
                                ds41::RMS_NORM_EPS,
                                aux_stream.raw(),
                            )
                        },
                        "indexer_append_k_and_rope_latent_aux",
                    )?;
                }
                check_cuda(
                    unsafe {
                        ffi::ds_cublaslt_bf16_gemm_f32(
                            scratch.h_norm.as_ptr(),
                            idx.weights_proj.as_ptr(),
                            scratch.idx_w_f32.as_ptr().cast_mut(),
                            b as i32,
                            ds41::INDEX_N_HEADS as i32,
                            d,
                            aux_stream.raw(),
                        )
                    },
                    "indexer_weights_proj_aux",
                )?;
            }
        } else {
            check_cuda(
                unsafe {
                    ffi::ds_kv_norm_rope_write_strided_bf16(
                        scratch.qr.as_ptr().add(ds41::Q_LORA_RANK),
                        qr_kv_stride,
                        layer.kv_norm.as_ptr(),
                        rope_ptr,
                        positions,
                        scratch.kv_cur.as_ptr().cast_mut(),
                        scratch.window_kv.as_ptr().cast_mut().add(win_layer_off),
                        b as i32,
                        ds41::HEAD_DIM as i32,
                        ds41::QK_ROPE_HEAD_DIM as i32,
                        ds41::RMS_NORM_EPS,
                        aux_stream.raw(),
                    )
                },
                "kv_norm_rope_write_aux",
            )?;
        }
        ev_join_kv.record(aux_stream)?;

        // Both projections consume the same normalized query, including the peer rows.
        check_cuda(
            unsafe {
                ffi::ds_rmsnorm_strided_bf16(
                    scratch.qr.as_ptr(),
                    qr_kv_stride,
                    layer.q_norm.as_ptr(),
                    scratch.qr_norm.as_ptr().cast_mut(),
                    b as i32,
                    ds41::Q_LORA_RANK as i32,
                    ds41::RMS_NORM_EPS,
                    s,
                )
            },
            "q_norm_strided",
        )?;
        let peer = stage
            .and_then(|stage| stage.peer_rows.as_ref())
            .filter(|_| {
                b == 1
                    && !self.prefill
                    && microbatch.is_none()
                    && !matches!(
                        self.attention_matmul,
                        GgufMatmul::Q8Mma | GgufMatmul::Q8Dp4a
                    )
            });
        if let Some(peer) = peer {
            unsafe {
                peer.project(
                    lid,
                    peer_rows::AttentionProjection::Query,
                    &layer.wq_b,
                    scratch.qr_norm.as_ptr(),
                    scratch.q.as_ptr().cast_mut(),
                    stream,
                )?;
            }
        } else {
            check_cuda(
                unsafe {
                    layer.wq_b.project_with_mode(
                        scratch.qr_norm.as_ptr(),
                        scratch.q.as_ptr().cast_mut(),
                        b as i32,
                        staging,
                        self.attention_matmul,
                        s,
                    )
                },
                "wq_b_post_qnorm",
            )?;
        }
        if let Some(idx) = layer.indexer.as_ref().filter(|_| real_kv) {
            check_cuda(
                unsafe {
                    idx.wq_b.project_with_staging(
                        scratch.qr_norm.as_ptr(),
                        scratch.idx_q_bf16.as_ptr().cast_mut(),
                        b as i32,
                        staging,
                        s,
                    )
                },
                "indexer_wq_b",
            )?;
            check_cuda(
                unsafe {
                    ffi::ds_rope_bf16(
                        scratch.idx_q_bf16.as_ptr().cast_mut(),
                        rope_ptr,
                        positions,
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
            ev_join_kv.wait_on(stream)?;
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
            let index_q_width = ds41::INDEX_N_HEADS * ds41::INDEX_HEAD_DIM;
            let active_stride = ds41::SLIDING_WINDOW + ds41::INDEX_TOPK;
            let cand_stride = ds41::CANDIDATE_TOPK_BLOCKS;
            let indexer_start = GgufStepProfile::start(profile, stream)?;
            let index_base = self.scratch.index_key_ptr(idx.kv_src_idx);
            let max_comp_len = self.scratch.compress_max_lens[idx.kv_src_idx];
            let (index_keys, index_slots) = if let Some((stage, first)) =
                stage.zip(pipelined_row_offset)
                && let Some(views) = kv_views.as_deref_mut()
                && let Some(mirror) = &stage.prefill_index_keys
                && let Some(keys) = Self::copy_prefill_kv_view(
                    stage,
                    &mirror.keys,
                    index_base,
                    max_comp_len * ds41::INDEX_HEAD_DIM,
                    ds41::INDEX_HEAD_DIM,
                    idx.ratio,
                    ds41::INDEX_TOPK + 1,
                    first..first + b,
                    idx.kv_src_idx,
                    &mut views.index_keys,
                    stream,
                )? {
                // The single-slot mirror starts at slot zero. Pass the same
                // logical context length so scoring and row strides stay exact.
                (keys, Some(mirror.zero_slots.as_ptr()))
            } else {
                (index_base, None)
            };
            for first in (0..b).step_by(GGUF_INDEXER_ROWS) {
                let rows = (b - first).min(GGUF_INDEXER_ROWS);
                check_cuda(
                    unsafe {
                        ffi::ds_indexer_score_topk_candidates_ring_bf16(
                            scratch.idx_q_bf16.as_ptr().add(first * index_q_width),
                            scratch.idx_w_f32.as_ptr().add(first * ds41::INDEX_N_HEADS),
                            index_keys,
                            positions.add(first),
                            index_slots.unwrap_or_else(|| slots.add(first)),
                            scratch.idx_score_scratch.as_ptr().cast_mut(),
                            scratch.cand_block_scores.as_ptr().cast_mut(),
                            scratch
                                .cand_blocks
                                .as_ptr()
                                .add(first * cand_stride)
                                .cast_mut(),
                            scratch
                                .d_active_topk_idxs
                                .as_ptr()
                                .add(first * active_stride)
                                .cast_mut(),
                            rows as i32,
                            ds41::SLIDING_WINDOW as i32,
                            window_ring_cap as i32,
                            ds41::INDEX_TOPK as i32,
                            idx.ratio as i32,
                            max_comp_len as i32,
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
            }
            GgufStepProfile::finish(profile, indexer_start, GgufProfilePhase::Indexer, stream)?;
            if let Some(capture) = self.dfly2_capture {
                capture.record_indices(lid, scratch.d_active_topk_idxs.as_ptr(), positions, slots, b, stream)?;
            }
        } else {
            if real_kv && layer.compress_ratio == 0 {
                check_cuda(
                    unsafe {
                        ffi::ds_build_window_topk_idxs_ring(
                            positions,
                            scratch.d_active_topk_idxs.as_ptr().cast_mut(),
                            b as i32,
                            ds41::SLIDING_WINDOW as i32,
                            window_ring_cap as i32,
                            s,
                        )
                    },
                    "build_window_topk_idxs",
                )?;
            }
            // Wait for the KV writes before attention reads the ring.
            ev_join_kv.wait_on(stream)?;
        }

        // Record fork BEFORE launching MLA, then launch critical-path MLA FIRST on HIGH-priority stream
        // before queuing low-priority hc_attn_mixes_aux so aux_stream NEVER preempts MLA!
        ev_fork_shared.record(stream)?;
        ev_fork_shared.wait_on(aux_stream)?;
        GgufStepProfile::finish(profile, dense_start, GgufProfilePhase::Dense, stream)?;
        let attention_start = GgufStepProfile::start(profile, stream)?;
        if real_kv {
            let (comp_ptr, max_comp, topk) = if let Some(src) = layer.kv_src_idx {
                let mapped = &self.scratch.compress_kv[src];
                let max_comp_len = self.scratch.compress_max_lens[src];
                let (ptr, stride) = if let Some((stage, first)) = stage.zip(pipelined_row_offset)
                    && let Some(views) = kv_views
                    && let Some(ptr) = Self::copy_prefill_kv_view(
                        stage,
                        &stage.prefill_compressed_kv,
                        mapped.as_ptr(),
                        max_comp_len * ds41::HEAD_DIM,
                        ds41::HEAD_DIM,
                        layer.compress_ratio,
                        1,
                        first..first + b,
                        src,
                        &mut views.compressed_kv,
                        stream,
                    )? {
                    // The attention kernels use this stride only for the slot base.
                    (ptr, 0)
                } else {
                    (mapped.as_ptr(), max_comp_len as i32)
                };
                (
                    ptr,
                    stride,
                    (ds41::SLIDING_WINDOW + ds41::INDEX_TOPK) as i32,
                )
            } else {
                (std::ptr::null(), 0, ds41::SLIDING_WINDOW as i32)
            };
            let original_ids = scratch.d_active_topk_idxs.as_ptr();
            let (values, value_stride, attention_ids) = if let Some(selected) =
                stage.and_then(|gpu| gpu.selected_values.as_ref())
                && !self.prefill
                && b <= GGUF_DECODE_ROWS
                && !comp_ptr.is_null()
            {
                // The handoff brings the previous stage's index list. A local indexer
                // replaces it. Between those points every layer reads the same value rows.
                let (first, _) =
                    ds_config::hw::PIPELINE_LAYER_RANGES[ds_config::hw::layer_gpu_index(lid)];
                if lid == first || layer.indexer.is_some() {
                    check_cuda(
                        unsafe {
                            ffi::ds_gather_decode_compressed_rows(
                                comp_ptr,
                                slots,
                                original_ids,
                                selected.values.as_ptr().cast_mut(),
                                selected.indices.as_ptr().cast_mut(),
                                window_ring_cap as i32,
                                max_comp,
                                b as i32,
                                s,
                            )
                        },
                        "gather selected compressed value rows",
                    )?;
                }
                (selected.values.as_ptr(), 0, selected.indices.as_ptr())
            } else {
                (comp_ptr, max_comp, original_ids)
            };
            check_cuda(
                unsafe {
                    ffi::ds_sparse_mla_attn_rope_dual_bf16(
                        scratch.q.as_ptr(),
                        scratch.window_kv.as_ptr().add(win_layer_off),
                        values,
                        slots,
                        layer.attn_sink.as_ptr(),
                        attention_ids,
                        rope_ptr,
                        positions,
                        scratch.attention_output().cast_mut(),
                        b as i32,
                        ds41::NUM_ATTENTION_HEADS as i32,
                        ds41::HEAD_DIM as i32,
                        ds41::QK_ROPE_HEAD_DIM as i32,
                        window_ring_cap as i32,
                        value_stride,
                        topk,
                        (ds41::HEAD_DIM as f32).sqrt().recip(),
                        s,
                    )
                },
                "sparse_mla_attn_rope_dual",
            )?;
        } else {
            check_cuda(
                unsafe {
                    ffi::ds_sparse_mla_attn_rope_bf16(
                        scratch.q.as_ptr(),
                        scratch.window_kv.as_ptr().add(win_layer_off),
                        layer.attn_sink.as_ptr(),
                        scratch.d_win_idxs.as_ptr(),
                        rope_ptr,
                        positions,
                        scratch.attention_output().cast_mut(),
                        b as i32,
                        ds41::NUM_ATTENTION_HEADS as i32,
                        ds41::HEAD_DIM as i32,
                        ds41::QK_ROPE_HEAD_DIM as i32,
                        8,
                        (ds41::HEAD_DIM as f32).sqrt().recip(),
                        s,
                    )
                },
                "sparse_mla_attn_rope_bf16",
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
                        scratch.post_mix.as_ptr().cast_mut(),
                        scratch.comb_mix.as_ptr().cast_mut(),
                        lid as i32,
                        b as i32,
                        ds41::RMS_NORM_EPS,
                        ds41::HC_EPS,
                        aux_stream.raw(),
                    )
                } else {
                    ffi::ds_hc_mixes_sinkhorn_bf16(
                        h_a,
                        layer.hc_attn_fn.as_ptr(),
                        layer.hc_attn_scale.as_ptr(),
                        layer.hc_attn_base.as_ptr(),
                        pm_b,
                        scratch.post_mix.as_ptr().cast_mut(),
                        scratch.comb_mix.as_ptr().cast_mut(),
                        b as i32,
                        d,
                        hc,
                        ds41::HC_SINKHORN_ITERS as i32,
                        ds41::RMS_NORM_EPS,
                        ds41::HC_EPS,
                        aux_stream.raw(),
                    )
                }
            },
            "hc_attn_mixes_aux",
        )?;
        GgufStepProfile::finish(
            profile,
            attention_start,
            GgufProfilePhase::Attention,
            stream,
        )?;
        let dense_start = GgufStepProfile::start(profile, stream)?;
        ev_join_attn.record(aux_stream)?;
        // Apply the first output projection independently to each attention group.
        check_cuda(
            unsafe {
                layer.wo_a.project_grouped_with_mode(
                    scratch.attention_output(),
                    scratch.o_lora.as_ptr().cast_mut(),
                    b as i32,
                    staging,
                    self.attention_matmul,
                    s,
                )
            },
            "grouped_wo_a",
        )?;
        if let Some(peer) = peer {
            unsafe {
                peer.project(
                    lid,
                    peer_rows::AttentionProjection::Output,
                    &layer.wo_b,
                    scratch.o_lora.as_ptr(),
                    scratch.sub_out.as_ptr().cast_mut(),
                    stream,
                )?;
            }
        } else {
            check_cuda(
                unsafe {
                    layer.wo_b.project_with_mode(
                        scratch.o_lora.as_ptr(),
                        scratch.sub_out.as_ptr().cast_mut(),
                        b as i32,
                        staging,
                        self.attention_matmul,
                        s,
                    )
                },
                "wo_b",
            )?;
        }

        // Wait for hc_attn_mixes (finished ~28us ago!) before hc_post_attn
        ev_join_attn.wait_on(stream)?;

        let n_loaded = layer.n_routed_experts as i32;
        let use_router_hc_mega =
            layer.gguf_experts.is_none() && b <= 16 && n_loaded == ds41::N_ROUTED_EXPERTS as i32;

        // 4+5. Fused hc_post_attn + hc_pre_ffn_norm when use_router_hc_mega (saves 40 launches + 40x 40KB*B round-trips!)
        if use_router_hc_mega {
            check_cuda(
                unsafe {
                    ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                        scratch.sub_out.as_ptr(),
                        std::ptr::null_mut(),
                        h_a,
                        scratch.post_mix.as_ptr(),
                        scratch.comb_mix.as_ptr(),
                        h_b,
                        pm_b,
                        layer.ffn_norm.as_ptr(),
                        scratch.h_norm.as_ptr().cast_mut(),
                        b as i32,
                        0,
                        0,
                        if b >= 2 { 1 } else { 0 },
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
                        scratch.sub_out.as_ptr(),
                        h_a,
                        scratch.post_mix.as_ptr(),
                        scratch.comb_mix.as_ptr(),
                        h_b,
                        b as i32,
                        d,
                        hc,
                        s,
                    )
                },
                "hc_post_attn",
            )?;
            ev_fork_ffn.record(stream)?;
            ev_fork_ffn.wait_on(aux_stream)?;
            check_cuda(
                unsafe {
                    if layer.gguf_experts.is_none() && (2..=16).contains(&b) {
                        ffi::ds_hc_pre_rmsnorm_bf16_and_moe_f16(
                            h_b,
                            pm_b,
                            layer.ffn_norm.as_ptr(),
                            scratch.h_norm.as_ptr().cast_mut(),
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
                            scratch.h_norm.as_ptr().cast_mut(),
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
                        scratch.post_mix.as_ptr().cast_mut(),
                        scratch.comb_mix.as_ptr().cast_mut(),
                        b as i32,
                        d,
                        hc,
                        ds41::HC_SINKHORN_ITERS as i32,
                        ds41::RMS_NORM_EPS,
                        ds41::HC_EPS,
                        aux_stream.raw(),
                    )
                },
                "hc_ffn_mixes_aux",
            )?;
        }

        ev_fork_shared.record(stream)?;
        ev_fork_shared.wait_on(aux_stream)?;

        if use_router_hc_mega {
            // Launch router-only (384 CTAs, h_b_hc=null) on high-priority main stream so MoE starts ~5-11us earlier,
            // while hc_ffn_mixes_sinkhorn (200 CTAs) runs completely hidden on aux_stream behind MoE w13+w2!
            check_cuda(
                unsafe {
                    let miss_ptr = self.scratch.d_layer_uva_miss.as_ptr().cast_mut().add(lid * 8);
                    let used_ptr = self.scratch.d_layer_used_mask.as_ptr().cast_mut().add(lid * 6);
                    ffi::ds_ffn_router_hc_megakernel(
                        scratch.h_norm.as_ptr(),
                        layer.gate_weight.as_ptr(),
                        layer.gate_bias.as_ptr(),
                        layer.expert_ptr_table.as_ptr(),
                        layer.expert_hbm_mask.as_ptr(),
                        miss_ptr,
                        used_ptr,
                        scratch.gate_logits.as_ptr().cast_mut(),
                        scratch.moe_weights.as_ptr().cast_mut(),
                        scratch.moe_indices.as_ptr().cast_mut(),
                        scratch.moe_group_ws.as_ptr().cast_mut(),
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

        GgufStepProfile::finish(profile, dense_start, GgufProfilePhase::Dense, stream)?;
        let shared_start = GgufStepProfile::start(profile, aux_stream)?;
        check_cuda(
            unsafe {
                layer.shared_w13.project_with_mode(
                    scratch.h_norm.as_ptr(),
                    scratch.ffn_gate.as_ptr().cast_mut(),
                    b as i32,
                    staging,
                    self.shared_matmul,
                    aux_stream.raw(),
                )
            },
            "shared_w13_aux",
        )?;
        check_cuda(
            unsafe {
                ffi::ds_swiglu_stacked_bf16(
                    scratch.ffn_gate.as_ptr(),
                    scratch.ffn_act.as_ptr().cast_mut(),
                    b as i32,
                    ds41::MOE_INTERMEDIATE_SIZE as i32,
                    ds41::SWIGLU_LIMIT,
                    aux_stream.raw(),
                )
            },
            "shared_swiglu_aux",
        )?;
        check_cuda(
            unsafe {
                layer.shared_w2.project_with_mode(
                    scratch.ffn_act.as_ptr(),
                    scratch.sub_out.as_ptr().cast_mut(),
                    b as i32,
                    staging,
                    self.shared_matmul,
                    aux_stream.raw(),
                )
            },
            "shared_w2_aux",
        )?;
        GgufStepProfile::finish(
            profile,
            shared_start,
            GgufProfilePhase::SharedFfn,
            aux_stream,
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
                        scratch.post_mix.as_ptr().cast_mut(),
                        scratch.comb_mix.as_ptr().cast_mut(),
                        lid as i32,
                        b as i32,
                        ds41::RMS_NORM_EPS,
                        ds41::HC_EPS,
                        aux_stream.raw(),
                    )
                },
                "hc_ffn_mixes_aux",
            )?;
        }
        ev_join_ffn.record(aux_stream)?;

        let moe_start = GgufStepProfile::start(profile, stream)?;
        if !use_router_hc_mega {
            let router_width = if layer.gguf_experts.is_some() {
                n_loaded
            } else {
                ds41::N_ROUTED_EXPERTS as i32
            };
            check_cuda(
                unsafe {
                    if b <= 8 {
                        ffi::ds_bf16_gate_coop_f32(
                            scratch.h_norm.as_ptr(),
                            layer.gate_weight.as_ptr(),
                            scratch.gate_logits.as_ptr().cast_mut(),
                            b as i32,
                            router_width,
                            d,
                            s,
                        )
                    } else {
                        ffi::ds_cublaslt_bf16_gemm_f32(
                            scratch.h_norm.as_ptr(),
                            layer.gate_weight.as_ptr(),
                            scratch.gate_logits.as_ptr().cast_mut(),
                            b as i32,
                            router_width,
                            d,
                            s,
                        )
                    }
                },
                "moe_gate_proj",
            )?;
            if layer.gguf_experts.is_none() && (2..=16).contains(&b) {
                check_cuda(
                    unsafe {
                        let miss_ptr = self.scratch.d_layer_uva_miss.as_ptr().cast_mut().add(lid * 8);
                        ffi::ds_moe_gate_topk_and_group(
                            scratch.gate_logits.as_ptr(),
                            layer.gate_bias.as_ptr(),
                            layer.expert_ptr_table.as_ptr().cast(),
                            layer.expert_hbm_mask.as_ptr(),
                            miss_ptr,
                            scratch.moe_weights.as_ptr().cast_mut(),
                            scratch.moe_indices.as_ptr().cast_mut(),
                            scratch.moe_group_ws.as_ptr().cast_mut(),
                            b as i32,
                            router_width,
                            n_loaded,
                            ds41::NUM_EXPERTS_PER_TOK as i32,
                            ds41::ROUTED_SCALING_FACTOR,
                            s,
                        )
                    },
                    "moe_gate_topk_and_group",
                )?;
            } else {
                self.route_topk_rows(layer, scratch, b, router_width, images, stream)?;
            }
        }
        if let Some(experts) = &layer.gguf_experts {
            if let Some(audit) = self.router_audit {
                let positions = microbatch.map_or_else(
                    || &input_scratch.d_pos_ids.as_slice()[row_offset..row_offset + b],
                    |input| &input.positions.as_slice()[..b],
                );
                audit.transfer_routes(
                    lid,
                    positions,
                    &scratch.moe_indices,
                    &scratch.moe_weights,
                    stream,
                )?;
                if let Some(cache) = experts
                    .live
                    .as_ref()
                    .filter(|_| !self.prefill && b <= GGUF_DECODE_ROWS)
                {
                    cache.record_routes(&scratch.moe_indices, b, stream)?;
                }
            }
            GgufStepProfile::finish(profile, moe_start, GgufProfilePhase::RoutedMoe, stream)?;
            ev_join_ffn.wait_on(stream)?;
            if let Some(bank) = cold_bank {
                bank.ready.wait_on(stream)?;
            }
            let moe_start = GgufStepProfile::start(profile, stream)?;
            let prefill = stage.map(|gpu| GgufExpertPrefill {
                decode: !self.prefill,
                staging: &gpu.dequant_bf16_scratch,
                busy_groups: &gpu.moe_busy_groups,
                matmul: self.routed_matmul,
                bf16_expert_prefill: self.bf16_expert_prefill,
                transfer: gpu
                    .prefill_dma
                    .as_ref()
                    .filter(|_| cold_bank.is_none())
                    .map(|dma| dma.transfer(&gpu.aux_stream)),
                profile: profile.is_some_and(|profile| profile.rows >= 16),
                staged: cold_bank.is_some(),
            });
            experts.run(
                scratch,
                b,
                ds41::NUM_EXPERTS_PER_TOK,
                stage.map(|gpu| &gpu.moe_route_plan),
                prefill,
                stream,
            )?;
            if let Some(bank) = cold_bank {
                bank.consumed.record(stream)?;
            }
            GgufStepProfile::finish(profile, moe_start, GgufProfilePhase::RoutedMoe, stream)?;
            if let Some(profile) = profile {
                profile.copy_routes(lid, scratch, stream)?;
            }
            return Ok(());
        }
        check_cuda(
            unsafe {
                ffi::ds_moe_grouped_mxfp4_forward(
                    if (2..=16).contains(&b) { std::ptr::null() } else { scratch.h_norm.as_ptr() },
                    layer.expert_ptr_table.as_ptr(),
                    if (2..=16).contains(&b) { std::ptr::null() } else { scratch.moe_indices.as_ptr() },
                    scratch.moe_weights.as_ptr(),
                    scratch.moe_act.as_ptr().cast_mut(),
                    if b <= 16 { std::ptr::null_mut() } else { scratch.sub_out_f32.as_ptr().cast_mut() },
                    scratch.moe_w2_partial_f32.as_ptr().cast_mut(),
                    scratch.moe_group_ws.as_ptr().cast_mut(),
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
        ev_join_ffn.wait_on(stream)?;
        Ok(())
    }

    fn route_topk_rows(
        &self,
        layer: &LayerWeights,
        scratch: &ScratchBuffers,
        rows: usize,
        router_width: i32,
        images: Option<GgufVisionInput<'_>>,
        stream: &CudaStream,
    ) -> Result<()> {
        let live = layer
            .gguf_experts
            .as_ref()
            .and_then(|e| e.live.as_ref())
            .filter(|_| !self.prefill && rows <= GGUF_DECODE_ROWS && self.router_audit.is_none());
        let run = |first: usize, end: usize, bias: &DeviceBuf<f32>| {
            let topk = ds41::NUM_EXPERTS_PER_TOK;
            // SAFETY: Each run covers contiguous, initialized logit rows and
            // writes to the corresponding nonoverlapping routing rows.
            let status = unsafe {
                let logits = scratch
                    .gate_logits
                    .as_ptr()
                    .add(first * router_width as usize);
                let weights = scratch.moe_weights.as_ptr().cast_mut().add(first * topk);
                let indices = scratch.moe_indices.as_ptr().cast_mut().add(first * topk);
                let count = (end - first) as i32;
                if let Some(cache) = live {
                    ffi::ds_moe_gate_topk_live(
                        logits,
                        bias.as_ptr(),
                        weights,
                        indices,
                        cache.route_output().add(first * topk),
                        count,
                        ds41::ROUTED_SCALING_FACTOR,
                        stream.raw(),
                    )
                } else {
                    ffi::ds_moe_gate_topk(
                        logits,
                        bias.as_ptr(),
                        weights,
                        indices,
                        count,
                        router_width,
                        topk as i32,
                        ds41::ROUTED_SCALING_FACTOR,
                        stream.raw(),
                    )
                }
            };
            check_cuda(status, "moe_gate_topk")
        };
        let Some((images, vision_bias)) = images.zip(layer.gate_bias_vl.as_ref()) else {
            return run(0, rows, &layer.gate_bias);
        };
        let is_image = |row: usize| {
            let pos = images.start_pos + row;
            images.images.iter().any(|image| {
                (image.start..image.start + image.data.span_len).contains(&pos)
            })
        };
        let mut first = 0;
        while first < rows {
            let image_row = is_image(first);
            let end = (first + 1..rows)
                .find(|&row| is_image(row) != image_row)
                .unwrap_or(rows);
            run(first, end, if image_row { vision_bias } else { &layer.gate_bias })?;
            first = end;
        }
        Ok(())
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
        let stage = self
            .gguf_gpus
            .map(|gpus| &gpus[ds_config::hw::layer_gpu_index(lid)]);
        let scratch = stage.map_or(self.scratch, |gpu| &gpu.scratch);
        let aux_stream = self.aux_stream;
        let ev_fork_shared = self.ev_fork_shared;
        let ev_join_ffn = self.ev_join_ffn;
        let h_a = scratch.h_hc.as_ptr().cast_mut();
        let h_b = scratch.h_hc_alt.as_ptr().cast_mut();
        let pm_a = scratch.pre_mix.as_ptr().cast_mut();

        let is_last = lid + 1 == self.layers.len();
        let ends_stage = stage.is_some()
            && ds_config::hw::layer_gpu_index(lid) != ds_config::hw::layer_gpu_index(lid + 1);
        let fuse_next_attn =
            !is_last && !ends_stage && !(real_kv && self.layers[lid + 1].engram.is_some());
        let use_legacy_partials = self.layers[lid].gguf_experts.is_none() && b <= 16;
        let (f32_ptr, add_mode, topk_p) = if use_legacy_partials {
            (
                scratch.moe_w2_partial_f32.as_ptr().cast_mut(),
                2,
                ds41::NUM_EXPERTS_PER_TOK as i32,
            )
        } else {
            (scratch.sub_out_f32.as_ptr().cast_mut(), 1, 0)
        };

        if is_last || fuse_next_attn {
            let norm_w = if is_last {
                self.final_norm.as_ptr()
            } else {
                self.layers[lid + 1].attn_norm.as_ptr()
            };
            check_cuda(
                unsafe {
                    ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                        scratch.sub_out.as_ptr(),
                        f32_ptr,
                        h_b,
                        scratch.post_mix.as_ptr(),
                        scratch.comb_mix.as_ptr(),
                        h_a,
                        pm_a,
                        norm_w,
                        scratch.h_norm.as_ptr().cast_mut(),
                        b as i32,
                        add_mode,
                        topk_p,
                        0,
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "hc_post_ffn_pre_next_norm",
            )?;
        } else {
            check_cuda(
                unsafe {
                    if use_legacy_partials {
                        ffi::ds_hc_post_add_moe_partials_batch_bf16(
                            scratch.sub_out.as_ptr(),
                            scratch.moe_w2_partial_f32.as_ptr(),
                            h_b,
                            scratch.post_mix.as_ptr(),
                            scratch.comb_mix.as_ptr(),
                            h_a,
                            b as i32,
                            ds41::NUM_EXPERTS_PER_TOK as i32,
                            d,
                            hc,
                            s,
                        )
                    } else {
                        ffi::ds_hc_post_add_f32_bf16(
                            scratch.sub_out.as_ptr(),
                            scratch.sub_out_f32.as_ptr().cast_mut(),
                            h_b,
                            scratch.post_mix.as_ptr(),
                            scratch.comb_mix.as_ptr(),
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

        if is_last && stage.is_none() {
            // Overlap DSpark-5 KV seeding on aux_stream completely behind Layer 39 lm_head (~207us)!
            // Gated to b in {1, 2, 3, 4, 6, 12, 15, 16} (B=1..4 decode + B=1..4 DSpark verify) so
            // B=1..4 transitions NEVER lose DSpark sync (`not_synced=0`)!
            let overlap_dspark_seed =
                real_kv && self.dspark.is_some() && matches!(b, 1 | 2 | 3 | 4 | 6 | 12 | 15 | 16);
            if overlap_dspark_seed {
                let dsp = self.dspark.as_ref().unwrap();
                let aux = aux_stream.raw();
                ev_fork_shared.record(stream)?;
                ev_fork_shared.wait_on(aux_stream)?;
                check_cuda(
                    unsafe {
                        dsp.main_proj.project(
                            dsp.main_hidden.as_ptr(),
                            dsp.main_x_raw.as_ptr().cast_mut(),
                            b as i32,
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
                for dlayer in &dsp.layers {
                    check_cuda(
                        unsafe {
                            dlayer.wkv.project(
                                dsp.main_x.as_ptr(),
                                dlayer.seed_kv.as_ptr().cast_mut(),
                                b as i32,
                                aux,
                            )
                        },
                        "dspark_seed_wkv_aux",
                    )?;
                    check_cuda(
                        unsafe {
                            ffi::ds_kv_norm_rope_scatter_strided_bf16(
                                dlayer.seed_kv.as_ptr(),
                                ds41::HEAD_DIM as i32,
                                dlayer.kv_norm.as_ptr(),
                                self.rope_cos_sin_sw.as_ptr(),
                                self.scratch.d_pos_ids.as_ptr(),
                                self.scratch.d_seq_slots.as_ptr(),
                                dlayer.window_kv.as_ptr().cast_mut(),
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
                ev_join_ffn.record(aux_stream)?;
            }
            if let Some(ref head) = self.head_weight {
                check_cuda(
                    unsafe {
                        ffi::ds_cublaslt_bf16_gemm_f32(
                            scratch.h_norm.as_ptr(),
                            head.as_ptr(),
                            scratch.logits.as_ptr().cast_mut(),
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
                                    scratch.logits.as_ptr(),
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
                                scratch.logits.as_ptr(),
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
                ev_join_ffn.wait_on(stream)?;
            }
        }
        Ok(())
    }

}

impl RigModelRunner {
    fn cache_gpu<'a>(
        pipeline: Option<&'a GgufPipeline>,
        device: &RigCluster,
        scratch: &'a ScratchBuffers,
        stream: &'a CudaStream,
        gpu: usize,
    ) -> Result<(&'a ScratchBuffers, ffi::DsStream)> {
        if let Some(pipeline) = pipeline {
            device.set_device(gpu)?;
            let stage = &pipeline.gpus[gpu];
            Ok((&stage.scratch, stage.stream.raw()))
        } else {
            Ok((scratch, stream.raw()))
        }
    }

    fn finish_prefix_transfers(&self) -> Result<()> {
        if let Some(pipeline) = &self.gguf_pipeline {
            for (gpu, stage) in pipeline.gpus.iter().enumerate() {
                self.device.set_device(gpu)?;
                stage.stream.sync()?;
            }
            self.device.set_device(0)?;
        }
        self.stream.sync()
    }

    fn local_window_layer(is_pipeline: bool, lid: usize) -> usize {
        if is_pipeline {
            lid - ds_config::hw::PIPELINE_LAYER_RANGES[ds_config::hw::layer_gpu_index(lid)].0
        } else {
            lid
        }
    }

    fn copy_gguf_handoff(&self, pipeline: &GgufPipeline, gpu: usize, rows: usize) -> Result<()> {
        let stage = &pipeline.gpus[gpu];
        let first = ds_config::hw::PIPELINE_LAYER_RANGES[gpu].0;
        let prev = &pipeline.gpus[gpu - 1];
        let copy = |dst, src, bytes| {
            // SAFETY: Both stages own their buffers. The event orders writes
            // on the source and the destination consumes them on this stream.
            unsafe {
                self.device
                    .memcpy_peer_async(dst, gpu, src, gpu - 1, bytes, &stage.stream)
            }
        };
        let dst = &stage.scratch;
        let src = &prev.scratch;
        copy(
            dst.h_hc.as_ptr().cast_mut().cast(),
            src.h_hc.as_ptr().cast(),
            rows * ds41::HC_MULT * ds41::HIDDEN_SIZE * size_of::<u16>(),
        )?;
        // The attention pre-norm reads the previous layer's FFN pre-mix.
        copy(
            dst.pre_mix.as_ptr().cast_mut().cast(),
            src.pre_mix.as_ptr().cast(),
            rows * ds41::HC_MULT * size_of::<f32>(),
        )?;
        if self.layers[first].indexer.is_none() {
            copy(
                dst.d_active_topk_idxs.as_ptr().cast_mut().cast(),
                src.d_active_topk_idxs.as_ptr().cast(),
                rows * (ds41::SLIDING_WINDOW + ds41::INDEX_TOPK) * size_of::<i32>(),
            )?;
        }
        if first > ds41::CANDIDATE_SOURCE_LAYER_ID {
            copy(
                dst.cand_blocks.as_ptr().cast_mut().cast(),
                src.cand_blocks.as_ptr().cast(),
                rows * ds41::CANDIDATE_TOPK_BLOCKS * size_of::<i32>(),
            )?;
        }
        Ok(())
    }

    fn run_gguf_prefill_pipeline(
        &self,
        pipeline: &GgufPipeline,
        segments: &[std::ops::Range<usize>],
        images: Option<GgufVisionInput<'_>>,
        capture: Option<PrefillWindowCapture>,
        profile: Option<&GgufStepProfile>,
    ) -> Result<()> {
        let capture = capture
            .map(|capture| {
                self.prefix_bounce_u16
                    .as_ref()
                    .map(|buffer| (capture, buffer))
                    .context("missing GGUF prefix capture buffer")
            })
            .transpose()?;
        let work = self.layer_execution(true);
        // Keep all four GPUs active on short prompts. A long prompt can run
        // several layer-major waves, with one cold slab copy per layer and wave.
        let width = if segments.len() <= pipeline.prefill.chunks {
            1
        } else {
            pipeline.prefill.wave_chunks
        };
        let groups = segments.len().div_ceil(width);
        let profile = profile.filter(|_| width == 1);
        let vision = self.vision.as_ref();
        for wave in 0..pipeline.gpus.len() + groups - 1 {
            let active = |gpu: usize| {
                let group = prefill_chunk_for_stage(wave, gpu, groups)?;
                let first = group * width;
                Some(&segments[first..(first + width).min(segments.len())])
            };
            // Queue the outgoing copy before the incoming copy can overwrite
            // the same stage buffers. Work backwards so each receive wait is
            // already on the producer's stream when it queues the next input.
            for gpu in (1..pipeline.gpus.len()).rev() {
                if let Some(chunks) = active(gpu) {
                    let stage = &pipeline.gpus[gpu];
                    let previous = &pipeline.gpus[gpu - 1];
                    self.device.set_device(gpu)?;
                    previous.ev_handoff.wait_on(&stage.stream)?;
                    if width == 1 {
                        self.copy_gguf_handoff(pipeline, gpu, chunks[0].len())?;
                    } else {
                        let (first, _) = ds_config::hw::PIPELINE_LAYER_RANGES[gpu];
                        for (chunk, range) in chunks.iter().enumerate() {
                            let dst = stage.prefill_residuals[chunk].buffers();
                            let src = previous.prefill_residuals[chunk].buffers();
                            dst.copy_from(&src, range.len(), first, false, |dst, src, bytes| {
                                // SAFETY: The handoff events order the transfer
                                // against both stages' residual buffer reuse.
                                unsafe {
                                    self.device.memcpy_peer_async(
                                        dst,
                                        gpu,
                                        src,
                                        gpu - 1,
                                        bytes,
                                        &stage.stream,
                                    )
                                }
                            })?;
                        }
                    }
                    stage.ev_prefill_received.record(&stage.stream)?;
                    self.device.set_device(gpu - 1)?;
                    stage.ev_prefill_received.wait_on(&previous.stream)?;
                }
            }

            let device = self.device;
            thread::scope(|scope| -> Result<()> {
                let mut workers = Vec::new();
                for (gpu, stage) in pipeline.gpus.iter().enumerate() {
                    let Some(chunks) = active(gpu) else { continue };
                    let work = &work;
                    workers.push(scope.spawn(move || -> Result<()> {
                        device.set_device(gpu)?;
                        work.record_gguf_prefill_wave(
                            gpu, stage, chunks, width, images, vision, capture, profile,
                        )
                    }));
                }
                for worker in workers {
                    worker
                        .join()
                        .map_err(|_| anyhow::anyhow!("GGUF prefill stage panicked"))??;
                }
                Ok(())
            })?;
        }
        self.device.set_device(pipeline.gpus.len() - 1)
    }

    // Called after this stage joins. Completed copies publish before its next
    // graph launch. Prefill reads this mapping until its workers have joined.
    fn update_live_experts(&self, gpu: usize, stage: &GpuExecCtx, rows: usize) -> Result<()> {
        let Some(transfer) = &stage.live_transfer else {
            return Ok(());
        };
        if self.in_warmup || rows == 0 || rows > GGUF_DECODE_ROWS {
            return Ok(());
        }
        self.device.set_device(gpu)?;
        let (first, end) = ds_config::hw::PIPELINE_LAYER_RANGES[gpu];
        let mut totals = [0u64; 4];
        let mut copies = 0;
        for layer in &self.layers[first..end] {
            let experts = layer
                .gguf_experts
                .as_ref()
                .context("missing backbone experts")?;
            if let Some(cache) = &experts.live {
                let stats = cache.observe(rows, copies < 2, &stage.stream, transfer)?;
                copies += usize::from(stats[3] != 0);
                for (total, value) in totals.iter_mut().zip(stats) {
                    *total += value;
                }
            }
        }
        if let Some(metrics) = &self.metrics {
            for (counter, total) in metrics.gguf_expert_counts[gpu].iter().zip(totals) {
                counter.fetch_add(total, Ordering::Relaxed);
            }
        }
        Ok(())
    }

    fn run_gguf_pipeline(
        &self,
        pipeline: &GgufPipeline,
        rows: usize,
        images: Option<GgufVisionInput<'_>>,
        decode: bool,
        profile: Option<&GgufStepProfile>,
    ) -> Result<()> {
        for (gpu, stage) in pipeline.gpus.iter().enumerate() {
            self.device.set_device(gpu)?;
            if gpu > 0 {
                let prev = &pipeline.gpus[gpu - 1];
                prev.ev_handoff.wait_on(&stage.stream)?;
            }
            let total_start = GgufStepProfile::start(profile, &stage.stream)?;
            if gpu > 0 {
                let copy_start = GgufStepProfile::start(profile, &stage.stream)?;
                self.copy_gguf_handoff(pipeline, gpu, rows)?;
                GgufStepProfile::finish(
                    profile,
                    copy_start,
                    GgufProfilePhase::PeerCopy,
                    &stage.stream,
                )?;
            }
            let graph = if decode
                && images.is_none()
                && rows <= GGUF_DECODE_ROWS
                && profile.is_none()
                && pipeline.router_audit.is_none()
            {
                Some(RefMut::map(pipeline.decode_graphs.borrow_mut(), |graphs| {
                    &mut graphs[gpu][rows - 1]
                }))
            } else {
                None
            };
            self.launch_gguf_stage(gpu, rows, images, profile, None, graph, !decode)?;
            GgufStepProfile::finish(profile, total_start, GgufProfilePhase::Total, &stage.stream)?;
            stage.ev_handoff.record(&stage.stream)?;
        }
        Ok(())
    }

    #[expect(clippy::too_many_arguments)]
    fn launch_gguf_stage(
        &self,
        gpu: usize,
        rows: usize,
        images: Option<GgufVisionInput<'_>>,
        profile: Option<&GgufStepProfile>,
        microbatch: Option<&GgufStageBuffers>,
        graph: Option<RefMut<'_, GgufDecodeGraph>>,
        prefill: bool,
    ) -> Result<()> {
        let pipeline = self
            .gguf_pipeline
            .as_ref()
            .context("native GGUF pipeline missing")?;
        let stage = &pipeline.gpus[gpu];
        let (first, end) = ds_config::hw::PIPELINE_LAYER_RANGES[gpu];
        let work = self.layer_execution(prefill);
        let record_layers = |stream: &CudaStream,
                             rows: usize,
                             input: Option<&GgufStageBuffers>|
         -> Result<()> {
            let slabs = stage
                .cold_expert_slabs
                .as_ref()
                .filter(|_| prefill && rows >= GGUF_COLD_SLAB_MIN_ROWS);
            for lid in first..end {
                let bank = slabs
                    .map(|slabs| slabs.enqueue_next(lid, first, end, work.layers))
                    .transpose()?;
                work.record_layer_pre_moe_with_images(
                    lid,
                    rows,
                    true,
                    stream,
                    images,
                    profile,
                    input,
                    None,
                    self.vision.as_ref(),
                    bank,
                )
                .with_context(|| {
                    format!("record attention and experts for layer {lid} on GPU {gpu}")
                })?;
                let post_start = GgufStepProfile::start(profile, stream)?;
                self.record_layer_post_moe(lid, rows, true, stream)
                    .with_context(|| format!("record HC post-mix for layer {lid} on GPU {gpu}"))?;
                GgufStepProfile::finish(profile, post_start, GgufProfilePhase::Dense, stream)?;
            }
            if let Some(capture) = &self.dfly2_capture
                && gpu + 1 == ds_config::hw::NUM_GPUS
            {
                let (positions, slots) = input.map_or(
                    (self.scratch.d_pos_ids.as_ptr(), self.scratch.d_seq_slots.as_ptr()),
                    |batch| (batch.positions.as_ptr(), batch.slots.as_ptr()),
                );
                capture.record_hidden(stage.scratch.h_norm.as_ptr(), positions, slots, rows, stream)?;
            }
            Ok(())
        };
        let record = |stream: &CudaStream| -> Result<()> {
            if microbatch.is_some() && gpu > 0 {
                self.transfer_gguf_microbatch(pipeline, gpu, rows, true)?;
            }
            record_layers(stream, rows, microbatch)
        };
        if let Some(mut graph) = graph {
            graph
                .enqueue(&stage.stream, record)
                .with_context(|| format!("launch GGUF decode graph for GPU {gpu}, rows {rows}"))?;
        } else {
            record(&stage.stream)?;
        }
        Ok(())
    }

    fn transfer_gguf_microbatch(
        &self,
        pipeline: &GgufPipeline,
        gpu: usize,
        rows: usize,
        consume: bool,
    ) -> Result<()> {
        let stage = &pipeline.gpus[gpu];
        let first = ds_config::hw::PIPELINE_LAYER_RANGES[gpu].0;
        let prev = &pipeline.gpus[gpu - 1].scratch;
        let dst = &stage.scratch;
        let rx = &stage.microbatch;
        let pairs: [PeerTransfer; 4] = [
            (
                dst.h_hc.as_ptr().cast(),
                rx.hidden_rx.as_ptr().cast(),
                prev.h_hc.as_ptr().cast(),
                rows * ds41::HC_MULT * ds41::HIDDEN_SIZE * size_of::<u16>(),
            ),
            (
                dst.pre_mix.as_ptr().cast(),
                rx.pre_mix_rx.as_ptr().cast(),
                prev.pre_mix.as_ptr().cast(),
                rows * ds41::HC_MULT * size_of::<f32>(),
            ),
            (
                dst.d_active_topk_idxs.as_ptr().cast(),
                rx.topk_rx.as_ptr().cast(),
                prev.d_active_topk_idxs.as_ptr().cast(),
                usize::from(self.layers[first].indexer.is_none())
                    * rows
                    * (ds41::SLIDING_WINDOW + ds41::INDEX_TOPK)
                    * size_of::<i32>(),
            ),
            (
                dst.cand_blocks.as_ptr().cast(),
                rx.candidates_rx.as_ptr().cast(),
                prev.cand_blocks.as_ptr().cast(),
                usize::from(first > ds41::CANDIDATE_SOURCE_LAYER_ID)
                    * rows
                    * ds41::CANDIDATE_TOPK_BLOCKS
                    * size_of::<i32>(),
            ),
        ];
        for (local, receive, source, bytes) in pairs {
            if bytes == 0 {
                continue;
            }
            // SAFETY: Stage output is complete before a peer transfer. The next
            // graph is ordered after the peer and local copies on its stream.
            unsafe {
                if consume {
                    check_cuda(
                        ffi::ds_cuda_memcpy_d2d(
                            local.cast_mut(),
                            receive,
                            bytes,
                            stage.stream.raw(),
                        ),
                        "GGUF microbatch receive",
                    )?;
                } else {
                    self.device.memcpy_peer_async(
                        receive.cast_mut(),
                        gpu,
                        source,
                        gpu - 1,
                        bytes,
                        &stage.stream,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Run independent decode micro-batches through the four device stages.
    /// A false completion callback stops new work and drains every launched row.
    pub(crate) fn run_gguf_decode_microbatches(
        &mut self,
        rows: Vec<GgufDecodeRow>,
        mut complete: impl FnMut(&mut [GgufDecodeRow], &[u32]) -> bool,
    ) -> Result<()> {
        self.run_gguf_microbatches(rows, GgufMicrobatchPass::Decode, |_, rows, output| {
            Ok(complete(rows, output))
        })
    }

    /// All proposed inputs are known. Each stage consumes them in causal order while
    /// earlier stages advance subsequent tokens. The head emits one logit row at a time.
    fn verify_gguf_microbatches(
        &mut self,
        tokens: &[u32],
        positions: &[i32],
        slots: &[i32],
        histories: &[[i64; 3]],
        mut on_prediction: impl FnMut(&Self, usize, u32) -> Result<bool>,
    ) -> Result<Vec<u32>> {
        ensure!(
            tokens.len() == positions.len()
                && tokens.len() == histories.len()
                && tokens.len() == slots.len(),
            "mismatched verification row inputs"
        );
        let rows = (0..tokens.len())
            .map(|i| {
                Ok(GgufDecodeRow {
                    token: tokens[i],
                    position: positions[i],
                    slot: usize::try_from(slots[i]).context("invalid GGUF verification slot")?,
                    history: histories[i],
                    temperature: 0.0,
                    top_p: 1.0,
                    rng_state: 0,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let mut predictions = Vec::with_capacity(tokens.len());
        self.run_gguf_microbatches(rows, GgufMicrobatchPass::Verify, |runner, _, output| {
            let index = predictions.len();
            let prediction = output[0];
            predictions.push(prediction);
            on_prediction(runner, index, prediction)
        })?;
        Ok(predictions)
    }

    fn run_gguf_microbatches(
        &mut self,
        rows: Vec<GgufDecodeRow>,
        pass: GgufMicrobatchPass,
        mut complete: impl FnMut(&Self, &mut [GgufDecodeRow], &[u32]) -> Result<bool>,
    ) -> Result<()> {
        self.flush_async_prefill()?;
        let count = rows.len();
        let verify = matches!(pass, GgufMicrobatchPass::Verify);
        let max_count = if verify {
            2 * (ds41::DSPARK_BLOCK_SIZE + 1)
        } else {
            GGUF_DECODE_ROWS
        };
        ensure!(
            (2..=max_count).contains(&count),
            "invalid GGUF microbatch count"
        );
        let mut last_position = [None::<i32>; MAX_RUNNER_TOKENS];
        for row in &rows {
            ensure!(row.slot < self.scratch.max_batch, "unreserved GGUF KV slot");
            if let Some(previous) = last_position[row.slot] {
                ensure!(
                    verify && previous.checked_add(1) == Some(row.position),
                    "repeated GGUF slot requires consecutive verification positions"
                );
            }
            ensure!(
                (row.token as usize) < ds41::VOCAB_SIZE
                    && (0..self.scratch.max_seq_len as i32).contains(&row.position),
                "GGUF decode microbatch token or position is out of bounds"
            );
            last_position[row.slot] = Some(row.position);
        }
        let verify_draft = self.dspark.as_ref().filter(|_| verify);
        let feature_width = ds41::NUM_MTP_LAYERS * ds41::HIDDEN_SIZE;
        if let Some(draft) = verify_draft {
            ensure!(
                (count + 1) * feature_width <= draft.main_hidden.len()
                    && count < self.scratch.d_pos_ids.len()
                    && count < self.scratch.d_seq_slots.len(),
                "insufficient DSpark verification seed scratch"
            );
            // Row zero stays live for the final stage. Seed metadata uses the same
            // one-based row offset as the saved feature vectors.
            for (i, row) in rows.iter().enumerate() {
                self.scratch.d_pos_ids.as_mut_slice()[i + 1] = row.position;
                self.scratch.d_seq_slots.as_mut_slice()[i + 1] = i32::try_from(row.slot)?;
            }
        }
        let pipeline = self
            .gguf_pipeline
            .as_ref()
            .context("native GGUF pipeline missing")?;
        let _flight = (!verify)
            .then(|| FlightGuard::enter(self.metrics.as_ref(), FlightPhase::DecodeBatched, count));
        let num_groups = if verify {
            count
        } else {
            count.min(pipeline.gpus.len())
        };
        let mut rows = rows.into_iter();
        let mut ready = (0..num_groups)
            .map(|group| GgufMicrobatch {
                rows: rows
                    .by_ref()
                    .take(count / num_groups + usize::from(group < count % num_groups))
                    .collect(),
                next_engram: vec![0; GGUF_MICROBATCH_ROWS * ENGRAM_ROW_ELEMS],
            })
            .collect::<VecDeque<_>>();
        let mut stages: [Option<GgufMicrobatch>; ds_config::hw::NUM_GPUS] =
            std::array::from_fn(|_| None);
        let last_gpu = stages.len() - 1;
        let mut epoch = self.engram_epoch;
        let result = (|| -> Result<()> {
            let mut draining = false;
            let mut seed_rows = 0;
            loop {
                stages[0] = ready.pop_front();
                if stages.iter().all(Option::is_none) {
                    break;
                }
                let wave_rows = stages
                    .each_ref()
                    .map(|batch| batch.as_ref().map_or(0, |b| b.rows.len()));
                let mut gather_pending = false;
                if let Some(batch) = &stages[0] {
                    let mut tokens = [0; GGUF_MICROBATCH_ROWS];
                    let mut histories = [[0; 3]; GGUF_MICROBATCH_ROWS];
                    let rows = batch.rows.len();
                    for (i, row) in batch.rows.iter().enumerate() {
                        tokens[i] = row.token;
                        histories[i] = row.history;
                    }
                    epoch = epoch.wrapping_add(1).max(1);
                    pipeline
                        .engram
                        .submit(epoch, &tokens[..rows], &histories[..rows], None)?;
                    gather_pending = true;
                }
                let launch = (|| -> Result<()> {
                    for gpu in (0..stages.len()).rev() {
                        let Some(batch) = &mut stages[gpu] else {
                            continue;
                        };
                        self.device.set_device(gpu)?;
                        let stage = &pipeline.gpus[gpu];
                        let rows = batch.rows.len();
                        let elems = rows * ENGRAM_ROW_ELEMS;
                        if gpu == 0 {
                            gather_pending = false;
                            pipeline.engram.finish()?;
                            let [first, second] = &pipeline.engram.buffers.embeddings;
                            batch.next_engram[..elems].copy_from_slice(&second.as_slice()[..elems]);
                            stage
                                .microbatch
                                .write_inputs(&batch.rows, &first.as_slice()[..elems]);
                        } else {
                            let embeddings = if gpu == 1 {
                                &batch.next_engram[..elems]
                            } else {
                                &[]
                            };
                            stage.microbatch.write_inputs(&batch.rows, embeddings);
                        }
                        let graph = pipeline.router_audit.is_none().then(|| {
                            RefMut::map(pipeline.microbatch_graphs.borrow_mut(), |graphs| {
                                &mut graphs[gpu][rows - 1]
                            })
                        });
                        self.launch_gguf_stage(
                            gpu,
                            rows,
                            None,
                            None,
                            Some(&stage.microbatch),
                            graph,
                            false,
                        )?;
                    }
                    Ok(())
                })();
                if gather_pending {
                    pipeline.engram.finish()?;
                }
                launch?;

                if let Some(mut batch) = stages[last_gpu].take() {
                    self.device.set_device(last_gpu)?;
                    let rows = batch.rows.len();
                    let stage = &pipeline.gpus[last_gpu];
                    if let Some(draft) = verify_draft {
                        seed_rows += 1;
                        // SAFETY: The shape check reserves rows 1..=count. The final
                        // stage writes row zero and copies it on this same stream
                        // before it can process another proposal.
                        unsafe {
                            let features = draft.main_hidden.as_ptr();
                            check_cuda(
                                ffi::ds_cuda_memcpy_d2d(
                                    features
                                        .wrapping_add(seed_rows * feature_width)
                                        .cast_mut()
                                        .cast(),
                                    features.cast(),
                                    feature_width * size_of::<u16>(),
                                    stage.stream.raw(),
                                ),
                                "save DSpark verification features",
                            )?;
                        }
                    } else if self.dspark.is_some() {
                        self.record_dspark_seed_rows(
                            0,
                            rows,
                            stage.microbatch.positions.as_ptr(),
                            stage.microbatch.slots.as_ptr(),
                            Some(&stage.dequant_bf16_scratch),
                            &stage.stream,
                        )?;
                    }
                    let mut temperatures = [0.0; GGUF_MICROBATCH_ROWS];
                    let mut top_ps = [1.0; GGUF_MICROBATCH_ROWS];
                    let mut rng_states = [0; GGUF_MICROBATCH_ROWS];
                    for (i, row) in batch.rows.iter().enumerate() {
                        temperatures[i] = row.temperature;
                        top_ps[i] = row.top_p;
                        rng_states[i] = row.rng_state;
                    }
                    let output = Self::sample_gguf_rows(
                        pipeline,
                        &self.scratch,
                        GgufSampling {
                            first_row: 0,
                            temperatures: &temperatures[..rows],
                            top_ps: &top_ps[..rows],
                            rng_states: &mut rng_states[..rows],
                        },
                        None,
                        true,
                    )?;
                    for (row, rng) in batch.rows.iter_mut().zip(rng_states) {
                        row.rng_state = rng;
                    }
                    let keep_running = complete(self, &mut batch.rows, &output)?;
                    draining |= !keep_running;
                    if draining {
                        ready.clear();
                    } else if !verify {
                        ready.push_back(batch);
                    }
                }
                // Graphs fork into auxiliary streams and join before completion.
                for (gpu, batch) in stages.iter().enumerate() {
                    if batch.is_some() {
                        self.device.set_device(gpu)?;
                        pipeline.gpus[gpu].stream.sync()?;
                    }
                }
                for (gpu, rows) in wave_rows.into_iter().enumerate() {
                    self.update_live_experts(gpu, &pipeline.gpus[gpu], rows)?;
                }
                // After a mismatch, already-launched stages have now joined. No later
                // proposal can commit, and the next pass overwrites its speculative KV.
                if verify && draining {
                    break;
                }
                for gpu in 1..stages.len() {
                    if let Some(batch) = &stages[gpu - 1] {
                        self.device.set_device(gpu)?;
                        self.transfer_gguf_microbatch(pipeline, gpu, batch.rows.len(), false)?;
                        let stage = &pipeline.gpus[gpu];
                        stage.ev_handoff.record(&stage.stream)?;
                    }
                }
                for (gpu, batch) in stages[..last_gpu].iter().enumerate() {
                    if batch.is_some() {
                        self.device.set_device(gpu)?;
                        // Hold the source scratch until the downstream DMA finishes.
                        pipeline.gpus[gpu + 1]
                            .ev_handoff
                            .wait_on(&pipeline.gpus[gpu].stream)?;
                    }
                }
                stages.rotate_right(1);
            }
            if seed_rows > 0 {
                self.device.set_device(last_gpu)?;
                let stage = &pipeline.gpus[last_gpu];
                self.record_dspark_seed_rows(
                    1,
                    seed_rows,
                    self.scratch.d_pos_ids.as_ptr(),
                    self.scratch.d_seq_slots.as_ptr(),
                    Some(&stage.dequant_bf16_scratch),
                    &stage.stream,
                )?;
                stage.stream.sync()?;
            }
            Ok(())
        })();
        if result.is_err() {
            for (gpu, stage) in pipeline.gpus.iter().enumerate() {
                if self.device.set_device(gpu).is_ok() {
                    let _ = stage.aux_stream.sync();
                    let _ = stage.stream.sync();
                    if let Some(slabs) = &stage.cold_expert_slabs {
                        let _ = slabs.transfer.sync();
                    }
                }
            }
        }
        self.engram_epoch = epoch;
        self.device.set_device(0)?;
        result
    }

    fn forward_gguf_rows(
        &mut self,
        token_ids: &[u32],
        pos_ids: &[i32],
        seq_slots: &[i32],
        histories: &[[i64; 3]],
        sample: Option<GgufSampling<'_>>,
        images: Option<GgufVisionInput<'_>>,
        pass: GgufForwardPass,
    ) -> Result<Vec<u32>> {
        let decode = matches!(pass, GgufForwardPass::Decode);
        let rows = token_ids.len();
        ensure!(
            (1..=self.scratch.d_token_ids.len()).contains(&rows)
                && pos_ids.len() == rows
                && seq_slots.len() == rows
                && histories.len() == rows,
            "invalid native GGUF row or input shape"
        );
        ensure!(
            token_ids.iter().all(|&id| (id as usize) < ds41::VOCAB_SIZE),
            "native GGUF input contains an invalid embedding ID"
        );
        ensure!(
            seq_slots
                .iter()
                .all(|&slot| (0..self.scratch.max_batch as i32).contains(&slot))
                && pos_ids
                    .iter()
                    .all(|&pos| (0..self.scratch.max_seq_len as i32).contains(&pos)),
            "native GGUF input exceeds the reserved KV slots or context"
        );
        let pipeline = self
            .gguf_pipeline
            .as_mut()
            .context("native GGUF pipeline missing")?;
        let pipelined_prefill = !decode && rows > pipeline.prefill.segment_rows(rows);
        if pipelined_prefill {
            for stage in &mut pipeline.gpus {
                stage.scratch.d_token_ids.as_mut_slice()[..rows].copy_from_slice(token_ids);
                stage.scratch.d_pos_ids.as_mut_slice()[..rows].copy_from_slice(pos_ids);
                stage.scratch.d_seq_slots.as_mut_slice()[..rows].copy_from_slice(seq_slots);
            }
        }
        let scratch = &mut self.scratch;
        scratch.d_token_ids.as_mut_slice()[..rows].copy_from_slice(token_ids);
        scratch.d_pos_ids.as_mut_slice()[..rows].copy_from_slice(pos_ids);
        scratch.d_seq_slots.as_mut_slice()[..rows].copy_from_slice(seq_slots);
        self.engram_epoch = self.engram_epoch.wrapping_add(1);
        if self.engram_epoch == 0 {
            self.engram_epoch = 1;
        }
        // SAFETY: The previous pass completed before recycling the mapped epoch
        // and input arrays. The wait kernels read the epoch with system-scope acquire.
        unsafe { uva_store_release(scratch.d_engram_expected.as_mut_ptr(), self.engram_epoch) };

        let pipeline = self
            .gguf_pipeline
            .as_ref()
            .context("native GGUF pipeline missing")?;
        // Warm the normal decode path first, then instrument one eager step
        // per requested batch size. No event allocation occurs in normal runs.
        let segments = pipelined_prefill.then(|| pipeline.prefill.segments(rows));
        let profile_rows = segments.as_ref().map_or(rows, |segments| segments[0].len());
        let profile = if let Some(batches) = &pipeline.profile_batches
            && decode
            && matches!(rows, 1 | 4 | 5 | 6)
            && !batches.get()[rows - 1]
            && matches!(
                pipeline.decode_graphs.borrow()[0][rows - 1],
                GgufDecodeGraph::Captured(_)
            ) {
            let mut seen = batches.get();
            seen[rows - 1] = true;
            batches.set(seen);
            Some(GgufStepProfile::new(rows)?)
        } else if !decode
            && profile_rows == pipeline.prefill.segment_rows(rows)
            && segments.as_ref().is_none_or(|segments| {
                segments.len() <= pipeline.prefill.chunks || pipeline.prefill.wave_chunks == 1
            })
            && pipeline.profile_prefill.replace(false)
        {
            Some(GgufStepProfile::new(profile_rows)?)
        } else {
            None
        };
        pipeline
            .engram
            .submit(self.engram_epoch, token_ids, histories, segments.as_deref())?;
        let last_gpu = pipeline.gpus.len() - 1;
        let last = &pipeline.gpus[last_gpu];
        let mut last_chunk_offset = 0;
        let forwarded = if let Some(segments) = &segments {
            last_chunk_offset = segments.last().context("empty GGUF prefill batch")?.start;
            let capture = match pass {
                GgufForwardPass::Prefill { capture, .. } => capture,
                GgufForwardPass::Decode => unreachable!("pipelined decode"),
            };
            self.run_gguf_prefill_pipeline(pipeline, segments, images, capture, profile.as_ref())
        } else {
            self.run_gguf_pipeline(pipeline, rows, images, decode, profile.as_ref())
        };
        let result = forwarded
            .and_then(|()| {
                let seed_from = match pass {
                    GgufForwardPass::Decode => Some(0),
                    GgufForwardPass::Prefill { seed_draft, .. } => {
                        seed_draft.then(|| rows.saturating_sub(WINDOW_RING_CAP))
                    }
                };
                if let Some(first) = seed_from.filter(|_| self.dspark.is_some()) {
                    self.record_dspark_seed_rows(
                        first - last_chunk_offset,
                        rows - first,
                        self.scratch
                            .d_pos_ids
                            .as_ptr()
                            .wrapping_add(last_chunk_offset),
                        self.scratch
                            .d_seq_slots
                            .as_ptr()
                            .wrapping_add(last_chunk_offset),
                        Some(&last.dequant_bf16_scratch),
                        &last.stream,
                    )?;
                }
                Ok(())
            })
            .and_then(|()| {
                let Some(mut sample) = sample else {
                    last.stream.sync()?;
                    return Ok(Vec::new());
                };
                sample.first_row -= last_chunk_offset;
                let sample_profile = profile.as_ref().filter(|_| segments.is_none());
                Self::sample_gguf_rows(pipeline, &self.scratch, sample, sample_profile, true)
            });
        if result.is_err() {
            // Drain launches before the scheduler may reuse mapped inputs for another request.
            for (gpu, stage) in pipeline.gpus.iter().enumerate() {
                if self.device.set_device(gpu).is_ok() {
                    let _ = stage.aux_stream.sync();
                    let _ = stage.stream.sync();
                    if let Some(slabs) = &stage.cold_expert_slabs {
                        let _ = slabs.transfer.sync();
                    }
                }
            }
        }
        let gathered = pipeline.engram.finish();
        let report = if let Some(profile) = profile
            && result.is_ok()
            && gathered.is_ok()
        {
            profile.report(&self.layers, &self.device, decode)
        } else {
            Ok(())
        };
        self.device.set_device(0)?;
        let sampled = result?;
        gathered?;
        report?;
        if decode {
            for (gpu, stage) in pipeline.gpus.iter().enumerate() {
                self.update_live_experts(gpu, stage, rows)?;
            }
            self.device.set_device(0)?;
        }
        Ok(sampled)
    }

    /// Evaluate teacher-forced logits while capturing or replaying each layer's router decisions.
    ///
    /// Audited steps bypass CUDA graphs because the pinned trace changes between sequences.
    pub fn evaluate_gguf_router_audit(
        &mut self,
        tokens: &[u32],
        prefill_len: usize,
        first_scored: usize,
        decode_width: usize,
        audit: GgufRouterAudit,
        visit: impl FnMut(usize, &[f32]) -> Result<()>,
    ) -> Result<GgufRouterAudit> {
        let pipeline = self
            .gguf_pipeline
            .as_mut()
            .context("GGUF router audit requires the rig")?;
        pipeline.router_audit = Some(audit);
        let result = self.evaluate_gguf_teacher_forced(
            tokens,
            prefill_len,
            first_scored,
            decode_width,
            GgufActivationMode::default(),
            visit,
        );
        let audit = self
            .gguf_pipeline
            .as_mut()
            .and_then(|p| p.router_audit.take());
        result?;
        audit.context("GGUF router audit did not return its trace")
    }

    /// Run the native GGUF backbone on fixed teacher tokens and visit the requested logits.
    /// The prompt is processed in full prefill stages. Positions after it use causal decode
    /// batches of at most eight tokens, which also exercises the speculation verification path.
    pub fn evaluate_gguf_teacher_forced(
        &mut self,
        tokens: &[u32],
        prefill_len: usize,
        first_scored: usize,
        decode_width: usize,
        mode: GgufActivationMode,
        mut visit: impl FnMut(usize, &[f32]) -> Result<()>,
    ) -> Result<()> {
        ensure!(
            prefill_len <= tokens.len()
                && first_scored < tokens.len()
                && (1..=GGUF_DECODE_ROWS).contains(&decode_width),
            "invalid GGUF teacher-forcing range"
        );
        let pipeline = self
            .gguf_pipeline
            .as_mut()
            .context("teacher forcing requires the GGUF rig")?;
        ensure!(
            self.dspark.is_none() && self.dfly2.is_none(),
            "teacher forcing requires DS_DRAFTER=none"
        );
        let mode = if gguf_bool_env("DS_GGUF_EXACT_REF")? == Some(true) {
            GgufActivationMode::default()
        } else {
            mode
        };
        if pipeline.activation_mode != mode {
            self.device.set_device(0)?;
            // Graphs capture projection launches. Drop each on the device that owns it.
            for gpu in 0..pipeline.gpus.len() {
                self.device.set_device(gpu)?;
                pipeline.decode_graphs.get_mut()[gpu] =
                    std::array::from_fn(|_| GgufDecodeGraph::Cold);
                pipeline.microbatch_graphs.get_mut()[gpu] =
                    std::array::from_fn(|_| GgufDecodeGraph::Cold);
            }
            self.device.set_device(0)?;
            pipeline.activation_mode = mode;
        }
        // Teacher logits need every hidden row in the batch. A rolling
        // prefill retains only the final segment's hidden rows.
        let pipeline_verify = pipeline.pipeline_verify;
        let prefill_width = pipeline.prefill.segment_rows(pipeline.prefill.stage_rows);
        let hasher = self
            .engram_hasher
            .as_ref()
            .context("missing GGUF Engram hasher")?;
        let mut history = [hasher.pad_compressed_id(); 3];
        let histories: Vec<_> = tokens
            .iter()
            .map(|&token| {
                let previous = history;
                history = [history[1], history[2], hasher.compress_id(token)];
                previous
            })
            .collect();
        let mut logits = vec![0.0; GGUF_DECODE_ROWS * ds41::VOCAB_SIZE];
        let mut first = 0;
        while first < tokens.len() {
            let prefill = first < prefill_len;
            let end = if prefill {
                (first + prefill_width).min(prefill_len)
            } else {
                (first + decode_width).min(tokens.len())
            };
            let positions: Vec<_> = (first..end).map(|pos| pos as i32).collect();
            if pipeline_verify
                && !prefill
                && (2..=ds41::DSPARK_BLOCK_SIZE + 1).contains(&positions.len())
            {
                self.forward_gguf_verify_logits(
                    &tokens[first..end],
                    &positions,
                    &[0; GGUF_DECODE_ROWS][..positions.len()],
                    &histories[first..end],
                    |_, _, _| Ok(true),
                )?;
                let pipeline = self
                    .gguf_pipeline
                    .as_ref()
                    .context("missing teacher pipeline")?;
                let stage = &pipeline.gpus[GGUF_HEAD_GPU];
                let output = &mut logits[..(positions.len() + 1) * ds41::VOCAB_SIZE];
                self.device.set_device(GGUF_HEAD_GPU)?;
                let copied = stage
                    .scratch
                    .logits
                    .copy_prefix_to_host(output, &stage.stream);
                self.device.set_device(0)?;
                copied?;
                for pos in first.max(first_scored)..end {
                    let offset = (pos - first + 1) * ds41::VOCAB_SIZE;
                    visit(pos, &output[offset..offset + ds41::VOCAB_SIZE])?;
                }
                first = end;
                continue;
            }
            self.forward_gguf_rows(
                &tokens[first..end],
                &positions,
                &vec![0; positions.len()],
                &histories[first..end],
                None,
                None,
                if prefill {
                    GgufForwardPass::Prefill {
                        seed_draft: false,
                        capture: None,
                    }
                } else {
                    GgufForwardPass::Decode
                },
            )?;
            let pipeline = self
                .gguf_pipeline
                .as_ref()
                .context("missing GGUF teacher-forcing pipeline")?;
            let stage = &pipeline.gpus[GGUF_HEAD_GPU];
            self.device.set_device(GGUF_HEAD_GPU)?;
            let scored = (|| -> Result<()> {
                for pos in (first.max(first_scored)..end).step_by(GGUF_DECODE_ROWS) {
                    let rows = (end - pos).min(GGUF_DECODE_ROWS);
                    // SAFETY: The forward pass completed these contiguous hidden rows.
                    unsafe {
                        pipeline.project_logits(
                            stage
                                .scratch
                                .h_norm
                                .as_ptr()
                                .add((pos - first) * ds41::HIDDEN_SIZE),
                            stage.scratch.logits.as_ptr().cast_mut(),
                            rows,
                            &stage.stream,
                        )
                    }?;
                    let output = &mut logits[..rows * ds41::VOCAB_SIZE];
                    stage
                        .scratch
                        .logits
                        .copy_prefix_to_host(output, &stage.stream)?;
                    for (offset, row) in output.chunks_exact(ds41::VOCAB_SIZE).enumerate() {
                        visit(pos + offset, row)?;
                    }
                }
                Ok(())
            })();
            self.device.set_device(0)?;
            scored?;
            first = end;
        }
        Ok(())
    }

    fn sample_gguf_rows(
        pipeline: &GgufPipeline,
        shared: &ScratchBuffers,
        sample: GgufSampling<'_>,
        profile: Option<&GgufStepProfile>,
        project_head: bool,
    ) -> Result<Vec<u32>> {
        let stage = &pipeline.gpus[pipeline.gpus.len() - 1];
        let logits = stage.scratch.logits.as_ptr();
        let rows = sample.temperatures.len();
        ensure!(
            rows > 0
                && rows == sample.top_ps.len()
                && rows * ds41::VOCAB_SIZE <= stage.scratch.logits.len()
                && rows == sample.rng_states.len()
                && sample.first_row + rows <= pipeline.prefill.stage_rows.max(GGUF_DECODE_ROWS),
            "invalid native GGUF sampling shape"
        );
        let greedy = sample.temperatures.iter().all(|&temp| temp <= 1e-4);
        if !greedy {
            // SAFETY: The final stage has not started sampling, and the
            // preceding call synchronized before returning these mapped slots.
            unsafe {
                for i in 0..rows {
                    shared
                        .d_sample_temps
                        .as_ptr()
                        .cast_mut()
                        .add(i)
                        .write(sample.temperatures[i]);
                    shared
                        .d_sample_top_ps
                        .as_ptr()
                        .cast_mut()
                        .add(i)
                        .write(sample.top_ps[i]);
                    shared
                        .d_sample_rng_u
                        .as_ptr()
                        .cast_mut()
                        .add(i)
                        .write(next_uniform_f32(&mut sample.rng_states[i]));
                }
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        }
        let started = GgufStepProfile::start(profile, &stage.stream)?;
        let enqueue = |stream: &CudaStream| -> Result<()> {
            // SAFETY: The final layer produces one normalized row for every input.
            // Each sample selects initialized rows and writes into a reserved mapped output.
            unsafe {
                if project_head {
                    let first_hidden = stage
                        .scratch
                        .h_norm
                        .as_ptr()
                        .add(sample.first_row * ds41::HIDDEN_SIZE);
                    pipeline.project_logits(first_hidden, logits.cast_mut(), rows, stream)?;
                }
                let status = if greedy {
                    ffi::ds_argmax_f32(
                        logits,
                        shared.out_ids.as_ptr().cast_mut(),
                        rows as i32,
                        ds41::VOCAB_SIZE as i32,
                        stream.raw(),
                    )
                } else {
                    ffi::ds_sample_top_p_f32(
                        logits,
                        shared.d_sample_temps.as_ptr(),
                        shared.d_sample_top_ps.as_ptr(),
                        shared.d_sample_rng_u.as_ptr(),
                        shared.out_ids.as_ptr().cast_mut(),
                        rows as i32,
                        ds41::VOCAB_SIZE as i32,
                        stream.raw(),
                    )
                };
                check_cuda(status, "gguf_sample")?;
            }
            Ok(())
        };
        if project_head
            && greedy
            && sample.first_row == 0
            && rows <= GGUF_DECODE_ROWS
            && profile.is_none()
        {
            pipeline.greedy_head_graphs.borrow_mut()[rows - 1]
                .enqueue(&stage.stream, enqueue)
                .context("launch native GGUF greedy head")?;
        } else {
            enqueue(&stage.stream)?;
        }
        GgufStepProfile::finish(profile, started, GgufProfilePhase::Sample, &stage.stream)?;
        stage.stream.sync()?;
        let output = &shared.out_ids.as_slice()[..rows];
        ensure!(
            output.iter().all(|&id| (id as usize) < ds41::VOCAB_SIZE),
            "native GGUF logits produced invalid token IDs: {output:?}"
        );
        Ok(output.to_vec())
    }

    /// Record the last layer (Layer 39) for intermediate prefill chunks (`!is_final`):
    /// writes ONLY the persistent state needed by later tokens / `DSpark` (`dsp.main_hidden[2]`
    /// and `window_kv[lid]`), skipping dead Layer-39 attention, shared expert, `MoE` (including
    /// host-resident cold experts), `hc_post_ffn`, `final_norm`, `lm_head`, and `argmax`.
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
            if self.engram_hasher.is_some() && self.store.is_some() {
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
                    eng.wkv.project(
                        self.scratch.engram_emb_uva[eng.layer_hash_idx].as_ptr(),
                        self.scratch.engram_kv_proj.as_ptr().cast_mut(),
                        b as i32,
                        s,
                    )
                },
                "engram_wkv",
            )?;
            check_cuda(
                unsafe {
                    eng.apply_gate(
                        h_a,
                        self.scratch.engram_kv_proj.as_ptr(),
                        b as i32,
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
                layer.wq_a_kv.project(
                    self.scratch.h_norm.as_ptr(),
                    self.scratch.qr.as_ptr().cast_mut(),
                    b as i32,
                    s,
                )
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
    /// Uses 1-launch Compute-Engine `ds_patch_expert_tables` over mapped UVA: ZERO H2D Copy-Engine blocking,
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

        // Update per-expert true activity counts from GPU 384-bit used_mask (1,920B total, ~2us on the host!)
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

    /// Execute one layer-probe or benchmark forward pass.
    pub fn forward_step(&mut self, token_ids: &[u32], pos_ids: &[i32]) -> Result<Vec<u32>> {
        let max_pos_len = if self.is_probe_mode {
            RIG_ACTUAL_MAX_CONTEXT_TOKENS
        } else {
            self.scratch.max_seq_len
        };
        validate_forward_step_inputs(token_ids, pos_ids, self.scratch.max_batch, max_pos_len)?;
        ensure!(self.gguf_pipeline.is_none(), "forward_step requires the layer probe; use forward_real_step for the GGUF pipeline");
        let b = token_ids.len();
        let mut next_tokens = vec![0u32; b];

        // Write validated mapped UVA inputs BEFORE any cold-graph warm-up/capture
        // so RoPE/KV indexing never reads uninitialized pinned host memory.
        self.scratch.d_token_ids.as_mut_slice()[..b].copy_from_slice(token_ids);
        self.scratch.d_pos_ids.as_mut_slice()[..b].copy_from_slice(pos_ids);

        if self.layers.iter().any(|layer| layer.gguf_experts.is_some()) {
            let result = (0..self.layers.len()).try_for_each(|lid| {
                self.record_layer_pre_moe(lid, b, false, &self.stream)?;
                self.record_layer_post_moe(lid, b, false, &self.stream)
            });
            let main_sync = self.stream.sync();
            let aux_sync = self.aux_stream.sync();
            result.and(main_sync).and(aux_sync)?;
            if self.head_weight.is_some() {
                next_tokens.copy_from_slice(&self.scratch.out_ids.as_slice()[..b]);
                self.validate_output_tokens("forward_step", &next_tokens)?;
            }
            self.step_arena.reset();
            return Ok(next_tokens);
        }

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
    /// - CPU Engram n-gram lookup at layers 1 & 14 (151 GiB mmap, 0 HBM!)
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
            if self.gguf_pipeline.is_some() {
                self.scratch.max_batch.max(GGUF_DECODE_ROWS)
            } else {
                self.scratch.max_batch
            },
            self.scratch.max_seq_len,
        )?;
        let b = token_ids.len();
        self.flush_async_prefill()?;
        let _flight = FlightGuard::enter(self.metrics.as_ref(), FlightPhase::DecodeBatched, b);
        _flight.set_subop(FlightSubop::GpuExec);

        if self.gguf_pipeline.is_some() {
            return self.forward_gguf_rows(
                token_ids,
                pos_ids,
                seq_slots,
                engram_histories,
                Some(GgufSampling {
                    first_row: 0,
                    temperatures,
                    top_ps,
                    rng_states,
                }),
                None,
                GgufForwardPass::Decode,
            );
        }

        // 1. Write mapped UVA inputs & epoch BEFORE graph launch/capture!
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

        let engram_store = self.store.clone();
        let engram_tables = engram_store
            .as_deref()
            .map(EngramTables::from_store)
            .transpose()?;
        let gather_engram = |eng_idx: usize,
                             tables: &[EngramTableView<'_>; 2],
                             hasher: &EngramHasher,
                             engram_emb_uva: &mut [PinnedHostBuf<u16>; 2]|
         -> Result<()> {
            let out_u16 = &mut engram_emb_uva[eng_idx].as_mut_slice()
                [..b * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM];
            let out_bf16: &mut [bf16] = unsafe {
                std::slice::from_raw_parts_mut(out_u16.as_mut_ptr().cast::<bf16>(), out_u16.len())
            };
            hasher.hash_and_gather_table_bf16(
                eng_idx,
                token_ids,
                engram_histories,
                &tables[eng_idx],
                out_bf16,
            )
        };

        // 2. Lazily capture whole-step real-KV CUDA Graph per batch size, OR launch warm graph FIRST
        //    and overlap CPU Engram gathers with GPU work.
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
            if let (Some(tables), Some(hasher)) =
                (engram_tables.as_ref(), self.engram_hasher.as_deref())
            {
                let rp = self.scratch.d_engram_ready.as_mut_ptr();
                let mut guard = EngramFlagGuard {
                    ready_ptr: rp,
                    epoch,
                    done0: false,
                    done1: false,
                };
                gather_engram(0, &tables.tables, hasher, &mut self.scratch.engram_emb_uva)?;
                unsafe {
                    uva_store_release(rp, epoch);
                }
                guard.done0 = true;
                gather_engram(1, &tables.tables, hasher, &mut self.scratch.engram_emb_uva)?;
                unsafe {
                    uva_store_release(rp.add(1), epoch);
                }
                guard.done1 = true;
            }
            _flight.set_subop(FlightSubop::StreamSync);
            self.stream.sync()?;
        } else {
            if let (Some(tables), Some(hasher)) =
                (engram_tables.as_ref(), self.engram_hasher.as_deref())
            {
                gather_engram(0, &tables.tables, hasher, &mut self.scratch.engram_emb_uva)?;
                gather_engram(1, &tables.tables, hasher, &mut self.scratch.engram_emb_uva)?;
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

    fn dspark_stream(&self) -> &CudaStream {
        self.gguf_pipeline
            .as_ref()
            .map_or(&self.stream, |pipeline| &pipeline.gpus[GGUF_HEAD_GPU].stream)
    }

    /// Row zero holds the current head output. Preserve the six complete FP32
    /// distributions in rows 1..=6 for the sampler and the teacher-logit audit.
    fn forward_gguf_verify_logits(
        &mut self,
        tokens: &[u32],
        positions: &[i32],
        slots: &[i32],
        histories: &[[i64; 3]],
        mut after_row: impl FnMut(&Self, &GpuExecCtx, usize) -> Result<bool>,
    ) -> Result<()> {
        let vocab = ds41::VOCAB_SIZE;
        self.verify_gguf_microbatches(tokens, positions, slots, histories, |runner, index, _| {
            let pipeline = runner
                .gguf_pipeline
                .as_ref()
                .context("missing verification pipeline")?;
            let stage = &pipeline.gpus[GGUF_HEAD_GPU];
            let logits = &stage.scratch.logits;
            ensure!(
                (index + 2) * vocab <= logits.len(),
                "GGUF verification logits exceed scratch"
            );
            let source = logits.as_ptr();
            let dest = source.wrapping_add((index + 1) * vocab).cast_mut();
            // SAFETY: Source and destination are disjoint reserved rows. Both head
            // writes and the subsequent rejection kernel use this same stream.
            check_cuda(
                unsafe {
                    ffi::ds_cuda_memcpy_d2d(
                        dest.cast(),
                        source.cast(),
                        vocab * size_of::<f32>(),
                        stage.stream.raw(),
                    )
                },
                "save stochastic GGUF verification logits",
            )?;
            after_row(runner, stage, index + 1)
        })?;
        Ok(())
    }

    /// Apply the native rejection sampler to consecutive target and draft distributions.
    fn sample_gguf_verified_rows(
        &self,
        stage: &GpuExecCtx,
        first_target: usize,
        draft_range: std::ops::Range<usize>,
        params_offset: usize,
    ) -> Result<(usize, [u32; 6])> {
        let (draft_logits, proposals, params, tokens, count) = if let Some(draft) = &self.dfly2 {
            (
                &draft.logits,
                draft.proposals(),
                &draft.reject_params,
                &draft.reject_tokens,
                &draft.reject_count,
            )
        } else {
            let draft = self.dspark.as_ref().context("DSpark weights missing")?;
            (
                &draft.draft_logits,
                draft.d_out_ids.as_ptr().wrapping_add(1),
                &draft.d_reject_params,
                &draft.d_reject_tokens,
                &draft.d_reject_count,
            )
        };
        let vocab = ds41::VOCAB_SIZE;
        let k = draft_range.len();
        ensure!(
            k > 0
                && draft_range.end <= ds41::DSPARK_BLOCK_SIZE
                && (first_target + k + 1) * vocab <= stage.scratch.logits.len()
                && params_offset + 8 <= params.len(),
            "invalid GGUF rejection-sampling rows"
        );
        // SAFETY: These rows were produced in order on the head stream. The native
        // sampler is the only writer of the mapped result until the stream joins.
        check_cuda(
            unsafe {
                ffi::ds_dspark_reject_sample_k_f32(
                    stage
                        .scratch
                        .logits
                        .as_ptr()
                        .wrapping_add(first_target * vocab),
                    draft_logits
                        .as_ptr()
                        .wrapping_add(draft_range.start * vocab),
                    proposals.wrapping_add(draft_range.start),
                    params.as_ptr().wrapping_add(params_offset),
                    tokens.as_ptr().cast_mut(),
                    count.as_ptr().cast_mut(),
                    i32::try_from(k)?,
                    ds41::VOCAB_SIZE as i32,
                    stage.stream.raw(),
                )
            },
            "speculative target rejection sampling",
        )?;
        stage.stream.sync()?;
        let count = usize::try_from(count.as_slice()[0])?;
        ensure!(
            (1..=k + 1).contains(&count),
            "invalid speculative rejection count {count}"
        );
        let mut output = [0; 6];
        output[..count].copy_from_slice(&tokens.as_slice()[..count]);
        self.validate_output_tokens("speculative target rejection sampling", &output[..count])?;
        Ok((count, output))
    }

    #[expect(clippy::too_many_arguments)]
    fn verify_gguf_speculation(
        &mut self,
        tokens: &[u32; 6],
        positions: &[i32; 6],
        slots: &[i32; 6],
        histories: &[[i64; 3]; 6],
        temperature: f32,
        top_p: f32,
        rng_state: &mut u64,
    ) -> Result<(usize, [u32; 6])> {
        let pipelined = self.dfly2.is_none() && self.gguf_verify_proposals().is_some();
        let params = if let Some(draft) = &mut self.dfly2 {
            draft.reject_params.as_mut_slice()
        } else {
            self.dspark
                .as_mut()
                .context("DSpark weights missing")?
                .d_reject_params
                .as_mut_slice()
        };
        params[0] = temperature;
        params[1] = top_p;
        for value in &mut params[2..8] {
            *value = next_uniform_f32(rng_state);
        }
        if pipelined {
            // Each proposal keeps its original acceptance uniform. The separate
            // tail uniform is consumed only for the residual or final bonus returned.
            params.copy_within(0..8, 8);
            params.copy_within(4..7, 10);
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

        let mut prefix = None;
        if pipelined {
            self.forward_gguf_verify_logits(
                tokens,
                positions,
                slots,
                histories,
                |runner, stage, rows| {
                    if rows == 3 {
                        let first = runner.sample_gguf_verified_rows(stage, 1, 0..2, 0)?;
                        let both_accepted = first.0 == 3;
                        prefix = Some(first);
                        return Ok(both_accepted);
                    }
                    Ok(true)
                },
            )?;
            if let Some(result) = prefix
                && result.0 < 3
            {
                return Ok(result);
            }
        } else {
            self.forward_gguf_rows(
                tokens,
                positions,
                slots,
                histories,
                None,
                None,
                GgufForwardPass::Decode,
            )?;
        }
        let pipeline = self
            .gguf_pipeline
            .as_ref()
            .context("speculative decode pipeline missing")?;
        let stage = &pipeline.gpus[GGUF_HEAD_GPU];
        self.device.set_device(GGUF_HEAD_GPU)?;
        let result = (|| {
            if let Some((_, mut accepted)) = prefix {
                // Discard the two-proposal sampler's unused bonus. Target row 3
                // verifies proposal index 2. Rows 3..=6 contain its whole suffix.
                let (count, tail) = self.sample_gguf_verified_rows(stage, 3, 2..5, 8)?;
                accepted[2..2 + count].copy_from_slice(&tail[..count]);
                return Ok((2 + count, accepted));
            }
            // SAFETY: The dense forward pass produced six contiguous hidden rows.
            unsafe {
                pipeline.project_logits(
                    stage.scratch.h_norm.as_ptr(),
                    stage.scratch.logits.as_ptr().cast_mut(),
                    6,
                    &stage.stream,
                )
            }?;
            self.sample_gguf_verified_rows(stage, 0, 0..5, 0)
        })();
        self.device.set_device(0)?;
        result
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
        if self.gguf_pipeline.is_some() {
            return self.verify_gguf_speculation(
                token_ids,
                pos_ids,
                seq_slots,
                engram_histories,
                temperature,
                top_p,
                rng_state,
            );
        }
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

        // 1. Write mapped UVA inputs, epoch, AND rejection sampler params BEFORE graph launch!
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

        let engram_store = self.store.clone();
        let engram_tables = engram_store
            .as_deref()
            .map(EngramTables::from_store)
            .transpose()?;
        let gather_engram = |eng_idx: usize,
                             tables: &[EngramTableView<'_>; 2],
                             hasher: &EngramHasher,
                             engram_emb_uva: &mut [PinnedHostBuf<u16>; 2]|
         -> Result<()> {
            let out_u16 = &mut engram_emb_uva[eng_idx].as_mut_slice()
                [..b * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM];
            let out_bf16: &mut [bf16] = unsafe {
                std::slice::from_raw_parts_mut(out_u16.as_mut_ptr().cast::<bf16>(), out_u16.len())
            };
            hasher.hash_and_gather_table_bf16(
                eng_idx,
                token_ids,
                engram_histories,
                &tables[eng_idx],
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
            if let (Some(tables), Some(hasher)) =
                (engram_tables.as_ref(), self.engram_hasher.as_deref())
            {
                let rp = self.scratch.d_engram_ready.as_mut_ptr();
                let mut guard = EngramFlagGuard {
                    ready_ptr: rp,
                    epoch,
                    done0: false,
                    done1: false,
                };
                gather_engram(0, &tables.tables, hasher, &mut self.scratch.engram_emb_uva)?;
                unsafe {
                    uva_store_release(rp, epoch);
                }
                guard.done0 = true;
                gather_engram(1, &tables.tables, hasher, &mut self.scratch.engram_emb_uva)?;
                unsafe {
                    uva_store_release(rp.add(1), epoch);
                }
                guard.done1 = true;
            }
            _flight.set_subop(FlightSubop::StreamSync);
            self.stream.sync()?;
        } else {
            if let (Some(tables), Some(hasher)) =
                (engram_tables.as_ref(), self.engram_hasher.as_deref())
            {
                gather_engram(0, &tables.tables, hasher, &mut self.scratch.engram_emb_uva)?;
                gather_engram(1, &tables.tables, hasher, &mut self.scratch.engram_emb_uva)?;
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
    /// - Overlaps CPU Engram gathers (L1 & L14) behind GPU L0..L13
    /// - Commits completed hot-swaps promptly and throttles new hot-swap scans to every 4th chunk
    ///   (`max_sw = 12, min_h = 2`) to eliminate per-chunk PCIe DMA thrashing & host scans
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

        if self.gguf_pipeline.is_some() {
            self.forward_gguf_rows(
                token_ids,
                pos_ids,
                seq_slots,
                engram_histories,
                None,
                None,
                GgufForwardPass::Prefill {
                    seed_draft: true,
                    capture: None,
                },
            )?;
            return Ok(());
        }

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

        let engram_store = self.store.clone();
        let engram_tables = engram_store
            .as_deref()
            .map(EngramTables::from_store)
            .transpose()?;
        let gather_engram = |eng_idx: usize,
                             tables: &[EngramTableView<'_>; 2],
                             hasher: &EngramHasher,
                             engram_emb_uva: &mut [PinnedHostBuf<u16>; 2]|
         -> Result<()> {
            let out_u16 = &mut engram_emb_uva[eng_idx].as_mut_slice()
                [..b * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM];
            let out_bf16: &mut [bf16] = unsafe {
                std::slice::from_raw_parts_mut(out_u16.as_mut_ptr().cast::<bf16>(), out_u16.len())
            };
            hasher.hash_and_gather_table_bf16(
                eng_idx,
                token_ids,
                engram_histories,
                &tables[eng_idx],
                out_bf16,
            )
        };

        if self.real_prefill_graphs.contains_key(&b) {
            if !self.pending_swaps.is_empty() {
                self.commit_completed_hot_swaps()?;
            }
            self.real_prefill_graphs[&b].launch(&self.stream)?;
            let _ = self.stream.is_idle();
            if let (Some(tables), Some(hasher)) =
                (engram_tables.as_ref(), self.engram_hasher.as_deref())
            {
                let rp = self.scratch.d_engram_ready.as_mut_ptr();
                let mut guard = EngramFlagGuard {
                    ready_ptr: rp,
                    epoch,
                    done0: false,
                    done1: false,
                };
                gather_engram(0, &tables.tables, hasher, &mut self.scratch.engram_emb_uva)?;
                unsafe {
                    uva_store_release(rp, epoch);
                }
                guard.done0 = true;
                gather_engram(1, &tables.tables, hasher, &mut self.scratch.engram_emb_uva)?;
                unsafe {
                    uva_store_release(rp.add(1), epoch);
                }
                guard.done1 = true;
            }
            self.stream.sync()?;
        } else {
            if let (Some(tables), Some(hasher)) =
                (engram_tables.as_ref(), self.engram_hasher.as_deref())
            {
                gather_engram(0, &tables.tables, hasher, &mut self.scratch.engram_emb_uva)?;
                gather_engram(1, &tables.tables, hasher, &mut self.scratch.engram_emb_uva)?;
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
        let Some(draft) = &self.dspark else {
            return Ok(());
        };
        self.record_dspark_seed_rows(
            0,
            n_tokens,
            draft.d_seed_pos.as_ptr(),
            draft.d_seed_slots.as_ptr(),
            None,
            stream,
        )
    }

    fn record_dspark_seed_rows(
        &self,
        first_row: usize,
        n_tokens: usize,
        positions: *const i32,
        slots: *const i32,
        staging: Option<&DeviceBuf<u16>>,
        stream: &CudaStream,
    ) -> Result<()> {
        let Some(ref dsp) = self.dspark else {
            return Ok(());
        };
        let s = stream.raw();
        let d = ds41::HIDDEN_SIZE as i32;
        check_cuda(
            unsafe {
                dsp.main_proj.project_with_staging(
                    dsp.main_hidden
                        .as_ptr()
                        .add(first_row * 3 * ds41::HIDDEN_SIZE),
                    dsp.main_x_raw.as_ptr().cast_mut(),
                    n_tokens as i32,
                    staging,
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
        let pipeline = self
            .gguf_pipeline
            .as_ref()
            .context("DSpark seed pipeline missing")?;
        let source = &pipeline.gpus[GGUF_HEAD_GPU];
        source.ev_handoff.record(stream)?;
        for (m_lid, layer) in dsp.layers.iter().enumerate() {
            let gpu = dspark_layer_gpu(m_lid);
            self.device.set_device(gpu)?;
            let stage = &pipeline.gpus[gpu];
            let stage_stream = &stage.stream;
            source.ev_handoff.wait_on(stage_stream)?;
            // SAFETY: The source event covers the normalized seed rows,
            // and the source stream waits for every consumer before reuse.
            unsafe {
                self.device.memcpy_peer_async(
                    layer.seed_hidden.as_ptr().cast_mut().cast(),
                    gpu,
                    dsp.main_x.as_ptr().cast(),
                    GGUF_HEAD_GPU,
                    n_tokens * ds41::HIDDEN_SIZE * size_of::<u16>(),
                    stage_stream,
                )?;
            }
            check_cuda(
                unsafe {
                    layer.wkv.project_with_staging(
                        layer.seed_hidden.as_ptr(),
                        layer.seed_kv.as_ptr().cast_mut(),
                        n_tokens as i32,
                        Some(&stage.dequant_bf16_scratch),
                        stage_stream.raw(),
                    )
                },
                "dspark_seed_wkv",
            )?;
            check_cuda(
                unsafe {
                    ffi::ds_kv_norm_rope_scatter_strided_bf16(
                        layer.seed_kv.as_ptr(),
                        ds41::HEAD_DIM as i32,
                        layer.kv_norm.as_ptr(),
                        self.rope_cos_sin_sw.as_ptr(),
                        positions.add(first_row),
                        slots.add(first_row),
                        layer.window_kv.as_ptr().cast_mut(),
                        WINDOW_RING_CAP as i32,
                        n_tokens as i32,
                        ds41::HEAD_DIM as i32,
                        ds41::QK_ROPE_HEAD_DIM as i32,
                        ds41::RMS_NORM_EPS,
                        stage_stream.raw(),
                    )
                },
                "dspark_seed_kv_scatter",
            )?;
            stage.ev_handoff.record(stage_stream)?;
        }
        self.device.set_device(GGUF_HEAD_GPU)?;
        for gpu in DSPARK_STAGE_GPUS {
            pipeline.gpus[gpu].ev_handoff.wait_on(stream)?;
        }
        Ok(())
    }

    /// Seed `DSpark` MTP sliding-window KV caches for `n_tokens` accepted backbone positions.
    pub fn dspark_seed_kv(&mut self, seq_slot: i32, start_pos: i32, n_tokens: usize) -> Result<()> {
        if self.dspark.is_none() || n_tokens == 0 {
            return Ok(());
        }
        {
            let dsp = self.dspark.as_mut().unwrap();
            let pos_sl = dsp.d_seed_pos.as_mut_slice();
            let slot_sl = dsp.d_seed_slots.as_mut_slice();
            for i in 0..n_tokens {
                pos_sl[i] = start_pos + i as i32;
                slot_sl[i] = seq_slot;
            }
        }
        let has_graph = self.dspark.as_ref().unwrap().seed_graphs.contains_key(&n_tokens);
        if has_graph {
            self.dspark.as_ref().unwrap().seed_graphs[&n_tokens].launch(&self.stream)?;
        } else {
            self.record_dspark_seed(n_tokens, &self.stream)?;
            self.stream.sync()?;
            let graph = CudaGraphExec::capture(&self.stream, |st| {
                self.record_dspark_seed(n_tokens, st)
            })?;
            self.dspark.as_mut().unwrap().seed_graphs.insert(n_tokens, graph);
        }
        Ok(())
    }

    fn enqueue_dspark_draft_stages(&mut self) -> Result<()> {
        for (m_lid, gpu) in DSPARK_STAGE_GPUS.into_iter().enumerate() {
            self.device.set_device(gpu)?;
            let pipeline = self
                .gguf_pipeline
                .as_ref()
                .context("DSpark draft pipeline missing")?;
            let stage = &pipeline.gpus[gpu];
            if m_lid > 0 {
                let previous_gpu = dspark_layer_gpu(m_lid - 1);
                let previous = &pipeline.gpus[previous_gpu];
                previous.ev_handoff.wait_on(&stage.stream)?;
                let rows = ds41::DSPARK_BLOCK_SIZE;
                // SAFETY: Previous output remains live until the final stage completes.
                unsafe {
                    self.device.memcpy_peer_async(
                        stage.scratch.h_hc.as_ptr().cast_mut().cast(),
                        gpu,
                        previous.scratch.h_hc.as_ptr().cast(),
                        previous_gpu,
                        rows * ds41::HC_MULT * ds41::HIDDEN_SIZE * size_of::<u16>(),
                        &stage.stream,
                    )?;
                    self.device.memcpy_peer_async(
                        stage.scratch.pre_mix.as_ptr().cast_mut().cast(),
                        gpu,
                        previous.scratch.pre_mix.as_ptr().cast(),
                        previous_gpu,
                        rows * ds41::HC_MULT * size_of::<f32>(),
                        &stage.stream,
                    )?;
                    self.device.memcpy_peer_async(
                        stage.scratch.h_norm.as_ptr().cast_mut().cast(),
                        gpu,
                        previous.scratch.h_norm.as_ptr().cast(),
                        previous_gpu,
                        rows * ds41::HIDDEN_SIZE * size_of::<u16>(),
                        &stage.stream,
                    )?;
                }
            }
            let draft = self
                .dspark
                .as_ref()
                .context("DSpark draft weights missing")?;
            if let Some(graph) = &draft.draft_stage_graphs[m_lid] {
                graph.launch(&stage.stream)?;
            } else {
                self.record_dspark_draft_stage(m_lid, &stage.stream)?;
                stage.stream.sync()?;
                let graph = CudaGraphExec::capture(&stage.stream, |stream| {
                    self.record_dspark_draft_stage(m_lid, stream)
                })?;
                self.dspark.as_mut().unwrap().draft_stage_graphs[m_lid] = Some(graph);
            }
            stage.ev_handoff.record(&stage.stream)?;
        }
        // Hand off the 50 KiB normalized hidden states from GPU 2 to GPU 3 so
        // DSpark reuses the backbone LM head and keeps draft logits local to GPU 3.
        self.device.set_device(GGUF_HEAD_GPU)?;
        let pipeline = self
            .gguf_pipeline
            .as_ref()
            .context("DSpark draft pipeline missing")?;
        let head_stage = &pipeline.gpus[GGUF_HEAD_GPU];
        let prev_stage = &pipeline.gpus[DSPARK_GPU];
        prev_stage.ev_handoff.wait_on(&head_stage.stream)?;
        // SAFETY: `prev_stage.scratch.h_norm` remains live until the head stage finishes.
        unsafe {
            self.device.memcpy_peer_async(
                head_stage.scratch.h_norm.as_ptr().cast_mut().cast(),
                GGUF_HEAD_GPU,
                prev_stage.scratch.h_norm.as_ptr().cast(),
                DSPARK_GPU,
                ds41::DSPARK_BLOCK_SIZE * ds41::HIDDEN_SIZE * size_of::<u16>(),
                &head_stage.stream,
            )?;
        }
        Ok(())
    }

    fn record_dspark_draft_stage(&self, m_lid: usize, stream: &CudaStream) -> Result<()> {
        let Some(ref dsp) = self.dspark else {
            return Ok(());
        };
        let pipeline = self
            .gguf_pipeline
            .as_ref()
            .context("DSpark requires the GGUF pipeline")?;
        let stage = &pipeline.gpus[dspark_layer_gpu(m_lid)];
        let layer = &dsp.layers[m_lid];
        let scratch = &stage.scratch;
        let b = ds41::DSPARK_BLOCK_SIZE;
        let d = ds41::HIDDEN_SIZE as i32;
        let hc = ds41::HC_MULT as i32;
        let s = stream.raw();
        let h_a = scratch.h_hc.as_ptr().cast_mut();
        let h_b = scratch.h_hc_alt.as_ptr().cast_mut();
        let pm_a = scratch.pre_mix.as_ptr().cast_mut();
        let pm_b = scratch.next_pre_mix.as_ptr().cast_mut();
        let qr_kv_stride = (ds41::Q_LORA_RANK + ds41::HEAD_DIM) as i32;
        let rope_ptr = self.rope_cos_sin_sw.as_ptr();

        if m_lid == 0 {
            check_cuda(
                unsafe {
                    ffi::ds_cuda_memcpy_d2d(
                        pm_a.cast(),
                        scratch.d_init_pre.as_ptr().cast(),
                        b * ds41::HC_MULT * 4,
                        s,
                    )
                },
                "dspark_init_pre_mix",
            )?;
            check_cuda(
                unsafe {
                    ffi::ds_gguf_embed_expand_hc_bf16_checked(
                        pipeline.embed.format as i32,
                        dsp.d_draft_tids.as_ptr(),
                        pipeline.embed.packed.as_ptr(),
                        h_a,
                        b as i32,
                        d,
                        hc,
                        ds41::VOCAB_SIZE as u64,
                        s,
                    )
                },
                "dspark_embed_expand",
            )?;
        }
        check_cuda(
            unsafe {
                ffi::ds_build_dspark_topk_idxs(
                    dsp.d_start_pos.as_ptr(),
                    layer.topk_indices.as_ptr().cast_mut(),
                    ds41::SLIDING_WINDOW as i32,
                    WINDOW_RING_CAP as i32,
                    b as i32,
                    s,
                )
            },
            "dspark_topk_idxs",
        )?;

        if m_lid == 0 {
            check_cuda(
                unsafe {
                    ffi::ds_hc_pre_rmsnorm_bf16(
                        h_a,
                        pm_a,
                        layer.attn_norm.as_ptr(),
                        scratch.h_norm.as_ptr().cast_mut(),
                        b as i32,
                        d,
                        hc,
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "dspark_l0_pre_attn_norm",
            )?;
        }
        let mega_lid = (ds41::NUM_HIDDEN_LAYERS + m_lid) as i32;

        check_cuda(
            unsafe {
                layer.wq_a_kv.project(
                    scratch.h_norm.as_ptr(),
                    scratch.qr.as_ptr().cast_mut(),
                    b as i32,
                    s,
                )
            },
            "dspark_wq_a_kv",
        )?;
        stage.ev_fork_attn.record(stream)?;
        stage.ev_fork_attn.wait_on(&stage.aux_stream)?;
        check_cuda(
            unsafe {
                ffi::ds_kv_norm_rope_write_strided_bf16(
                    scratch.qr.as_ptr().add(ds41::Q_LORA_RANK),
                    qr_kv_stride,
                    layer.kv_norm.as_ptr(),
                    rope_ptr,
                    dsp.d_draft_pos.as_ptr(),
                    layer.self_kv.as_ptr().cast_mut(),
                    std::ptr::null_mut(),
                    b as i32,
                    ds41::HEAD_DIM as i32,
                    ds41::QK_ROPE_HEAD_DIM as i32,
                    ds41::RMS_NORM_EPS,
                    stage.aux_stream.raw(),
                )
            },
            "dspark_self_kv_aux",
        )?;
        stage.ev_join_kv.record(&stage.aux_stream)?;

        check_cuda(
            unsafe {
                layer.wq_b.project_normalized(
                    scratch.qr.as_ptr(),
                    qr_kv_stride,
                    layer.q_norm.as_ptr(),
                    scratch.qr_norm.as_ptr().cast_mut(),
                    scratch.q.as_ptr().cast_mut(),
                    b as i32,
                    ds41::RMS_NORM_EPS,
                    None,
                    s,
                )
            },
            "dspark_q_norm_wq_b",
        )?;

        stage.ev_join_kv.wait_on(stream)?;
        stage.ev_fork_shared.record(stream)?;
        stage.ev_fork_shared.wait_on(&stage.aux_stream)?;
        check_cuda(
            unsafe {
                ffi::ds_sparse_mla_attn_rope_dual_bf16(
                    scratch.q.as_ptr(),
                    layer.window_kv.as_ptr(),
                    layer.self_kv.as_ptr(),
                    dsp.d_draft_slots.as_ptr(),
                    layer.attn_sink.as_ptr(),
                    layer.topk_indices.as_ptr(),
                    rope_ptr,
                    dsp.d_draft_pos.as_ptr(),
                    scratch.attention_output().cast_mut(),
                    b as i32,
                    ds41::NUM_ATTENTION_HEADS as i32,
                    ds41::HEAD_DIM as i32,
                    ds41::QK_ROPE_HEAD_DIM as i32,
                    WINDOW_RING_CAP as i32,
                    0,
                    // comp_kv_seq = dsp.self_kv directly!
                    (ds41::SLIDING_WINDOW + b) as i32,
                    (ds41::HEAD_DIM as f32).sqrt().recip(),
                    s,
                )
            },
            "dspark_mla",
        )?;
        check_cuda(
            unsafe {
                ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                    h_a,
                    layer.hc_attn_fn.as_ptr(),
                    layer.hc_attn_scale.as_ptr(),
                    layer.hc_attn_base.as_ptr(),
                    pm_b,
                    scratch.post_mix.as_ptr().cast_mut(),
                    scratch.comb_mix.as_ptr().cast_mut(),
                    mega_lid,
                    b as i32,
                    ds41::RMS_NORM_EPS,
                    ds41::HC_EPS,
                    stage.aux_stream.raw(),
                )
            },
            "dspark_hc_attn_aux",
        )?;
        stage.ev_join_attn.record(&stage.aux_stream)?;

        check_cuda(
            unsafe {
                layer.wo_a.project_grouped(
                    scratch.attention_output(),
                    scratch.o_lora.as_ptr().cast_mut(),
                    b as i32,
                    s,
                )
            },
            "dspark_wo_a",
        )?;
        check_cuda(
            unsafe {
                layer.wo_b.project(
                    scratch.o_lora.as_ptr(),
                    scratch.sub_out.as_ptr().cast_mut(),
                    b as i32,
                    s,
                )
            },
            "dspark_wo_b",
        )?;
        stage.ev_join_attn.wait_on(stream)?;

        // Fuse the attention residual update with the draft FFN norm.
        check_cuda(
            unsafe {
                ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                    scratch.sub_out.as_ptr(),
                    std::ptr::null_mut(),
                    h_a,
                    scratch.post_mix.as_ptr(),
                    scratch.comb_mix.as_ptr(),
                    h_b,
                    pm_b,
                    layer.ffn_norm.as_ptr(),
                    scratch.h_norm.as_ptr().cast_mut(),
                    b as i32,
                    0,
                    0,
                    1,
                    ds41::RMS_NORM_EPS,
                    s,
                )
            },
            "dspark_hc_post_attn_pre_ffn",
        )?;
        stage.ev_fork_shared.record(stream)?;
        stage.ev_fork_shared.wait_on(&stage.aux_stream)?;

        // Shared expert (zero act_quant!) + hc_ffn_mixes on aux_stream || 128-expert top-3 MoE on main stream
        check_cuda(
            unsafe {
                layer.shared_w13.project(
                    scratch.h_norm.as_ptr(),
                    scratch.ffn_gate.as_ptr().cast_mut(),
                    b as i32,
                    stage.aux_stream.raw(),
                )
            },
            "dspark_shared_w13_aux",
        )?;
        check_cuda(
            unsafe {
                ffi::ds_swiglu_stacked_bf16(
                    scratch.ffn_gate.as_ptr(),
                    scratch.ffn_act.as_ptr().cast_mut(),
                    b as i32,
                    ds41::MOE_INTERMEDIATE_SIZE as i32,
                    ds41::SWIGLU_LIMIT,
                    stage.aux_stream.raw(),
                )
            },
            "dspark_shared_swiglu_aux",
        )?;
        check_cuda(
            unsafe {
                layer.shared_w2.project(
                    scratch.ffn_act.as_ptr(),
                    scratch.sub_out.as_ptr().cast_mut(),
                    b as i32,
                    stage.aux_stream.raw(),
                )
            },
            "dspark_shared_w2_aux",
        )?;
        check_cuda(
            unsafe {
                ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                    h_b,
                    layer.hc_ffn_fn.as_ptr(),
                    layer.hc_ffn_scale.as_ptr(),
                    layer.hc_ffn_base.as_ptr(),
                    pm_a,
                    scratch.post_mix.as_ptr().cast_mut(),
                    scratch.comb_mix.as_ptr().cast_mut(),
                    mega_lid,
                    b as i32,
                    ds41::RMS_NORM_EPS,
                    ds41::HC_EPS,
                    stage.aux_stream.raw(),
                )
            },
            "dspark_hc_ffn_aux",
        )?;
        stage.ev_join_ffn.record(&stage.aux_stream)?;

        check_cuda(
            unsafe {
                ffi::ds_bf16_gate_coop_f32(
                    scratch.h_norm.as_ptr(),
                    layer.gate_weight.as_ptr(),
                    scratch.gate_logits.as_ptr().cast_mut(),
                    b as i32,
                    ds41::DSPARK_N_ROUTED_EXPERTS as i32,
                    d,
                    s,
                )
            },
            "dspark_router_logits",
        )?;
        check_cuda(
            unsafe {
                ffi::ds_moe_gate_topk(
                    scratch.gate_logits.as_ptr(),
                    layer.gate_bias.as_ptr(),
                    scratch.moe_weights.as_ptr().cast_mut(),
                    scratch.moe_indices.as_ptr().cast_mut(),
                    b as i32,
                    ds41::DSPARK_N_ROUTED_EXPERTS as i32,
                    ds41::DSPARK_NUM_EXPERTS_PER_TOK as i32,
                    ds41::ROUTED_SCALING_FACTOR,
                    s,
                )
            },
            "dspark_router_topk",
        )?;
        layer
            .experts
            .as_ref()
            .context("DSpark routed experts not loaded")?
            .run(
                scratch,
                b,
                ds41::DSPARK_NUM_EXPERTS_PER_TOK,
                Some(&stage.moe_route_plan),
                None,
                stream,
            )?;
        stage.ev_join_ffn.wait_on(stream)?;

        let is_last = dspark_layer_gpu(m_lid) == DSPARK_GPU;
        let norm_w = if is_last {
            dsp.final_norm.as_ptr()
        } else {
            layer.next_attn_norm.as_ptr()
        };
        check_cuda(
            unsafe {
                ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                    scratch.sub_out.as_ptr(),
                    scratch.sub_out_f32.as_ptr().cast_mut(),
                    h_b,
                    scratch.post_mix.as_ptr(),
                    scratch.comb_mix.as_ptr(),
                    h_a,
                    pm_a,
                    norm_w,
                    scratch.h_norm.as_ptr().cast_mut(),
                    b as i32,
                    1,
                    0,
                    0,
                    ds41::RMS_NORM_EPS,
                    s,
                )
            },
            "dspark_hc_post_ffn_pre_next",
        )?;
        Ok(())
    }

    fn record_dspark_head_stage(
        &self,
        probabilistic: bool,
        k_steps: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let Some(ref dsp) = self.dspark else {
            return Ok(());
        };
        let pipeline = self
            .gguf_pipeline
            .as_ref()
            .context("DSpark requires the GGUF pipeline")?;
        let head_stage = &pipeline.gpus[GGUF_HEAD_GPU];
        let b = ds41::DSPARK_BLOCK_SIZE;
        let s = stream.raw();
        let logits_dst = dsp.draft_logits.as_ptr().cast_mut();
        unsafe {
            pipeline.project_logits(
                head_stage.scratch.h_norm.as_ptr(),
                logits_dst,
                b,
                stream,
            )
        }?;
        for i in 0..k_steps.min(b) {
            if probabilistic {
                check_cuda(
                    unsafe {
                        ffi::ds_dspark_markov_add_sample_save_meta_f32(
                            logits_dst.add(i * ds41::VOCAB_SIZE),
                            dsp.markov_embed.as_ptr(),
                            dsp.markov_head.as_ptr(),
                            dsp.d_out_ids.as_ptr().add(i),
                            dsp.d_prob_temp.as_ptr(),
                            dsp.d_prob_top_p.as_ptr(),
                            dsp.d_prob_rng_u.as_ptr().add(i),
                            dsp.d_out_ids.as_ptr().cast_mut().add(i + 1),
                            ds41::VOCAB_SIZE as i32,
                            ds41::DSPARK_MARKOV_RANK as i32,
                            (6 + i) as i32,
                            s,
                        )
                    },
                    "dspark_markov_prob_step",
                )?;
            } else {
                check_cuda(
                    unsafe {
                        ffi::ds_dspark_markov_add_argmax_f32(
                            logits_dst.add(i * ds41::VOCAB_SIZE),
                            dsp.markov_embed.as_ptr(),
                            dsp.markov_head.as_ptr(),
                            dsp.d_out_ids.as_ptr().add(i),
                            dsp.d_out_ids.as_ptr().cast_mut().add(i + 1),
                            ds41::VOCAB_SIZE as i32,
                            ds41::DSPARK_MARKOV_RANK as i32,
                            s,
                        )
                    },
                    "dspark_markov_step",
                )?;
            }
        }
        Ok(())
    }

    /// On-GPU exact FP32 temperature + nucleus top-p categorical sampling into `out_tokens`.
    /// Replaces `B * 129,280 * 4 B` D2H logits transfer + CPU `sort_by` (~30 ms/step at B=8 -> ~40 us).
    fn sample_logits_on_gpu(
        &mut self,
        b: usize,
        temperatures: &[f32],
        top_ps: &[f32],
        rng_states: &mut [u64],
        out_tokens: &mut [u32],
    ) -> Result<()> {
        let temps_uva = self.scratch.d_sample_temps.as_mut_slice();
        let top_ps_uva = self.scratch.d_sample_top_ps.as_mut_slice();
        let rng_u_uva = self.scratch.d_sample_rng_u.as_mut_slice();
        for i in 0..b {
            temps_uva[i] = temperatures[i];
            top_ps_uva[i] = top_ps[i];
            rng_u_uva[i] = next_uniform_f32(&mut rng_states[i]);
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        check_cuda(
            unsafe {
                ffi::ds_sample_top_p_f32(
                    self.scratch.logits.as_ptr(),
                    self.scratch.d_sample_temps.as_ptr(),
                    self.scratch.d_sample_top_ps.as_ptr(),
                    self.scratch.d_sample_rng_u.as_ptr(),
                    self.scratch.out_ids.as_mut_ptr(),
                    b as i32,
                    ds41::VOCAB_SIZE as i32,
                    self.stream.raw(),
                )
            },
            "ds_sample_top_p_f32",
        )?;
        self.stream.sync()?;
        out_tokens[..b].copy_from_slice(&self.scratch.out_ids.as_slice()[..b]);
        Ok(())
    }

    /// Fail explicitly with non-finite logit diagnostics if any GPU-emitted token ID is invalid.
    /// Zero overhead on healthy steps (only copies `self.scratch.logits` on error).
    fn validate_output_tokens(&self, stage: &str, out_ids: &[u32]) -> Result<()> {
        let vocab = ds41::VOCAB_SIZE;
        if out_ids.iter().all(|&t| (t as usize) < vocab) {
            return Ok(());
        }
        let mut host_logits = vec![0.0f32; out_ids.len() * vocab];
        let logits_ok = self
            .scratch
            .logits
            .copy_prefix_to_host(&mut host_logits, &self.stream)
            .is_ok();
        let mut details = Vec::new();
        for (i, &tok) in out_ids.iter().enumerate() {
            if (tok as usize) >= vocab {
                if logits_ok {
                    let row = &host_logits[i * vocab..(i + 1) * vocab];
                    let nan = row.iter().filter(|v| v.is_nan()).count();
                    let inf = row.iter().filter(|v| v.is_infinite()).count();
                    details.push(format!(
                        "row={i} tok={tok:#x} (non_finite={}/{vocab}, nan={nan}, inf={inf})",
                        nan + inf
                    ));
                } else {
                    details.push(format!("row={i} tok={tok:#x} (logits unavailable)"));
                }
            }
        }
        bail!(
            "invalid output token in {stage} (vocab={vocab}): {}",
            details.join("; ")
        );
    }

    /// Generate greedy DSpark proposals, leaving the unused fifth output zero in four-proposal mode.
    pub fn dspark_draft_5(
        &mut self,
        seq_slot: i32,
        start_pos: i32,
        first_tok: u32,
    ) -> Result<[u32; 5]> {
        ensure!(
            (first_tok as usize) < ds41::VOCAB_SIZE,
            "dspark_draft_5 first_tok ({first_tok:#x}) out of vocab bounds [0, {})",
            ds41::VOCAB_SIZE
        );
        {
            let dsp = self.dspark.as_mut().context("dspark not loaded")?;
            let tids = dsp.d_draft_tids.as_mut_slice();
            tids[0] = first_tok;
            for i in 1..5 {
                tids[i] = ds41::DSPARK_NOISE_TOKEN_ID;
            }
            let pos = dsp.d_draft_pos.as_mut_slice();
            let slots = dsp.d_draft_slots.as_mut_slice();
            for i in 0..5 {
                pos[i] = start_pos + 1 + i as i32;
                slots[i] = seq_slot;
            }
            dsp.d_start_pos.as_mut_slice()[0] = start_pos;
            dsp.d_out_ids.as_mut_slice()[0] = first_tok;
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        self.enqueue_dspark_draft_stages()?;
        let stream = self.dspark_stream();
        let state = self.dspark.as_ref().unwrap();
        let proposals = state.greedy_proposals;
        let has_graph = state.draft_graph.is_some();
        if has_graph {
            self.dspark
                .as_ref()
                .unwrap()
                .draft_graph
                .as_ref()
                .unwrap()
                .launch(stream)?;
            stream.sync()?;
        } else {
            self.record_dspark_head_stage(false, proposals, stream)?;
            stream.sync()?;
            let graph = CudaGraphExec::capture(stream, |st| {
                self.record_dspark_head_stage(false, proposals, st)
            })?;
            self.dspark.as_mut().unwrap().draft_graph = Some(graph);
        }
        self.device.set_device(0)?;
        let draft = {
            let out = self.dspark.as_ref().unwrap().d_out_ids.as_slice();
            let mut draft = [0; 5];
            draft[..proposals].copy_from_slice(&out[1..=proposals]);
            draft
        };
        self.validate_output_tokens("dspark_draft_5", &draft[..proposals])?;
        Ok(draft)
    }

    /// Generate 5 probabilistic draft tokens (`J-M-Recipes` Card BR4) in ONE CUDA graph launch,
    /// leaving Markov-augmented `[5, vocab]` F32 draft logits in `dsp.draft_logits` for exact
    /// on-GPU speculative rejection sampling against the backbone target logits!
    pub fn dspark_draft_5_prob(
        &mut self,
        seq_slot: i32,
        start_pos: i32,
        first_tok: u32,
        temperature: f32,
        top_p: f32,
        rng_state: &mut u64,
    ) -> Result<[u32; 5]> {
        self.dspark_draft_k_prob(seq_slot, start_pos, first_tok, temperature, top_p, rng_state, 5, None)
    }

    pub fn dspark_draft_k_prob(
        &mut self,
        seq_slot: i32,
        start_pos: i32,
        first_tok: u32,
        temperature: f32,
        top_p: f32,
        rng_state: &mut u64,
        k_steps: usize,
        stash_batch_idx: Option<usize>,
    ) -> Result<[u32; 5]> {
        ensure!(
            (first_tok as usize) < ds41::VOCAB_SIZE,
            "dspark_draft_5_prob first_tok ({first_tok:#x}) out of vocab bounds [0, {})",
            ds41::VOCAB_SIZE
        );
        {
            let dsp = self.dspark.as_mut().context("dspark not loaded")?;
            let tids = dsp.d_draft_tids.as_mut_slice();
            tids[0] = first_tok;
            for i in 1..5 {
                tids[i] = ds41::DSPARK_NOISE_TOKEN_ID;
            }
            let pos = dsp.d_draft_pos.as_mut_slice();
            let slots = dsp.d_draft_slots.as_mut_slice();
            for i in 0..5 {
                pos[i] = start_pos + 1 + i as i32;
                slots[i] = seq_slot;
            }
            dsp.d_start_pos.as_mut_slice()[0] = start_pos;
            dsp.d_out_ids.as_mut_slice()[0] = first_tok;
            dsp.d_prob_temp.as_mut_slice()[0] = temperature;
            dsp.d_prob_top_p.as_mut_slice()[0] = top_p;
            let rng_u = dsp.d_prob_rng_u.as_mut_slice();
            for i in 0..5 {
                rng_u[i] = next_uniform_f32(rng_state);
            }
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        let ks = match k_steps {
            1 => 1,
            2 => 2,
            3 => 3,
            _ => 5,
        };
        self.enqueue_dspark_draft_stages()?;
        let stream = self.dspark_stream();
        let has_graph = {
            let dsp = self.dspark.as_ref().unwrap();
            match ks {
                1 => dsp.draft_prob_graph_k1.is_some(),
                2 => dsp.draft_prob_graph_k2.is_some(),
                3 => dsp.draft_prob_graph_k3.is_some(),
                _ => dsp.draft_prob_graph.is_some(),
            }
        };
        if has_graph {
            let dsp = self.dspark.as_ref().unwrap();
            let g = match ks {
                1 => dsp.draft_prob_graph_k1.as_ref().unwrap(),
                2 => dsp.draft_prob_graph_k2.as_ref().unwrap(),
                3 => dsp.draft_prob_graph_k3.as_ref().unwrap(),
                _ => dsp.draft_prob_graph.as_ref().unwrap(),
            };
            g.launch(stream)?;
            if let Some(s_idx) = stash_batch_idx {
                let vocab = ds41::VOCAB_SIZE;
                let dst = unsafe {
                    dsp.draft_logits_batch.as_ptr().cast_mut().add(s_idx * k_steps * vocab)
                };
                check_cuda(
                    unsafe {
                        ffi::ds_cuda_memcpy_d2d(
                            dst.cast(),
                            dsp.draft_logits.as_ptr().cast(),
                            k_steps * vocab * std::mem::size_of::<f32>(),
                            stream.raw(),
                        )
                    },
                    "dspark_batch_save_draft_logits",
                )?;
                check_cuda(
                    unsafe {
                        ffi::ds_dspark_stash_draft_meta(
                            (12 + s_idx * k_steps) as i32,
                            k_steps as i32,
                            stream.raw(),
                        )
                    },
                    "dspark_stash_draft_meta",
                )?;
            }
            stream.sync()?;
        } else {
            self.record_dspark_head_stage(true, ks, stream)?;
            stream.sync()?;
            let graph = CudaGraphExec::capture(stream, |st| {
                self.record_dspark_head_stage(true, ks, st)
            })?;
            let dsp = self.dspark.as_mut().unwrap();
            match ks {
                1 => dsp.draft_prob_graph_k1 = Some(graph),
                2 => dsp.draft_prob_graph_k2 = Some(graph),
                3 => dsp.draft_prob_graph_k3 = Some(graph),
                _ => dsp.draft_prob_graph = Some(graph),
            }
            if let Some(s_idx) = stash_batch_idx {
                let stream = self.dspark_stream();
                let dsp = self.dspark.as_ref().unwrap();
                let vocab = ds41::VOCAB_SIZE;
                let dst = unsafe {
                    dsp.draft_logits_batch.as_ptr().cast_mut().add(s_idx * k_steps * vocab)
                };
                check_cuda(
                    unsafe {
                        ffi::ds_cuda_memcpy_d2d(
                            dst.cast(),
                            dsp.draft_logits.as_ptr().cast(),
                            k_steps * vocab * std::mem::size_of::<f32>(),
                            stream.raw(),
                        )
                    },
                    "dspark_batch_save_draft_logits",
                )?;
                check_cuda(
                    unsafe {
                        ffi::ds_dspark_stash_draft_meta(
                            (12 + s_idx * k_steps) as i32,
                            k_steps as i32,
                            stream.raw(),
                        )
                    },
                    "dspark_stash_draft_meta",
                )?;
                stream.sync()?;
            }
        }
        self.device.set_device(0)?;
        let draft = {
            let out = self.dspark.as_ref().unwrap().d_out_ids.as_slice();
            [out[1], out[2], out[3], out[4], out[5]]
        };
        self.validate_output_tokens("dspark_draft_5_prob", &draft[..k_steps.min(5)])?;
        Ok(draft)
    }

    /// Whether the runner captures completed sliding-window blocks during prefill.
    #[inline]
    pub(crate) fn captures_prefill_windows_inline(&self) -> bool {
        self.gguf_pipeline.is_some() || self.prefill_scratch.is_some()
    }

    /// Native GGUF kernels support any prefill row count within the per-stage scratch capacity.
    pub(crate) fn supports_ragged_prefill(&self) -> bool {
        self.gguf_pipeline.is_some()
    }

    pub fn max_prefill_chunk(&self) -> usize {
        if let Some(pipeline) = &self.gguf_pipeline {
            return pipeline.prefill.batch_rows();
        }
        self.prefill_scratch
            .as_ref()
            .map_or_else(|| self.scratch.max_batch.min(16), |p| p.max_m)
    }

    /// Bound each mixed prefill/decode turn to the original 1,024-row budget.
    pub(crate) fn scheduled_prefill_chunk(&self, has_decode: bool) -> usize {
        let rows = self.max_prefill_chunk();
        if has_decode && self.gguf_pipeline.is_some() {
            rows.min(1024)
        } else {
            rows
        }
    }

    /// Leave an early admission point before filling the normal Mix four-GPU pipeline.
    pub(crate) fn opening_prefill_chunk(&self, normal_rows: usize) -> usize {
        if normal_rows == 16 * 1024
            && self.scratch.max_batch == 4
            && self
                .gguf_pipeline
                .as_ref()
                .is_some_and(|pipeline| pipeline.head.dtype == DType::Q6_K)
        {
            normal_rows / 2
        } else {
            normal_rows
        }
    }

    /// Causal multi-token prompt prefill chunk (`tokens.len() <= max_prefill_chunk()`) for one `seq_slot`.
    /// Dispatches `k <= 16` to the warm CUDA-Graph path (taking the intermediate-prefill fast path
    /// when `!is_final`) and `17..=512` to the dedicated large-chunk Tensor Core MXFP4 `MoE` + `FlashMLA`
    /// path (capturing crossed 128-token `WindowBlock`s internally, skipping intermediate LM head,
    /// and seeding `DSpark` KV when needed).
    /// Returns `(last_predicted_token_if_final, final_engram_hist)`.
    #[inline]
    pub fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    pub fn encode_images(
        &self,
        images: &[ds_frontend::PreparedImage],
    ) -> Result<Vec<crate::vision::EncodedImage>> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        let vis = self
            .vision
            .as_ref()
            .context("vision encoder not loaded in this engine")?;
        let mut out = Vec::with_capacity(images.len());
        for img in images {
            out.push(vis.encode_image(img, &self.stream)?);
        }
        Ok(out)
    }

    #[expect(clippy::too_many_arguments)]
    pub fn forward_real_prefill_chunk(
        &mut self,
        seq_slot: i32,
        start_pos: usize,
        tokens: &[u32],
        next_tokens: Option<&[u32]>,
        init_hist: [i64; 3],
        temperature: f32,
        top_p: f32,
        is_final: bool,
        prompt_len: usize,
        shared_target: Option<usize>,
        encoded_images: Option<&[crate::vision::EncodedImage]>,
        rng_state: &mut u64,
    ) -> Result<(Option<u32>, [i64; 3])> {
        let k = tokens.len();
        let max_k = self.max_prefill_chunk();
        ensure!(k > 0 && k <= max_k, "prefill chunk {k} must be in 1..={max_k}");
        let has_img = encoded_images.is_some_and(|imgs| !imgs.is_empty());
        if let Some(layout) = self.gguf_pipeline.as_ref().map(|pipeline| pipeline.prefill) {
            let _flight = FlightGuard::enter(self.metrics.as_ref(), FlightPhase::PrefillSmall, k);
            let hasher = self
                .engram_hasher
                .as_deref()
                .context("native GGUF Engram hasher missing")?;
            let mut history = init_hist;
            let histories: Vec<_> = tokens
                .iter()
                .map(|&token| {
                    let row = history;
                    history = [history[1], history[2], hasher.compress_id(token)];
                    row
                })
                .collect();
            let end = start_pos
                .checked_add(k)
                .context("native GGUF prefill position overflow")?;
            ensure!(
                end <= self.scratch.max_seq_len,
                "native GGUF prefill exceeds the reserved context"
            );
            let positions: Vec<_> = (start_pos..end).map(|pos| pos as i32).collect();
            let slots = vec![seq_slot; k];
            let temperatures = [temperature];
            let top_ps = [top_p];
            let sample = is_final.then_some(GgufSampling {
                first_row: k - 1,
                temperatures: &temperatures,
                top_ps: &top_ps,
                rng_states: std::slice::from_mut(rng_state),
            });
            let images = encoded_images.map(|images| GgufVisionInput { images, start_pos });
            let seed_draft = is_final
                || prefill_chunk_needs_dspark_seed(start_pos, k, prompt_len, shared_target);
            let slot = seq_slot as usize;
            let existing = self.slot_total_win_blocks(slot);
            let blocks = prefill_completed_window_blocks(
                existing,
                start_pos,
                k,
                prompt_len,
                self.window_capture_limit(existing, prompt_len),
            );
            let capture = if k > layout.segment_rows(k) {
                blocks
                    .first()
                    .zip(blocks.last())
                    .map(|(&first_block, &last)| PrefillWindowCapture {
                        slot,
                        first_block,
                        end_block: last + 1,
                        start_pos,
                    })
            } else {
                None
            };
            let output = self.forward_gguf_rows(
                tokens,
                &positions,
                &slots,
                &histories,
                sample,
                images,
                GgufForwardPass::Prefill {
                    seed_draft,
                    capture,
                },
            )?;
            let first_seeded = start_pos.max(end.saturating_sub(WINDOW_RING_CAP));
            if let Some(capture) = capture {
                self.finish_rolling_window_capture(capture, seed_draft.then_some(first_seeded))?;
            } else {
                for block in blocks {
                    self.capture_prefill_window_block(
                        slot,
                        (block + 1) * PREFIX_WIN_BLOCK,
                        seed_draft && block * PREFIX_WIN_BLOCK >= first_seeded,
                    )?;
                }
            }
            return Ok((output.first().copied(), history));
        }
        // Keep short prompts (k < 64) on the warm B<=16 CUDA-Graph path for lowest short-TTFT
        // and hot-swap warmup; dispatch large chunks (or any chunk with image spans) to PrefillScratch.
        if (k >= 64 || has_img) && self.prefill_scratch.is_some() {
            let (tok, final_hist) = self.forward_real_prefill_large(
                seq_slot,
                start_pos,
                tokens,
                next_tokens,
                init_hist,
                temperature,
                top_p,
                is_final,
                prompt_len,
                shared_target,
                encoded_images,
                rng_state,
            )?;
            return Ok((if is_final { Some(tok) } else { None }, final_hist));
        }
        let seed_dspark =
            is_final || prefill_chunk_needs_dspark_seed(start_pos, k, prompt_len, shared_target);
        ensure!(k <= 16, "prefill chunk {k} > 16 without PrefillScratch");
        let mut pos_ids = [0i32; 16];
        let mut seq_slots = [seq_slot; 16];
        let mut hists = [[0i64; 3]; 16];
        let pad_cid = self
            .engram_hasher
            .as_ref()
            .map_or(2, |h| h.pad_compressed_id());
        let mut cur_h = init_hist;
        for i in 0..k {
            pos_ids[i] = (start_pos + i) as i32;
            seq_slots[i] = seq_slot;
            hists[i] = cur_h;
            let cid = self
                .engram_hasher
                .as_deref()
                .map_or(pad_cid, |h| h.compress_id(tokens[i]));
            cur_h = [cur_h[1], cur_h[2], cid];
        }

        let pred_tok = if is_final {
            let mut temps = [0.0f32; 16];
            let mut top_ps = [1.0f32; 16];
            temps[k - 1] = temperature;
            top_ps[k - 1] = top_p;
            let preds = self.forward_real_step(
                tokens,
                &pos_ids[..k],
                &seq_slots[..k],
                &hists[..k],
                &temps[..k],
                &top_ps[..k],
                rng_state,
            )?;
            Some(preds[k - 1])
        } else {
            self.forward_real_prefill_step(
                tokens,
                &pos_ids[..k],
                &seq_slots[..k],
                &hists[..k],
            )?;
            None
        };

        if seed_dspark {
            self.dspark_seed_kv(seq_slot, start_pos as i32, k)?;
        }
        Ok((pred_tok, cur_h))
    }

    /// Dedicated large-chunk (`64 <= k <= PREFILL_MAX_M = 2048`) causal prefill path using
    /// `PrefillScratch` (512-token attention/Engram/shared strips + full-chunk 2048-token split
    /// HBM + 2-bank Copy-Engine-staged cold MXFP4 `MoE` with fused W13+SwiGLU), 2560-slot per-layer
    /// window ring staging, inline 128-token `WindowBlock` capture, L39 post-KV skip on `!is_final`,
    /// and last-token-only LM head on final chunks.
    #[expect(clippy::too_many_arguments)]
    fn forward_real_prefill_large(
        &mut self,
        seq_slot: i32,
        start_pos: usize,
        tokens: &[u32],
        next_tokens: Option<&[u32]>,
        init_hist: [i64; 3],
        temperature: f32,
        top_p: f32,
        is_final: bool,
        prompt_len: usize,
        shared_target: Option<usize>,
        encoded_images: Option<&[crate::vision::EncodedImage]>,
        rng_state: &mut u64,
    ) -> Result<(u32, [i64; 3])> {
        let k = tokens.len();
        ensure!(
            seq_slot >= 0 && (seq_slot as usize) < self.scratch.max_batch,
            "prefill seq_slot ({seq_slot}) out of bounds [0, {})",
            self.scratch.max_batch
        );
        let seq_slot_u = seq_slot as usize;
        ensure!(
            start_pos + k <= self.scratch.max_seq_len,
            "prefill range [{start_pos}..{}) exceeds max_seq_len ({})",
            start_pos + k,
            self.scratch.max_seq_len
        );

        // Commit any background hot-swaps completed before this chunk so expert tables stay consistent.
        if !self.pending_swaps.is_empty() {
            self.commit_completed_hot_swaps()?;
        }
        let _flight = FlightGuard::enter(self.metrics.as_ref(), FlightPhase::PrefillLarge, k);
        _flight.set_subop(FlightSubop::EngramGather);

        let pad_cid = self
            .engram_hasher
            .as_ref()
            .map_or(2, |h| h.pad_compressed_id());
        let mut hists = Vec::with_capacity(k);
        let mut cur_h = init_hist;
        for &tid in tokens {
            hists.push(cur_h);
            let cid = self
                .engram_hasher
                .as_deref()
                .map_or(pad_cid, |h| h.compress_id(tid));
            cur_h = [cur_h[1], cur_h[2], cid];
        }

        let n_layers = self.layers.len();
        let blk_elems = PREFIX_WIN_BLOCK * ds41::HEAD_DIM;
        let win_blk_elems = n_layers * blk_elems;
        let mtp_blk_elems = ds41::NUM_MTP_LAYERS * blk_elems;
        let strip_m = self
            .prefill_scratch
            .as_ref()
            .expect("prefill_scratch checked Some")
            .strip_m;
        let need_dspark_seed = self.dspark.is_some()
            && (self.in_warmup
                || is_final
                || prefill_chunk_needs_dspark_seed(start_pos, k, prompt_len, shared_target));
        let dspark_tail_m = k.min(PREFILL_DSPARK_TAIL_M.min(strip_m));
        let dspark_tail_off = k - dspark_tail_m;

        let existing_blocks = self.slot_total_win_blocks(seq_slot_u);
        let block_ids = if self.is_probe_mode || self.in_warmup {
            Vec::new()
        } else {
            prefill_completed_window_blocks(
                existing_blocks,
                start_pos,
                k,
                prompt_len,
                self.window_capture_limit(existing_blocks, prompt_len),
            )
        };
        debug_assert!(block_ids.len() <= MAX_WIN_BOUNCE_SLOTS);
        let mut block_mtp_slots: Vec<Option<usize>> = Vec::with_capacity(block_ids.len());
        let mut next_mtp_slot = 0usize;
        for &b_idx in &block_ids {
            let blk_start = b_idx * PREFIX_WIN_BLOCK;
            if need_dspark_seed
                && blk_start >= start_pos + dspark_tail_off
                && next_mtp_slot < MAX_MTP_BOUNCE_SLOTS
            {
                block_mtp_slots.push(Some(next_mtp_slot));
                next_mtp_slot += 1;
            } else {
                block_mtp_slots.push(None);
            }
        }

        // Claim the next reusable pinned bounce bank and drain ONLY its older DMA (already finished
        // from 2 chunks ago -> plain host Vec<u16> copy, ZERO per-block cudaHostAlloc / stream.sync!).
        let wb_bank_idx = if block_ids.is_empty() {
            None
        } else if let Some(ref mut pool) = self.win_bounce {
            let b_idx = pool.next_bank;
            pool.drain_bank(b_idx, &mut self.slot_win_blocks)?;
            pool.next_bank = b_idx ^ 1;
            Some(b_idx)
        } else {
            None
        };

        // 1. Claim the ping-pong PrefillInputBank (reusing cross-chunk prefetched Engram if the
        //    previous chunk already gathered it into this bank behind 350ms of GPU compute!) and
        //    schedule next-chunk Engram prefetch into the alternate bank on the same worker thread.
        let cur_tokens_hash = hash_prefill_tokens(tokens);
        let engram_store = self.store.clone();
        let engram_tables = engram_store
            .as_deref()
            .map(EngramTables::from_store)
            .transpose()?;
        let engram_hasher = self.engram_hasher.as_deref();
        let can_engram = engram_tables.is_some() && engram_hasher.is_some();
        let (in_bank_idx, engram_dst_ptrs, engram_prefetched, next_prefetch_plan) = {
            let prefill = self
                .prefill_scratch
                .as_mut()
                .expect("prefill_scratch checked Some");
            ensure!(
                k <= prefill.max_m,
                "prefill k={k} exceeds PrefillScratch max_m={}",
                prefill.max_m
            );
            let pref_opt = prefill.prefetched_engram.take();
            let (idx, hit) = match pref_opt {
                Some(pref)
                    if can_engram
                        && !self.in_warmup
                        && !self.is_probe_mode
                        && pref.seq_slot == seq_slot
                        && pref.start_pos == start_pos
                        && pref.len == k
                        && pref.init_hist == init_hist
                        && pref.tokens_hash == cur_tokens_hash =>
                {
                    prefill.input_bank_idx = pref.bank_idx ^ 1;
                    (pref.bank_idx, true)
                }
                _ => {
                    let i = prefill.input_bank_idx;
                    prefill.input_bank_idx = i ^ 1;
                    (i, false)
                }
            };
            {
                let bank = &mut prefill.input_banks[idx];
                if bank.in_flight {
                    bank.done_ev.sync()?;
                    bank.in_flight = false;
                }
                bank.d_token_ids.as_mut_slice()[..k].copy_from_slice(tokens);
                let pos_sl = bank.d_pos_ids.as_mut_slice();
                let slot_sl = bank.d_seq_slots.as_mut_slice();
                for i in 0..k {
                    pos_sl[i] = (start_pos + i) as i32;
                    slot_sl[i] = seq_slot;
                }
            }
            let ptrs = [
                prefill.input_banks[idx].engram_emb_uva[0].as_mut_slice().as_mut_ptr(),
                prefill.input_banks[idx].engram_emb_uva[1].as_mut_slice().as_mut_ptr(),
            ];
            let next_plan = if can_engram && !self.in_warmup && !self.is_probe_mode && !is_final {
                next_tokens.and_then(|nt| {
                    if nt.len() >= 64 && nt.len() <= prefill.max_m {
                        let nb_idx = idx ^ 1;
                        let nb = &mut prefill.input_banks[nb_idx];
                        let need_sync = nb.in_flight;
                        let n_ptrs = [
                            nb.engram_emb_uva[0].as_mut_slice().as_mut_ptr() as usize,
                            nb.engram_emb_uva[1].as_mut_slice().as_mut_ptr() as usize,
                        ];
                        Some((nb_idx, need_sync, n_ptrs, nt, hash_prefill_tokens(nt)))
                    } else {
                        None
                    }
                })
            } else {
                None
            };
            (idx, ptrs, hit, next_plan)
        };
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        let engram_elems = k * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM;
        let engram_dst_addrs = [engram_dst_ptrs[0] as usize, engram_dst_ptrs[1] as usize];
        let cur_engram_done = !can_engram || engram_prefetched;
        let engram_ready = [
            std::sync::atomic::AtomicBool::new(cur_engram_done),
            std::sync::atomic::AtomicBool::new(cur_engram_done),
        ];
        let engram_err: parking_lot::Mutex<Option<anyhow::Error>> = parking_lot::Mutex::new(None);
        let next_prefetched_ok = std::sync::atomic::AtomicBool::new(false);
        let wait_engram = |eng_idx: usize| -> Result<()> {
            while !engram_ready[eng_idx].load(std::sync::atomic::Ordering::Acquire) {
                std::thread::yield_now();
            }
            if let Some(err) = engram_err.lock().take() {
                return Err(err);
            }
            Ok(())
        };

        // 2. Execute all 40 layers while a scoped background thread runs Zen 2 CPU Engram
        //    gathers for Layer 1 (eng_idx=0) and Layer 14 (eng_idx=1) completely off the Layer 0/1
        //    GPU submission critical path!
        _flight.set_subop(FlightSubop::GpuExec);
        let prefill = self
            .prefill_scratch
            .as_ref()
            .expect("prefill_scratch checked Some");
        let in_bank = &prefill.input_banks[in_bank_idx];
        let win_bounce_win_ptr: *mut u16 = wb_bank_idx
            .and_then(|bi| self.win_bounce.as_ref().map(|p| p.banks[bi].window_kv.as_ptr().cast_mut()))
            .unwrap_or(std::ptr::null_mut());
        let win_bounce_mtp_ptr: *mut u16 = wb_bank_idx
            .and_then(|bi| self.win_bounce.as_ref().map(|p| p.banks[bi].mtp_window_kv.as_ptr().cast_mut()))
            .unwrap_or(std::ptr::null_mut());
        let s = self.stream.raw();
        let aux = self.aux_stream.raw();
        let swap_s = self.swap_stream.raw();
        let d_u = ds41::HIDDEN_SIZE;
        let hc_u = ds41::HC_MULT;
        let d = d_u as i32;
        let hc = hc_u as i32;
        let m = k as i32;
        let qr_kv_stride = (ds41::Q_LORA_RANK + ds41::HEAD_DIM) as i32;
        let h_a = prefill.h_hc.as_ptr().cast_mut();
        let h_b = prefill.h_hc_alt.as_ptr().cast_mut();
        let pm_a = prefill.pre_mix.as_ptr().cast_mut();
        let pm_b = prefill.next_pre_mix.as_ptr().cast_mut();
        let max_b = self.scratch.max_batch;
        let win_ring_elems = WINDOW_RING_CAP * ds41::HEAD_DIM;
        let topk_row = ds41::SLIDING_WINDOW + ds41::INDEX_TOPK;
        let idx_q_row = ds41::INDEX_N_HEADS * ds41::INDEX_HEAD_DIM;
        let eng_row = ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM;

        let hists_sl = &hists[..k];
        std::thread::scope(|scope| -> Result<()> {
            if let (Some(engram_tables), Some(hasher)) = (&engram_tables, engram_hasher)
                && (!cur_engram_done || next_prefetch_plan.is_some())
            {
                let ready_ref = &engram_ready;
                let err_ref = &engram_err;
                let next_ok_ref = &next_prefetched_ok;
                let next_done_ev = next_prefetch_plan.map(|(nb_idx, need_sync, _, _, _)| {
                    (need_sync, &prefill.input_banks[nb_idx].done_ev)
                });
                let tables = &engram_tables.tables;
                let next_job = next_prefetch_plan.map(|(_, _, n_ptrs, nt, _)| (n_ptrs, nt, cur_h));
                scope.spawn(move || {
                    if !cur_engram_done {
                        for eng_idx in 0..2 {
                            let out_bf16: &mut [bf16] = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (engram_dst_addrs[eng_idx] as *mut u16).cast::<bf16>(),
                                    engram_elems,
                                )
                            };
                            if let Err(e) = hasher.hash_and_gather_table_bf16(
                                eng_idx,
                                tokens,
                                hists_sl,
                                &tables[eng_idx],
                                out_bf16,
                            ) {
                                *err_ref.lock() = Some(e);
                            }
                            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
                            ready_ref[eng_idx].store(true, std::sync::atomic::Ordering::Release);
                        }
                    }
                    if let Some((n_ptrs, nt, init_nh)) = next_job {
                        if let Some((true, ev)) = next_done_ev
                            && ev.sync().is_err()
                        {
                            return;
                        }
                        let nk = nt.len();
                        let mut nhists = Vec::with_capacity(nk);
                        let mut ch = init_nh;
                        for &tid in nt {
                            nhists.push(ch);
                            let cid = hasher.compress_id(tid);
                            ch = [ch[1], ch[2], cid];
                        }
                        let n_elems = nk * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM;
                        let mut ok = true;
                        for eng_idx in 0..2 {
                            let out_bf16: &mut [bf16] = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (n_ptrs[eng_idx] as *mut u16).cast::<bf16>(),
                                    n_elems,
                                )
                            };
                            if hasher
                                .hash_and_gather_table_bf16(
                                    eng_idx,
                                    nt,
                                    &nhists,
                                    &tables[eng_idx],
                                    out_bf16,
                                )
                                .is_err()
                            {
                                ok = false;
                                break;
                            }
                        }
                        if ok {
                            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
                            next_ok_ref.store(true, std::sync::atomic::Ordering::Release);
                        }
                    }
                });
            }

            for lid in 0..n_layers {
                _flight.set_layer(Some(lid as u8));
                _flight.set_subop(FlightSubop::GpuExec);
                let layer = &self.layers[lid];
                let is_last = lid + 1 == n_layers;
                let rope_ptr = if layer.compress_ratio == 0 {
                    self.rope_cos_sin_sw.as_ptr()
                } else {
                    self.rope_cos_sin.as_ptr()
                };

                if lid == 0 {
                    check_cuda(
                        unsafe {
                            ffi::ds_cuda_memcpy_d2d(
                                pm_a.cast(),
                                prefill.d_init_pre.as_ptr().cast(),
                                k * hc_u * 4,
                                s,
                            )
                        },
                        "prefill_init_pre_mix",
                    )?;
                    if let Some(ref embed) = self.embed_weight {
                        check_cuda(
                            unsafe {
                                ffi::ds_embed_expand_hc_bf16(
                                    in_bank.d_token_ids.as_ptr(),
                                    embed.as_ptr(),
                                    h_a,
                                    m,
                                    d,
                                    hc,
                                    s,
                                )
                            },
                            "prefill_embed_expand_hc",
                        )?;
                    }
                    if let (Some(vis), Some(imgs)) = (self.vision.as_ref(), encoded_images) {
                        vis.inject_into_chunk(imgs, start_pos, k, h_a, &self.stream)?;
                    }
                }

                // Engram at layers 1 & 14 in <=strip_m strips (reusing q_or_shared!).
                if let Some(ref eng) = layer.engram {
                    wait_engram(eng.layer_hash_idx)?;
                    let mut so = 0usize;
                    while so < k {
                        let sub_m = (k - so).min(strip_m);
                        check_cuda(
                            unsafe {
                                eng.wkv.project(
                                    in_bank.engram_emb_uva[eng.layer_hash_idx]
                                        .as_ptr()
                                        .add(so * eng_row),
                                    prefill.q_or_shared.as_ptr().cast_mut(),
                                    sub_m as i32,
                                    s,
                                )
                            },
                            "prefill_engram_wkv",
                        )?;
                        check_cuda(
                            unsafe {
                                eng.apply_gate(
                                    h_a.add(so * hc_u * d_u),
                                    prefill.q_or_shared.as_ptr(),
                                    sub_m as i32,
                                    s,
                                )
                            },
                            "prefill_engram_gate",
                        )?;
                        so += sub_m;
                    }
                }

                // Extract DSpark target hidden h.mean(dim=2) for trailing <=512 tokens at L37..L39.
                // `dspark_main_hidden_ptr()` aliases `cand_blocks` which is dead after L36!
                if need_dspark_seed && (37..=39).contains(&lid) {
                    debug_assert!(
                        layer.indexer.is_none(),
                        "L37..L39 must not read cand_blocks"
                    );
                    check_cuda(
                        unsafe {
                            ffi::ds_extract_hc_mean_bf16(
                                h_a.add(dspark_tail_off * hc_u * d_u),
                                prefill.dspark_main_hidden_ptr(),
                                (lid - 37) as i32,
                                3,
                                dspark_tail_m as i32,
                                d,
                                hc,
                                s,
                            )
                        },
                        "prefill_dspark_extract_hc_mean",
                    )?;
                }

                // Stage prior 128-token sliding window into 2560-slot per-layer prefill ring ONCE per layer.
                let win_slot_off = (lid * max_b + seq_slot_u) * win_ring_elems;
                let win_slot_ptr =
                    unsafe { self.scratch.window_kv.as_ptr().cast_mut().add(win_slot_off) };
                check_cuda(
                    unsafe {
                        ffi::ds_prefill_window_kv_prepare_bf16(
                            win_slot_ptr,
                            prefill.prefill_win_kv.as_ptr().cast_mut(),
                            start_pos as i32,
                            ds41::SLIDING_WINDOW as i32,
                            WINDOW_RING_CAP as i32,
                            PREFILL_WIN_RING as i32,
                            ds41::HEAD_DIM as i32,
                            s,
                        )
                    },
                    "prefill_win_kv_prepare",
                )?;

                // Fast path on Layer 39 when !is_final: write ONLY window_kv[39] + pending WindowBlocks,
                // skipping dead Layer-39 attention, shared expert, MoE (incl. 54 cold experts!), and norms.
                if is_last && !is_final && layer.compressor.is_none() {
                    let mut so = 0usize;
                    while so < k {
                        let sub_m = (k - so).min(strip_m);
                        check_cuda(
                            unsafe {
                                ffi::ds_hc_pre_rmsnorm_bf16(
                                    h_a.add(so * hc_u * d_u),
                                    pm_a.add(so * hc_u),
                                    layer.attn_norm.as_ptr(),
                                    prefill.h_norm.as_ptr().cast_mut().add(so * d_u),
                                    sub_m as i32,
                                    d,
                                    hc,
                                    ds41::RMS_NORM_EPS,
                                    s,
                                )
                            },
                            "prefill_last_pre_attn_norm",
                        )?;
                        check_cuda(
                            unsafe {
                                layer.wq_a_kv.project(
                                    prefill.h_norm.as_ptr().add(so * d_u),
                                    prefill.qr.as_ptr().cast_mut(),
                                    sub_m as i32,
                                    s,
                                )
                            },
                            "prefill_last_wq_a_kv",
                        )?;
                        check_cuda(
                            unsafe {
                                ffi::ds_kv_norm_rope_scatter_strided_bf16(
                                    prefill.qr.as_ptr().add(ds41::Q_LORA_RANK),
                                    qr_kv_stride,
                                    layer.kv_norm.as_ptr(),
                                    rope_ptr,
                                    in_bank.d_pos_ids.as_ptr().add(so),
                                    prefill.d_zero_slots.as_ptr(),
                                    prefill.prefill_win_kv.as_ptr().cast_mut(),
                                    PREFILL_WIN_RING as i32,
                                    sub_m as i32,
                                    ds41::HEAD_DIM as i32,
                                    ds41::QK_ROPE_HEAD_DIM as i32,
                                    ds41::RMS_NORM_EPS,
                                    s,
                                )
                            },
                            "prefill_last_kv_scatter",
                        )?;
                        if !win_bounce_win_ptr.is_null() {
                            let strip_start = start_pos + so;
                            let strip_end = strip_start + sub_m;
                            for (bounce_slot, &b_idx) in block_ids.iter().enumerate() {
                                let b_end = (b_idx + 1) * PREFIX_WIN_BLOCK;
                                if b_end > strip_start && b_end <= strip_end {
                                    let ring_blk_off = ((b_idx * PREFIX_WIN_BLOCK)
                                        % PREFILL_WIN_RING)
                                        * ds41::HEAD_DIM;
                                    let dst_off = bounce_slot * win_blk_elems + lid * blk_elems;
                                    check_cuda(
                                        unsafe {
                                            ffi::ds_cuda_memcpy_d2h(
                                                win_bounce_win_ptr.add(dst_off).cast(),
                                                prefill
                                                    .prefill_win_kv
                                                    .as_ptr()
                                                    .add(ring_blk_off)
                                                    .cast(),
                                                blk_elems * 2,
                                                s,
                                            )
                                        },
                                        "prefill_last_blk_save_win_kv",
                                    )?;
                                }
                            }
                        }
                        so += sub_m;
                    }
                    check_cuda(
                        unsafe {
                            ffi::ds_prefill_window_kv_commit_bf16(
                                prefill.prefill_win_kv.as_ptr(),
                                win_slot_ptr,
                                start_pos as i32,
                                m,
                                PREFILL_WIN_RING as i32,
                                WINDOW_RING_CAP as i32,
                                ds41::HEAD_DIM as i32,
                                s,
                            )
                        },
                        "prefill_last_win_kv_commit",
                    )?;
                    break;
                }

                // STEP B: Causal <=512-token strips for Attention + Compressor/Indexer + MLA + wo + Shared Expert!
                let (comp_ptr, max_comp, topk) = if let Some(src) = layer.kv_src_idx {
                    let clen = self.scratch.compress_max_lens[src];
                    (
                        unsafe {
                            self.scratch.compress_kv[src]
                                .as_ptr()
                                .add(seq_slot_u * clen * ds41::HEAD_DIM)
                        },
                        clen as i32,
                        (ds41::SLIDING_WINDOW + ds41::INDEX_TOPK) as i32,
                    )
                } else {
                    (std::ptr::null(), 0, ds41::SLIDING_WINDOW as i32)
                };

                let mut aux_d2h_pending = false;
                let mut so = 0usize;
                while so < k {
                    let sub_m = (k - so).min(strip_m);
                    let sm = sub_m as i32;
                    let h_a_s = unsafe { h_a.add(so * hc_u * d_u) };
                    let h_b_s = unsafe { h_b.add(so * hc_u * d_u) };
                    let h_norm_s = unsafe { prefill.h_norm.as_ptr().cast_mut().add(so * d_u) };
                    let sub_out_s = prefill.sub_out.as_ptr().cast_mut();
                    if aux_d2h_pending {
                        self.ev_join_kv.wait_on(&self.stream)?;
                        aux_d2h_pending = false;
                    }
                    let pm_a_s = unsafe { pm_a.add(so * hc_u) };
                    let pm_b_s = unsafe { pm_b.add(so * hc_u) };
                    let post_s = unsafe { prefill.post_mix.as_ptr().cast_mut().add(so * hc_u) };
                    let comb_s =
                        unsafe { prefill.comb_mix.as_ptr().cast_mut().add(so * hc_u * hc_u) };
                    let pos_s = unsafe { in_bank.d_pos_ids.as_ptr().add(so) };
                    let slot_s = unsafe { in_bank.d_seq_slots.as_ptr().add(so) };
                    let topk_s = unsafe {
                        prefill
                            .d_active_topk_idxs
                            .as_ptr()
                            .cast_mut()
                            .add(so * topk_row)
                    };
                    let cand_s = unsafe {
                        prefill
                            .cand_blocks
                            .as_ptr()
                            .cast_mut()
                            .add(so * ds41::CANDIDATE_TOPK_BLOCKS)
                    };

                    // 1. Normalize the attention input for this strip.
                    check_cuda(
                        unsafe {
                            ffi::ds_hc_pre_rmsnorm_bf16(
                                h_a_s,
                                pm_a_s,
                                layer.attn_norm.as_ptr(),
                                h_norm_s,
                                sm,
                                d,
                                hc,
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        },
                        "prefill_hc_pre_attn_norm",
                    )?;

                    // 2. wq_a_kv + KV scatter + Compressor + Indexer K-append directly on main_stream
                    //    (eliminates redundant cross-stream event syncs on SM-saturated 1024-tok strips!).
                    check_cuda(
                        unsafe {
                            layer
                                .wq_a_kv
                                .project(h_norm_s, prefill.qr.as_ptr().cast_mut(), sm, s)
                        },
                        "prefill_wq_a_kv",
                    )?;
                    check_cuda(
                        unsafe {
                            ffi::ds_kv_norm_rope_scatter_strided_bf16(
                                prefill.qr.as_ptr().add(ds41::Q_LORA_RANK),
                                qr_kv_stride,
                                layer.kv_norm.as_ptr(),
                                rope_ptr,
                                pos_s,
                                prefill.d_zero_slots.as_ptr(),
                                prefill.prefill_win_kv.as_ptr().cast_mut(),
                                PREFILL_WIN_RING as i32,
                                sm,
                                ds41::HEAD_DIM as i32,
                                ds41::QK_ROPE_HEAD_DIM as i32,
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        },
                        "prefill_kv_norm_rope_scatter",
                    )?;
                    if let Some(ref idx) = layer.indexer {
                        if let Some(ref comp) = layer.compressor {
                            check_cuda(
                                unsafe {
                                    comp.wkv.project_f32(
                                        h_norm_s,
                                        prefill.comp_kv_f32.as_ptr().cast_mut(),
                                        sm,
                                        s,
                                    )
                                },
                                "prefill_comp_wkv",
                            )?;
                            let (sc_ptr, kv_st_ptr, sc_st_ptr) = if let Some(ref wg) = comp.wgate {
                                check_cuda(
                                    unsafe {
                                        wg.project_f32(
                                            h_norm_s,
                                            prefill.comp_sc_f32.as_ptr().cast_mut(),
                                            sm,
                                            s,
                                        )
                                    },
                                    "prefill_comp_wgate",
                                )?;
                                (
                                    prefill.comp_sc_f32.as_ptr(),
                                    self.scratch.comp_kv_state[comp.kv_src_idx]
                                        .as_ptr()
                                        .cast_mut(),
                                    self.scratch.comp_sc_state[comp.kv_src_idx]
                                        .as_ptr()
                                        .cast_mut(),
                                )
                            } else {
                                (std::ptr::null(), std::ptr::null_mut(), std::ptr::null_mut())
                            };
                            check_cuda(
                                unsafe {
                                    ffi::ds_compressor_pool_norm_bf16(
                                        prefill.comp_kv_f32.as_ptr(),
                                        sc_ptr,
                                        comp.norm.as_ptr(),
                                        kv_st_ptr,
                                        sc_st_ptr,
                                        pos_s,
                                        slot_s,
                                        prefill.comp_latent.as_ptr().cast_mut(),
                                        sm,
                                        ds41::HEAD_DIM as i32,
                                        comp.ratio as i32,
                                        ds41::RMS_NORM_EPS,
                                        s,
                                    )
                                },
                                "prefill_compressor_pool_norm",
                            )?;
                            let wk = idx.wk.as_ref().expect("kv source indexer owns wk");
                            let kn = idx.k_norm.as_ref().expect("kv source indexer owns k_norm");
                            check_cuda(
                                unsafe {
                                    ffi::ds_cublaslt_bf16_gemm_f32(
                                        prefill.comp_latent.as_ptr(),
                                        wk.as_ptr(),
                                        prefill.idx_k_raw_f32.as_ptr().cast_mut(),
                                        sm,
                                        ds41::INDEX_HEAD_DIM as i32,
                                        ds41::HEAD_DIM as i32,
                                        s,
                                    )
                                },
                                "prefill_indexer_wk",
                            )?;
                            check_cuda(
                                unsafe {
                                    ffi::ds_indexer_append_k_and_rope_latent_bf16(
                                        prefill.idx_k_raw_f32.as_ptr(),
                                        kn.as_ptr(),
                                        prefill.comp_latent.as_ptr(),
                                        rope_ptr,
                                        pos_s,
                                        slot_s,
                                        self.scratch.index_key_ptr(comp.kv_src_idx).cast_mut(),
                                        self.scratch.compress_kv[comp.kv_src_idx]
                                            .as_ptr()
                                            .cast_mut(),
                                        self.scratch.compress_max_lens[comp.kv_src_idx] as i32,
                                        sm,
                                        comp.ratio as i32,
                                        ds41::HEAD_DIM as i32,
                                        ds41::INDEX_HEAD_DIM as i32,
                                        ds41::QK_ROPE_HEAD_DIM as i32,
                                        ds41::RMS_NORM_EPS,
                                        s,
                                    )
                                },
                                "prefill_indexer_append_k",
                            )?;
                        }
                        check_cuda(
                            unsafe {
                                ffi::ds_cublaslt_bf16_gemm_f32(
                                    h_norm_s,
                                    idx.weights_proj.as_ptr(),
                                    prefill.idx_w_f32.as_ptr().cast_mut(),
                                    sm,
                                    ds41::INDEX_N_HEADS as i32,
                                    d,
                                    s,
                                )
                            },
                            "prefill_indexer_weights_proj",
                        )?;
                    }

                    // 3. Reuse the normalized BF16 query for both projections.
                    if let Some(ref idx) = layer.indexer {
                        check_cuda(
                            unsafe {
                                layer.wq_b.project_normalized(
                                    prefill.qr.as_ptr(),
                                    qr_kv_stride,
                                    layer.q_norm.as_ptr(),
                                    prefill.qr_norm.as_ptr().cast_mut(),
                                    prefill.q_or_shared.as_ptr().cast_mut(),
                                    sm,
                                    ds41::RMS_NORM_EPS,
                                    None,
                                    s,
                                )
                            },
                            "prefill_q_norm_wq_b_idx_fused",
                        )?;
                        check_cuda(
                            unsafe {
                                idx.wq_b.project(
                                    prefill.qr_norm.as_ptr(),
                                    prefill.idx_q_bf16.as_ptr().cast_mut(),
                                    sm,
                                    s,
                                )
                            },
                            "prefill_indexer_wq_b_prequant",
                        )?;
                        check_cuda(
                            unsafe {
                                ffi::ds_rope_bf16(
                                    prefill.idx_q_bf16.as_ptr().cast_mut(),
                                    rope_ptr,
                                    pos_s,
                                    sm,
                                    ds41::INDEX_N_HEADS as i32,
                                    ds41::INDEX_HEAD_DIM as i32,
                                    ds41::QK_ROPE_HEAD_DIM as i32,
                                    0,
                                    s,
                                )
                            },
                            "prefill_indexer_rope_q",
                        )?;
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
                        let max_pos_in_strip = start_pos + so + sub_m.saturating_sub(1);
                        let (score_stride, cand_block_stride, idx_batch) =
                            prefill_indexer_compact_plan(
                                max_pos_in_strip,
                                sub_m,
                                idx.ratio,
                                self.scratch.compress_max_lens[idx.kv_src_idx],
                                cand_mode,
                                self.scratch.idx_score_scratch.len(),
                                self.scratch.cand_block_scores.len(),
                            );
                        let mut off = 0usize;
                        while off < sub_m {
                            let sub = (sub_m - off).min(idx_batch);
                            check_cuda(
                                unsafe {
                                    ffi::ds_indexer_score_topk_candidates_ring_strided_bf16(
                                        prefill.idx_q_bf16.as_ptr().add(off * idx_q_row),
                                        prefill.idx_w_f32.as_ptr().add(off * ds41::INDEX_N_HEADS),
                                        self.scratch.index_key_ptr(idx.kv_src_idx),
                                        pos_s.add(off),
                                        slot_s.add(off),
                                        self.scratch.idx_score_scratch.as_ptr().cast_mut(),
                                        self.scratch.cand_block_scores.as_ptr().cast_mut(),
                                        cand_s.add(off * ds41::CANDIDATE_TOPK_BLOCKS),
                                        topk_s.add(off * topk_row),
                                        sub as i32,
                                        ds41::SLIDING_WINDOW as i32,
                                        PREFILL_WIN_RING as i32,
                                        ds41::INDEX_TOPK as i32,
                                        idx.ratio as i32,
                                        self.scratch.compress_max_lens[idx.kv_src_idx] as i32,
                                        score_stride as i32,
                                        max_cand_blocks as i32,
                                        cand_block_stride as i32,
                                        ds41::CANDIDATE_TOPK_BLOCKS as i32,
                                        ds41::CANDIDATE_BLOCK_SIZE as i32,
                                        cand_mode,
                                        ds41::INDEX_N_HEADS as i32,
                                        ds41::INDEX_HEAD_DIM as i32,
                                        s,
                                    )
                                },
                                "prefill_indexer_score_topk_strip",
                            )?;
                            off += sub;
                        }
                    } else {
                        check_cuda(
                            unsafe {
                                layer.wq_b.project_normalized(
                                    prefill.qr.as_ptr(),
                                    qr_kv_stride,
                                    layer.q_norm.as_ptr(),
                                    prefill.qr_norm.as_ptr().cast_mut(),
                                    prefill.q_or_shared.as_ptr().cast_mut(),
                                    sm,
                                    ds41::RMS_NORM_EPS,
                                    None,
                                    s,
                                )
                            },
                            "prefill_q_norm_wq_b",
                        )?;
                        if layer.compress_ratio == 0 {
                            check_cuda(
                                unsafe {
                                    ffi::ds_build_window_topk_idxs_ring(
                                        pos_s,
                                        topk_s,
                                        sm,
                                        ds41::SLIDING_WINDOW as i32,
                                        PREFILL_WIN_RING as i32,
                                        s,
                                    )
                                },
                                "prefill_build_window_topk_idxs",
                            )?;
                        }
                    }

                    // 4. Tensor Core Sparse MLA + grouped_wo_a + wo_b + hc_attn_mixes on main_stream
                    //    (eliminates cross-stream sync overhead & L2 contention on 1024-tok strips!)
                    check_cuda(
                        unsafe {
                            ffi::ds_sparse_mla_attn_rope_dual_bf16(
                                prefill.q_or_shared.as_ptr(),
                                prefill.prefill_win_kv.as_ptr(),
                                comp_ptr,
                                prefill.d_zero_slots.as_ptr(),
                                layer.attn_sink.as_ptr(),
                                topk_s,
                                rope_ptr,
                                pos_s,
                                prefill.attn_out.as_ptr().cast_mut(),
                                sm,
                                ds41::NUM_ATTENTION_HEADS as i32,
                                ds41::HEAD_DIM as i32,
                                ds41::QK_ROPE_HEAD_DIM as i32,
                                PREFILL_WIN_RING as i32,
                                max_comp,
                                topk,
                                (ds41::HEAD_DIM as f32).sqrt().recip(),
                                s,
                            )
                        },
                        "prefill_sparse_mla_attn_bf16",
                    )?;
                    check_cuda(
                        unsafe {
                            layer.wo_a.project_grouped(
                                prefill.attn_out.as_ptr(),
                                prefill.o_lora.as_ptr().cast_mut(),
                                sm,
                                s,
                            )
                        },
                        "prefill_grouped_wo_a",
                    )?;
                    check_cuda(
                        unsafe {
                            layer
                                .wo_b
                                .project(prefill.o_lora.as_ptr(), sub_out_s, sm, s)
                        },
                        "prefill_wo_b",
                    )?;
                    check_cuda(
                        unsafe {
                            ffi::ds_hc_mixes_sinkhorn_bf16(
                                h_a_s,
                                layer.hc_attn_fn.as_ptr(),
                                layer.hc_attn_scale.as_ptr(),
                                layer.hc_attn_base.as_ptr(),
                                pm_b_s,
                                post_s,
                                comb_s,
                                sm,
                                d,
                                hc,
                                ds41::HC_SINKHORN_ITERS as i32,
                                ds41::RMS_NORM_EPS,
                                ds41::HC_EPS,
                                s,
                            )
                        },
                        "prefill_hc_attn_mixes",
                    )?;

                    // 5. Fuse the attention residual update with the FFN norm.
                    check_cuda(
                        unsafe {
                            ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                                sub_out_s,
                                std::ptr::null_mut(),
                                h_a_s,
                                post_s,
                                comb_s,
                                h_b_s,
                                pm_b_s,
                                layer.ffn_norm.as_ptr(),
                                h_norm_s,
                                sm,
                                0,
                                0,
                                0,
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        },
                        "prefill_hc_post_attn_pre_ffn_norm",
                    )?;

                    // 6. Run the shared expert from the normalized BF16 input.
                    check_cuda(
                        unsafe {
                            layer.shared_w13.project(
                                h_norm_s,
                                prefill.ffn_gate.as_ptr().cast_mut(),
                                sm,
                                s,
                            )
                        },
                        "prefill_shared_w13",
                    )?;
                    check_cuda(
                        unsafe {
                            ffi::ds_swiglu_stacked_bf16(
                                prefill.ffn_gate.as_ptr(),
                                prefill.ffn_act.as_ptr().cast_mut(),
                                sm,
                                ds41::MOE_INTERMEDIATE_SIZE as i32,
                                ds41::SWIGLU_LIMIT,
                                s,
                            )
                        },
                        "prefill_shared_swiglu",
                    )?;
                    check_cuda(
                        unsafe {
                            layer
                                .shared_w2
                                .project(prefill.ffn_act.as_ptr(), sub_out_s, sm, s)
                        },
                        "prefill_shared_w2",
                    )?;
                    // Convert shared-expert strip BF16 -> full-chunk sub_out_f32 directly on s (race-free,
                    // saves 75 MiB sub_out HBM + eliminates 160 MiB memset/layer!).
                    check_cuda(
                        unsafe {
                            ffi::ds_bf16_to_f32(
                                sub_out_s,
                                prefill.sub_out_f32.as_ptr().cast_mut().add(so * d_u),
                                sm * d,
                                s,
                            )
                        },
                        "prefill_shared_to_f32",
                    )?;
                    // Capture any 128-token WindowBlocks completed during this strip from rolling 1536-slot ring
                    // asynchronously on aux_stream so main_stream never drains compute for D2H copies!
                    if !win_bounce_win_ptr.is_null() {
                        let strip_start = start_pos + so;
                        let strip_end = strip_start + sub_m;
                        let mut launched_any = false;
                        for (bounce_slot, &b_idx) in block_ids.iter().enumerate() {
                            let b_end = (b_idx + 1) * PREFIX_WIN_BLOCK;
                            if b_end > strip_start && b_end <= strip_end {
                                if !launched_any {
                                    self.ev_fork_attn.record(&self.stream)?;
                                    self.ev_fork_attn.wait_on(&self.aux_stream)?;
                                    launched_any = true;
                                }
                                let ring_blk_off = ((b_idx * PREFIX_WIN_BLOCK) % PREFILL_WIN_RING)
                                    * ds41::HEAD_DIM;
                                let dst_off = bounce_slot * win_blk_elems + lid * blk_elems;
                                check_cuda(
                                    unsafe {
                                        ffi::ds_cuda_memcpy_d2h(
                                            win_bounce_win_ptr.add(dst_off).cast(),
                                            prefill
                                                .prefill_win_kv
                                                .as_ptr()
                                                .add(ring_blk_off)
                                                .cast(),
                                            blk_elems * 2,
                                            aux,
                                        )
                                    },
                                    "prefill_blk_save_win_kv_strip",
                                )?;
                            }
                        }
                        if launched_any {
                            self.ev_join_kv.record(&self.aux_stream)?;
                            aux_d2h_pending = true;
                        }
                    }
                    check_cuda(
                        unsafe {
                            ffi::ds_hc_mixes_sinkhorn_bf16(
                                h_b_s,
                                layer.hc_ffn_fn.as_ptr(),
                                layer.hc_ffn_scale.as_ptr(),
                                layer.hc_ffn_base.as_ptr(),
                                pm_a_s,
                                post_s,
                                comb_s,
                                sm,
                                d,
                                hc,
                                ds41::HC_SINKHORN_ITERS as i32,
                                ds41::RMS_NORM_EPS,
                                ds41::HC_EPS,
                                s,
                            )
                        },
                        "prefill_hc_ffn_mixes",
                    )?;

                    so += sub_m;
                }

                // Overlap trailing 256-token window_kv commit on aux_stream behind full-chunk MoE!
                self.ev_fork_attn.record(&self.stream)?;
                self.ev_fork_attn.wait_on(&self.aux_stream)?;
                check_cuda(
                    unsafe {
                        ffi::ds_prefill_window_kv_commit_bf16(
                            prefill.prefill_win_kv.as_ptr(),
                            win_slot_ptr,
                            start_pos as i32,
                            m,
                            PREFILL_WIN_RING as i32,
                            WINDOW_RING_CAP as i32,
                            ds41::HEAD_DIM as i32,
                            aux,
                        )
                    },
                    "prefill_win_kv_commit_aux",
                )?;
                self.ev_join_kv.record(&self.aux_stream)?;

                // STEP C: FULL k-TOKEN ROUTED MXFP4 MoE (up to k=8192!)
                // Router gate GEMM + TopK run in <=strip_m strips reusing strip-sized gate_logits!
                let mut g_so = 0usize;
                while g_so < k {
                    let sub_m = (k - g_so).min(strip_m);
                    check_cuda(
                        unsafe {
                            ffi::ds_cublaslt_bf16_gemm_f32(
                                prefill.h_norm.as_ptr().add(g_so * d_u),
                                layer.gate_weight.as_ptr(),
                                prefill.gate_logits.as_ptr().cast_mut(),
                                sub_m as i32,
                                ds41::N_ROUTED_EXPERTS as i32,
                                d,
                                s,
                            )
                        },
                        "prefill_moe_gate_proj",
                    )?;
                    check_cuda(
                        unsafe {
                            ffi::ds_moe_gate_topk(
                                prefill.gate_logits.as_ptr(),
                                layer.gate_bias.as_ptr(),
                                prefill
                                    .moe_weights
                                    .as_ptr()
                                    .cast_mut()
                                    .add(g_so * ds41::NUM_EXPERTS_PER_TOK),
                                prefill
                                    .moe_indices
                                    .as_ptr()
                                    .cast_mut()
                                    .add(g_so * ds41::NUM_EXPERTS_PER_TOK),
                                sub_m as i32,
                                ds41::N_ROUTED_EXPERTS as i32,
                                ds41::NUM_EXPERTS_PER_TOK as i32,
                                ds41::ROUTED_SCALING_FACTOR,
                                s,
                            )
                        },
                        "prefill_moe_gate_topk",
                    )?;
                    g_so += sub_m;
                }

                // Stage 1: Prepare a_f16 (aliased into dead h_hc), split HBM/Cold tiles, record ev_routes_ready,
                // and launch ALL HBM-resident experts accumulating directly onto shared-expert sub_out_f32!
                check_cuda(
                    unsafe {
                        ffi::ds_moe_prefill_mxfp4_prepare_and_hbm(
                            prefill.h_norm.as_ptr(),
                            layer.expert_ptr_table.as_ptr(),
                            layer.expert_hbm_mask.as_ptr(),
                            prefill.moe_indices.as_ptr(),
                            prefill.moe_weights.as_ptr(),
                            prefill.moe_a_f16_ptr(),
                            prefill.moe_act_f16_ptr(),
                            prefill.sub_out_f32.as_ptr().cast_mut(),
                            prefill.moe_group_ws.as_ptr().cast_mut(),
                            prefill.d_cold_meta_uva.as_ptr().cast_mut(),
                            prefill.ev_routes_ready.raw(),
                            0, // sub_out_f32 already holds shared_w2 output in FP32!
                            m,
                            ds41::NUM_EXPERTS_PER_TOK as i32,
                            layer.n_routed_experts as i32,
                            d,
                            ds41::MOE_INTERMEDIATE_SIZE as i32,
                            ds41::SWIGLU_LIMIT,
                            s,
                        )
                    },
                    "prefill_moe_prepare_and_hbm",
                )?;
                // Flush pushbuffer immediately so GPU executes HBM MoE while CPU wakes on ev_routes_ready!
                let _ = self.stream.is_idle();
                _flight.set_subop(FlightSubop::RoutesSync);
                prefill.ev_routes_ready.sync()?;

                // Stage 2: Overlap Copy-Engine H2D DMA of active cold pinned DDR4 experts into the
                // multi-bank HBM ring (`2..=12` banks x `4` experts) behind HBM MoE & prior cold batches!
                _flight.set_subop(FlightSubop::ColdStage);
                let cold_meta = prefill.d_cold_meta_uva.as_slice();
                let n_uva = (cold_meta[0].max(0) as usize).min(ds41::N_ROUTED_EXPERTS);
                if n_uva > 0 {
                    if let (Some(stage_slab), Some(uva_slab)) = (
                        prefill.cold_stage_slab.as_ref(),
                        layer.uva_expert_slab.as_ref(),
                    ) {
                        let num_banks = prefill.cold_stage_banks;
                        let per_bank = prefill.cold_stage_per_bank.min(PREFILL_STAGE_MAX_PER_BANK);
                        let mut u_idx = 0usize;
                        while u_idx < n_uva {
                            let b_end = (u_idx + per_bank).min(n_uva);
                            let b_len = b_end - u_idx;
                            let mut se = [-1i32; 16];
                            let mut uva_slots = [-1i16; 16];
                            let mut all_backed = true;
                            for j in 0..b_len {
                                let e_cold = cold_meta[1 + u_idx + j];
                                se[j] = e_cold;
                                if e_cold >= 0
                                    && (e_cold as usize) < layer.uva_backing_slot.len()
                                    && layer.uva_backing_slot[e_cold as usize] >= 0
                                {
                                    uva_slots[j] = layer.uva_backing_slot[e_cold as usize];
                                } else {
                                    all_backed = false;
                                }
                            }
                            let t_start = cold_meta[1 + ds41::N_ROUTED_EXPERTS + u_idx];
                            let t_end = cold_meta[1 + 2 * ds41::N_ROUTED_EXPERTS + (b_end - 1)];

                            if all_backed && per_bank > 0 && num_banks >= 2 {
                                let cursor =
                                    prefill.stage_bank_cursor.fetch_add(1, Ordering::Relaxed);
                                let bank = cursor % num_banks;
                                if prefill.stage_bank_used[bank].load(Ordering::Relaxed) {
                                    prefill.ev_stage_comp_done[bank].wait_on(&self.swap_stream)?;
                                }
                                let bank_base = unsafe {
                                    stage_slab.as_ptr().add(bank * per_bank * EXP_STRIDE)
                                };
                                for j in 0..b_len {
                                    let dst_p = unsafe { bank_base.cast_mut().add(j * EXP_STRIDE) };
                                    let src_p = unsafe {
                                        uva_slab.as_ptr().add((uva_slots[j] as usize) * EXP_STRIDE)
                                    };
                                    check_cuda(
                                        unsafe {
                                            ffi::ds_cuda_memcpy_h2d(
                                                dst_p.cast(),
                                                src_p.cast(),
                                                EXP_STRIDE,
                                                swap_s,
                                            )
                                        },
                                        "prefill_cold_stage_h2d",
                                    )?;
                                }
                                prefill.ev_stage_dma_done[bank].record(&self.swap_stream)?;
                                prefill.ev_stage_dma_done[bank].wait_on(&self.stream)?;
                                check_cuda(
                                    unsafe {
                                        ffi::ds_moe_prefill_mxfp4_cold_range(
                                            prefill.moe_a_f16_ptr(),
                                            layer.expert_ptr_table.as_ptr(),
                                            bank_base,
                                            se.as_ptr(),
                                            b_len as i32,
                                            prefill.moe_weights.as_ptr(),
                                            prefill.moe_act_f16_ptr(),
                                            prefill.sub_out_f32.as_ptr().cast_mut(),
                                            prefill.moe_group_ws.as_ptr(),
                                            t_start,
                                            t_end,
                                            m,
                                            ds41::NUM_EXPERTS_PER_TOK as i32,
                                            d,
                                            ds41::MOE_INTERMEDIATE_SIZE as i32,
                                            ds41::SWIGLU_LIMIT,
                                            s,
                                        )
                                    },
                                    "prefill_moe_cold_staged",
                                )?;
                                prefill.ev_stage_comp_done[bank].record(&self.stream)?;
                                prefill.stage_bank_used[bank].store(true, Ordering::Relaxed);
                            } else {
                                check_cuda(
                                    unsafe {
                                        ffi::ds_moe_prefill_mxfp4_cold_range(
                                            prefill.moe_a_f16_ptr(),
                                            layer.expert_ptr_table.as_ptr(),
                                            std::ptr::null(),
                                            std::ptr::null(),
                                            0,
                                            prefill.moe_weights.as_ptr(),
                                            prefill.moe_act_f16_ptr(),
                                            prefill.sub_out_f32.as_ptr().cast_mut(),
                                            prefill.moe_group_ws.as_ptr(),
                                            t_start,
                                            t_end,
                                            m,
                                            ds41::NUM_EXPERTS_PER_TOK as i32,
                                            d,
                                            ds41::MOE_INTERMEDIATE_SIZE as i32,
                                            ds41::SWIGLU_LIMIT,
                                            s,
                                        )
                                    },
                                    "prefill_moe_cold_direct_batch",
                                )?;
                            }
                            u_idx = b_end;
                        }
                    } else {
                        let t_start = cold_meta[1 + ds41::N_ROUTED_EXPERTS];
                        let t_end = cold_meta[1 + 2 * ds41::N_ROUTED_EXPERTS + (n_uva - 1)];
                        check_cuda(
                            unsafe {
                                ffi::ds_moe_prefill_mxfp4_cold_range(
                                    prefill.moe_a_f16_ptr(),
                                    layer.expert_ptr_table.as_ptr(),
                                    std::ptr::null(),
                                    std::ptr::null(),
                                    0,
                                    prefill.moe_weights.as_ptr(),
                                    prefill.moe_act_f16_ptr(),
                                    prefill.sub_out_f32.as_ptr().cast_mut(),
                                    prefill.moe_group_ws.as_ptr(),
                                    t_start,
                                    t_end,
                                    m,
                                    ds41::NUM_EXPERTS_PER_TOK as i32,
                                    d,
                                    ds41::MOE_INTERMEDIATE_SIZE as i32,
                                    ds41::SWIGLU_LIMIT,
                                    s,
                                )
                            },
                            "prefill_moe_cold_direct",
                        )?;
                    }
                }

                // Ensure aux_stream win_kv_commit + WindowBlock D2H finished before next layer reuses prefill_win_kv!
                self.ev_join_kv.wait_on(&self.stream)?;

                // STEP D: Post-MoE HC (sub_out_f32 already holds shared_w2 + routed MoE in FP32, so sub_out=NULL;
                // on last layer when is_final, computes fused final_norm for ONLY the final token k-1!).
                if is_last {
                    if is_final {
                        let last = k - 1;
                        check_cuda(
                            unsafe {
                                ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                                    std::ptr::null(),
                                    prefill.sub_out_f32.as_ptr().cast_mut().add(last * d_u),
                                    h_b.add(last * hc_u * d_u),
                                    prefill.post_mix.as_ptr().add(last * hc_u),
                                    prefill.comb_mix.as_ptr().add(last * hc_u * hc_u),
                                    h_a.add(last * hc_u * d_u),
                                    pm_a.add(last * hc_u),
                                    self.final_norm.as_ptr(),
                                    prefill.h_norm.as_ptr().cast_mut(),
                                    1,
                                    1,
                                    0,
                                    0,
                                    ds41::RMS_NORM_EPS,
                                    s,
                                )
                            },
                            "prefill_hc_post_ffn_final_norm_last",
                        )?;
                    }
                } else {
                    check_cuda(
                        unsafe {
                            ffi::ds_hc_post_add_f32_bf16(
                                std::ptr::null(),
                                prefill.sub_out_f32.as_ptr().cast_mut(),
                                h_b,
                                prefill.post_mix.as_ptr(),
                                prefill.comb_mix.as_ptr(),
                                h_a,
                                m,
                                d,
                                hc,
                                s,
                            )
                        },
                        "prefill_hc_post_ffn_add_f32",
                    )?;
                }
            }
            Ok(())
        })?;

        // 3. Final-token-only LM head (skipped completely on intermediate chunks!)
        if is_final && let Some(ref head) = self.head_weight {
            check_cuda(
                unsafe {
                    ffi::ds_cublaslt_bf16_gemm_f32(
                        prefill.h_norm.as_ptr(),
                        head.as_ptr(),
                        self.scratch.logits.as_ptr().cast_mut(),
                        1,
                        ds41::VOCAB_SIZE as i32,
                        d,
                        s,
                    )
                },
                "prefill_lm_head_last_tok",
            )?;
            check_cuda(
                unsafe {
                    ffi::ds_argmax_f32(
                        self.scratch.logits.as_ptr(),
                        self.scratch.out_ids.as_ptr().cast_mut(),
                        1,
                        ds41::VOCAB_SIZE as i32,
                        s,
                    )
                },
                "prefill_argmax_last_tok",
            )?;
        }

        // 4. Tail-only DSpark KV seeding (<=512 trailing tokens from dspark_main_hidden,
        //    running in power-of-2 strips <= strip_m so cuBLASLt uses pre-warmed algos!).
        if need_dspark_seed && let Some(ref dsp) = self.dspark {
            let mut so = 0usize;
            while so < dspark_tail_m {
                let sub_m = (dspark_tail_m - so).min(strip_m);
                check_cuda(
                    unsafe {
                        dsp.main_proj.project(
                            prefill.dspark_main_hidden_ptr().add(so * 3 * d_u),
                            prefill.sub_out.as_ptr().cast_mut().add(so * d_u),
                            sub_m as i32,
                            s,
                        )
                    },
                    "prefill_dspark_main_proj",
                )?;
                check_cuda(
                    unsafe {
                        ffi::ds_rmsnorm_bf16(
                            prefill.sub_out.as_ptr().add(so * d_u),
                            dsp.main_norm.as_ptr(),
                            prefill.h_norm.as_ptr().cast_mut().add(so * d_u),
                            sub_m as i32,
                            d,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    },
                    "prefill_dspark_main_norm",
                )?;
                so += sub_m;
            }
            for (m_lid, dlayer) in dsp.layers.iter().enumerate() {
                let mtp_slot_off = seq_slot_u * win_ring_elems;
                let mtp_slot_ptr =
                    unsafe { dlayer.window_kv.as_ptr().cast_mut().add(mtp_slot_off) };
                check_cuda(
                    unsafe {
                        ffi::ds_prefill_window_kv_prepare_bf16(
                            mtp_slot_ptr,
                            prefill.prefill_win_kv.as_ptr().cast_mut(),
                            (start_pos + dspark_tail_off) as i32,
                            ds41::SLIDING_WINDOW as i32,
                            WINDOW_RING_CAP as i32,
                            PREFILL_WIN_RING as i32,
                            ds41::HEAD_DIM as i32,
                            s,
                        )
                    },
                    "prefill_dspark_win_prepare",
                )?;
                let mut so = 0usize;
                while so < dspark_tail_m {
                    let sub_m = (dspark_tail_m - so).min(strip_m);
                    check_cuda(
                        unsafe {
                            dlayer.wkv.project(
                                prefill.h_norm.as_ptr().add(so * d_u),
                                prefill.comp_latent.as_ptr().cast_mut(),
                                sub_m as i32,
                                s,
                            )
                        },
                        "prefill_dspark_seed_wkv",
                    )?;
                    check_cuda(
                        unsafe {
                            ffi::ds_kv_norm_rope_scatter_strided_bf16(
                                prefill.comp_latent.as_ptr(),
                                ds41::HEAD_DIM as i32,
                                dlayer.kv_norm.as_ptr(),
                                self.rope_cos_sin_sw.as_ptr(),
                                in_bank.d_pos_ids.as_ptr().add(dspark_tail_off + so),
                                prefill.d_zero_slots.as_ptr(),
                                prefill.prefill_win_kv.as_ptr().cast_mut(),
                                PREFILL_WIN_RING as i32,
                                sub_m as i32,
                                ds41::HEAD_DIM as i32,
                                ds41::QK_ROPE_HEAD_DIM as i32,
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        },
                        "prefill_dspark_kv_scatter",
                    )?;
                    so += sub_m;
                }
                check_cuda(
                    unsafe {
                        ffi::ds_prefill_window_kv_commit_bf16(
                            prefill.prefill_win_kv.as_ptr(),
                            mtp_slot_ptr,
                            (start_pos + dspark_tail_off) as i32,
                            dspark_tail_m as i32,
                            PREFILL_WIN_RING as i32,
                            WINDOW_RING_CAP as i32,
                            ds41::HEAD_DIM as i32,
                            s,
                        )
                    },
                    "prefill_dspark_win_commit",
                )?;
                if !win_bounce_mtp_ptr.is_null() {
                    for (bounce_slot, &b_idx) in block_ids.iter().enumerate() {
                        if let Some(ms) = block_mtp_slots[bounce_slot] {
                            let ring_blk_off =
                                ((b_idx * PREFIX_WIN_BLOCK) % PREFILL_WIN_RING) * ds41::HEAD_DIM;
                            let dst_off = ms * mtp_blk_elems + m_lid * blk_elems;
                            check_cuda(
                                unsafe {
                                    ffi::ds_cuda_memcpy_d2h(
                                        win_bounce_mtp_ptr.add(dst_off).cast(),
                                        prefill.prefill_win_kv.as_ptr().add(ring_blk_off).cast(),
                                        blk_elems * 2,
                                        s,
                                    )
                                },
                                "prefill_blk_save_mtp_win_kv",
                            )?;
                        }
                    }
                }
            }
        }

        // Record completion events on main_stream (all aux_stream WindowBlock D2H copies already
        // joined via ev_join_kv, and DSpark MTP D2H copies ran on main_stream).
        in_bank.done_ev.record(&self.stream)?;
        if let (Some(bi), Some(pool)) = (wb_bank_idx, self.win_bounce.as_mut()) {
            let bank = &mut pool.banks[bi];
            bank.ready_ev.record(&self.stream)?;
            bank.dma_in_flight = true;
            for (bounce_slot, &block_idx) in block_ids.iter().enumerate() {
                bank.pending.push(PendingWinBlock {
                    seq_slot: seq_slot_u,
                    block_idx,
                    bounce_slot,
                    mtp_bounce_slot: block_mtp_slots[bounce_slot],
                });
            }
        }
        if let Some(ref mut ps) = self.prefill_scratch {
            ps.input_banks[in_bank_idx].in_flight = true;
            if let Some((nb_idx, _, _, nt, n_hash)) = next_prefetch_plan
                && next_prefetched_ok.load(std::sync::atomic::Ordering::Acquire) {
                    ps.input_banks[nb_idx].in_flight = false;
                    ps.prefetched_engram = Some(PrefetchedEngram {
                        bank_idx: nb_idx,
                        seq_slot,
                        start_pos: start_pos + k,
                        len: nt.len(),
                        init_hist: cur_h,
                        tokens_hash: n_hash,
                    });
                }
        }

        let mut pred_tok = 0u32;
        if is_final {
            _flight.set_layer(None);
            _flight.set_subop(FlightSubop::StreamSync);
            self.stream.sync()?;
            if let Some(ref mut ps) = self.prefill_scratch {
                ps.input_banks[in_bank_idx].in_flight = false;
            }
            _flight.set_subop(FlightSubop::WinBounceDrain);
            self.flush_pending_win_blocks()?;
            self.prefill_async_in_flight = false;
            if self.head_weight.is_some() {
                if temperature <= 1e-4 {
                    pred_tok = self.scratch.out_ids.as_slice()[0];
                    self.validate_output_tokens("forward_real_prefill_large", &[pred_tok])?;
                } else {
                    let mut sampled = [0u32; 1];
                    self.sample_logits_on_gpu(
                        1,
                        &[temperature],
                        &[top_p],
                        std::slice::from_mut(rng_state),
                        &mut sampled,
                    )?;
                    pred_tok = sampled[0];
                    self.validate_output_tokens("forward_real_prefill_large_sample", &[pred_tok])?;
                }
            }
        } else {
            // Non-blocking intermediate chunk: flush pushbuffer doorbell so GPU finishes Layer 38/39
            // while host advances to drain older bounce bank & prepare the next chunk!
            self.prefill_async_in_flight = true;
            let _ = self.stream.is_idle();
        }

        self.step_arena.reset();
        Ok((pred_tok, cur_h))
    }

    fn prepare_dfly2_context(&self, slot: usize, predecessor: usize) -> Result<()> {
        let pipeline = self
            .gguf_pipeline
            .as_ref()
            .context("DFly2 requires the native GGUF pipeline")?;
        let capture = self.dfly2_capture.as_ref().context("DFly2 target capture missing")?;
        let draft = self.dfly2.as_ref().context("DFly2 weights missing")?;
        for (index, lid) in dfly2::LAYERS.into_iter().enumerate() {
            let layer = &self.layers[lid];
            let stage = &pipeline.gpus[ds_config::hw::layer_gpu_index(lid)].scratch;
            let source = layer.kv_src_idx.context("DFly2 target layer has no compressed KV source")?;
            let layer_slot = Self::local_window_layer(true, lid) * stage.max_batch + slot;
            let local = stage.window_kv.as_ptr().wrapping_add(
                layer_slot * stage.window_ring_cap * ds41::HEAD_DIM,
            );
            let compressed = self.scratch.compress_kv[source].as_ptr().wrapping_add(
                slot * self.scratch.compress_max_lens[source] * ds41::HEAD_DIM,
            );
            draft.prepare_context(
                index, capture.indices(index, slot, predecessor), local, compressed,
                stage.window_ring_cap, &self.device,
            )?;
        }
        Ok(())
    }

    fn dfly2_propose(
        &mut self,
        slot: usize,
        pos: usize,
        anchor: u32,
        temperature: f32,
        top_p: f32,
        rng_state: &mut u64,
    ) -> Result<[u32; dfly2::PROPOSALS]> {
        let predecessor = pos - 1;
        let result = (|| -> Result<_> {
            self.prepare_dfly2_context(slot, predecessor)?;
            let pipeline = self.gguf_pipeline.as_ref().context("DFly2 pipeline missing")?;
            let capture = self.dfly2_capture.as_ref().context("DFly2 target capture missing")?;
            let draft = self.dfly2.as_mut().context("DFly2 weights missing")?;
            let (temperature, random) = if temperature > 1e-4 {
                (temperature, std::array::from_fn(|_| next_uniform_f32(rng_state)))
            } else {
                (0.0, [0.0; dfly2::PROPOSALS])
            };
            draft.draft(
                &self.device, &pipeline.embed, &pipeline.head, capture.hidden(slot, predecessor),
                self.rope_cos_sin.as_ptr(), (anchor, pos), temperature, top_p, random, None,
            )
        })();
        if result.is_err()
            && let Some(draft) = &self.dfly2
        {
            draft.drain(&self.device);
        }
        self.device.set_device(0)?;
        let proposals = result?;
        self.validate_output_tokens("DFly2 proposals", &proposals)?;
        Ok(proposals)
    }

    /// Exact distribution-preserving single-stream speculative decode step:
    /// - `temperature <= 1e-4`: greedy drafting + exact argmax verification (bit-identical).
    /// - `temperature > 1e-4`: probabilistic drafting (`J-M-Recipes` Card BR4) + on-GPU exact
    ///   FP64-guarded speculative rejection sampling (`vLLM #60945`/`#61161` guards).
    /// Returns `(emitted_tokens (1..=6), updated_engram_hist, n_accepted_drafts, [draft_us, verify_us, 0])`.
    #[expect(clippy::too_many_arguments)]
    pub fn forward_real_dspark_decode_b1(
        &mut self,
        seq_slot: i32,
        pos: usize,
        tok_cur: u32,
        init_hist: [i64; 3],
        max_emit: usize,
        ignore_eos: bool,
        temperature: f32,
        top_p: f32,
        rng_state: &mut u64,
    ) -> Result<(Vec<u32>, [i64; 3], usize, [u64; 3])> {
        self.forward_dspark_with_prompt_proposal(
            seq_slot, pos, tok_cur, init_hist, max_emit, ignore_eos, temperature,
            top_p, rng_state, None,
        )
    }

    #[expect(clippy::too_many_arguments)]
    pub(crate) fn forward_dspark_with_prompt_proposal(
        &mut self,
        seq_slot: i32,
        pos: usize,
        tok_cur: u32,
        init_hist: [i64; 3],
        max_emit: usize,
        ignore_eos: bool,
        temperature: f32,
        top_p: f32,
        rng_state: &mut u64,
        prompt_draft: Option<[u32; 5]>,
    ) -> Result<(Vec<u32>, [i64; 3], usize, [u64; 3])> {
        ensure!(pos > 0 && pos + 6 < self.scratch.max_seq_len);
        self.flush_async_prefill()?;
        let _flight = FlightGuard::enter(self.metrics.as_ref(), FlightPhase::DecodeDspark, 6);
        _flight.set_subop(FlightSubop::DsparkDraft);
        let t0 = Instant::now();
        let stochastic = temperature > 1e-4;
        let dfly2 = self.has_dfly2();
        let verify_rows = if stochastic || dfly2 {
            6
        } else {
            1 + self
                .dspark
                .as_ref()
                .context("DSpark weights missing")?
                .greedy_proposals
        };
        // The leading verification token and its history are already known
        // while the GPU drafts the proposal block. Fill the existing Engram
        // row cache, then drain this job before submitting the full batch.
        if let Some(pipeline) = self
            .gguf_pipeline
            .as_ref()
            .filter(|p| p.prefetch_draft_engram && prompt_draft.is_none())
        {
            self.engram_epoch = self.engram_epoch.wrapping_add(1).max(1);
            pipeline
                .engram
                .submit(self.engram_epoch, &[tok_cur], &[init_hist], None)?;
        }
        let draft = if let Some(tokens) = prompt_draft {
            ensure!(!dfly2 && !stochastic, "prompt proposals require greedy DSpark");
            Ok(tokens)
        } else if dfly2 {
            self.dfly2_propose(seq_slot as usize, pos, tok_cur, temperature, top_p, rng_state)
        } else if stochastic {
            self.dspark_draft_5_prob(
                seq_slot,
                (pos - 1) as i32,
                tok_cur,
                temperature,
                top_p,
                rng_state,
            )
        } else {
            self.dspark_draft_5(seq_slot, (pos - 1) as i32, tok_cur)
        };
        if let Some(pipeline) = self
            .gguf_pipeline
            .as_ref()
            .filter(|p| p.prefetch_draft_engram && prompt_draft.is_none())
        {
            pipeline.engram.finish()?;
        }
        let draft = draft?;
        _flight.set_subop(FlightSubop::DsparkVerify);
        let draft_us = t0.elapsed().as_micros() as u64;
        let t1 = Instant::now();
        let verify_tids = [tok_cur, draft[0], draft[1], draft[2], draft[3], draft[4]];
        let verify_pos = [
            pos as i32,
            (pos + 1) as i32,
            (pos + 2) as i32,
            (pos + 3) as i32,
            (pos + 4) as i32,
            (pos + 5) as i32,
        ];
        let verify_slots = [seq_slot; 6];
        let pad_cid = self
            .engram_hasher
            .as_ref()
            .map_or(2, |h| h.pad_compressed_id());
        let mut hists = [[0i64; 3]; 6];
        let mut after_hists = [[0i64; 3]; 6];
        let mut cur_h = init_hist;
        for i in 0..6 {
            hists[i] = cur_h;
            let cid = self
                .engram_hasher
                .as_deref()
                .map_or(pad_cid, |h| h.compress_id(verify_tids[i]));
            cur_h = [cur_h[1], cur_h[2], cid];
            after_hists[i] = cur_h;
        }
        let mut emitted = Vec::with_capacity(6);
        let mut n_accepted = 0usize;
        if stochastic {
            let (raw_count, raw_tokens) = self.forward_real_verify_prob_b6(
                &verify_tids,
                &verify_pos,
                &verify_slots,
                &hists,
                temperature,
                top_p,
                rng_state,
            )?;
            for k in 0..raw_count {
                let tok = raw_tokens[k];
                emitted.push(tok);
                let is_eos = !ignore_eos && tok == ds41::EOS_TOKEN_ID;
                n_accepted += usize::from(k + 1 < raw_count);
                if is_eos || emitted.len() >= max_emit {
                    break;
                }
            }
        } else {
            let target_preds = if !dfly2 && self.gguf_verify_proposals().is_some() {
                self.verify_gguf_microbatches(
                    &verify_tids[..verify_rows],
                    &verify_pos[..verify_rows],
                    &verify_slots[..verify_rows],
                    &hists[..verify_rows],
                    |_, index, prediction| {
                        Ok(index + 1 < verify_rows
                            && index + 1 < max_emit
                            && (ignore_eos || prediction != ds41::EOS_TOKEN_ID)
                            && prediction == draft[index])
                    },
                )?
            } else {
                self.forward_real_step(
                    &verify_tids[..verify_rows],
                    &verify_pos[..verify_rows],
                    &verify_slots[..verify_rows],
                    &hists[..verify_rows],
                    &[0.0; 6][..verify_rows],
                    &[1.0; 6][..verify_rows],
                    rng_state,
                )?
            };
            for (k, &pred) in target_preds.iter().enumerate() {
                emitted.push(pred);
                let is_eos = !ignore_eos && pred == ds41::EOS_TOKEN_ID;
                let accepted = k + 1 < verify_rows && pred == draft[k];
                n_accepted += usize::from(accepted);
                if !accepted || is_eos || emitted.len() >= max_emit {
                    break;
                }
            }
        }
        let verify_us = t1.elapsed().as_micros() as u64;
        let consumed = emitted.len();
        // The next anchor is the last emitted token. Its predecessor is the
        // verification row at consumed - 1, including when no proposal matched.
        Ok((
            emitted,
            after_hists[consumed - 1],
            n_accepted,
            [draft_us, verify_us, 0],
        ))
    }

    /// Verify two greedy GGUF streams in a single pipeline pass with the configured
    /// proposal count. The dense batch path uses these shapes for two to six streams.
    ///   - `B = 2`: `k = 5` drafts/seq (`12` verify tokens in `real_graphs[&12]`)
    ///   - `B = 3`: `k = 4` drafts/seq (`15` verify tokens in `real_graphs[&15]`)
    ///   - `B = 4`: `k = 3` drafts/seq (`16` verify tokens in `real_graphs[&16]`)
    ///   - `B = 5`: `k = 2` drafts/seq (`15` verify tokens in `real_graphs[&15]`)
    ///   - `B = 6`: `k = 1` draft/seq  (`12` verify tokens in `real_graphs[&12]`)
    /// Preserves exact greedy (`T <= 1e-4`) and exact probabilistic rejection (`T > 1e-4`) per stream!
    pub fn forward_real_dspark_decode_batch(
        &mut self,
        items: &mut [DsparkBatchItem],
    ) -> Result<Vec<(Vec<u32>, [i64; 3], usize, [u64; 3])>> {
        let nb = items.len();
        ensure!(
            (2..=6).contains(&nb),
            "dspark batch size {nb} must be in 2..=6"
        );
        let pair_wave = self
            .gguf_verify_proposals()
            .filter(|_| nb == 2 && items.iter().all(|it| it.temperature <= 1e-4));
        let k_drafts: usize = match nb {
            2 => pair_wave.unwrap_or(5),
            3 => 4,
            4 => 3,
            5 => 2,
            6 => 1,
            _ => unreachable!(),
        };
        let stride = k_drafts + 1;
        let total_toks = nb * stride;
        ensure!(pair_wave.is_some() || total_toks <= self.scratch.max_batch);
        self.flush_async_prefill()?;
        let _flight = FlightGuard::enter(self.metrics.as_ref(), FlightPhase::DecodeDspark, total_toks);
        _flight.set_subop(FlightSubop::DsparkDraft);

        let t0 = Instant::now();
        let mut all_drafts: Vec<[u32; 5]> = Vec::with_capacity(nb);
        let vocab = ds41::VOCAB_SIZE;
        for (s_idx, it) in items.iter_mut().enumerate() {
            ensure!(it.pos > 0 && it.pos + stride < self.scratch.max_seq_len);
            let draft = if it.temperature > 1e-4 {
                let d = self.dspark_draft_k_prob(
                    it.seq_slot,
                    (it.pos - 1) as i32,
                    it.tok_cur,
                    it.temperature,
                    it.top_p,
                    &mut it.rng_state,
                    k_drafts,
                    Some(s_idx),
                )?;
                let dsp = self.dspark.as_mut().context("dspark not loaded")?;
                let b_ids = dsp.d_batch_draft_ids.as_mut_slice();
                b_ids[s_idx * k_drafts..(s_idx + 1) * k_drafts].copy_from_slice(&d[..k_drafts]);
                d
            } else {
                self.dspark_draft_5(it.seq_slot, (it.pos - 1) as i32, it.tok_cur)?
            };
            all_drafts.push(draft);
        }
        let draft_us = t0.elapsed().as_micros() as u64;

        _flight.set_subop(FlightSubop::DsparkVerify);
        let t1 = Instant::now();
        let pad_cid = self
            .engram_hasher
            .as_ref()
            .map_or(2, |h| h.pad_compressed_id());
        let mut verify_tids = Vec::with_capacity(total_toks);
        let mut verify_pos = Vec::with_capacity(total_toks);
        let mut verify_slots = Vec::with_capacity(total_toks);
        let mut hists = Vec::with_capacity(total_toks);
        let mut after_hists: Vec<Vec<[i64; 3]>> = Vec::with_capacity(nb);
        for (s_idx, it) in items.iter().enumerate() {
            let mut cur_h = it.init_hist;
            let mut seq_after = Vec::with_capacity(stride);
            for j in 0..stride {
                let tid = if j == 0 {
                    it.tok_cur
                } else {
                    all_drafts[s_idx][j - 1]
                };
                verify_tids.push(tid);
                verify_pos.push((it.pos + j) as i32);
                verify_slots.push(it.seq_slot);
                hists.push(cur_h);
                let cid = self
                    .engram_hasher
                    .as_deref()
                    .map_or(pad_cid, |h| h.compress_id(tid));
                cur_h = [cur_h[1], cur_h[2], cid];
                seq_after.push(cur_h);
            }
            after_hists.push(seq_after);
        }
        let target_preds = if pair_wave.is_some() {
            self.verify_gguf_microbatches(
                &verify_tids,
                &verify_pos,
                &verify_slots,
                &hists,
                |_, _, _| Ok(true),
            )?
        } else {
            self.forward_real_step(
                &verify_tids,
                &verify_pos,
                &verify_slots,
                &hists,
                &vec![0.0; total_toks],
                &vec![1.0; total_toks],
                &mut 0,
            )?
        };

        // Batch all stochastic rejection-sampling launches with ONE single CPU-GPU sync (was nb syncs!).
        let any_stochastic = items.iter().any(|it| it.temperature > 1e-4);
        if any_stochastic {
            let dsp = self.dspark.as_mut().context("dspark not loaded")?;
            let p = dsp.d_reject_params.as_mut_slice();
            for (s_idx, it) in items.iter_mut().enumerate() {
                if it.temperature > 1e-4 {
                    let base = s_idx * 8;
                    p[base] = it.temperature;
                    p[base + 1] = it.top_p;
                    for i in 0..5 {
                        p[base + 2 + i] = next_uniform_f32(&mut it.rng_state);
                    }
                    p[base + 7] = next_uniform_f32(&mut it.rng_state);
                }
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            for (s_idx, it) in items.iter().enumerate() {
                if it.temperature > 1e-4 {
                    check_cuda(
                        unsafe {
                            ffi::ds_dspark_reject_sample_k_reuse_f32(
                                self.scratch.logits.as_ptr().add(s_idx * stride * vocab),
                                dsp.draft_logits_batch.as_ptr().add(s_idx * k_drafts * vocab),
                                dsp.d_batch_draft_ids.as_ptr().add(s_idx * k_drafts),
                                dsp.d_reject_params.as_ptr().add(s_idx * 8),
                                dsp.d_reject_tokens.as_mut_ptr().add(s_idx * 6),
                                dsp.d_reject_count.as_mut_ptr().add(s_idx),
                                k_drafts as i32,
                                (12 + s_idx * k_drafts) as i32,
                                vocab as i32,
                                self.stream.raw(),
                            )
                        },
                        "ds_dspark_reject_sample_k_reuse_f32",
                    )?;
                }
            }
            self.stream.sync()?;
        }

        let mut results = Vec::with_capacity(nb);
        for (s_idx, it) in items.iter_mut().enumerate() {
            let mut emitted = Vec::with_capacity(stride);
            let mut n_accepted = 0usize;
            if it.temperature > 1e-4 {
                let (raw_count, raw_tokens) = {
                    let dsp = self.dspark.as_ref().context("dspark not loaded")?;
                    let cnt = (dsp.d_reject_count.as_slice()[s_idx] as usize).clamp(1, stride);
                    let mut toks = [0u32; 6];
                    toks.copy_from_slice(&dsp.d_reject_tokens.as_slice()[s_idx * 6..(s_idx + 1) * 6]);
                    (cnt, toks)
                };
                self.validate_output_tokens("dspark_batch_reject", &raw_tokens[..raw_count])?;
                for k in 0..raw_count {
                    let tok = raw_tokens[k];
                    emitted.push(tok);
                    let is_eos = !it.ignore_eos && tok == ds41::EOS_TOKEN_ID;
                    if is_eos || emitted.len() >= it.max_emit {
                        break;
                    }
                    if k + 1 < raw_count {
                        n_accepted += 1;
                    }
                }
            } else {
                let pred_slice = &target_preds[s_idx * stride..(s_idx + 1) * stride];
                let draft = &all_drafts[s_idx];
                for k in 0..stride {
                    let pred = pred_slice[k];
                    emitted.push(pred);
                    let is_eos = !it.ignore_eos && pred == ds41::EOS_TOKEN_ID;
                    if is_eos || emitted.len() >= it.max_emit {
                        break;
                    }
                    if k < k_drafts && pred == draft[k] {
                        n_accepted += 1;
                    } else {
                        break;
                    }
                }
            }
            let consumed = emitted.len();
            results.push((emitted, after_hists[s_idx][consumed - 1], n_accepted, [draft_us, 0, 0]));
        }
        let verify_us = t1.elapsed().as_micros() as u64;
        for r in &mut results {
            r.3[1] = verify_us;
        }
        Ok(results)
    }

    /// Return the `DSpark` proposal count when greedy GGUF verification can be pipelined.
    pub(crate) fn gguf_verify_proposals(&self) -> Option<usize> {
        self.gguf_pipeline.as_ref().filter(|p| p.pipeline_verify)?;
        self.dspark.as_ref().map(|draft| draft.greedy_proposals)
    }

    pub(crate) fn gguf_pair_verify_enabled(
        &self,
        proposals: usize,
        history: [(usize, usize); 2],
    ) -> bool {
        self.gguf_pipeline.as_ref().is_some_and(|p| {
            p.pair_verify.unwrap_or_else(|| crate::lane::pair_draft_pays(proposals, history))
        })
    }

    pub(crate) fn dspark_uses_prompt_lookup(&self) -> bool {
        self.dspark.as_ref().is_some_and(|d| d.prompt_lookup)
    }

    pub fn has_dspark(&self) -> bool {
        self.dspark.is_some()
    }

    pub(crate) fn has_dfly2(&self) -> bool {
        self.dfly2.is_some()
    }

    /// Save a complete, bit-exact KV + `DSpark` + Engram snapshot for `prefix_tokens` into pinned DDR4 LRU cache.
    #[inline]
    pub fn prefix_cache_len(&self) -> usize {
        self.prefix_cache.len()
    }

    /// Total 128-token `WindowBlock`s already captured or queued in bounce DMA for `seq_slot`.
    #[inline]
    fn slot_total_win_blocks(&self, seq_slot: usize) -> usize {
        let committed = self.slot_win_blocks.get(seq_slot).map_or(0, std::vec::Vec::len);
        let pending = self
            .win_bounce
            .as_ref()
            .map_or(0, |p| p.count_pending_for_slot(seq_slot));
        committed + pending
    }

    /// Drain all in-flight pinned bounce banks into plain DDR4 `WindowBlock`s in strict order.
    fn flush_pending_win_blocks(&mut self) -> Result<()> {
        if let Some(ref mut pool) = self.win_bounce {
            pool.drain_all(&mut self.slot_win_blocks)?;
        }
        Ok(())
    }

    /// Clear per-slot incremental 128-token sliding-window history at the start of a new sequence.
    #[inline]
    pub fn reset_slot_prefix_blocks(&mut self, seq_slot: usize) {
        if let Some(ref mut pool) = self.win_bounce {
            pool.discard_slot(seq_slot);
            if let Some(v) = self.slot_win_blocks.get_mut(seq_slot) {
                pool.recycle_blocks(v.drain(..));
            }
        } else if let Some(v) = self.slot_win_blocks.get_mut(seq_slot) {
            v.clear();
        }
    }

    /// Capture one contiguous 128-token block of the sliding-window ring buffer in DDR4
    /// right when prefill crosses `end_pos = 128 * m`, using the pre-allocated 2-bank pinned bounce
    /// pool (ZERO per-block `cudaHostAlloc`, ZERO `self.stream.sync()` GPU pipeline drain!).
    pub fn capture_prefill_window_block(
        &mut self,
        seq_slot: usize,
        end_pos: usize,
        capture_mtp: bool,
    ) -> Result<()> {
        if self.is_probe_mode || end_pos == 0 || !end_pos.is_multiple_of(PREFIX_WIN_BLOCK) {
            return Ok(());
        }
        if seq_slot >= self.slot_win_blocks.len() {
            return Ok(());
        }
        let block_idx = end_pos / PREFIX_WIN_BLOCK - 1;
        if block_idx != self.slot_total_win_blocks(seq_slot)
            || block_idx >= self.window_capture_limit(block_idx, end_pos)
        {
            return Ok(());
        }
        let Some(ref mut pool) = self.win_bounce else {
            return Ok(());
        };
        let bank_idx = pool.next_bank;
        pool.drain_bank(bank_idx, &mut self.slot_win_blocks)?;
        pool.next_bank = bank_idx ^ 1;

        let n_layers = self.layers.len();
        let max_b = self.scratch.max_batch;
        let window_ring_cap = self.scratch.window_ring_cap;
        let ring_elems = window_ring_cap * ds41::HEAD_DIM;
        let blk_elems = PREFIX_WIN_BLOCK * ds41::HEAD_DIM;
        let ring_block_off = block_idx % (window_ring_cap / PREFIX_WIN_BLOCK) * blk_elems;
        let win_dst = self
            .win_bounce
            .as_ref()
            .expect("win_bounce checked Some")
            .banks[bank_idx]
            .window_kv
            .as_ptr().cast_mut();
        for lid in 0..n_layers {
            let (scratch, layer_stream) = Self::cache_gpu(
                self.gguf_pipeline.as_ref(), &self.device, &self.scratch, &self.stream,
                ds_config::hw::layer_gpu_index(lid),
            )?;
            let local_lid = Self::local_window_layer(self.gguf_pipeline.is_some(), lid);
            let src_off = (local_lid * max_b + seq_slot) * ring_elems + ring_block_off;
            let dst_off = lid * blk_elems;
            check_cuda(
                unsafe {
                    ffi::ds_cuda_memcpy_d2h(
                        win_dst.add(dst_off).cast(),
                        scratch.window_kv.as_ptr().add(src_off).cast(),
                        blk_elems * 2,
                        layer_stream,
                    )
                },
                "prefix_blk_save_win_kv",
            )?;
        }
        let has_mtp = capture_mtp && self.dspark.is_some();
        if has_mtp {
            let mtp_dst = self
                .win_bounce
                .as_ref()
                .expect("win_bounce checked Some")
                .banks[bank_idx]
                .mtp_window_kv
                .as_ptr()
                .cast_mut();
            self.copy_draft_window_block(seq_slot, block_idx, mtp_dst)?;
        }
        if self.gguf_pipeline.is_some() {
            self.finish_prefix_transfers()?;
        }
        let bank = &mut self
            .win_bounce
            .as_mut()
            .expect("win_bounce checked Some")
            .banks[bank_idx];
        bank.ready_ev.record(&self.stream)?;
        bank.dma_in_flight = true;
        bank.pending.push(PendingWinBlock {
            seq_slot,
            block_idx,
            bounce_slot: 0,
            mtp_bounce_slot: if has_mtp { Some(0) } else { None },
        });
        Ok(())
    }

    fn copy_draft_window_block(&self, slot: usize, block: usize, target: *mut u16) -> Result<()> {
        let draft = self.dspark.as_ref().context("missing DSpark window")?;
        let block_elems = PREFIX_WIN_BLOCK * ds41::HEAD_DIM;
        let src = slot * WINDOW_RING_CAP * ds41::HEAD_DIM
            + block % (WINDOW_RING_CAP / PREFIX_WIN_BLOCK) * block_elems;
        for (index, layer) in draft.layers.iter().enumerate() {
            let (_, stream) = Self::cache_gpu(
                self.gguf_pipeline.as_ref(),
                &self.device,
                &self.scratch,
                &self.stream,
                dspark_layer_gpu(index),
            )?;
            // SAFETY: The caller reserves one pinned block across all draft layers.
            check_cuda(
                unsafe {
                    ffi::ds_cuda_memcpy_d2h(
                        target.add(index * block_elems).cast(),
                        layer.window_kv.as_ptr().add(src).cast(),
                        block_elems * size_of::<u16>(),
                        stream,
                    )
                },
                "prefix_blk_save_mtp_win_kv",
            )?;
        }
        Ok(())
    }

    fn finish_rolling_window_capture(
        &mut self,
        capture: PrefillWindowCapture,
        first_seeded: Option<usize>,
    ) -> Result<()> {
        self.flush_pending_win_blocks()?;
        let buffer = self
            .prefix_bounce_u16
            .as_ref()
            .context("missing GGUF prefix buffer")?;
        let block_elems = PREFIX_WIN_BLOCK * ds41::HEAD_DIM;
        let backbone_elems = self.layers.len() * block_elems;
        let draft_elems = ds41::NUM_MTP_LAYERS * block_elems;
        let backbone_end = (capture.end_block - capture.first_block) * backbone_elems;
        let draft_first = first_seeded
            .filter(|_| self.dspark.is_some())
            .map_or(capture.end_block, |pos| pos.div_ceil(PREFIX_WIN_BLOCK))
            .clamp(capture.first_block, capture.end_block);
        if draft_first < capture.end_block {
            let transfer = (|| -> Result<()> {
                for block in draft_first..capture.end_block {
                    let offset = backbone_end + (block - draft_first) * draft_elems;
                    self.copy_draft_window_block(
                        capture.slot,
                        block,
                        buffer.as_ptr().wrapping_add(offset).cast_mut(),
                    )?;
                }
                Ok(())
            })();
            let drained = self.finish_prefix_transfers();
            transfer?;
            drained?;
        }
        let data = buffer.as_slice();
        let blocks = &mut self.slot_win_blocks[capture.slot];
        let pool = self.win_bounce.as_mut().context("missing window pool")?;
        for block in capture.first_block..capture.end_block {
            let offset = (block - capture.first_block) * backbone_elems;
            let source = &data[offset..offset + backbone_elems];
            let window_kv = if let Some(mut recycled) = pool.free_win_bufs.pop() {
                recycled.copy_from_slice(source);
                recycled
            } else {
                source.to_vec()
            };
            let mtp_window_kv = (block >= draft_first).then(|| {
                let offset = backbone_end + (block - draft_first) * draft_elems;
                data[offset..offset + draft_elems].to_vec()
            });
            let approx_bytes =
                (window_kv.len() + mtp_window_kv.as_ref().map_or(0, Vec::len)) * size_of::<u16>();
            blocks.push(Arc::new(WindowBlock {
                window_kv,
                mtp_window_kv,
                approx_bytes,
            }));
        }
        Ok(())
    }

    pub fn save_prefix_snapshot(
        &mut self,
        seq_slot: usize,
        prefix_tokens: &[u32],
        engram_hist: [i64; 3],
        save_mtp: bool,
    ) -> Result<()> {
        self.save_snapshot(seq_slot, prefix_tokens, engram_hist, save_mtp, None)
    }

    pub(crate) fn can_cache_prompt_logits(&self, len: usize) -> bool {
        (crate::kv_cache::KV_BLOCK_TOKENS..=crate::lane::SHORT_PREFILL_TOKENS).contains(&len)
            && self.gguf_pipeline.is_some()
            && !self.has_dfly2()
    }

    pub(crate) fn save_prompt_logits(
        &mut self,
        slot: usize,
        tokens: &[u32],
        hist: [i64; 3],
    ) -> Result<()> {
        let pipeline = self
            .gguf_pipeline
            .as_ref()
            .context("missing native GGUF head")?;
        let head = &pipeline.gpus[GGUF_HEAD_GPU];
        let mut logits = vec![0.0; ds41::VOCAB_SIZE];
        self.device.set_device(GGUF_HEAD_GPU)?;
        let copied = head
            .scratch
            .logits
            .copy_prefix_to_host(&mut logits, &head.stream);
        self.device.set_device(0)?;
        copied?;
        self.save_snapshot(slot, tokens, hist, self.has_dspark(), Some(logits))
    }

    pub(crate) fn sample_cached_prompt(
        &mut self,
        slot: usize,
        tokens: &[u32],
        temperature: f32,
        top_p: f32,
        rng: &mut u64,
    ) -> Result<Option<(u32, [i64; 3])>> {
        let Some((_, hist, draft_restored)) = self.restore_snapshot(slot, tokens, true)? else {
            return Ok(None);
        };
        if self.has_dspark() && !draft_restored {
            return Ok(None);
        }
        let pipeline = self
            .gguf_pipeline
            .as_ref()
            .context("missing native GGUF head")?;
        self.device.set_device(GGUF_HEAD_GPU)?;
        let sampled = Self::sample_gguf_rows(
            pipeline,
            &self.scratch,
            GgufSampling {
                first_row: 0,
                temperatures: &[temperature],
                top_ps: &[top_p],
                rng_states: std::slice::from_mut(rng),
            },
            None,
            false,
        );
        self.device.set_device(0)?;
        Ok(Some((sampled?[0], hist)))
    }

    fn save_snapshot(
        &mut self,
        seq_slot: usize,
        prefix_tokens: &[u32],
        engram_hist: [i64; 3],
        save_mtp: bool,
        logits: Option<Vec<f32>>,
    ) -> Result<()> {
        let len = prefix_tokens.len();
        let min_len = if logits.is_some() {
            crate::kv_cache::KV_BLOCK_TOKENS
        } else {
            64
        };
        if len < min_len || self.is_probe_mode {
            return Ok(());
        }
        self.flush_async_prefill()?;
        let _flight = FlightGuard::enter(self.metrics.as_ref(), FlightPhase::PrefixSave, len);
        if self.prefix_cache.iter().any(|s| {
            s.prefix_tokens.as_slice() == prefix_tokens && s.logits.is_some() == logits.is_some()
        }) {
            return Ok(());
        }
        let started = Instant::now();
        // Ensure all asynchronously captured WindowBlocks and GPU mapped KV writes are visible to host.
        self.flush_pending_win_blocks()?;
        let copy_bytes = self.prefix_copy_bytes(
            len,
            save_mtp && self.has_dspark(),
            logits.as_ref().map_or(0, Vec::len),
        );
        if !self.has_room_for_prefix_copy(copy_bytes) {
            return Ok(());
        }
        let window_drain = started.elapsed();
        let n_layers = self.layers.len();
        let max_b = self.scratch.max_batch;
        let win_elems = self.scratch.window_ring_cap * ds41::HEAD_DIM;
        let mtp_win_elems = WINDOW_RING_CAP * ds41::HEAD_DIM;

        // Reuse ONE pre-allocated pinned bounce buffer for HBM window_kv + mtp_window_kv + comp_state
        // (eliminates ~16 per-turn `cudaHostAlloc` calls that caused 600-1,000ms stalls!).
        let saved_win_elems = len.min(self.scratch.window_ring_cap) * ds41::HEAD_DIM;
        let saved_mtp_elems = len.min(WINDOW_RING_CAP) * ds41::HEAD_DIM;
        let win_total = n_layers * saved_win_elems;
        let mtp_total = ds41::NUM_MTP_LAYERS * saved_mtp_elems;
        let st_elems = COMP_STATE_RING * ds41::HEAD_DIM;
        let st_u16_elems = st_elems * 2;
        let bounce_ptr = self
            .prefix_bounce_u16
            .as_mut()
            .expect("prefix_bounce_u16 allocated for full runner")
            .as_mut_ptr();

        for lid in 0..n_layers {
            let (scratch, layer_stream) = Self::cache_gpu(
                self.gguf_pipeline.as_ref(), &self.device, &self.scratch, &self.stream,
                ds_config::hw::layer_gpu_index(lid),
            )?;
            let local_lid = Self::local_window_layer(self.gguf_pipeline.is_some(), lid);
            let src_off = (local_lid * max_b + seq_slot) * win_elems;
            let dst_off = lid * saved_win_elems;
            check_cuda(
                unsafe {
                    ffi::ds_cuda_memcpy_d2h(
                        bounce_ptr.add(dst_off).cast(),
                        scratch.window_kv.as_ptr().add(src_off).cast(),
                        saved_win_elems * 2,
                        layer_stream,
                    )
                },
                "prefix_save_win_kv",
            )?;
        }
        let has_mtp = save_mtp && self.dspark.is_some();
        if has_mtp {
            let dsp = self.dspark.as_ref().unwrap();
            for (m_lid, layer) in dsp.layers.iter().enumerate() {
                let (_, draft_stream) = Self::cache_gpu(
                    self.gguf_pipeline.as_ref(),
                    &self.device,
                    &self.scratch,
                    &self.stream,
                    dspark_layer_gpu(m_lid),
                )?;
                let src_off = seq_slot * mtp_win_elems;
                let dst_off = win_total + m_lid * saved_mtp_elems;
                check_cuda(
                    unsafe {
                        ffi::ds_cuda_memcpy_d2h(
                            bounce_ptr.add(dst_off).cast(),
                            layer.window_kv.as_ptr().add(src_off).cast(),
                            saved_mtp_elems * 2,
                            draft_stream,
                        )
                    },
                    "prefix_save_mtp_win_kv",
                )?;
            }
        }
        let st_base_u16 = win_total + mtp_total;
        for src in 0..3 {
            let (scratch, comp_stream) = Self::cache_gpu(
                self.gguf_pipeline.as_ref(), &self.device, &self.scratch, &self.stream, compressor_gpu(src),
            )?;
            let st_off = seq_slot * st_elems;
            check_cuda(
                unsafe {
                    ffi::ds_cuda_memcpy_d2h(
                        bounce_ptr.add(st_base_u16 + (2 * src) * st_u16_elems).cast(),
                        scratch.comp_kv_state[src].as_ptr().add(st_off).cast(),
                        st_elems * 4,
                        comp_stream,
                    )
                },
                "prefix_save_comp_kv_st",
            )?;
            check_cuda(
                unsafe {
                    ffi::ds_cuda_memcpy_d2h(
                        bounce_ptr.add(st_base_u16 + (2 * src + 1) * st_u16_elems).cast(),
                        scratch.comp_sc_state[src].as_ptr().add(st_off).cast(),
                        st_elems * 4,
                        comp_stream,
                    )
                },
                "prefix_save_comp_sc_st",
            )?;
        }
        for (source, keys) in self.scratch.device_index_keys.iter().enumerate() {
            let (_, range) = self.scratch.prefix_compressed_ranges(source, seq_slot, len);
            let (_, stream) = Self::cache_gpu(
                self.gguf_pipeline.as_ref(),
                &self.device,
                &self.scratch,
                &self.stream,
                compressor_gpu(source),
            )?;
            // The pinned snapshot staging is read only after all owner streams join below.
            check_cuda(
                unsafe {
                    ffi::ds_cuda_memcpy_d2h(
                        self.scratch.index_k[source]
                            .as_ptr()
                            .cast_mut()
                            .cast(),
                        keys.as_ptr().add(range.start).cast(),
                        range.len() * size_of::<u16>(),
                        stream,
                    )
                },
                "save device index keys",
            )?;
        }
        // Single stream sync guarantees both bounce D2H copies and GPU mapped KV writes are visible to host.
        self.finish_prefix_transfers()?;
        let dma_done = started.elapsed();

        let bounce_sl = self.prefix_bounce_u16.as_ref().unwrap().as_slice();
        let window_kv = bounce_sl[..win_total].to_vec();
        let mtp_window_kv = has_mtp.then(|| bounce_sl[win_total..win_total + mtp_total].to_vec());
        let mut comp_kv_state = Vec::with_capacity(3);
        let mut comp_sc_state = Vec::with_capacity(3);
        for src in 0..3 {
            let kv_u16 = &bounce_sl[st_base_u16 + (2 * src) * st_u16_elems
                ..st_base_u16 + (2 * src + 1) * st_u16_elems];
            let sc_u16 = &bounce_sl[st_base_u16 + (2 * src + 1) * st_u16_elems
                ..st_base_u16 + (2 * src + 2) * st_u16_elems];
            let mut kvs = vec![0.0f32; st_elems];
            let mut scs = vec![0.0f32; st_elems];
            unsafe {
                std::ptr::copy_nonoverlapping(kv_u16.as_ptr().cast::<f32>(), kvs.as_mut_ptr(), st_elems);
                std::ptr::copy_nonoverlapping(sc_u16.as_ptr().cast::<f32>(), scs.as_mut_ptr(), st_elems);
            }
            comp_kv_state.push(kvs);
            comp_sc_state.push(scs);
        }

        let mut compress_kv = Vec::with_capacity(4);
        let mut index_k = Vec::with_capacity(4);
        let mut approx_bytes = win_total * 2
            + 6 * st_elems * 4
            + logits
                .as_ref()
                .map_or(0, |row| row.len() * size_of::<f32>());
        if mtp_window_kv.is_some() {
            approx_bytes += mtp_total * 2;
        }
        // Use matching prompt tokens only to choose a candidate. The immutable
        // chunks themselves must match exactly, including every BF16 bit.
        let first_page = prefix_tokens.get(..crate::kv_cache::KV_BLOCK_TOKENS);
        let related = self
            .prefix_cache
            .iter()
            .filter(|snap| snap.prefix_tokens.get(..crate::kv_cache::KV_BLOCK_TOKENS) == first_page)
            .max_by_key(|snap| snap.last_used);
        let mut shared_bytes = 0;
        for src in 0..4 {
            let (c_rows, i_rows) = self.scratch.prefix_compressed_ranges(src, seq_slot, len);
            approx_bytes += (c_rows.len() + i_rows.len()) * size_of::<u16>();
            compress_kv.push(PrefixWords::save(
                &self.scratch.compress_kv[src].as_slice()[c_rows],
                related.map(|s| &s.compress_kv[src]),
                &mut shared_bytes,
            ));
            index_k.push(PrefixWords::save(
                &self.scratch.index_k[src].as_slice()[self.scratch.host_index_range(i_rows)],
                related.map(|s| &s.index_k[src]),
                &mut shared_bytes,
            ));
        }

        let want_blocks = len / PREFIX_WIN_BLOCK;
        let mut window_blocks: Vec<Arc<WindowBlock>> =
            self.slot_win_blocks.get(seq_slot).map_or_default(|v| {
                if v.len() >= want_blocks {
                    v[..want_blocks].to_vec()
                } else {
                    v.clone()
                }
            });
        for blk in &window_blocks {
            approx_bytes = approx_bytes.saturating_add(blk.approx_bytes);
        }

        self.prefix_cache_clock += 1;
        prefix_budget::make_snapshot_space(
            &mut self.prefix_cache,
            prefix_tokens,
            &mut window_blocks,
            &mut approx_bytes,
        );
        if approx_bytes <= MAX_PREFIX_SNAPSHOT_BYTES {
            self.prefix_cache.push(PrefixSnapshot {
                logits,
                prefix_tokens: prefix_tokens.to_vec(),
                engram_hist,
                window_kv,
                mtp_window_kv,
                window_blocks,
                compress_kv,
                index_k,
                comp_kv_state,
                comp_sc_state,
                approx_bytes,
                last_used: self.prefix_cache_clock,
            });
        }
        tracing::debug!(
            prefix_tokens = len,
            snapshot_bytes = approx_bytes,
            shared_bytes,
            window_drain_us = window_drain.as_micros() as u64,
            dma_us = dma_done.saturating_sub(window_drain).as_micros() as u64,
            host_copy_us = started.elapsed().saturating_sub(dma_done).as_micros() as u64,
            "Saved native prefix snapshot"
        );
        Ok(())
    }

    /// Restore the longest exact or even-aligned partial strict-prefix snapshot
    /// (`cand_len < prompt_tokens.len()`) into `seq_slot`.
    ///
    /// - Exact full-snapshot matches (`cand_len == snap.len`) restore the exact saved ring + compressor state.
    /// - Arbitrary partial-prefix matches (`64 <= cand_len < snap.len`, `cand_len % 2 == 0`) reconstruct
    ///   the exact 128-token sliding window `[cand_len - 128 .. cand_len)` from `snap.window_kv` (when
    ///   within the trailing ring) or `snap.window_blocks` (128-token `Arc` blocks), copy
    ///   `compress_kv[0..cand_len/ratio]` and `index_k[0..cand_len/ratio]`, and recompute `engram_hist`
    ///   from `prefix_tokens[cand_len-3..cand_len]`. At even `cand_len`, ratio-2 `comp_{kv,sc}_state`
    ///   has zero live state (the next token at even `pos = cand_len` writes fresh before any odd read).
    pub fn restore_prefix_snapshot(
        &mut self,
        seq_slot: usize,
        prompt_tokens: &[u32],
    ) -> Result<Option<(usize, [i64; 3], bool)>> {
        self.restore_snapshot(seq_slot, prompt_tokens, false)
    }

    fn restore_snapshot(
        &mut self,
        seq_slot: usize,
        prompt_tokens: &[u32],
        complete: bool,
    ) -> Result<Option<(usize, [i64; 3], bool)>> {
        self.reset_slot_prefix_blocks(seq_slot);
        if self.is_probe_mode || self.prefix_cache.is_empty() || prompt_tokens.len() <= 1 {
            return Ok(None);
        }
        self.flush_async_prefill()?;
        let _flight = FlightGuard::enter(
            self.metrics.as_ref(),
            FlightPhase::PrefixRestore,
            prompt_tokens.len(),
        );
        let window_ring_cap = self.scratch.window_ring_cap;
        let max_strict = prompt_tokens.len() - 1;
        let mut best_idx: Option<usize> = None;
        let mut best_len = 0usize;
        let mut best_exact = false;

        for (i, snap) in self.prefix_cache.iter().enumerate() {
            if complete {
                if completed_prompt_logits(
                    &snap.prefix_tokens,
                    snap.logits.as_deref(),
                    prompt_tokens,
                    self.has_dspark(),
                    snap.mtp_window_kv.is_some(),
                )
                .is_some()
                {
                    best_idx = Some(i);
                    best_len = prompt_tokens.len();
                    best_exact = true;
                    break;
                }
                continue;
            }
            if snap.logits.is_some() {
                continue;
            }
            let slen = snap.prefix_tokens.len();
            let lcp = snap
                .prefix_tokens
                .iter()
                .zip(prompt_tokens.iter())
                .take(max_strict)
                .take_while(|(a, b)| a == b)
                .count();
            let (cand_len, is_exact) = if lcp == slen {
                (slen, true)
            } else {
                // Arbitrary partial prefix must stop on an EVEN position so ratio-2 compressor
                // pairs `[0 .. cand_len)` are complete and `comp_{kv,sc}_state` has zero live state.
                let mut even_lcp = lcp & !1;
                if even_lcp < 64 {
                    continue;
                }
                let in_tail_ring = window_snapshot_covers(even_lcp, slen, window_ring_cap);
                let blk_cov = snap.window_blocks.len() * PREFIX_WIN_BLOCK;
                if !in_tail_ring && even_lcp > blk_cov {
                    even_lcp = blk_cov;
                }
                if even_lcp < 64 {
                    continue;
                }
                (even_lcp, false)
            };
            if cand_len > best_len || (cand_len == best_len && is_exact && !best_exact) {
                best_len = cand_len;
                best_idx = Some(i);
                best_exact = is_exact;
            }
        }
        let Some(idx) = best_idx else {
            return Ok(None);
        };

        self.prefix_cache_clock += 1;
        let clock = self.prefix_cache_clock;
        let n_layers = self.layers.len();
        let max_b = self.scratch.max_batch;
        let win_elems = window_ring_cap * ds41::HEAD_DIM;
        let mtp_win_elems = WINDOW_RING_CAP * ds41::HEAD_DIM;
        let blk_elems = PREFIX_WIN_BLOCK * ds41::HEAD_DIM;
        let pad_cid = self
            .engram_hasher
            .as_ref()
            .map_or(2, |h| h.pad_compressed_id());
        let engram_hasher = self.engram_hasher.clone();

        let snap = &mut self.prefix_cache[idx];
        snap.last_used = clock;
        let slen = snap.prefix_tokens.len();

        let hist = if best_exact {
            snap.engram_hist
        } else {
            let mut h = [pad_cid; 3];
            let h_start = best_len.saturating_sub(3);
            for &tid in &snap.prefix_tokens[h_start..best_len] {
                let cid = engram_hasher
                    .as_deref()
                    .map_or(pad_cid, |eh| eh.compress_id(tid));
                h = [h[1], h[2], cid];
            }
            h
        };

        let use_tail_ring = best_exact || window_snapshot_covers(best_len, slen, window_ring_cap);
        let mut dspark_restored = self.dspark.is_some();
        if use_tail_ring {
            dspark_restored &= window_snapshot_covers(best_len, slen, WINDOW_RING_CAP);
        }
        let saved_win_elems = slen.min(window_ring_cap) * ds41::HEAD_DIM;
        let saved_mtp_elems = slen.min(WINDOW_RING_CAP) * ds41::HEAD_DIM;
        let win_total = n_layers * saved_win_elems;
        let mtp_total = ds41::NUM_MTP_LAYERS * saved_mtp_elems;
        let st_elems = COMP_STATE_RING * ds41::HEAD_DIM;
        let st_u16_elems = st_elems * 2;
        let st_base_u16 = win_total + mtp_total;

        // Stage window_kv + mtp_window_kv + comp_state into pre-allocated pinned bounce buffer so
        // H2D runs at full C2C DMA speed (~0.05 ms) with ZERO cudaHostAlloc or pageable pinning!
        let bounce_sl = self
            .prefix_bounce_u16
            .as_mut()
            .expect("prefix_bounce_u16 allocated for full runner")
            .as_mut_slice();
        if use_tail_ring {
            bounce_sl[..win_total].copy_from_slice(&snap.window_kv);
            if let Some(ref mtp_buf) = snap.mtp_window_kv {
                bounce_sl[win_total..win_total + mtp_total].copy_from_slice(mtp_buf);
            } else {
                dspark_restored = false;
            }
        }
        if best_exact {
            let b_ptr = bounce_sl.as_mut_ptr();
            for src in 0..3 {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        snap.comp_kv_state[src].as_ptr().cast::<u16>(),
                        b_ptr.add(st_base_u16 + (2 * src) * st_u16_elems),
                        st_u16_elems,
                    );
                    std::ptr::copy_nonoverlapping(
                        snap.comp_sc_state[src].as_ptr().cast::<u16>(),
                        b_ptr.add(st_base_u16 + (2 * src + 1) * st_u16_elems),
                        st_u16_elems,
                    );
                }
            }
        }
        let bounce_ptr = self.prefix_bounce_u16.as_ref().unwrap().as_ptr();

        if use_tail_ring {
            for lid in 0..n_layers {
                let (scratch, layer_stream) = Self::cache_gpu(
                    self.gguf_pipeline.as_ref(), &self.device, &self.scratch, &self.stream,
                    ds_config::hw::layer_gpu_index(lid),
                )?;
                let local_lid = Self::local_window_layer(self.gguf_pipeline.is_some(), lid);
                let dst_off = (local_lid * max_b + seq_slot) * win_elems;
                let src_off = lid * saved_win_elems;
                check_cuda(
                    unsafe {
                        ffi::ds_cuda_memcpy_h2d(
                            scratch.window_kv.as_ptr().cast_mut().add(dst_off).cast(),
                            bounce_ptr.add(src_off).cast(),
                            saved_win_elems * 2,
                            layer_stream,
                        )
                    },
                    "prefix_restore_win_kv",
                )?;
            }
            if dspark_restored && let Some(dsp) = &self.dspark {
                for (m_lid, layer) in dsp.layers.iter().enumerate() {
                    let (_, draft_stream) = Self::cache_gpu(
                        self.gguf_pipeline.as_ref(),
                        &self.device,
                        &self.scratch,
                        &self.stream,
                        dspark_layer_gpu(m_lid),
                    )?;
                    let dst_off = seq_slot * mtp_win_elems;
                    let src_off = win_total + m_lid * saved_mtp_elems;
                    check_cuda(
                        unsafe {
                            ffi::ds_cuda_memcpy_h2d(
                                layer.window_kv.as_ptr().cast_mut().add(dst_off).cast(),
                                bounce_ptr.add(src_off).cast(),
                                saved_mtp_elems * 2,
                                draft_stream,
                            )
                        },
                        "prefix_restore_mtp_win_kv",
                    )?;
                }
            }
        } else {
            // Reconstruct the exact 128-token sliding window `[win_start .. best_len)` across
            // at most two contiguous 128-token `WindowBlock`s into their ring slots.
            let win_start = best_len.saturating_sub(PREFIX_WIN_BLOCK);
            let mut cur_p = win_start;
            while cur_p < best_len {
                let b_idx = cur_p / PREFIX_WIN_BLOCK;
                let b_end = ((b_idx + 1) * PREFIX_WIN_BLOCK).min(best_len);
                let n_tok = b_end - cur_p;
                let src_tok_off = cur_p % PREFIX_WIN_BLOCK;
                let dst_ring_off = cur_p % window_ring_cap;
                let copy_bytes = n_tok * ds41::HEAD_DIM * 2;
                let blk = &snap.window_blocks[b_idx];

                for lid in 0..n_layers {
                    let (scratch, layer_stream) = Self::cache_gpu(
                        self.gguf_pipeline.as_ref(), &self.device, &self.scratch, &self.stream,
                        ds_config::hw::layer_gpu_index(lid),
                    )?;
                    let local_lid = Self::local_window_layer(self.gguf_pipeline.is_some(), lid);
                    let dst_off = (local_lid * max_b + seq_slot) * win_elems
                        + dst_ring_off * ds41::HEAD_DIM;
                    let src_off = lid * blk_elems + src_tok_off * ds41::HEAD_DIM;
                    check_cuda(
                        unsafe {
                            ffi::ds_cuda_memcpy_h2d(
                                scratch.window_kv.as_ptr().cast_mut().add(dst_off).cast(),
                                blk.window_kv.as_ptr().add(src_off).cast(),
                                copy_bytes,
                                layer_stream,
                            )
                        },
                        "prefix_restore_blk_win_kv",
                    )?;
                }
                if let (Some(dsp), Some(mtp_buf)) = (&self.dspark, &blk.mtp_window_kv) {
                    for (m_lid, layer) in dsp.layers.iter().enumerate() {
                        let (_, draft_stream) = Self::cache_gpu(
                            self.gguf_pipeline.as_ref(),
                            &self.device,
                            &self.scratch,
                            &self.stream,
                            dspark_layer_gpu(m_lid),
                        )?;
                        let dst_off =
                            seq_slot * mtp_win_elems + (cur_p % WINDOW_RING_CAP) * ds41::HEAD_DIM;
                        let src_off = m_lid * blk_elems + src_tok_off * ds41::HEAD_DIM;
                        check_cuda(
                            unsafe {
                                ffi::ds_cuda_memcpy_h2d(
                                    layer.window_kv.as_ptr().cast_mut().add(dst_off).cast(),
                                    mtp_buf.as_ptr().add(src_off).cast(),
                                    copy_bytes,
                                    draft_stream,
                                )
                            },
                            "prefix_restore_blk_mtp_win_kv",
                        )?;
                    }
                } else {
                    dspark_restored = false;
                }
                cur_p = b_end;
            }
        }

        if best_exact {
            for src in 0..3 {
                let (scratch, comp_stream) = Self::cache_gpu(
                    self.gguf_pipeline.as_ref(), &self.device, &self.scratch, &self.stream, compressor_gpu(src),
                )?;
                let st_off = seq_slot * st_elems;
                check_cuda(
                    unsafe {
                        ffi::ds_cuda_memcpy_h2d(
                            scratch.comp_kv_state[src].as_ptr().cast_mut().add(st_off).cast(),
                            bounce_ptr.add(st_base_u16 + (2 * src) * st_u16_elems).cast(),
                            st_elems * 4,
                            comp_stream,
                        )
                    },
                    "prefix_restore_comp_kv_st",
                )?;
                check_cuda(
                    unsafe {
                        ffi::ds_cuda_memcpy_h2d(
                            scratch.comp_sc_state[src].as_ptr().cast_mut().add(st_off).cast(),
                            bounce_ptr.add(st_base_u16 + (2 * src + 1) * st_u16_elems).cast(),
                            st_elems * 4,
                            comp_stream,
                        )
                    },
                    "prefix_restore_comp_sc_st",
                )?;
            }
        }

        for src in 0..4 {
            let (c_rows, i_rows) = self
                .scratch
                .prefix_compressed_ranges(src, seq_slot, best_len);
            let i_elems = i_rows.len();
            snap.compress_kv[src]
                .restore(&mut self.scratch.compress_kv[src].as_mut_slice()[c_rows]);
            let index_start = i_rows.start;
            let host_rows = self.scratch.host_index_range(i_rows);
            snap.index_k[src].restore(&mut self.scratch.index_k[src].as_mut_slice()[host_rows]);
            if let Some(keys) = self.scratch.device_index_keys.get(src) {
                let (_, stream) = Self::cache_gpu(
                    self.gguf_pipeline.as_ref(),
                    &self.device,
                    &self.scratch,
                    &self.stream,
                    compressor_gpu(src),
                )?;
                check_cuda(
                    unsafe {
                        ffi::ds_cuda_memcpy_h2d(
                            keys.as_ptr().cast_mut().add(index_start).cast(),
                            self.scratch.index_k[src].as_ptr().cast(),
                            i_elems * size_of::<u16>(),
                            stream,
                        )
                    },
                    "restore device index keys",
                )?;
            }
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

        // Inherit the restored snapshot's `Arc<WindowBlock>` prefix (zero copy!) so any further
        // prefill on this slot seamlessly extends the 128-token block chain.
        let keep_blocks = (best_len / PREFIX_WIN_BLOCK).min(snap.window_blocks.len());
        let inherited: Vec<Arc<WindowBlock>> =
            snap.window_blocks[..keep_blocks].to_vec();
        if let Some(slot_v) = self.slot_win_blocks.get_mut(seq_slot) {
            *slot_v = inherited;
        }

        if let Some(logits) = &snap.logits {
            let pipeline = self
                .gguf_pipeline
                .as_ref()
                .context("missing native GGUF head")?;
            let head = &pipeline.gpus[GGUF_HEAD_GPU];
            self.device.set_device(GGUF_HEAD_GPU)?;
            // The snapshot owns the source row through the stream join below.
            check_cuda(
                unsafe {
                    ffi::ds_cuda_memcpy_h2d(
                        head.scratch.logits.as_ptr().cast_mut().cast(),
                        logits.as_ptr().cast(),
                        logits.len() * size_of::<f32>(),
                        head.stream.raw(),
                    )
                },
                "restore prompt logits",
            )?;
        }
        self.finish_prefix_transfers()?;
        Ok(Some((best_len, hist, dspark_restored)))
    }

    /// Fast boot warmup: capture ONLY the critical-path `B=1` + `DSpark` `draft`/`B=6` graphs
    /// (~0.3s with disk-cached cuBLASLt!), and enqueue all remaining batch/prefill graphs to warm
    /// incrementally on idle scheduler ticks *after* the HTTP server is already serving traffic!
    pub fn warmup_real_b1(&mut self) -> Result<()> {
        let pad = self
            .engram_hasher
            .as_ref()
            .map_or(2, |h| h.pad_compressed_id());
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let max_b = self.scratch.max_batch.min(16);
        self.in_warmup = true;
        let warmup_res: Result<()> = (|| {
            // Native graphs launch eagerly once before capture. Complete both
            // passes before accepting requests so graph instantiation cannot
            // stall the first decode step.
            let warmup_passes = if self.gguf_pipeline.is_some() { 2 } else { 1 };
            for _ in 0..warmup_passes {
                let _ = self.forward_real_step(
                    &[ds41::BOS_TOKEN_ID],
                    &[0],
                    &[0],
                    &[[pad, pad, pad]],
                    &[0.0],
                    &[1.0],
                    &mut rng,
                )?;
            }
            if self.dspark.is_some() && max_b >= 6 {
                if self.gguf_pipeline.is_none() {
                    self.dspark_seed_kv(0, 0, 1)?;
                    self.dspark_seed_kv(0, 0, 6)?;
                }
                let _ = self.dspark_draft_5(0, 0, ds41::BOS_TOKEN_ID)?;
                let rows = self.dspark.as_ref().unwrap().greedy_proposals + 1;
                for _ in 0..warmup_passes {
                    let _ = self.forward_real_step(
                        &[ds41::BOS_TOKEN_ID; 6][..rows],
                        &[1, 2, 3, 4, 5, 6][..rows],
                        &[0; 6][..rows],
                        &[[pad, pad, pad]; 6][..rows],
                        &[0.0; 6][..rows],
                        &[1.0; 6][..rows],
                        &mut rng,
                    )?;
                }
            }
            Ok(())
        })();
        self.in_warmup = false;
        warmup_res?;
        self.reset_slot_prefix_blocks(0);

        if self.gguf_pipeline.is_some() {
            // The first admitted sequence starts at position zero and overwrites its KV.
            return Ok(());
        }

        // Queue remaining CUDA graphs & prefill strip cuBLASLt shapes for post-boot idle warming!
        self.idle_warmup_queue.clear();
        if self.dspark.is_some() {
            for &sb in &[2usize, 3, 4, 5, 8, 16] {
                if sb <= max_b {
                    self.idle_warmup_queue
                        .push_back(IdleWarmupTask::DsparkSeed(sb));
                }
            }
        }
        for &wb in &[12usize, 15, 16, 8, 2, 3, 4, 5, 7, 9, 10, 11, 13, 14] {
            if wb <= max_b && !self.real_graphs.contains_key(&wb) {
                self.idle_warmup_queue
                    .push_back(IdleWarmupTask::DecodeGraph(wb));
            }
        }
        for &pb in &[1usize, 2, 4, 8, 16] {
            if pb <= max_b {
                self.idle_warmup_queue
                    .push_back(IdleWarmupTask::PrefillSmallGraph(pb));
            }
        }
        if let Some(max_pm) = self.prefill_scratch.as_ref().map(|p| p.max_m) {
            for &pm in &[8192usize, 4096, 2048, 1024, 512, 256, 128, 64] {
                if pm <= max_pm {
                    self.idle_warmup_queue
                        .push_back(IdleWarmupTask::PrefillLargeStrip(pm));
                }
            }
        }

        self.stream.sync()?;
        if let Some(ref mut ps) = self.prefill_scratch {
            for bank in &mut ps.input_banks {
                bank.in_flight = false;
            }
            ps.input_bank_idx = 0;
            ps.prefetched_engram = None;
        }
        self.flush_pending_win_blocks()?;
        self.prefill_swap_tick = 0;
        self.scratch.d_layer_uva_miss.as_mut_slice().fill(-1);
        self.scratch.d_layer_used_mask.as_mut_slice().fill(0);
        for layer in &mut self.layers {
            layer.uva_miss_hits.fill(0);
            layer.expert_activity.fill(0);
            layer.expert_last_seen.fill(0);
        }
        if let Some(ref mut dsp) = self.dspark {
            for layer in &mut dsp.layers {
                layer.window_kv.zero_async(&self.stream)?;
            }
        }
        self.scratch.window_kv.zero_async(&self.stream)?;
        // Demand-paged mapped compress_kv / index_k are strictly write-before-read from pos=0.
        for buf in &mut self.scratch.comp_kv_state { buf.zero_async(&self.stream)?; }
        for buf in &mut self.scratch.comp_sc_state { buf.zero_async(&self.stream)?; }
        self.stream.sync()?;
        Ok(())
    }

    #[inline]
    pub fn has_pending_idle_warmup(&self) -> bool {
        !self.idle_warmup_queue.is_empty()
    }

    /// Execute ONE deferred post-boot warmup item (~25-40 ms) while the scheduler is idle.
    /// Immediately preemptible between items when any HTTP request arrives.
    pub fn warmup_next_idle_task(&mut self) -> Result<bool> {
        let Some(task) = self.idle_warmup_queue.pop_front() else {
            return Ok(false);
        };
        let pad = self
            .engram_hasher
            .as_ref()
            .map_or(2, |h| h.pad_compressed_id());
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        self.in_warmup = true;
        let res: Result<()> = match task {
            IdleWarmupTask::DsparkSeed(sb) => self.dspark_seed_kv(0, 0, sb),
            IdleWarmupTask::DecodeGraph(wb) => {
                if self.real_graphs.contains_key(&wb) {
                    Ok(())
                } else {
                    let tids = vec![ds41::BOS_TOKEN_ID; wb];
                    let pos: Vec<i32> = (0..wb as i32).collect();
                    let slots = vec![0i32; wb];
                    let hists = vec![[pad, pad, pad]; wb];
                    let temps = vec![0.0f32; wb];
                    let top_ps = vec![1.0f32; wb];
                    self.forward_real_step(&tids, &pos, &slots, &hists, &temps, &top_ps, &mut rng)
                        .map(|_| ())
                }
            }
            IdleWarmupTask::PrefillSmallGraph(pb) => {
                if self.real_prefill_graphs.contains_key(&pb) {
                    Ok(())
                } else {
                    let tids = vec![ds41::BOS_TOKEN_ID; pb];
                    let pos: Vec<i32> = (0..pb as i32).collect();
                    let slots = vec![0i32; pb];
                    let hists = vec![[pad, pad, pad]; pb];
                    self.forward_real_prefill_step(&tids, &pos, &slots, &hists)
                }
            }
            IdleWarmupTask::PrefillLargeStrip(pm) => {
                let tids = vec![ds41::BOS_TOKEN_ID; pm];
                self.forward_real_prefill_large(
                    0,
                    0,
                    &tids,
                    None,
                    [pad, pad, pad],
                    0.0,
                    1.0,
                    true,
                    pm,
                    None,
                    None,
                    &mut rng,
                )
                .map(|_| ())
            }
        };
        self.in_warmup = false;
        self.flush_async_prefill()?;
        self.reset_slot_prefix_blocks(0);
        self.scratch.d_layer_uva_miss.as_mut_slice().fill(-1);
        self.scratch.d_layer_used_mask.as_mut_slice().fill(0);
        res?;
        Ok(true)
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
            layer.wq_a_kv.project(
                self.scratch.h_norm.as_ptr(),
                self.scratch.qr.as_mut_ptr(),
                b as i32,
                s,
            )
        );
        time_op!(
            "wq_b_lt",
            layer.wq_b.project_normalized(
                self.scratch.qr.as_ptr(),
                (ds41::Q_LORA_RANK + ds41::HEAD_DIM) as i32,
                layer.q_norm.as_ptr(),
                self.scratch.qr_norm.as_mut_ptr(),
                self.scratch.q.as_mut_ptr(),
                b as i32,
                ds41::RMS_NORM_EPS,
                None,
                s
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
            layer.wo_a.project_grouped(
                self.scratch.attn_out.as_ptr(),
                self.scratch.o_lora.as_mut_ptr(),
                b as i32,
                s,
            )
        );
        time_op!(
            "wo_b_lt",
            layer.wo_b.project(
                self.scratch.o_lora.as_ptr(),
                self.scratch.sub_out.as_mut_ptr(),
                b as i32,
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
            layer.shared_w13.project(
                self.scratch.h_norm.as_ptr(),
                self.scratch.ffn_gate.as_mut_ptr(),
                b as i32,
                s,
            )
        );
        time_op!(
            "shared_swiglu",
            ffi::ds_swiglu_stacked_bf16(
                self.scratch.ffn_gate.as_ptr(),
                self.scratch.ffn_act.as_mut_ptr(),
                b as i32,
                ds41::MOE_INTERMEDIATE_SIZE as i32,
                ds41::SWIGLU_LIMIT,
                s,
            )
        );
        time_op!(
            "shared_w2_lt",
            layer.shared_w2.project(
                self.scratch.ffn_act.as_ptr(),
                self.scratch.sub_out.as_mut_ptr(),
                b as i32,
                s,
            )
        );
        if let Some(experts) = &layer.gguf_experts {
            self.stream.sync()?;
            let start = Instant::now();
            for _ in 0..iters {
                experts.run(
                    &self.scratch,
                    b,
                    ds41::NUM_EXPERTS_PER_TOK,
                    None,
                    None,
                    &self.stream,
                )?;
            }
            self.stream.sync()?;
            out.push((
                "moe_routed_gguf",
                start.elapsed().as_secs_f64() * 1e6 / iters as f64,
            ));
        } else {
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
        }

        Ok(out)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draft_mxfp4_unpack_keeps_the_checkpoint_nibbles_and_scale() {
        let block = [
            127, 0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe, 0xef, 0xcd, 0xab, 0x89, 0x67,
            0x45, 0x23, 0x01,
        ];
        let mut weights = [0; 16];
        let mut scales = [0];
        unpack_mxfp4(&block, &mut weights, &mut scales);
        assert_eq!(scales, [127]);
        for i in 0..32 {
            let ggml_nibble = (block[1 + i % 16] >> (4 * (i / 16))) & 15;
            let cuda_nibble = (weights[i / 2] >> (4 * (i % 2))) & 15;
            assert_eq!(ggml_nibble, cuda_nibble);
        }
    }

    #[test]
    fn maya_checkpoint_reads_norm_and_q6k_engram_without_cuda() -> Result<()> {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(ds_config::DEFAULT_MODEL_DIR);
        if !dir.exists() {
            return Ok(());
        }
        let store = GgufWeightStore::open(dir, ds_config::hw::DEFAULT_HOT_EXPERTS_PER_LAYER)?;
        let norm = bf16_values(&store, "norm.weight")?;
        assert_eq!(norm.len(), ds41::HIDDEN_SIZE);
        assert!(norm.iter().all(|&bits| bf16::from_bits(bits).is_finite()));

        let hasher = EngramHasher::from_model_dir(store.model_dir())?;
        let tables = EngramTables::from_store(&store)?;
        let token = [ds41::BOS_TOKEN_ID];
        let histories = [[hasher.pad_compressed_id(); 3]];
        let mut values = vec![bf16::ZERO; ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM];
        for (layer, table) in tables.tables.iter().enumerate() {
            assert_eq!(table.format(), ds_engram::EngramFormat::Q6K);
            hasher.hash_and_gather_table_bf16(layer, &token, &histories, table, &mut values)?;
            assert!(values.iter().all(|x| x.is_finite()));
            assert!(values.iter().any(|&x| x != bf16::ZERO));
        }
        Ok(())
    }

    #[test]
    fn rig_layer_zero_probe_dispatches_native_experts() -> Result<()> {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(ds_config::DEFAULT_MODEL_DIR);
        let store = GgufWeightStore::open(dir, 12)?;
        let mut runner = RigModelRunner::load_single_layer_probe(&store, 1)?;
        let breakdown = runner.profile_layer0(1)?;
        assert!(
            breakdown
                .iter()
                .any(|&(op, elapsed)| op == "moe_routed_gguf" && elapsed > 0.0)
        );
        Ok(())
    }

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
            let toks = sample_batch_logits(&logits, vocab, &temps, &top_ps, &mut rng).unwrap();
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
            let tok = sample_top_p(&equal_256, 1.0, 0.001, &mut rng).unwrap();
            assert_eq!(tok, 0, "top_p=0.001 over 256 equal logits must keep only token 0");
        }

        // 2. With 512 equal logits, top_p = 1.0 must sample across the full distribution (>= 256 included).
        let equal_512 = vec![0.0f32; 512];
        let mut saw_upper_half = false;
        let mut saw_lower_half = false;
        for _ in 0..128 {
            let tok = sample_top_p(&equal_512, 1.0, 1.0, &mut rng).unwrap();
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
    fn sample_batch_logits_rejects_all_non_finite_rows() {
        let mut rng = 0x1234u64;
        let all_nan = [f32::NAN; 4];
        assert!(sample_batch_logits(&all_nan, 4, &[0.0], &[1.0], &mut rng).is_err());
        assert!(sample_batch_logits(&all_nan, 4, &[1.0], &[0.9], &mut rng).is_err());
        let all_neg_inf = [f32::NEG_INFINITY; 4];
        assert!(sample_batch_logits(&all_neg_inf, 4, &[0.0], &[1.0], &mut rng).is_err());
        assert!(sample_batch_logits(&all_neg_inf, 4, &[1.0], &[1.0], &mut rng).is_err());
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
        let mut win_tag = [0u8; WIN];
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
                let comp_len_r2 = pos.div_ceil(2).min(MAX_COMP);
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
            RIG_ACTUAL_MAX_CONTEXT_TOKENS,
        )
        .expect("n_tokens=64 with max_batch=64 must pass");
        validate_forward_step_inputs(
            &tids64,
            &pos64,
            MAX_RUNNER_TOKENS,
            RIG_ACTUAL_MAX_CONTEXT_TOKENS,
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
                RIG_ACTUAL_MAX_CONTEXT_TOKENS,
            )
            .is_err()
        );
        assert!(validate_forward_step_inputs(&[], &[], 8, RIG_ACTUAL_MAX_CONTEXT_TOKENS).is_err());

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
            RIG_ACTUAL_MAX_CONTEXT_TOKENS,
        )
        .unwrap_err();
        assert!(err65.to_string().contains("64"));
        assert!(
            validate_forward_step_inputs(&tids65, &pos65, 128, RIG_ACTUAL_MAX_CONTEXT_TOKENS)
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
                RIG_ACTUAL_MAX_CONTEXT_TOKENS,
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
                RIG_ACTUAL_MAX_CONTEXT_TOKENS,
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
                RIG_ACTUAL_MAX_CONTEXT_TOKENS,
            )
            .is_err()
        );

        // pos boundaries: 1_048_575 ok, 1_048_576 and -1 rejected
        validate_forward_real_step_inputs(
            &[1],
            &[(RIG_ACTUAL_MAX_CONTEXT_TOKENS - 1) as i32],
            &[0],
            &[[2; 3]],
            &[0.0],
            &[1.0],
            4,
            RIG_ACTUAL_MAX_CONTEXT_TOKENS,
        )
        .expect("pos=1_048_575 must pass");
        assert!(
            validate_forward_real_step_inputs(
                &[1],
                &[RIG_ACTUAL_MAX_CONTEXT_TOKENS as i32],
                &[0],
                &[[2; 3]],
                &[0.0],
                &[1.0],
                4,
                RIG_ACTUAL_MAX_CONTEXT_TOKENS,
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
                RIG_ACTUAL_MAX_CONTEXT_TOKENS,
            )
            .is_err()
        );

        // token_id >= VOCAB_SIZE (including u32::MAX sentinel) rejected before CUDA
        for bad_tok in [ds41::VOCAB_SIZE as u32, u32::MAX] {
            assert!(
                validate_forward_step_inputs(&[bad_tok], &[0], 4, RIG_ACTUAL_MAX_CONTEXT_TOKENS,)
                    .is_err()
            );
            assert!(
                validate_forward_real_step_inputs(
                    &[bad_tok],
                    &[0],
                    &[0],
                    &[[2; 3]],
                    &[0.0],
                    &[1.0],
                    4,
                    RIG_ACTUAL_MAX_CONTEXT_TOKENS,
                )
                .is_err()
            );
        }
    }

    #[test]
    fn prefill_dspark_seed_window_skips_early_chunks_and_covers_tail_ring() {
        // Short prompt (<= 257 tokens): every chunk must seed DSpark.
        assert!(prefill_chunk_needs_dspark_seed(0, 16, 64, None));
        assert!(prefill_chunk_needs_dspark_seed(0, 16, 256, Some(255)));

        // Long 16,000-token prompt with default snapshot target = plen - 1 = 15,999:
        // tail ring covers [15,743 .. 16,000).
        let plen = 16_000;
        let target = Some(plen - 1);
        assert!(!prefill_chunk_needs_dspark_seed(0, 16, plen, target));
        assert!(!prefill_chunk_needs_dspark_seed(8_000, 16, plen, target));
        assert!(!prefill_chunk_needs_dspark_seed(15_712, 16, plen, target)); // ends 15_728 <= 15_743
        assert!(prefill_chunk_needs_dspark_seed(15_728, 16, plen, target)); // ends 15_744 > 15_743 (includes 15_743!)
        assert!(prefill_chunk_needs_dspark_seed(15_984, 16, plen, target)); // final chunk

        // Explicit earlier shared-prefix snapshot target at 4,096:
        // seeds [3,840 .. 4,096) in addition to final tail [15,743 .. 16,000).
        assert!(!prefill_chunk_needs_dspark_seed(3_824, 16, plen, Some(4_096)));
        assert!(prefill_chunk_needs_dspark_seed(3_840, 16, plen, Some(4_096)));
        assert!(prefill_chunk_needs_dspark_seed(4_080, 16, plen, Some(4_096)));
        assert!(!prefill_chunk_needs_dspark_seed(4_096, 16, plen, Some(4_096)));

        // WindowBlock capture predicate: skips unseeded early blocks, enables seeded tail blocks.
        assert!(!prefill_block_has_dspark_seed(128, plen, target, 0, false));
        assert!(!prefill_block_has_dspark_seed(15_744, plen, target, 0, false)); // starts 15_616 < 15_743
        assert!(prefill_block_has_dspark_seed(15_872, plen, target, 0, false)); // starts 15_744 >= 15_743
        // Unsynced partial cache hit spanning a block boundary must not capture stale mtp_window_kv.
        assert!(!prefill_block_has_dspark_seed(256, 300, Some(299), 150, false));
        assert!(prefill_block_has_dspark_seed(256, 300, Some(299), 150, true));
    }

    #[test]
    #[ignore = "requires a 4K or 16K retrieval fixture and an idle four-GPU rig"]
    fn rig_four_chunk_prefill_matches_serial_logits() -> Result<()> {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let dir = root.join(ds_config::DEFAULT_MODEL_DIR);
        let store = Arc::new(GgufWeightStore::open(
            &dir,
            ds_config::hw::DEFAULT_HOT_EXPERTS_PER_LAYER,
        )?);
        let tokenizer = ds_frontend::DeepSeekTokenizer::from_model_dir(&dir)?;
        let fixture = std::fs::read_to_string(std::env::var("DS_GGUF_PREFILL_PARITY_FIXTURE")?)?;
        use ds_frontend::template::{ASSISTANT_TOKEN, BOS_TOKEN, THINK_END, USER_TOKEN};
        let prompt = format!("{BOS_TOKEN}{USER_TOKEN}{fixture}{ASSISTANT_TOKEN}{THINK_END}");
        let tokens = tokenizer.encode(&prompt)?;
        assert!(matches!(tokens.len(), 4096 | 16384));
        let mut runner = RigModelRunner::load_full_with_engram(store, None, 8, |_| {})?;
        let layout = runner
            .gguf_pipeline
            .as_ref()
            .context("missing GGUF pipeline")?
            .prefill;
        let stage_rows = layout.segment_rows(tokens.len());
        assert_eq!(stage_rows, 1024);
        assert!(layout.chunks >= 4);
        let hasher = runner
            .engram_hasher
            .as_ref()
            .context("missing Engram hasher")?;
        let mut history = [hasher.pad_compressed_id(); 3];
        let histories: Vec<_> = tokens
            .iter()
            .map(|&token| {
                let input = history;
                history = [history[1], history[2], hasher.compress_id(token)];
                input
            })
            .collect();
        assert!(tokens.len() <= layout.batch_rows());
        let positions: Vec<i32> = (0..tokens.len() as i32).collect();
        // The reference reads mapped experts with the same static placement.
        // Save both staging options so the rolling pass uses the tested mode.
        let pipeline = runner
            .gguf_pipeline
            .as_mut()
            .context("missing GGUF pipeline")?;
        let mut transfers = std::array::from_fn::<_, { ds_config::hw::NUM_GPUS }, _>(|gpu| {
            let stage = &mut pipeline.gpus[gpu];
            (stage.cold_expert_slabs.take(), stage.prefill_dma.take())
        });
        let read_logits = |runner: &RigModelRunner| -> Result<Vec<f32>> {
            let gpu = ds_config::hw::NUM_GPUS - 1;
            let last = &runner
                .gguf_pipeline
                .as_ref()
                .context("missing GGUF pipeline")?
                .gpus[gpu];
            runner.device.set_device(gpu)?;
            let mut logits = vec![0.0; ds41::VOCAB_SIZE];
            last.scratch
                .logits
                .copy_prefix_to_host(&mut logits, &last.stream)?;
            runner.device.set_device(0)?;
            Ok(logits)
        };
        let end_block = (tokens.len() - 1) / PREFIX_WIN_BLOCK;
        for first in (0..tokens.len()).step_by(stage_rows) {
            let end = first + stage_rows;
            let range = first..end;
            let mut rng = [0];
            runner.forward_gguf_rows(
                &tokens[range.clone()],
                &positions[range.clone()],
                &vec![0; stage_rows],
                &histories[range],
                (end == tokens.len()).then_some(GgufSampling {
                    first_row: stage_rows - 1,
                    temperatures: &[0.0],
                    top_ps: &[1.0],
                    rng_states: &mut rng,
                }),
                None,
                GgufForwardPass::Prefill {
                    seed_draft: false,
                    capture: None,
                },
            )?;
            let first_block = first / PREFIX_WIN_BLOCK;
            for block in first_block..(end / PREFIX_WIN_BLOCK).min(end_block) {
                runner.capture_prefill_window_block(0, (block + 1) * PREFIX_WIN_BLOCK, false)?;
            }
        }
        runner.flush_pending_win_blocks()?;
        let serial = read_logits(&runner)?;
        let pipeline = runner
            .gguf_pipeline
            .as_mut()
            .context("missing GGUF pipeline")?;
        for (stage, (slabs, dma)) in pipeline.gpus.iter_mut().zip(&mut transfers) {
            stage.cold_expert_slabs = slabs.take();
            stage.prefill_dma = dma.take();
        }
        if pipeline.prefill.wave_chunks > 1 && tokens.len() == 4096 {
            // Use two waves so a stage receives a new wave while sending its
            // previous results. One wave misses that handoff interleaving.
            pipeline.prefill.wave_chunks = 2;
            pipeline.prefill.chunks = 1;
        }
        let capture = PrefillWindowCapture {
            slot: 1,
            first_block: 0,
            end_block,
            start_pos: 0,
        };
        runner.forward_gguf_rows(
            &tokens,
            &positions,
            &vec![1; tokens.len()],
            &histories,
            Some(GgufSampling {
                first_row: tokens.len() - 1,
                temperatures: &[0.0],
                top_ps: &[1.0],
                rng_states: &mut [0],
            }),
            None,
            GgufForwardPass::Prefill {
                seed_draft: false,
                capture: Some(capture),
            },
        )?;
        runner.finish_rolling_window_capture(capture, None)?;
        assert_eq!(runner.slot_win_blocks[0].len(), end_block);
        assert_eq!(runner.slot_win_blocks[1].len(), end_block);
        for (index, (expected, actual)) in runner.slot_win_blocks[0]
            .iter()
            .zip(&runner.slot_win_blocks[1])
            .enumerate()
        {
            assert!(
                expected.window_kv == actual.window_kv,
                "rolling prefix block {index} differs"
            );
        }
        eprintln!("{end_block} captured prefix blocks match across ring wraps");
        let pipelined = read_logits(&runner)?;
        assert!(
            serial
                .iter()
                .chain(&pipelined)
                .all(|logit| logit.is_finite())
        );
        let max_abs = serial
            .iter()
            .zip(&pipelined)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        eprintln!(
            "{}-token serial vs four-stage prefill max absolute logit error = {max_abs:.9}",
            tokens.len(),
        );
        let rms = |values: &[f32]| {
            (values
                .iter()
                .map(|&value| f64::from(value).powi(2))
                .sum::<f64>()
                / values.len() as f64)
                .sqrt()
        };
        let errors: Vec<_> = serial.iter().zip(&pipelined).map(|(a, b)| a - b).collect();
        eprintln!("relative logit RMS = {:.9}", rms(&errors) / rms(&serial));
        if let Some(path) = std::env::var_os("DS_GGUF_PREFILL_PARITY_LOGITS") {
            let values: Vec<_> = serial
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect();
            std::fs::write(path, values)?;
        }
        assert_eq!(max_abs, 0.0);
        assert_eq!(argmax_logits(&serial)?, argmax_logits(&pipelined)?);
        Ok(())
    }

    #[test]
    fn prefill_segments_keep_the_dspark_tail_and_fit_stage_scratch() {
        for stage_rows in [256, 512, 1024, 2048, 4096] {
            let layout = GgufPrefillLayout {
                stage_rows,
                chunks: 4,
                wave_chunks: 1,
                adaptive: false,
            };
            for rows in [stage_rows + 1, 4 * stage_rows - 1, 4 * stage_rows] {
                let segments = layout.segments(rows);
                assert_eq!(segments.first().map(|range| range.start), Some(0));
                assert_eq!(segments.last().map(|range| range.end), Some(rows));
                assert!(
                    segments
                        .last()
                        .is_some_and(|range| range.len() >= WINDOW_RING_CAP)
                );
                assert!(
                    segments
                        .iter()
                        .all(|range| !range.is_empty() && range.len() <= stage_rows)
                );
                assert!(segments.windows(2).all(|pair| pair[0].end == pair[1].start));
            }
        }
        let adaptive = GgufPrefillLayout {
            stage_rows: 4096,
            chunks: 4,
            wave_chunks: 1,
            adaptive: true,
        };
        for (rows, segment_rows) in [(4096, 1024), (8192, 2048), (16384, 4096)] {
            let segments = adaptive.segments(rows);
            assert_eq!(segments.len(), 4);
            assert!(segments.iter().all(|range| range.len() == segment_rows));
        }
    }

    #[test]
    fn restoring_backbone_tail_does_not_accept_overwritten_dspark_positions() {
        let snapshot_len = 512;
        assert!(window_snapshot_covers(
            350,
            snapshot_len,
            GGUF_WINDOW_RING_CAP
        ));
        assert!(!window_snapshot_covers(350, snapshot_len, WINDOW_RING_CAP));
        assert!(window_snapshot_covers(384, snapshot_len, WINDOW_RING_CAP));
    }

    #[test]
    fn prefill_window_block_and_dspark_seed_planning() {
        // Full 512-token chunk starting at 0 captures blocks 0, 1, 2, 3 when prompt_len > 512.
        assert_eq!(
            prefill_completed_window_blocks(0, 0, 512, 1000, MAX_PREFIX_WIN_BLOCKS_PER_SNAP),
            vec![0, 1, 2, 3]
        );
        // When end_pos == prompt_len (512), block 3 ends AT prompt_len so only 0, 1, 2 are captured
        // (matching `new_pos < plen` in capture_prefill_window_block).
        assert_eq!(
            prefill_completed_window_blocks(0, 0, 512, 512, MAX_PREFIX_WIN_BLOCKS_PER_SNAP),
            vec![0, 1, 2]
        );
        // Partial-prefix restore at even pos 15642 (existing_blocks = 122), chunk k = 256 -> [15642..15898).
        // Block 122 covers [15616..15744) (starts only 26 tokens before start_pos <= 128!) and 123 covers [15744..15872).
        assert_eq!(
            prefill_completed_window_blocks(122, 15642, 256, 16000, MAX_PREFIX_WIN_BLOCKS_PER_SNAP),
            vec![122, 123]
        );
        // Past MAX_PREFIX_WIN_BLOCKS_PER_SNAP (1024 blocks = 131,072 tokens), no more WindowBlocks captured.
        assert_eq!(
            prefill_completed_window_blocks(
                MAX_PREFIX_WIN_BLOCKS_PER_SNAP,
                MAX_PREFIX_WIN_BLOCKS_PER_SNAP * PREFIX_WIN_BLOCK,
                512,
                MAX_PREFIX_WIN_BLOCKS_PER_SNAP * PREFIX_WIN_BLOCK + 8192,
                MAX_PREFIX_WIN_BLOCKS_PER_SNAP
            ),
            Vec::<usize>::new()
        );

        // DSpark seed is skipped in the middle of a 64k prompt past 32k without pending blocks,
        // enabled when capturing blocks, approaching target, or within last WINDOW_RING_CAP=256 tokens.
        assert!(!prefill_needs_dspark_seed(40000, 512, 63189, Some(63188), false, false));
        assert!(prefill_needs_dspark_seed(0, 512, 63189, Some(63188), false, true));
        assert!(prefill_needs_dspark_seed(62464, 512, 63189, Some(63188), false, false));
        assert!(prefill_needs_dspark_seed(15000, 512, 63189, Some(15600), false, false));
        assert!(prefill_needs_dspark_seed(62677, 512, 63189, None, true, false));
    }

    #[test]
    fn prefill_m8192_ring_aliases_and_strip_decomposition_invariants() {
        assert_eq!(PREFILL_MAX_M, 8192);
        assert_eq!(PREFILL_ATTN_STRIP_M, 8192);
        assert_eq!(PREFILL_DSPARK_TAIL_M, 512);
        assert_eq!(EXP_STRIDE, 18_800_640);
        // Rolling ring must hold prior SLIDING_WINDOW (128) + PREFILL_ATTN_STRIP_M (512) with zero
        // wraparound within any strip, and be an exact multiple of 128 (WindowBlock) and 256 (WINDOW_RING_CAP).
        assert!(PREFILL_WIN_RING >= ds41::SLIDING_WINDOW + PREFILL_ATTN_STRIP_M);
        assert_eq!(PREFILL_WIN_RING % PREFIX_WIN_BLOCK, 0);
        assert_eq!(PREFILL_WIN_RING % WINDOW_RING_CAP, 0);
        assert_eq!(MAX_WIN_BOUNCE_SLOTS, 64);
        assert_eq!(MAX_MTP_BOUNCE_SLOTS, 4);

        // Non-overlapping alias checks:
        // 1) h_hc holds moe_a_f16 + moe_act_f16 during routed MoE
        let hc_elems = PREFILL_MAX_M * ds41::HC_MULT * ds41::HIDDEN_SIZE;
        let moe_alias_elems =
            PREFILL_MAX_M * ds41::HIDDEN_SIZE + PREFILL_MAX_M * ds41::NUM_EXPERTS_PER_TOK * ds41::MOE_INTERMEDIATE_SIZE;
        assert!(moe_alias_elems <= hc_elems);
        // 2) cand_blocks (L20..L36) holds dspark_main_hidden (L37..L39)
        let cand_bytes = PREFILL_MAX_M * ds41::CANDIDATE_TOPK_BLOCKS * std::mem::size_of::<i32>();
        let dspark_bytes = PREFILL_DSPARK_TAIL_M * 3 * ds41::HIDDEN_SIZE * std::mem::size_of::<u16>();
        assert!(dspark_bytes <= cand_bytes);
        // 3) cuBLASLt M=8192 activation & swizzled scale factor buffer bounds
        let max_act_fp8 = PREFILL_ATTN_STRIP_M * (ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM);
        assert!(max_act_fp8 <= 8192 * 32768);
        let max_act_fp8_aux = PREFILL_ATTN_STRIP_M * ds41::HIDDEN_SIZE;
        assert!(max_act_fp8_aux <= 8192 * 8192);
        let pad_m = PREFILL_ATTN_STRIP_M.div_ceil(128) * 128;
        let wo_a_group_k_blks = (ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM / ds41::O_GROUPS) / 32;
        let wo_a_pad_k = wo_a_group_k_blks.div_ceil(4) * 4;
        assert!(ds41::O_GROUPS * pad_m * wo_a_pad_k <= 16 * 1024 * 1024);
        let engram_k_blks = (ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM) / 32;
        let engram_pad_k = engram_k_blks.div_ceil(4) * 4;
        assert!(pad_m * engram_pad_k <= 16 * 1024 * 1024);
        let engram_out_elems = PREFILL_ATTN_STRIP_M * (ds41::HC_MULT + 1) * ds41::HIDDEN_SIZE;
        let q_out_elems = PREFILL_ATTN_STRIP_M * ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM;
        assert!(engram_out_elems <= q_out_elems);

        // 8192-token chunk captures 64 consecutive 128-token WindowBlocks cleanly, and per-strip
        // rolling capture partitions all 64 blocks with every block captured exactly once!
        let blocks =
            prefill_completed_window_blocks(0, 0, 8192, 16000, MAX_PREFIX_WIN_BLOCKS_PER_SNAP);
        assert_eq!(blocks, (0..64).collect::<Vec<_>>());
        let mut captured = Vec::new();
        let mut so = 0usize;
        while so < 8192 {
            let sub = prefill_strip_pow2(8192 - so, PREFILL_ATTN_STRIP_M);
            let strip_start = so;
            let strip_end = so + sub;
            for &b_idx in &blocks {
                let b_end = (b_idx + 1) * PREFIX_WIN_BLOCK;
                if b_end > strip_start && b_end <= strip_end {
                    captured.push(b_idx);
                }
            }
            so += sub;
        }
        assert_eq!(captured, blocks);

        // Strip decomposition of arbitrary multiple-of-64 chunks only yields power-of-2 strips <= PREFILL_ATTN_STRIP_M (8192)!
        for &k in &[64usize, 128, 192, 512, 1024, 1408, 1728, 2048, 3456, 3776, 4096, 8192] {
            let mut so = 0usize;
            while so < k {
                let sub = prefill_strip_pow2(k - so, PREFILL_ATTN_STRIP_M);
                assert!(
                    matches!(sub, 64 | 128 | 256 | 512 | 1024 | 2048 | 4096 | 8192),
                    "unexpected strip {sub} for k={k}"
                );
                so += sub;
            }
            assert_eq!(so, k);
        }
    }

    #[test]
    fn prefill_indexer_compact_stride_and_batch_planning() {
        let score_cap = 16 * 1_048_576; // 64 MiB existing idx_score_scratch
        let cand_cap = 16 * (1_048_576 / 8); // 8 MiB existing cand_block_scores
        // 8k prompt (~16k tokens): full 512-token strip fits in 1 launch across all modes!
        for &(mode, ratio, max_clen) in &[(0, 2, 524_288), (1, 1, 1_048_576), (2, 1, 1_048_576)] {
            let (ss, cs, b) =
                prefill_indexer_compact_plan(16_000, 512, ratio, max_clen, mode, score_cap, cand_cap);
            assert_eq!(b, 512);
            assert!(b * ss <= score_cap);
            if mode == 1 {
                assert!(b * cs <= cand_cap);
            }
        }
        // 32k prompt (~63.2k tokens): L2/8/14 (512), L20 (256 = exact 2 launches), L24..36 (512)!
        let (ss0, _, b0) = prefill_indexer_compact_plan(63_200, 512, 2, 524_288, 0, score_cap, cand_cap);
        assert_eq!(b0, 512);
        assert!(b0 * ss0 <= score_cap);
        let (ss1, cs1, b1) = prefill_indexer_compact_plan(63_200, 512, 1, 1_048_576, 1, score_cap, cand_cap);
        assert_eq!(b1, 256);
        assert!(b1 * ss1 <= score_cap && b1 * cs1 <= cand_cap);
        let (ss2, _, b2) = prefill_indexer_compact_plan(63_200, 512, 1, 1_048_576, 2, score_cap, cand_cap);
        assert_eq!(b2, 512);
        assert_eq!(ss2, 16_384);
        assert!(b2 * ss2 <= score_cap);
        // Full 1M context (1,048,575): scales cleanly down to 16 on L20, 32 on L2/8/14, 512 on L24..36!
        let (ss_1m, cs_1m, b_1m) =
            prefill_indexer_compact_plan(1_048_575, 512, 1, 1_048_576, 1, score_cap, cand_cap);
        assert_eq!(b_1m, 16);
        assert!(b_1m * ss_1m <= score_cap && b_1m * cs_1m <= cand_cap);
        let (_, _, b_1m_c2) =
            prefill_indexer_compact_plan(1_048_575, 512, 1, 1_048_576, 2, score_cap, cand_cap);
        assert_eq!(b_1m_c2, 512);
    }

    #[test]
    fn bulk_index_mirrors_cover_remote_sources_through_the_last_position() {
        let layout = GgufPrefillLayout {
            stage_rows: 1024,
            chunks: 16,
            wave_chunks: 1,
            adaptive: false,
        };
        let lens = [524_288, 524_288, 524_288, 1_048_576];
        let gpus = [0, 1, 2, 3];
        assert_eq!(
            gpus.map(|gpu| layout.index_mirror_rows(gpu, Some(&lens))),
            [0, 0, 0, 1_048_576]
        );
        assert_eq!(
            gpus.map(|gpu| layout.index_mirror_rows(gpu, None)),
            [65_536, 65_536, 131_072, 131_072]
        );
        let single_chunk = GgufPrefillLayout {
            chunks: 1,
            ..layout
        };
        assert_eq!(single_chunk.index_mirror_rows(3, Some(&lens)), 0);
    }

    #[test]
    fn everystate_conform_gguf_prefill_handoff() -> Result<()> {
        use std::io::Write as _;

        const GPUS: usize = ds_config::hw::NUM_GPUS;
        const CHUNKS: usize = 4;
        let mut produced = [0; GPUS];
        let mut received = [0; GPUS];
        let mut captured = [0; GPUS];
        let mut engram_ready = [0; 2];
        let path = std::env::temp_dir().join(format!(
            "ds-gguf-prefill-handoff-{}.jsonl",
            std::process::id()
        ));
        let mut trace = std::fs::File::create(&path)?;
        let mut write_state = |produced, received, captured, engram_ready| {
            writeln!(
                trace,
                r#"{{"state":{{"produced":{produced:?},"received":{received:?},"captured":{captured:?},"engramReady":{engram_ready:?}}}}}"#
            )
        };
        write_state(produced, received, captured, engram_ready)?;
        for wave in 0..GPUS + CHUNKS - 1 {
            if wave < CHUNKS {
                for layer in 0..engram_ready.len() {
                    engram_ready[layer] += 1;
                    write_state(produced, received, captured, engram_ready)?;
                }
            }
            for gpu in (1..GPUS).rev() {
                if let Some(chunk) = prefill_chunk_for_stage(wave, gpu, CHUNKS) {
                    received[gpu] = chunk + 1;
                    write_state(produced, received, captured, engram_ready)?;
                }
            }
            for gpu in 0..GPUS {
                if let Some(chunk) = prefill_chunk_for_stage(wave, gpu, CHUNKS) {
                    produced[gpu] = chunk + 1;
                    write_state(produced, received, captured, engram_ready)?;
                    captured[gpu] = chunk + 1;
                    write_state(produced, received, captured, engram_ready)?;
                }
            }
        }
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../specs");
        let output = std::process::Command::new("everystate")
            .arg("conform")
            .arg("-config")
            .arg(root.join("GgufPrefillHandoff.cfg"))
            .arg("-trace")
            .arg(&path)
            .arg(root.join("GgufPrefillHandoff.tla"))
            .output();
        std::fs::remove_file(path)?;
        let output = output?;
        ensure!(
            output.status.success(),
            "GgufPrefillHandoff trace diverged: {} {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
        Ok(())
    }

    #[test]
    fn everystate_conform_completed_prompt_logits() -> Result<()> {
        use std::io::Write;

        let specs = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../specs");
        let path =
            std::env::temp_dir().join(format!("ds-prompt-logits-{}.jsonl", std::process::id()));
        let mut trace = std::fs::File::create(&path)?;
        let mut state = |saved: &[u32],
                         draw: u32,
                         requested: &[u32],
                         sampled_from: &[u32],
                         needs_draft: bool,
                         seeded: bool,
                         draft_from: &[u32],
                         room: bool,
                         copied: bool| {
            writeln!(
                trace,
                r#"{{"state":{{"saved":{saved:?},"lastDraw":{draw},"requested":{requested:?},"draw":{draw},"sampledFrom":{sampled_from:?},"sampledDraw":{draw},"needsDraft":{needs_draft},"savedDraft":{seeded},"draftFrom":{draft_from:?},"room":{room},"copied":{copied}}}}}"#
            )
        };
        state(&[], 0, &[], &[], false, false, &[], false, false)?;
        let mut saved: &[u32] = &[];
        let mut row: Option<&[f32]> = None;
        let mut seeded = false;
        let a: &[u32] = &[1, 2];
        let b: &[u32] = &[1, 3];
        let longer: &[u32] = &[1, 2, 3];
        for (key, draw, needs_draft, expected_hit, available) in [
            (a, 0, false, false, 2),
            (a, 0, false, false, 10),
            (a, 1, false, true, 10),
            (a, 0, true, false, 10),
            (a, 1, true, true, 10),
            (longer, 0, true, false, 10),
            (a, 0, false, false, 10),
            (b, 1, true, false, 10),
        ] {
            let hit = completed_prompt_logits(saved, row, key, needs_draft, seeded).is_some();
            assert_eq!(hit, expected_hit);
            let sampled_from = if hit { saved } else { key };
            let room = prefix_budget::prefix_copy_budget(available, 3) >= 1;
            let copied = !hit && room;
            if copied {
                saved = key;
                row = Some(&[1.0, -1.0]);
                seeded = needs_draft;
            }
            let draft_from = if needs_draft { sampled_from } else { &[] };
            state(
                saved,
                draw,
                key,
                sampled_from,
                needs_draft,
                seeded,
                draft_from,
                room,
                copied,
            )?;
        }
        drop(trace);
        let output = std::process::Command::new("everystate")
            .arg("conform")
            .arg("-config")
            .arg(specs.join("PromptLogits.cfg"))
            .arg("-trace")
            .arg(&path)
            .arg(specs.join("PromptLogits.tla"))
            .output();
        std::fs::remove_file(path)?;
        let output = output?;
        ensure!(
            output.status.success(),
            "PromptLogits trace diverged: {} {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        Ok(())
    }

    #[test]
    fn everystate_conform_gguf_prefill_kv() -> Result<()> {
        use std::io::Write as _;

        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../specs");
        let path =
            std::env::temp_dir().join(format!("ds-gguf-prefill-kv-{}.jsonl", std::process::id()));
        let mut trace = std::fs::File::create(&path)?;
        let mut write_state = |published, copied, consumed| {
            writeln!(
                trace,
                r#"{{"state":{{"published":{published},"copied":{copied},"consumed":{consumed}}}}}"#
            )
        };
        write_state(0, 0, 0)?;
        for previous in 0..3 {
            let view = previous + 1;
            write_state(view, previous, previous)?;
            write_state(view, view, previous)?;
            write_state(view, view, view)?;
        }
        let output = std::process::Command::new("everystate")
            .arg("conform")
            .arg("-config")
            .arg(root.join("GgufPrefillKv.cfg"))
            .arg("-trace")
            .arg(&path)
            .arg(root.join("GgufPrefillKv.tla"))
            .output();
        std::fs::remove_file(path)?;
        let output = output?;
        ensure!(
            output.status.success(),
            "GgufPrefillKv trace diverged: {} {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
        Ok(())
    }

    #[test]
    fn everystate_conform_gguf_gpu_expert_stage() -> Result<()> {
        use std::io::Write as _;

        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../specs");
        let path = std::env::temp_dir().join(format!(
            "ds-gguf-gpu-expert-stage-{}.jsonl",
            std::process::id()
        ));
        let mut trace = std::fs::File::create(&path)?;
        let mut write_state = |routed, staged, gate, down| {
            writeln!(
                trace,
                r#"{{"state":{{"routed":{routed},"staged":{staged},"gate":{gate},"down":{down}}}}}"#
            )
        };
        write_state(0, 0, 0, 0)?;
        // Each layer's route plan, copy, gate/up and down kernels use one stream.
        for previous in 0..3 {
            let layer = previous + 1;
            write_state(layer, previous, previous, previous)?;
            write_state(layer, layer, previous, previous)?;
            write_state(layer, layer, layer, previous)?;
            write_state(layer, layer, layer, layer)?;
        }
        let output = std::process::Command::new("everystate")
            .arg("conform")
            .arg("-config")
            .arg(root.join("GgufGpuExpertStage.cfg"))
            .arg("-trace")
            .arg(&path)
            .arg(root.join("GgufGpuExpertStage.tla"))
            .output();
        std::fs::remove_file(path)?;
        let output = output?;
        ensure!(
            output.status.success(),
            "GgufGpuExpertStage trace diverged: {} {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
        Ok(())
    }

    #[test]
    fn everystate_conform_gguf_cold_slabs() -> Result<()> {
        use std::io::Write as _;

        const LAYERS: usize = 4;
        const WAVES: usize = 2;
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../specs");
        for banks in 1..=2 {
            let path = std::env::temp_dir().join(format!(
                "ds-gguf-cold-slabs-{}-{banks}.jsonl",
                std::process::id(),
            ));
            let mut trace = std::fs::File::create(&path)?;
            let (mut uploaded, mut consumed) = (0, 0);
            let mut write_state = |uploaded, consumed, reading| {
                writeln!(
                    trace,
                    r#"{{"state":{{"uploaded":{uploaded},"consumed":{consumed},"reading":{reading}}}}}"#
                )
            };
            write_state(uploaded, consumed, false)?;
            for _ in 0..WAVES {
                for lid in 0..LAYERS {
                    for _ in cold_slab_copy_layers(lid, 0, LAYERS, banks) {
                        uploaded += 1;
                        write_state(uploaded, consumed, false)?;
                    }
                    write_state(uploaded, consumed, true)?;
                    consumed += 1;
                    write_state(uploaded, consumed, false)?;
                }
            }
            let output = std::process::Command::new("everystate")
                .arg("conform")
                .arg("-config")
                .arg(root.join(format!("GgufColdSlabs{banks}.cfg")))
                .arg("-trace")
                .arg(&path)
                .arg(root.join("GgufColdSlabs.tla"))
                .output();
            std::fs::remove_file(path)?;
            let output = output?;
            ensure!(
                output.status.success(),
                "GgufColdSlabs trace diverged: {} {}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr),
            );
        }
        Ok(())
    }

    #[test]
    fn everystate_conform_rig_engine() {
        use std::io::Write as _;
        let trace = [
            r#"{"state":{"slotPhase":{"1":"idle","2":"idle","3":"idle"},"chunksLeft":{"1":0,"2":0,"3":0},"hbmFree":3,"wedged":false,"prefillAsyncInFlight":false,"prefillSlot":0,"prefillLayer":0,"stageBankSeq":0,"bankState":{"0":"free","1":"free"},"bankCompSynced":{"0":true,"1":true},"bankOverwrites":[],"hotSwapRace":false,"engramExpected":0,"engramReady":0}}"#,
            r#"{"state":{"slotPhase":{"1":"prefill_short","2":"idle","3":"idle"},"chunksLeft":{"1":1,"2":0,"3":0},"hbmFree":3,"wedged":false,"prefillAsyncInFlight":false,"prefillSlot":0,"prefillLayer":0,"stageBankSeq":0,"bankState":{"0":"free","1":"free"},"bankCompSynced":{"0":true,"1":true},"bankOverwrites":[],"hotSwapRace":false,"engramExpected":0,"engramReady":0}}"#,
        ];
        let tmp = std::env::temp_dir().join("ds_rig_engine_conform.jsonl");
        let mut f = std::fs::File::create(&tmp).expect("create trace");
        for line in &trace {
            writeln!(f, "{line}").expect("write trace");
        }
        drop(f);
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let out = std::process::Command::new("everystate")
            .args([
                "conform",
                "-config",
                root.join("specs/RigEngine.cfg").to_str().unwrap(),
                "-trace",
                tmp.to_str().unwrap(),
                root.join("specs/RigEngine.tla").to_str().unwrap(),
            ])
            .output()
            .expect("run everystate conform");
        let _ = std::fs::remove_file(&tmp);
        assert!(
            out.status.success(),
            "RigEngine conform failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
}
