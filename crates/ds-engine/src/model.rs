//! DeepSeek-V4.1-Flash-1017 model execution on the server60 RTX 3090 rig.
//!
//! Device buffers hold activations and resident weights. Mapped pinned DDR4
//! holds GPU-accessible staging and compressed KV. Engram tables remain on NVMe.

//!
//! `load` places checkpoint weights. `layer` records layer computation and
//! `pipeline` schedules it across the GPUs. The serving paths live in
//! `prefill`, `decode`, `speculation`, and `prefix_cache`.

mod decode;
mod dfly2;
mod head_shards;
mod layer;
mod live_experts;
mod load;
mod peer_rows;
mod pipeline;
mod prefill;
mod prefix_budget;
mod prefix_cache;
mod prefix_words;
mod speculation;
mod warmup;

use std::cell::{Cell, RefCell, RefMut};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use crate::metrics::{EngineMetrics, FlightPhase, FlightSubop};
pub use crate::router_audit::GgufRouterAudit;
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
use live_experts::LiveExperts;
use prefix_words::PrefixWords;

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
/// Default and maximum native context window for the 4× RTX 3090 rig (`1,048,576` tokens).
pub const RIG_ACTUAL_MAX_CONTEXT_TOKENS: usize = ds_config::hw::MAX_CONTEXT_TOKENS;

/// Supported per-request context windows (`256K`, `512K`, `1M` tokens).
pub const RIG_SUPPORTED_CONTEXT_WINDOWS: [usize; 3] = [262_144, 524_288, 1_048_576];

/// Validates that `tokens` is one of the supported rig context windows (`256K`, `512K`, or `1M`).
pub fn validate_context_window(tokens: usize) -> Result<usize> {
    ensure!(
        RIG_SUPPORTED_CONTEXT_WINDOWS.contains(&tokens),
        "unsupported max context window ({tokens}); supported values are 262144 (256k), 524288 (512k), or 1048576 (1m)"
    );
    Ok(tokens)
}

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
    // Optional peer-GPU full replicas for cross-GPU index consumers (e.g. source 3
    // owned by GPU 2 and consumed by layers 32/36 on GPU 3) to eliminate PCIe P2P reads.
    device_index_keys_mirrors: [Option<(usize, DeviceBuf<u16>)>; 4],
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
    VerifyPair,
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
    cold_stage_stream: CudaStream,
    ev_handoff: CudaEvent,
    ev_prefill_received: CudaEvent,
    ev_fork_attn: CudaEvent,
    ev_join_kv: CudaEvent,
    ev_join_attn: CudaEvent,
    ev_fork_ffn: CudaEvent,
    ev_fork_shared: CudaEvent,
    ev_join_ffn: CudaEvent,
    ev_cold_stage_start: CudaEvent,
    ev_cold_stage_done: CudaEvent,
    decode_ring: Option<GgufDecodeRing>,
}

/// Per-layer rings of recently staged Maya-S decode experts for one GPU's
/// backbone layers, laid out back to back in pipeline-layer order.
struct GgufDecodeRing {
    buf: DeviceBuf<u8>,
    layer_bytes: usize,
    slots: i32,
}

impl GgufDecodeRing {
    fn alloc(layers: usize, slots: i32, stream: &CudaStream) -> Result<Self> {
        // SAFETY: Pure size query.
        let layer_bytes = unsafe { ffi::ds_gguf_decode_ring_layer_bytes(slots) };
        ensure!(layer_bytes > 0, "invalid GGUF decode ring size {slots}");
        let buf = DeviceBuf::<u8>::alloc(layers * layer_bytes)?;
        check_cuda(
            // SAFETY: The buffer holds `layers` rings of `layer_bytes` on this device.
            unsafe {
                ffi::ds_gguf_decode_ring_init(
                    buf.as_ptr().cast_mut().cast(),
                    i32::try_from(layers)?,
                    slots,
                    stream.raw(),
                )
            },
            "initialize GGUF decode rings",
        )?;
        stream.sync()?;
        Ok(Self {
            buf,
            layer_bytes,
            slots,
        })
    }

    /// The ring for a backbone layer owned by this GPU.
    fn layer(&self, lid: usize) -> Option<(*mut std::ffi::c_void, i32)> {
        if lid >= ds41::NUM_HIDDEN_LAYERS {
            return None;
        }
        let first = ds_config::hw::PIPELINE_LAYER_RANGES[ds_config::hw::layer_gpu_index(lid)].0;
        Some((
            self.buf
                .as_ptr()
                .wrapping_add((lid - first) * self.layer_bytes)
                .cast_mut()
                .cast(),
            self.slots,
        ))
    }
}

impl GpuExecCtx {
    fn new(
        device: &RigCluster,
        gpu: usize,
        max_batch: usize,
        max_context_tokens: usize,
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
            max_context_tokens,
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
            cold_stage_stream: device.create_stream_with_priority(false)?,
            ev_handoff: CudaEvent::new()?,
            ev_prefill_received: CudaEvent::new()?,
            ev_fork_attn: CudaEvent::new()?,
            ev_join_kv: CudaEvent::new()?,
            ev_join_attn: CudaEvent::new()?,
            ev_fork_ffn: CudaEvent::new()?,
            ev_fork_shared: CudaEvent::new()?,
            ev_join_ffn: CudaEvent::new()?,
            ev_cold_stage_start: CudaEvent::new()?,
            ev_cold_stage_done: CudaEvent::new()?,
            decode_ring: None,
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
    dense_matmul: GgufMatmul,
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
    fn for_precision_mode(exact_reference: bool) -> Self {
        if exact_reference {
            return Self::default();
        }
        Self {
            min_rows: GGUF_DEFAULT_BF16_MIN_ROWS,
            min_routes: GGUF_DEFAULT_BF16_EXPERT_MIN_ROUTES,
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
        let enabled = gguf_bool_env("DS_GGUF_Q8_ACT")?.unwrap_or(false);
        Ok(Self { prefill: enabled, decode: enabled })
    }

    fn kernel(self, prefill: bool) -> GgufMatmul {
        match (prefill, self.prefill, self.decode) {
            (true, true, _) => GgufMatmul::Q8Mma,
            (false, _, true) => GgufMatmul::Q8Dp4a,
            _ => GgufMatmul::Native,
        }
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
}

struct GgufPipeline {
    decode_graphs: RefCell<[[GgufDecodeGraph; GGUF_DECODE_ROWS]; ds_config::hw::NUM_GPUS]>,
    microbatch_graphs: RefCell<[[GgufDecodeGraph; GGUF_MICROBATCH_ROWS]; ds_config::hw::NUM_GPUS]>,
    greedy_head_graphs: RefCell<[[GgufDecodeGraph; GGUF_DECODE_ROWS]; 2]>,
    engram: GgufEngramWorker,
    pipeline_verify: bool,
    pair_verify: Option<bool>,
    profile_batches: Option<Cell<[bool; GGUF_DECODE_ROWS]>>,
    profile_prefill: Cell<bool>,
    prefill: GgufPrefillLayout,
    activation_mode: GgufActivationMode,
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

    fn index_key_ptr_for_gpu(&self, source: usize, gpu: usize) -> *const u16 {
        if let Some((mirror_gpu, buf)) = self.device_index_keys_mirrors.get(source).and_then(Option::as_ref)
            && *mirror_gpu == gpu
        {
            return buf.as_ptr();
        }
        self.index_key_ptr(source)
    }

    fn index_key_mirror_ptr(&self, source: usize) -> *mut u16 {
        self.device_index_keys_mirrors
            .get(source)
            .and_then(Option::as_ref)
            .map_or(std::ptr::null_mut(), |(_, buf)| buf.as_ptr().cast_mut())
    }

    fn has_local_index_keys_for_gpu(&self, gpu: usize) -> bool {
        if self.device_index_keys.is_empty() {
            return false;
        }
        ds41::INDEX_SOURCE_LAYER_IDS
            .into_iter()
            .filter(|&layer| ds_config::hw::layer_gpu_index(layer) == gpu)
            .filter_map(kv_source_for_layer)
            .all(|source| {
                compressor_gpu(source) == gpu
                    || self
                        .device_index_keys_mirrors
                        .get(source)
                        .and_then(Option::as_ref)
                        .is_some_and(|(mgpu, _)| *mgpu == gpu)
            })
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
            RIG_ACTUAL_MAX_CONTEXT_TOKENS,
            ScratchPlacement::SingleDevice,
        )
    }

    fn alloc_for_device(
        num_layers: usize,
        max_batch: usize,
        rows: usize,
        vocab_size: usize,
        max_context_tokens: usize,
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
            validate_context_window(max_context_tokens)?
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
            device_index_keys_mirrors: std::array::from_fn(|_| None),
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

/// Compute which contiguous 128-token `WindowBlock` indices are complete (`<= valid_pos`)
/// and still intact inside `window_kv` (ring capacity `ring_cap`) given `dirty_end`
/// (highest position + 1 written to the ring, including any speculative verification tail).
pub(crate) fn decode_completed_window_blocks(
    existing_blocks: usize,
    valid_pos: usize,
    dirty_end: usize,
    ring_cap: usize,
    max_blocks: usize,
) -> Vec<usize> {
    let max_end_blk = (valid_pos / PREFIX_WIN_BLOCK).min(max_blocks);
    if existing_blocks >= max_end_blk {
        return Vec::new();
    }
    let oldest_intact = dirty_end.saturating_sub(ring_cap);
    let mut blocks = Vec::with_capacity(max_end_blk - existing_blocks);
    for b_idx in existing_blocks..max_end_blk {
        let b_start = b_idx * PREFIX_WIN_BLOCK;
        if b_start < oldest_intact {
            // Preserve contiguous [0 .. blocks.len() * 128) coverage without gaps.
            break;
        }
        blocks.push(b_idx);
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
    pub prompt_draft: Option<[u32; 5]>,
}

/// Number of pinned draft input/output banks so two paired C=2 streams can pipeline
/// through `mtp.0 -> mtp.1 -> mtp.2 -> head` without overwriting each other's inputs.
pub(super) const DSPARK_DRAFT_BANKS: usize = 2;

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
    pub d_draft_tids: PinnedHostBuf<u32>,  // [DSPARK_DRAFT_BANKS * 5]
    pub d_draft_pos: PinnedHostBuf<i32>,   // [DSPARK_DRAFT_BANKS * 5]
    pub d_draft_slots: PinnedHostBuf<i32>, // [DSPARK_DRAFT_BANKS * 5]
    pub d_start_pos: PinnedHostBuf<i32>,   // [DSPARK_DRAFT_BANKS]
    pub d_out_ids: PinnedHostBuf<u32>,     // [DSPARK_DRAFT_BANKS * 6]: [0]=first_tok, [1..6]=draft[0..5]
    /// Persistent Markov-augmented draft logits `[5, vocab]` (2.47 MiB HBM on GGUF_HEAD_GPU) for B=1 rejection sampling.
    pub draft_logits: DeviceBuf<f32>,
    /// Multi-stream batched draft logits `[12, vocab]` (5.93 MiB HBM on GGUF_HEAD_GPU) for B=2..=4 (2x5=10, 3x4=12, 4x3=12).
    pub draft_logits_batch: DeviceBuf<f32>,
    pub d_batch_draft_ids: PinnedHostBuf<u32>, // [12]
    pub d_prob_temp: PinnedHostBuf<f32>,       // [DSPARK_DRAFT_BANKS]
    pub d_prob_top_p: PinnedHostBuf<f32>,      // [DSPARK_DRAFT_BANKS]
    pub d_prob_rng_u: PinnedHostBuf<f32>,      // [DSPARK_DRAFT_BANKS * 5]
    pub d_reject_params: PinnedHostBuf<f32>,   // [12 * 8]: per-stream/row temp, top_p, u_acc[0..5], u_tail
    pub d_reject_tokens: PinnedHostBuf<u32>,   // [6 * 6]
    pub d_reject_count: PinnedHostBuf<u32>,    // [6]
    draft_stage_graphs: [[Option<CudaGraphExec>; ds41::NUM_MTP_LAYERS]; DSPARK_DRAFT_BANKS],
    pub draft_graph: [Option<CudaGraphExec>; DSPARK_DRAFT_BANKS],
    greedy_proposals: usize,
    pub draft_prob_graph: [Option<CudaGraphExec>; DSPARK_DRAFT_BANKS],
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
pub(crate) const PREFIX_WIN_BLOCK: usize = 128; // matches SLIDING_WINDOW (half of WINDOW_RING_CAP = 256)
pub(crate) const MAX_PREFIX_WIN_BLOCKS_PER_SNAP: usize = 1024; // up to 131,072 tokens of partial-prefix reuse (0 HBM, host LRU cap)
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
    /// Highest position + 1 written into `window_kv` / `mtp_window_kv` when this snapshot was
    /// taken (`>= prefix_tokens.len()`, accounting for any speculative verification tail).
    ring_written_end: usize,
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

struct GgufExpertMatrix<'a> {
    format: DsGgufType,
    bytes: &'a [u8],
    disk_order: (usize, usize),
}

struct GgufDecodeStage<'a> {
    stream: &'a CudaStream,
    ev_start: &'a CudaEvent,
    ev_done: &'a CudaEvent,
    ring: Option<(*mut std::ffi::c_void, i32)>,
}

struct GgufExpertPrefill<'a> {
    decode: bool,
    staging: &'a DeviceBuf<u16>,
    busy_groups: &'a PinnedHostBuf<u32>,
    matmul: GgufMatmul,
    bf16_expert_prefill: GgufBf16ExpertPrefill,
    transfer: Option<ffi::DsGgufPrefillTransfer>,
    decode_stage: Option<GgufDecodeStage<'a>>,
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
                        if (1..=8).contains(&rows)
                            && topk == 6
                            && matches!(w2, DsGgufType::IQ3_XXS | DsGgufType::IQ3_S)
                            && let Some(work) = prefill.as_ref().filter(|p| p.decode)
                        {
                            if let Some(ds) = work.decode_stage.as_ref() {
                                ffi::ds_gguf_moe_routed_decode_overlapped(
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
                                    w13 as i32,
                                    w2 as i32,
                                    plan,
                                    partials,
                                    work.staging.as_ptr().cast_mut().cast(),
                                    work.staging.len() * size_of::<u16>(),
                                    ds.ring.map_or(std::ptr::null_mut(), |r| r.0),
                                    ds.ring.map_or(0, |r| r.1),
                                    stream.raw(),
                                    ds.stream.raw(),
                                    ds.ev_start.raw(),
                                    ds.ev_done.raw(),
                                )
                            } else {
                                let mut selected = table.as_ptr();
                                check_cuda(
                                    ffi::ds_gguf_iq3_decode_table_rows(
                                        ids,
                                        (rows * topk as usize) as i32,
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
                            ffi::ds_gguf_moe_routed_forward_typed(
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
                                w13 as i32,
                                w2 as i32,
                                plan,
                                partials,
                                stream.raw(),
                            )
                        }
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

impl RigModelRunner {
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
        let routed_matmul = pipeline.map_or(GgufMatmul::Native, |p| p.activation_mode.kernel(prefill));
        let dense_matmul = match pipeline.and_then(|p| p.bf16_dense_min_rows) {
            Some(min_rows) if routed_matmul == GgufMatmul::Native && prefill => {
                GgufMatmul::Bf16Weights(min_rows)
            }
            _ => routed_matmul,
        };
        LayerExecution {
            prefill,
            gguf_gpus: pipeline.map(|p| &p.gpus),
            router_audit: pipeline.and_then(|p| p.router_audit.as_ref()),
            bf16_expert_prefill: pipeline
                .map_or_else(GgufBf16ExpertPrefill::default, |p| p.bf16_expert_prefill),
            dense_matmul,
            routed_matmul,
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
mod tests;
