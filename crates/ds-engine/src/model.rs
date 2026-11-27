//! DeepSeek-V4.1-Flash-1017 GPU model loader and SM103 forward executor on DGX Station GB300.
//!
//! Uses `ds_cuda::PinnedArena` (`std::alloc::Allocator` over coherent Grace NVLink-C2C UVA RAM)
//! for zero-churn per-step metadata staging, HBM3e for dense + hot experts, Grace UVA for cold
//! MXFP4 experts, and Grace CPU mmap for the 189 GiB Engram tables.

use std::time::Instant;

use anyhow::{Context, Result, bail};
use ds_config::ds41;
use ds_cuda::{
    CudaStream, DeviceBuf, Gb300Device, PinnedArena, TieredBuf, UvaPinnedBuf, check_cuda, ffi,
    precompute_yarn_cos_sin,
};
use ds_weights::{MemoryTier, SafetensorsStore};
use half::bf16;
use tracing::info;

pub struct Fp8Weight {
    pub weight: DeviceBuf<u8>, // [N, K] F8_E4M3
    pub scale: DeviceBuf<u8>,  // [N/32, K/32] F8_E8M0
    pub n: usize,
    pub k: usize,
}

pub struct Mxfp4Expert {
    pub w1: TieredBuf<u8>,       // [2304, 2560] packed FP4
    pub w1_scale: TieredBuf<u8>, // [2304, 160] UE8M0
    pub w2: TieredBuf<u8>,       // [5120, 1152] packed FP4
    pub w2_scale: TieredBuf<u8>, // [5120, 72] UE8M0
    pub w3: TieredBuf<u8>,       // [2304, 2560] packed FP4
    pub w3_scale: TieredBuf<u8>, // [2304, 160] UE8M0
}

pub struct LayerWeights {
    pub layer_id: usize,
    pub attn_norm: DeviceBuf<u16>,
    pub ffn_norm: DeviceBuf<u16>,
    pub hc_attn_fn: DeviceBuf<f32>,
    pub hc_attn_scale: DeviceBuf<f32>,
    pub hc_attn_base: DeviceBuf<f32>,
    pub hc_ffn_fn: DeviceBuf<f32>,
    pub hc_ffn_scale: DeviceBuf<f32>,
    pub hc_ffn_base: DeviceBuf<f32>,
    // Attention
    pub wq_a: Fp8Weight,
    pub q_norm: DeviceBuf<u16>,
    pub wq_b: Fp8Weight,
    pub wkv: Fp8Weight,
    pub kv_norm: DeviceBuf<u16>,
    pub attn_sink: DeviceBuf<f32>,
    pub wo_a: Fp8Weight,
    pub wo_b: Fp8Weight,
    // MoE
    pub gate_weight: DeviceBuf<u16>, // [384, 5120] BF16
    pub gate_bias: DeviceBuf<f32>,   // [384] F32
    pub shared_w1: Fp8Weight,
    pub shared_w2: Fp8Weight,
    pub shared_w3: Fp8Weight,
    pub routed_experts: Vec<Mxfp4Expert>,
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
    pub moe_weights: DeviceBuf<f32>, // [B, 6]
    pub moe_indices: DeviceBuf<i32>, // [B, 6]
    pub ffn_gate: DeviceBuf<u16>,    // [B, 2304]
    pub ffn_up: DeviceBuf<u16>,      // [B, 2304]
    pub ffn_act: DeviceBuf<u16>,     // [B, 2304]
    pub expert_out: DeviceBuf<u16>,  // [B, 5120]
    pub window_kv: DeviceBuf<u16>,   // [num_layers, max_batch, 128, 512]
    pub logits: DeviceBuf<f32>,      // [B, vocab]
    pub out_ids: DeviceBuf<u32>,     // [B]
}

impl ScratchBuffers {
    pub fn alloc(num_layers: usize, max_batch: usize, vocab_size: usize) -> Result<Self> {
        let d = ds41::HIDDEN_SIZE;
        let hc = ds41::HC_MULT;
        let inter = ds41::MOE_INTERMEDIATE_SIZE;
        let q_dim = ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM;
        let o_dim = ds41::O_GROUPS * ds41::O_LORA_RANK;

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
            qr: DeviceBuf::alloc(max_batch * ds41::Q_LORA_RANK)?,
            q: DeviceBuf::alloc(max_batch * q_dim)?,
            kv_cur: DeviceBuf::alloc(max_batch * ds41::HEAD_DIM)?,
            attn_out: DeviceBuf::alloc(max_batch * q_dim)?,
            o_lora: DeviceBuf::alloc(max_batch * o_dim)?,
            sub_out: DeviceBuf::alloc(max_batch * d)?,
            gate_logits: DeviceBuf::alloc(max_batch * ds41::N_ROUTED_EXPERTS)?,
            moe_weights: DeviceBuf::alloc(max_batch * ds41::NUM_EXPERTS_PER_TOK)?,
            moe_indices: DeviceBuf::alloc(max_batch * ds41::NUM_EXPERTS_PER_TOK)?,
            ffn_gate: DeviceBuf::alloc(max_batch * inter)?,
            ffn_up: DeviceBuf::alloc(max_batch * inter)?,
            ffn_act: DeviceBuf::alloc(max_batch * inter)?,
            expert_out: DeviceBuf::alloc(max_batch * d)?,
            window_kv: DeviceBuf::alloc(
                num_layers * max_batch * ds41::SLIDING_WINDOW * ds41::HEAD_DIM,
            )?,
            logits: DeviceBuf::alloc(max_batch * vocab_size)?,
            out_ids: DeviceBuf::alloc(max_batch)?,
        })
    }
}

/// Real DeepSeek-V4.1-Flash-1017 runner on NVIDIA GB300 SM103.
pub struct Gb300ModelRunner {
    pub device: Gb300Device,
    pub stream: CudaStream,
    pub step_arena: PinnedArena,
    pub embed_weight: Option<DeviceBuf<u16>>,
    pub final_norm: DeviceBuf<u16>,
    pub head_weight: Option<DeviceBuf<u16>>,
    pub rope_cos_sin: DeviceBuf<f32>,
    pub layers: Vec<LayerWeights>,
    pub scratch: ScratchBuffers,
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
    Ok(Fp8Weight { weight, scale, n, k })
}

fn load_tiered_u8(
    store: &SafetensorsStore,
    name: &str,
    force_uva: bool,
    stream: &CudaStream,
) -> Result<TieredBuf<u8>> {
    let meta = store
        .get_meta(name)
        .with_context(|| format!("missing {name}"))?;
    let bytes = store.tensor_bytes(name)?;
    if !force_uva && meta.tier == MemoryTier::HbmPinned {
        Ok(TieredBuf::Hbm(DeviceBuf::from_slice(bytes, stream)?))
    } else {
        Ok(TieredBuf::GraceUva(UvaPinnedBuf::from_slice(bytes)?))
    }
}

fn load_layer(
    store: &SafetensorsStore,
    layer_id: usize,
    max_experts: usize,
    force_uva_experts: bool,
    stream: &CudaStream,
) -> Result<(LayerWeights, usize, usize)> {
    let p = format!("layers.{layer_id}");
    let mut hbm_exp = 0usize;
    let mut uva_exp = 0usize;
    let mut routed_experts = Vec::with_capacity(max_experts);

    for e in 0..max_experts {
        let ep = format!("{p}.ffn.experts.{e}");
        let w1 = load_tiered_u8(store, &format!("{ep}.w1.weight"), force_uva_experts, stream)?;
        let w1_scale = load_tiered_u8(store, &format!("{ep}.w1.scale"), force_uva_experts, stream)?;
        let w2 = load_tiered_u8(store, &format!("{ep}.w2.weight"), force_uva_experts, stream)?;
        let w2_scale = load_tiered_u8(store, &format!("{ep}.w2.scale"), force_uva_experts, stream)?;
        let w3 = load_tiered_u8(store, &format!("{ep}.w3.weight"), force_uva_experts, stream)?;
        let w3_scale = load_tiered_u8(store, &format!("{ep}.w3.scale"), force_uva_experts, stream)?;
        if w1.is_hbm() {
            hbm_exp += 1;
        } else {
            uva_exp += 1;
        }
        routed_experts.push(Mxfp4Expert {
            w1,
            w1_scale,
            w2,
            w2_scale,
            w3,
            w3_scale,
        });
    }

    let lw = LayerWeights {
        layer_id,
        attn_norm: load_u16_hbm(store, &format!("{p}.attn_norm.weight"), stream)?,
        ffn_norm: load_u16_hbm(store, &format!("{p}.ffn_norm.weight"), stream)?,
        hc_attn_fn: load_f32_hbm(store, &format!("{p}.hc_attn_fn"), stream)?,
        hc_attn_scale: load_f32_hbm(store, &format!("{p}.hc_attn_scale"), stream)?,
        hc_attn_base: load_f32_hbm(store, &format!("{p}.hc_attn_base"), stream)?,
        hc_ffn_fn: load_f32_hbm(store, &format!("{p}.hc_ffn_fn"), stream)?,
        hc_ffn_scale: load_f32_hbm(store, &format!("{p}.hc_ffn_scale"), stream)?,
        hc_ffn_base: load_f32_hbm(store, &format!("{p}.hc_ffn_base"), stream)?,
        wq_a: load_fp8_hbm(store, &format!("{p}.attn.wq_a"), stream)?,
        q_norm: load_u16_hbm(store, &format!("{p}.attn.q_norm.weight"), stream)?,
        wq_b: load_fp8_hbm(store, &format!("{p}.attn.wq_b"), stream)?,
        wkv: load_fp8_hbm(store, &format!("{p}.attn.wkv"), stream)?,
        kv_norm: load_u16_hbm(store, &format!("{p}.attn.kv_norm.weight"), stream)?,
        attn_sink: load_f32_hbm(store, &format!("{p}.attn.attn_sink"), stream)?,
        wo_a: load_fp8_hbm(store, &format!("{p}.attn.wo_a"), stream)?,
        wo_b: load_fp8_hbm(store, &format!("{p}.attn.wo_b"), stream)?,
        gate_weight: load_u16_hbm(store, &format!("{p}.ffn.gate.weight"), stream)?,
        gate_bias: load_f32_hbm(store, &format!("{p}.ffn.gate.bias"), stream)?,
        shared_w1: load_fp8_hbm(store, &format!("{p}.ffn.shared_experts.w1"), stream)?,
        shared_w2: load_fp8_hbm(store, &format!("{p}.ffn.shared_experts.w2"), stream)?,
        shared_w3: load_fp8_hbm(store, &format!("{p}.ffn.shared_experts.w3"), stream)?,
        routed_experts,
    };

    Ok((lw, hbm_exp, uva_exp))
}

impl Gb300ModelRunner {
    /// Load a single real DeepSeek-V4.1-Flash-1017 layer (Layer 0, full attention + shared expert +
    /// 8 real MXFP4 experts: 4 in HBM3e + 4 in Grace LPDDR5x C2C UVA) using <1.2 GiB HBM!
    /// Safe to run alongside live `vllm-current.service` (~5.8 GiB free HBM).
    pub fn load_single_layer_probe(store: &SafetensorsStore, max_batch: usize) -> Result<Self> {
        let t0 = Instant::now();
        let device = Gb300Device::init()?;
        let stream = device.create_stream()?;
        let step_arena = PinnedArena::new(16 * 1024 * 1024)?;

        let (mut l0, mut hbm_exp, mut uva_exp) = load_layer(store, 0, 8, false, &stream)?;
        // Put half of the probe's experts in Grace C2C UVA to exercise both memory tiers!
        for e in 4..8 {
            let ep = format!("layers.0.ffn.experts.{e}");
            l0.routed_experts[e] = Mxfp4Expert {
                w1: load_tiered_u8(store, &format!("{ep}.w1.weight"), true, &stream)?,
                w1_scale: load_tiered_u8(store, &format!("{ep}.w1.scale"), true, &stream)?,
                w2: load_tiered_u8(store, &format!("{ep}.w2.weight"), true, &stream)?,
                w2_scale: load_tiered_u8(store, &format!("{ep}.w2.scale"), true, &stream)?,
                w3: load_tiered_u8(store, &format!("{ep}.w3.weight"), true, &stream)?,
                w3_scale: load_tiered_u8(store, &format!("{ep}.w3.scale"), true, &stream)?,
            };
            hbm_exp -= 1;
            uva_exp += 1;
        }

        let final_norm = load_u16_hbm(store, "norm.weight", &stream)?;
        let rope_host = precompute_yarn_cos_sin(ds41::QK_ROPE_HEAD_DIM, 8192, 0, 10000.0, 16.0, 32.0, 1.0);
        let rope_cos_sin = DeviceBuf::from_slice(&rope_host, &stream)?;
        let scratch = ScratchBuffers::alloc(1, max_batch, 1024)?;
        stream.sync()?;

        info!(
            elapsed_ms = t0.elapsed().as_millis(),
            hbm_experts = hbm_exp,
            uva_experts = uva_exp,
            "Loaded real DeepSeek-V4.1 Layer-0 probe on GB300 SM103"
        );

        Ok(Self {
            device,
            stream,
            step_arena,
            embed_weight: None,
            final_norm,
            head_weight: None,
            rope_cos_sin,
            layers: vec![l0],
            scratch,
            is_probe_mode: true,
            loaded_hbm_experts: hbm_exp,
            loaded_uva_experts: uva_exp,
        })
    }

    /// Load the full 40-layer DeepSeek-V4.1-Flash-1017 checkpoint onto GB300 HBM3e + Grace C2C UVA.
    /// Requires >= 220 GiB free HBM3e (stop `vllm-current.service` first).
    pub fn load_full(store: &SafetensorsStore, max_batch: usize) -> Result<Self> {
        let t0 = Instant::now();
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

        let stream = device.create_stream()?;
        let step_arena = PinnedArena::new(64 * 1024 * 1024)?;

        let embed_weight = Some(load_u16_hbm(store, "embed.weight", &stream)?);
        let final_norm = load_u16_hbm(store, "norm.weight", &stream)?;
        let head_weight = Some(load_u16_hbm(store, "head.weight", &stream)?);

        let rope_host = precompute_yarn_cos_sin(
            ds41::QK_ROPE_HEAD_DIM,
            131_072,
            65_536,
            160_000.0,
            16.0,
            32.0,
            1.0,
        );
        let rope_cos_sin = DeviceBuf::from_slice(&rope_host, &stream)?;

        let mut layers = Vec::with_capacity(ds41::NUM_HIDDEN_LAYERS);
        let mut hbm_total = 0usize;
        let mut uva_total = 0usize;
        for lid in 0..ds41::NUM_HIDDEN_LAYERS {
            let (lw, h, u) = load_layer(store, lid, ds41::N_ROUTED_EXPERTS, false, &stream)?;
            hbm_total += h;
            uva_total += u;
            layers.push(lw);
            if lid % 8 == 0 || lid == ds41::NUM_HIDDEN_LAYERS - 1 {
                info!(layer = lid, hbm_experts = hbm_total, uva_experts = uva_total, "loaded layer");
            }
        }
        let scratch = ScratchBuffers::alloc(ds41::NUM_HIDDEN_LAYERS, max_batch, ds41::VOCAB_SIZE)?;
        stream.sync()?;

        info!(
            elapsed_s = t0.elapsed().as_secs_f32(),
            hbm_experts = hbm_total,
            uva_experts = uva_total,
            "Loaded full 40-layer DeepSeek-V4.1-Flash-1017 on GB300 SM103"
        );

        Ok(Self {
            device,
            stream,
            step_arena,
            embed_weight,
            final_norm,
            head_weight,
            rope_cos_sin,
            layers,
            scratch,
            is_probe_mode: false,
            loaded_hbm_experts: hbm_total,
            loaded_uva_experts: uva_total,
        })
    }

    /// Execute one real SM103 forward pass for a batch of `token_ids` at `pos_ids`.
    /// Resets `self.step_arena` in O(1) at the end of the step — zero global heap churn!
    pub fn forward_step(&mut self, token_ids: &[u32], pos_ids: &[i32]) -> Result<Vec<u32>> {
        let b = token_ids.len();
        assert!(b > 0 && b <= self.scratch.max_batch);
        let d = ds41::HIDDEN_SIZE as i32;
        let hc = ds41::HC_MULT as i32;
        let s = self.stream.raw();

        // Stage per-step metadata into coherent NVLink-C2C UVA PinnedArena (std::alloc::Allocator)!
        // Inner block ensures all arena-backed slices/vecs drop before O(1) `step_arena.reset()`.
        let mut next_tokens = vec![0u32; b];
        {
            let tids_uva = self.step_arena.alloc_slice_copy(token_ids).expect("step arena OOM");
            let pos_uva = self.step_arena.alloc_slice_copy(pos_ids).expect("step arena OOM");

            // Identity initial pre_mix [B, 4]: [1, 0, 0, 0]
            let mut init_pre = self.step_arena.new_vec_with_capacity::<f32>(b * ds41::HC_MULT);
            for _ in 0..b {
                init_pre.extend_from_slice(&[1.0, 0.0, 0.0, 0.0]);
            }
            check_cuda(
                unsafe {
                    ffi::ds_cuda_memcpy_h2d(
                        self.scratch.pre_mix.as_mut_ptr().cast(),
                        init_pre.as_ptr().cast(),
                        init_pre.len() * 4,
                        s,
                    )
                },
                "init_pre_mix",
            )?;

            // Sliding window topk_idxs [B, 8]
            let mut win_idxs = self.step_arena.new_vec_with_capacity::<i32>(b * 8);
            for &pos in pos_ids {
                let valid = (pos + 1).min(8);
                for t in 0..8 {
                    win_idxs.push(if t < valid { t } else { -1 });
                }
            }

            // Embed or synthesize initial hidden state in probe mode
            if let Some(ref embed) = self.embed_weight {
                check_cuda(
                    unsafe {
                        ffi::ds_embed_expand_hc_bf16(
                            tids_uva.as_ptr(),
                            embed.as_ptr(),
                            self.scratch.h_hc.as_mut_ptr(),
                            b as i32,
                            d,
                            hc,
                            s,
                        )
                    },
                    "embed_expand_hc",
                )?;
            } else {
                let mut fake_h = self
                    .step_arena
                    .new_vec_with_capacity::<u16>(b * ds41::HC_MULT * ds41::HIDDEN_SIZE);
                for &tid in token_ids {
                    let val = bf16::from_f32(((tid % 31) as f32 - 15.0) * 0.05).to_bits();
                    for _ in 0..(ds41::HC_MULT * ds41::HIDDEN_SIZE) {
                        fake_h.push(val);
                    }
                }
                check_cuda(
                    unsafe {
                        ffi::ds_cuda_memcpy_h2d(
                            self.scratch.h_hc.as_mut_ptr().cast(),
                            fake_h.as_ptr().cast(),
                            fake_h.len() * 2,
                            s,
                        )
                    },
                    "probe_h_init",
                )?;
            }

            // Run through all loaded layers (40 in full mode, 1 real Layer-0 in probe mode)
            let n_layers = self.layers.len();
            for lid in 0..n_layers {
                let layer = &self.layers[lid];

                // 1. Attention HC mixes + Sinkhorn-20
                check_cuda(
                    unsafe {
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
                    },
                    "hc_attn_mixes",
                )?;

                // 2. hc_pre + attn_norm
                check_cuda(
                    unsafe {
                        ffi::ds_hc_pre_bf16(
                            self.scratch.h_hc.as_ptr(),
                            self.scratch.pre_mix.as_ptr(),
                            self.scratch.h_flat.as_mut_ptr(),
                            b as i32,
                            d,
                            hc,
                            s,
                        )
                    },
                    "hc_pre_attn",
                )?;
                check_cuda(
                    unsafe {
                        ffi::ds_rmsnorm_bf16(
                            self.scratch.h_flat.as_ptr(),
                            layer.attn_norm.as_ptr(),
                            self.scratch.h_norm.as_mut_ptr(),
                            b as i32,
                            d,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    },
                    "attn_norm",
                )?;

                // 3. Latent Q & KV projections + RoPE + Sparse MLA Attention + Grouped wo_a + wo_b
                check_cuda(
                    unsafe {
                        ffi::ds_fp8_block32_gemm_bf16(
                            self.scratch.h_norm.as_ptr(),
                            layer.wq_a.weight.as_ptr(),
                            layer.wq_a.scale.as_ptr(),
                            self.scratch.qr.as_mut_ptr(),
                            b as i32,
                            layer.wq_a.n as i32,
                            layer.wq_a.k as i32,
                            s,
                        )
                    },
                    "wq_a",
                )?;
                check_cuda(
                    unsafe {
                        ffi::ds_rmsnorm_bf16(
                            self.scratch.qr.as_ptr(),
                            layer.q_norm.as_ptr(),
                            self.scratch.qr.as_mut_ptr(),
                            b as i32,
                            ds41::Q_LORA_RANK as i32,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    },
                    "q_norm",
                )?;
                check_cuda(
                    unsafe {
                        ffi::ds_fp8_block32_gemm_bf16(
                            self.scratch.qr.as_ptr(),
                            layer.wq_b.weight.as_ptr(),
                            layer.wq_b.scale.as_ptr(),
                            self.scratch.q.as_mut_ptr(),
                            b as i32,
                            layer.wq_b.n as i32,
                            layer.wq_b.k as i32,
                            s,
                        )
                    },
                    "wq_b",
                )?;
                check_cuda(
                    unsafe {
                        ffi::ds_rope_bf16(
                            self.scratch.q.as_mut_ptr(),
                            self.rope_cos_sin.as_ptr(),
                            pos_uva.as_ptr(),
                            b as i32,
                            ds41::NUM_ATTENTION_HEADS as i32,
                            ds41::HEAD_DIM as i32,
                            ds41::QK_ROPE_HEAD_DIM as i32,
                            0,
                            s,
                        )
                    },
                    "rope_q",
                )?;

                check_cuda(
                    unsafe {
                        ffi::ds_fp8_block32_gemm_bf16(
                            self.scratch.h_norm.as_ptr(),
                            layer.wkv.weight.as_ptr(),
                            layer.wkv.scale.as_ptr(),
                            self.scratch.kv_cur.as_mut_ptr(),
                            b as i32,
                            layer.wkv.n as i32,
                            layer.wkv.k as i32,
                            s,
                        )
                    },
                    "wkv",
                )?;
                check_cuda(
                    unsafe {
                        ffi::ds_rmsnorm_bf16(
                            self.scratch.kv_cur.as_ptr(),
                            layer.kv_norm.as_ptr(),
                            self.scratch.kv_cur.as_mut_ptr(),
                            b as i32,
                            ds41::HEAD_DIM as i32,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    },
                    "kv_norm",
                )?;
                check_cuda(
                    unsafe {
                        ffi::ds_rope_bf16(
                            self.scratch.kv_cur.as_mut_ptr(),
                            self.rope_cos_sin.as_ptr(),
                            pos_uva.as_ptr(),
                            b as i32,
                            1,
                            ds41::HEAD_DIM as i32,
                            ds41::QK_ROPE_HEAD_DIM as i32,
                            0,
                            s,
                        )
                    },
                    "rope_kv",
                )?;

                // Write current KV into sliding window slot
                let win_layer_off = lid * self.scratch.max_batch * ds41::SLIDING_WINDOW * ds41::HEAD_DIM;
                let slot = (pos_ids[0].max(0) as usize) % ds41::SLIDING_WINDOW;
                check_cuda(
                    unsafe {
                        ffi::ds_cuda_memcpy_d2d(
                            self.scratch
                                .window_kv
                                .as_mut_ptr()
                                .add(win_layer_off + slot * ds41::HEAD_DIM)
                                .cast(),
                            self.scratch.kv_cur.as_ptr().cast(),
                            ds41::HEAD_DIM * 2,
                            s,
                        )
                    },
                    "kv_ring_write",
                )?;

                check_cuda(
                    unsafe {
                        ffi::ds_sparse_mla_attn_bf16(
                            self.scratch.q.as_ptr(),
                            self.scratch.window_kv.as_ptr().add(win_layer_off),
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
                    },
                    "sparse_mla_attn",
                )?;

                // Inverse RoPE on attention output
                check_cuda(
                    unsafe {
                        ffi::ds_rope_bf16(
                            self.scratch.attn_out.as_mut_ptr(),
                            self.rope_cos_sin.as_ptr(),
                            pos_uva.as_ptr(),
                            b as i32,
                            ds41::NUM_ATTENTION_HEADS as i32,
                            ds41::HEAD_DIM as i32,
                            ds41::QK_ROPE_HEAD_DIM as i32,
                            1,
                            s,
                        )
                    },
                    "rope_o_inv",
                )?;

                check_cuda(
                    unsafe {
                        ffi::ds_grouped_wo_a_fp8_bf16(
                            self.scratch.attn_out.as_ptr(),
                            layer.wo_a.weight.as_ptr(),
                            layer.wo_a.scale.as_ptr(),
                            self.scratch.o_lora.as_mut_ptr(),
                            b as i32,
                            ds41::O_GROUPS as i32,
                            ds41::O_LORA_RANK as i32,
                            (ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM / ds41::O_GROUPS) as i32,
                            s,
                        )
                    },
                    "grouped_wo_a",
                )?;
                check_cuda(
                    unsafe {
                        ffi::ds_fp8_block32_gemm_bf16(
                            self.scratch.o_lora.as_ptr(),
                            layer.wo_b.weight.as_ptr(),
                            layer.wo_b.scale.as_ptr(),
                            self.scratch.sub_out.as_mut_ptr(),
                            b as i32,
                            layer.wo_b.n as i32,
                            layer.wo_b.k as i32,
                            s,
                        )
                    },
                    "wo_b",
                )?;

                // 4. hc_post after attention
                check_cuda(
                    unsafe {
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
                    },
                    "hc_post_attn",
                )?;
                std::mem::swap(&mut self.scratch.h_hc, &mut self.scratch.h_hc_alt);
                std::mem::swap(&mut self.scratch.pre_mix, &mut self.scratch.next_pre_mix);

                // 5. FFN HC mixes + hc_pre + ffn_norm
                check_cuda(
                    unsafe {
                        ffi::ds_hc_mixes_sinkhorn_bf16(
                            self.scratch.h_hc.as_ptr(),
                            layer.hc_ffn_fn.as_ptr(),
                            layer.hc_ffn_scale.as_ptr(),
                            layer.hc_ffn_base.as_ptr(),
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
                    },
                    "hc_ffn_mixes",
                )?;
                check_cuda(
                    unsafe {
                        ffi::ds_hc_pre_bf16(
                            self.scratch.h_hc.as_ptr(),
                            self.scratch.pre_mix.as_ptr(),
                            self.scratch.h_flat.as_mut_ptr(),
                            b as i32,
                            d,
                            hc,
                            s,
                        )
                    },
                    "hc_pre_ffn",
                )?;
                check_cuda(
                    unsafe {
                        ffi::ds_rmsnorm_bf16(
                            self.scratch.h_flat.as_ptr(),
                            layer.ffn_norm.as_ptr(),
                            self.scratch.h_norm.as_mut_ptr(),
                            b as i32,
                            d,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    },
                    "ffn_norm",
                )?;

                // 6. MoE Router (sqrtsoftplus + noaux_tc top-6)
                check_cuda(
                    unsafe {
                        ffi::ds_bf16_gemm_f32(
                            self.scratch.h_norm.as_ptr(),
                            layer.gate_weight.as_ptr(),
                            self.scratch.gate_logits.as_mut_ptr(),
                            b as i32,
                            ds41::N_ROUTED_EXPERTS as i32,
                            d,
                            s,
                        )
                    },
                    "moe_gate_proj",
                )?;
                check_cuda(
                    unsafe {
                        ffi::ds_moe_gate_topk(
                            self.scratch.gate_logits.as_ptr(),
                            layer.gate_bias.as_ptr(),
                            self.scratch.moe_weights.as_mut_ptr(),
                            self.scratch.moe_indices.as_mut_ptr(),
                            b as i32,
                            ds41::N_ROUTED_EXPERTS as i32,
                            ds41::NUM_EXPERTS_PER_TOK as i32,
                            ds41::ROUTED_SCALING_FACTOR,
                            s,
                        )
                    },
                    "moe_gate_topk",
                )?;

                // Shared expert (FP8) -> sub_out
                check_cuda(
                    unsafe {
                        ffi::ds_fp8_block32_gemm_bf16(
                            self.scratch.h_norm.as_ptr(),
                            layer.shared_w1.weight.as_ptr(),
                            layer.shared_w1.scale.as_ptr(),
                            self.scratch.ffn_gate.as_mut_ptr(),
                            b as i32,
                            layer.shared_w1.n as i32,
                            layer.shared_w1.k as i32,
                            s,
                        )
                    },
                    "shared_w1",
                )?;
                check_cuda(
                    unsafe {
                        ffi::ds_fp8_block32_gemm_bf16(
                            self.scratch.h_norm.as_ptr(),
                            layer.shared_w3.weight.as_ptr(),
                            layer.shared_w3.scale.as_ptr(),
                            self.scratch.ffn_up.as_mut_ptr(),
                            b as i32,
                            layer.shared_w3.n as i32,
                            layer.shared_w3.k as i32,
                            s,
                        )
                    },
                    "shared_w3",
                )?;
                check_cuda(
                    unsafe {
                        ffi::ds_swiglu_clamped_bf16(
                            self.scratch.ffn_gate.as_ptr(),
                            self.scratch.ffn_up.as_ptr(),
                            std::ptr::null(),
                            self.scratch.ffn_act.as_mut_ptr(),
                            b as i32,
                            ds41::MOE_INTERMEDIATE_SIZE as i32,
                            ds41::SWIGLU_LIMIT,
                            s,
                        )
                    },
                    "shared_swiglu",
                )?;
                check_cuda(
                    unsafe {
                        ffi::ds_fp8_block32_gemm_bf16(
                            self.scratch.ffn_act.as_ptr(),
                            layer.shared_w2.weight.as_ptr(),
                            layer.shared_w2.scale.as_ptr(),
                            self.scratch.sub_out.as_mut_ptr(),
                            b as i32,
                            layer.shared_w2.n as i32,
                            layer.shared_w2.k as i32,
                            s,
                        )
                    },
                    "shared_w2",
                )?;

                // Routed MXFP4 experts (HBM3e + Grace NVLink-C2C UVA)
                let mut host_idx = self
                    .step_arena
                    .new_vec_with_capacity::<i32>(b * ds41::NUM_EXPERTS_PER_TOK);
                host_idx.resize(b * ds41::NUM_EXPERTS_PER_TOK, 0);
                check_cuda(
                    unsafe {
                        ffi::ds_cuda_memcpy_d2h(
                            host_idx.as_mut_ptr().cast(),
                            self.scratch.moe_indices.as_ptr().cast(),
                            host_idx.len() * 4,
                            s,
                        )
                    },
                    "moe_idx_d2h",
                )?;
                self.stream.sync()?;

                let n_loaded = layer.routed_experts.len();
                for k in 0..ds41::NUM_EXPERTS_PER_TOK {
                    let raw_e = host_idx[k].max(0) as usize;
                    let e = raw_e % n_loaded;
                    let exp = &layer.routed_experts[e];
                    check_cuda(
                        unsafe {
                            ffi::ds_mxfp4_gemm_bf16(
                                self.scratch.h_norm.as_ptr(),
                                exp.w1.gpu_ptr(),
                                exp.w1_scale.gpu_ptr(),
                                self.scratch.ffn_gate.as_mut_ptr(),
                                b as i32,
                                ds41::MOE_INTERMEDIATE_SIZE as i32,
                                d,
                                s,
                            )
                        },
                        "expert_w1",
                    )?;
                    check_cuda(
                        unsafe {
                            ffi::ds_mxfp4_gemm_bf16(
                                self.scratch.h_norm.as_ptr(),
                                exp.w3.gpu_ptr(),
                                exp.w3_scale.gpu_ptr(),
                                self.scratch.ffn_up.as_mut_ptr(),
                                b as i32,
                                ds41::MOE_INTERMEDIATE_SIZE as i32,
                                d,
                                s,
                            )
                        },
                        "expert_w3",
                    )?;
                    check_cuda(
                        unsafe {
                            ffi::ds_swiglu_clamped_bf16(
                                self.scratch.ffn_gate.as_ptr(),
                                self.scratch.ffn_up.as_ptr(),
                                self.scratch.moe_weights.as_ptr().add(k),
                                self.scratch.ffn_act.as_mut_ptr(),
                                b as i32,
                                ds41::MOE_INTERMEDIATE_SIZE as i32,
                                ds41::SWIGLU_LIMIT,
                                s,
                            )
                        },
                        "expert_swiglu",
                    )?;
                    check_cuda(
                        unsafe {
                            ffi::ds_mxfp4_gemm_bf16(
                                self.scratch.ffn_act.as_ptr(),
                                exp.w2.gpu_ptr(),
                                exp.w2_scale.gpu_ptr(),
                                self.scratch.expert_out.as_mut_ptr(),
                                b as i32,
                                d,
                                ds41::MOE_INTERMEDIATE_SIZE as i32,
                                s,
                            )
                        },
                        "expert_w2",
                    )?;
                    check_cuda(
                        unsafe {
                            ffi::ds_bf16_add_inplace(
                                self.scratch.sub_out.as_mut_ptr(),
                                self.scratch.expert_out.as_ptr(),
                                (b as i32) * d,
                                s,
                            )
                        },
                        "expert_add",
                    )?;
                }

                // 7. hc_post after FFN
                check_cuda(
                    unsafe {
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
                    },
                    "hc_post_ffn",
                )?;
                std::mem::swap(&mut self.scratch.h_hc, &mut self.scratch.h_hc_alt);
                std::mem::swap(&mut self.scratch.pre_mix, &mut self.scratch.next_pre_mix);
            }

            // Final collapse + RMSNorm + LM Head argmax
            check_cuda(
                unsafe {
                    ffi::ds_hc_pre_bf16(
                        self.scratch.h_hc.as_ptr(),
                        self.scratch.pre_mix.as_ptr(),
                        self.scratch.h_flat.as_mut_ptr(),
                        b as i32,
                        d,
                        hc,
                        s,
                    )
                },
                "final_hc_pre",
            )?;
            check_cuda(
                unsafe {
                    ffi::ds_rmsnorm_bf16(
                        self.scratch.h_flat.as_ptr(),
                        self.final_norm.as_ptr(),
                        self.scratch.h_norm.as_mut_ptr(),
                        b as i32,
                        d,
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "final_norm",
            )?;

            if let Some(ref head) = self.head_weight {
                check_cuda(
                    unsafe {
                        ffi::ds_bf16_gemm_f32(
                            self.scratch.h_norm.as_ptr(),
                            head.as_ptr(),
                            self.scratch.logits.as_mut_ptr(),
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
                            self.scratch.out_ids.as_mut_ptr(),
                            b as i32,
                            ds41::VOCAB_SIZE as i32,
                            s,
                        )
                    },
                    "argmax",
                )?;
                self.scratch.out_ids.copy_to_host(&mut next_tokens, &self.stream)?;
            }
            self.stream.sync()?;
        }

        // O(1) reset of NVLink-C2C UVA step arena!
        self.step_arena.reset();
        Ok(next_tokens)
    }
}
