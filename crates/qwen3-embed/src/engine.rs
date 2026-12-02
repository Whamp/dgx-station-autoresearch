//! Native BF16 `Qwen/Qwen3-Embedding-8B` engine on RTX PRO 2000 Blackwell (`SM120a`).
//!
//! Memory layout (~12.62 GiB VRAM + 1.18 GiB host mmap):
//! - `embed_tokens.weight` (151,665 x 4,096 BF16 = 1.18 GiB) stays in host mmap RAM;
//!   input token rows are gathered on CPU and H2D-copied per request (<0.1 ms).
//! - All 36 Qwen3 layers (fused QKV + O + fused Gate/Up + Down + norms) live in RTX 2000 VRAM.
//! - Leaves ~2.8 GiB free VRAM for activations + cuBLAS workspace.

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use half::bf16;
use memmap2::Mmap;
use serde_json::Value;
use tokenizers::Tokenizer;
use tracing::info;

use crate::cuda::{self, CublasHandle, CudaStream, DeviceBuf};

pub const MODEL_ID: &str = "Qwen/Qwen3-Embedding-8B";
pub const MODEL_SYMLINK: &str = "models/qwen3-embedding-8b";
pub const HIDDEN_SIZE: usize = 4096;
pub const INTERMEDIATE_SIZE: usize = 12288;
pub const NUM_LAYERS: usize = 36;
pub const NUM_Q_HEADS: usize = 32;
pub const NUM_KV_HEADS: usize = 8;
pub const HEAD_DIM: usize = 128;
pub const VOCAB_SIZE: usize = 151_665;
pub const EOS_TOKEN_ID: u32 = 151_645;
pub const MAX_SEQ_LEN: usize = 32_768;
pub const RMS_NORM_EPS: f32 = 1e-6;
pub const ROPE_THETA: f32 = 1_000_000.0;

/// Enforce the symlink-only model location contract (`./models/qwen3-embedding-8b`).
pub fn require_embed_model_dir() -> Result<PathBuf> {
    let p = PathBuf::from(MODEL_SYMLINK);
    let meta = std::fs::symlink_metadata(&p).with_context(|| {
        format!(
            "missing model symlink `{MODEL_SYMLINK}`. Run:\n  \
             ckpt=\"$(hf download {MODEL_ID} --quiet)\" && mkdir -p models && ln -s \"$ckpt\" {MODEL_SYMLINK}"
        )
    })?;
    ensure!(
        meta.file_type().is_symlink(),
        "`{MODEL_SYMLINK}` must be a symlink to the checkpoint directory"
    );
    ensure!(
        p.is_dir(),
        "`{MODEL_SYMLINK}` is a broken symlink (target directory does not exist)"
    );
    Ok(p)
}

struct TensorLoc {
    shard_idx: usize,
    offset: usize,
    len: usize,
}

struct SafetensorsDir {
    mmaps: Vec<Mmap>,
    tensors: HashMap<String, TensorLoc>,
}

impl SafetensorsDir {
    fn open(dir: &Path) -> Result<Self> {
        let idx_path = dir.join("model.safetensors.index.json");
        let idx_val: Value = serde_json::from_slice(&std::fs::read(&idx_path)?)?;
        let wm = idx_val["weight_map"]
            .as_object()
            .context("weight_map object")?;
        let mut shard_names: Vec<String> = wm
            .values()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect();
        shard_names.sort();
        shard_names.dedup();

        let mut mmaps = Vec::with_capacity(shard_names.len());
        let mut tensors = HashMap::with_capacity(wm.len());

        for (s_idx, s_name) in shard_names.iter().enumerate() {
            let f = File::open(dir.join(s_name))
                .with_context(|| format!("open shard {s_name}"))?;
            let mmap = unsafe { Mmap::map(&f)? };
            ensure!(mmap.len() >= 8, "truncated safetensors shard {s_name}");
            let hdr_len = u64::from_le_bytes(mmap[..8].try_into().unwrap()) as usize;
            let data_start = 8 + hdr_len;
            let hdr: Value = serde_json::from_slice(&mmap[8..data_start])?;
            if let Some(obj) = hdr.as_object() {
                for (name, meta) in obj {
                    if name == "__metadata__" {
                        continue;
                    }
                    let offs = meta["data_offsets"].as_array().context("data_offsets")?;
                    let start = offs[0].as_u64().unwrap() as usize;
                    let end = offs[1].as_u64().unwrap() as usize;
                    tensors.insert(
                        name.clone(),
                        TensorLoc {
                            shard_idx: s_idx,
                            offset: data_start + start,
                            len: end - start,
                        },
                    );
                }
            }
            mmaps.push(mmap);
        }
        Ok(Self { mmaps, tensors })
    }

    fn tensor_u16(&self, name: &str) -> Result<&[u16]> {
        let loc = self
            .tensors
            .get(name)
            .with_context(|| format!("missing tensor `{name}`"))?;
        let bytes = &self.mmaps[loc.shard_idx][loc.offset..loc.offset + loc.len];
        ensure!(bytes.len().is_multiple_of(2), "odd byte length for u16 tensor {name}");
        Ok(unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<u16>(), bytes.len() / 2) })
    }
}

struct Qwen3Layer {
    input_norm: DeviceBuf<u16>,
    qkv_proj: DeviceBuf<u16>, // [(nq + 2*nkv)*hd, d] = [6144, 4096]
    q_norm: DeviceBuf<u16>,   // [128]
    k_norm: DeviceBuf<u16>,   // [128]
    o_proj: DeviceBuf<u16>,   // [4096, 4096]
    post_norm: DeviceBuf<u16>,
    w13_proj: DeviceBuf<u16>, // [2 * 12288, 4096]
    down_proj: DeviceBuf<u16>,
}

pub struct Qwen3EmbedGpu {
    store: SafetensorsDir,
    tokenizer: Tokenizer,
    stream: CudaStream,
    cublas: CublasHandle,
    layers: Vec<Qwen3Layer>,
    final_norm: DeviceBuf<u16>,
    cos_tab: DeviceBuf<f32>,
    sin_tab: DeviceBuf<f32>,
    // Reusable activation scratch (resized lazily up to max seen seq_len)
    scratch_cap: usize,
    h_buf: DeviceBuf<u16>,
    norm_buf: DeviceBuf<u16>,
    qkv_buf: DeviceBuf<u16>,
    attn_out: DeviceBuf<u16>,
    o_out: DeviceBuf<u16>,
    gate_up: DeviceBuf<u16>,
    swiglu_out: DeviceBuf<u16>,
}

impl Qwen3EmbedGpu {
    pub fn load(model_dir: &Path) -> Result<Self> {
        cuda::enforce_rtx2000_guard()?;
        let tokenizer = Tokenizer::from_file(model_dir.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("load tokenizer.json: {e}"))?;
        let store = SafetensorsDir::open(model_dir)?;
        let stream = CudaStream::new()?;
        let cublas = CublasHandle::new(&stream)?;

        let load_buf = |name: &str| -> Result<DeviceBuf<u16>> {
            let sl = store.tensor_u16(name)?;
            let mut b = DeviceBuf::alloc(sl.len())?;
            b.copy_from_host(sl, &stream)?;
            Ok(b)
        };
        let load_concat = |names: &[String]| -> Result<DeviceBuf<u16>> {
            let slices: Vec<&[u16]> = names
                .iter()
                .map(|n| store.tensor_u16(n))
                .collect::<Result<_>>()?;
            let total: usize = slices.iter().map(|s| s.len()).sum();
            let mut host = Vec::with_capacity(total);
            for s in slices {
                host.extend_from_slice(s);
            }
            let mut b = DeviceBuf::alloc(total)?;
            b.copy_from_host(&host, &stream)?;
            Ok(b)
        };

        let mut layers = Vec::with_capacity(NUM_LAYERS);
        for lid in 0..NUM_LAYERS {
            let p = format!("layers.{lid}");
            layers.push(Qwen3Layer {
                input_norm: load_buf(&format!("{p}.input_layernorm.weight"))?,
                qkv_proj: load_concat(&[
                    format!("{p}.self_attn.q_proj.weight"),
                    format!("{p}.self_attn.k_proj.weight"),
                    format!("{p}.self_attn.v_proj.weight"),
                ])?,
                q_norm: load_buf(&format!("{p}.self_attn.q_norm.weight"))?,
                k_norm: load_buf(&format!("{p}.self_attn.k_norm.weight"))?,
                o_proj: load_buf(&format!("{p}.self_attn.o_proj.weight"))?,
                post_norm: load_buf(&format!("{p}.post_attention_layernorm.weight"))?,
                w13_proj: load_concat(&[
                    format!("{p}.mlp.gate_proj.weight"),
                    format!("{p}.mlp.up_proj.weight"),
                ])?,
                down_proj: load_buf(&format!("{p}.mlp.down_proj.weight"))?,
            });
        }
        let final_norm = load_buf("norm.weight")?;

        // Precompute RoPE cos/sin tables [MAX_SEQ_LEN, HEAD_DIM/2] in FP32 (~16 MiB total)
        let half = HEAD_DIM / 2;
        let mut cos_h = vec![0.0f32; MAX_SEQ_LEN * half];
        let mut sin_h = vec![0.0f32; MAX_SEQ_LEN * half];
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| 1.0f32 / ROPE_THETA.powf((2 * i) as f32 / HEAD_DIM as f32))
            .collect();
        for pos in 0..MAX_SEQ_LEN {
            let p = pos as f32;
            for i in 0..half {
                let ang = p * inv_freq[i];
                cos_h[pos * half + i] = ang.cos();
                sin_h[pos * half + i] = ang.sin();
            }
        }
        let mut cos_tab = DeviceBuf::alloc(cos_h.len())?;
        let mut sin_tab = DeviceBuf::alloc(sin_h.len())?;
        cos_tab.copy_from_host(&cos_h, &stream)?;
        sin_tab.copy_from_host(&sin_h, &stream)?;
        stream.sync()?;

        let init_cap = 512usize;
        let qkv_dim = (NUM_Q_HEADS + 2 * NUM_KV_HEADS) * HEAD_DIM;
        let mut free_b = 0usize;
        let mut total_b = 0usize;
        let _ = unsafe { cuda::embed_cuda_mem_info(&raw mut free_b, &raw mut total_b) };
        info!(
            free_mib = format_args!("{:.1}", free_b as f64 / (1024.0 * 1024.0)),
            total_mib = format_args!("{:.1}", total_b as f64 / (1024.0 * 1024.0)),
            "Loaded Qwen3-Embedding-8B BF16 on RTX PRO 2000 Blackwell (embed_tokens in host mmap)"
        );

        Ok(Self {
            store,
            tokenizer,
            stream,
            cublas,
            layers,
            final_norm,
            cos_tab,
            sin_tab,
            scratch_cap: init_cap,
            h_buf: DeviceBuf::alloc(init_cap * HIDDEN_SIZE)?,
            norm_buf: DeviceBuf::alloc(init_cap * HIDDEN_SIZE)?,
            qkv_buf: DeviceBuf::alloc(init_cap * qkv_dim)?,
            attn_out: DeviceBuf::alloc(init_cap * HIDDEN_SIZE)?,
            o_out: DeviceBuf::alloc(init_cap * HIDDEN_SIZE)?,
            gate_up: DeviceBuf::alloc(init_cap * 2 * INTERMEDIATE_SIZE)?,
            swiglu_out: DeviceBuf::alloc(init_cap * INTERMEDIATE_SIZE)?,
        })
    }

    fn ensure_scratch(&mut self, seq_len: usize) -> Result<()> {
        if seq_len <= self.scratch_cap {
            return Ok(());
        }
        let cap = seq_len.next_power_of_two().min(MAX_SEQ_LEN);
        let qkv_dim = (NUM_Q_HEADS + 2 * NUM_KV_HEADS) * HEAD_DIM;
        self.h_buf = DeviceBuf::alloc(cap * HIDDEN_SIZE)?;
        self.norm_buf = DeviceBuf::alloc(cap * HIDDEN_SIZE)?;
        self.qkv_buf = DeviceBuf::alloc(cap * qkv_dim)?;
        self.attn_out = DeviceBuf::alloc(cap * HIDDEN_SIZE)?;
        self.o_out = DeviceBuf::alloc(cap * HIDDEN_SIZE)?;
        self.gate_up = DeviceBuf::alloc(cap * 2 * INTERMEDIATE_SIZE)?;
        self.swiglu_out = DeviceBuf::alloc(cap * INTERMEDIATE_SIZE)?;
        self.scratch_cap = cap;
        Ok(())
    }

    pub fn embed_one(&mut self, text: &str, dimensions: Option<usize>) -> Result<(Vec<f32>, usize)> {
        let enc = self
            .tokenizer
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!("tokenize failed: {e}"))?;
        let mut ids: Vec<u32> = enc.get_ids().to_vec();
        if ids.len() >= MAX_SEQ_LEN {
            ids.truncate(MAX_SEQ_LEN - 1);
        }
        if ids.last().copied() != Some(EOS_TOKEN_ID) {
            ids.push(EOS_TOKEN_ID);
        }
        let seq_len = ids.len();
        self.ensure_scratch(seq_len)?;

        // Gather input embeddings from host mmap RAM (saves 1.18 GiB RTX 2000 VRAM!)
        let emb_table = self.store.tensor_u16("embed_tokens.weight")?;
        let mut host_h = vec![0u16; seq_len * HIDDEN_SIZE];
        for (t, &tid) in ids.iter().enumerate() {
            let idx = (tid as usize).min(VOCAB_SIZE - 1);
            let src = &emb_table[idx * HIDDEN_SIZE..(idx + 1) * HIDDEN_SIZE];
            host_h[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE].copy_from_slice(src);
        }
        self.h_buf.copy_from_host(&host_h, &self.stream)?;

        let qkv_dim = ((NUM_Q_HEADS + 2 * NUM_KV_HEADS) * HEAD_DIM) as i32;
        let d = HIDDEN_SIZE as i32;
        let inter = INTERMEDIATE_SIZE as i32;
        let t_i32 = seq_len as i32;
        let st = self.stream.raw();
        let cb = self.cublas.raw();

        for layer in &self.layers {
            cuda::check(
                unsafe {
                    cuda::embed_rmsnorm_bf16(
                        self.h_buf.as_ptr(),
                        layer.input_norm.as_ptr(),
                        self.norm_buf.as_mut_ptr(),
                        t_i32,
                        d,
                        RMS_NORM_EPS,
                        st,
                    )
                },
                "input_rmsnorm",
            )?;
            cuda::check(
                unsafe {
                    cuda::embed_gemm_bf16(
                        cb,
                        self.norm_buf.as_ptr(),
                        layer.qkv_proj.as_ptr(),
                        self.qkv_buf.as_mut_ptr(),
                        t_i32,
                        qkv_dim,
                        d,
                    )
                },
                "qkv_gemm",
            )?;
            cuda::check(
                unsafe {
                    cuda::embed_qkv_qk_norm_rope_bf16(
                        self.qkv_buf.as_mut_ptr(),
                        layer.q_norm.as_ptr(),
                        layer.k_norm.as_ptr(),
                        self.cos_tab.as_ptr(),
                        self.sin_tab.as_ptr(),
                        t_i32,
                        NUM_Q_HEADS as i32,
                        NUM_KV_HEADS as i32,
                        HEAD_DIM as i32,
                        RMS_NORM_EPS,
                        st,
                    )
                },
                "qk_norm_rope",
            )?;
            cuda::check(
                unsafe {
                    cuda::embed_gqa_causal_attn_bf16(
                        self.qkv_buf.as_ptr(),
                        self.attn_out.as_mut_ptr(),
                        t_i32,
                        NUM_Q_HEADS as i32,
                        NUM_KV_HEADS as i32,
                        HEAD_DIM as i32,
                        st,
                    )
                },
                "gqa_attn",
            )?;
            cuda::check(
                unsafe {
                    cuda::embed_gemm_bf16(
                        cb,
                        self.attn_out.as_ptr(),
                        layer.o_proj.as_ptr(),
                        self.o_out.as_mut_ptr(),
                        t_i32,
                        d,
                        d,
                    )
                },
                "o_proj",
            )?;
            cuda::check(
                unsafe {
                    cuda::embed_residual_add_bf16(
                        self.h_buf.as_mut_ptr(),
                        self.o_out.as_ptr(),
                        seq_len * HIDDEN_SIZE,
                        st,
                    )
                },
                "attn_res",
            )?;

            cuda::check(
                unsafe {
                    cuda::embed_rmsnorm_bf16(
                        self.h_buf.as_ptr(),
                        layer.post_norm.as_ptr(),
                        self.norm_buf.as_mut_ptr(),
                        t_i32,
                        d,
                        RMS_NORM_EPS,
                        st,
                    )
                },
                "post_rmsnorm",
            )?;
            cuda::check(
                unsafe {
                    cuda::embed_gemm_bf16(
                        cb,
                        self.norm_buf.as_ptr(),
                        layer.w13_proj.as_ptr(),
                        self.gate_up.as_mut_ptr(),
                        t_i32,
                        2 * inter,
                        d,
                    )
                },
                "w13_gemm",
            )?;
            cuda::check(
                unsafe {
                    cuda::embed_swiglu_packed_bf16(
                        self.gate_up.as_ptr(),
                        self.swiglu_out.as_mut_ptr(),
                        t_i32,
                        inter,
                        st,
                    )
                },
                "swiglu",
            )?;
            cuda::check(
                unsafe {
                    cuda::embed_gemm_bf16(
                        cb,
                        self.swiglu_out.as_ptr(),
                        layer.down_proj.as_ptr(),
                        self.o_out.as_mut_ptr(),
                        t_i32,
                        d,
                        inter,
                    )
                },
                "down_proj",
            )?;
            cuda::check(
                unsafe {
                    cuda::embed_residual_add_bf16(
                        self.h_buf.as_mut_ptr(),
                        self.o_out.as_ptr(),
                        seq_len * HIDDEN_SIZE,
                        st,
                    )
                },
                "mlp_res",
            )?;
        }

        // Final RMSNorm on ONLY the last token (last-token pooling!)
        let last_off = (seq_len - 1) * HIDDEN_SIZE;
        cuda::check(
            unsafe {
                cuda::embed_rmsnorm_bf16(
                    self.h_buf.as_ptr().add(last_off),
                    self.final_norm.as_ptr(),
                    self.norm_buf.as_mut_ptr(),
                    1,
                    d,
                    RMS_NORM_EPS,
                    st,
                )
            },
            "final_rmsnorm",
        )?;
        let mut last_bf16 = vec![0u16; HIDDEN_SIZE];
        self.norm_buf.copy_to_host(&mut last_bf16, &self.stream)?;
        self.stream.sync()?;

        let dim = dimensions.unwrap_or(HIDDEN_SIZE).clamp(32, HIDDEN_SIZE);
        let mut out = Vec::with_capacity(dim);
        let mut norm_sq = 0.0f64;
        for &bits in &last_bf16[..dim] {
            let v = bf16::from_bits(bits).to_f32();
            norm_sq += f64::from(v) * f64::from(v);
            out.push(v);
        }
        let inv = if norm_sq > 0.0 {
            (1.0 / norm_sq.sqrt()) as f32
        } else {
            1.0
        };
        for v in &mut out {
            *v *= inv;
        }
        Ok((out, seq_len))
    }
}

pub enum EmbedBackend {
    Gpu(Box<Qwen3EmbedGpu>),
    Mock,
}

impl EmbedBackend {
    pub fn backend_name(&self) -> &'static str {
        match self {
            Self::Gpu(_) => "rtx2000_sm120a_bf16",
            Self::Mock => "mock_cpu",
        }
    }

    pub fn embed_one(&mut self, text: &str, dimensions: Option<usize>) -> Result<(Vec<f32>, usize)> {
        match self {
            Self::Gpu(g) => g.embed_one(text, dimensions),
            Self::Mock => {
                let dim = dimensions.unwrap_or(HIDDEN_SIZE).clamp(32, HIDDEN_SIZE);
                let mut h: u64 = 0x9E37_79B9_7F4A_7C15;
                for b in text.as_bytes() {
                    h ^= u64::from(*b);
                    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
                }
                let mut v = Vec::with_capacity(dim);
                let mut norm_sq = 0.0f64;
                for _ in 0..dim {
                    h = h.wrapping_add(0x9E37_79B9_7F4A_7C15);
                    let mut z = h;
                    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    let f = ((z >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0;
                    norm_sq += f64::from(f) * f64::from(f);
                    v.push(f);
                }
                let inv = (1.0 / norm_sq.sqrt().max(1e-12)) as f32;
                for x in &mut v {
                    *x *= inv;
                }
                Ok((v, text.split_whitespace().count().max(1)))
            }
        }
    }
}
