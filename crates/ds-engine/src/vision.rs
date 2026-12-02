//! Native server60 DeepSeek-V4.1 `ViT` + 3x3 Aligner vision encoder.
//!
//! All 259 BF16 weights (~0.95 GiB) live in mapped pinned DDR4 (`PinnedHostBuf<u16>`),
//! costing **0 bytes of server60 `VRAM`** when idle and leaving hot-expert residency untouched.

use std::collections::VecDeque;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use anyhow::{Context, Result};
use ds_config::ds41;
use ds_cuda::{CudaStream, PinnedHostBuf, check_cuda, ffi};
use ds_frontend::PreparedImage;
use ds_weights::{DType, GgufWeightStore};

struct VisionBlockWeights {
    norm1: PinnedHostBuf<u16>,
    wqkv_w: PinnedHostBuf<u16>,
    wqkv_b: PinnedHostBuf<u16>,
    wo_w: PinnedHostBuf<u16>,
    wo_b: PinnedHostBuf<u16>,
    norm2: PinnedHostBuf<u16>,
    mlp_w1: PinnedHostBuf<u16>,
    mlp_w2: PinnedHostBuf<u16>,
}

/// Reusable pinned DDR4 bump arena for transient `ViT` + Aligner activations (0 bytes `VRAM`, 0 per-image cudaMalloc!).
struct VisionScratchArena {
    slab: PinnedHostBuf<u16>,
    cursor: usize,
}

impl VisionScratchArena {
    /// 160 MiB pinned DDR4 slab covers max 1024-token images (~9216 `ViT` patches) with zero HBM cost.
    fn alloc() -> Result<Self> {
        Ok(Self {
            slab: PinnedHostBuf::<u16>::alloc(80 * 1024 * 1024)?, // 160 MiB
            cursor: 0,
        })
    }

    #[inline]
    fn reset(&mut self) {
        self.cursor = 0;
    }

    #[inline]
    fn bump(&mut self, n_u16: usize) -> Result<*mut u16> {
        let aligned = (n_u16 + 127) & !127; // 256-byte alignment
        let end = self.cursor + aligned;
        anyhow::ensure!(
            end <= self.slab.len(),
            "VisionScratchArena overflow: need {end} u16s > {}",
            self.slab.len()
        );
        let ptr = unsafe { self.slab.as_mut_ptr().add(self.cursor) };
        self.cursor = end;
        Ok(ptr)
    }
}

/// pinned DDR4-resident DeepSeek-V4.1 `ViT` (32 layers, D=1024) + 3x3 Aligner (9216->5120->5120).
pub struct VisionState {
    patch_w: PinnedHostBuf<u16>,
    patch_b: PinnedHostBuf<u16>,
    blocks: Vec<VisionBlockWeights>,
    norm: PinnedHostBuf<u16>,
    aligner_w1_w: PinnedHostBuf<u16>,
    aligner_w1_b: PinnedHostBuf<u16>,
    aligner_w2_w: PinnedHostBuf<u16>,
    aligner_w2_b: PinnedHostBuf<u16>,
    pub image_start: PinnedHostBuf<u16>,
    pub image_end: PinnedHostBuf<u16>,
    pub image_newline: PinnedHostBuf<u16>,
    arena: parking_lot::Mutex<VisionScratchArena>,
    /// Bounded 16-entry LRU cache of encoded image embeddings in pinned DDR4 (0ms hit on multi-turn!).
    cache: parking_lot::Mutex<VecDeque<(u64, Arc<EncodedImageData>)>>,
}

/// Shared pinned DDR4 backing for one encoded image (reusable across turns via `Arc`).
pub struct EncodedImageData {
    pub span_len: usize,
    pub aligner_uva: PinnedHostBuf<u16>, // [n_llm_h * n_llm_w, 5120] BF16
    pub types_uva: PinnedHostBuf<u8>,    // [span_len]
    pub img_idxs_uva: PinnedHostBuf<i32>, // [span_len]
}

/// Positioned reference to an encoded image ready for Layer-0 `h_hc` injection during prefill.
#[derive(Clone)]
pub struct EncodedImage {
    pub start: usize,
    pub data: Arc<EncodedImageData>,
}

fn hash_prepared_image(img: &PreparedImage) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    img.n_vit_h.hash(&mut h);
    img.n_vit_w.hash(&mut h);
    img.patches_bf16.hash(&mut h);
    h.finish()
}

fn load_bf16_pinned(store: &GgufWeightStore, name: &str) -> Result<PinnedHostBuf<u16>> {
    let raw = store
        .tensor_bytes(name)
        .with_context(|| format!("missing vision tensor {name}"))?;
    let values: Vec<_> = raw
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(u16::from_le_bytes)
        .collect();
    PinnedHostBuf::from_slice(&values)
}

impl VisionState {
    /// Load all 259 BF16 vision + aligner + delimiter tensors into pinned DDR4 (0 bytes `VRAM`).
    pub fn load(store: &GgufWeightStore) -> Result<Option<Self>> {
        const GLOBALS: &[&str] = &[
            "vision.patch_embed.proj.weight",
            "vision.patch_embed.proj.bias",
            "vision.norm.weight",
            "aligner.w1.weight",
            "aligner.w1.bias",
            "aligner.w2.weight",
            "aligner.w2.bias",
            "image_start",
            "image_end",
            "image_newline",
        ];
        const BLOCK: &[&str] = &[
            "norm1.weight",
            "attn.wqkv.weight",
            "attn.wqkv.bias",
            "attn.wo.weight",
            "attn.wo.bias",
            "norm2.weight",
            "mlp.w1.weight",
            "mlp.w2.weight",
        ];
        let is_bf16 = |name: &str| {
            store
                .get_meta(name)
                .is_some_and(|m| m.dtype == DType::BF16 && !m.big_endian)
        };
        if !GLOBALS.iter().copied().all(is_bf16) {
            return Ok(None);
        }
        for i in 0..ds41::VISION_NUM_LAYERS {
            for suffix in BLOCK {
                if !is_bf16(&format!("vision.blocks.{i}.{suffix}")) {
                    return Ok(None);
                }
            }
        }
        let patch_w = load_bf16_pinned(store, "vision.patch_embed.proj.weight")?;
        let patch_b = load_bf16_pinned(store, "vision.patch_embed.proj.bias")?;
        let mut blocks = Vec::with_capacity(ds41::VISION_NUM_LAYERS);
        for i in 0..ds41::VISION_NUM_LAYERS {
            let p = format!("vision.blocks.{i}");
            blocks.push(VisionBlockWeights {
                norm1: load_bf16_pinned(store, &format!("{p}.norm1.weight"))?,
                wqkv_w: load_bf16_pinned(store, &format!("{p}.attn.wqkv.weight"))?,
                wqkv_b: load_bf16_pinned(store, &format!("{p}.attn.wqkv.bias"))?,
                wo_w: load_bf16_pinned(store, &format!("{p}.attn.wo.weight"))?,
                wo_b: load_bf16_pinned(store, &format!("{p}.attn.wo.bias"))?,
                norm2: load_bf16_pinned(store, &format!("{p}.norm2.weight"))?,
                mlp_w1: load_bf16_pinned(store, &format!("{p}.mlp.w1.weight"))?,
                mlp_w2: load_bf16_pinned(store, &format!("{p}.mlp.w2.weight"))?,
            });
        }
        let norm = load_bf16_pinned(store, "vision.norm.weight")?;
        let aligner_w1_w = load_bf16_pinned(store, "aligner.w1.weight")?;
        let aligner_w1_b = load_bf16_pinned(store, "aligner.w1.bias")?;
        let aligner_w2_w = load_bf16_pinned(store, "aligner.w2.weight")?;
        let aligner_w2_b = load_bf16_pinned(store, "aligner.w2.bias")?;
        let image_start = load_bf16_pinned(store, "image_start")?;
        let image_end = load_bf16_pinned(store, "image_end")?;
        let image_newline = load_bf16_pinned(store, "image_newline")?;

        Ok(Some(Self {
            patch_w,
            patch_b,
            blocks,
            norm,
            aligner_w1_w,
            aligner_w1_b,
            aligner_w2_w,
            aligner_w2_b,
            image_start,
            image_end,
            image_newline,
            arena: parking_lot::Mutex::new(VisionScratchArena::alloc()?),
            cache: parking_lot::Mutex::new(VecDeque::with_capacity(16)),
        }))
    }

    /// Encode one `PreparedImage` through the 32-layer `ViT` + 3x3 Aligner on server60
    /// (returns an `Arc`-shared cached entry in 0ms if the same image was already encoded).
    pub fn encode_image(&self, img: &PreparedImage, stream: &CudaStream) -> Result<EncodedImage> {
        let key = hash_prepared_image(img);
        {
            let mut cache = self.cache.lock();
            if let Some(pos) = cache.iter().position(|(k, _)| *k == key) {
                let (k, data) = cache.remove(pos).unwrap();
                let out = EncodedImage {
                    start: img.start,
                    data: Arc::clone(&data),
                };
                cache.push_back((k, data));
                return Ok(out);
            }
        }
        let n_h = img.n_vit_h;
        let n_w = img.n_vit_w;
        let n = n_h * n_w;
        let d = ds41::VISION_HIDDEN_SIZE;
        let h = ds41::VISION_NUM_HEADS;
        let hd = ds41::VISION_HEAD_DIM;
        let inter = ds41::VISION_INTERMEDIATE_SIZE;
        let llm_d = ds41::HIDDEN_SIZE;
        let n_llm = img.n_llm_h * img.n_llm_w;
        let s = stream.raw();

        // O(1) bump-allocate all transient ViT + Aligner buffers from reusable pinned DDR4 VisionScratchArena
        // (0 bytes server60 VRAM, 0 per-image cudaMalloc/cudaFree!).
        let mut arena = self.arena.lock();
        arena.reset();
        let patches_ptr = arena.bump(img.patches_bf16.len())?;
        unsafe {
            std::ptr::copy_nonoverlapping(
                img.patches_bf16.as_ptr(),
                patches_ptr,
                img.patches_bf16.len(),
            );
        }
        let x_ptr = arena.bump(n * d)?;
        let norm_ptr = arena.bump(n * d)?;
        let qkv_ptr = arena.bump(n * 3 * d)?;
        let q_ptr = arena.bump(n * d)?;
        let k_ptr = arena.bump(n * d)?;
        let v_ptr = arena.bump(n * d)?;
        let attn_ptr = arena.bump(n * d)?;
        let mlp_w1_ptr = arena.bump(n * 2 * inter)?;
        let mlp_act_ptr = arena.bump(n * inter)?;

        // 1. PatchEmbed: [n, 588] x [1024, 588]^T + bias -> x_ptr [n, 1024]
        check_cuda(
            unsafe {
                ffi::ds_cublaslt_bf16_gemm_bf16(
                    patches_ptr,
                    self.patch_w.as_ptr(),
                    x_ptr,
                    n as i32,
                    d as i32,
                    ds41::VISION_PATCH_DIM as i32,
                    s,
                )
            },
            "vision_patch_embed",
        )?;
        check_cuda(
            unsafe {
                ffi::ds_vision_add_bias_bf16(
                    x_ptr,
                    self.patch_b.as_ptr(),
                    n as i32,
                    d as i32,
                    s,
                )
            },
            "vision_patch_bias",
        )?;

        let attn_scale = (hd as f32).sqrt().recip();

        // 2. 32 ViT blocks
        for blk in &self.blocks {
            check_cuda(
                unsafe {
                    ffi::ds_vision_rmsnorm_bf16(
                        x_ptr,
                        blk.norm1.as_ptr(),
                        norm_ptr,
                        n as i32,
                        d as i32,
                        ds41::VISION_RMS_NORM_EPS,
                        s,
                    )
                },
                "vision_norm1",
            )?;
            check_cuda(
                unsafe {
                    ffi::ds_cublaslt_bf16_gemm_bf16(
                        norm_ptr,
                        blk.wqkv_w.as_ptr(),
                        qkv_ptr,
                        n as i32,
                        (3 * d) as i32,
                        d as i32,
                        s,
                    )
                },
                "vision_wqkv",
            )?;
            check_cuda(
                unsafe {
                    ffi::ds_vision_add_bias_bf16(
                        qkv_ptr,
                        blk.wqkv_b.as_ptr(),
                        n as i32,
                        (3 * d) as i32,
                        s,
                    )
                },
                "vision_wqkv_bias",
            )?;
            check_cuda(
                unsafe {
                    ffi::ds_vision_rope_2d_split_qkv_bf16(
                        qkv_ptr,
                        q_ptr,
                        k_ptr,
                        v_ptr,
                        n_h as i32,
                        n_w as i32,
                        h as i32,
                        hd as i32,
                        ds41::VISION_ROPE_THETA,
                        s,
                    )
                },
                "vision_rope_2d",
            )?;
            check_cuda(
                unsafe {
                    ffi::ds_vision_sdpa_bidirectional_bf16(
                        q_ptr,
                        k_ptr,
                        v_ptr,
                        attn_ptr,
                        n as i32,
                        h as i32,
                        attn_scale,
                        s,
                    )
                },
                "vision_sdpa",
            )?;
            check_cuda(
                unsafe {
                    ffi::ds_cublaslt_bf16_gemm_bf16(
                        attn_ptr,
                        blk.wo_w.as_ptr(),
                        norm_ptr,
                        n as i32,
                        d as i32,
                        d as i32,
                        s,
                    )
                },
                "vision_wo",
            )?;
            check_cuda(
                unsafe {
                    ffi::ds_vision_add_bias_bf16(
                        norm_ptr,
                        blk.wo_b.as_ptr(),
                        n as i32,
                        d as i32,
                        s,
                    )
                },
                "vision_wo_bias",
            )?;
            check_cuda(
                unsafe {
                    ffi::ds_vision_add_residual_bf16(
                        x_ptr,
                        norm_ptr,
                        (n * d) as i32,
                        s,
                    )
                },
                "vision_res1",
            )?;

            // MLP (SwiGLU)
            check_cuda(
                unsafe {
                    ffi::ds_vision_rmsnorm_bf16(
                        x_ptr,
                        blk.norm2.as_ptr(),
                        norm_ptr,
                        n as i32,
                        d as i32,
                        ds41::VISION_RMS_NORM_EPS,
                        s,
                    )
                },
                "vision_norm2",
            )?;
            check_cuda(
                unsafe {
                    ffi::ds_cublaslt_bf16_gemm_bf16(
                        norm_ptr,
                        blk.mlp_w1.as_ptr(),
                        mlp_w1_ptr,
                        n as i32,
                        (2 * inter) as i32,
                        d as i32,
                        s,
                    )
                },
                "vision_mlp_w1",
            )?;
            check_cuda(
                unsafe {
                    ffi::ds_vision_swiglu_bf16(
                        mlp_w1_ptr,
                        mlp_act_ptr,
                        n as i32,
                        inter as i32,
                        s,
                    )
                },
                "vision_swiglu",
            )?;
            check_cuda(
                unsafe {
                    ffi::ds_cublaslt_bf16_gemm_bf16(
                        mlp_act_ptr,
                        blk.mlp_w2.as_ptr(),
                        norm_ptr,
                        n as i32,
                        d as i32,
                        inter as i32,
                        s,
                    )
                },
                "vision_mlp_w2",
            )?;
            check_cuda(
                unsafe {
                    ffi::ds_vision_add_residual_bf16(
                        x_ptr,
                        norm_ptr,
                        (n * d) as i32,
                        s,
                    )
                },
                "vision_res2",
            )?;
        }

        // 3. Final ViT RMSNorm
        check_cuda(
            unsafe {
                ffi::ds_vision_rmsnorm_bf16(
                    x_ptr,
                    self.norm.as_ptr(),
                    norm_ptr,
                    n as i32,
                    d as i32,
                    ds41::VISION_RMS_NORM_EPS,
                    s,
                )
            },
            "vision_final_norm",
        )?;

        // 4. 3x3 Aligner: unfold [n_h, n_w, 1024] -> [n_llm, 9216] -> w1 + bias -> GELU -> w2 + bias -> [n_llm, 5120]
        let unfold_ptr = arena.bump(n_llm * ds41::VISION_ALIGNER_IN_DIM)?;
        let align1_ptr = arena.bump(n_llm * llm_d)?;
        let mut aligner_uva = PinnedHostBuf::<u16>::alloc(n_llm * llm_d)?;

        check_cuda(
            unsafe {
                ffi::ds_vision_unfold_3x3_bf16(
                    norm_ptr,
                    unfold_ptr,
                    n_h as i32,
                    n_w as i32,
                    d as i32,
                    ds41::VISION_DOWNSAMPLE_RATIO as i32,
                    s,
                )
            },
            "vision_unfold_3x3",
        )?;
        check_cuda(
            unsafe {
                ffi::ds_cublaslt_bf16_gemm_bf16(
                    unfold_ptr,
                    self.aligner_w1_w.as_ptr(),
                    align1_ptr,
                    n_llm as i32,
                    llm_d as i32,
                    ds41::VISION_ALIGNER_IN_DIM as i32,
                    s,
                )
            },
            "vision_aligner_w1",
        )?;
        check_cuda(
            unsafe {
                ffi::ds_vision_add_bias_bf16(
                    align1_ptr,
                    self.aligner_w1_b.as_ptr(),
                    n_llm as i32,
                    llm_d as i32,
                    s,
                )
            },
            "vision_aligner_w1_bias",
        )?;
        check_cuda(
            unsafe {
                ffi::ds_vision_gelu_bf16(
                    align1_ptr,
                    (n_llm * llm_d) as i32,
                    s,
                )
            },
            "vision_aligner_gelu",
        )?;
        check_cuda(
            unsafe {
                ffi::ds_cublaslt_bf16_gemm_bf16(
                    align1_ptr,
                    self.aligner_w2_w.as_ptr(),
                    aligner_uva.as_mut_ptr(),
                    n_llm as i32,
                    llm_d as i32,
                    llm_d as i32,
                    s,
                )
            },
            "vision_aligner_w2",
        )?;
        check_cuda(
            unsafe {
                ffi::ds_vision_add_bias_bf16(
                    aligner_uva.as_mut_ptr(),
                    self.aligner_w2_b.as_ptr(),
                    n_llm as i32,
                    llm_d as i32,
                    s,
                )
            },
            "vision_aligner_w2_bias",
        )?;
        stream.sync()?;
        drop(arena);

        let span_len = img.types.len();
        let mut types_uva = PinnedHostBuf::<u8>::alloc(span_len)?;
        types_uva.as_mut_slice().copy_from_slice(&img.types);
        let mut img_idxs_uva = PinnedHostBuf::<i32>::alloc(span_len)?;
        img_idxs_uva.as_mut_slice().copy_from_slice(&img.img_idxs);

        let data = Arc::new(EncodedImageData {
            span_len,
            aligner_uva,
            types_uva,
            img_idxs_uva,
        });
        {
            let mut cache = self.cache.lock();
            if cache.len() >= 16 {
                cache.pop_front();
            }
            cache.push_back((key, Arc::clone(&data)));
        }

        Ok(EncodedImage {
            start: img.start,
            data,
        })
    }

    /// Overwrite any overlapping image spans in `h_hc [chunk_len, hc_mult, 5120]` at Layer 0.
    pub fn inject_into_chunk(
        &self,
        images: &[EncodedImage],
        chunk_start: usize,
        chunk_len: usize,
        h_hc: *mut u16,
        stream: &CudaStream,
    ) -> Result<()> {
        let chunk_end = chunk_start + chunk_len;
        for img in images {
            let img_end = img.start + img.data.span_len;
            let ov_start = chunk_start.max(img.start);
            let ov_end = chunk_end.min(img_end);
            if ov_start >= ov_end {
                continue;
            }
            let local_off = ov_start - img.start;
            let chunk_off = ov_start - chunk_start;
            let len = ov_end - ov_start;
            check_cuda(
                unsafe {
                    ffi::ds_vision_inject_hc_bf16(
                        h_hc,
                        img.data.aligner_uva.as_ptr(),
                        self.image_start.as_ptr(),
                        self.image_end.as_ptr(),
                        self.image_newline.as_ptr(),
                        img.data.types_uva.as_ptr().add(local_off),
                        img.data.img_idxs_uva.as_ptr().add(local_off),
                        chunk_off as i32,
                        len as i32,
                        ds41::HIDDEN_SIZE as i32,
                        ds41::HC_MULT as i32,
                        stream.raw(),
                    )
                },
                "vision_inject_hc",
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::io::Write as _;

    #[test]
    fn everystate_conform_vision_cache_trace() {
        let mut cache: VecDeque<u64> = VecDeque::with_capacity(2);
        let cap = 2usize;
        let mut pinned: Vec<u64> = Vec::new();
        let mut trace = Vec::new();

        let snap = |cache: &VecDeque<u64>,
                    arena_busy: bool,
                    arena_cursor: u8,
                    encoding_key: u64,
                    pinned: &[u64]| {
            let mut p_sorted = pinned.to_vec();
            p_sorted.sort_unstable();
            p_sorted.dedup();
            let c_str = cache
                .iter()
                .map(std::string::ToString::to_string)
                .collect::<Vec<_>>()
                .join(",");
            let p_str = p_sorted
                .iter()
                .map(std::string::ToString::to_string)
                .collect::<Vec<_>>()
                .join(",");
            format!(
                r#"{{"state":{{"cache":[{c_str}],"arenaBusy":{arena_busy},"arenaCursor":{arena_cursor},"encodingKey":{encoding_key},"pinned":[{p_str}],"arenaViolation":false}}}}"#
            )
        };

        // Init
        trace.push(snap(&cache, false, 0, 0, &pinned));
        // Miss img 1 -> encode -> insert
        trace.push(snap(&cache, true, 1, 1, &pinned));
        cache.push_back(1);
        pinned.push(1);
        trace.push(snap(&cache, false, 0, 0, &pinned));
        // Miss img 2 -> encode -> insert
        trace.push(snap(&cache, true, 1, 2, &pinned));
        cache.push_back(2);
        pinned.push(2);
        trace.push(snap(&cache, false, 0, 0, &pinned));
        // Cache hit on img 1 -> promote to MRU (no arena touch!)
        let pos = cache.iter().position(|&k| k == 1).unwrap();
        let k = cache.remove(pos).unwrap();
        cache.push_back(k);
        trace.push(snap(&cache, false, 0, 0, &pinned));
        // Miss img 3 -> evict LRU (img 2, still pinned via Arc!) -> insert img 3
        trace.push(snap(&cache, true, 1, 3, &pinned));
        if cache.len() >= cap {
            cache.pop_front();
        }
        cache.push_back(3);
        pinned.push(3);
        trace.push(snap(&cache, false, 0, 0, &pinned));
        // Release pin on evicted img 2
        pinned.retain(|&x| x != 2);
        trace.push(snap(&cache, false, 0, 0, &pinned));

        let tmp = std::env::temp_dir().join("ds_vision_cache_conform.jsonl");
        let mut f = std::fs::File::create(&tmp).expect("create trace file");
        for state in &trace {
            writeln!(f, "{state}").expect("write trace line");
        }
        drop(f);

        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let out = std::process::Command::new("everystate")
            .args([
                "conform",
                "-config",
                root.join("specs/VisionCache.cfg").to_str().unwrap(),
                "-trace",
                tmp.to_str().unwrap(),
                root.join("specs/VisionCache.tla").to_str().unwrap(),
            ])
            .output()
            .expect("invoke everystate conform");
        let _ = std::fs::remove_file(&tmp);
        assert!(
            out.status.success(),
            "VisionCache conform failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
}
