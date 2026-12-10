//! Checkpoint validation, layer placement and runner initialization.

use super::{
    compressor_gpu, dspark_layer_gpu,
    Arc, COMP_STATE_RING, Cell, CompressorWeights, Context, CudaEvent, CudaStream, DType,
    DecodeSelectedValues, DeviceBuf, DsGgufType, DsparkLayerWeights, DsparkState,
    EXPERT_ALLOC_PADDING_BYTES, EXP_STRIDE, EXP_W1_OFF, EXP_W1_SC_OFF, EXP_W2_OFF,
    EXP_W2_SC_OFF, EXP_W3_OFF, EXP_W3_SC_OFF, EngramGateWeights, EngramHasher,
    EngramLayerWeights, EngramTables, GGUF_DECODE_ROWS, GGUF_DEFAULT_BF16_MIN_ROWS,
    GGUF_EXPERT_RESERVE_BYTES, GGUF_GRAPH_HEADROOM_BYTES, GGUF_INDEXER_ROWS,
    GGUF_UPLOAD_CHUNK_BYTES, GgufActivationMode, GgufBf16ExpertPrefill, GgufColdExpertSlabs,
    GgufDecodeGraph, GgufEmbedding, GgufEngramWorker, GgufExperts, GgufPipeline,
    GgufPrefillLayout, GgufPrefillProfile, GgufWeightStore, GpuExecCtx, HashMap, HostPinning, IndexerWeights, Instant,
    LayerWeights, LiveExperts, MAX_PREFIX_WIN_BLOCKS_PER_SNAP, PREFIX_WIN_BLOCK, PinnedArena,
    PinnedHostBuf, PrefillIndexKeyMirror, RIG_ACTUAL_MAX_CONTEXT_TOKENS, RefCell, Result,
    RigCluster, RigModelRunner, ScratchBuffers, ScratchPlacement, VecDeque, WINDOW_RING_CAP,
    WinBlockBouncePool, bail, bf16, bf16_values, check_cuda, dfly2, ds41, ensure,
    expert_priority_order, expert_profile_counts, ffi, gguf_bool_env, gguf_format,
    head_shards, info, kv_source_for_layer, load_f32_vram, load_grouped_projection,
    load_projection, load_stacked_projections, load_u16_vram, pack_expert_into_slot, peer_rows,
    precompute_yarn_cos_sin, tensor_meta,
};
use crate::nums::{count_i32, idx_usize, len_usize, size_f32, size_f64, slot_i16};
use rayon::prelude::*;

/// Builds the six weight and scale pointers of one packed MXFP4 expert slot.
///
/// `slot_base` is the first byte of an `EXP_STRIDE`-byte slot in an HBM or pinned host slab.
/// The pointers are only computed here and never dereferenced on the host, so wrapping
/// arithmetic is enough; the CUDA kernels read them.
pub(super) fn expert_slot_ptrs(slot_base: *const u8, is_hbm: i32) -> ffi::DsMxfp4ExpertPtrs {
    ffi::DsMxfp4ExpertPtrs {
        w1: slot_base.wrapping_add(EXP_W1_OFF),
        w1_scale: slot_base.wrapping_add(EXP_W1_SC_OFF),
        w2: slot_base.wrapping_add(EXP_W2_OFF),
        w2_scale: slot_base.wrapping_add(EXP_W2_SC_OFF),
        w3: slot_base.wrapping_add(EXP_W3_OFF),
        w3_scale: slot_base.wrapping_add(EXP_W3_SC_OFF),
        is_hbm,
    }
}

/// When `load_layer_slabs` uploads a layer's GGUF routed experts.
#[derive(Clone, Copy, PartialEq, Eq)]
enum GgufExpertUpload {
    /// Upload them together with the layer's dense weights.
    WithLayer,
    /// Leave them for the later per-GPU expert placement pass.
    Deferred,
}

#[expect(
    clippy::too_many_arguments,
    reason = "private loader shared by the probe and full paths; each argument is a distinct \
              load input"
)]
#[expect(
    clippy::too_many_lines,
    reason = "one sequential load of a layer's expert slabs and dense weights; splitting it \
              would only thread the same locals through helpers"
)]
fn load_layer_slabs(
    store: &GgufWeightStore,
    layer_id: usize,
    max_experts: usize,
    hot_hbm_experts: usize,
    seed_hits: Option<&[u64]>,
    gguf_expert_upload: GgufExpertUpload,
    staging: &mut PinnedHostBuf<u8>,
    stream: &CudaStream,
    on_phase: &mut dyn FnMut(&str),
) -> Result<(LayerWeights, usize, usize)> {
    let p = format!("layers.{layer_id}");
    let first = tensor_meta(store, &format!("{p}.ffn.experts.0.w1.weight"))?;
    let legacy = first.dtype == DType::MXFP4;
    let (gguf_experts, native_hot) = if legacy || gguf_expert_upload == GgufExpertUpload::Deferred {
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
        // Little-endian F32 values, read without assuming the mapped bytes are 4-byte aligned.
        let biases: &[[u8; 4]] = bias_bytes.as_chunks::<4>().0;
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
                sp.sqrt() + f32::from_le_bytes(biases[e])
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
        // The address crosses into the rayon workers as an integer; each worker rebuilds the
        // pointer from the exposed provenance.
        let stage_base = staging.as_mut_ptr().expose_provenance();
        hbm_work.into_par_iter().try_for_each(|(slot_idx, orig_e, _)| {
            let ep = format!("{p}.ffn.experts.{orig_e}");
            let slot_ptr = std::ptr::with_exposed_provenance_mut::<u8>(stage_base)
                .wrapping_add(slot_idx * EXP_STRIDE);
            // SAFETY: Callers size `staging` for at least `hot_hbm_experts` slots (the probe
            // passes 12 slots for 12 hot experts; the full loader passes 0 hot experts), so slot
            // `slot_idx < hbm_exp` lies inside it. Every worker gets a distinct `slot_idx`, so the
            // mutable slices are disjoint, and `staging` stays borrowed until the workers join.
            let slot = unsafe { std::slice::from_raw_parts_mut(slot_ptr, EXP_STRIDE) };
            pack_expert_into_slot(store, &ep, slot)
        })?;
        // This measures allocation/enqueue on the host, not isolated GPU copy latency:
        // the H2D transfer still overlaps cold packing, and we keep the existing sync below.
        on_phase("Allocating HBM / enqueueing hot-weight transfers");
        let mut dev_slab = DeviceBuf::<u8>::alloc(hbm_bytes)?;
        check_cuda(
            // SAFETY: `dev_slab` was just allocated with `hbm_bytes` bytes and the packed
            // `staging` prefix holds the same `hbm_bytes` (see the packing above). The copy is
            // ordered on `stream`, which is synced before this function returns and before
            // `staging` is reused.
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
        hbm_slot_of[orig_e] = slot_i16(slot_idx);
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
        // The address crosses into the rayon workers as an integer; each worker rebuilds the
        // pointer from the exposed provenance.
        let uva_base = uva_slab.as_mut_ptr().expose_provenance();
        uva_work.into_par_iter().try_for_each(|(slot_idx, orig_e, _)| {
            let ep = format!("{p}.ffn.experts.{orig_e}");
            let slot_ptr = std::ptr::with_exposed_provenance_mut::<u8>(uva_base)
                .wrapping_add(slot_idx * EXP_STRIDE);
            // SAFETY: `uva_slab` holds `uva_total_slots >= uva_exp` slots and
            // `slot_idx < uva_ids.len() == uva_exp`, so the slot lies inside it. Every worker
            // gets a distinct `slot_idx`, so the mutable slices are disjoint, and `uva_slab`
            // outlives the workers.
            let slot = unsafe { std::slice::from_raw_parts_mut(slot_ptr, EXP_STRIDE) };
            pack_expert_into_slot(store, &ep, slot)
        })?;
        for (slot_idx, &orig_e) in uva_ids.iter().enumerate() {
            uva_backing_slot[orig_e] = slot_i16(slot_idx);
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
            ptrs[orig_e] = expert_slot_ptrs(base.wrapping_add(slot_idx * EXP_STRIDE), 1);
        }
    }
    if let Some(ref uva_slab) = uva_expert_slab {
        let base = uva_slab.as_ptr();
        for (slot_idx, &orig_e) in uva_ids.iter().enumerate() {
            ptrs[orig_e] = expert_slot_ptrs(base.wrapping_add(slot_idx * EXP_STRIDE), 0);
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
        let src_i = kv_src_idx.expect("compressor layers 2, 8, 14 and 20 follow KV source layer 2");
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
            kv_src_idx: kv_src_idx.expect("indexer layers 2..=36 follow KV source layer 2"),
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
            (idx_usize(w.n), idx_usize(w.k)) == (n, k),
            "{p}.{name}: expected [{n}, {k}], found [{}, {}]", w.n, w.k
        );
    }
    on_phase("Finishing layer transfers & layout kernels (GPU wait)");
    stream.sync()?;

    let hot = hbm_exp + native_hot;
    Ok((lw, hot, max_experts - hot))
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
            free_bytes / (1024 * 1024) >= len_usize(required_mib),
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
    #[expect(
        clippy::too_many_lines,
        reason = "mostly the runner struct literal; splitting it would not make the probe setup \
                  clearer"
    )]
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
        // SAFETY: `init_rig` has selected and initialized GPU 0 on this thread; the call takes
        // no arguments and only creates the process-wide cuBLASLt handle.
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
            GgufExpertUpload::WithLayer,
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
            .map(|i| bf16::from_f32((size_f32(i % 31) - 15.0) * 0.05).to_bits())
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
            prefix_disk: None,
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
        on_phase: F,
    ) -> Result<Self> {
        Self::load_full_with_engram_and_context(
            store,
            engram_hasher,
            max_batch,
            RIG_ACTUAL_MAX_CONTEXT_TOKENS,
            on_phase,
        )
    }

    /// Load the full checkpoint with startup progress, an optional Engram hasher, and a
    /// supported per-request context window (`256K`, `512K`, or `1M` tokens).
    ///
    /// # Errors
    /// Returns an error if the checkpoint, context window, rig state, or Engram metadata is incompatible.
    pub fn load_full_with_engram_and_context<F: FnMut(&str)>(
        store: Arc<GgufWeightStore>,
        engram_hasher: Option<Arc<EngramHasher>>,
        max_batch: usize,
        max_context_tokens: usize,
        mut on_phase: F,
    ) -> Result<Self> {
        let max_context_tokens = super::validate_context_window(max_context_tokens)?;
        let engram_hasher = engram_hasher.map_or_else(
            || EngramHasher::from_model_dir(store.model_dir()).map(Arc::new),
            Ok,
        )?;
        Self::load_full_inner(store, engram_hasher, max_batch, max_context_tokens, &mut on_phase)
    }

    /// Loads one GPU's pipeline layers and places their routed experts in VRAM or host memory.
    ///
    /// `backbone_rows` is the number of rows a backbone layer routes per decode step (six with
    /// `DSpark` verify, one without); it weighs each expert's chance of being touched.
    #[expect(
        clippy::too_many_arguments,
        reason = "per-GPU loader run on its own scoped thread; each argument is a distinct input"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "one sequential placement pass over two strategies; splitting it would only \
                  thread the same locals through helpers"
    )]
    fn load_gguf_gpu_layers(
        store: &GgufWeightStore,
        device: RigCluster,
        gpu: usize,
        stage: &mut GpuExecCtx,
        cold_banks: usize,
        backbone_rows: i32,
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
                GgufExpertUpload::Deferred,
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
            let bb_rows = backbone_rows;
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
                    let q = (size_f64(ds41::NUM_EXPERTS_PER_TOK) * p).min(1.0);
                    let hit_score = 1.0 - (1.0 - q).powi(bb_rows);
                    let bytes = mats
                        .iter()
                        .map(|m| m.bytes.len().next_multiple_of(16))
                        .sum::<usize>();
                    items.push((hit_score, bytes, false, local_idx, expert));
                }
            }
            if let (Some((m_lid, entries)), Some(counts)) = (&mtp_matrices, &mtp_profile) {
                let sum: f64 = counts.iter().map(|&c| f64::from(c)).sum::<f64>().max(1.0);
                for (expert, mats) in entries.iter().enumerate() {
                    let p = f64::from(counts[expert]) / sum;
                    let q = (size_f64(ds41::DSPARK_NUM_EXPERTS_PER_TOK) * p).min(1.0);
                    let hit_score =
                        dspark_weight * (1.0 - (1.0 - q).powi(count_i32(ds41::DSPARK_BLOCK_SIZE)));
                    let bytes = mats
                        .iter()
                        .map(|m| m.bytes.len().next_multiple_of(16))
                        .sum::<usize>();
                    items.push((hit_score, bytes, true, *m_lid, expert));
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
                            let (mut hot, _, host_bytes) =
                                GgufExperts::select_resident_experts(entries, order, budget);
                            let Some(limit) = live_slots else {
                                return host_bytes;
                            };
                            let slots = LiveExperts::reserve(entries, &mut hot, profile, limit);
                            host_bytes + slots.len()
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

    #[expect(
        clippy::too_many_lines,
        reason = "one ordered startup sequence (rig checks, KV, weights, drafters, runner); the \
                  order is the documented VRAM placement order"
    )]
    #[expect(
        clippy::needless_pass_by_value,
        reason = "takes over the public loader's `Arc`; borrowing it would move the warning to \
                  that public signature"
    )]
    fn load_full_inner(
        owned_store: Arc<GgufWeightStore>,
        engram_hasher: Arc<EngramHasher>,
        max_batch: usize,
        max_context_tokens: usize,
        on_phase: &mut dyn FnMut(&str),
    ) -> Result<Self> {
        // Maya-S decode reuses recently staged cold experts per layer. The rings are
        // reserved before expert placement, so the knapsack spends only what remains.
        // Eight slots per layer (about 1 GiB per GPU) measured 59.4 ms per drafted
        // step against 59.9 ms with four and 62.1 ms without a ring.
        const DECODE_RING_SLOTS: i32 = 8;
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
        let exact_reference = gguf_bool_env("DS_GGUF_EXACT_REF")? == Some(true);
        let pipeline_verify =
            gguf_bool_env("DS_GGUF_PIPELINE_VERIFY")?.unwrap_or(true) && !exact_reference;
        // Short prompts use packed weights to preserve the measured generation quality.
        let bf16_dense_min_rows = (!exact_reference).then_some(GGUF_DEFAULT_BF16_MIN_ROWS);
        let bf16_expert_prefill = GgufBf16ExpertPrefill::for_precision_mode(exact_reference);
        let mut gpu_contexts = Vec::with_capacity(ds_config::hw::NUM_GPUS);
        for gpu in 0..ds_config::hw::NUM_GPUS {
            gpu_contexts.push(GpuExecCtx::new(
                &device,
                gpu,
                max_batch,
                max_context_tokens,
                prefill,
            )?);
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
        // Slots pin their compressed KV as requests need it; `DS_GGUF_EAGER_KV=1` pins all at load.
        let kv_pinning = if gguf_bool_env("DS_GGUF_EAGER_KV")? == Some(true) {
            HostPinning::Eager
        } else {
            HostPinning::OnDemand
        };
        let mut scratch = ScratchBuffers::alloc_for_device(
            0,
            max_batch,
            prefill.batch_rows(),
            0,
            max_context_tokens,
            ScratchPlacement::PipelineShared {
                window_rows: prefill.stage_rows,
                device_index,
                kv_pinning,
            },
        )?;

        let index_row_words = scratch.kv_format.index_row_words();
        // Reserve the canonical index on each compressor owner before placing experts,
        // plus a local peer replica for cross-GPU index consumers (source 3 on GPU 3 for
        // layers 32/36) so decode scoring stays in local VRAM instead of ~4 GB/s PCIe P2P.
        if device_index {
            for (source, &rows) in scratch.compress_max_lens.iter().enumerate() {
                let owner_gpu = compressor_gpu(source);
                device.set_device(owner_gpu)?;
                scratch
                    .device_index_keys
                    .push(DeviceBuf::alloc(max_batch * rows * index_row_words)?);
                let remote_consumer = ds41::INDEX_SOURCE_LAYER_IDS
                    .into_iter()
                    .filter_map(|layer| {
                        (kv_source_for_layer(layer) == Some(source))
                            .then_some(ds_config::hw::layer_gpu_index(layer))
                    })
                    .find(|&gpu| gpu != owner_gpu);
                if let Some(consumer_gpu) = remote_consumer
                    && device.peer_access_enabled(owner_gpu, consumer_gpu)
                {
                    device.set_device(consumer_gpu)?;
                    scratch.device_index_keys_mirrors[source] = Some((
                        consumer_gpu,
                        DeviceBuf::alloc(max_batch * rows * index_row_words)?,
                    ));
                }
            }
            device.set_device(0)?;
        }

        on_phase("Loading native GGUF weights across the four GPUs");
        if mirror_index_keys {
            for (gpu, stage) in gpus.iter_mut().enumerate() {
                if scratch.has_local_index_keys_for_gpu(gpu) {
                    continue;
                }
                let device_lens =
                    (!scratch.device_index_keys.is_empty()).then_some(&scratch.compress_max_lens);
                let rows = prefill.index_mirror_rows(gpu, device_lens);
                if rows > 0 {
                    device.set_device(gpu)?;
                    let keys = DeviceBuf::alloc(rows * index_row_words)?;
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
            && !activation_mode.decode;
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
            ensure!(
                !scratch.kv_format.packed(),
                "DFly2 reads BF16 compressed rows; set {}=reference-bf16 to use it",
                super::KV_FORMAT_ENV
            );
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
        // Scale Maya-S movable live-expert slots from aggregate host KV footprint
        // (units of one quarter-1M BF16 slot: 1M*4 = 16, 512K*8 = 16, 512K*4 = 8, 256K*8 = 8;
        // packed rows take 178 of BF16's 640 words, so packed 1M*4 is 4).
        // Each +4 slots/layer adds ~1.64 GiB pinned RAM; keeping <= 8 units frees
        // ~5+ GiB host RAM for 16 movable slots/layer while preserving the 6 GiB prefix guard.
        let kv_row_words = scratch.kv_format.compressed_row_words() + scratch.kv_format.index_row_words();
        let kv_quarter_m_units = (max_batch * max_context_tokens * kv_row_words)
            / (RIG_ACTUAL_MAX_CONTEXT_TOKENS / 4 * (ds41::HEAD_DIM + ds41::INDEX_HEAD_DIM));
        let large_layer_slots = if device_index && head.dtype == DType::Q8_0
            && dfly2.is_none() && !exact_reference
        {
            if kv_quarter_m_units <= 8 {
                16
            } else if kv_quarter_m_units <= 16 {
                8
            } else {
                4
            }
        } else {
            4
        };
        // On Maya-S (Q8_0 head, ~70+ GiB cold experts in host RAM), async cold-expert
        // prefill DMA reuses existing dequant_bf16_scratch (0 extra VRAM) to stream all
        // cold experts over PCIe 4.0 x16 instead of unbuffered zero-copy reads.
        if head.dtype == DType::Q8_0
            && !exact_reference
            && cold_banks == 0
            && std::env::var_os("DS_GGUF_PREFILL_DMA").is_none()
        {
            for (gpu, stage) in gpus.iter_mut().enumerate() {
                if stage.prefill_dma.is_none() {
                    device.set_device(gpu)?;
                    stage.prefill_dma = Some(super::GgufPrefillDma::new()?);
                }
            }
            device.set_device(0)?;
        }
        if head.dtype == DType::Q8_0 && !exact_reference && cold_banks == 0 {
            for (gpu, stage) in gpus.iter_mut().enumerate() {
                device.set_device(gpu)?;
                let (first, end) = ds_config::hw::PIPELINE_LAYER_RANGES[gpu];
                stage.decode_ring = Some(super::GgufDecodeRing::alloc(
                    end - first,
                    DECODE_RING_SLOTS,
                    &stage.stream,
                )?);
            }
            device.set_device(0)?;
        }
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
                            if use_dspark { 6 } else { 1 },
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
        // Layers 2..39: native YaRN RoPE frequencies (theta=160000, orig=65536, factor=16),
        // materialized up to `max_context_tokens` (256K, 512K, or 1M).
        let rope_cos_sin = precompute_yarn_cos_sin(
            ds41::QK_ROPE_HEAD_DIM,
            max_context_tokens,
            65_536,
            160_000.0,
            16.0,
            32.0,
            1.0,
        )?;
        // Layers 0..1 & DSpark: sliding-window base RoPE (theta=10000, no YaRN) up to `max_context_tokens`.
        let rope_cos_sin_sw = precompute_yarn_cos_sin(
            ds41::QK_ROPE_HEAD_DIM,
            max_context_tokens,
            0,
            10_000.0,
            16.0,
            32.0,
            1.0,
        )?;

        let host_index_bytes = scratch.index_k.iter().map(|b| b.len() * size_of::<u16>()).sum::<usize>();
        let host_cache_bytes = scratch
            .compress_kv
            .iter()
            .map(|cache| cache.len() * size_of::<u16>())
            .sum::<usize>()
            + host_index_bytes;
        let device_index_bytes = scratch
            .device_index_keys
            .iter()
            .map(|b| b.len() * size_of::<u16>())
            .sum::<usize>()
            + scratch
                .device_index_keys_mirrors
                .iter()
                .flatten()
                .map(|(_, b)| b.len() * size_of::<u16>())
                .sum::<usize>();
        info!(
            slots = max_batch,
            context_tokens = scratch.max_seq_len,
            kv_format = scratch.kv_format.name(),
            kv_bytes = host_cache_bytes + device_index_bytes.saturating_sub(host_index_bytes),
            host_cache_bytes,
            host_index_bytes,
            device_index_bytes,
            kv_pinning = ?kv_pinning,
            kv_host_pinned_bytes = scratch.kv_pinned_bytes(),
            "Reserved native KV"
        );
        scratch.check_full_request_fits()?;
        let win_bounce = Some(WinBlockBouncePool::alloc(layers.len())?);
        let prefix_window_rows = prefill
            .batch_rows()
            .min(MAX_PREFIX_WIN_BLOCKS_PER_SNAP * PREFIX_WIN_BLOCK);
        let prefix_bounce_elems = (layers.len() * (prefix_window_rows + ds41::SLIDING_WINDOW)
            + ds41::NUM_MTP_LAYERS * WINDOW_RING_CAP)
            * ds41::HEAD_DIM
            + 6 * COMP_STATE_RING * ds41::HEAD_DIM * 2;
        let prefix_bounce_u16 = Some(PinnedHostBuf::<u16>::alloc(prefix_bounce_elems)?);
        // The tier is optional: without it, snapshots stay RAM-only as before.
        let prefix_disk = super::PrefixDisk::open(store.model_dir())
            .inspect_err(|error| tracing::warn!(%error, "Prefix snapshots stay in RAM: the NVMe tier did not open"))
            .ok();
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
                greedy_head_graphs: RefCell::new(std::array::from_fn(|_| {
                    std::array::from_fn(|_| GgufDecodeGraph::Cold)
                })),
                engram,
                pipeline_verify,
                pair_verify,
                profile_batches: (std::env::var_os("DS_PROFILE_STEP").as_deref()
                    == Some(std::ffi::OsStr::new("1")))
                .then(|| Cell::new([false; GGUF_DECODE_ROWS])),
                profile_prefill: GgufPrefillProfile::from_env()?,
                prefill,
                activation_mode,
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
            prefix_disk,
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
}
