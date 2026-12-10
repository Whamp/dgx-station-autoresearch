//! Record one layer of attention, routing and expert computation.

use super::{
    COMP_STATE_RING, Context, CudaStream, DeviceBuf, ENGRAM_ROW_ELEMS, GGUF_COLD_SLAB_MIN_ROWS,
    GGUF_DECODE_ROWS, GGUF_INDEXER_ROWS, GgufColdExpertBank, GgufDecodeStage, GgufExpertPrefill,
    GgufMatmul,
    GgufPrefillResidualBuffers, GgufProfilePhase, GgufProfileSegments, PROFILE_STAGE_LAYER, GgufStageBuffers, GgufStepProfile,
    GgufVisionInput, GpuExecCtx, LayerExecution, LayerWeights, PinnedHostBuf, PrefillChunk,
    PrefillKvViews, PrefillWindowCapture, Result, RigModelRunner, ScratchBuffers,
    WINDOW_RING_CAP, check_cuda, ds41, ffi, peer_rows,
};
use crate::nums::{count_i32, count_u64, gguf_abi_id, idx_usize, size_f32};

impl LayerExecution<'_> {
    /// Queue a copy of the causal prefix for a single slot. Later layers of
    /// this chunk can read the same view until the stream queues another copy.
    #[expect(
        clippy::too_many_arguments,
        reason = "each argument is a distinct buffer, shape or cache handle of one copy; a parameter struct would only rename them"
    )]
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
        let max_position = stage.scratch.d_pos_ids.as_slice()[rows]
            .iter()
            .copied()
            .max()
            .context("empty native GGUF prefill KV copy")?;
        let last_position = idx_usize(max_position);
        let compressed_rows = (last_position + 1) / ratio;
        let elems = compressed_rows * row_elems;
        if compressed_rows < min_compressed_rows || elems > device.len() {
            return Ok(None);
        }
        // On-demand host KV registers each slot with CUDA in `HOST_PIN_CHUNK_BYTES` pieces
        // counted from the slot's start, and one copy may not span two registrations
        // (`cudaErrorInvalidValue`). Copy one piece at a time.
        let bytes = elems * size_of::<u16>();
        let src = source_base.wrapping_add(idx_usize(slot) * slot_elems).cast::<u8>();
        let dst = device.as_ptr().cast_mut().cast::<u8>();
        for offset in (0..bytes).step_by(ds_cuda::HOST_PIN_CHUNK_BYTES) {
            check_cuda(
                // SAFETY: `offset + len <= elems * 2 <= device.len() * 2` (checked above), and the
                // source slot holds at least `elems` pinned words. Slot and positions were
                // validated before submitting the prefill. The producer's event (local KV join or
                // upstream handoff) has been queued on this stream. Later writes target later rows.
                unsafe {
                    ffi::ds_cuda_memcpy_default(
                        dst.wrapping_add(offset).cast(),
                        src.wrapping_add(offset).cast(),
                        (bytes - offset).min(ds_cuda::HOST_PIN_CHUNK_BYTES),
                        stream.raw(),
                    )
                },
                "copy causal prefill KV view to device",
            )?;
        }
        *staged_view = Some(view);
        Ok(Some(device.as_ptr()))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "called from pipeline.rs; bundling the arguments would change a shared signature"
    )]
    pub(super) fn record_gguf_prefill_wave(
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
        let profile = profile.filter(|profile| {
            profile.segments == GgufProfileSegments::All || chunks[0].start == 0
        });
        GgufStepProfile::set_scope(profile, chunks[0].start, PROFILE_STAGE_LAYER);
        let total_start = GgufStepProfile::start(profile, &stage.stream)?;
        let copy = |dst, src, bytes| {
            check_cuda(
                // SAFETY: All accesses to per-chunk residuals, including peer transfer waits, are
                // ordered alongside compute on this stream.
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
                let layer_profile =
                    profile.filter(|profile| profile.segments == GgufProfileSegments::All);
                GgufStepProfile::set_scope(layer_profile, offset, lid);
                let layer_start = GgufStepProfile::start(layer_profile, &stage.stream)?;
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
                GgufStepProfile::finish(
                    layer_profile,
                    layer_start,
                    GgufProfilePhase::Layer,
                    &stage.stream,
                )?;
                GgufStepProfile::set_scope(layer_profile, chunks[0].start, PROFILE_STAGE_LAYER);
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

    #[expect(
        clippy::too_many_arguments,
        clippy::fn_params_excessive_bools,
        reason = "called from model.rs and pipeline.rs; bundling the arguments or replacing the bool flags would change a shared signature"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "one straight-line per-layer launch sequence on the decode hot path; splitting it risks reordering kernel launches"
    )]
    pub(super) fn record_layer_pre_moe_with_images(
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
        let d = count_i32(ds41::HIDDEN_SIZE);
        let hc = count_i32(ds41::HC_MULT);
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
                // SAFETY: `pre_mix` and `d_init_pre` both hold `HC_MULT` f32 mixes per scratch row,
                // and callers keep `b` within the scratch row capacity. The copy is queued on `s`
                // before any kernel of this layer reads `pm_a`.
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
                check_cuda(
                    // SAFETY: IDs were checked against the vocabulary and the embedding shape at
                    // load. `token_ids` holds `b` IDs and `h_a` holds `b` HC rows; callers keep `b`
                    // within the scratch row capacity.
                    unsafe {
                        ffi::ds_gguf_embed_expand_hc_bf16_checked(
                            gguf_abi_id(embed.format),
                            token_ids,
                            embed.packed.as_ptr(),
                            h_a,
                            count_i32(b),
                            d,
                            hc,
                            count_u64(ds41::VOCAB_SIZE),
                            s,
                        )
                    },
                    "gguf_embed_expand_hc",
                )?;
            } else if let Some(embed) = self.embed_weight {
                check_cuda(
                    // SAFETY: `validate_forward_real_step_inputs` checked every ID in `token_ids`
                    // against the vocabulary, the BF16 table has a hidden-size row per vocabulary
                    // entry, and `h_a` holds `b` HC rows; callers keep `b` within the scratch row
                    // capacity.
                    unsafe {
                        ffi::ds_embed_expand_hc_bf16(
                            token_ids,
                            embed.as_ptr(),
                            h_a,
                            count_i32(b),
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
                    // SAFETY: `ready` points at this row range's Engram ready flags (one per Engram
                    // layer, two in all) and `layer_hash_idx` selects this layer's flag. The kernel
                    // only reads the flag and `d_engram_expected` while `s` waits.
                    unsafe {
                        ffi::ds_wait_uva_flag_u32(
                            ready.wrapping_add(eng.layer_hash_idx),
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
                debug_assert!(
                    scratch.o_lora.len() >= elems,
                    "o_lora scratch is too small for the Engram rows"
                );
                check_cuda(
                    // SAFETY: Engram input is pinned and ready before the copy. The same stream
                    // consumes the copy before attention reuses the output projection workspace.
                    // `elems` is `b` Engram rows, which fit `o_lora` (debug-asserted above).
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
                // SAFETY: `input` holds `b` complete Engram rows and `engram_projection` holds `b`
                // output rows. The projection is queued on `s` after the copy or gather that
                // produced `input`.
                unsafe {
                    eng.wkv.project_with_mode(
                        input,
                        engram_projection.as_ptr().cast_mut(),
                        count_i32(b),
                        staging,
                        self.dense_matmul,
                        s,
                    )
                },
                "engram_wkv",
            )?;
            check_cuda(
                // SAFETY: `h_a` holds `b` HC rows and `engram_projection` holds the `b` rows that
                // the `wkv` projection wrote on `s`. The gate weights were loaded on this GPU with
                // the model shapes.
                unsafe { eng.apply_gate(h_a, engram_projection.as_ptr(), count_i32(b), s) },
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
                // SAFETY: `main_hidden` holds `NUM_MTP_LAYERS` hidden slots per `DSpark` stage row,
                // `index < NUM_MTP_LAYERS`, and `h_a` holds `b` HC rows on this GPU. The extract is
                // queued on `s` after the kernels that wrote `h_a`. Callers keep `b` within the
                // stage rows.
                unsafe {
                    ffi::ds_extract_hc_mean_bf16(
                        h_a,
                        draft.main_hidden.as_ptr().cast_mut(),
                        count_i32(index),
                        count_i32(ds41::NUM_MTP_LAYERS),
                        count_i32(b),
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
                // SAFETY: `h_a`, `pm_a` and `h_norm` hold `b` rows and `attn_norm` has the hidden
                // size; callers keep `b` within the scratch row capacity. The norm is queued on `s`
                // after the kernels that wrote `h_a` and `pm_a`.
                unsafe {
                    ffi::ds_hc_pre_rmsnorm_bf16(
                        h_a,
                        pm_a,
                        layer.attn_norm.as_ptr(),
                        scratch.h_norm.as_ptr().cast_mut(),
                        count_i32(b),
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
        let qr_kv_stride = count_i32(ds41::Q_LORA_RANK + ds41::HEAD_DIM);
        let rope_ptr = if real_kv && layer.compress_ratio == 0 {
            self.rope_cos_sin_sw.as_ptr()
        } else {
            self.rope_cos_sin.as_ptr()
        };
        check_cuda(
            // SAFETY: `h_norm` and `qr` hold `b` complete rows for this projection (callers keep
            // `b` within the scratch row capacity). It is queued on `s` after the norm, and the
            // main stream finishes its projections before the shared FFN borrows `staging`.
            unsafe {
                layer.wq_a_kv.project_with_mode(
                    scratch.h_norm.as_ptr(),
                    scratch.qr.as_ptr().cast_mut(),
                    count_i32(b),
                    staging,
                    self.dense_matmul,
                    s,
                )
            },
            "wq_a_kv",
        )?;
        ev_fork_attn.record(stream)?;
        ev_fork_attn.wait_on(aux_stream)?;
        if real_kv {
            check_cuda(
                // SAFETY: The KV half of each `qr` row starts at `Q_LORA_RANK` within the
                // `qr_kv_stride` row. `win_layer_off` selects this layer's slice of `window_kv`,
                // which has a ring of `window_ring_cap` rows per slot, and the caller validated
                // `positions` and `slots`. `aux_stream` waited on `ev_fork_attn`, recorded after
                // `wq_a_kv` wrote `qr`.
                unsafe {
                    ffi::ds_kv_norm_rope_scatter_strided_bf16(
                        scratch.qr.as_ptr().wrapping_add(ds41::Q_LORA_RANK),
                        qr_kv_stride,
                        layer.kv_norm.as_ptr(),
                        rope_ptr,
                        positions,
                        slots,
                        scratch.window_kv.as_ptr().cast_mut().wrapping_add(win_layer_off),
                        count_i32(window_ring_cap),
                        count_i32(b),
                        count_i32(ds41::HEAD_DIM),
                        count_i32(ds41::QK_ROPE_HEAD_DIM),
                        ds41::RMS_NORM_EPS,
                        self.scratch.kv_format.kernel_flag(),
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
                        // SAFETY: `h_norm` and `comp_kv_f32` hold `b` rows for this projection
                        // (callers keep `b` within the scratch row capacity). `aux_stream` waited
                        // on `ev_fork_attn`, recorded after `h_norm` was written on `s`.
                        unsafe {
                            comp.wkv.project_f32(
                                scratch.h_norm.as_ptr(),
                                scratch.comp_kv_f32.as_ptr().cast_mut(),
                                count_i32(b),
                                aux_stream.raw(),
                            )
                        },
                        "comp_wkv_aux",
                    )?;
                    let (sc_ptr, kv_st_ptr, sc_st_ptr) = if let Some(ref wg) = comp.wgate {
                        check_cuda(
                            // SAFETY: As for the `wkv` projection above, this writes the `b` score
                            // rows of `comp_sc_f32` on `aux_stream`.
                            unsafe {
                                wg.project_f32(
                                    scratch.h_norm.as_ptr(),
                                    scratch.comp_sc_f32.as_ptr().cast_mut(),
                                    count_i32(b),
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
                        check_cuda(
                            // SAFETY: The input and workspace rows were reserved for this stage.
                            // Both launches use the same compressor stream.
                            unsafe {
                                ffi::ds_compressor_pool_norm_bf16(
                                    scratch.comp_kv_f32.as_ptr().wrapping_add(first * ds41::HEAD_DIM),
                                    sc_ptr.wrapping_add(first * ds41::HEAD_DIM),
                                    comp.norm.as_ptr(),
                                    kv_st_ptr,
                                    sc_st_ptr,
                                    positions.wrapping_add(first),
                                    slots.wrapping_add(first),
                                    scratch
                                        .comp_latent
                                        .as_ptr()
                                        .cast_mut()
                                        .wrapping_add(first * ds41::HEAD_DIM),
                                    count_i32(count),
                                    count_i32(ds41::HEAD_DIM),
                                    count_i32(comp.ratio),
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
                        // SAFETY: `comp_latent` and `idx_k_raw_f32` hold `b` rows of `HEAD_DIM` and
                        // `INDEX_HEAD_DIM`, matching the shape of this indexer's `wk`. The GEMM
                        // follows the compression above on `aux_stream`.
                        unsafe {
                            ffi::ds_cublaslt_bf16_gemm_f32(
                                scratch.comp_latent.as_ptr(),
                                wk.as_ptr(),
                                scratch.idx_k_raw_f32.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(ds41::INDEX_HEAD_DIM),
                                count_i32(ds41::HEAD_DIM),
                                aux_stream.raw(),
                            )
                        },
                        "indexer_wk_aux",
                    )?;
                    check_cuda(
                        // SAFETY: `idx_k_raw_f32` and `comp_latent` hold the `b` rows written above
                        // on `aux_stream`. The index-key, mirror and compressed-KV caches of source
                        // `kv_src_idx` hold `compress_max_lens[kv_src_idx]` rows per slot, and the
                        // caller validated `positions` and `slots`. The main stream reads these
                        // caches only after `ev_join_kv`.
                        unsafe {
                            ffi::ds_indexer_append_k_and_rope_latent_mirrored_bf16(
                                scratch.idx_k_raw_f32.as_ptr(),
                                kn.as_ptr(),
                                scratch.comp_latent.as_ptr(),
                                rope_ptr,
                                positions,
                                slots,
                                self.scratch.index_key_ptr(comp.kv_src_idx).cast_mut(),
                                self.scratch.index_key_mirror_ptr(comp.kv_src_idx),
                                self.scratch.compress_kv[comp.kv_src_idx]
                                    .as_ptr()
                                    .cast_mut(),
                                count_i32(self.scratch.compress_max_lens[comp.kv_src_idx]),
                                count_i32(b),
                                count_i32(comp.ratio),
                                count_i32(ds41::HEAD_DIM),
                                count_i32(ds41::INDEX_HEAD_DIM),
                                count_i32(ds41::QK_ROPE_HEAD_DIM),
                                ds41::RMS_NORM_EPS,
                                self.scratch.kv_format.compressed_writer_flag(),
                                aux_stream.raw(),
                            )
                        },
                        "indexer_append_k_and_rope_latent_aux",
                    )?;
                }
                check_cuda(
                    // SAFETY: `h_norm` and `idx_w_f32` hold `b` rows of the hidden size and
                    // `INDEX_N_HEADS`, matching `weights_proj` (callers keep `b` within the scratch
                    // row capacity). The GEMM runs on `aux_stream` after `ev_fork_attn`.
                    unsafe {
                        ffi::ds_cublaslt_bf16_gemm_f32(
                            scratch.h_norm.as_ptr(),
                            idx.weights_proj.as_ptr(),
                            scratch.idx_w_f32.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(ds41::INDEX_N_HEADS),
                            d,
                            aux_stream.raw(),
                        )
                    },
                    "indexer_weights_proj_aux",
                )?;
            }
        } else {
            check_cuda(
                // SAFETY: The KV half of each `qr` row starts at `Q_LORA_RANK` within the
                // `qr_kv_stride` row. `kv_cur` holds `b` rows and `win_layer_off` selects this
                // layer's slice of `window_kv`. `aux_stream` waited on `ev_fork_attn`, recorded
                // after `wq_a_kv` wrote `qr`.
                unsafe {
                    ffi::ds_kv_norm_rope_write_strided_bf16(
                        scratch.qr.as_ptr().wrapping_add(ds41::Q_LORA_RANK),
                        qr_kv_stride,
                        layer.kv_norm.as_ptr(),
                        rope_ptr,
                        positions,
                        scratch.kv_cur.as_ptr().cast_mut(),
                        scratch.window_kv.as_ptr().cast_mut().wrapping_add(win_layer_off),
                        count_i32(b),
                        count_i32(ds41::HEAD_DIM),
                        count_i32(ds41::QK_ROPE_HEAD_DIM),
                        ds41::RMS_NORM_EPS,
                        self.scratch.kv_format.kernel_flag(),
                        aux_stream.raw(),
                    )
                },
                "kv_norm_rope_write_aux",
            )?;
        }
        ev_join_kv.record(aux_stream)?;

        // Both projections consume the same normalized query, including the peer rows.
        check_cuda(
            // SAFETY: `qr` holds `b` rows of `qr_kv_stride` values and `qr_norm` holds `b` rows of
            // `Q_LORA_RANK` (callers keep `b` within the scratch row capacity). The norm is queued
            // on `s` after `wq_a_kv` and only reads the query half, which `aux_stream` does not
            // write.
            unsafe {
                ffi::ds_rmsnorm_strided_bf16(
                    scratch.qr.as_ptr(),
                    qr_kv_stride,
                    layer.q_norm.as_ptr(),
                    scratch.qr_norm.as_ptr().cast_mut(),
                    count_i32(b),
                    count_i32(ds41::Q_LORA_RANK),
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
                        self.dense_matmul,
                        GgufMatmul::Q8Mma | GgufMatmul::Q8Dp4a
                    )
            });
        if let Some(peer) = peer {
            // SAFETY: `qr_norm` and `q` are this stage's complete BF16 rows, and the peer lane
            // orders every reuse with the stage stream and its return event.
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
                // SAFETY: `qr_norm` and `q` hold `b` complete rows for this projection (callers
                // keep `b` within the scratch row capacity). It is queued on `s` after the query
                // norm, and the main stream finishes its projections before the shared FFN borrows
                // `staging`.
                unsafe {
                    layer.wq_b.project_with_mode(
                        scratch.qr_norm.as_ptr(),
                        scratch.q.as_ptr().cast_mut(),
                        count_i32(b),
                        staging,
                        self.dense_matmul,
                        s,
                    )
                },
                "wq_b_post_qnorm",
            )?;
        }
        if let Some(idx) = layer.indexer.as_ref().filter(|_| real_kv) {
            check_cuda(
                // SAFETY: `qr_norm` and `idx_q_bf16` hold `b` complete rows for this projection
                // (callers keep `b` within the scratch row capacity). It is queued on `s` after the
                // query norm.
                unsafe {
                    idx.wq_b.project_with_staging(
                        scratch.qr_norm.as_ptr(),
                        scratch.idx_q_bf16.as_ptr().cast_mut(),
                        count_i32(b),
                        staging,
                        s,
                    )
                },
                "indexer_wq_b",
            )?;
            check_cuda(
                // SAFETY: `idx_q_bf16` holds `b` rows of `INDEX_N_HEADS` heads, `positions` holds
                // `b` validated positions and `rope_ptr` covers the supported context. The rotation
                // is queued on `s` after the projection that wrote `idx_q_bf16`.
                unsafe {
                    ffi::ds_rope_bf16(
                        scratch.idx_q_bf16.as_ptr().cast_mut(),
                        rope_ptr,
                        positions,
                        count_i32(b),
                        count_i32(ds41::INDEX_N_HEADS),
                        count_i32(ds41::INDEX_HEAD_DIM),
                        count_i32(ds41::QK_ROPE_HEAD_DIM),
                        0,
                        s,
                    )
                },
                "indexer_rope_q",
            )?;
            if self.scratch.kv_format.rounds() {
                check_cuda(
                    // SAFETY: `idx_q_bf16` holds `b` rows of `INDEX_N_HEADS` heads. The rounding
                    // is queued on `s` after the rotation above.
                    unsafe {
                        ffi::ds_indexer_round_queries_fp4_bf16(
                            scratch.idx_q_bf16.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(ds41::INDEX_N_HEADS),
                            count_i32(ds41::INDEX_HEAD_DIM),
                            s,
                        )
                    },
                    "indexer_round_q",
                )?;
            }
            // Join aux_stream (kv_norm_rope_scatter + compressor + indexer_append_k + weights_proj) before scoring!
            ev_join_kv.wait_on(stream)?;
            let cand_mode = match lid.cmp(&ds41::CANDIDATE_SOURCE_LAYER_ID) {
                std::cmp::Ordering::Equal => 1,
                std::cmp::Ordering::Greater => 2,
                std::cmp::Ordering::Less => 0,
            };
            let max_cand_blocks = self
                .scratch
                .max_seq_len
                .div_ceil(ds41::CANDIDATE_BLOCK_SIZE);
            let index_q_width = ds41::INDEX_N_HEADS * ds41::INDEX_HEAD_DIM;
            let active_stride = ds41::SLIDING_WINDOW + ds41::INDEX_TOPK;
            let cand_stride = ds41::CANDIDATE_TOPK_BLOCKS;
            let indexer_start = GgufStepProfile::start(profile, stream)?;
            let index_base = self
                .scratch
                .index_key_ptr_for_gpu(idx.kv_src_idx, ds_config::hw::layer_gpu_index(lid));
            let max_comp_len = self.scratch.compress_max_lens[idx.kv_src_idx];
            let (index_keys, index_slots) = if let Some((stage, first)) =
                stage.zip(pipelined_row_offset)
                && let Some(views) = kv_views.as_deref_mut()
                && let Some(mirror) = &stage.prefill_index_keys
                && let Some(keys) = Self::copy_prefill_kv_view(
                    stage,
                    &mirror.keys,
                    index_base,
                    max_comp_len * self.scratch.kv_format.index_row_words(),
                    self.scratch.kv_format.index_row_words(),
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
                    // SAFETY: Rows `first..first + rows` lie inside `b`, so every row offset stays
                    // inside `idx_q_bf16`, `idx_w_f32`, `cand_blocks` and `d_active_topk_idxs`. The
                    // index keys cover `max_comp_len` rows per slot. `s` waited on `ev_join_kv`, so
                    // the keys and weights written on `aux_stream` are complete.
                    unsafe {
                        ffi::ds_indexer_score_topk_candidates_ring_bf16(
                            scratch.idx_q_bf16.as_ptr().wrapping_add(first * index_q_width),
                            scratch.idx_w_f32.as_ptr().wrapping_add(first * ds41::INDEX_N_HEADS),
                            index_keys,
                            positions.wrapping_add(first),
                            index_slots.unwrap_or_else(|| slots.wrapping_add(first)),
                            scratch.idx_score_scratch.as_ptr().cast_mut(),
                            scratch.cand_block_scores.as_ptr().cast_mut(),
                            scratch
                                .cand_blocks
                                .as_ptr()
                                .wrapping_add(first * cand_stride)
                                .cast_mut(),
                            scratch
                                .d_active_topk_idxs
                                .as_ptr()
                                .wrapping_add(first * active_stride)
                                .cast_mut(),
                            count_i32(rows),
                            count_i32(ds41::SLIDING_WINDOW),
                            count_i32(window_ring_cap),
                            count_i32(ds41::INDEX_TOPK),
                            count_i32(idx.ratio),
                            count_i32(max_comp_len),
                            count_i32(max_cand_blocks),
                            count_i32(ds41::CANDIDATE_TOPK_BLOCKS),
                            count_i32(ds41::CANDIDATE_BLOCK_SIZE),
                            cand_mode,
                            count_i32(ds41::INDEX_N_HEADS),
                            count_i32(ds41::INDEX_HEAD_DIM),
                            self.scratch.kv_format.packed_flag(),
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
                    // SAFETY: `positions` holds `b` validated positions and `d_active_topk_idxs`
                    // has `SLIDING_WINDOW + INDEX_TOPK` entries per row (callers keep `b` within
                    // the scratch row capacity). The kernel is queued on `s`.
                    unsafe {
                        ffi::ds_build_window_topk_idxs_ring(
                            positions,
                            scratch.d_active_topk_idxs.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(ds41::SLIDING_WINDOW),
                            count_i32(window_ring_cap),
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
                        max_comp_len * self.scratch.kv_format.compressed_row_words(),
                        self.scratch.kv_format.compressed_row_words(),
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
                    (mapped.as_ptr(), count_i32(max_comp_len))
                };
                (
                    ptr,
                    stride,
                    count_i32(ds41::SLIDING_WINDOW + ds41::INDEX_TOPK),
                )
            } else {
                (std::ptr::null(), 0, count_i32(ds41::SLIDING_WINDOW))
            };
            let original_ids = scratch.d_active_topk_idxs.as_ptr();
            // Gathered rows are decoded BF16; rows read in place keep the storage format.
            let (values, value_stride, attention_ids, values_packed) = if let Some(selected) =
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
                        // SAFETY: This branch requires `b <= GGUF_DECODE_ROWS` and a non-null
                        // `comp_ptr` with `max_comp` compressed rows per slot. `selected` holds
                        // values and indices for `GGUF_DECODE_ROWS` decode rows, and `original_ids`
                        // holds the `b` index rows that `s` produced or received. `s` waited on
                        // `ev_join_kv` before this point.
                        unsafe {
                            ffi::ds_gather_decode_compressed_rows(
                                comp_ptr,
                                slots,
                                original_ids,
                                selected.values.as_ptr().cast_mut(),
                                selected.indices.as_ptr().cast_mut(),
                                count_i32(window_ring_cap),
                                max_comp,
                                self.scratch.kv_format.packed_flag(),
                                count_i32(b),
                                s,
                            )
                        },
                        "gather selected compressed value rows",
                    )?;
                }
                (selected.values.as_ptr(), 0, selected.indices.as_ptr(), 0)
            } else {
                let packed = if comp_ptr.is_null() { 0 } else { self.scratch.kv_format.packed_flag() };
                (comp_ptr, max_comp, original_ids, packed)
            };
            check_cuda(
                // SAFETY: `q` and `attention_output` hold `b` rows (callers keep `b` within the
                // scratch row capacity), `win_layer_off` selects this layer's window ring, and
                // `values`, `value_stride` and `attention_ids` describe the compressed rows chosen
                // above. `s` waited on `ev_join_kv`, so the KV written on `aux_stream` is complete.
                unsafe {
                    ffi::ds_sparse_mla_attn_rope_dual_bf16(
                        scratch.q.as_ptr(),
                        scratch.window_kv.as_ptr().wrapping_add(win_layer_off),
                        values,
                        slots,
                        layer.attn_sink.as_ptr(),
                        attention_ids,
                        rope_ptr,
                        positions,
                        scratch.attention_output().cast_mut(),
                        count_i32(b),
                        count_i32(ds41::NUM_ATTENTION_HEADS),
                        count_i32(ds41::HEAD_DIM),
                        count_i32(ds41::QK_ROPE_HEAD_DIM),
                        count_i32(window_ring_cap),
                        value_stride,
                        values_packed,
                        topk,
                        size_f32(ds41::HEAD_DIM).sqrt().recip(),
                        s,
                    )
                },
                "sparse_mla_attn_rope_dual",
            )?;
        } else {
            check_cuda(
                // SAFETY: `q`, `attention_output` and `d_win_idxs` (eight per row) hold `b` rows
                // (callers keep `b` within the scratch row capacity), and `win_layer_off` selects
                // this layer's window ring. `s` waited on `ev_join_kv`, so the window KV written on
                // `aux_stream` is complete.
                unsafe {
                    ffi::ds_sparse_mla_attn_rope_bf16(
                        scratch.q.as_ptr(),
                        scratch.window_kv.as_ptr().wrapping_add(win_layer_off),
                        layer.attn_sink.as_ptr(),
                        scratch.d_win_idxs.as_ptr(),
                        rope_ptr,
                        positions,
                        scratch.attention_output().cast_mut(),
                        count_i32(b),
                        count_i32(ds41::NUM_ATTENTION_HEADS),
                        count_i32(ds41::HEAD_DIM),
                        count_i32(ds41::QK_ROPE_HEAD_DIM),
                        8,
                        size_f32(ds41::HEAD_DIM).sqrt().recip(),
                        s,
                    )
                },
                "sparse_mla_attn_rope_bf16",
            )?;
        }
        check_cuda(
            if b <= 16 {
                // SAFETY: `h_a`, `pm_b` and the mixes hold `b` rows (callers keep `b` within the
                // scratch row capacity) and the HC weights have the model shapes. `aux_stream`
                // waited on `ev_fork_shared`, so it sees the final `h_a`, and `s` reads the outputs
                // only after `ev_join_attn`.
                unsafe {
                    ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                        h_a,
                        layer.hc_attn_fn.as_ptr(),
                        layer.hc_attn_scale.as_ptr(),
                        layer.hc_attn_base.as_ptr(),
                        pm_b,
                        scratch.post_mix.as_ptr().cast_mut(),
                        scratch.comb_mix.as_ptr().cast_mut(),
                        count_i32(lid),
                        count_i32(b),
                        ds41::RMS_NORM_EPS,
                        ds41::HC_EPS,
                        aux_stream.raw(),
                    )
                }
            } else {
                // SAFETY: Same buffers and stream order as the fused branch above.
                unsafe {
                    ffi::ds_hc_mixes_sinkhorn_bf16(
                        h_a,
                        layer.hc_attn_fn.as_ptr(),
                        layer.hc_attn_scale.as_ptr(),
                        layer.hc_attn_base.as_ptr(),
                        pm_b,
                        scratch.post_mix.as_ptr().cast_mut(),
                        scratch.comb_mix.as_ptr().cast_mut(),
                        count_i32(b),
                        d,
                        hc,
                        count_i32(ds41::HC_SINKHORN_ITERS),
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
            // SAFETY: `attention_output` and `o_lora` hold `b` rows for the grouped projection
            // (callers keep `b` within the scratch row capacity). It is queued on `s` after
            // attention, and the main stream finishes its projections before the shared FFN borrows
            // `staging`.
            unsafe {
                layer.wo_a.project_grouped_with_mode(
                    scratch.attention_output(),
                    scratch.o_lora.as_ptr().cast_mut(),
                    count_i32(b),
                    staging,
                    self.dense_matmul,
                    s,
                )
            },
            "grouped_wo_a",
        )?;
        if let Some(peer) = peer {
            // SAFETY: `o_lora` and `sub_out` are this stage's complete BF16 rows, and the peer lane
            // orders every reuse with the stage stream and its return event.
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
                // SAFETY: `o_lora` and `sub_out` hold `b` complete rows for this projection
                // (callers keep `b` within the scratch row capacity). It is queued on `s` after
                // `wo_a`, and the main stream finishes its projections before the shared FFN
                // borrows `staging`.
                unsafe {
                    layer.wo_b.project_with_mode(
                        scratch.o_lora.as_ptr(),
                        scratch.sub_out.as_ptr().cast_mut(),
                        count_i32(b),
                        staging,
                        self.dense_matmul,
                        s,
                    )
                },
                "wo_b",
            )?;
        }

        // Wait for hc_attn_mixes (finished ~28us ago!) before hc_post_attn
        ev_join_attn.wait_on(stream)?;

        let n_loaded = count_i32(layer.n_routed_experts);
        let use_router_hc_mega =
            layer.gguf_experts.is_none() && b <= 16 && n_loaded == count_i32(ds41::N_ROUTED_EXPERTS);

        // 4+5. Fused hc_post_attn + hc_pre_ffn_norm when use_router_hc_mega (saves 40 launches + 40x 40KB*B round-trips!)
        if use_router_hc_mega {
            check_cuda(
                // SAFETY: `sub_out`, `h_a`, `h_b`, `h_norm`, the mixes and `pm_b` hold `b` rows
                // (callers keep `b` within the scratch row capacity), and `ffn_norm` has the hidden
                // size. `s` waited on `ev_join_attn`, so the mixes from `aux_stream` are complete,
                // and `wo_b` wrote `sub_out` earlier on `s`.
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
                        count_i32(b),
                        0,
                        0,
                        i32::from(b >= 2),
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "hc_post_attn_pre_ffn_norm",
            )?;
        } else {
            check_cuda(
                // SAFETY: `sub_out`, `h_a`, `h_b` and the mixes hold `b` rows (callers keep `b`
                // within the scratch row capacity). `s` waited on `ev_join_attn`, so the mixes from
                // `aux_stream` are complete, and `wo_b` wrote `sub_out` earlier on `s`.
                unsafe {
                    ffi::ds_hc_post_bf16(
                        scratch.sub_out.as_ptr(),
                        h_a,
                        scratch.post_mix.as_ptr(),
                        scratch.comb_mix.as_ptr(),
                        h_b,
                        count_i32(b),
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
                if layer.gguf_experts.is_none() && (2..=16).contains(&b) {
                    // SAFETY: `h_b`, `pm_b` and `h_norm` hold `b` rows (callers keep `b` within the
                    // scratch row capacity) and `ffn_norm` has the hidden size. It is queued on `s`
                    // after `hc_post` wrote `h_b`; `aux_stream` only reads `h_b` after
                    // `ev_fork_ffn`.
                    unsafe {
                        ffi::ds_hc_pre_rmsnorm_bf16_and_moe_f16(
                            h_b,
                            pm_b,
                            layer.ffn_norm.as_ptr(),
                            scratch.h_norm.as_ptr().cast_mut(),
                            count_i32(b),
                            d,
                            hc,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    }
                } else {
                    // SAFETY: Same buffers and stream order as the fused branch above.
                    unsafe {
                        ffi::ds_hc_pre_rmsnorm_bf16(
                            h_b,
                            pm_b,
                            layer.ffn_norm.as_ptr(),
                            scratch.h_norm.as_ptr().cast_mut(),
                            count_i32(b),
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
                // SAFETY: `h_b`, `pm_a` and the mixes hold `b` rows (callers keep `b` within the
                // scratch row capacity) and the HC weights have the model shapes. `aux_stream`
                // waited on `ev_fork_ffn`, recorded after `h_b` was final and after `s` consumed
                // the attention mixes.
                unsafe {
                    ffi::ds_hc_mixes_sinkhorn_bf16(
                        h_b,
                        layer.hc_ffn_fn.as_ptr(),
                        layer.hc_ffn_scale.as_ptr(),
                        layer.hc_ffn_base.as_ptr(),
                        pm_a,
                        scratch.post_mix.as_ptr().cast_mut(),
                        scratch.comb_mix.as_ptr().cast_mut(),
                        count_i32(b),
                        d,
                        hc,
                        count_i32(ds41::HC_SINKHORN_ITERS),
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
                // SAFETY: `h_norm` holds the `b` normalized rows written on `s`, and the routing
                // outputs hold `b` rows (`b <= 16` on this path). `moe_group_ws` is a fixed
                // 4096-entry workspace. The miss counters and used masks hold 8 and 6 entries per
                // layer, so `lid * 8` and `lid * 6` select this layer's entries.
                unsafe {
                    let miss_ptr = self.scratch.d_layer_uva_miss.as_ptr().cast_mut().wrapping_add(lid * 8);
                    let used_ptr = self.scratch.d_layer_used_mask.as_ptr().cast_mut().wrapping_add(lid * 6);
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
                        count_i32(lid),
                        count_i32(b),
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
        // Maya-S decode (`b <= 8`, Native Q8_0 shared projections) never touches
        // `dequant_bf16_scratch`, so the shared FFN on `aux_stream` can overlap
        // completely with cold-expert staging and routed MoE on `stream`.
        let overlap_shared_ffn = !self.prefill
            && b <= 8
            && matches!(self.dense_matmul, GgufMatmul::Native)
            && layer.gguf_experts.as_ref().is_some_and(|e| {
                matches!(
                    e.uniform_formats,
                    Some((_, ds_cuda::DsGgufType::IQ3_XXS | ds_cuda::DsGgufType::IQ3_S))
                )
            });
        let shared_staging = if overlap_shared_ffn { None } else { staging };
        let shared_start = GgufStepProfile::start(profile, aux_stream)?;
        check_cuda(
            // SAFETY: `h_norm` and `ffn_gate` hold `b` complete rows for this projection (callers
            // keep `b` within the scratch row capacity). `aux_stream` waited on `ev_fork_shared`,
            // recorded after `h_norm` was written, and the main stream finishes its projections
            // before the shared FFN borrows `staging`.
            unsafe {
                layer.shared_w13.project_with_mode(
                    scratch.h_norm.as_ptr(),
                    scratch.ffn_gate.as_ptr().cast_mut(),
                    count_i32(b),
                    shared_staging,
                    self.dense_matmul,
                    aux_stream.raw(),
                )
            },
            "shared_w13_aux",
        )?;
        check_cuda(
            // SAFETY: `ffn_gate` holds the `b` stacked gate and up rows that `shared_w13` wrote on
            // `aux_stream`, and `ffn_act` holds `b` rows of `MOE_INTERMEDIATE_SIZE`.
            unsafe {
                ffi::ds_swiglu_stacked_bf16(
                    scratch.ffn_gate.as_ptr(),
                    scratch.ffn_act.as_ptr().cast_mut(),
                    count_i32(b),
                    count_i32(ds41::MOE_INTERMEDIATE_SIZE),
                    ds41::SWIGLU_LIMIT,
                    aux_stream.raw(),
                )
            },
            "shared_swiglu_aux",
        )?;
        check_cuda(
            // SAFETY: `ffn_act` and `sub_out` hold `b` complete rows for this projection (callers
            // keep `b` within the scratch row capacity). It follows the SwiGLU on `aux_stream`; `s`
            // reads `sub_out` only after `ev_join_ffn`.
            unsafe {
                layer.shared_w2.project_with_mode(
                    scratch.ffn_act.as_ptr(),
                    scratch.sub_out.as_ptr().cast_mut(),
                    count_i32(b),
                    shared_staging,
                    self.dense_matmul,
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
                // SAFETY: `h_b`, `pm_a` and the mixes hold `b` rows (callers keep `b` within the
                // scratch row capacity) and the HC weights have the model shapes. `aux_stream`
                // waited on `ev_fork_shared`, recorded after `h_b` was final.
                unsafe {
                    ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                        h_b,
                        layer.hc_ffn_fn.as_ptr(),
                        layer.hc_ffn_scale.as_ptr(),
                        layer.hc_ffn_base.as_ptr(),
                        pm_a,
                        scratch.post_mix.as_ptr().cast_mut(),
                        scratch.comb_mix.as_ptr().cast_mut(),
                        count_i32(lid),
                        count_i32(b),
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
                count_i32(ds41::N_ROUTED_EXPERTS)
            };
            check_cuda(
                if b <= 8 {
                    // SAFETY: `h_norm` holds `b` rows (callers keep `b` within the scratch row
                    // capacity), `gate_logits` holds `N_ROUTED_EXPERTS` logits per row and
                    // `router_width` is at most that, and the gate weight has a hidden-size row per
                    // routed expert. It is queued on `s` after the norm that wrote `h_norm`.
                    unsafe {
                        ffi::ds_bf16_gate_coop_f32(
                            scratch.h_norm.as_ptr(),
                            layer.gate_weight.as_ptr(),
                            scratch.gate_logits.as_ptr().cast_mut(),
                            count_i32(b),
                            router_width,
                            d,
                            s,
                        )
                    }
                } else {
                    // SAFETY: Same buffers and stream order as the cooperative branch above.
                    unsafe {
                        ffi::ds_cublaslt_bf16_gemm_f32(
                            scratch.h_norm.as_ptr(),
                            layer.gate_weight.as_ptr(),
                            scratch.gate_logits.as_ptr().cast_mut(),
                            count_i32(b),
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
                    // SAFETY: `gate_logits` holds the `b` logit rows that the gate projection wrote
                    // on `s`, and the routing outputs hold `b` rows (`b <= 16` on this path).
                    // `moe_group_ws` is a fixed 4096-entry workspace, and `lid * 8` selects this
                    // layer's 8 miss counters.
                    unsafe {
                        let miss_ptr = self.scratch.d_layer_uva_miss.as_ptr().cast_mut().wrapping_add(lid * 8);
                        ffi::ds_moe_gate_topk_and_group(
                            scratch.gate_logits.as_ptr(),
                            layer.gate_bias.as_ptr(),
                            layer.expert_ptr_table.as_ptr().cast(),
                            layer.expert_hbm_mask.as_ptr(),
                            miss_ptr,
                            scratch.moe_weights.as_ptr().cast_mut(),
                            scratch.moe_indices.as_ptr().cast_mut(),
                            scratch.moe_group_ws.as_ptr().cast_mut(),
                            count_i32(b),
                            router_width,
                            n_loaded,
                            count_i32(ds41::NUM_EXPERTS_PER_TOK),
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
            if !overlap_shared_ffn {
                ev_join_ffn.wait_on(stream)?;
            }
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
                decode_stage: (!self.prefill).then_some(GgufDecodeStage {
                    stream: &gpu.cold_stage_stream,
                    ev_start: &gpu.ev_cold_stage_start,
                    ev_done: &gpu.ev_cold_stage_done,
                    ring: gpu.decode_ring.as_ref().and_then(|ring| ring.layer(lid)),
                }),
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
            if overlap_shared_ffn {
                ev_join_ffn.wait_on(stream)?;
            }
            GgufStepProfile::finish(profile, moe_start, GgufProfilePhase::RoutedMoe, stream)?;
            if let Some(profile) = profile {
                profile.copy_routes(lid, scratch, stream)?;
            }
            return Ok(());
        }
        check_cuda(
            // SAFETY: `h_norm`, `moe_indices`, `moe_weights`, `moe_act`, `sub_out_f32` and
            // `moe_w2_partial_f32` hold `b` rows (callers keep `b` within the scratch row
            // capacity), and the expert pointer table covers every routed expert. The forward is
            // queued on `s` after the routing kernels that wrote its inputs.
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
                    count_i32(b),
                    count_i32(ds41::NUM_EXPERTS_PER_TOK),
                    n_loaded,
                    d,
                    count_i32(ds41::MOE_INTERMEDIATE_SIZE),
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
            let logits = scratch
                .gate_logits
                .as_ptr()
                .wrapping_add(first * idx_usize(router_width));
            let weights = scratch.moe_weights.as_ptr().cast_mut().wrapping_add(first * topk);
            let indices = scratch.moe_indices.as_ptr().cast_mut().wrapping_add(first * topk);
            let count = count_i32(end - first);
            let status = if let Some(cache) = live {
                // SAFETY: Each run covers contiguous, initialized logit rows and
                // writes to the corresponding nonoverlapping routing rows. The
                // live route cache holds a `topk` row for every decode row
                // (`rows <= GGUF_DECODE_ROWS` gates this branch).
                unsafe {
                    ffi::ds_moe_gate_topk_live(
                        logits,
                        bias.as_ptr(),
                        weights,
                        indices,
                        cache.route_output().wrapping_add(first * topk),
                        count,
                        ds41::ROUTED_SCALING_FACTOR,
                        stream.raw(),
                    )
                }
            } else {
                // SAFETY: Each run covers contiguous, initialized logit rows and
                // writes to the corresponding nonoverlapping routing rows.
                unsafe {
                    ffi::ds_moe_gate_topk(
                        logits,
                        bias.as_ptr(),
                        weights,
                        indices,
                        count,
                        router_width,
                        count_i32(topk),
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

    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "called from model.rs and speculation.rs; replacing the bool flags would change a shared signature"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "one straight-line per-layer launch sequence on the decode hot path; splitting it risks reordering kernel launches"
    )]
    pub(super) fn record_layer_post_moe_opts(
        &self,
        lid: usize,
        b: usize,
        real_kv: bool,
        fuse_dspark_reject_b6: bool,
        stream: &CudaStream,
    ) -> Result<()> {
        let d = count_i32(ds41::HIDDEN_SIZE);
        let hc = count_i32(ds41::HC_MULT);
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
            !(is_last || ends_stage || (real_kv && self.layers[lid + 1].engram.is_some()));
        let use_legacy_partials = self.layers[lid].gguf_experts.is_none() && b <= 16;
        let (f32_ptr, add_mode, topk_p) = if use_legacy_partials {
            (
                scratch.moe_w2_partial_f32.as_ptr().cast_mut(),
                2,
                count_i32(ds41::NUM_EXPERTS_PER_TOK),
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
                // SAFETY: `sub_out`, `f32_ptr`, `h_a`, `h_b`, `pm_a`, `h_norm` and the mixes hold
                // `b` rows (callers keep `b` within the scratch row capacity), and `norm_w` has the
                // hidden size. `s` already waited on `ev_join_ffn`, so the shared-expert rows and
                // the mixes from `aux_stream` are complete.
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
                        count_i32(b),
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
                if use_legacy_partials {
                    // SAFETY: `sub_out`, `moe_w2_partial_f32` (`NUM_EXPERTS_PER_TOK` partials per
                    // row), `h_a`, `h_b` and the mixes hold `b` rows (callers keep `b` within the
                    // scratch row capacity). `s` already waited on `ev_join_ffn`, so the
                    // shared-expert rows and the mixes from `aux_stream` are complete.
                    unsafe {
                        ffi::ds_hc_post_add_moe_partials_batch_bf16(
                            scratch.sub_out.as_ptr(),
                            scratch.moe_w2_partial_f32.as_ptr(),
                            h_b,
                            scratch.post_mix.as_ptr(),
                            scratch.comb_mix.as_ptr(),
                            h_a,
                            count_i32(b),
                            count_i32(ds41::NUM_EXPERTS_PER_TOK),
                            d,
                            hc,
                            s,
                        )
                    }
                } else {
                    // SAFETY: Same buffers and stream order as the partials branch above, with
                    // `sub_out_f32` holding `b` f32 rows.
                    unsafe {
                        ffi::ds_hc_post_add_f32_bf16(
                            scratch.sub_out.as_ptr(),
                            scratch.sub_out_f32.as_ptr().cast_mut(),
                            h_b,
                            scratch.post_mix.as_ptr(),
                            scratch.comb_mix.as_ptr(),
                            h_a,
                            count_i32(b),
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
                let dsp = self
                    .dspark
                    .expect("DSpark is loaded: `overlap_dspark_seed` checked `self.dspark.is_some()`");
                let aux = aux_stream.raw();
                ev_fork_shared.record(stream)?;
                ev_fork_shared.wait_on(aux_stream)?;
                check_cuda(
                    // SAFETY: `b` is at most 16 here (`overlap_dspark_seed`), within the
                    // `WINDOW_RING_CAP` rows of `main_x_raw`. `main_hidden` holds the target-hidden
                    // rows that layers 37 to 39 wrote on `s`, and `aux_stream` waited on
                    // `ev_fork_shared`, recorded after them.
                    unsafe {
                        dsp.main_proj.project(
                            dsp.main_hidden.as_ptr(),
                            dsp.main_x_raw.as_ptr().cast_mut(),
                            count_i32(b),
                            aux,
                        )
                    },
                    "dspark_main_proj_aux",
                )?;
                check_cuda(
                    // SAFETY: `main_x_raw` and `main_x` hold `WINDOW_RING_CAP` hidden rows, more
                    // than the `b <= 16` rows used here, and the main projection wrote `main_x_raw`
                    // earlier on `aux_stream`.
                    unsafe {
                        ffi::ds_rmsnorm_bf16(
                            dsp.main_x_raw.as_ptr(),
                            dsp.main_norm.as_ptr(),
                            dsp.main_x.as_ptr().cast_mut(),
                            count_i32(b),
                            d,
                            ds41::RMS_NORM_EPS,
                            aux,
                        )
                    },
                    "dspark_main_norm_aux",
                )?;
                for dlayer in &dsp.layers {
                    check_cuda(
                        // SAFETY: `main_x` holds the `b <= 16` normalized rows written above on
                        // `aux_stream`, and `seed_kv` holds `WINDOW_RING_CAP` rows of `HEAD_DIM`.
                        unsafe {
                            dlayer.wkv.project(
                                dsp.main_x.as_ptr(),
                                dlayer.seed_kv.as_ptr().cast_mut(),
                                count_i32(b),
                                aux,
                            )
                        },
                        "dspark_seed_wkv_aux",
                    )?;
                    check_cuda(
                        // SAFETY: `seed_kv` holds the `b` rows written above on `aux_stream`, the
                        // caller validated the positions and slots, and each `DSpark` layer's
                        // `window_kv` is a ring of `WINDOW_RING_CAP` rows per slot. `s` reads the
                        // result only after `ev_join_ffn`.
                        unsafe {
                            ffi::ds_kv_norm_rope_scatter_strided_bf16(
                                dlayer.seed_kv.as_ptr(),
                                count_i32(ds41::HEAD_DIM),
                                dlayer.kv_norm.as_ptr(),
                                self.rope_cos_sin_sw.as_ptr(),
                                self.scratch.d_pos_ids.as_ptr(),
                                self.scratch.d_seq_slots.as_ptr(),
                                dlayer.window_kv.as_ptr().cast_mut(),
                                count_i32(WINDOW_RING_CAP),
                                count_i32(b),
                                count_i32(ds41::HEAD_DIM),
                                count_i32(ds41::QK_ROPE_HEAD_DIM),
                                ds41::RMS_NORM_EPS,
                                self.scratch.kv_format.kernel_flag(),
                                aux,
                            )
                        },
                        "dspark_seed_kv_scatter_aux",
                    )?;
                }
                ev_join_ffn.record(aux_stream)?;
            }
            if let Some(head) = self.head_weight {
                check_cuda(
                    // SAFETY: `h_norm` holds the `b` final normalized rows written on `s`, the head
                    // has a hidden-size row per vocabulary entry, and this single-device `logits`
                    // buffer holds `VOCAB_SIZE` values per scratch row (callers keep `b` within the
                    // scratch row capacity).
                    unsafe {
                        ffi::ds_cublaslt_bf16_gemm_f32(
                            scratch.h_norm.as_ptr(),
                            head.as_ptr(),
                            scratch.logits.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(ds41::VOCAB_SIZE),
                            d,
                            s,
                        )
                    },
                    "lm_head",
                )?;
                if fuse_dspark_reject_b6 {
                    if let Some(dsp) = self.dspark {
                        check_cuda(
                            // SAFETY: `logits` holds the verify rows written by the LM head above,
                            // `draft_logits` the `DSPARK_BLOCK_SIZE` draft rows, and
                            // `d_out_ids + 1` the drafts. The pinned params, tokens and count
                            // buffers have their fixed sizes, and the host reads them only after
                            // synchronizing `s`.
                            unsafe {
                                ffi::ds_dspark_reject_sample_b6_reuse_f32(
                                    scratch.logits.as_ptr(),
                                    dsp.draft_logits.as_ptr(),
                                    dsp.d_out_ids.as_ptr().wrapping_add(1),
                                    dsp.d_reject_params.as_ptr(),
                                    dsp.d_reject_tokens.as_ptr().cast_mut(),
                                    dsp.d_reject_count.as_ptr().cast_mut(),
                                    count_i32(ds41::VOCAB_SIZE),
                                    s,
                                )
                            },
                            "ds_dspark_reject_sample_b6_reuse_fused",
                        )?;
                    }
                } else {
                    check_cuda(
                        // SAFETY: `logits` holds `b` rows of `VOCAB_SIZE` written by the LM head
                        // above, and `out_ids` has an entry per scratch row (callers keep `b`
                        // within the scratch row capacity).
                        unsafe {
                            ffi::ds_argmax_f32(
                                scratch.logits.as_ptr(),
                                self.scratch.out_ids.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(ds41::VOCAB_SIZE),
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
