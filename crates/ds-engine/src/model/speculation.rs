//! Draft proposals, verify target logits and commit accepted tokens.

use super::{
    dspark_layer_gpu,
    Context, CudaGraphExec, CudaStream, DSPARK_DRAFT_BANKS, DSPARK_GPU, DSPARK_STAGE_GPUS, DType,
    DeviceBuf, DsparkBatchItem, DsparkLayerWeights, DsparkState, EngramFlagGuard, EngramHasher,
    EngramTableView, EngramTables, FlightGuard, FlightPhase, FlightSubop, GGUF_HEAD_GPU,
    GgufDecodeRow, GgufForwardPass, GgufWeightStore, GpuExecCtx, HashMap, Instant, PinnedHostBuf,
    Result,
    RigCluster, RigModelRunner, WINDOW_RING_CAP, bail, bf16, check_cuda, dfly2, ds41, ensure,
    ffi, gguf_bool_env, load_f32_vram, load_grouped_projection, load_projection,
    load_stacked_projections, load_u16_vram, next_uniform_f32, tensor_meta, uva_store_release,
    validate_forward_real_step_inputs,
};
use crate::nums::{count_i32, count_u64, gguf_abi_id, id_usize, idx_usize, size_f32, total_u64};

/// Panic message for `self.dspark` accesses on paths that only run with `DSpark` loaded.
const DSPARK_LOADED: &str = "DSpark weights are loaded before DSpark decoding";
/// Panic message for launching a CUDA graph right after checking that it was captured.
const GRAPH_CAPTURED: &str = "CUDA graph is captured: `has_graph` was checked above";

/// One `DSpark` decode step's result for one stream: the emitted tokens, the Engram history
/// after the last emitted token, the accepted draft count and `[draft_us, verify_us, 0]`.
type DsparkStepOutput = (Vec<u32>, [i64; 3], usize, [u64; 3]);

/// Where the draft tokens under verification came from.
#[derive(Clone, Copy, PartialEq, Eq)]
enum DraftSource {
    /// `DSpark` sampled the drafts, so its draft logits take part in rejection sampling.
    Dspark,
    /// A deterministic prompt-lookup proposal supplied the drafts; there are no draft logits.
    Deterministic,
}

/// How the `DSpark` head stage picks draft tokens.
#[derive(Clone, Copy, PartialEq, Eq)]
enum DraftSampling {
    /// Greedy argmax drafts.
    Greedy,
    /// Sampled drafts whose draft logits are kept for exact rejection sampling.
    Probabilistic,
}

/// Whether a draft stage acknowledges its peer copy to the previous stage.
#[derive(Clone, Copy, PartialEq, Eq)]
enum HandoffAck {
    /// Do not record the acknowledgement event.
    Skip,
    /// Record `ev_prefill_received` after the peer copy and make the previous stage's stream
    /// wait on it, so the previous stage cannot overwrite its scratch before the copy ends.
    Signal,
}

impl DsparkState {
    #[expect(
        clippy::too_many_lines,
        reason = "loads each DSpark tensor and buffer in one fixed order; splitting would only scatter that sequence"
    )]
    pub(super) fn load(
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
            d_draft_tids: PinnedHostBuf::alloc(DSPARK_DRAFT_BANKS * ds41::DSPARK_BLOCK_SIZE)?,
            d_draft_pos: PinnedHostBuf::alloc(DSPARK_DRAFT_BANKS * ds41::DSPARK_BLOCK_SIZE)?,
            d_draft_slots: PinnedHostBuf::alloc(DSPARK_DRAFT_BANKS * ds41::DSPARK_BLOCK_SIZE)?,
            d_start_pos: PinnedHostBuf::alloc(DSPARK_DRAFT_BANKS)?,
            d_out_ids: PinnedHostBuf::alloc(DSPARK_DRAFT_BANKS * (ds41::DSPARK_BLOCK_SIZE + 1))?,
            draft_logits,
            draft_logits_batch,
            d_batch_draft_ids: PinnedHostBuf::alloc(12)?,
            d_prob_temp: PinnedHostBuf::alloc(DSPARK_DRAFT_BANKS)?,
            d_prob_top_p: PinnedHostBuf::alloc(DSPARK_DRAFT_BANKS)?,
            d_prob_rng_u: PinnedHostBuf::alloc(DSPARK_DRAFT_BANKS * ds41::DSPARK_BLOCK_SIZE)?,
            d_reject_params: PinnedHostBuf::alloc(12 * 8)?,
            d_reject_tokens: PinnedHostBuf::alloc(6 * (ds41::DSPARK_BLOCK_SIZE + 1))?,
            d_reject_count: PinnedHostBuf::alloc(6)?,
            draft_stage_graphs: std::array::from_fn(|_| std::array::from_fn(|_| None)),
            draft_graph: std::array::from_fn(|_| None),
            greedy_proposals,
            draft_prob_graph: std::array::from_fn(|_| None),
            draft_prob_graph_k3: None,
            draft_prob_graph_k2: None,
            draft_prob_graph_k1: None,
            verify_prob_graph_b6: None,
            seed_graphs: HashMap::new(),
        })
    }
}

impl RigModelRunner {
    fn dspark_stream(&self) -> &CudaStream {
        self.gguf_pipeline
            .as_ref()
            .map_or(&self.stream, |pipeline| &pipeline.gpus[GGUF_HEAD_GPU].stream)
    }

    /// Row zero holds the current head output. Preserve the six complete FP32
    /// distributions in rows 1..=6 for the sampler and the teacher-logit audit.
    pub(super) fn forward_gguf_verify_logits(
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
            check_cuda(
                // SAFETY: Source and destination are disjoint reserved rows inside `logits`
                // (checked above). Both head writes and the subsequent rejection kernel use this
                // same stream.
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
    /// When `draft_source` is `DraftSource::Deterministic`, `draft_logits` is passed as null so
    /// the kernel performs exact one-hot rejection sampling (`q_k(y) = 1[y == proposal_k]`), preserving
    /// the target distribution without running a draft model.
    fn sample_gguf_verified_rows(
        &self,
        stage: &GpuExecCtx,
        first_target: usize,
        draft_range: std::ops::Range<usize>,
        params_offset: usize,
        draft_source: DraftSource,
    ) -> Result<(usize, [u32; 6])> {
        let (draft_logits_ptr, proposals, params, tokens, count) =
            if let Some(draft) = &self.dfly2 {
                (
                    draft.logits.as_ptr(),
                    draft.proposals(),
                    &draft.reject_params,
                    &draft.reject_tokens,
                    &draft.reject_count,
                )
            } else {
                let draft = self.dspark.as_ref().context("DSpark weights missing")?;
                (
                    draft.draft_logits.as_ptr(),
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
        let draft_ptr = if draft_source == DraftSource::Deterministic {
            std::ptr::null()
        } else {
            draft_logits_ptr.wrapping_add(draft_range.start * vocab)
        };
        check_cuda(
            // SAFETY: The `ensure!` above checked the target, draft, proposal and parameter ranges.
            // These rows were produced in order on the head stream. The native sampler is the only
            // writer of the mapped result until the stream joins.
            unsafe {
                ffi::ds_dspark_reject_sample_k_f32(
                    stage
                        .scratch
                        .logits
                        .as_ptr()
                        .wrapping_add(first_target * vocab),
                    draft_ptr,
                    proposals.wrapping_add(draft_range.start),
                    params.as_ptr().wrapping_add(params_offset),
                    tokens.as_ptr().cast_mut(),
                    count.as_ptr().cast_mut(),
                    i32::try_from(k)?,
                    count_i32(ds41::VOCAB_SIZE),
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

    #[expect(
        clippy::too_many_arguments,
        reason = "the per-row verify arrays and sampling settings are separate caller-owned inputs"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "one straight-line launch sequence on the decode hot path; splitting it risks reordering kernel launches and stream waits"
    )]
    fn verify_gguf_speculation(
        &mut self,
        tokens: &[u32; 6],
        positions: &[i32; 6],
        slots: &[i32; 6],
        histories: &[[i64; 3]; 6],
        temperature: f32,
        top_p: f32,
        rng_state: &mut u64,
        draft_source: DraftSource,
    ) -> Result<(usize, [u32; 6])> {
        let pipelined = self.dfly2.is_none() && self.gguf_verify_proposals().is_some();
        let u_acc = [
            next_uniform_f32(rng_state),
            next_uniform_f32(rng_state),
            next_uniform_f32(rng_state),
            next_uniform_f32(rng_state),
            next_uniform_f32(rng_state),
        ];
        let u_tail = next_uniform_f32(rng_state);
        {
            let params = if let Some(draft) = &mut self.dfly2 {
                draft.reject_params.as_mut_slice()
            } else {
                self.dspark
                    .as_mut()
                    .context("DSpark weights missing")?
                    .d_reject_params
                    .as_mut_slice()
            };
            if pipelined {
                // Rows 0..5: per-proposal rejection params [temp, top_p, u_acc[j], ..., u_tail].
                // Row 5 (offset 40): bonus-row sampling params [temp, top_p, ..., u_tail].
                for (j, &u) in u_acc.iter().enumerate() {
                    let base = j * 8;
                    params[base] = temperature;
                    params[base + 1] = top_p;
                    params[base + 2] = u;
                    params[base + 7] = u_tail;
                }
                params[40] = temperature;
                params[41] = top_p;
                params[47] = u_tail;
            } else {
                params[0] = temperature;
                params[1] = top_p;
                params[2..7].copy_from_slice(&u_acc);
                params[7] = u_tail;
            }
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

        if pipelined {
            let vocab = ds41::VOCAB_SIZE;
            let mut output = [0u32; 6];
            let mut emitted_count = 0usize;
            self.verify_gguf_microbatches(tokens, positions, slots, histories, |runner, index, _| {
                let pipeline = runner
                    .gguf_pipeline
                    .as_ref()
                    .context("missing verification pipeline")?;
                let stage = &pipeline.gpus[GGUF_HEAD_GPU];
                let draft = runner.dspark.as_ref().context("DSpark weights missing")?;
                let params_ptr = draft.d_reject_params.as_ptr();
                let tok_out = draft.d_reject_tokens.as_ptr().cast_mut();
                let acc_out = draft.d_reject_count.as_ptr().cast_mut();
                if index < ds41::DSPARK_BLOCK_SIZE {
                    let draft_row = if draft_source == DraftSource::Deterministic {
                        std::ptr::null()
                    } else {
                        draft.draft_logits.as_ptr().wrapping_add(index * vocab)
                    };
                    // Reuse precomputed draft DsDistMeta in ws->meta[6 + index] saved by
                    // dspark_draft_5_prob so each row checks only 1 target row (160 CTAs).
                    let draft_meta_slot = if draft_source == DraftSource::Deterministic {
                        -1
                    } else {
                        count_i32(6 + index)
                    };
                    check_cuda(
                        // SAFETY: `stage.scratch.logits[0..vocab]` holds the freshly projected
                        // target logits for `index` on `GGUF_HEAD_GPU`; stream sync precedes reads.
                        // `index < DSPARK_BLOCK_SIZE`, so the draft ID, the 8-value parameter row
                        // and the token slot stay inside their pinned buffers.
                        unsafe {
                            ffi::ds_dspark_reject_one_f32(
                                stage.scratch.logits.as_ptr(),
                                draft_row,
                                draft.d_out_ids.as_ptr().wrapping_add(1 + index),
                                params_ptr.wrapping_add(index * 8),
                                tok_out.wrapping_add(index),
                                acc_out,
                                draft_meta_slot,
                                count_i32(vocab),
                                stage.stream.raw(),
                            )
                        },
                        "row-by-row speculative rejection",
                    )?;
                    stage.stream.sync()?;
                    let accepted = draft.d_reject_count.as_slice()[0] == 1;
                    let tok = draft.d_reject_tokens.as_slice()[index];
                    runner.validate_output_tokens("row-by-row speculative rejection", &[tok])?;
                    output[index] = tok;
                    emitted_count = index + 1;
                    return Ok(accepted);
                }
                // All 5 proposals accepted -> sample exact bonus token directly from row 5 logits.
                check_cuda(
                    // SAFETY: `logits[0..vocab]` holds the freshly projected bonus-row target
                    // logits. Offsets 40, 41 and 47 lie inside the `12 * 8` parameter buffer and
                    // `tok_out + DSPARK_BLOCK_SIZE` inside the `6 * 6` token buffer. The host reads
                    // the result only after the stream syncs.
                    unsafe {
                        ffi::ds_sample_top_p_f32(
                            stage.scratch.logits.as_ptr(),
                            params_ptr.wrapping_add(40),
                            params_ptr.wrapping_add(41),
                            params_ptr.wrapping_add(47),
                            tok_out.wrapping_add(ds41::DSPARK_BLOCK_SIZE),
                            1,
                            count_i32(vocab),
                            stage.stream.raw(),
                        )
                    },
                    "row-by-row speculative bonus sample",
                )?;
                stage.stream.sync()?;
                let bonus = draft.d_reject_tokens.as_slice()[ds41::DSPARK_BLOCK_SIZE];
                runner.validate_output_tokens("row-by-row speculative bonus", &[bonus])?;
                output[ds41::DSPARK_BLOCK_SIZE] = bonus;
                emitted_count = ds41::DSPARK_BLOCK_SIZE + 1;
                Ok(false)
            })?;
            ensure!(
                (1..=6).contains(&emitted_count),
                "invalid row-by-row speculative count {emitted_count}"
            );
            return Ok((emitted_count, output));
        }

        self.forward_gguf_rows(
            tokens,
            positions,
            slots,
            histories,
            None,
            None,
            GgufForwardPass::Decode,
        )?;
        let pipeline = self
            .gguf_pipeline
            .as_ref()
            .context("speculative decode pipeline missing")?;
        let stage = &pipeline.gpus[GGUF_HEAD_GPU];
        self.device.set_device(GGUF_HEAD_GPU)?;
        let result = (|| {
            // SAFETY: The dense forward pass produced six contiguous hidden rows.
            unsafe {
                pipeline.project_logits(
                    stage.scratch.h_norm.as_ptr(),
                    stage.scratch.logits.as_ptr().cast_mut(),
                    6,
                    true,
                    &stage.stream,
                )
            }?;
            self.sample_gguf_verified_rows(stage, 0, 0..5, 0, draft_source)
        })();
        self.device.set_device(0)?;
        result
    }

    /// Execute ONE fused B=6 stochastic verify + on-GPU exact DSpark-5 rejection-sampling step in
    /// ONE CUDA Graph launch (`verify_prob_graph_b6`):
    /// - Skips dead `argmax` on Layer 39
    /// - Overlaps `ds_dspark_reject_sample_f32` on `stream` with `dspark_seed_wkv_aux` on `aux_stream`
    /// - Eliminates 1 full CPU-GPU `stream.sync()` + 9 ungraphed kernel launches per decode step!
    #[expect(
        clippy::too_many_arguments,
        reason = "the per-row verify arrays and sampling settings are separate caller-owned inputs"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "one straight-line launch sequence on the decode hot path; splitting it risks reordering kernel launches and stream waits"
    )]
    fn forward_real_verify_prob_b6(
        &mut self,
        token_ids: &[u32; 6],
        pos_ids: &[i32; 6],
        seq_slots: &[i32; 6],
        engram_histories: &[[i64; 3]; 6],
        temperature: f32,
        top_p: f32,
        rng_state: &mut u64,
        draft_source: DraftSource,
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
                draft_source,
            );
        }
        ensure!(
            draft_source == DraftSource::Dspark,
            "deterministic one-hot rejection sampling is only wired on the GGUF verify path"
        );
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
        let flight = FlightGuard::enter(self.metrics.as_ref(), FlightPhase::DecodeDspark, b);
        flight.set_subop(FlightSubop::GpuExec);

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
        // SAFETY: `d_engram_expected` is a live one-entry pinned `u32` flag that the GPU reads only
        // atomically, as `uva_store_release` requires.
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
            // SAFETY: `bf16` has the size and alignment of `u16`, and the new slice reborrows the
            // exclusive `out_u16` borrow for its whole lifetime.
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
                .expect(DSPARK_LOADED)
                .verify_prob_graph_b6
                .as_ref()
                .expect(GRAPH_CAPTURED)
                .launch(&self.stream)?;
            let _ = self.stream.is_idle();
            flight.set_subop(FlightSubop::EngramGather);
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
                // SAFETY: `rp` is the first of the two aligned flags in the pinned `d_engram_ready`
                // buffer, which the GPU reads only atomically.
                unsafe {
                    uva_store_release(rp, epoch);
                }
                guard.done0 = true;
                gather_engram(1, &tables.tables, hasher, &mut self.scratch.engram_emb_uva)?;
                // SAFETY: `rp + 1` is the second aligned flag of the same two-entry pinned buffer.
                unsafe {
                    uva_store_release(rp.wrapping_add(1), epoch);
                }
                guard.done1 = true;
            }
            flight.set_subop(FlightSubop::StreamSync);
            self.stream.sync()?;
        } else {
            if let (Some(tables), Some(hasher)) =
                (engram_tables.as_ref(), self.engram_hasher.as_deref())
            {
                gather_engram(0, &tables.tables, hasher, &mut self.scratch.engram_emb_uva)?;
                gather_engram(1, &tables.tables, hasher, &mut self.scratch.engram_emb_uva)?;
            }
            let rp = self.scratch.d_engram_ready.as_mut_ptr();
            // SAFETY: `rp` is the first of the two aligned flags in the pinned `d_engram_ready`
            // buffer, which the GPU reads only atomically.
            unsafe { uva_store_release(rp, epoch) };
            // SAFETY: `rp + 1` is the second aligned flag of the same two-entry pinned buffer.
            unsafe { uva_store_release(rp.wrapping_add(1), epoch) };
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
            self.dspark.as_mut().expect(DSPARK_LOADED).verify_prob_graph_b6 = Some(graph);
        }

        // Kick async hot-swaps AFTER sync so DMA overlaps behind next step's draft_prob_graph!
        flight.set_subop(FlightSubop::HotSwap);
        self.step_async_hot_swap(12, 1)?;

        let (cnt, toks) = {
            let dsp = self.dspark.as_ref().expect(DSPARK_LOADED);
            let cnt = id_usize(dsp.d_reject_count.as_slice()[0]).clamp(1, 6);
            let mut toks = [0u32; 6];
            toks.copy_from_slice(&dsp.d_reject_tokens.as_slice()[..6]);
            (cnt, toks)
        };
        self.validate_output_tokens("dspark_verify_prob_b6", &toks[..cnt])?;
        self.step_arena.reset();
        Ok((cnt, toks))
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

    pub(super) fn record_dspark_seed_rows(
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
        let d = count_i32(ds41::HIDDEN_SIZE);
        check_cuda(
            // SAFETY: Callers seed at most `WINDOW_RING_CAP` rows (prefill seeds only the last
            // `WINDOW_RING_CAP`), so `n_tokens` fits the `WINDOW_RING_CAP`-row `DSpark` buffers.
            // The caller passes `first_row` so that the `n_tokens` rows starting there are
            // target-hidden rows of `main_hidden` already written on `stream`.
            unsafe {
                dsp.main_proj.project_with_staging(
                    dsp.main_hidden
                        .as_ptr()
                        .wrapping_add(first_row * 3 * ds41::HIDDEN_SIZE),
                    dsp.main_x_raw.as_ptr().cast_mut(),
                    count_i32(n_tokens),
                    staging,
                    s,
                )
            },
            "dspark_main_proj",
        )?;
        check_cuda(
            // SAFETY: Callers seed at most `WINDOW_RING_CAP` rows (prefill seeds only the last
            // `WINDOW_RING_CAP`), so `n_tokens` fits the `WINDOW_RING_CAP`-row `DSpark` buffers.
            // The main projection wrote `main_x_raw` earlier on the same stream.
            unsafe {
                ffi::ds_rmsnorm_bf16(
                    dsp.main_x_raw.as_ptr(),
                    dsp.main_norm.as_ptr(),
                    dsp.main_x.as_ptr().cast_mut(),
                    count_i32(n_tokens),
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
                // SAFETY: Callers seed at most `WINDOW_RING_CAP` rows (prefill seeds only the last
                // `WINDOW_RING_CAP`), so `n_tokens` fits the `WINDOW_RING_CAP`-row `DSpark`
                // buffers. The peer copy above filled `seed_hidden` on `stage_stream`, and the
                // stage's own dequantization scratch is only used on that stream.
                unsafe {
                    layer.wkv.project_with_staging(
                        layer.seed_hidden.as_ptr(),
                        layer.seed_kv.as_ptr().cast_mut(),
                        count_i32(n_tokens),
                        Some(&stage.dequant_bf16_scratch),
                        stage_stream.raw(),
                    )
                },
                "dspark_seed_wkv",
            )?;
            check_cuda(
                // SAFETY: `seed_kv` holds the `n_tokens` rows written above on `stage_stream`. The
                // caller's positions and slots cover rows `first_row..first_row + n_tokens`, and
                // each `DSpark` layer's `window_kv` is a ring of `WINDOW_RING_CAP` rows per slot.
                unsafe {
                    ffi::ds_kv_norm_rope_scatter_strided_bf16(
                        layer.seed_kv.as_ptr(),
                        count_i32(ds41::HEAD_DIM),
                        layer.kv_norm.as_ptr(),
                        self.rope_cos_sin_sw.as_ptr(),
                        positions.wrapping_add(first_row),
                        slots.wrapping_add(first_row),
                        layer.window_kv.as_ptr().cast_mut(),
                        count_i32(WINDOW_RING_CAP),
                        count_i32(n_tokens),
                        count_i32(ds41::HEAD_DIM),
                        count_i32(ds41::QK_ROPE_HEAD_DIM),
                        ds41::RMS_NORM_EPS,
                        self.scratch.kv_format.kernel_flag(),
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
    ///
    /// Does nothing when `DSpark` is not loaded or `n_tokens` is zero.
    ///
    /// # Errors
    ///
    /// Returns an error when a CUDA launch, stream synchronization or graph capture fails.
    ///
    /// # Panics
    ///
    /// Panics only if `DSpark` state disappears between the early check and its use, which
    /// `&mut self` rules out.
    pub fn dspark_seed_kv(&mut self, seq_slot: i32, start_pos: i32, n_tokens: usize) -> Result<()> {
        if self.dspark.is_none() || n_tokens == 0 {
            return Ok(());
        }
        {
            let dsp = self.dspark.as_mut().expect(DSPARK_LOADED);
            let pos_sl = dsp.d_seed_pos.as_mut_slice();
            let slot_sl = dsp.d_seed_slots.as_mut_slice();
            for i in 0..n_tokens {
                pos_sl[i] = start_pos + count_i32(i);
                slot_sl[i] = seq_slot;
            }
        }
        let has_graph = self.dspark.as_ref().expect(DSPARK_LOADED).seed_graphs.contains_key(&n_tokens);
        if has_graph {
            self.dspark.as_ref().expect(DSPARK_LOADED).seed_graphs[&n_tokens].launch(&self.stream)?;
        } else {
            self.record_dspark_seed(n_tokens, &self.stream)?;
            self.stream.sync()?;
            let graph = CudaGraphExec::capture(&self.stream, |st| {
                self.record_dspark_seed(n_tokens, st)
            })?;
            self.dspark.as_mut().expect(DSPARK_LOADED).seed_graphs.insert(n_tokens, graph);
        }
        Ok(())
    }

    fn enqueue_dspark_draft_stages(&mut self) -> Result<()> {
        self.enqueue_dspark_draft_stages_bank(0, HandoffAck::Skip)
    }

    fn enqueue_dspark_draft_stages_bank(
        &mut self,
        bank: usize,
        handoff_ack: HandoffAck,
    ) -> Result<()> {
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
                // SAFETY: Previous output remains live until this peer copy finishes;
                // when pipelining bank 1 behind bank 0, `ev_prefill_received` blocks
                // `previous_gpu` from overwriting its scratch until this copy finishes.
                unsafe {
                    self.device.memcpy_peer_async(
                        stage.scratch.h_hc.as_ptr().cast_mut().cast(),
                        gpu,
                        previous.scratch.h_hc.as_ptr().cast(),
                        previous_gpu,
                        rows * ds41::HC_MULT * ds41::HIDDEN_SIZE * size_of::<u16>(),
                        &stage.stream,
                    )?;
                }
                // SAFETY: As above, for the `pre_mix` rows of the same draft block.
                unsafe {
                    self.device.memcpy_peer_async(
                        stage.scratch.pre_mix.as_ptr().cast_mut().cast(),
                        gpu,
                        previous.scratch.pre_mix.as_ptr().cast(),
                        previous_gpu,
                        rows * ds41::HC_MULT * size_of::<f32>(),
                        &stage.stream,
                    )?;
                }
                // SAFETY: As above, for the `h_norm` rows of the same draft block.
                unsafe {
                    self.device.memcpy_peer_async(
                        stage.scratch.h_norm.as_ptr().cast_mut().cast(),
                        gpu,
                        previous.scratch.h_norm.as_ptr().cast(),
                        previous_gpu,
                        rows * ds41::HIDDEN_SIZE * size_of::<u16>(),
                        &stage.stream,
                    )?;
                }
                if handoff_ack == HandoffAck::Signal {
                    stage.ev_prefill_received.record(&stage.stream)?;
                    self.device.set_device(previous_gpu)?;
                    stage.ev_prefill_received.wait_on(&previous.stream)?;
                    self.device.set_device(gpu)?;
                }
            }
            let draft = self
                .dspark
                .as_ref()
                .context("DSpark draft weights missing")?;
            if let Some(graph) = &draft.draft_stage_graphs[bank][m_lid] {
                graph.launch(&stage.stream)?;
            } else {
                self.record_dspark_draft_stage(m_lid, bank, &stage.stream)?;
                stage.stream.sync()?;
                let graph = CudaGraphExec::capture(&stage.stream, |stream| {
                    self.record_dspark_draft_stage(m_lid, bank, stream)
                })?;
                self.dspark.as_mut().expect(DSPARK_LOADED).draft_stage_graphs[bank][m_lid] = Some(graph);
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
        // SAFETY: `prev_stage.scratch.h_norm` remains live until this peer copy completes.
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
        if handoff_ack == HandoffAck::Signal {
            head_stage.ev_prefill_received.record(&head_stage.stream)?;
            self.device.set_device(DSPARK_GPU)?;
            head_stage.ev_prefill_received.wait_on(&prev_stage.stream)?;
            self.device.set_device(GGUF_HEAD_GPU)?;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "one straight-line launch sequence on the decode hot path; splitting it risks reordering kernel launches and stream waits"
    )]
    fn record_dspark_draft_stage(
        &self,
        m_lid: usize,
        bank: usize,
        stream: &CudaStream,
    ) -> Result<()> {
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
        let tok_base = bank * b;
        let d = count_i32(ds41::HIDDEN_SIZE);
        let hc = count_i32(ds41::HC_MULT);
        let s = stream.raw();
        let h_a = scratch.h_hc.as_ptr().cast_mut();
        let h_b = scratch.h_hc_alt.as_ptr().cast_mut();
        let pm_a = scratch.pre_mix.as_ptr().cast_mut();
        let pm_b = scratch.next_pre_mix.as_ptr().cast_mut();
        let qr_kv_stride = count_i32(ds41::Q_LORA_RANK + ds41::HEAD_DIM);
        let rope_ptr = self.rope_cos_sin_sw.as_ptr();

        if m_lid == 0 {
            check_cuda(
                // SAFETY: `b` is the five-row `DSpark` block on this stage's scratch, and
                // `tok_base = bank * b` stays inside the per-bank pinned draft arrays. `pre_mix`
                // and `d_init_pre` hold `HC_MULT` f32 mixes per row, and the copy is queued on `s`.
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
                // SAFETY: `b` is the five-row `DSpark` block on this stage's scratch, and
                // `tok_base = bank * b` stays inside the per-bank pinned draft arrays. The checked
                // kernel rejects IDs outside `VOCAB_SIZE`, and `h_a` holds `b` HC rows.
                unsafe {
                    ffi::ds_gguf_embed_expand_hc_bf16_checked(
                        gguf_abi_id(pipeline.embed.format),
                        dsp.d_draft_tids.as_ptr().wrapping_add(tok_base),
                        pipeline.embed.packed.as_ptr(),
                        h_a,
                        count_i32(b),
                        d,
                        hc,
                        count_u64(ds41::VOCAB_SIZE),
                        s,
                    )
                },
                "dspark_embed_expand",
            )?;
        }
        check_cuda(
            // SAFETY: `bank < DSPARK_DRAFT_BANKS`, so `d_start_pos + bank` is inside its pinned
            // array, and `topk_indices` holds the window indices for the `b` draft rows.
            unsafe {
                ffi::ds_build_dspark_topk_idxs(
                    dsp.d_start_pos.as_ptr().wrapping_add(bank),
                    layer.topk_indices.as_ptr().cast_mut(),
                    count_i32(ds41::SLIDING_WINDOW),
                    count_i32(WINDOW_RING_CAP),
                    count_i32(b),
                    s,
                )
            },
            "dspark_topk_idxs",
        )?;

        if m_lid == 0 {
            check_cuda(
                // SAFETY: `b` is the five-row `DSpark` block on this stage's scratch, and
                // `tok_base = bank * b` stays inside the per-bank pinned draft arrays. `h_a`,
                // `pm_a` and `h_norm` hold `b` rows and `attn_norm` has the hidden size. It is
                // queued on `s` after the embedding expansion.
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
                "dspark_l0_pre_attn_norm",
            )?;
        }
        let mega_lid = count_i32(ds41::NUM_HIDDEN_LAYERS + m_lid);

        check_cuda(
            // SAFETY: `h_norm` and `qr` hold the `b` complete draft rows for this projection,
            // queued on `s` after the norm.
            unsafe {
                layer.wq_a_kv.project(
                    scratch.h_norm.as_ptr(),
                    scratch.qr.as_ptr().cast_mut(),
                    count_i32(b),
                    s,
                )
            },
            "dspark_wq_a_kv",
        )?;
        stage.ev_fork_attn.record(stream)?;
        stage.ev_fork_attn.wait_on(&stage.aux_stream)?;
        check_cuda(
            // SAFETY: `b` is the five-row `DSpark` block on this stage's scratch, and
            // `tok_base = bank * b` stays inside the per-bank pinned draft arrays. The KV half of
            // each `qr` row starts at `Q_LORA_RANK`, and `self_kv` holds `DSPARK_BLOCK_SIZE` rows.
            // `aux_stream` waited on `ev_fork_attn`, recorded after `wq_a_kv`.
            unsafe {
                ffi::ds_kv_norm_rope_write_strided_bf16(
                    scratch.qr.as_ptr().wrapping_add(ds41::Q_LORA_RANK),
                    qr_kv_stride,
                    layer.kv_norm.as_ptr(),
                    rope_ptr,
                    dsp.d_draft_pos.as_ptr().wrapping_add(tok_base),
                    layer.self_kv.as_ptr().cast_mut(),
                    std::ptr::null_mut(),
                    count_i32(b),
                    count_i32(ds41::HEAD_DIM),
                    count_i32(ds41::QK_ROPE_HEAD_DIM),
                    ds41::RMS_NORM_EPS,
                    self.scratch.kv_format.kernel_flag(),
                    stage.aux_stream.raw(),
                )
            },
            "dspark_self_kv_aux",
        )?;
        stage.ev_join_kv.record(&stage.aux_stream)?;

        check_cuda(
            // SAFETY: `qr`, `qr_norm` and `q` hold the `b` draft rows; the query half of `qr` was
            // written by `wq_a_kv` on `s`, and `aux_stream` only reads the KV half.
            unsafe {
                layer.wq_b.project_normalized(
                    scratch.qr.as_ptr(),
                    qr_kv_stride,
                    layer.q_norm.as_ptr(),
                    scratch.qr_norm.as_ptr().cast_mut(),
                    scratch.q.as_ptr().cast_mut(),
                    count_i32(b),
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
            // SAFETY: `b` is the five-row `DSpark` block on this stage's scratch, and
            // `tok_base = bank * b` stays inside the per-bank pinned draft arrays. `q` and
            // `attention_output` hold `b` rows, and `window_kv` holds a `WINDOW_RING_CAP` ring per
            // slot. `s` waited on `ev_join_kv`, so `self_kv` from `aux_stream` is complete.
            unsafe {
                ffi::ds_sparse_mla_attn_rope_dual_bf16(
                    scratch.q.as_ptr(),
                    layer.window_kv.as_ptr(),
                    layer.self_kv.as_ptr(),
                    dsp.d_draft_slots.as_ptr().wrapping_add(tok_base),
                    layer.attn_sink.as_ptr(),
                    layer.topk_indices.as_ptr(),
                    rope_ptr,
                    dsp.d_draft_pos.as_ptr().wrapping_add(tok_base),
                    scratch.attention_output().cast_mut(),
                    count_i32(b),
                    count_i32(ds41::NUM_ATTENTION_HEADS),
                    count_i32(ds41::HEAD_DIM),
                    count_i32(ds41::QK_ROPE_HEAD_DIM),
                    count_i32(WINDOW_RING_CAP),
                    0,
                    // comp_kv_seq = dsp.self_kv directly; its rows are BF16 in every format.
                    0,
                    count_i32(ds41::SLIDING_WINDOW + b),
                    size_f32(ds41::HEAD_DIM).sqrt().recip(),
                    s,
                )
            },
            "dspark_mla",
        )?;
        check_cuda(
            // SAFETY: `h_a`, `pm_b` and the mixes hold the `b` draft rows. `aux_stream` waited on
            // `ev_fork_shared`, recorded after `h_a` was final, and `s` reads the outputs only
            // after `ev_join_attn`.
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
                    count_i32(b),
                    ds41::RMS_NORM_EPS,
                    ds41::HC_EPS,
                    stage.aux_stream.raw(),
                )
            },
            "dspark_hc_attn_aux",
        )?;
        stage.ev_join_attn.record(&stage.aux_stream)?;

        check_cuda(
            // SAFETY: `attention_output` and `o_lora` hold the `b` draft rows for the grouped
            // projection, queued on `s` after attention.
            unsafe {
                layer.wo_a.project_grouped(
                    scratch.attention_output(),
                    scratch.o_lora.as_ptr().cast_mut(),
                    count_i32(b),
                    s,
                )
            },
            "dspark_wo_a",
        )?;
        check_cuda(
            // SAFETY: `o_lora` and `sub_out` hold the `b` draft rows for this projection, queued on
            // `s` after `wo_a`.
            unsafe {
                layer.wo_b.project(
                    scratch.o_lora.as_ptr(),
                    scratch.sub_out.as_ptr().cast_mut(),
                    count_i32(b),
                    s,
                )
            },
            "dspark_wo_b",
        )?;
        stage.ev_join_attn.wait_on(stream)?;

        // Fuse the attention residual update with the draft FFN norm.
        check_cuda(
            // SAFETY: `sub_out`, `h_a`, `h_b`, `pm_b`, `h_norm` and the mixes hold the `b` draft
            // rows. `s` waited on `ev_join_attn`, so the mixes from `aux_stream` are complete.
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
            // SAFETY: `h_norm` and `ffn_gate` hold the `b` draft rows for this projection.
            // `aux_stream` waited on `ev_fork_shared`, recorded after `h_norm` was written.
            unsafe {
                layer.shared_w13.project(
                    scratch.h_norm.as_ptr(),
                    scratch.ffn_gate.as_ptr().cast_mut(),
                    count_i32(b),
                    stage.aux_stream.raw(),
                )
            },
            "dspark_shared_w13_aux",
        )?;
        check_cuda(
            // SAFETY: `ffn_gate` holds the `b` stacked gate and up rows written above on
            // `aux_stream`, and `ffn_act` holds `b` rows of `MOE_INTERMEDIATE_SIZE`.
            unsafe {
                ffi::ds_swiglu_stacked_bf16(
                    scratch.ffn_gate.as_ptr(),
                    scratch.ffn_act.as_ptr().cast_mut(),
                    count_i32(b),
                    count_i32(ds41::MOE_INTERMEDIATE_SIZE),
                    ds41::SWIGLU_LIMIT,
                    stage.aux_stream.raw(),
                )
            },
            "dspark_shared_swiglu_aux",
        )?;
        check_cuda(
            // SAFETY: `ffn_act` and `sub_out` hold the `b` draft rows for this projection; it
            // follows the SwiGLU on `aux_stream`, and `s` reads `sub_out` only after `ev_join_ffn`.
            unsafe {
                layer.shared_w2.project(
                    scratch.ffn_act.as_ptr(),
                    scratch.sub_out.as_ptr().cast_mut(),
                    count_i32(b),
                    stage.aux_stream.raw(),
                )
            },
            "dspark_shared_w2_aux",
        )?;
        check_cuda(
            // SAFETY: `h_b`, `pm_a` and the mixes hold the `b` draft rows. `aux_stream` waited on
            // `ev_fork_shared`, recorded after `h_b` was final, and `s` reads the outputs only
            // after `ev_join_ffn`.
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
                    count_i32(b),
                    ds41::RMS_NORM_EPS,
                    ds41::HC_EPS,
                    stage.aux_stream.raw(),
                )
            },
            "dspark_hc_ffn_aux",
        )?;
        stage.ev_join_ffn.record(&stage.aux_stream)?;

        check_cuda(
            // SAFETY: `h_norm` holds the `b` draft rows written on `s`, and `gate_logits` holds
            // `N_ROUTED_EXPERTS` logits per row, more than the `DSPARK_N_ROUTED_EXPERTS` written
            // here.
            unsafe {
                ffi::ds_bf16_gate_coop_f32(
                    scratch.h_norm.as_ptr(),
                    layer.gate_weight.as_ptr(),
                    scratch.gate_logits.as_ptr().cast_mut(),
                    count_i32(b),
                    count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                    d,
                    s,
                )
            },
            "dspark_router_logits",
        )?;
        check_cuda(
            // SAFETY: `gate_logits` holds the `b` router rows written above on `s`, and the routing
            // outputs hold `NUM_EXPERTS_PER_TOK` entries per row, at least
            // `DSPARK_NUM_EXPERTS_PER_TOK`.
            unsafe {
                ffi::ds_moe_gate_topk(
                    scratch.gate_logits.as_ptr(),
                    layer.gate_bias.as_ptr(),
                    scratch.moe_weights.as_ptr().cast_mut(),
                    scratch.moe_indices.as_ptr().cast_mut(),
                    count_i32(b),
                    count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                    count_i32(ds41::DSPARK_NUM_EXPERTS_PER_TOK),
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
            // SAFETY: `sub_out`, `sub_out_f32`, `h_a`, `h_b`, `pm_a`, `h_norm` and the mixes hold
            // the `b` draft rows, and `norm_w` has the hidden size. `s` waited on `ev_join_ffn`, so
            // the shared expert and mixes from `aux_stream` are complete.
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
                    count_i32(b),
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
        sampling: DraftSampling,
        k_steps: usize,
        bank: usize,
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
        let out_base = bank * (b + 1);
        let rng_base = bank * b;
        let s = stream.raw();
        let logits_dst = dsp.draft_logits.as_ptr().cast_mut();
        // SAFETY: `h_norm` on the head stage holds the `b` final draft rows written on `stream`,
        // and `draft_logits` holds `DSPARK_BLOCK_SIZE` full vocabulary rows.
        unsafe {
            pipeline.project_logits(
                head_stage.scratch.h_norm.as_ptr(),
                logits_dst,
                b,
                true,
                stream,
            )
        }?;
        for i in 0..k_steps.min(b) {
            if sampling == DraftSampling::Probabilistic {
                check_cuda(
                    // SAFETY: `i < b`, so `logits_dst + i * VOCAB_SIZE` is a `draft_logits` row.
                    // `out_base + i + 1 <= bank * (b + 1) + b` and `rng_base + i` stay inside this
                    // bank's pinned slots, and `bank < DSPARK_DRAFT_BANKS` indexes the sampling
                    // settings. The steps run in order on `s`.
                    unsafe {
                        ffi::ds_dspark_markov_add_sample_save_meta_f32(
                            logits_dst.wrapping_add(i * ds41::VOCAB_SIZE),
                            dsp.markov_embed.as_ptr(),
                            dsp.markov_head.as_ptr(),
                            dsp.d_out_ids.as_ptr().wrapping_add(out_base + i),
                            dsp.d_prob_temp.as_ptr().wrapping_add(bank),
                            dsp.d_prob_top_p.as_ptr().wrapping_add(bank),
                            dsp.d_prob_rng_u.as_ptr().wrapping_add(rng_base + i),
                            dsp.d_out_ids.as_ptr().cast_mut().wrapping_add(out_base + i + 1),
                            count_i32(ds41::VOCAB_SIZE),
                            count_i32(ds41::DSPARK_MARKOV_RANK),
                            count_i32(6 + i),
                            s,
                        )
                    },
                    "dspark_markov_prob_step",
                )?;
            } else {
                check_cuda(
                    // SAFETY: Same rows and slots as the probabilistic branch above, without the
                    // sampling settings.
                    unsafe {
                        ffi::ds_dspark_markov_add_argmax_f32(
                            logits_dst.wrapping_add(i * ds41::VOCAB_SIZE),
                            dsp.markov_embed.as_ptr(),
                            dsp.markov_head.as_ptr(),
                            dsp.d_out_ids.as_ptr().wrapping_add(out_base + i),
                            dsp.d_out_ids.as_ptr().cast_mut().wrapping_add(out_base + i + 1),
                            count_i32(ds41::VOCAB_SIZE),
                            count_i32(ds41::DSPARK_MARKOV_RANK),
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
    pub(super) fn sample_logits_on_gpu(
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
            // SAFETY: The loop above wrote `b` entries into each pinned sampling buffer, so they
            // hold at least `b` rows, and `logits` and `out_ids` hold `b` rows of the step that
            // just ran on `self.stream`.
            unsafe {
                ffi::ds_sample_top_p_f32(
                    self.scratch.logits.as_ptr(),
                    self.scratch.d_sample_temps.as_ptr(),
                    self.scratch.d_sample_top_ps.as_ptr(),
                    self.scratch.d_sample_rng_u.as_ptr(),
                    self.scratch.out_ids.as_mut_ptr(),
                    count_i32(b),
                    count_i32(ds41::VOCAB_SIZE),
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
    pub(super) fn validate_output_tokens(&self, stage: &str, out_ids: &[u32]) -> Result<()> {
        let vocab = ds41::VOCAB_SIZE;
        if out_ids.iter().all(|&t| id_usize(t) < vocab) {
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
            if id_usize(tok) >= vocab {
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

    /// Generate greedy `DSpark` proposals, leaving the unused fifth output zero in four-proposal
    /// mode.
    ///
    /// # Errors
    ///
    /// Returns an error when `first_tok` is outside the vocabulary, `DSpark` is not loaded, a
    /// CUDA launch or graph capture fails, or the GPU emits an out-of-vocabulary token.
    ///
    /// # Panics
    ///
    /// Panics only if `DSpark` state disappears after the loaded check at the start, which
    /// `&mut self` rules out.
    pub fn dspark_draft_5(
        &mut self,
        seq_slot: i32,
        start_pos: i32,
        first_tok: u32,
    ) -> Result<[u32; 5]> {
        ensure!(
            id_usize(first_tok) < ds41::VOCAB_SIZE,
            "dspark_draft_5 first_tok ({first_tok:#x}) out of vocab bounds [0, {})",
            ds41::VOCAB_SIZE
        );
        {
            let dsp = self.dspark.as_mut().context("dspark not loaded")?;
            let tids = dsp.d_draft_tids.as_mut_slice();
            tids[0] = first_tok;
            tids[1..5].fill(ds41::DSPARK_NOISE_TOKEN_ID);
            let pos = dsp.d_draft_pos.as_mut_slice();
            let slots = dsp.d_draft_slots.as_mut_slice();
            for i in 0..5 {
                pos[i] = start_pos + 1 + count_i32(i);
                slots[i] = seq_slot;
            }
            dsp.d_start_pos.as_mut_slice()[0] = start_pos;
            dsp.d_out_ids.as_mut_slice()[0] = first_tok;
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        self.enqueue_dspark_draft_stages()?;
        let stream = self.dspark_stream();
        let state = self.dspark.as_ref().expect(DSPARK_LOADED);
        let proposals = state.greedy_proposals;
        let has_graph = state.draft_graph[0].is_some();
        if has_graph {
            self.dspark
                .as_ref()
                .expect(DSPARK_LOADED)
                .draft_graph[0]
                .as_ref()
                .expect(GRAPH_CAPTURED)
                .launch(stream)?;
            stream.sync()?;
        } else {
            self.record_dspark_head_stage(DraftSampling::Greedy, proposals, 0, stream)?;
            stream.sync()?;
            let graph = CudaGraphExec::capture(stream, |st| {
                self.record_dspark_head_stage(DraftSampling::Greedy, proposals, 0, st)
            })?;
            self.dspark.as_mut().expect(DSPARK_LOADED).draft_graph[0] = Some(graph);
        }
        self.device.set_device(0)?;
        let draft = {
            let out = self.dspark.as_ref().expect(DSPARK_LOADED).d_out_ids.as_slice();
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
    ///
    /// # Errors
    ///
    /// Same as [`Self::dspark_draft_k_prob`].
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

    /// Generate probabilistic `DSpark` draft tokens with a graph that runs `k_steps` steps (five
    /// steps for any `k_steps` other than 1, 2 or 3), leaving the draft logits in
    /// `draft_logits` for rejection sampling.
    ///
    /// When `stash_batch_idx` is set, the first `k_steps` draft-logit rows and their draft
    /// metadata are also copied into that stream's slot of the batched buffers.
    ///
    /// # Errors
    ///
    /// Returns an error when `first_tok` is outside the vocabulary, `DSpark` is not loaded, a
    /// CUDA launch or graph capture fails, or the GPU emits an out-of-vocabulary token.
    ///
    /// # Panics
    ///
    /// Panics only if `DSpark` state disappears after the loaded check at the start, which
    /// `&mut self` rules out.
    #[expect(
        clippy::too_many_arguments,
        reason = "public draft entry point mirroring `dspark_draft_5_prob`; each argument is a separate per-stream input"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "one straight-line launch sequence on the decode hot path; splitting it risks reordering kernel launches and stream waits"
    )]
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
            id_usize(first_tok) < ds41::VOCAB_SIZE,
            "dspark_draft_5_prob first_tok ({first_tok:#x}) out of vocab bounds [0, {})",
            ds41::VOCAB_SIZE
        );
        {
            let dsp = self.dspark.as_mut().context("dspark not loaded")?;
            let tids = dsp.d_draft_tids.as_mut_slice();
            tids[0] = first_tok;
            tids[1..5].fill(ds41::DSPARK_NOISE_TOKEN_ID);
            let pos = dsp.d_draft_pos.as_mut_slice();
            let slots = dsp.d_draft_slots.as_mut_slice();
            for i in 0..5 {
                pos[i] = start_pos + 1 + count_i32(i);
                slots[i] = seq_slot;
            }
            dsp.d_start_pos.as_mut_slice()[0] = start_pos;
            dsp.d_out_ids.as_mut_slice()[0] = first_tok;
            dsp.d_prob_temp.as_mut_slice()[0] = temperature;
            dsp.d_prob_top_p.as_mut_slice()[0] = top_p;
            let rng_u = dsp.d_prob_rng_u.as_mut_slice();
            for u in &mut rng_u[..5] {
                *u = next_uniform_f32(rng_state);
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
            let dsp = self.dspark.as_ref().expect(DSPARK_LOADED);
            match ks {
                1 => dsp.draft_prob_graph_k1.is_some(),
                2 => dsp.draft_prob_graph_k2.is_some(),
                3 => dsp.draft_prob_graph_k3.is_some(),
                _ => dsp.draft_prob_graph[0].is_some(),
            }
        };
        if has_graph {
            let dsp = self.dspark.as_ref().expect(DSPARK_LOADED);
            let g = match ks {
                1 => dsp.draft_prob_graph_k1.as_ref().expect(GRAPH_CAPTURED),
                2 => dsp.draft_prob_graph_k2.as_ref().expect(GRAPH_CAPTURED),
                3 => dsp.draft_prob_graph_k3.as_ref().expect(GRAPH_CAPTURED),
                _ => dsp.draft_prob_graph[0].as_ref().expect(GRAPH_CAPTURED),
            };
            g.launch(stream)?;
            if let Some(s_idx) = stash_batch_idx {
                let vocab = ds41::VOCAB_SIZE;
                let dst = dsp.draft_logits_batch.as_ptr().cast_mut().wrapping_add(s_idx * k_steps * vocab);
                check_cuda(
                    // SAFETY: Batched callers use at most 12 draft rows in all
                    // (`nb * k_steps <= 12`), so this stream's `k_steps` rows fit
                    // `draft_logits_batch`, and the copy follows the draft graph on `stream`.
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
                    // SAFETY: The kernel stashes `k_steps` draft metadata slots from slot
                    // `12 + s_idx * k_steps` in its own device workspace, after the draft graph on
                    // `stream`.
                    unsafe {
                        ffi::ds_dspark_stash_draft_meta(
                            count_i32(12 + s_idx * k_steps),
                            count_i32(k_steps),
                            stream.raw(),
                        )
                    },
                    "dspark_stash_draft_meta",
                )?;
            }
            stream.sync()?;
        } else {
            self.record_dspark_head_stage(DraftSampling::Probabilistic, ks, 0, stream)?;
            stream.sync()?;
            let graph = CudaGraphExec::capture(stream, |st| {
                self.record_dspark_head_stage(DraftSampling::Probabilistic, ks, 0, st)
            })?;
            let dsp = self.dspark.as_mut().expect(DSPARK_LOADED);
            match ks {
                1 => dsp.draft_prob_graph_k1 = Some(graph),
                2 => dsp.draft_prob_graph_k2 = Some(graph),
                3 => dsp.draft_prob_graph_k3 = Some(graph),
                _ => dsp.draft_prob_graph[0] = Some(graph),
            }
            if let Some(s_idx) = stash_batch_idx {
                let stream = self.dspark_stream();
                let dsp = self.dspark.as_ref().expect(DSPARK_LOADED);
                let vocab = ds41::VOCAB_SIZE;
                let dst = dsp.draft_logits_batch.as_ptr().cast_mut().wrapping_add(s_idx * k_steps * vocab);
                check_cuda(
                    // SAFETY: Batched callers use at most 12 draft rows in all
                    // (`nb * k_steps <= 12`), so this stream's `k_steps` rows fit
                    // `draft_logits_batch`, and the copy follows the draft head on `stream`.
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
                    // SAFETY: The kernel stashes `k_steps` draft metadata slots from slot
                    // `12 + s_idx * k_steps` in its own device workspace, after the draft head on
                    // `stream`.
                    unsafe {
                        ffi::ds_dspark_stash_draft_meta(
                            count_i32(12 + s_idx * k_steps),
                            count_i32(k_steps),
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
            let out = self.dspark.as_ref().expect(DSPARK_LOADED).d_out_ids.as_slice();
            [out[1], out[2], out[3], out[4], out[5]]
        };
        self.validate_output_tokens("dspark_draft_5_prob", &draft[..k_steps.min(5)])?;
        Ok(draft)
    }

    fn enqueue_dspark_head_bank(
        &mut self,
        bank: usize,
        sampling: DraftSampling,
        k_steps: usize,
        stash_batch_idx: Option<usize>,
    ) -> Result<()> {
        let stream = self.dspark_stream();
        let (proposals, has_graph) = {
            let dsp = self.dspark.as_ref().context("dspark not loaded")?;
            let p = if sampling == DraftSampling::Probabilistic {
                ds41::DSPARK_BLOCK_SIZE
            } else {
                dsp.greedy_proposals
            };
            let warm = if sampling == DraftSampling::Probabilistic {
                dsp.draft_prob_graph[bank].is_some()
            } else {
                dsp.draft_graph[bank].is_some()
            };
            (p, warm)
        };
        if has_graph {
            let dsp = self.dspark.as_ref().expect(DSPARK_LOADED);
            let graph = if sampling == DraftSampling::Probabilistic {
                dsp.draft_prob_graph[bank].as_ref().expect(GRAPH_CAPTURED)
            } else {
                dsp.draft_graph[bank].as_ref().expect(GRAPH_CAPTURED)
            };
            graph.launch(stream)?;
        } else {
            self.record_dspark_head_stage(sampling, proposals, bank, stream)?;
            stream.sync()?;
            let graph = CudaGraphExec::capture(stream, |st| {
                self.record_dspark_head_stage(sampling, proposals, bank, st)
            })?;
            let dsp = self.dspark.as_mut().expect(DSPARK_LOADED);
            if sampling == DraftSampling::Probabilistic {
                dsp.draft_prob_graph[bank] = Some(graph);
            } else {
                dsp.draft_graph[bank] = Some(graph);
            }
        }
        if let Some(s_idx) = stash_batch_idx {
            let stream = self.dspark_stream();
            let dsp = self.dspark.as_ref().expect(DSPARK_LOADED);
            let vocab = ds41::VOCAB_SIZE;
            let dst = dsp.draft_logits_batch
                .as_ptr()
                .cast_mut()
                .wrapping_add(s_idx * k_steps * vocab);
            check_cuda(
                // SAFETY: `draft_logits_batch` has 12 rows (`2 * 5 <= 12`) and `ws->meta[12..22]`
                // has 10 disjoint slots; executed sequentially on `GGUF_HEAD_GPU`'s stream.
                unsafe {
                    ffi::ds_cuda_memcpy_d2d(
                        dst.cast(),
                        dsp.draft_logits.as_ptr().cast(),
                        k_steps * vocab * std::mem::size_of::<f32>(),
                        stream.raw(),
                    )
                },
                "dspark_pair_save_draft_logits",
            )?;
            check_cuda(
                // SAFETY: As above: the pair path stashes at most 10 disjoint metadata slots,
                // `ws->meta[12..22]`, in order on this stream.
                unsafe {
                    ffi::ds_dspark_stash_draft_meta(
                        count_i32(12 + s_idx * k_steps),
                        count_i32(k_steps),
                        stream.raw(),
                    )
                },
                "dspark_pair_stash_draft_meta",
            )?;
        }
        Ok(())
    }

    /// Draft proposals for two paired C=2 GGUF streams, skipping `DSpark` for any stream
    /// with a prompt-lookup hit and pipelining `mtp.0 -> mtp.1 -> mtp.2 -> head` across
    /// GPUs 0..3 when both streams run `DSpark`.
    #[expect(
        clippy::too_many_lines,
        reason = "one straight-line launch sequence on the decode hot path; splitting it risks reordering kernel launches and stream waits"
    )]
    fn draft_dspark_pair(
        &mut self,
        items: &mut [DsparkBatchItem],
        k_drafts: usize,
    ) -> Result<[[u32; 5]; 2]> {
        ensure!(items.len() == 2, "draft_dspark_pair expects 2 items");
        let lookups = [items[0].prompt_draft, items[1].prompt_draft];
        match lookups {
            [Some(d0), Some(d1)] => {
                let dsp = self.dspark.as_mut().context("dspark not loaded")?;
                let b_ids = dsp.d_batch_draft_ids.as_mut_slice();
                if items[0].temperature > 1e-4 {
                    b_ids[0..k_drafts].copy_from_slice(&d0[..k_drafts]);
                }
                if items[1].temperature > 1e-4 {
                    b_ids[k_drafts..2 * k_drafts].copy_from_slice(&d1[..k_drafts]);
                }
                Ok([d0, d1])
            }
            [Some(d_hit), None] | [None, Some(d_hit)] => {
                let (hit_idx, draft_idx) = if lookups[0].is_some() { (0, 1) } else { (1, 0) };
                let it = &mut items[draft_idx];
                let d_gpu = if it.temperature > 1e-4 {
                    self.dspark_draft_k_prob(
                        it.seq_slot,
                        count_i32(it.pos - 1),
                        it.tok_cur,
                        it.temperature,
                        it.top_p,
                        &mut it.rng_state,
                        k_drafts,
                        Some(draft_idx),
                    )?
                } else {
                    self.dspark_draft_5(it.seq_slot, count_i32(it.pos - 1), it.tok_cur)?
                };
                let mut drafts = [[0u32; 5]; 2];
                drafts[hit_idx] = d_hit;
                drafts[draft_idx] = d_gpu;
                let dsp = self.dspark.as_mut().context("dspark not loaded")?;
                let b_ids = dsp.d_batch_draft_ids.as_mut_slice();
                for s_idx in 0..2 {
                    if items[s_idx].temperature > 1e-4 {
                        b_ids[s_idx * k_drafts..(s_idx + 1) * k_drafts]
                            .copy_from_slice(&drafts[s_idx][..k_drafts]);
                    }
                }
                Ok(drafts)
            }
            [None, None] => {
                for (s_idx, it) in items.iter().enumerate() {
                    ensure!(
                        id_usize(it.tok_cur) < ds41::VOCAB_SIZE,
                        "draft_dspark_pair[{s_idx}] tok_cur ({:#x}) out of vocab bounds [0, {})",
                        it.tok_cur,
                        ds41::VOCAB_SIZE
                    );
                }
                let stoch = [items[0].temperature > 1e-4, items[1].temperature > 1e-4];
                let sampling = stoch.map(|s| {
                    if s {
                        DraftSampling::Probabilistic
                    } else {
                        DraftSampling::Greedy
                    }
                });
                {
                    let dsp = self.dspark.as_mut().context("dspark not loaded")?;
                    let b = ds41::DSPARK_BLOCK_SIZE;
                    for (bank, it) in items.iter_mut().enumerate() {
                        let tok_base = bank * b;
                        let out_base = bank * (b + 1);
                        let start_pos = count_i32(it.pos - 1);
                        let tids = dsp.d_draft_tids.as_mut_slice();
                        tids[tok_base] = it.tok_cur;
                        for i in 1..b {
                            tids[tok_base + i] = ds41::DSPARK_NOISE_TOKEN_ID;
                        }
                        let pos = dsp.d_draft_pos.as_mut_slice();
                        let slots = dsp.d_draft_slots.as_mut_slice();
                        for i in 0..b {
                            pos[tok_base + i] = start_pos + 1 + count_i32(i);
                            slots[tok_base + i] = it.seq_slot;
                        }
                        dsp.d_start_pos.as_mut_slice()[bank] = start_pos;
                        dsp.d_out_ids.as_mut_slice()[out_base] = it.tok_cur;
                        if stoch[bank] {
                            dsp.d_prob_temp.as_mut_slice()[bank] = it.temperature;
                            dsp.d_prob_top_p.as_mut_slice()[bank] = it.top_p;
                            let rng_u = dsp.d_prob_rng_u.as_mut_slice();
                            for i in 0..b {
                                rng_u[tok_base + i] = next_uniform_f32(&mut it.rng_state);
                            }
                        }
                    }
                }
                std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

                // Overlap stream 1 behind stream 0 across GPUs 0..3 once both banks'
                // CUDA graphs are captured; on the single cold capture call, sync
                // stream 0 first so graph capture always runs with idle peer streams.
                let overlap_warm = {
                    let dsp = self.dspark.as_ref().expect(DSPARK_LOADED);
                    let head_warm = |bank: usize| {
                        if stoch[bank] {
                            dsp.draft_prob_graph[bank].is_some()
                        } else {
                            dsp.draft_graph[bank].is_some()
                        }
                    };
                    dsp.draft_stage_graphs[0].iter().all(Option::is_some)
                        && dsp.draft_stage_graphs[1].iter().all(Option::is_some)
                        && head_warm(0)
                        && head_warm(1)
                };

                let handoff_ack = if overlap_warm {
                    HandoffAck::Signal
                } else {
                    HandoffAck::Skip
                };
                self.enqueue_dspark_draft_stages_bank(0, handoff_ack)?;
                self.enqueue_dspark_head_bank(0, sampling[0], k_drafts, stoch[0].then_some(0))?;
                if !overlap_warm {
                    self.dspark_stream().sync()?;
                }
                self.enqueue_dspark_draft_stages_bank(1, HandoffAck::Skip)?;
                self.enqueue_dspark_head_bank(1, sampling[1], k_drafts, stoch[1].then_some(1))?;
                self.dspark_stream().sync()?;
                self.device.set_device(0)?;

                let greedy_proposals = self.dspark.as_ref().expect(DSPARK_LOADED).greedy_proposals;
                let mut drafts = [[0u32; 5]; 2];
                {
                    let dsp = self.dspark.as_ref().expect(DSPARK_LOADED);
                    let out = dsp.d_out_ids.as_slice();
                    let stride_out = ds41::DSPARK_BLOCK_SIZE + 1;
                    for s_idx in 0..2 {
                        let base = s_idx * stride_out;
                        let count = if stoch[s_idx] {
                            ds41::DSPARK_BLOCK_SIZE
                        } else {
                            greedy_proposals
                        };
                        drafts[s_idx][..count].copy_from_slice(&out[base + 1..base + 1 + count]);
                    }
                }
                for s_idx in 0..2 {
                    let check_len = if stoch[s_idx] {
                        k_drafts.min(ds41::DSPARK_BLOCK_SIZE)
                    } else {
                        greedy_proposals
                    };
                    self.validate_output_tokens("draft_dspark_pair", &drafts[s_idx][..check_len])?;
                }
                {
                    let dsp = self.dspark.as_mut().expect(DSPARK_LOADED);
                    let b_ids = dsp.d_batch_draft_ids.as_mut_slice();
                    for s_idx in 0..2 {
                        if stoch[s_idx] {
                            b_ids[s_idx * k_drafts..(s_idx + 1) * k_drafts]
                                .copy_from_slice(&drafts[s_idx][..k_drafts]);
                        }
                    }
                }
                Ok(drafts)
            }
        }
    }

    pub(super) fn prepare_dfly2_context(&self, slot: usize, predecessor: usize) -> Result<()> {
        let pipeline = self
            .gguf_pipeline
            .as_ref()
            .context("DFly2 requires the native GGUF pipeline")?;
        let capture = self.dfly2_capture.as_ref().context("DFly2 target capture missing")?;
        let draft = self.dfly2.as_ref().context("DFly2 weights missing")?;
        self.ensure_kv_pinned(slot, predecessor + 1)?;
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
    ///
    /// Returns `(emitted_tokens (1..=6), updated_engram_hist, n_accepted_drafts, [draft_us, verify_us, 0])`.
    ///
    /// # Errors
    ///
    /// Returns an error when `pos` is zero or leaves no room for the six verify rows, a required weight set
    /// is missing, a CUDA launch or synchronization fails, or the GPU emits an out-of-vocabulary
    /// token.
    #[expect(
        clippy::too_many_arguments,
        clippy::fn_params_excessive_bools,
        reason = "public decode entry point called from model/tests.rs; bundling the arguments or replacing `ignore_eos` would change a shared signature"
    )]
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
    ) -> Result<DsparkStepOutput> {
        self.forward_dspark_with_prompt_proposal(
            seq_slot, pos, tok_cur, init_hist, max_emit, ignore_eos, temperature,
            top_p, rng_state, None,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::fn_params_excessive_bools,
        reason = "called from scheduler.rs; bundling the arguments or replacing `ignore_eos` would change a shared signature"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "one straight-line launch sequence on the decode hot path; splitting it risks reordering kernel launches and stream waits"
    )]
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
    ) -> Result<DsparkStepOutput> {
        ensure!(pos > 0 && pos + 6 < self.scratch.max_seq_len);
        self.flush_async_prefill()?;
        let flight = FlightGuard::enter(self.metrics.as_ref(), FlightPhase::DecodeDspark, 6);
        flight.set_subop(FlightSubop::DsparkDraft);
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
            .filter(|_| prompt_draft.is_none())
        {
            self.engram_epoch = self.engram_epoch.wrapping_add(1).max(1);
            pipeline
                .engram
                .submit(self.engram_epoch, &[tok_cur], &[init_hist], None)?;
        }
        let draft_source = if prompt_draft.is_some() {
            DraftSource::Deterministic
        } else {
            DraftSource::Dspark
        };
        let draft = if let Some(tokens) = prompt_draft {
            ensure!(!dfly2, "prompt proposals require DSpark");
            if stochastic {
                ensure!(
                    self.gguf_pipeline.is_some(),
                    "stochastic prompt proposals require the GGUF pipeline"
                );
                let dsp = self.dspark.as_mut().context("DSpark weights missing")?;
                dsp.d_out_ids.as_mut_slice()[1..=5].copy_from_slice(&tokens);
                std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            }
            Ok(tokens)
        } else if dfly2 {
            self.dfly2_propose(idx_usize(seq_slot), pos, tok_cur, temperature, top_p, rng_state)
        } else if stochastic {
            self.dspark_draft_5_prob(
                seq_slot,
                count_i32(pos - 1),
                tok_cur,
                temperature,
                top_p,
                rng_state,
            )
        } else {
            self.dspark_draft_5(seq_slot, count_i32(pos - 1), tok_cur)
        };
        if let Some(pipeline) = self
            .gguf_pipeline
            .as_ref()
            .filter(|_| prompt_draft.is_none())
        {
            pipeline.engram.finish()?;
        }
        let draft = draft?;
        flight.set_subop(FlightSubop::DsparkVerify);
        let draft_us = total_u64(t0.elapsed().as_micros());
        let t1 = Instant::now();
        let verify_tids = [tok_cur, draft[0], draft[1], draft[2], draft[3], draft[4]];
        let verify_pos = [
            count_i32(pos),
            count_i32(pos + 1),
            count_i32(pos + 2),
            count_i32(pos + 3),
            count_i32(pos + 4),
            count_i32(pos + 5),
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
                draft_source,
            )?;
            for (k, &tok) in raw_tokens[..raw_count].iter().enumerate() {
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
        let verify_us = total_u64(t1.elapsed().as_micros());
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
    ///
    /// Preserves exact greedy (`T <= 1e-4`) and exact probabilistic rejection (`T > 1e-4`) per stream!
    ///
    /// # Errors
    ///
    /// Returns an error when `items` does not hold two to six streams, the verify rows exceed
    /// the scratch batch, a required weight set is missing, a CUDA launch or synchronization
    /// fails, or the GPU emits an out-of-vocabulary token.
    #[expect(
        clippy::too_many_lines,
        reason = "one straight-line launch sequence on the decode hot path; splitting it risks reordering kernel launches and stream waits"
    )]
    pub fn forward_real_dspark_decode_batch(
        &mut self,
        items: &mut [DsparkBatchItem],
    ) -> Result<Vec<DsparkStepOutput>> {
        let nb = items.len();
        ensure!(
            (2..=6).contains(&nb),
            "dspark batch size {nb} must be in 2..=6"
        );
        let pair_wave = self.gguf_verify_proposals().filter(|_| nb == 2);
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
        let flight = FlightGuard::enter(self.metrics.as_ref(), FlightPhase::DecodeDspark, total_toks);
        flight.set_subop(FlightSubop::DsparkDraft);

        let t0 = Instant::now();
        let vocab = ds41::VOCAB_SIZE;
        let all_drafts: Vec<[u32; 5]> = if pair_wave.is_some() {
            for it in items.iter() {
                ensure!(it.pos > 0 && it.pos + stride < self.scratch.max_seq_len);
            }
            let both_lookup = items.iter().all(|it| it.prompt_draft.is_some());
            if let Some(pipeline) = self
                .gguf_pipeline
                .as_ref()
                .filter(|_| !both_lookup)
            {
                self.engram_epoch = self.engram_epoch.wrapping_add(1).max(1);
                pipeline.engram.submit(
                    self.engram_epoch,
                    &[items[0].tok_cur, items[1].tok_cur],
                    &[items[0].init_hist, items[1].init_hist],
                    None,
                )?;
            }
            let pair_drafts = self.draft_dspark_pair(items, k_drafts);
            if let Some(pipeline) = self
                .gguf_pipeline
                .as_ref()
                .filter(|_| !both_lookup)
            {
                pipeline.engram.finish()?;
            }
            pair_drafts?.into_iter().collect()
        } else {
            let mut drafts: Vec<[u32; 5]> = Vec::with_capacity(nb);
            for (s_idx, it) in items.iter_mut().enumerate() {
                ensure!(it.pos > 0 && it.pos + stride < self.scratch.max_seq_len);
                let draft = if it.temperature > 1e-4 {
                    let d = self.dspark_draft_k_prob(
                        it.seq_slot,
                        count_i32(it.pos - 1),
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
                    self.dspark_draft_5(it.seq_slot, count_i32(it.pos - 1), it.tok_cur)?
                };
                drafts.push(draft);
            }
            drafts
        };
        let draft_us = total_u64(t0.elapsed().as_micros());

        flight.set_subop(FlightSubop::DsparkVerify);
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
                verify_pos.push(count_i32(it.pos + j));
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
        if pair_wave.is_some() {
            // Prepare per-stream, per-proposal rejection parameters (layout: 2 * 6 * 8 floats)
            // for any stochastic stream before starting paired M=2 microbatch verification.
            let any_stochastic = items.iter().any(|it| it.temperature > 1e-4);
            if any_stochastic {
                let dsp = self.dspark.as_mut().context("dspark not loaded")?;
                let params = dsp.d_reject_params.as_mut_slice();
                for (s_idx, it) in items.iter_mut().enumerate() {
                    if it.temperature > 1e-4 {
                        let u_acc = [
                            next_uniform_f32(&mut it.rng_state),
                            next_uniform_f32(&mut it.rng_state),
                            next_uniform_f32(&mut it.rng_state),
                            next_uniform_f32(&mut it.rng_state),
                            next_uniform_f32(&mut it.rng_state),
                        ];
                        let u_tail = next_uniform_f32(&mut it.rng_state);
                        for (j, &u) in u_acc[..k_drafts].iter().enumerate() {
                            let base = (s_idx * 6 + j) * 8;
                            params[base] = it.temperature;
                            params[base + 1] = it.top_p;
                            params[base + 2] = u;
                            params[base + 7] = u_tail;
                        }
                        let bonus_base = (s_idx * 6 + 5) * 8;
                        params[bonus_base] = it.temperature;
                        params[bonus_base + 1] = it.top_p;
                        params[bonus_base + 7] = u_tail;
                    }
                }
                std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            }
            // Interleave [s0_j, s1_j] for j in 0..stride so each microbatch starts at M=2
            // and shrinks dynamically to M=1 as soon as one stream rejects or finishes.
            let mut pair_rows = Vec::with_capacity(total_toks);
            for j in 0..stride {
                for s_idx in 0..2 {
                    let flat = s_idx * stride + j;
                    pair_rows.push(GgufDecodeRow {
                        token: verify_tids[flat],
                        position: verify_pos[flat],
                        slot: usize::try_from(verify_slots[flat])
                            .context("invalid GGUF verification slot")?,
                        history: hists[flat],
                        temperature: 0.0,
                        top_p: 1.0,
                        rng_state: 0,
                    });
                }
            }
            let stream_slots = [items[0].seq_slot, items[1].seq_slot];
            let base_pos = [items[0].pos, items[1].pos];
            let stream_stochastic = [items[0].temperature > 1e-4, items[1].temperature > 1e-4];
            let stream_deterministic = [
                items[0].prompt_draft.is_some(),
                items[1].prompt_draft.is_some(),
            ];
            let stream_ignore_eos = [items[0].ignore_eos, items[1].ignore_eos];
            let stream_max_emit = [items[0].max_emit, items[1].max_emit];
            let mut emitted_pair = [Vec::with_capacity(stride), Vec::with_capacity(stride)];
            let mut accepted_pair = [0usize; 2];

            self.verify_gguf_pair_microbatches(pair_rows, |runner, batch_rows, greedy_out, pruned| {
                let pipeline = runner
                    .gguf_pipeline
                    .as_ref()
                    .context("missing verification pipeline")?;
                let stage = &pipeline.gpus[GGUF_HEAD_GPU];
                let draft = runner.dspark.as_ref().context("DSpark weights missing")?;

                // Pass 1: launch exact stochastic rejection / bonus kernels for all active
                // stochastic rows in this wave so both streams share ONE stream.sync().
                let mut launched_stochastic = [None::<(usize, bool)>; 2];
                let mut any_launched = false;
                for (local_i, row) in batch_rows.iter().enumerate() {
                    if pruned[row.slot] {
                        continue;
                    }
                    let s_idx = usize::from(count_i32(row.slot) == stream_slots[1]);
                    if !stream_stochastic[s_idx] {
                        continue;
                    }
                    let step_j = idx_usize(row.position) - base_pos[s_idx];
                    let target_row = stage.scratch.logits.as_ptr().wrapping_add(local_i * vocab);
                    let tok_out = draft
                        .d_reject_tokens
                        .as_ptr()
                        .cast_mut()
                        .wrapping_add(s_idx * 6 + step_j);
                    if step_j < k_drafts {
                        let deterministic = stream_deterministic[s_idx];
                        let draft_row = if deterministic {
                            std::ptr::null()
                        } else {
                            draft
                                .draft_logits_batch
                                .as_ptr()
                                .wrapping_add((s_idx * k_drafts + step_j) * vocab)
                        };
                        let draft_id = draft
                            .d_batch_draft_ids
                            .as_ptr()
                            .wrapping_add(s_idx * k_drafts + step_j);
                        let params_ptr = draft
                            .d_reject_params
                            .as_ptr()
                            .wrapping_add((s_idx * 6 + step_j) * 8);
                        let acc_out = draft
                            .d_reject_count
                            .as_ptr()
                            .cast_mut()
                            .wrapping_add(s_idx);
                        let draft_meta_slot = if deterministic {
                            -1
                        } else {
                            count_i32(12 + s_idx * k_drafts + step_j)
                        };
                        check_cuda(
                            // SAFETY: `stage.scratch.logits[local_i]` holds freshly projected
                            // target logits; `draft_logits_batch` and `ws->meta[12..22]` hold
                            // disjoint pre-stashed per-stream draft distributions on GPU 3.
                            unsafe {
                                ffi::ds_dspark_reject_one_f32(
                                    target_row,
                                    draft_row,
                                    draft_id,
                                    params_ptr,
                                    tok_out,
                                    acc_out,
                                    draft_meta_slot,
                                    count_i32(vocab),
                                    stage.stream.raw(),
                                )
                            },
                            "paired row-by-row speculative rejection",
                        )?;
                        launched_stochastic[s_idx] = Some((step_j, false));
                    } else {
                        let params_ptr = draft
                            .d_reject_params
                            .as_ptr()
                            .wrapping_add((s_idx * 6 + 5) * 8);
                        check_cuda(
                            // SAFETY: `target_row` holds the freshly projected bonus-row logits.
                            // The parameter row `(s_idx * 6 + 5) * 8` and offsets 1 and 7 lie
                            // inside the `12 * 8` parameter buffer, and `tok_out` is this stream's
                            // token slot.
                            unsafe {
                                ffi::ds_sample_top_p_f32(
                                    target_row,
                                    params_ptr,
                                    params_ptr.wrapping_add(1),
                                    params_ptr.wrapping_add(7),
                                    tok_out,
                                    1,
                                    count_i32(vocab),
                                    stage.stream.raw(),
                                )
                            },
                            "paired row-by-row speculative bonus sample",
                        )?;
                        launched_stochastic[s_idx] = Some((step_j, true));
                    }
                    any_launched = true;
                }
                if any_launched {
                    stage.stream.sync()?;
                }

                // Pass 2: commit emitted tokens and prune any rejected/completed stream.
                for (local_i, row) in batch_rows.iter().enumerate() {
                    if pruned[row.slot] {
                        continue;
                    }
                    let s_idx = usize::from(count_i32(row.slot) == stream_slots[1]);
                    let step_j = idx_usize(row.position) - base_pos[s_idx];
                    if let Some((j, is_bonus)) = launched_stochastic[s_idx] {
                        let tok = draft.d_reject_tokens.as_slice()[s_idx * 6 + j];
                        runner.validate_output_tokens("paired row-by-row speculative", &[tok])?;
                        emitted_pair[s_idx].push(tok);
                        let is_eos = !stream_ignore_eos[s_idx] && tok == ds41::EOS_TOKEN_ID;
                        let accepted = !is_bonus && draft.d_reject_count.as_slice()[s_idx] == 1;
                        if accepted && !is_eos && emitted_pair[s_idx].len() < stream_max_emit[s_idx]
                        {
                            accepted_pair[s_idx] += 1;
                        } else {
                            pruned[row.slot] = true;
                        }
                    } else {
                        let pred = greedy_out[local_i];
                        emitted_pair[s_idx].push(pred);
                        let is_eos = !stream_ignore_eos[s_idx] && pred == ds41::EOS_TOKEN_ID;
                        let accepted = step_j < k_drafts
                            && pred == all_drafts[s_idx][step_j]
                            && !is_eos
                            && emitted_pair[s_idx].len() < stream_max_emit[s_idx];
                        if accepted {
                            accepted_pair[s_idx] += 1;
                        } else {
                            pruned[row.slot] = true;
                        }
                    }
                }
                Ok(())
            })?;

            let verify_us = total_u64(t1.elapsed().as_micros());
            let mut results = Vec::with_capacity(2);
            for s_idx in 0..2 {
                let emitted = std::mem::take(&mut emitted_pair[s_idx]);
                ensure!(
                    !emitted.is_empty() && emitted.len() <= stride,
                    "invalid paired speculative emitted count {}",
                    emitted.len()
                );
                let consumed = emitted.len();
                results.push((
                    emitted,
                    after_hists[s_idx][consumed - 1],
                    accepted_pair[s_idx],
                    [draft_us, verify_us, 0],
                ));
            }
            return Ok(results);
        }
        let target_preds = self.forward_real_step(
            &verify_tids,
            &verify_pos,
            &verify_slots,
            &hists,
            &vec![0.0; total_toks],
            &vec![1.0; total_toks],
            &mut 0,
        )?;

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
                        // SAFETY: `forward_real_step` validated
                        // `total_toks = nb * stride <= max_batch` and wrote that many `logits`
                        // rows. `nb * k_drafts <= 12` rows fit `draft_logits_batch` and the 12
                        // batch draft IDs, and `s_idx < nb <= 6` keeps the parameter, token and
                        // count offsets inside their pinned buffers.
                        unsafe {
                            ffi::ds_dspark_reject_sample_k_reuse_f32(
                                self.scratch.logits.as_ptr().wrapping_add(s_idx * stride * vocab),
                                dsp.draft_logits_batch.as_ptr().wrapping_add(s_idx * k_drafts * vocab),
                                dsp.d_batch_draft_ids.as_ptr().wrapping_add(s_idx * k_drafts),
                                dsp.d_reject_params.as_ptr().wrapping_add(s_idx * 8),
                                dsp.d_reject_tokens.as_mut_ptr().wrapping_add(s_idx * 6),
                                dsp.d_reject_count.as_mut_ptr().wrapping_add(s_idx),
                                count_i32(k_drafts),
                                count_i32(12 + s_idx * k_drafts),
                                count_i32(vocab),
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
                    let cnt = id_usize(dsp.d_reject_count.as_slice()[s_idx]).clamp(1, stride);
                    let mut toks = [0u32; 6];
                    toks.copy_from_slice(&dsp.d_reject_tokens.as_slice()[s_idx * 6..(s_idx + 1) * 6]);
                    (cnt, toks)
                };
                self.validate_output_tokens("dspark_batch_reject", &raw_tokens[..raw_count])?;
                for (k, &tok) in raw_tokens[..raw_count].iter().enumerate() {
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
        let verify_us = total_u64(t1.elapsed().as_micros());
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

    /// Return whether to verify two paired streams in one GGUF pipeline pass.
    ///
    /// Uses the pipeline's fixed `pair_verify` choice when it is set. Otherwise pairs when both
    /// streams have prompt-lookup drafts or `pair_draft_pays` says the draft windows pay off.
    /// Returns `false` without a GGUF pipeline.
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "called from scheduler.rs; replacing `both_lookup` with an enum would change a shared signature"
    )]
    pub(crate) fn gguf_pair_verify_enabled(
        &self,
        windows: [crate::lane::PairDraftWindow; 2],
        both_lookup: bool,
    ) -> bool {
        self.gguf_pipeline.as_ref().is_some_and(|p| {
            p.pair_verify
                .unwrap_or_else(|| both_lookup || crate::lane::pair_draft_pays(windows))
        })
    }

    pub(crate) fn dspark_uses_prompt_lookup(&self) -> bool {
        !self.has_dfly2()
            && self.gguf_pipeline.is_some()
            && self.dspark.as_ref().is_some_and(|d| d.prompt_lookup)
    }

    /// Return whether the `DSpark` draft weights are loaded.
    pub fn has_dspark(&self) -> bool {
        self.dspark.is_some()
    }

    pub(crate) fn has_dfly2(&self) -> bool {
        self.dfly2.is_some()
    }
}
