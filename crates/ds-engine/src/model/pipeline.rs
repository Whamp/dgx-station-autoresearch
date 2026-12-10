//! Coordinate GPU stages and row transfers for prefill, decode and verification.

use crate::nums::{count_i32, id_usize, idx_usize};

use super::{
    Context, CudaStream, ENGRAM_ROW_ELEMS, FlightGuard, FlightPhase, GGUF_COLD_SLAB_MIN_ROWS,
    GGUF_DECODE_ROWS, GGUF_HEAD_GPU, GGUF_MICROBATCH_ROWS, GgufActivationMode, GgufDecodeGraph,
    GgufDecodeRow, GgufForwardPass, GgufMicrobatch, GgufMicrobatchPass, GgufPipeline,
    GgufProfilePhase, GgufProfileSegments, GgufRouterAudit, GgufSampling, GgufStageBuffers, GgufStepProfile,
    GgufVisionInput, GpuExecCtx, MAX_RUNNER_TOKENS, Ordering, PeerTransfer, PrefillChunk,
    PrefillKvViews, PrefillWindowCapture, RefMut, Result, RigCluster, RigModelRunner,
    ScratchBuffers, VecDeque,
    WINDOW_RING_CAP, check_cuda, ds41, ensure, ffi, gguf_bool_env, next_uniform_f32,
    prefill_chunk_for_stage, thread, uva_store_release,
};

/// Which half of a microbatch stage handoff `transfer_gguf_microbatch` enqueues.
#[derive(Clone, Copy)]
enum MicrobatchHandoff {
    /// Copy the previous stage's outputs over peer access into this GPU's receive buffers.
    Prefetch,
    /// Copy the received buffers into this GPU's stage inputs.
    Consume,
}

impl RigModelRunner {
    pub(super) fn cache_gpu<'a>(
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

    pub(super) fn finish_prefix_transfers(&self) -> Result<()> {
        if let Some(pipeline) = &self.gguf_pipeline {
            for (gpu, stage) in pipeline.gpus.iter().enumerate() {
                self.device.set_device(gpu)?;
                stage.stream.sync()?;
            }
            self.device.set_device(0)?;
        }
        self.stream.sync()
    }

    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "shared helper called from layer, prefix-cache and speculation code with a \
                  plain pipeline flag"
    )]
    pub(super) fn local_window_layer(is_pipeline: bool, lid: usize) -> usize {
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
        pass: &GgufForwardPass,
        profile: Option<&GgufStepProfile>,
    ) -> Result<()> {
        let decode = matches!(pass, GgufForwardPass::Decode);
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
            self.launch_gguf_stage(gpu, rows, images, profile, None, graph, pass)?;
            GgufStepProfile::finish(profile, total_start, GgufProfilePhase::Total, &stage.stream)?;
            stage.ev_handoff.record(&stage.stream)?;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "private stage launcher shared by whole-batch and microbatch paths; each \
                  argument is a distinct launch input"
    )]
    fn launch_gguf_stage(
        &self,
        gpu: usize,
        rows: usize,
        images: Option<GgufVisionInput<'_>>,
        profile: Option<&GgufStepProfile>,
        microbatch: Option<&GgufStageBuffers>,
        graph: Option<RefMut<'_, GgufDecodeGraph>>,
        pass: &GgufForwardPass,
    ) -> Result<()> {
        let prefill = !matches!(pass, GgufForwardPass::Decode);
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
            let mirror_kv =
                prefill && input.is_none() && rows >= 32 && rows <= stage.scratch.d_token_ids.len();
            let mut kv_views = PrefillKvViews::default();
            for lid in first..end {
                let bank = slabs
                    .map(|slabs| slabs.enqueue_next(lid, first, end, work.layers))
                    .transpose()?;
                let prefill_chunk = mirror_kv.then_some(PrefillChunk {
                    offset: 0,
                    kv_views: &mut kv_views,
                });
                work.record_layer_pre_moe_with_images(
                    lid,
                    rows,
                    true,
                    stream,
                    images,
                    profile,
                    input,
                    prefill_chunk,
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
                self.transfer_gguf_microbatch(pipeline, gpu, rows, MicrobatchHandoff::Consume)?;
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
        handoff: MicrobatchHandoff,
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
            match handoff {
                MicrobatchHandoff::Consume => {
                    // SAFETY: Both buffers live on this GPU and hold at least `bytes` bytes for
                    // `rows` rows. The receive buffer was filled by the peer copy queued earlier
                    // on this stream, and the next graph is ordered after this copy.
                    let status = unsafe {
                        ffi::ds_cuda_memcpy_d2d(
                            local.cast_mut(),
                            receive,
                            bytes,
                            stage.stream.raw(),
                        )
                    };
                    check_cuda(status, "GGUF microbatch receive")?;
                }
                MicrobatchHandoff::Prefetch => {
                    // SAFETY: Stage output on GPU `gpu - 1` is complete before a peer transfer,
                    // and both buffers hold at least `bytes` bytes. The next graph on this
                    // stream is ordered after the peer and local copies.
                    unsafe {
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
        self.run_gguf_microbatches(rows, &GgufMicrobatchPass::Decode, |_, rows, output, _| {
            Ok(complete(rows, output))
        })
    }

    /// All proposed inputs are known. Each stage consumes them in causal order while
    /// earlier stages advance subsequent tokens. The head emits one logit row at a time.
    pub(super) fn verify_gguf_microbatches(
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
        self.run_gguf_microbatches(rows, &GgufMicrobatchPass::Verify, |runner, _, output, _| {
            let index = predictions.len();
            let prediction = output[0];
            predictions.push(prediction);
            on_prediction(runner, index, prediction)
        })?;
        Ok(predictions)
    }

    /// Verify two independent streams in paired M=2 microbatches (`[s0_j, s1_j]`).
    /// When one stream finishes or rejects (`pruned[slot] = true`), remaining queued
    /// microbatches shrink from M=2 to M=1; once both finish, the pipeline stops early.
    pub(super) fn verify_gguf_pair_microbatches(
        &mut self,
        rows: Vec<GgufDecodeRow>,
        mut on_batch: impl FnMut(&Self, &[GgufDecodeRow], &[u32], &mut [bool]) -> Result<()>,
    ) -> Result<()> {
        ensure!(
            rows.len() >= 4 && rows.len().is_multiple_of(2),
            "paired GGUF verification requires an even number of interleaved rows"
        );
        self.run_gguf_microbatches(
            rows,
            &GgufMicrobatchPass::VerifyPair,
            |runner, batch_rows, output, pruned| {
                on_batch(runner, batch_rows, output, pruned)?;
                Ok(true)
            },
        )
    }

    fn flush_gguf_dspark_seeds(
        &mut self,
        seed_base: usize,
        seed_meta: &mut Vec<(i32, i32)>,
    ) -> Result<()> {
        if seed_meta.is_empty() {
            return Ok(());
        }
        {
            let pos_slice = self.scratch.d_pos_ids.as_mut_slice();
            let slot_slice = self.scratch.d_seq_slots.as_mut_slice();
            for (i, &(pos, slot)) in seed_meta.iter().enumerate() {
                pos_slice[seed_base + i] = pos;
                slot_slice[seed_base + i] = slot;
            }
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        let n_tokens = seed_meta.len();
        seed_meta.clear();
        self.device.set_device(GGUF_HEAD_GPU)?;
        let pipeline = self
            .gguf_pipeline
            .as_ref()
            .context("native GGUF pipeline missing")?;
        let stage = &pipeline.gpus[GGUF_HEAD_GPU];
        self.record_dspark_seed_rows(
            seed_base,
            n_tokens,
            self.scratch.d_pos_ids.as_ptr(),
            self.scratch.d_seq_slots.as_ptr(),
            Some(&stage.dequant_bf16_scratch),
            &stage.stream,
        )?;
        stage.stream.sync()?;
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "the microbatch wave loop keeps launch, sampling, seeding and handoff order in \
                  one visible sequence"
    )]
    fn run_gguf_microbatches(
        &mut self,
        rows: Vec<GgufDecodeRow>,
        pass: &GgufMicrobatchPass,
        mut complete: impl FnMut(&Self, &mut [GgufDecodeRow], &[u32], &mut [bool]) -> Result<bool>,
    ) -> Result<()> {
        self.flush_async_prefill()?;
        let count = rows.len();
        let verify = matches!(
            pass,
            GgufMicrobatchPass::Verify | GgufMicrobatchPass::VerifyPair
        );
        let pair_verify = matches!(pass, GgufMicrobatchPass::VerifyPair);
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
                id_usize(row.token) < ds41::VOCAB_SIZE
                    && (0..count_i32(self.scratch.max_seq_len)).contains(&row.position),
                "GGUF decode microbatch token or position is out of bounds"
            );
            last_position[row.slot] = Some(row.position);
        }
        self.pin_kv_rows(rows.iter().map(|row| (row.slot, idx_usize(row.position))))?;
        let feature_width = ds41::NUM_MTP_LAYERS * ds41::HIDDEN_SIZE;
        let seed_base = if verify && !pair_verify {
            1
        } else {
            GGUF_MICROBATCH_ROWS
        };
        let decode_seed_cap = self.dspark.as_ref().map_or(0, |draft| {
            (draft.main_hidden.len() / feature_width)
                .min(self.scratch.d_pos_ids.len())
                .min(self.scratch.d_seq_slots.len())
                .saturating_sub(seed_base)
                .min(WINDOW_RING_CAP)
        });
        let defer_dspark_seed = self.dspark.is_some()
            && (verify || decode_seed_cap >= GGUF_MICROBATCH_ROWS);
        if verify && let Some(draft) = self.dspark.as_ref() {
            ensure!(
                (seed_base + count) * feature_width <= draft.main_hidden.len()
                    && seed_base + count <= self.scratch.d_pos_ids.len()
                    && seed_base + count <= self.scratch.d_seq_slots.len(),
                "insufficient DSpark verification seed scratch"
            );
        }
        let num_gpus = self
            .gguf_pipeline
            .as_ref()
            .context("native GGUF pipeline missing")?
            .gpus
            .len();
        let _flight = (!verify)
            .then(|| FlightGuard::enter(self.metrics.as_ref(), FlightPhase::DecodeBatched, count));
        let num_groups = match pass {
            GgufMicrobatchPass::Verify => count,
            GgufMicrobatchPass::VerifyPair => count / 2,
            GgufMicrobatchPass::Decode => count.min(num_gpus),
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
        let mut pruned = vec![false; self.scratch.max_batch];
        let mut seed_meta: Vec<(i32, i32)> =
            Vec::with_capacity(if verify { count } else { decode_seed_cap });
        let result = (|| -> Result<()> {
            let mut draining = false;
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
                    let pipeline = self
                        .gguf_pipeline
                        .as_ref()
                        .context("native GGUF pipeline missing")?;
                    pipeline
                        .engram
                        .submit(epoch, &tokens[..rows], &histories[..rows], None)?;
                    gather_pending = true;
                }
                let launch = (|| -> Result<()> {
                    let pipeline = self
                        .gguf_pipeline
                        .as_ref()
                        .context("native GGUF pipeline missing")?;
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
                            &GgufForwardPass::Decode,
                        )?;
                    }
                    Ok(())
                })();
                if gather_pending {
                    let pipeline = self
                        .gguf_pipeline
                        .as_ref()
                        .context("native GGUF pipeline missing")?;
                    pipeline.engram.finish()?;
                }
                launch?;

                if let Some(mut batch) = stages[last_gpu].take() {
                    self.device.set_device(last_gpu)?;
                    let rows = batch.rows.len();
                    let pipeline = self
                        .gguf_pipeline
                        .as_ref()
                        .context("native GGUF pipeline missing")?;
                    let stage = &pipeline.gpus[last_gpu];
                    if defer_dspark_seed && let Some(draft) = self.dspark.as_ref() {
                        let features = draft.main_hidden.as_ptr();
                        for (local_i, row) in batch.rows.iter().enumerate() {
                            if pruned[row.slot] {
                                continue;
                            }
                            let dst_row = seed_base + seed_meta.len();
                            // SAFETY: `seed_base..seed_base + cap` is disjoint from the
                            // active stage rows `0..rows` (`rows <= seed_base`) and flushed
                            // before `seed_meta` reaches `decode_seed_cap`.
                            unsafe {
                                check_cuda(
                                    ffi::ds_cuda_memcpy_d2d(
                                        features
                                            .wrapping_add(dst_row * feature_width)
                                            .cast_mut()
                                            .cast(),
                                        features
                                            .wrapping_add(local_i * feature_width)
                                            .cast(),
                                        feature_width * size_of::<u16>(),
                                        stage.stream.raw(),
                                    ),
                                    "save DSpark deferred seed features",
                                )?;
                            }
                            seed_meta.push((row.position, i32::try_from(row.slot)?));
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
                    let use_head_shards = !stages[..last_gpu].iter().any(Option::is_some);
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
                        use_head_shards,
                    )?;
                    for (row, rng) in batch.rows.iter_mut().zip(rng_states) {
                        row.rng_state = rng;
                    }
                    let keep_running = complete(self, &mut batch.rows, &output, &mut pruned)?;
                    if pair_verify {
                        for mb in &mut ready {
                            mb.rows.retain(|r| !pruned[r.slot]);
                        }
                        ready.retain(|mb| !mb.rows.is_empty());
                        let any_live = !ready.is_empty()
                            || stages[..last_gpu]
                                .iter()
                                .flatten()
                                .any(|mb| mb.rows.iter().any(|r| !pruned[r.slot]));
                        if !keep_running || !any_live {
                            draining = true;
                            ready.clear();
                        }
                    } else {
                        draining |= !keep_running;
                        if draining {
                            ready.clear();
                        } else if !verify {
                            ready.push_back(batch);
                        }
                    }
                }
                // Graphs fork into auxiliary streams and join before completion.
                {
                    let pipeline = self
                        .gguf_pipeline
                        .as_ref()
                        .context("native GGUF pipeline missing")?;
                    for (gpu, batch) in stages.iter().enumerate() {
                        if batch.is_some() {
                            self.device.set_device(gpu)?;
                            pipeline.gpus[gpu].stream.sync()?;
                        }
                    }
                    for (gpu, rows) in wave_rows.into_iter().enumerate() {
                        self.update_live_experts(gpu, &pipeline.gpus[gpu], rows)?;
                    }
                }
                if !verify
                    && defer_dspark_seed
                    && seed_meta.len() + GGUF_MICROBATCH_ROWS > decode_seed_cap
                {
                    self.flush_gguf_dspark_seeds(seed_base, &mut seed_meta)?;
                }
                // After a mismatch, already-launched stages have now joined. No later
                // proposal can commit, and the next pass overwrites its speculative KV.
                if verify && draining {
                    break;
                }
                {
                    let pipeline = self
                        .gguf_pipeline
                        .as_ref()
                        .context("native GGUF pipeline missing")?;
                    for gpu in 1..stages.len() {
                        if let Some(batch) = &stages[gpu - 1] {
                            self.device.set_device(gpu)?;
                            self.transfer_gguf_microbatch(
                                pipeline,
                                gpu,
                                batch.rows.len(),
                                MicrobatchHandoff::Prefetch,
                            )?;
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
                }
                stages.rotate_right(1);
            }
            Ok(())
        })();
        if result.is_err()
            && let Some(pipeline) = self.gguf_pipeline.as_ref()
        {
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
        if let Err(err) = result {
            self.device.set_device(0)?;
            return Err(err);
        }
        let seed_res = self.flush_gguf_dspark_seeds(seed_base, &mut seed_meta);
        self.device.set_device(0)?;
        seed_res?;
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "shared row-forward entry point called from decode, prefill, speculation and \
                  tests; one argument per request field"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "input staging, pass dispatch, sampling and error draining share one ordered \
                  sequence"
    )]
    #[expect(
        clippy::needless_pass_by_value,
        reason = "the prefill variant's capture is moved out on the pipelined path; callers in \
                  other modules pass the pass by value"
    )]
    pub(super) fn forward_gguf_rows(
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
            token_ids.iter().all(|&id| id_usize(id) < ds41::VOCAB_SIZE),
            "native GGUF input contains an invalid embedding ID"
        );
        ensure!(
            seq_slots
                .iter()
                .all(|&slot| (0..count_i32(self.scratch.max_batch)).contains(&slot))
                && pos_ids
                    .iter()
                    .all(|&pos| (0..count_i32(self.scratch.max_seq_len)).contains(&pos)),
            "native GGUF input exceeds the reserved KV slots or context"
        );
        self.pin_kv_rows(
            seq_slots
                .iter()
                .zip(pos_ids)
                .map(|(&slot, &position)| (idx_usize(slot), idx_usize(position))),
        )?;
        let pipeline = self
            .gguf_pipeline
            .as_mut()
            .context("native GGUF pipeline missing")?;
        let pipelined_prefill = !decode && rows > pipeline.prefill.segment_rows(rows);
        let mirror_prefill_kv = !decode
            && rows >= 32
            && pipeline
                .gpus
                .iter()
                .all(|stage| rows <= stage.scratch.d_token_ids.len());
        if pipelined_prefill || mirror_prefill_kv {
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
            Some(GgufStepProfile::new(rows, GgufProfileSegments::First)?)
        } else if !decode
            && profile_rows == pipeline.prefill.segment_rows(rows)
            && segments.as_ref().is_none_or(|segments| {
                segments.len() <= pipeline.prefill.chunks || pipeline.prefill.wave_chunks == 1
            })
            // `all` skips warmup passes so a run profiles only real prompts.
            && let Some(segments) = pipeline
                .profile_prefill
                .claim()
                .filter(|&segments| segments == GgufProfileSegments::First || !self.in_warmup)
        {
            Some(GgufStepProfile::new(profile_rows, segments)?)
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
            self.run_gguf_pipeline(pipeline, rows, images, &pass, profile.as_ref())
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
                Self::sample_gguf_rows(pipeline, &self.scratch, sample, sample_profile, true, true)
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
    ///
    /// # Errors
    /// Returns an error when the runner has no GGUF pipeline, teacher forcing fails, or the
    /// audit trace is missing afterwards.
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
    ///
    /// # Errors
    /// Returns an error for an invalid token range or decode width, without the GGUF rig or
    /// Engram hasher, with a drafter loaded, or when a forward pass, logit copy or `visit` fails.
    #[expect(
        clippy::too_many_lines,
        reason = "the prefill, verify and decode scoring loops share the same cursor and logit \
                  buffer"
    )]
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
        // Rows before the first scored segment need no logits. The pipelined
        // prefill overlaps their segments across the GPUs, which is several
        // times faster than one segment at a time on long prompts.
        let unscored_rows = first_scored.min(prefill_len) / prefill_width * prefill_width;
        let unscored_chunk = (pipeline.prefill.batch_rows() / prefill_width).max(1) * prefill_width;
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
        while first < unscored_rows {
            let end = (first + unscored_chunk).min(unscored_rows);
            let positions: Vec<_> = (first..end).map(count_i32).collect();
            self.forward_gguf_rows(
                &tokens[first..end],
                &positions,
                &vec![0; positions.len()],
                &histories[first..end],
                None,
                None,
                GgufForwardPass::Prefill {
                    seed_draft: false,
                    capture: None,
                },
            )?;
            first = end;
        }
        while first < tokens.len() {
            let prefill = first < prefill_len;
            let end = if prefill {
                (first + prefill_width).min(prefill_len)
            } else {
                (first + decode_width).min(tokens.len())
            };
            let positions: Vec<_> = (first..end).map(count_i32).collect();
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
                    let hidden = stage
                        .scratch
                        .h_norm
                        .as_ptr()
                        .wrapping_add((pos - first) * ds41::HIDDEN_SIZE);
                    // SAFETY: The forward pass completed these contiguous hidden rows.
                    unsafe {
                        pipeline.project_logits(
                            hidden,
                            stage.scratch.logits.as_ptr().cast_mut(),
                            rows,
                            true,
                            &stage.stream,
                        )
                    }?;
                    let output = &mut logits[..rows * ds41::VOCAB_SIZE];
                    stage
                        .scratch
                        .logits
                        .copy_prefix_to_host(output, &stage.stream)?;
                    for (offset, row) in output.as_chunks::<{ ds41::VOCAB_SIZE }>().0.iter().enumerate() {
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

    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "shared with the prefix-cache sampler; both flags are independent launch choices"
    )]
    #[expect(
        clippy::needless_pass_by_value,
        reason = "`sample` carries the `&mut` RNG states it advances; a shared reference could \
                  not update them"
    )]
    pub(super) fn sample_gguf_rows(
        pipeline: &GgufPipeline,
        shared: &ScratchBuffers,
        sample: GgufSampling<'_>,
        profile: Option<&GgufStepProfile>,
        project_head: bool,
        use_head_shards: bool,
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
            let temps = shared.d_sample_temps.as_ptr().cast_mut();
            let top_ps = shared.d_sample_top_ps.as_ptr().cast_mut();
            let rng_u = shared.d_sample_rng_u.as_ptr().cast_mut();
            // The final stage has not started sampling, and the preceding call synchronized
            // before returning these mapped slots. The shared scratch holds
            // `prefill.batch_rows() >= stage_rows >= 256` host rows, and the shape check above
            // bounds `rows` by `stage_rows.max(GGUF_DECODE_ROWS)`, so slot `i < rows` is in
            // bounds of each buffer.
            for i in 0..rows {
                // SAFETY: In bounds and unread by the GPU, as explained above.
                unsafe { temps.wrapping_add(i).write(sample.temperatures[i]) };
                // SAFETY: In bounds and unread by the GPU, as explained above.
                unsafe { top_ps.wrapping_add(i).write(sample.top_ps[i]) };
                let uniform = next_uniform_f32(&mut sample.rng_states[i]);
                // SAFETY: In bounds and unread by the GPU, as explained above.
                unsafe { rng_u.wrapping_add(i).write(uniform) };
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        }
        let started = GgufStepProfile::start(profile, &stage.stream)?;
        let enqueue = |stream: &CudaStream| -> Result<()> {
            if project_head {
                let first_hidden = stage
                    .scratch
                    .h_norm
                    .as_ptr()
                    .wrapping_add(sample.first_row * ds41::HIDDEN_SIZE);
                // SAFETY: The final layer produces one normalized row for every input, so rows
                // `first_row..first_row + rows` of `h_norm` are initialized, and the shape check
                // above keeps `rows` full vocabulary rows inside `logits`.
                unsafe {
                    pipeline.project_logits(
                        first_hidden,
                        logits.cast_mut(),
                        rows,
                        use_head_shards,
                        stream,
                    )?;
                }
            }
            let status = if greedy {
                // SAFETY: `logits` holds `rows` full vocabulary rows (shape check above) and
                // `out_ids` is a reserved mapped output with at least `rows` slots. The kernel
                // runs on `stream` after the logits it reads.
                unsafe {
                    ffi::ds_argmax_f32(
                        logits,
                        shared.out_ids.as_ptr().cast_mut(),
                        count_i32(rows),
                        count_i32(ds41::VOCAB_SIZE),
                        stream.raw(),
                    )
                }
            } else {
                // SAFETY: As for the greedy kernel; the three mapped parameter buffers hold the
                // `rows` values written and fenced before this launch.
                unsafe {
                    ffi::ds_sample_top_p_f32(
                        logits,
                        shared.d_sample_temps.as_ptr(),
                        shared.d_sample_top_ps.as_ptr(),
                        shared.d_sample_rng_u.as_ptr(),
                        shared.out_ids.as_ptr().cast_mut(),
                        count_i32(rows),
                        count_i32(ds41::VOCAB_SIZE),
                        stream.raw(),
                    )
                }
            };
            check_cuda(status, "gguf_sample")?;
            Ok(())
        };
        if project_head
            && greedy
            && sample.first_row == 0
            && rows <= GGUF_DECODE_ROWS
            && profile.is_none()
        {
            pipeline.greedy_head_graphs.borrow_mut()[usize::from(use_head_shards)][rows - 1]
                .enqueue(&stage.stream, enqueue)
                .context("launch native GGUF greedy head")?;
        } else {
            enqueue(&stage.stream)?;
        }
        GgufStepProfile::finish(profile, started, GgufProfilePhase::Sample, &stage.stream)?;
        stage.stream.sync()?;
        let output = &shared.out_ids.as_slice()[..rows];
        ensure!(
            output.iter().all(|&id| id_usize(id) < ds41::VOCAB_SIZE),
            "native GGUF logits produced invalid token IDs: {output:?}"
        );
        Ok(output.to_vec())
    }
}
