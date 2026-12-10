//! Populate model state from prompt chunks, including window capture and draft seeding.

use crate::nums::{count_i32, idx_usize, size_f32};

use super::{
    Context, CudaGraphExec, CudaStream, DType, EXP_STRIDE, EngramFlagGuard, EngramHasher,
    EngramTableView, EngramTables, FlightGuard, FlightPhase, FlightSubop, GgufForwardPass,
    GgufSampling, GgufVisionInput, MAX_MTP_BOUNCE_SLOTS, MAX_RUNNER_TOKENS,
    MAX_WIN_BOUNCE_SLOTS, Ordering, PREFILL_DSPARK_TAIL_M, PREFILL_STAGE_MAX_PER_BANK,
    PREFILL_WIN_RING, PREFIX_WIN_BLOCK, PendingWinBlock, PinnedHostBuf, PrefetchedEngram,
    PrefillWindowCapture, Result, RigModelRunner, WINDOW_RING_CAP, bf16, check_cuda, ds41,
    ensure, ffi, hash_prefill_tokens, prefill_chunk_needs_dspark_seed,
    prefill_completed_window_blocks, prefill_indexer_compact_plan, uva_store_release,
    validate_forward_real_step_inputs,
};

impl RigModelRunner {
    /// Record the last layer (Layer 39) for intermediate prefill chunks (`!is_final`):
    /// writes ONLY the persistent state needed by later tokens / `DSpark` (`dsp.main_hidden[2]`
    /// and `window_kv[lid]`), skipping dead Layer-39 attention, shared expert, `MoE` (including
    /// host-resident cold experts), `hc_post_ffn`, `final_norm`, `lm_head`, and `argmax`.
    /// 100% bit-identical for all subsequent tokens and final logits!
    #[expect(
        clippy::too_many_lines,
        reason = "one straight sequence of kernel launches for a single layer; splitting it would \
                  scatter the launch order"
    )]
    fn record_last_layer_kv_only(
        &self,
        lid: usize,
        b: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let d = count_i32(ds41::HIDDEN_SIZE);
        let hc = count_i32(ds41::HC_MULT);
        let s = stream.raw();
        let layer = &self.layers[lid];
        let h_a = self.scratch.h_hc.as_ptr().cast_mut();
        let pm_a = self.scratch.pre_mix.as_ptr().cast_mut();

        if lid == 0 {
            check_cuda(
                // SAFETY: `pre_mix` and `d_init_pre` hold `max_batch * HC_MULT` f32 values and `b
                // <= max_batch` (validated by `forward_real_prefill_step`), so both cover the `b *
                // HC_MULT * 4` bytes copied on `s`.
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
                    // SAFETY: Reads `b` token IDs from mapped `d_token_ids` (written before the
                    // launch or capture) and writes `b` rows of `h_hc`; both hold `max_batch` rows,
                    // and `embed` covers the vocabulary.
                    unsafe {
                        ffi::ds_embed_expand_hc_bf16(
                            self.scratch.d_token_ids.as_ptr(),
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
        }

        if let Some(ref eng) = layer.engram {
            if self.engram_hasher.is_some() && self.store.is_some() {
                check_cuda(
                    // SAFETY: `layer_hash_idx` is 0 or 1, `d_engram_ready` holds two mapped flags
                    // and `d_engram_expected` one; the host publishes them with release stores.
                    unsafe {
                        ffi::ds_wait_uva_flag_u32(
                            self.scratch.d_engram_ready.as_ptr().wrapping_add(eng.layer_hash_idx),
                            self.scratch.d_engram_expected.as_ptr(),
                            s,
                        )
                    },
                    "engram_wait_uva_flag",
                )?;
            }
            check_cuda(
                // SAFETY: Reads `b` rows of this layer's mapped Engram embeddings (sized for
                // `max_batch` rows) and writes `b` rows of `engram_kv_proj`, after the flag wait on
                // `s`.
                unsafe {
                    eng.wkv.project(
                        self.scratch.engram_emb_uva[eng.layer_hash_idx].as_ptr(),
                        self.scratch.engram_kv_proj.as_ptr().cast_mut(),
                        count_i32(b),
                        s,
                    )
                },
                "engram_wkv",
            )?;
            check_cuda(
                // SAFETY: Updates `b` rows of `h_hc` from the `engram_kv_proj` rows the previous
                // launch on `s` wrote; both hold `max_batch` rows.
                unsafe {
                    eng.apply_gate(
                        h_a,
                        self.scratch.engram_kv_proj.as_ptr(),
                        count_i32(b),
                        s,
                    )
                },
                "engram_gate",
            )?;
        }

        if let Some(ref dsp) = self.dspark
            && (37..=39).contains(&lid) {
                check_cuda(
                    // SAFETY: Reads `b` rows of `h_hc` and writes hidden slot `lid - 37` of 3 for
                    // `b` rows of `main_hidden`, which holds `max_batch` rows of three hidden
                    // states.
                    unsafe {
                        ffi::ds_extract_hc_mean_bf16(
                            h_a,
                            dsp.main_hidden.as_ptr().cast_mut(),
                            count_i32(lid - 37),
                            3,
                            count_i32(b),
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
                // SAFETY: Reads `b` rows of `h_hc` and `pre_mix` and writes `b` rows of `h_norm`;
                // each scratch buffer holds `max_batch` rows and `attn_norm` is the layer's full
                // weight.
                unsafe {
                    ffi::ds_hc_pre_rmsnorm_bf16(
                        h_a,
                        pm_a,
                        layer.attn_norm.as_ptr(),
                        self.scratch.h_norm.as_ptr().cast_mut(),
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

        let win_layer_off = lid * self.scratch.max_batch * WINDOW_RING_CAP * ds41::HEAD_DIM;
        let qr_kv_stride = count_i32(ds41::Q_LORA_RANK + ds41::HEAD_DIM);
        let rope_ptr = if layer.compress_ratio == 0 {
            self.rope_cos_sin_sw.as_ptr()
        } else {
            self.rope_cos_sin.as_ptr()
        };
        check_cuda(
            // SAFETY: Projects `b` rows of `h_norm` into `qr`; both hold `max_batch` rows. Ordered
            // on `s`.
            unsafe {
                layer.wq_a_kv.project(
                    self.scratch.h_norm.as_ptr(),
                    self.scratch.qr.as_ptr().cast_mut(),
                    count_i32(b),
                    s,
                )
            },
            "wq_a_kv_last_prefill",
        )?;
        check_cuda(
            // SAFETY: Reads the KV part of `b` `qr` rows at `qr_kv_stride` plus `b` validated
            // positions and slots, and scatters into this layer's `window_kv` ring of `max_batch`
            // slots by `WINDOW_RING_CAP` rows; `rope_ptr` covers every validated position.
            unsafe {
                ffi::ds_kv_norm_rope_scatter_strided_bf16(
                    self.scratch.qr.as_ptr().wrapping_add(ds41::Q_LORA_RANK),
                    qr_kv_stride,
                    layer.kv_norm.as_ptr(),
                    rope_ptr,
                    self.scratch.d_pos_ids.as_ptr(),
                    self.scratch.d_seq_slots.as_ptr(),
                    self.scratch.window_kv.as_ptr().cast_mut().wrapping_add(win_layer_off),
                    count_i32(WINDOW_RING_CAP),
                    count_i32(b),
                    count_i32(ds41::HEAD_DIM),
                    count_i32(ds41::QK_ROPE_HEAD_DIM),
                    ds41::RMS_NORM_EPS,
                    self.scratch.kv_format.kernel_flag(),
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

    /// Execute ONE intermediate prompt-prefill chunk (`!is_final`):
    /// - Replays `real_prefill_graphs[&b]` (skips dead Layer-39 attention/MoE, `final_norm`,
    ///   `[b, 129280]` LM head, and `argmax` while populating exact KV/compressor/indexer/DSpark-hidden state)
    /// - Overlaps CPU Engram gathers (L1 & L14) behind GPU L0..L13
    /// - Commits completed hot-swaps promptly and throttles new hot-swap scans to every 4th chunk
    ///   (`max_sw = 12, min_h = 2`) to eliminate per-chunk `PCIe` DMA thrashing & host scans
    /// - Skips `out_ids` / `logits` readback and sampling completely!
    ///
    /// # Errors
    /// Returns an error when the inputs fail validation, Engram tables cannot be read or
    /// gathered, or a CUDA launch, graph capture, hot-swap commit or stream sync fails.
    #[expect(
        clippy::too_many_lines,
        reason = "the Engram gather must interleave with the graph launch and its ready flags in \
                  one visible sequence"
    )]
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
        let flight = FlightGuard::enter(self.metrics.as_ref(), FlightPhase::PrefillSmall, b);
        flight.set_subop(FlightSubop::GpuExec);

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
        // SAFETY: `d_engram_expected` is a live, aligned one-element mapped `u32` buffer owned by
        // the scratch set; the GPU only reads it.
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
            // SAFETY: `bf16` is a `repr(transparent)` wrapper over `u16`, so the slice has the
            // same size, alignment and validity; the reborrow replaces `out_u16` for its lifetime.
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
                // SAFETY: `rp` points at `d_engram_ready`, a live aligned two-flag mapped buffer;
                // the launched graph only reads it.
                unsafe {
                    uva_store_release(rp, epoch);
                }
                guard.done0 = true;
                gather_engram(1, &tables.tables, hasher, &mut self.scratch.engram_emb_uva)?;
                // SAFETY: `rp + 1` is the second flag of the same two-flag mapped buffer.
                unsafe {
                    uva_store_release(rp.wrapping_add(1), epoch);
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
            let rp = self.scratch.d_engram_ready.as_mut_ptr();
            // SAFETY: `rp` points at `d_engram_ready`, a live aligned two-flag mapped buffer.
            unsafe {
                uva_store_release(rp, epoch);
            }
            // SAFETY: `rp + 1` is the second flag of the same two-flag mapped buffer.
            unsafe {
                uva_store_release(rp.wrapping_add(1), epoch);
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

    /// Whether the runner captures completed sliding-window blocks during prefill.
    #[inline]
    pub(crate) fn captures_prefill_windows_inline(&self) -> bool {
        self.gguf_pipeline.is_some() || self.prefill_scratch.is_some()
    }

    /// Native GGUF kernels support any prefill row count within the per-stage scratch capacity.
    pub(crate) fn supports_ragged_prefill(&self) -> bool {
        self.gguf_pipeline.is_some()
    }

    /// Largest prompt chunk, in tokens, that one prefill call accepts on this runner.
    pub fn max_prefill_chunk(&self) -> usize {
        if let Some(pipeline) = &self.gguf_pipeline {
            return pipeline.prefill.batch_rows();
        }
        self.prefill_scratch
            .as_ref()
            .map_or_else(|| self.scratch.max_batch.min(16), |p| p.max_m)
    }

    /// Allow mixed prefill/decode turns to pipeline up to 8,192 rows (8 × 1,024
    /// stage segments across all four GPUs) so cold expert transfers amortize
    /// across 4 GPUs instead of serializing 1,024 rows on one GPU at a time.
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "called by the scheduler with its own decode flag"
    )]
    pub(crate) fn scheduled_prefill_chunk(&self, has_decode: bool) -> usize {
        let rows = self.max_prefill_chunk();
        if has_decode && self.gguf_pipeline.is_some() {
            rows.min(8192)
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

    /// Whether this runner loaded the vision encoder.
    #[inline]
    pub fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    /// Encode prepared images with the vision encoder, one result per image.
    ///
    /// # Errors
    /// Returns an error when images are given but no vision encoder is loaded, or when encoding
    /// an image fails.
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

    /// Causal multi-token prompt prefill chunk (`tokens.len() <= max_prefill_chunk()`) for one `seq_slot`.
    /// Dispatches `k <= 16` to the warm CUDA-Graph path (taking the intermediate-prefill fast path
    /// when `!is_final`) and `17..=512` to the dedicated large-chunk Tensor Core MXFP4 `MoE` + `FlashMLA`
    /// path (capturing crossed 128-token `WindowBlock`s internally, skipping intermediate LM head,
    /// and seeding `DSpark` KV when needed).
    /// Returns `(last_predicted_token_if_final, final_engram_hist)`.
    ///
    /// # Errors
    /// Returns an error when the chunk is empty or larger than `max_prefill_chunk()`, the slot or
    /// positions fall outside the reserved KV, a small chunk exceeds 16 tokens without
    /// `PrefillScratch`, or a forward pass, sampling or window capture fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "public prefill API called by the scheduler and tests; one argument per request \
                  field"
    )]
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "public prefill API called by the scheduler and tests with its final-chunk flag"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "dispatches one chunk across the GGUF, large-chunk and graph paths in one place"
    )]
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
            let positions: Vec<_> = (start_pos..end).map(count_i32).collect();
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
            let slot = idx_usize(seq_slot);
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
            pos_ids[i] = count_i32(start_pos + i);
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
            self.dspark_seed_kv(seq_slot, count_i32(start_pos), k)?;
        }
        Ok((pred_tok, cur_h))
    }

    /// Dedicated large-chunk (`64 <= k <= PREFILL_MAX_M = 2048`) causal prefill path using
    /// `PrefillScratch` (512-token attention/Engram/shared strips + full-chunk 2048-token split
    /// HBM + 2-bank Copy-Engine-staged cold MXFP4 `MoE` with fused W13+SwiGLU), 2560-slot per-layer
    /// window ring staging, inline 128-token `WindowBlock` capture, L39 post-KV skip on `!is_final`,
    /// and last-token-only LM head on final chunks.
    #[expect(
        clippy::too_many_arguments,
        reason = "shares the public prefill chunk arguments and is also called by warmup"
    )]
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "shares the final-chunk flag of the public prefill API and warmup"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "one ordered per-layer launch sequence with stream and event hand-offs; splitting \
                  it would hide the ordering the SAFETY comments rely on"
    )]
    pub(super) fn forward_real_prefill_large(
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
            seq_slot >= 0 && idx_usize(seq_slot) < self.scratch.max_batch,
            "prefill seq_slot ({seq_slot}) out of bounds [0, {})",
            self.scratch.max_batch
        );
        let seq_slot_u = idx_usize(seq_slot);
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
        let flight = FlightGuard::enter(self.metrics.as_ref(), FlightPhase::PrefillLarge, k);
        flight.set_subop(FlightSubop::EngramGather);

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
        debug_assert!(
            block_ids.len() <= MAX_WIN_BOUNCE_SLOTS,
            "a prefill chunk completes at most MAX_WIN_BOUNCE_SLOTS window blocks"
        );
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
        let to_disk = !block_ids.is_empty() && self.window_blocks_to_disk();
        let wb_bank_idx = if block_ids.is_empty() {
            None
        } else if let Some(ref mut pool) = self.win_bounce {
            let b_idx = pool.next_bank;
            let disk = if to_disk { self.prefix_disk.as_mut() } else { None };
            pool.drain_bank(b_idx, &mut self.slot_win_blocks, disk)?;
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
                    pos_sl[i] = count_i32(start_pos + i);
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
                            nb.engram_emb_uva[0].as_mut_slice().as_mut_ptr().expose_provenance(),
                            nb.engram_emb_uva[1].as_mut_slice().as_mut_ptr().expose_provenance(),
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
        // The worker thread receives the bank addresses as integers and rebuilds the pointers
        // from the exposed provenance.
        let engram_dst_addrs = [
            engram_dst_ptrs[0].expose_provenance(),
            engram_dst_ptrs[1].expose_provenance(),
        ];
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
        flight.set_subop(FlightSubop::GpuExec);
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
        let d = count_i32(d_u);
        let hc = count_i32(hc_u);
        let m = count_i32(k);
        let qr_kv_stride = count_i32(ds41::Q_LORA_RANK + ds41::HEAD_DIM);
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
                            // SAFETY: The address is the current input bank's Engram buffer for
                            // table `eng_idx`, which holds `max_m >= k` rows, so `engram_elems`
                            // values fit; `bf16` is a transparent `u16` wrapper. Kernels reading
                            // these rows only after the host's `wait_engram` sees the ready flag
                            // stored below, and no other host code writes the bank meanwhile.
                            let out_bf16: &mut [bf16] = unsafe {
                                std::slice::from_raw_parts_mut(
                                    std::ptr::with_exposed_provenance_mut::<bf16>(
                                        engram_dst_addrs[eng_idx],
                                    ),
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
                            // SAFETY: The address is the alternate input bank's Engram buffer,
                            // sized for `max_m` rows, and the plan checked `nt.len() <= max_m`.
                            // The bank's last GPU reader has finished: it was not in flight, or
                            // `done_ev` was synced above. The main thread leaves the bank alone
                            // until a later chunk claims it.
                            let out_bf16: &mut [bf16] = unsafe {
                                std::slice::from_raw_parts_mut(
                                    std::ptr::with_exposed_provenance_mut::<bf16>(n_ptrs[eng_idx]),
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

            // Launch bounds for the SAFETY comments in this loop: `k <= prefill.max_m` and
            // `seq_slot_u < max_batch` were checked above, and each strip covers rows
            // `so..so + sub_m` with `sub_m <= strip_m`. Full-chunk buffers (`h_hc`, `h_hc_alt`,
            // `h_norm`, the mix buffers, `sub_out_f32`, the routing buffers, `d_active_topk_idxs`,
            // `cand_blocks` and the input bank) hold `max_m` rows. Strip buffers (`qr`, `qr_norm`,
            // `q_or_shared`, `attn_out`, `o_lora`, `ffn_gate`, `ffn_act`, `sub_out`, the
            // compressor and indexer buffers and `gate_logits`) hold `strip_m` rows and are
            // rewritten per strip. Launches go on `s` in program order unless noted, and every
            // buffer is owned by `self` for the whole call.
            for lid in 0..n_layers {
                flight.set_layer(u8::try_from(lid).ok());
                flight.set_subop(FlightSubop::GpuExec);
                let layer = &self.layers[lid];
                let is_last = lid + 1 == n_layers;
                let rope_ptr = if layer.compress_ratio == 0 {
                    self.rope_cos_sin_sw.as_ptr()
                } else {
                    self.rope_cos_sin.as_ptr()
                };

                if lid == 0 {
                    check_cuda(
                        // SAFETY: `pre_mix` and `d_init_pre` hold `max_m * HC_MULT` f32 values,
                        // which covers the `k * HC_MULT * 4` bytes copied.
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
                            // SAFETY: Reads `k` token IDs from the input bank and writes `k` rows
                            // of `h_hc`; both hold `max_m` rows.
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
                            // SAFETY: Reads Engram rows `so..so + sub_m` of the input bank (`max_m`
                            // rows, filled before `wait_engram` returned) and writes the
                            // strip-sized `q_or_shared`.
                            unsafe {
                                eng.wkv.project(
                                    in_bank.engram_emb_uva[eng.layer_hash_idx]
                                        .as_ptr()
                                        .wrapping_add(so * eng_row),
                                    prefill.q_or_shared.as_ptr().cast_mut(),
                                    count_i32(sub_m),
                                    s,
                                )
                            },
                            "prefill_engram_wkv",
                        )?;
                        check_cuda(
                            // SAFETY: Updates rows `so..so + sub_m` of `h_hc` from the
                            // `q_or_shared` strip that the previous launch on `s` wrote.
                            unsafe {
                                eng.apply_gate(
                                    h_a.wrapping_add(so * hc_u * d_u),
                                    prefill.q_or_shared.as_ptr(),
                                    count_i32(sub_m),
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
                        // SAFETY: Reads the trailing `dspark_tail_m <= 512` rows of `h_hc` and
                        // writes hidden slot `lid - 37` of 3 into `dspark_main_hidden`. That view
                        // aliases `cand_blocks`, which is sized for 512 rows of three hidden states
                        // and is not read after layer 36.
                        unsafe {
                            ffi::ds_extract_hc_mean_bf16(
                                h_a.wrapping_add(dspark_tail_off * hc_u * d_u),
                                prefill.dspark_main_hidden_ptr(),
                                count_i32(lid - 37),
                                3,
                                count_i32(dspark_tail_m),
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
                    self.scratch.window_kv.as_ptr().cast_mut().wrapping_add(win_slot_off);
                check_cuda(
                    // SAFETY: `win_slot_ptr` is this layer's `WINDOW_RING_CAP`-row ring for
                    // `seq_slot_u < max_batch` inside `window_kv`, and `prefill_win_kv` holds
                    // `PREFILL_WIN_RING` rows.
                    unsafe {
                        ffi::ds_prefill_window_kv_prepare_bf16(
                            win_slot_ptr,
                            prefill.prefill_win_kv.as_ptr().cast_mut(),
                            count_i32(start_pos),
                            count_i32(ds41::SLIDING_WINDOW),
                            count_i32(WINDOW_RING_CAP),
                            count_i32(PREFILL_WIN_RING),
                            count_i32(ds41::HEAD_DIM),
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
                            // SAFETY: Uses rows `so..so + sub_m` of `h_hc`, `pre_mix` and `h_norm`,
                            // which all hold `max_m` rows.
                            unsafe {
                                ffi::ds_hc_pre_rmsnorm_bf16(
                                    h_a.wrapping_add(so * hc_u * d_u),
                                    pm_a.wrapping_add(so * hc_u),
                                    layer.attn_norm.as_ptr(),
                                    prefill.h_norm.as_ptr().cast_mut().wrapping_add(so * d_u),
                                    count_i32(sub_m),
                                    d,
                                    hc,
                                    ds41::RMS_NORM_EPS,
                                    s,
                                )
                            },
                            "prefill_last_pre_attn_norm",
                        )?;
                        check_cuda(
                            // SAFETY: Projects rows `so..so + sub_m` of `h_norm` into the
                            // strip-sized `qr`.
                            unsafe {
                                layer.wq_a_kv.project(
                                    prefill.h_norm.as_ptr().wrapping_add(so * d_u),
                                    prefill.qr.as_ptr().cast_mut(),
                                    count_i32(sub_m),
                                    s,
                                )
                            },
                            "prefill_last_wq_a_kv",
                        )?;
                        check_cuda(
                            // SAFETY: Reads the KV part of `sub_m` `qr` rows and the strip's
                            // positions, uses the zeroed `d_zero_slots` (`strip_m` entries) as slot
                            // 0, and scatters into the `PREFILL_WIN_RING`-row ring by position.
                            unsafe {
                                ffi::ds_kv_norm_rope_scatter_strided_bf16(
                                    prefill.qr.as_ptr().wrapping_add(ds41::Q_LORA_RANK),
                                    qr_kv_stride,
                                    layer.kv_norm.as_ptr(),
                                    rope_ptr,
                                    in_bank.d_pos_ids.as_ptr().wrapping_add(so),
                                    prefill.d_zero_slots.as_ptr(),
                                    prefill.prefill_win_kv.as_ptr().cast_mut(),
                                    count_i32(PREFILL_WIN_RING),
                                    count_i32(sub_m),
                                    count_i32(ds41::HEAD_DIM),
                                    count_i32(ds41::QK_ROPE_HEAD_DIM),
                                    ds41::RMS_NORM_EPS,
                                    self.scratch.kv_format.kernel_flag(),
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
                                        // SAFETY: The source is one 128-row block of the prefill
                                        // ring, whose length is a multiple of 128 rows. The
                                        // destination is block `bounce_slot` (at most 64 blocks
                                        // finish in one chunk) of layer `lid` in the pinned bounce
                                        // bank sized `MAX_WIN_BOUNCE_SLOTS * n_layers` blocks,
                                        // drained before this chunk claimed it.
                                        unsafe {
                                            ffi::ds_cuda_memcpy_d2h(
                                                win_bounce_win_ptr.wrapping_add(dst_off).cast(),
                                                prefill
                                                    .prefill_win_kv
                                                    .as_ptr()
                                                    .wrapping_add(ring_blk_off)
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
                        // SAFETY: Copies the newest window rows of positions `start_pos..start_pos
                        // + k` from the prefill ring into this slot's `WINDOW_RING_CAP`-row ring
                        // prepared above.
                        unsafe {
                            ffi::ds_prefill_window_kv_commit_bf16(
                                prefill.prefill_win_kv.as_ptr(),
                                win_slot_ptr,
                                count_i32(start_pos),
                                m,
                                count_i32(PREFILL_WIN_RING),
                                count_i32(WINDOW_RING_CAP),
                                count_i32(ds41::HEAD_DIM),
                                s,
                            )
                        },
                        "prefill_last_win_kv_commit",
                    )?;
                    break;
                }

                // STEP B: Causal <=512-token strips for Attention + Compressor/Indexer + MLA + wo + Shared Expert!
                let (comp_ptr, max_comp, topk, comp_packed) = if let Some(src) = layer.kv_src_idx {
                    let clen = self.scratch.compress_max_lens[src];
                    let format = self.scratch.kv_format;
                    (
                        self.scratch.compress_kv[src]
                            .as_ptr()
                            .wrapping_add(seq_slot_u * clen * format.compressed_row_words()),
                        count_i32(clen),
                        count_i32(ds41::SLIDING_WINDOW + ds41::INDEX_TOPK),
                        format.packed_flag(),
                    )
                } else {
                    (std::ptr::null(), 0, count_i32(ds41::SLIDING_WINDOW), 0)
                };

                let mut aux_d2h_pending = false;
                let mut so = 0usize;
                while so < k {
                    let sub_m = (k - so).min(strip_m);
                    let sm = count_i32(sub_m);
                    let h_a_s = h_a.wrapping_add(so * hc_u * d_u);
                    let h_alt_s = h_b.wrapping_add(so * hc_u * d_u);
                    let h_norm_s = prefill.h_norm.as_ptr().cast_mut().wrapping_add(so * d_u);
                    let sub_out_s = prefill.sub_out.as_ptr().cast_mut();
                    if aux_d2h_pending {
                        self.ev_join_kv.wait_on(&self.stream)?;
                        aux_d2h_pending = false;
                    }
                    let pm_a_s = pm_a.wrapping_add(so * hc_u);
                    let pm_next_s = pm_b.wrapping_add(so * hc_u);
                    let post_s = prefill.post_mix.as_ptr().cast_mut().wrapping_add(so * hc_u);
                    let comb_s =
                        prefill.comb_mix.as_ptr().cast_mut().wrapping_add(so * hc_u * hc_u);
                    let positions_s = in_bank.d_pos_ids.as_ptr().wrapping_add(so);
                    let slot_s = in_bank.d_seq_slots.as_ptr().wrapping_add(so);
                    let topk_s = prefill
                        .d_active_topk_idxs
                        .as_ptr()
                        .cast_mut()
                        .wrapping_add(so * topk_row);
                    let cand_s = prefill
                        .cand_blocks
                        .as_ptr()
                        .cast_mut()
                        .wrapping_add(so * ds41::CANDIDATE_TOPK_BLOCKS);

                    // 1. Normalize the attention input for this strip.
                    check_cuda(
                        // SAFETY: Uses rows `so..so + sub_m` of `h_hc`, `pre_mix` and `h_norm`,
                        // which all hold `max_m` rows.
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
                        // SAFETY: Projects rows `so..so + sub_m` of `h_norm` into the strip-sized
                        // `qr`.
                        unsafe {
                            layer
                                .wq_a_kv
                                .project(h_norm_s, prefill.qr.as_ptr().cast_mut(), sm, s)
                        },
                        "prefill_wq_a_kv",
                    )?;
                    check_cuda(
                        // SAFETY: Reads the KV part of `sub_m` `qr` rows and the strip's positions,
                        // uses the zeroed `d_zero_slots` (`strip_m` entries) as slot 0, and
                        // scatters into the `PREFILL_WIN_RING`-row ring by position.
                        unsafe {
                            ffi::ds_kv_norm_rope_scatter_strided_bf16(
                                prefill.qr.as_ptr().wrapping_add(ds41::Q_LORA_RANK),
                                qr_kv_stride,
                                layer.kv_norm.as_ptr(),
                                rope_ptr,
                                positions_s,
                                prefill.d_zero_slots.as_ptr(),
                                prefill.prefill_win_kv.as_ptr().cast_mut(),
                                count_i32(PREFILL_WIN_RING),
                                sm,
                                count_i32(ds41::HEAD_DIM),
                                count_i32(ds41::QK_ROPE_HEAD_DIM),
                                ds41::RMS_NORM_EPS,
                                self.scratch.kv_format.kernel_flag(),
                                s,
                            )
                        },
                        "prefill_kv_norm_rope_scatter",
                    )?;
                    if let Some(ref idx) = layer.indexer {
                        if let Some(ref comp) = layer.compressor {
                            check_cuda(
                                // SAFETY: Projects rows `so..so + sub_m` of `h_norm` into the
                                // strip-sized `comp_kv_f32`.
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
                                    // SAFETY: Projects rows `so..so + sub_m` of `h_norm` into the
                                    // strip-sized `comp_sc_f32`.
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
                                // SAFETY: Reads the strip's compressor projections, positions and
                                // slots, updates this KV source's per-slot compressor state (null
                                // when the ratio needs no gate), and writes `sub_m` rows of the
                                // strip-sized `comp_latent`.
                                unsafe {
                                    ffi::ds_compressor_pool_norm_bf16(
                                        prefill.comp_kv_f32.as_ptr(),
                                        sc_ptr,
                                        comp.norm.as_ptr(),
                                        kv_st_ptr,
                                        sc_st_ptr,
                                        positions_s,
                                        slot_s,
                                        prefill.comp_latent.as_ptr().cast_mut(),
                                        sm,
                                        count_i32(ds41::HEAD_DIM),
                                        count_i32(comp.ratio),
                                        ds41::RMS_NORM_EPS,
                                        s,
                                    )
                                },
                                "prefill_compressor_pool_norm",
                            )?;
                            let wk = idx.wk.as_ref().expect("kv source indexer owns wk");
                            let kn = idx.k_norm.as_ref().expect("kv source indexer owns k_norm");
                            check_cuda(
                                // SAFETY: Multiplies `sub_m` `comp_latent` rows by the indexer key
                                // weight into the strip-sized `idx_k_raw_f32` (`INDEX_HEAD_DIM`
                                // columns).
                                unsafe {
                                    ffi::ds_cublaslt_bf16_gemm_f32(
                                        prefill.comp_latent.as_ptr(),
                                        wk.as_ptr(),
                                        prefill.idx_k_raw_f32.as_ptr().cast_mut(),
                                        sm,
                                        count_i32(ds41::INDEX_HEAD_DIM),
                                        count_i32(ds41::HEAD_DIM),
                                        s,
                                    )
                                },
                                "prefill_indexer_wk",
                            )?;
                            check_cuda(
                                // SAFETY: Appends keys and latents for the strip's validated
                                // positions into this KV source's index-key cache, its optional
                                // mirror and `compress_kv`, each sized for `max_batch` slots of
                                // `compress_max_lens[src]` rows.
                                unsafe {
                                    ffi::ds_indexer_append_k_and_rope_latent_mirrored_bf16(
                                        prefill.idx_k_raw_f32.as_ptr(),
                                        kn.as_ptr(),
                                        prefill.comp_latent.as_ptr(),
                                        rope_ptr,
                                        positions_s,
                                        slot_s,
                                        self.scratch.index_key_ptr(comp.kv_src_idx).cast_mut(),
                                        self.scratch.index_key_mirror_ptr(comp.kv_src_idx),
                                        self.scratch.compress_kv[comp.kv_src_idx]
                                            .as_ptr()
                                            .cast_mut(),
                                        count_i32(self.scratch.compress_max_lens[comp.kv_src_idx]),
                                        sm,
                                        count_i32(comp.ratio),
                                        count_i32(ds41::HEAD_DIM),
                                        count_i32(ds41::INDEX_HEAD_DIM),
                                        count_i32(ds41::QK_ROPE_HEAD_DIM),
                                        ds41::RMS_NORM_EPS,
                                        self.scratch.kv_format.compressed_writer_flag(),
                                        s,
                                    )
                                },
                                "prefill_indexer_append_k",
                            )?;
                        }
                        check_cuda(
                            // SAFETY: Projects rows `so..so + sub_m` of `h_norm` into the
                            // strip-sized `idx_w_f32` (`INDEX_N_HEADS` columns).
                            unsafe {
                                ffi::ds_cublaslt_bf16_gemm_f32(
                                    h_norm_s,
                                    idx.weights_proj.as_ptr(),
                                    prefill.idx_w_f32.as_ptr().cast_mut(),
                                    sm,
                                    count_i32(ds41::INDEX_N_HEADS),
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
                            // SAFETY: Normalizes the query part of `sub_m` `qr` rows into `qr_norm`
                            // and projects it into `q_or_shared`; all three buffers are
                            // strip-sized.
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
                            // SAFETY: Projects `sub_m` `qr_norm` rows into the strip-sized
                            // `idx_q_bf16`.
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
                            // SAFETY: Rotates `sub_m` `idx_q_bf16` rows in place for the strip's
                            // positions, all of which `rope_ptr` covers.
                            unsafe {
                                ffi::ds_rope_bf16(
                                    prefill.idx_q_bf16.as_ptr().cast_mut(),
                                    rope_ptr,
                                    positions_s,
                                    sm,
                                    count_i32(ds41::INDEX_N_HEADS),
                                    count_i32(ds41::INDEX_HEAD_DIM),
                                    count_i32(ds41::QK_ROPE_HEAD_DIM),
                                    0,
                                    s,
                                )
                            },
                            "prefill_indexer_rope_q",
                        )?;
                        if self.scratch.kv_format.rounds() {
                            check_cuda(
                                // SAFETY: Rounds the `sub_m` `idx_q_bf16` rows rotated above, in
                                // place and on the same stream.
                                unsafe {
                                    ffi::ds_indexer_round_queries_fp4_bf16(
                                        prefill.idx_q_bf16.as_ptr().cast_mut(),
                                        sm,
                                        count_i32(ds41::INDEX_N_HEADS),
                                        count_i32(ds41::INDEX_HEAD_DIM),
                                        s,
                                    )
                                },
                                "prefill_indexer_round_q",
                            )?;
                        }
                        let cand_mode = match lid.cmp(&ds41::CANDIDATE_SOURCE_LAYER_ID) {
                            std::cmp::Ordering::Equal => 1,
                            std::cmp::Ordering::Greater => 2,
                            std::cmp::Ordering::Less => 0,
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
                                // SAFETY: Rows `off..off + sub` lie inside the strip, so each
                                // offset pointer stays inside its strip-sized or `max_m`-row
                                // buffer. `prefill_indexer_compact_plan` sizes `sub` and both
                                // strides from the lengths of `idx_score_scratch` and
                                // `cand_block_scores`.
                                unsafe {
                                    ffi::ds_indexer_score_topk_candidates_ring_strided_bf16(
                                        prefill.idx_q_bf16.as_ptr().wrapping_add(off * idx_q_row),
                                        prefill.idx_w_f32.as_ptr().wrapping_add(off * ds41::INDEX_N_HEADS),
                                        self.scratch.index_key_ptr_for_gpu(
                                            idx.kv_src_idx,
                                            ds_config::hw::layer_gpu_index(lid),
                                        ),
                                        positions_s.wrapping_add(off),
                                        slot_s.wrapping_add(off),
                                        self.scratch.idx_score_scratch.as_ptr().cast_mut(),
                                        self.scratch.cand_block_scores.as_ptr().cast_mut(),
                                        cand_s.wrapping_add(off * ds41::CANDIDATE_TOPK_BLOCKS),
                                        topk_s.wrapping_add(off * topk_row),
                                        count_i32(sub),
                                        count_i32(ds41::SLIDING_WINDOW),
                                        count_i32(PREFILL_WIN_RING),
                                        count_i32(ds41::INDEX_TOPK),
                                        count_i32(idx.ratio),
                                        count_i32(self.scratch.compress_max_lens[idx.kv_src_idx]),
                                        count_i32(score_stride),
                                        count_i32(max_cand_blocks),
                                        count_i32(cand_block_stride),
                                        count_i32(ds41::CANDIDATE_TOPK_BLOCKS),
                                        count_i32(ds41::CANDIDATE_BLOCK_SIZE),
                                        cand_mode,
                                        count_i32(ds41::INDEX_N_HEADS),
                                        count_i32(ds41::INDEX_HEAD_DIM),
                                        self.scratch.kv_format.packed_flag(),
                                        s,
                                    )
                                },
                                "prefill_indexer_score_topk_strip",
                            )?;
                            off += sub;
                        }
                    } else {
                        check_cuda(
                            // SAFETY: Normalizes the query part of `sub_m` `qr` rows into `qr_norm`
                            // and projects it into `q_or_shared`; all three buffers are
                            // strip-sized.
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
                                // SAFETY: Writes `sub_m` window index rows into the strip's rows of
                                // `d_active_topk_idxs` (`max_m` rows) from the strip's positions.
                                unsafe {
                                    ffi::ds_build_window_topk_idxs_ring(
                                        positions_s,
                                        topk_s,
                                        sm,
                                        count_i32(ds41::SLIDING_WINDOW),
                                        count_i32(PREFILL_WIN_RING),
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
                        // SAFETY: Reads `q_or_shared`, the prefill ring, this slot's compressed KV
                        // (`max_comp` rows, or null with `max_comp == 0`), the strip's top-k rows
                        // and positions, and writes the strip-sized `attn_out`.
                        unsafe {
                            ffi::ds_sparse_mla_attn_rope_dual_bf16(
                                prefill.q_or_shared.as_ptr(),
                                prefill.prefill_win_kv.as_ptr(),
                                comp_ptr,
                                prefill.d_zero_slots.as_ptr(),
                                layer.attn_sink.as_ptr(),
                                topk_s,
                                rope_ptr,
                                positions_s,
                                prefill.attn_out.as_ptr().cast_mut(),
                                sm,
                                count_i32(ds41::NUM_ATTENTION_HEADS),
                                count_i32(ds41::HEAD_DIM),
                                count_i32(ds41::QK_ROPE_HEAD_DIM),
                                count_i32(PREFILL_WIN_RING),
                                max_comp,
                                comp_packed,
                                topk,
                                size_f32(ds41::HEAD_DIM).sqrt().recip(),
                                s,
                            )
                        },
                        "prefill_sparse_mla_attn_bf16",
                    )?;
                    check_cuda(
                        // SAFETY: Projects `sub_m` `attn_out` rows into the strip-sized `o_lora`.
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
                        // SAFETY: Projects `sub_m` `o_lora` rows into the strip-sized `sub_out`.
                        unsafe {
                            layer
                                .wo_b
                                .project(prefill.o_lora.as_ptr(), sub_out_s, sm, s)
                        },
                        "prefill_wo_b",
                    )?;
                    check_cuda(
                        // SAFETY: Uses rows `so..so + sub_m` of `h_hc`, `next_pre_mix`, `post_mix`
                        // and `comb_mix`, which all hold `max_m` rows.
                        unsafe {
                            ffi::ds_hc_mixes_sinkhorn_bf16(
                                h_a_s,
                                layer.hc_attn_fn.as_ptr(),
                                layer.hc_attn_scale.as_ptr(),
                                layer.hc_attn_base.as_ptr(),
                                pm_next_s,
                                post_s,
                                comb_s,
                                sm,
                                d,
                                hc,
                                count_i32(ds41::HC_SINKHORN_ITERS),
                                ds41::RMS_NORM_EPS,
                                ds41::HC_EPS,
                                s,
                            )
                        },
                        "prefill_hc_attn_mixes",
                    )?;

                    // 5. Fuse the attention residual update with the FFN norm.
                    check_cuda(
                        // SAFETY: Uses the `sub_out` strip and rows `so..so + sub_m` of `h_hc`,
                        // `post_mix`, `comb_mix`, `h_hc_alt`, `next_pre_mix` and `h_norm`, which
                        // all hold `max_m` rows.
                        unsafe {
                            ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                                sub_out_s,
                                std::ptr::null_mut(),
                                h_a_s,
                                post_s,
                                comb_s,
                                h_alt_s,
                                pm_next_s,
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
                        // SAFETY: Projects rows `so..so + sub_m` of `h_norm` into the strip-sized
                        // `ffn_gate` (two intermediate widths per row).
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
                        // SAFETY: Reads `sub_m` `ffn_gate` rows and writes `sub_m` `ffn_act` rows;
                        // both are strip-sized.
                        unsafe {
                            ffi::ds_swiglu_stacked_bf16(
                                prefill.ffn_gate.as_ptr(),
                                prefill.ffn_act.as_ptr().cast_mut(),
                                sm,
                                count_i32(ds41::MOE_INTERMEDIATE_SIZE),
                                ds41::SWIGLU_LIMIT,
                                s,
                            )
                        },
                        "prefill_shared_swiglu",
                    )?;
                    check_cuda(
                        // SAFETY: Projects `sub_m` `ffn_act` rows into the strip-sized `sub_out`.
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
                        // SAFETY: Converts the `sub_m * HIDDEN_SIZE` values of the `sub_out` strip
                        // into rows `so..so + sub_m` of `sub_out_f32` (`max_m` rows).
                        unsafe {
                            ffi::ds_bf16_to_f32(
                                sub_out_s,
                                prefill.sub_out_f32.as_ptr().cast_mut().wrapping_add(so * d_u),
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
                                    // SAFETY: The source is one 128-row block of the prefill ring,
                                    // whose length is a multiple of 128 rows, and `aux` waited on
                                    // `ev_fork_attn`, so the block is written. The destination is
                                    // block `bounce_slot` (at most 64 per chunk) of layer `lid` in
                                    // the drained pinned bounce bank. `s` waits on `ev_join_kv`
                                    // before it reuses the ring.
                                    unsafe {
                                        ffi::ds_cuda_memcpy_d2h(
                                            win_bounce_win_ptr.wrapping_add(dst_off).cast(),
                                            prefill
                                                .prefill_win_kv
                                                .as_ptr()
                                                .wrapping_add(ring_blk_off)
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
                        // SAFETY: Uses rows `so..so + sub_m` of `h_hc_alt`, `pre_mix`, `post_mix`
                        // and `comb_mix`, which all hold `max_m` rows.
                        unsafe {
                            ffi::ds_hc_mixes_sinkhorn_bf16(
                                h_alt_s,
                                layer.hc_ffn_fn.as_ptr(),
                                layer.hc_ffn_scale.as_ptr(),
                                layer.hc_ffn_base.as_ptr(),
                                pm_a_s,
                                post_s,
                                comb_s,
                                sm,
                                d,
                                hc,
                                count_i32(ds41::HC_SINKHORN_ITERS),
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
                    // SAFETY: Runs on `aux` after `ev_fork_attn`, so every strip has written the
                    // prefill ring. It copies the window rows of positions `start_pos..start_pos +
                    // k` into this slot's ring; `s` waits on `ev_join_kv` before it reuses the
                    // ring.
                    unsafe {
                        ffi::ds_prefill_window_kv_commit_bf16(
                            prefill.prefill_win_kv.as_ptr(),
                            win_slot_ptr,
                            count_i32(start_pos),
                            m,
                            count_i32(PREFILL_WIN_RING),
                            count_i32(WINDOW_RING_CAP),
                            count_i32(ds41::HEAD_DIM),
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
                        // SAFETY: Projects rows `g_so..g_so + sub_m` of `h_norm` (`max_m` rows) by
                        // the full router weight into the strip-sized `gate_logits`.
                        unsafe {
                            ffi::ds_cublaslt_bf16_gemm_f32(
                                prefill.h_norm.as_ptr().wrapping_add(g_so * d_u),
                                layer.gate_weight.as_ptr(),
                                prefill.gate_logits.as_ptr().cast_mut(),
                                count_i32(sub_m),
                                count_i32(ds41::N_ROUTED_EXPERTS),
                                d,
                                s,
                            )
                        },
                        "prefill_moe_gate_proj",
                    )?;
                    check_cuda(
                        // SAFETY: Reads the strip-sized `gate_logits` and writes rows `g_so..g_so +
                        // sub_m` of `moe_weights` and `moe_indices` (`max_m` rows each).
                        unsafe {
                            ffi::ds_moe_gate_topk(
                                prefill.gate_logits.as_ptr(),
                                layer.gate_bias.as_ptr(),
                                prefill
                                    .moe_weights
                                    .as_ptr()
                                    .cast_mut()
                                    .wrapping_add(g_so * ds41::NUM_EXPERTS_PER_TOK),
                                prefill
                                    .moe_indices
                                    .as_ptr()
                                    .cast_mut()
                                    .wrapping_add(g_so * ds41::NUM_EXPERTS_PER_TOK),
                                count_i32(sub_m),
                                count_i32(ds41::N_ROUTED_EXPERTS),
                                count_i32(ds41::NUM_EXPERTS_PER_TOK),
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
                    // SAFETY: Reads `k` rows of `h_norm` and routing, uses the `h_hc` regions
                    // behind `moe_a_f16_ptr` and `moe_act_f16_ptr` (sizes checked in
                    // `PrefillScratch::alloc`; `h_hc` is dead during routed experts), accumulates
                    // into `sub_out_f32`, and writes mapped `d_cold_meta_uva` (`1 + 3 * 384`
                    // entries). The layer's expert table and HBM mask outlive the launch.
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
                            count_i32(ds41::NUM_EXPERTS_PER_TOK),
                            count_i32(layer.n_routed_experts),
                            d,
                            count_i32(ds41::MOE_INTERMEDIATE_SIZE),
                            ds41::SWIGLU_LIMIT,
                            s,
                        )
                    },
                    "prefill_moe_prepare_and_hbm",
                )?;
                // Flush pushbuffer immediately so GPU executes HBM MoE while CPU wakes on ev_routes_ready!
                let _ = self.stream.is_idle();
                flight.set_subop(FlightSubop::RoutesSync);
                prefill.ev_routes_ready.sync()?;

                // Stage 2: Overlap Copy-Engine H2D DMA of active cold pinned DDR4 experts into the
                // multi-bank HBM ring (`2..=12` banks x `4` experts) behind HBM MoE & prior cold batches!
                flight.set_subop(FlightSubop::ColdStage);
                let cold_meta = prefill.d_cold_meta_uva.as_slice();
                let n_uva = idx_usize(cold_meta[0]).min(ds41::N_ROUTED_EXPERTS);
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
                                    && idx_usize(e_cold) < layer.uva_backing_slot.len()
                                    && layer.uva_backing_slot[idx_usize(e_cold)] >= 0
                                {
                                    uva_slots[j] = layer.uva_backing_slot[idx_usize(e_cold)];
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
                                let bank_base =
                                    stage_slab.as_ptr().wrapping_add(bank * per_bank * EXP_STRIDE);
                                for (j, &uva_slot) in uva_slots[..b_len].iter().enumerate() {
                                    let dst_p = bank_base.cast_mut().wrapping_add(j * EXP_STRIDE);
                                    let src_p = uva_slab
                                        .as_ptr()
                                        .wrapping_add(idx_usize(i32::from(uva_slot)) * EXP_STRIDE);
                                    check_cuda(
                                        // SAFETY: `dst_p` is slot `j < per_bank` of bank `bank <
                                        // num_banks` in the staging slab of `num_banks *
                                        // cold_stage_per_bank` slots, and `src_p` is a backed slot
                                        // of the pinned UVA slab. `swap_stream` waited on this
                                        // bank's last `ev_stage_comp_done`, so no kernel still
                                        // reads the bank.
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
                                    // SAFETY: Runs on `s` after `ev_stage_dma_done[bank]`, so the
                                    // staged experts are complete. The wrapper copies the at most
                                    // 16 IDs in `se` on the host during the launch. The other
                                    // buffers are as for the HBM launch above.
                                    unsafe {
                                        ffi::ds_moe_prefill_mxfp4_cold_range(
                                            prefill.moe_a_f16_ptr(),
                                            layer.expert_ptr_table.as_ptr(),
                                            bank_base,
                                            se.as_ptr(),
                                            count_i32(b_len),
                                            prefill.moe_weights.as_ptr(),
                                            prefill.moe_act_f16_ptr(),
                                            prefill.sub_out_f32.as_ptr().cast_mut(),
                                            prefill.moe_group_ws.as_ptr(),
                                            t_start,
                                            t_end,
                                            m,
                                            count_i32(ds41::NUM_EXPERTS_PER_TOK),
                                            d,
                                            count_i32(ds41::MOE_INTERMEDIATE_SIZE),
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
                                    // SAFETY: With a null stage bank the kernel reads cold experts
                                    // through the layer's pointer table. The tile range comes from
                                    // metadata the HBM launch wrote, read after `ev_routes_ready`.
                                    // The other buffers are as for the HBM launch above.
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
                                            count_i32(ds41::NUM_EXPERTS_PER_TOK),
                                            d,
                                            count_i32(ds41::MOE_INTERMEDIATE_SIZE),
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
                            // SAFETY: With a null stage bank the kernel reads cold experts through
                            // the layer's pointer table. The tile range comes from metadata the HBM
                            // launch wrote, read after `ev_routes_ready`. The other buffers are as
                            // for the HBM launch above.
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
                                    count_i32(ds41::NUM_EXPERTS_PER_TOK),
                                    d,
                                    count_i32(ds41::MOE_INTERMEDIATE_SIZE),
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
                            // SAFETY: `last = k - 1 < max_m`, so each offset pointer names one row
                            // inside its `max_m`-row buffer; the kernel processes that single row
                            // and writes row 0 of `h_norm`.
                            unsafe {
                                ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                                    std::ptr::null(),
                                    prefill.sub_out_f32.as_ptr().cast_mut().wrapping_add(last * d_u),
                                    h_b.wrapping_add(last * hc_u * d_u),
                                    prefill.post_mix.as_ptr().wrapping_add(last * hc_u),
                                    prefill.comb_mix.as_ptr().wrapping_add(last * hc_u * hc_u),
                                    h_a.wrapping_add(last * hc_u * d_u),
                                    pm_a.wrapping_add(last * hc_u),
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
                        // SAFETY: Uses `k` rows of `sub_out_f32`, `h_hc_alt`, `post_mix`,
                        // `comb_mix` and `h_hc`, which all hold `max_m` rows; `s` already waited on
                        // `ev_join_kv`.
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
                // SAFETY: Projects the single final-norm row of `h_norm` by the full LM head into
                // `scratch.logits`, which holds at least one vocabulary row.
                unsafe {
                    ffi::ds_cublaslt_bf16_gemm_f32(
                        prefill.h_norm.as_ptr(),
                        head.as_ptr(),
                        self.scratch.logits.as_ptr().cast_mut(),
                        1,
                        count_i32(ds41::VOCAB_SIZE),
                        d,
                        s,
                    )
                },
                "prefill_lm_head_last_tok",
            )?;
            check_cuda(
                // SAFETY: Reads one vocabulary row of `scratch.logits` and writes one mapped
                // `out_ids` entry, after the head GEMM on `s`.
                unsafe {
                    ffi::ds_argmax_f32(
                        self.scratch.logits.as_ptr(),
                        self.scratch.out_ids.as_ptr().cast_mut(),
                        1,
                        count_i32(ds41::VOCAB_SIZE),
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
                    // SAFETY: Reads rows `so..so + sub_m` of `dspark_main_hidden` (512 rows of
                    // three hidden states in `cand_blocks`) and writes the same rows of `sub_out`;
                    // `dspark_tail_m <= strip_m`, so they fit the strip-sized `sub_out`.
                    unsafe {
                        dsp.main_proj.project(
                            prefill.dspark_main_hidden_ptr().wrapping_add(so * 3 * d_u),
                            prefill.sub_out.as_ptr().cast_mut().wrapping_add(so * d_u),
                            count_i32(sub_m),
                            s,
                        )
                    },
                    "prefill_dspark_main_proj",
                )?;
                check_cuda(
                    // SAFETY: Normalizes `sub_m` `sub_out` rows into the same rows of `h_norm`
                    // (`max_m` rows).
                    unsafe {
                        ffi::ds_rmsnorm_bf16(
                            prefill.sub_out.as_ptr().wrapping_add(so * d_u),
                            dsp.main_norm.as_ptr(),
                            prefill.h_norm.as_ptr().cast_mut().wrapping_add(so * d_u),
                            count_i32(sub_m),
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
                let mtp_slot_ptr = dlayer.window_kv.as_ptr().cast_mut().wrapping_add(mtp_slot_off);
                check_cuda(
                    // SAFETY: `mtp_slot_ptr` is this slot's `WINDOW_RING_CAP`-row ring in the draft
                    // layer's `window_kv` (`seq_slot_u < max_batch`), and `prefill_win_kv` holds
                    // `PREFILL_WIN_RING` rows.
                    unsafe {
                        ffi::ds_prefill_window_kv_prepare_bf16(
                            mtp_slot_ptr,
                            prefill.prefill_win_kv.as_ptr().cast_mut(),
                            count_i32(start_pos + dspark_tail_off),
                            count_i32(ds41::SLIDING_WINDOW),
                            count_i32(WINDOW_RING_CAP),
                            count_i32(PREFILL_WIN_RING),
                            count_i32(ds41::HEAD_DIM),
                            s,
                        )
                    },
                    "prefill_dspark_win_prepare",
                )?;
                let mut so = 0usize;
                while so < dspark_tail_m {
                    let sub_m = (dspark_tail_m - so).min(strip_m);
                    check_cuda(
                        // SAFETY: Projects rows `so..so + sub_m` of `h_norm` into the strip-sized
                        // `comp_latent`.
                        unsafe {
                            dlayer.wkv.project(
                                prefill.h_norm.as_ptr().wrapping_add(so * d_u),
                                prefill.comp_latent.as_ptr().cast_mut(),
                                count_i32(sub_m),
                                s,
                            )
                        },
                        "prefill_dspark_seed_wkv",
                    )?;
                    check_cuda(
                        // SAFETY: Reads `sub_m` `comp_latent` rows and the matching input-bank
                        // positions and scatters them into the prefill ring by position.
                        unsafe {
                            ffi::ds_kv_norm_rope_scatter_strided_bf16(
                                prefill.comp_latent.as_ptr(),
                                count_i32(ds41::HEAD_DIM),
                                dlayer.kv_norm.as_ptr(),
                                self.rope_cos_sin_sw.as_ptr(),
                                in_bank.d_pos_ids.as_ptr().wrapping_add(dspark_tail_off + so),
                                prefill.d_zero_slots.as_ptr(),
                                prefill.prefill_win_kv.as_ptr().cast_mut(),
                                count_i32(PREFILL_WIN_RING),
                                count_i32(sub_m),
                                count_i32(ds41::HEAD_DIM),
                                count_i32(ds41::QK_ROPE_HEAD_DIM),
                                ds41::RMS_NORM_EPS,
                                self.scratch.kv_format.kernel_flag(),
                                s,
                            )
                        },
                        "prefill_dspark_kv_scatter",
                    )?;
                    so += sub_m;
                }
                check_cuda(
                    // SAFETY: Copies the window rows of the trailing positions from the prefill
                    // ring into this slot's draft ring prepared above.
                    unsafe {
                        ffi::ds_prefill_window_kv_commit_bf16(
                            prefill.prefill_win_kv.as_ptr(),
                            mtp_slot_ptr,
                            count_i32(start_pos + dspark_tail_off),
                            count_i32(dspark_tail_m),
                            count_i32(PREFILL_WIN_RING),
                            count_i32(WINDOW_RING_CAP),
                            count_i32(ds41::HEAD_DIM),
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
                                // SAFETY: The source is one 128-row block of the prefill ring. The
                                // destination is draft block `ms < MAX_MTP_BOUNCE_SLOTS` of draft
                                // layer `m_lid` in the pinned bounce bank sized
                                // `MAX_MTP_BOUNCE_SLOTS * NUM_MTP_LAYERS` blocks.
                                unsafe {
                                    ffi::ds_cuda_memcpy_d2h(
                                        win_bounce_mtp_ptr.wrapping_add(dst_off).cast(),
                                        prefill.prefill_win_kv.as_ptr().wrapping_add(ring_blk_off).cast(),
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
            flight.set_layer(None);
            flight.set_subop(FlightSubop::StreamSync);
            self.stream.sync()?;
            if let Some(ref mut ps) = self.prefill_scratch {
                ps.input_banks[in_bank_idx].in_flight = false;
            }
            flight.set_subop(FlightSubop::WinBounceDrain);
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
}
