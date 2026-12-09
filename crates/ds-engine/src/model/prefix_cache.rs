//! Capture and restore per-slot windows, KV and output logits.

use super::{
    compressor_gpu, dspark_layer_gpu,
    Arc, COMP_STATE_RING, Context, FlightGuard, FlightPhase, GGUF_HEAD_GPU, GgufSampling, HostWords,
    Instant, MAX_PREFIX_SNAPSHOT_BYTES, PREFIX_WIN_BLOCK, PendingWinBlock, PrefillWindowCapture,
    PrefixSnapshot, PrefixWords, Result, RigModelRunner, WINDOW_RING_CAP, WindowBlock,
    check_cuda, completed_prompt_logits, ds41, ffi, prefix_budget, window_snapshot_covers,
};
use super::prefix_disk::SpillReadError;

impl RigModelRunner {
    /// Save a complete, bit-exact KV + `DSpark` + Engram snapshot for `prefix_tokens` into pinned DDR4 LRU cache.
    #[inline]
    pub fn prefix_cache_len(&self) -> usize {
        self.prefix_cache.len()
    }

    /// Total 128-token `WindowBlock`s already captured or queued in bounce DMA for `seq_slot`.
    #[inline]
    pub(crate) fn slot_total_win_blocks(&self, seq_slot: usize) -> usize {
        let committed = self.slot_win_blocks.get(seq_slot).map_or(0, std::vec::Vec::len);
        let pending = self
            .win_bounce
            .as_ref()
            .map_or(0, |p| p.count_pending_for_slot(seq_slot));
        committed + pending
    }

    /// Drain all in-flight pinned bounce banks into plain DDR4 `WindowBlock`s in strict order.
    pub(super) fn flush_pending_win_blocks(&mut self) -> Result<()> {
        let to_disk = self.window_blocks_to_disk();
        if let Some(ref mut pool) = self.win_bounce {
            let disk = if to_disk { self.prefix_disk.as_mut() } else { None };
            pool.drain_all(&mut self.slot_win_blocks, disk)?;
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
    ///
    /// # Errors
    ///
    /// Returns an error when draining the previous bank, selecting a GPU or queueing a copy
    /// fails.
    ///
    /// # Panics
    ///
    /// Does not panic in practice: the `expect` calls re-borrow `win_bounce` after this method
    /// has checked that it is present, and `&mut self` keeps it present.
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "scheduler.rs and prefill.rs pass this flag; an enum would change those callers"
    )]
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
        let to_disk = self.window_blocks_to_disk();
        let Some(ref mut pool) = self.win_bounce else {
            return Ok(());
        };
        let bank_idx = pool.next_bank;
        let disk = if to_disk { self.prefix_disk.as_mut() } else { None };
        pool.drain_bank(bank_idx, &mut self.slot_win_blocks, disk)?;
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
            let dst = win_dst.wrapping_add(dst_off);
            let src = scratch.window_kv.as_ptr().wrapping_add(src_off);
            check_cuda(
                // SAFETY: Bounce slot 0 of the bank holds one block for every layer, so
                // `dst_off` is in bounds, and `src_off` selects one whole block of this slot's
                // window ring on the layer's GPU. `drain_bank` waited for the bank's previous DMA
                // and copied its data out, and the bank's `ready_ev` orders the next host read.
                unsafe {
                    ffi::ds_cuda_memcpy_d2h(
                        dst.cast(),
                        src.cast(),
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
            let dst = target.wrapping_add(index * block_elems);
            let source = layer.window_kv.as_ptr().wrapping_add(src);
            check_cuda(
                // SAFETY: The caller reserves one pinned block across all draft layers, and
                // `src` selects one whole block of this slot's draft window ring.
                unsafe {
                    ffi::ds_cuda_memcpy_d2h(
                        dst.cast(),
                        source.cast(),
                        block_elems * size_of::<u16>(),
                        stream,
                    )
                },
                "prefix_blk_save_mtp_win_kv",
            )?;
        }
        Ok(())
    }

    pub(super) fn finish_rolling_window_capture(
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
        let to_disk = self.window_blocks_to_disk();
        let data = buffer.as_slice();
        let blocks = &mut self.slot_win_blocks[capture.slot];
        let pool = self.win_bounce.as_mut().context("missing window pool")?;
        let mtp_source = |block: usize| {
            (block >= draft_first).then(|| {
                let offset = backbone_end + (block - draft_first) * draft_elems;
                &data[offset..offset + draft_elems]
            })
        };
        let backbone_source = |block: usize| {
            let offset = (block - capture.first_block) * backbone_elems;
            &data[offset..offset + backbone_elems]
        };
        if to_disk && let Some(disk) = self.prefix_disk.as_mut() {
            let sources: Vec<_> = (capture.first_block..capture.end_block)
                .map(|block| (backbone_source(block), mtp_source(block)))
                .collect();
            match disk.window_blocks(&sources) {
                Ok(written) => blocks.extend(written.into_iter().map(Arc::new)),
                // Blocks are optional. A gap stops later captures for that slot.
                Err(error) => {
                    tracing::warn!(%error, "Stopped window block capture: its NVMe spill failed");
                }
            }
            return Ok(());
        }
        for block in capture.first_block..capture.end_block {
            let source = backbone_source(block);
            let window_kv = if let Some(mut recycled) = pool.free_win_bufs.pop() {
                recycled.copy_from_slice(source);
                recycled
            } else {
                source.to_vec()
            };
            let mtp_window_kv = mtp_source(block).map(<[u16]>::to_vec);
            let approx_bytes =
                (window_kv.len() + mtp_window_kv.as_ref().map_or(0, Vec::len)) * size_of::<u16>();
            blocks.push(Arc::new(WindowBlock {
                window_kv: HostWords::Ram(window_kv),
                mtp_window_kv: mtp_window_kv.map(HostWords::Ram),
                approx_bytes,
            }));
        }
        Ok(())
    }

    /// Capture any newly completed 128-token `WindowBlock`s during or at the end of decode
    /// that remain intact in the sliding-window ring buffer.
    ///
    /// # Errors
    /// Returns an error if copying window blocks from GPU memory fails.
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "scheduler.rs passes this flag; an enum would change that caller"
    )]
    pub fn capture_decode_window_blocks(
        &mut self,
        seq_slot: usize,
        valid_pos: usize,
        dirty_end: usize,
        capture_mtp: bool,
    ) -> Result<()> {
        if self.is_probe_mode || seq_slot >= self.slot_win_blocks.len() {
            return Ok(());
        }
        let existing = self.slot_total_win_blocks(seq_slot);
        let limit = self.window_capture_limit(existing, valid_pos);
        let blocks = super::decode_completed_window_blocks(
            existing,
            valid_pos,
            dirty_end,
            self.scratch.window_ring_cap,
            limit,
        );
        let oldest_mtp = dirty_end.saturating_sub(WINDOW_RING_CAP);
        for blk in blocks {
            let mtp_intact = capture_mtp && blk * PREFIX_WIN_BLOCK >= oldest_mtp;
            self.capture_prefill_window_block(seq_slot, (blk + 1) * PREFIX_WIN_BLOCK, mtp_intact)?;
        }
        Ok(())
    }

    /// Save an exact KV, `DSpark` and Engram snapshot of `prefix_tokens` from `seq_slot` into
    /// the host prefix cache. `save_mtp` also saves the draft model's window.
    ///
    /// # Errors
    ///
    /// Returns an error if draining pending transfers or copying GPU KV state fails.
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "scheduler.rs passes this flag; an enum would change that caller"
    )]
    pub fn save_prefix_snapshot(
        &mut self,
        seq_slot: usize,
        prefix_tokens: &[u32],
        engram_hist: [i64; 3],
        save_mtp: bool,
    ) -> Result<()> {
        self.save_snapshot(
            seq_slot,
            prefix_tokens,
            engram_hist,
            save_mtp,
            None,
            prefix_tokens.len(),
        )
    }

    /// Save a post-decode KV + `DSpark` + Engram snapshot for a completed sequence, recording
    /// `ring_written_end` so partial restores never read ring slots overwritten by rejected drafts.
    ///
    /// # Errors
    /// Returns an error if draining pending transfers or copying GPU KV state fails.
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "scheduler.rs passes this flag; an enum would change that caller"
    )]
    pub fn save_post_decode_snapshot(
        &mut self,
        seq_slot: usize,
        tokens: &[u32],
        engram_hist: [i64; 3],
        save_mtp: bool,
        ring_written_end: usize,
    ) -> Result<()> {
        self.save_snapshot(
            seq_slot,
            tokens,
            engram_hist,
            save_mtp,
            None,
            ring_written_end.max(tokens.len()),
        )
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
        self.save_snapshot(slot, tokens, hist, self.has_dspark(), Some(logits), tokens.len())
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
            false,
        );
        self.device.set_device(0)?;
        Ok(Some((sampled?[0], hist)))
    }

    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "forwards the save_mtp flag of the public save_*_snapshot methods, whose callers are in scheduler.rs"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "one ordered sequence of device copies, a join and host packing; splitting it would separate the copies from the buffer layout they share"
    )]
    fn save_snapshot(
        &mut self,
        seq_slot: usize,
        prefix_tokens: &[u32],
        engram_hist: [i64; 3],
        save_mtp: bool,
        logits: Option<Vec<f32>>,
        ring_written_end: usize,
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
        // `false` with the NVMe tier means "save this snapshot to disk".
        let to_disk = !self.has_room_for_prefix_copy(copy_bytes);
        if to_disk && self.prefix_disk.is_none() {
            return Ok(());
        }
        if to_disk {
            self.trim_prefix_disk();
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
            let dst = bounce_ptr.wrapping_add(dst_off);
            let src = scratch.window_kv.as_ptr().wrapping_add(src_off);
            check_cuda(
                // SAFETY: The bounce buffer holds every layer's saved window first, so `dst_off`
                // plus `saved_win_elems` stays inside it; `src_off` starts this slot's ring,
                // which holds at least `saved_win_elems` values. `finish_prefix_transfers` joins
                // the copy before the host reads the bounce buffer.
                unsafe {
                    ffi::ds_cuda_memcpy_d2h(
                        dst.cast(),
                        src.cast(),
                        saved_win_elems * 2,
                        layer_stream,
                    )
                },
                "prefix_save_win_kv",
            )?;
        }
        let has_mtp = save_mtp && self.dspark.is_some();
        if has_mtp {
            let dsp = self.dspark.as_ref().expect("has_mtp checked DSpark");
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
                let dst = bounce_ptr.wrapping_add(dst_off);
                let src = layer.window_kv.as_ptr().wrapping_add(src_off);
                check_cuda(
                    // SAFETY: The draft windows follow the backbone windows in the bounce buffer,
                    // and `src_off` starts this slot's draft ring of `WINDOW_RING_CAP` rows. The
                    // copy is joined with the others before the host reads it.
                    unsafe {
                        ffi::ds_cuda_memcpy_d2h(
                            dst.cast(),
                            src.cast(),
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
            // The bounce buffer reserves six FP32 state rings after the windows, and `st_off`
            // starts this slot's `COMP_STATE_RING` rows on the compressor's GPU. Both copies are
            // joined with the others before the host reads them.
            let kv_dst = bounce_ptr.wrapping_add(st_base_u16 + (2 * src) * st_u16_elems);
            let kv_src = scratch.comp_kv_state[src].as_ptr().wrapping_add(st_off);
            check_cuda(
                // SAFETY: See the comment above.
                unsafe { ffi::ds_cuda_memcpy_d2h(kv_dst.cast(), kv_src.cast(), st_elems * 4, comp_stream) },
                "prefix_save_comp_kv_st",
            )?;
            let sc_dst = bounce_ptr.wrapping_add(st_base_u16 + (2 * src + 1) * st_u16_elems);
            let sc_src = scratch.comp_sc_state[src].as_ptr().wrapping_add(st_off);
            check_cuda(
                // SAFETY: See the comment above.
                unsafe { ffi::ds_cuda_memcpy_d2h(sc_dst.cast(), sc_src.cast(), st_elems * 4, comp_stream) },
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
            let src = keys.as_ptr().wrapping_add(range.start);
            check_cuda(
                // SAFETY: The pinned snapshot staging holds one slot's index keys and `range`
                // covers at most one slot of the device keys. The staging is read only after all
                // owner streams join below.
                unsafe {
                    ffi::ds_cuda_memcpy_d2h(
                        self.scratch.index_k[source]
                            .as_ptr()
                            .cast_mut()
                            .cast(),
                        src.cast(),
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

        let bounce_sl = self
            .prefix_bounce_u16
            .as_ref()
            .expect("prefix_bounce_u16 allocated for full runner")
            .as_slice();
        let mut comp_kv_state = Vec::with_capacity(3);
        let mut comp_sc_state = Vec::with_capacity(3);
        for src in 0..3 {
            let kv_u16 = &bounce_sl[st_base_u16 + (2 * src) * st_u16_elems
                ..st_base_u16 + (2 * src + 1) * st_u16_elems];
            let sc_u16 = &bounce_sl[st_base_u16 + (2 * src + 1) * st_u16_elems
                ..st_base_u16 + (2 * src + 2) * st_u16_elems];
            let mut kvs = vec![0.0f32; st_elems];
            let mut scs = vec![0.0f32; st_elems];
            // SAFETY: Each source slice holds `2 * st_elems` u16 values, the same
            // `st_elems * 4` bytes as the fresh destination vector. A byte copy needs no
            // alignment, and the host slices cannot overlap the new vectors.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    kv_u16.as_ptr().cast::<u8>(),
                    kvs.as_mut_ptr().cast::<u8>(),
                    st_elems * 4,
                );
            }
            // SAFETY: As above, for the score state.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    sc_u16.as_ptr().cast::<u8>(),
                    scs.as_mut_ptr().cast::<u8>(),
                    st_elems * 4,
                );
            }
            comp_kv_state.push(kvs);
            comp_sc_state.push(scs);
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
        let scratch = &self.scratch;
        let mut disk = if to_disk { self.prefix_disk.as_mut() } else { None };
        // With RAM below the reserve, rings and rows go from pinned memory straight to NVMe.
        let packed = (|| -> Result<_> {
            let rings = [
                &bounce_sl[..win_total],
                &bounce_sl[win_total..win_total + mtp_total],
            ];
            let rings = &rings[..if has_mtp { 2 } else { 1 }];
            let mut rings: Vec<HostWords> = match disk.as_deref_mut() {
                Some(disk) => disk.write(rings)?.into_iter().map(HostWords::Disk).collect(),
                None => rings.iter().map(|ring| HostWords::Ram(ring.to_vec())).collect(),
            };
            let mtp_window_kv = has_mtp.then(|| rings.pop()).flatten();
            let window_kv = rings.pop().context("missing saved window ring")?;
            let mut compress_kv = Vec::with_capacity(4);
            let mut index_k = Vec::with_capacity(4);
            for src in 0..4 {
                let (c_rows, i_rows) = scratch.prefix_compressed_ranges(src, seq_slot, len);
                let kv = &scratch.compress_kv[src].as_slice()[c_rows];
                let keys = &scratch.index_k[src].as_slice()[scratch.host_index_range(i_rows)];
                for (words, previous, out) in [
                    (kv, related.map(|s| &s.compress_kv[src]), &mut compress_kv),
                    (keys, related.map(|s| &s.index_k[src]), &mut index_k),
                ] {
                    out.push(match disk.as_deref_mut() {
                        Some(disk) => {
                            PrefixWords::save_to_disk(words, previous, disk, &mut shared_bytes)?
                        }
                        None => PrefixWords::save(words, previous, &mut shared_bytes),
                    });
                }
            }
            Ok((window_kv, mtp_window_kv, compress_kv, index_k))
        })();
        let (window_kv, mtp_window_kv, compress_kv, index_k) = match packed {
            Ok(parts) => parts,
            Err(error) => {
                tracing::warn!(%error, prefix_tokens = len, "Skipped a prefix snapshot: its NVMe spill failed");
                return Ok(());
            }
        };

        let want_blocks = len / PREFIX_WIN_BLOCK;
        let window_blocks: Vec<Arc<WindowBlock>> =
            self.slot_win_blocks.get(seq_slot).map_or_default(|v| {
                if v.len() >= want_blocks {
                    v[..want_blocks].to_vec()
                } else {
                    v.clone()
                }
            });

        self.prefix_cache_clock += 1;
        let mut incoming = PrefixSnapshot {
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
            ring_written_end: ring_written_end.max(len),
            approx_bytes: 0,
            last_used: self.prefix_cache_clock,
        };
        // A snapshot saved to disk must not pin the slot's RAM window blocks either.
        if to_disk
            && let Some(disk) = self.prefix_disk.as_mut()
            && let Err(error) = disk.spill_snapshot(&mut incoming)
        {
            tracing::warn!(%error, "Kept a prefix snapshot's window blocks in RAM: their NVMe spill failed");
        }
        incoming.approx_bytes = incoming.ram_bytes();
        let disk = &mut self.prefix_disk;
        prefix_budget::make_snapshot_space(&mut self.prefix_cache, &mut incoming, &mut |snap| {
            prefix_budget::spill_logged(disk.as_mut(), snap)
        });
        let approx_bytes = incoming.approx_bytes;
        if approx_bytes <= MAX_PREFIX_SNAPSHOT_BYTES {
            self.prefix_cache.push(incoming);
        }
        self.trim_prefix_disk();
        tracing::debug!(
            prefix_tokens = len,
            snapshot_bytes = approx_bytes,
            on_disk = to_disk,
            shared_bytes,
            window_drain_us = crate::nums::total_u64(window_drain.as_micros()),
            dma_us = crate::nums::total_u64(dma_done.saturating_sub(window_drain).as_micros()),
            host_copy_us = crate::nums::total_u64(started.elapsed().saturating_sub(dma_done).as_micros()),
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
    ///
    /// Returns the restored length, the Engram history at that length and whether the draft
    /// model's window was restored, or `None` when no snapshot matches.
    ///
    /// # Errors
    ///
    /// Returns an error if draining pending transfers or copying KV state to the GPUs fails.
    pub fn restore_prefix_snapshot(
        &mut self,
        seq_slot: usize,
        prompt_tokens: &[u32],
    ) -> Result<Option<(usize, [i64; 3], bool)>> {
        self.restore_snapshot(seq_slot, prompt_tokens, false)
    }

    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "selects complete-prompt matching; the two callers in this file pass a literal"
    )]
    fn restore_snapshot(
        &mut self,
        seq_slot: usize,
        prompt_tokens: &[u32],
        complete: bool,
    ) -> Result<Option<(usize, [i64; 3], bool)>> {
        match self.restore_snapshot_rows(seq_slot, prompt_tokens, complete) {
            // A cold prefill from token 0 rewrites every row a partial restore touched.
            Err(error) if error.chain().any(<dyn std::error::Error>::is::<SpillReadError>) => {
                tracing::warn!(%error, "Prefilling from token 0: a spilled prefix snapshot could not be read");
                self.finish_prefix_transfers()?;
                self.reset_slot_prefix_blocks(seq_slot);
                Ok(None)
            }
            restored => restored,
        }
    }

    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "selects complete-prompt matching; restore_snapshot passes it through"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "one ordered match, stage and copy sequence that shares the bounce buffer layout with save_snapshot"
    )]
    fn restore_snapshot_rows(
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
            let (cand_len, is_exact) = if lcp == slen
                && window_snapshot_covers(slen, snap.ring_written_end, window_ring_cap)
            {
                (slen, true)
            } else {
                // Arbitrary partial prefix must stop on an EVEN position so ratio-2 compressor
                // pairs `[0 .. cand_len)` are complete and `comp_{kv,sc}_state` has zero live state.
                let mut even_lcp = lcp & !1;
                if even_lcp < 64 {
                    continue;
                }
                let in_tail_ring =
                    window_snapshot_covers(even_lcp, snap.ring_written_end, window_ring_cap);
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

        let use_tail_ring = best_exact
            || window_snapshot_covers(best_len, snap.ring_written_end, window_ring_cap);
        let mut dspark_restored = self.dspark.is_some();
        if use_tail_ring {
            dspark_restored &=
                window_snapshot_covers(best_len, snap.ring_written_end, WINDOW_RING_CAP);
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
            snap.window_kv.read_into(&mut bounce_sl[..win_total])?;
            if let Some(ref mtp_buf) = snap.mtp_window_kv {
                mtp_buf.read_into(&mut bounce_sl[win_total..win_total + mtp_total])?;
            } else {
                dspark_restored = false;
            }
        }
        if best_exact {
            let b_ptr = bounce_sl.as_mut_ptr();
            for src in 0..3 {
                // Exact snapshots saved three `st_elems`-float state rings of each kind, and the
                // bounce buffer reserves six `st_u16_elems` rings after the windows. The host
                // vectors cannot overlap the pinned bounce buffer.
                let kv_dst = b_ptr.wrapping_add(st_base_u16 + (2 * src) * st_u16_elems);
                // SAFETY: See the comment above.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        snap.comp_kv_state[src].as_ptr().cast::<u16>(),
                        kv_dst,
                        st_u16_elems,
                    );
                }
                let sc_dst = b_ptr.wrapping_add(st_base_u16 + (2 * src + 1) * st_u16_elems);
                // SAFETY: See the comment above.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        snap.comp_sc_state[src].as_ptr().cast::<u16>(),
                        sc_dst,
                        st_u16_elems,
                    );
                }
            }
        }
        let bounce_ptr = self
            .prefix_bounce_u16
            .as_ref()
            .expect("prefix_bounce_u16 allocated for full runner")
            .as_ptr();

        if use_tail_ring {
            for lid in 0..n_layers {
                let (scratch, layer_stream) = Self::cache_gpu(
                    self.gguf_pipeline.as_ref(), &self.device, &self.scratch, &self.stream,
                    ds_config::hw::layer_gpu_index(lid),
                )?;
                let local_lid = Self::local_window_layer(self.gguf_pipeline.is_some(), lid);
                let dst_off = (local_lid * max_b + seq_slot) * win_elems;
                let src_off = lid * saved_win_elems;
                let dst = scratch.window_kv.as_ptr().cast_mut().wrapping_add(dst_off);
                let src = bounce_ptr.wrapping_add(src_off);
                check_cuda(
                    // SAFETY: `dst_off` starts this slot's ring, which holds at least
                    // `saved_win_elems` values, and the staged windows fill the start of the
                    // bounce buffer. `finish_prefix_transfers` joins the copy before the bounce
                    // buffer is reused.
                    unsafe {
                        ffi::ds_cuda_memcpy_h2d(
                            dst.cast(),
                            src.cast(),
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
                    let dst = layer.window_kv.as_ptr().cast_mut().wrapping_add(dst_off);
                    let src = bounce_ptr.wrapping_add(src_off);
                    check_cuda(
                        // SAFETY: `dst_off` starts this slot's draft ring of `WINDOW_RING_CAP`
                        // rows, and the staged draft windows follow the backbone windows in the
                        // bounce buffer. The copy is joined before the buffer is reused.
                        unsafe {
                            ffi::ds_cuda_memcpy_h2d(
                                dst.cast(),
                                src.cast(),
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
            // A spilled block is read into pinned staging, one half per block, so the second
            // read never overwrites rows that the first block's copies are still reading.
            let stage_elems = (n_layers + ds41::NUM_MTP_LAYERS) * blk_elems;
            let stage = self
                .prefix_bounce_u16
                .as_mut()
                .context("missing GGUF prefix buffer")?
                .as_mut_slice();
            anyhow::ensure!(
                stage.len() >= 2 * stage_elems,
                "prefix staging holds fewer than two window blocks"
            );
            let mut stage_halves = stage.chunks_exact_mut(stage_elems);
            let mut cur_p = win_start;
            while cur_p < best_len {
                let b_idx = cur_p / PREFIX_WIN_BLOCK;
                let b_end = ((b_idx + 1) * PREFIX_WIN_BLOCK).min(best_len);
                let n_tok = b_end - cur_p;
                let src_tok_off = cur_p % PREFIX_WIN_BLOCK;
                let dst_ring_off = cur_p % window_ring_cap;
                let copy_bytes = n_tok * ds41::HEAD_DIM * 2;
                let blk = &snap.window_blocks[b_idx];
                let staged = stage_halves
                    .next()
                    .context("the restored window spans more than two blocks")?;
                let (staged_win, staged_mtp) = staged.split_at_mut(n_layers * blk_elems);
                let win_src = staged_source(&blk.window_kv, staged_win)?;
                let mtp_src = blk
                    .mtp_window_kv
                    .as_ref()
                    .map(|words| staged_source(words, staged_mtp))
                    .transpose()?;

                for lid in 0..n_layers {
                    let (scratch, layer_stream) = Self::cache_gpu(
                        self.gguf_pipeline.as_ref(), &self.device, &self.scratch, &self.stream,
                        ds_config::hw::layer_gpu_index(lid),
                    )?;
                    let local_lid = Self::local_window_layer(self.gguf_pipeline.is_some(), lid);
                    let dst_off = (local_lid * max_b + seq_slot) * win_elems
                        + dst_ring_off * ds41::HEAD_DIM;
                    let src_off = lid * blk_elems + src_tok_off * ds41::HEAD_DIM;
                    let dst = scratch.window_kv.as_ptr().cast_mut().wrapping_add(dst_off);
                    let src = win_src.wrapping_add(src_off);
                    check_cuda(
                        // SAFETY: The `n_tok` rows stay inside one block and inside one ring
                        // segment of this slot. A RAM block is kept alive by `snap`, and a
                        // spilled block's staging half is not reused, until the transfers are
                        // joined below.
                        unsafe {
                            ffi::ds_cuda_memcpy_h2d(
                                dst.cast(),
                                src.cast(),
                                copy_bytes,
                                layer_stream,
                            )
                        },
                        "prefix_restore_blk_win_kv",
                    )?;
                }
                if let (Some(dsp), Some(mtp_src)) = (&self.dspark, mtp_src) {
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
                        let dst = layer.window_kv.as_ptr().cast_mut().wrapping_add(dst_off);
                        let src = mtp_src.wrapping_add(src_off);
                        check_cuda(
                            // SAFETY: As above, for the draft layer's block and ring.
                            unsafe {
                                ffi::ds_cuda_memcpy_h2d(
                                    dst.cast(),
                                    src.cast(),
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
                // `st_off` starts this slot's state rings on the compressor's GPU, and the
                // bounce buffer holds the six staged rings after the windows. The copies are
                // joined before the bounce buffer is reused.
                let kv_dst = scratch.comp_kv_state[src].as_ptr().cast_mut().wrapping_add(st_off);
                let kv_src = bounce_ptr.wrapping_add(st_base_u16 + (2 * src) * st_u16_elems);
                check_cuda(
                    // SAFETY: See the comment above.
                    unsafe { ffi::ds_cuda_memcpy_h2d(kv_dst.cast(), kv_src.cast(), st_elems * 4, comp_stream) },
                    "prefix_restore_comp_kv_st",
                )?;
                let sc_dst = scratch.comp_sc_state[src].as_ptr().cast_mut().wrapping_add(st_off);
                let sc_src = bounce_ptr.wrapping_add(st_base_u16 + (2 * src + 1) * st_u16_elems);
                check_cuda(
                    // SAFETY: See the comment above.
                    unsafe { ffi::ds_cuda_memcpy_h2d(sc_dst.cast(), sc_src.cast(), st_elems * 4, comp_stream) },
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
                .restore(&mut self.scratch.compress_kv[src].as_mut_slice()[c_rows])?;
            let index_start = i_rows.start;
            let host_rows = self.scratch.host_index_range(i_rows);
            snap.index_k[src].restore(&mut self.scratch.index_k[src].as_mut_slice()[host_rows])?;
            if let Some(keys) = self.scratch.device_index_keys.get(src) {
                let (_, stream) = Self::cache_gpu(
                    self.gguf_pipeline.as_ref(),
                    &self.device,
                    &self.scratch,
                    &self.stream,
                    compressor_gpu(src),
                )?;
                let dst = keys.as_ptr().cast_mut().wrapping_add(index_start);
                check_cuda(
                    // SAFETY: `index_start` and `i_elems` describe this slot's populated index
                    // rows on the device, and the pinned staging was just restored with the same
                    // rows. The copy is joined before the staging is reused.
                    unsafe {
                        ffi::ds_cuda_memcpy_h2d(
                            dst.cast(),
                            self.scratch.index_k[src].as_ptr().cast(),
                            i_elems * size_of::<u16>(),
                            stream,
                        )
                    },
                    "restore device index keys",
                )?;
            }
            if let Some((mirror_gpu, mirror_keys)) = self
                .scratch
                .device_index_keys_mirrors
                .get(src)
                .and_then(Option::as_ref)
            {
                let (_, stream) = Self::cache_gpu(
                    self.gguf_pipeline.as_ref(),
                    &self.device,
                    &self.scratch,
                    &self.stream,
                    *mirror_gpu,
                )?;
                let dst = mirror_keys.as_ptr().cast_mut().wrapping_add(index_start);
                check_cuda(
                    // SAFETY: As above, for the full replica on the mirror GPU.
                    unsafe {
                        ffi::ds_cuda_memcpy_h2d(
                            dst.cast(),
                            self.scratch.index_k[src].as_ptr().cast(),
                            i_elems * size_of::<u16>(),
                            stream,
                        )
                    },
                    "restore mirrored device index keys",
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
            check_cuda(
                // SAFETY: The head's logits buffer holds at least one vocabulary row, the size of
                // a saved row. The snapshot owns the source row through the stream join below.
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
}

/// Host rows of a window block for an H2D copy: the block's own RAM, or `staging` after
/// reading a spilled block into it.
fn staged_source(words: &HostWords, staging: &mut [u16]) -> Result<*const u16> {
    match words {
        HostWords::Ram(words) => Ok(words.as_ptr()),
        HostWords::Disk(_) => {
            let part = staging
                .get_mut(..words.len())
                .context("window block larger than its staging")?;
            words.read_into(part)?;
            Ok(part.as_ptr())
        }
    }
}
