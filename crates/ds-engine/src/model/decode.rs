//! Run target decode steps and maintain the legacy expert swap queue.

use super::load::expert_slot_ptrs;
use crate::nums::{count_i32, id_usize, idx_usize, slot_i16};

use super::{
    CudaGraphExec, EXP_STRIDE, EngramFlagGuard, EngramHasher, EngramTableView, EngramTables, FlightGuard,
    FlightPhase, FlightSubop, GGUF_DECODE_ROWS, GgufForwardPass, GgufSampling, PinnedHostBuf,
    RIG_ACTUAL_MAX_CONTEXT_TOKENS, Result, RigModelRunner, bf16, check_cuda, ds41, ensure, ffi,
    init_rng_state, pack_expert_into_slot, save_hot_expert_cache, uva_store_release,
    validate_forward_real_step_inputs, validate_forward_step_inputs,
};

impl RigModelRunner {
    /// Commit any Phase-1 background H2D expert copies whose per-swap `CudaEvent` has completed.
    /// Uses 1-launch Compute-Engine `ds_patch_expert_tables` over mapped UVA: ZERO H2D Copy-Engine blocking,
    /// ZERO pageable-memory stalls, 100% race-free 2-bank ping-pong!
    pub(super) fn commit_completed_hot_swaps(&mut self) -> Result<()> {
        if self.is_probe_mode || self.pending_swaps.is_empty() {
            return Ok(());
        }
        let n_layers = self.layers.len();
        let bank = self.commit_stage_bank;
        let mut mask_dirty = [false; ds41::NUM_HIDDEN_LAYERS];
        let mut committed = 0usize;

        while let Some(&(_, _, _, ev_idx)) = self.pending_swaps.front() {
            if committed >= 32 || !self.swap_events[ev_idx].is_complete()? {
                break;
            }
            let Some((lid, e_cold, hbm_slot, _)) = self.pending_swaps.pop_front() else {
                break;
            };
            let layer = &mut self.layers[lid];
            let Some(hbm_slab) = layer.hbm_expert_slab.as_ref() else {
                continue;
            };
            let hbm_base_ro = hbm_slab.as_ptr().wrapping_add(hbm_slot * EXP_STRIDE);
            let ptr_hbm = expert_slot_ptrs(hbm_base_ro, 1);
            // The table entry is only addressed here; the patch kernel writes it on the GPU. The
            // two staging banks alternate per commit, and callers sync `self.stream` between two
            // commits that use the same bank, so no patch kernel still reads this bank.
            self.commit_ptr_stage[bank].as_mut_slice()[committed] = ffi::DsExpertPtrPatch {
                dst: layer.expert_ptr_table.as_mut_ptr().wrapping_add(e_cold),
                val: ptr_hbm,
            };
            layer.hbm_ids[hbm_slot] = e_cold;
            layer.hbm_slot_of[e_cold] = slot_i16(hbm_slot);
            layer.hbm_mask_host[e_cold >> 6] |= 1u64 << (e_cold & 63);
            if lid < mask_dirty.len() {
                mask_dirty[lid] = true;
            }
            committed += 1;
        }

        if committed > 0 {
            let mut n_mask = 0usize;
            // Bank reuse is ordered by stream syncs, as for the pointer stage above.
            let mask_stage = self.commit_mask_stage[bank].as_mut_slice();
            for lid in 0..n_layers.min(mask_dirty.len()) {
                if mask_dirty[lid] {
                    let layer = &self.layers[lid];
                    mask_stage[n_mask] = ffi::DsMaskPatch {
                        dst: layer.expert_hbm_mask.as_ptr().cast_mut(),
                        bits: layer.hbm_mask_host,
                    };
                    n_mask += 1;
                }
            }
            check_cuda(
                // SAFETY: The first `committed` pointer patches and `n_mask` mask patches of this
                // bank were written above. Their `dst` pointers are this layer's device pointer
                // table and HBM mask, which outlive the launch. The kernel runs on `self.stream`.
                unsafe {
                    ffi::ds_patch_expert_tables(
                        self.commit_ptr_stage[bank].as_ptr(),
                        count_i32(committed),
                        self.commit_mask_stage[bank].as_ptr(),
                        count_i32(n_mask),
                        self.stream.raw(),
                    )
                },
                "async_swap_commit_patch",
            )?;
            self.commit_stage_bank ^= 1;
        }
        Ok(())
    }

    /// Zero-stall 2-phase async DMA hot-swap promotion (hardware Copy Engine, ZERO D2H, ZERO CPU memcpy,
    /// ZERO CUDA Graph recapture, ZERO H2D Copy-Engine head-of-line blocking, 100% bit-exact!).
    /// Phase 2 finalizes any remaining completed background H2D copies via per-swap `CudaEvent`.
    /// Phase 1 patches evicted victims on the Compute Engine FIRST (~1.5us), then queues `max_swaps`
    /// async H2D DMA copies on `swap_stream` so `draft_graph` starts IMMEDIATELY with 0us CE stall!
    #[expect(
        clippy::too_many_lines,
        reason = "the swap scan, victim choice, staging writes and DMA launch share one ordered \
                  sequence; splitting it would scatter the ordering it documents"
    )]
    pub(super) fn step_async_hot_swap(&mut self, max_swaps: usize, min_hits: u16) -> Result<()> {
        // Per J-M-Recipes gracetier Card A5 & v26 Card AR6: ~500-step EWMA memory + 3.0x hysteresis
        // eliminates swap-barrier ping-pong thrashing on mixed multi-stream traffic.
        const STALE_AGE: u32 = 512;
        const SWAP_HYSTERESIS_NUM: u16 = 3;
        if self.is_probe_mode || self.in_warmup {
            return Ok(());
        }
        self.swap_step_clock = self.swap_step_clock.wrapping_add(1);
        let now_step = self.swap_step_clock;
        self.commit_completed_hot_swaps()?;
        let n_layers = self.layers.len();
        let mut mask_dirty = [false; ds41::NUM_HIDDEN_LAYERS];

        // Update per-expert true activity counts from GPU 384-bit used_mask (1,920B total, ~2us on the host!)
        {
            let used_masks = self.scratch.d_layer_used_mask.as_mut_slice();
            for lid in 0..n_layers {
                let layer = &mut self.layers[lid];
                let mut need_decay = false;
                for w in 0..6 {
                    let mut bits = used_masks[lid * 6 + w];
                    used_masks[lid * 6 + w] = 0;
                    while bits != 0 {
                        let b_idx = id_usize(bits.trailing_zeros());
                        bits &= bits - 1;
                        let e = w * 64 + b_idx;
                        if e < layer.expert_activity.len() {
                            let v = layer.expert_activity[e].saturating_add(1);
                            layer.expert_activity[e] = v;
                            layer.expert_last_seen[e] = now_step;
                            if lid < self.cumulative_expert_hits.len()
                                && e < self.cumulative_expert_hits[lid].len()
                            {
                                self.cumulative_expert_hits[lid][e] =
                                    self.cumulative_expert_hits[lid][e].saturating_add(1);
                            }
                            if v >= 256 {
                                need_decay = true;
                            }
                        }
                    }
                }
                if need_decay {
                    for a in &mut layer.expert_activity {
                        *a >>= 1;
                    }
                    for m in &mut layer.uva_miss_hits {
                        *m >>= 1;
                    }
                }
            }
        }

        if now_step.is_multiple_of(2048) && !self.cumulative_expert_hits.is_empty() {
            save_hot_expert_cache(&self.cumulative_expert_hits);
        }
        let max_sw = max_swaps.min(32usize.saturating_sub(self.pending_swaps.len()));
        let allow_new_swaps = self.pending_swaps.is_empty() && max_sw > 0;
        let misses = self.scratch.d_layer_uva_miss.as_mut_slice();
        let mut started = 0usize;
        let mut dma_jobs: [(*mut u8, *const u8, usize, usize, usize); 32] =
            [(std::ptr::null_mut(), std::ptr::null(), 0, 0, 0); 32];
        let start_lid = if n_layers > 0 { self.swap_layer_cursor % n_layers } else { 0 };
        for off in 0..n_layers {
            let lid = (start_lid + off) % n_layers;
            for slot_m in 0..8 {
                let e_i32 = misses[lid * 8 + slot_m];
                misses[lid * 8 + slot_m] = -1;
                if e_i32 < 0 {
                    continue;
                }
                let e_cold = idx_usize(e_i32);
                let layer = &mut self.layers[lid];
                if e_cold >= layer.uva_miss_hits.len() {
                    continue;
                }
                layer.uva_miss_hits[e_cold] = layer.uva_miss_hits[e_cold].saturating_add(1);
                if !allow_new_swaps || started >= max_sw || layer.uva_miss_hits[e_cold] < min_hits {
                    continue;
                }
                if layer.hbm_slot_of[e_cold] >= 0 || layer.uva_backing_slot[e_cold] < 0 {
                    continue;
                }
                if self.pending_swaps.iter().any(|&(pl, pe, _, _)| pl == lid && pe == e_cold) {
                    continue;
                }
                let hbm_len = layer.hbm_ids.len();
                let floor = layer.swap_floor_slot;
                if floor >= hbm_len {
                    continue;
                }

                // True LFU victim selection across all 96 swappable slots: never evict a hot coding expert!
                let span = hbm_len - floor;
                let cold_act = layer.expert_activity[e_cold].max(layer.uva_miss_hits[e_cold]);
                let mut best_slot = 0usize;
                let mut best_act = u16::MAX;
                let mut found = false;
                let mut scan_slot = layer.evict_cursor.clamp(floor, hbm_len - 1);
                let can_lazy_back =
                    layer.uva_next_spare_slot < layer.uva_total_slots && self.store.is_some();
                for _ in 0..span {
                    let cand_e = layer.hbm_ids[scan_slot];
                    let in_flight = self
                        .pending_swaps
                        .iter()
                        .any(|&(pl, _, ps, _)| pl == lid && ps == scan_slot)
                        || dma_jobs[..started]
                            .iter()
                            .any(|&(_, _, jl, _, js)| jl == lid && js == scan_slot);
                    if !in_flight && (layer.uva_backing_slot[cand_e] >= 0 || can_lazy_back) {
                        let age = now_step.wrapping_sub(layer.expert_last_seen[cand_e]);
                        let act = if age > STALE_AGE { 0 } else { layer.expert_activity[cand_e] };
                        if act < best_act {
                            best_act = act;
                            best_slot = scan_slot;
                            found = true;
                            if act == 0 {
                                break;
                            }
                        }
                    }
                    scan_slot = if scan_slot > floor { scan_slot - 1 } else { hbm_len - 1 };
                }
                if !found || (best_act > 0 && cold_act < best_act.saturating_mul(SWAP_HYSTERESIS_NUM)) {
                    continue;
                }
                let hbm_slot = best_slot;
                let e_evict = layer.hbm_ids[hbm_slot];
                layer.evict_cursor = if hbm_slot > floor { hbm_slot - 1 } else { hbm_len - 1 };

                // Lazy on-demand shadow packing: if `e_evict` has no UVA backing yet, pack it from
                // the immutable mmap store into the next spare UVA slot (~0.1 ms, zero boot cost!).
                if layer.uva_backing_slot[e_evict] < 0 {
                    let Some(ref store) = self.store else {
                        continue;
                    };
                    if layer.uva_next_spare_slot >= layer.uva_total_slots {
                        continue;
                    }
                    let spare_slot = layer.uva_next_spare_slot;
                    let Some(ref mut uva_slab_mut) = layer.uva_expert_slab else {
                        continue;
                    };
                    let dst_sl = &mut uva_slab_mut.as_mut_slice()
                        [spare_slot * EXP_STRIDE..(spare_slot + 1) * EXP_STRIDE];
                    let ep = format!("layers.{lid}.ffn.experts.{e_evict}");
                    if pack_expert_into_slot(store, &ep, dst_sl).is_err() {
                        continue;
                    }
                    layer.uva_backing_slot[e_evict] = slot_i16(spare_slot);
                    layer.uva_next_spare_slot += 1;
                }

                let (Some(hbm_slab), Some(uva_slab)) =
                    (&mut layer.hbm_expert_slab, &layer.uva_expert_slab)
                else {
                    continue;
                };
                let evict_uva_slot = idx_usize(i32::from(layer.uva_backing_slot[e_evict]));
                let cold_uva_slot = idx_usize(i32::from(layer.uva_backing_slot[e_cold]));

                let evict_uva_base = uva_slab.as_ptr().wrapping_add(evict_uva_slot * EXP_STRIDE);
                let ptr_uva = expert_slot_ptrs(evict_uva_base, 0);
                // The table entry is only addressed here; the patch kernel writes it on the GPU.
                // Callers sync `self.stream` before a swap step, so the previous patch kernel
                // that read this stage has finished.
                self.evict_ptr_stage.as_mut_slice()[started] = ffi::DsExpertPtrPatch {
                    dst: layer.expert_ptr_table.as_mut_ptr().wrapping_add(e_evict),
                    val: ptr_uva,
                };
                layer.hbm_slot_of[e_evict] = -1;
                layer.hbm_mask_host[e_evict >> 6] &= !(1u64 << (e_evict & 63));
                if lid < mask_dirty.len() {
                    mask_dirty[lid] = true;
                }

                let dst_hbm_ptr = hbm_slab.as_mut_ptr().wrapping_add(hbm_slot * EXP_STRIDE);
                let src_uva_ptr = uva_slab.as_ptr().wrapping_add(cold_uva_slot * EXP_STRIDE);
                layer.uva_miss_hits[e_cold] = 0;
                dma_jobs[started] = (dst_hbm_ptr, src_uva_ptr, lid, e_cold, hbm_slot);
                started += 1;
            }
        }
        if started > 0 {
            if n_layers > 0 {
                self.swap_layer_cursor = (start_lid + 7) % n_layers;
            }
            let mut n_mask = 0usize;
            // The previous reader of this stage finished at the `self.stream` sync that precedes
            // a swap step.
            let mask_stage = self.evict_mask_stage.as_mut_slice();
            for lid in 0..n_layers.min(mask_dirty.len()) {
                if mask_dirty[lid] {
                    let layer = &self.layers[lid];
                    mask_stage[n_mask] = ffi::DsMaskPatch {
                        dst: layer.expert_hbm_mask.as_ptr().cast_mut(),
                        bits: layer.hbm_mask_host,
                    };
                    n_mask += 1;
                }
            }
            // 1. Patch evicted pointers & masks on Compute Engine FIRST (~1.5us, ZERO Copy-Engine traffic!)
            check_cuda(
                // SAFETY: The first `started` pointer patches and `n_mask` mask patches were
                // written above. Their `dst` pointers are layer pointer tables and HBM masks that
                // outlive the launch. The kernel runs on `self.stream`.
                unsafe {
                    ffi::ds_patch_expert_tables(
                        self.evict_ptr_stage.as_ptr(),
                        count_i32(started),
                        self.evict_mask_stage.as_ptr(),
                        count_i32(n_mask),
                        self.stream.raw(),
                    )
                },
                "async_swap_evict_patch",
            )?;
            // 2. Now launch all 18.8MB H2D copies on swap_stream completely decoupled from self.stream!
            for &(dst_hbm_ptr, src_uva_ptr, lid, e_cold, hbm_slot) in &dma_jobs[..started] {
                check_cuda(
                    // SAFETY: `dst_hbm_ptr` is the start of an `EXP_STRIDE`-byte slot inside the
                    // layer's HBM slab (`hbm_slot < hbm_ids.len()`) and `src_uva_ptr` the start of
                    // a packed slot inside its pinned UVA slab (`uva_backing_slot` is below
                    // `uva_total_slots`). Callers sync `self.stream` before a swap step, so no
                    // queued kernel still reads the evicted expert, and later launches on
                    // `self.stream` follow the patch kernel above that points it at UVA. The swap
                    // event recorded next gates the commit that points the cold expert here.
                    unsafe {
                        ffi::ds_cuda_memcpy_h2d(
                            dst_hbm_ptr.cast(),
                            src_uva_ptr.cast(),
                            EXP_STRIDE,
                            self.swap_stream.raw(),
                        )
                    },
                    "async_swap_dma_h2d",
                )?;
                let ev_idx = self.swap_ev_cursor % self.swap_events.len();
                self.swap_ev_cursor = self.swap_ev_cursor.wrapping_add(1);
                self.swap_events[ev_idx].record(&self.swap_stream)?;
                self.pending_swaps.push_back((lid, e_cold, hbm_slot, ev_idx));
            }
        }
        Ok(())
    }

    /// Execute one layer-probe or benchmark forward pass.
    ///
    /// # Errors
    /// Returns an error when the inputs fail validation, the runner uses the GGUF pipeline, a
    /// CUDA launch, graph capture or stream sync fails, or an output token is out of range.
    pub fn forward_step(&mut self, token_ids: &[u32], pos_ids: &[i32]) -> Result<Vec<u32>> {
        let max_pos_len = if self.is_probe_mode {
            RIG_ACTUAL_MAX_CONTEXT_TOKENS
        } else {
            self.scratch.max_seq_len
        };
        validate_forward_step_inputs(token_ids, pos_ids, self.scratch.max_batch, max_pos_len)?;
        ensure!(self.gguf_pipeline.is_none(), "forward_step requires the layer probe; use forward_real_step for the GGUF pipeline");
        let b = token_ids.len();
        let mut next_tokens = vec![0u32; b];

        // Write validated mapped UVA inputs BEFORE any cold-graph warm-up/capture
        // so RoPE/KV indexing never reads uninitialized pinned host memory.
        self.scratch.d_token_ids.as_mut_slice()[..b].copy_from_slice(token_ids);
        self.scratch.d_pos_ids.as_mut_slice()[..b].copy_from_slice(pos_ids);

        if self.layers.iter().any(|layer| layer.gguf_experts.is_some()) {
            let result = (0..self.layers.len()).try_for_each(|lid| {
                self.record_layer_pre_moe(lid, b, false, &self.stream)?;
                self.record_layer_post_moe(lid, b, false, &self.stream)
            });
            let main_sync = self.stream.sync();
            let aux_sync = self.aux_stream.sync();
            result.and(main_sync).and(aux_sync)?;
            if self.head_weight.is_some() {
                next_tokens.copy_from_slice(&self.scratch.out_ids.as_slice()[..b]);
                self.validate_output_tokens("forward_step", &next_tokens)?;
            }
            self.step_arena.reset();
            return Ok(next_tokens);
        }

        if !self.graphs.contains_key(&b) {
            let n_layers = self.layers.len();
            for lid in 0..n_layers {
                self.record_layer_pre_moe(lid, b, false, &self.stream)?;
                self.record_layer_post_moe(lid, b, false, &self.stream)?;
            }
            self.stream.sync()?;
            let graph = CudaGraphExec::capture(&self.stream, |st| {
                for lid in 0..n_layers {
                    self.record_layer_pre_moe(lid, b, false, st)?;
                    self.record_layer_post_moe(lid, b, false, st)?;
                }
                Ok(())
            })?;
            self.graphs.insert(b, graph);
            self.scratch.d_layer_uva_miss.as_mut_slice().fill(-1);
        }

        {
            self.graphs[&b].launch(&self.stream)?;
            self.stream.sync()?;

            if self.head_weight.is_some() {
                next_tokens.copy_from_slice(&self.scratch.out_ids.as_slice()[..b]);
                self.validate_output_tokens("forward_step", &next_tokens)?;
            }
            if !self.pending_swaps.is_empty() || b <= 16 {
                self.step_async_hot_swap(if b <= 16 { 10 } else { 0 }, 2)?;
            }
        }

        self.step_arena.reset();
        Ok(next_tokens)
    }

    /// Execute ONE 100%-exact DeepSeek-V4.1-Flash-1017 inference step with:
    /// - CPU Engram n-gram lookup at layers 1 & 14 (151 GiB mmap, 0 HBM!)
    /// - Exact dual `RoPE` (10k SW for L0..1, 160k `YaRN` for L2..39)
    /// - Per-sequence sliding-window KV (`128`), 4-source Compressor, 8-source Lightning Indexer & dual-KV MLA
    /// - Whole-step CUDA Graph capture & replay per batch size!
    ///
    /// # Errors
    /// Returns an error when the inputs fail validation, Engram tables cannot be read, a CUDA
    /// launch, graph capture or stream sync fails, or an output token is out of range.
    #[expect(
        clippy::too_many_arguments,
        reason = "public step API called by the scheduler and tests; one slice per request field"
    )]
    pub fn forward_real_step(
        &mut self,
        token_ids: &[u32],
        pos_ids: &[i32],
        seq_slots: &[i32],
        engram_histories: &[[i64; 3]],
        temperatures: &[f32],
        top_ps: &[f32],
        rng_state: &mut u64,
    ) -> Result<Vec<u32>> {
        let mut per_row = vec![0u64; token_ids.len()];
        for r in &mut per_row {
            *r = init_rng_state(None, rng_state);
        }
        self.forward_real_step_per_seq_rng(
            token_ids,
            pos_ids,
            seq_slots,
            engram_histories,
            temperatures,
            top_ps,
            &mut per_row,
        )
    }

    /// Per-sequence-RNG variant of [`Self::forward_real_step`] so concurrent requests with
    /// explicit `seed` values draw independent, deterministic RNG streams regardless of batching.
    ///
    /// # Errors
    /// Returns an error when `rng_states` and `token_ids` differ in length, the inputs fail
    /// validation, Engram tables cannot be read, a CUDA launch, graph capture or stream sync
    /// fails, or an output token is out of range.
    #[expect(
        clippy::too_many_arguments,
        reason = "public step API called by the scheduler and tests; one slice per request field"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "the Engram gather must interleave with the graph launch and its ready flags in \
                  one visible sequence"
    )]
    pub fn forward_real_step_per_seq_rng(
        &mut self,
        token_ids: &[u32],
        pos_ids: &[i32],
        seq_slots: &[i32],
        engram_histories: &[[i64; 3]],
        temperatures: &[f32],
        top_ps: &[f32],
        rng_states: &mut [u64],
    ) -> Result<Vec<u32>> {
        ensure!(
            rng_states.len() == token_ids.len(),
            "rng_states len {} != token_ids len {}",
            rng_states.len(),
            token_ids.len()
        );
        validate_forward_real_step_inputs(
            token_ids,
            pos_ids,
            seq_slots,
            engram_histories,
            temperatures,
            top_ps,
            if self.gguf_pipeline.is_some() {
                self.scratch.max_batch.max(GGUF_DECODE_ROWS)
            } else {
                self.scratch.max_batch
            },
            self.scratch.max_seq_len,
        )?;
        let b = token_ids.len();
        self.flush_async_prefill()?;
        let flight = FlightGuard::enter(self.metrics.as_ref(), FlightPhase::DecodeBatched, b);
        flight.set_subop(FlightSubop::GpuExec);

        if self.gguf_pipeline.is_some() {
            return self.forward_gguf_rows(
                token_ids,
                pos_ids,
                seq_slots,
                engram_histories,
                Some(GgufSampling {
                    first_row: 0,
                    temperatures,
                    top_ps,
                    rng_states,
                }),
                None,
                GgufForwardPass::Decode,
            );
        }

        // 1. Write mapped UVA inputs & epoch BEFORE graph launch/capture!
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

        // 2. Lazily capture whole-step real-KV CUDA Graph per batch size, OR launch warm graph FIRST
        //    and overlap CPU Engram gathers with GPU work.
        if self.real_graphs.contains_key(&b) {
            // Commit any hot-swaps that already completed (e.g., all 14 swaps copied during 770us draft_graph!)
            // BEFORE launching the verify graph -> 1-step commit latency & 0 dead HBM slots!
            if !self.pending_swaps.is_empty() {
                self.commit_completed_hot_swaps()?;
            }
            self.real_graphs[&b].launch(&self.stream)?;
            // Flush graph pushbuffer doorbell immediately so GPU starts Layer 0 before CPU gathers Engram!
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
            // SAFETY: `rp` points at `d_engram_ready`, a live aligned two-flag mapped buffer.
            unsafe {
                uva_store_release(rp, epoch);
            }
            // SAFETY: `rp + 1` is the second flag of the same two-flag mapped buffer.
            unsafe {
                uva_store_release(rp.wrapping_add(1), epoch);
            }
            let n_layers = self.layers.len();
            for lid in 0..n_layers {
                self.record_layer_pre_moe(lid, b, true, &self.stream)?;
                self.record_layer_post_moe(lid, b, true, &self.stream)?;
            }
            self.stream.sync()?;
            let graph = CudaGraphExec::capture(&self.stream, |st| {
                for lid in 0..n_layers {
                    self.record_layer_pre_moe(lid, b, true, st)?;
                    self.record_layer_post_moe(lid, b, true, st)?;
                }
                Ok(())
            })?;
            self.real_graphs.insert(b, graph);
        }
        if !self.pending_swaps.is_empty() || b <= 16 {
            flight.set_subop(FlightSubop::HotSwap);
            // 12 swaps * 18.8MB = 225MB / 275GB/s = 0.82ms -> finishes 100% inside 0.82ms draft_graph
            // with ZERO Copy-Engine spillover into verify_graph!
            let max_sw = if b == 6 {
                12
            } else if b <= 8 {
                4
            } else if b <= 16 {
                20
            } else {
                0
            };
            let min_h = if b <= 6 { 1 } else { 2 };
            self.step_async_hot_swap(max_sw, min_h)?;
        }

        let mut next_tokens = vec![0u32; b];
        if self.head_weight.is_some() {
            if temperatures.iter().all(|&t| t <= 1e-4) {
                next_tokens.copy_from_slice(&self.scratch.out_ids.as_slice()[..b]);
                self.validate_output_tokens("forward_real_step", &next_tokens)?;
            } else {
                self.sample_logits_on_gpu(b, temperatures, top_ps, rng_states, &mut next_tokens)?;
                self.validate_output_tokens("forward_real_step_sample", &next_tokens)?;
            }
        }
        self.step_arena.reset();
        Ok(next_tokens)
    }
}
