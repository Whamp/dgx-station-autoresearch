//! Capture CUDA graphs at startup and while idle, and profile a layer.

use super::{
    Context, IdleWarmupTask, Instant, Result, RigModelRunner, check_cuda, ds41, ffi,
};
use crate::nums::{count_i32, size_f32, size_f64};

impl RigModelRunner {
    /// Fast boot warmup: capture ONLY the critical-path `B=1` + `DSpark` `draft`/`B=6` graphs
    /// (~0.3s with disk-cached cuBLASLt!), and enqueue all remaining batch/prefill graphs to warm
    /// incrementally on idle scheduler ticks *after* the HTTP server is already serving traffic!
    ///
    /// # Errors
    ///
    /// Returns an error when a warmup forward step, draft step or stream operation fails.
    pub fn warmup_real_b1(&mut self) -> Result<()> {
        let pad = self
            .engram_hasher
            .as_ref()
            .map_or(2, |h| h.pad_compressed_id());
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let max_b = self.scratch.max_batch.min(16);
        self.in_warmup = true;
        let warmup_res: Result<()> = (|| {
            // Native graphs launch eagerly once before capture. Complete both
            // passes before accepting requests so graph instantiation cannot
            // stall the first decode step.
            let warmup_passes = if self.gguf_pipeline.is_some() { 2 } else { 1 };
            for _ in 0..warmup_passes {
                let _ = self.forward_real_step(
                    &[ds41::BOS_TOKEN_ID],
                    &[0],
                    &[0],
                    &[[pad, pad, pad]],
                    &[0.0],
                    &[1.0],
                    &mut rng,
                )?;
            }
            if self.dspark.is_some() && max_b >= 6 {
                if self.gguf_pipeline.is_none() {
                    self.dspark_seed_kv(0, 0, 1)?;
                    self.dspark_seed_kv(0, 0, 6)?;
                }
                let _ = self.dspark_draft_5(0, 0, ds41::BOS_TOKEN_ID)?;
                let rows = self
                    .dspark
                    .as_ref()
                    .context("DSpark state missing during warmup")?
                    .greedy_proposals
                    + 1;
                for _ in 0..warmup_passes {
                    let _ = self.forward_real_step(
                        &[ds41::BOS_TOKEN_ID; 6][..rows],
                        &[1, 2, 3, 4, 5, 6][..rows],
                        &[0; 6][..rows],
                        &[[pad, pad, pad]; 6][..rows],
                        &[0.0; 6][..rows],
                        &[1.0; 6][..rows],
                        &mut rng,
                    )?;
                }
            }
            Ok(())
        })();
        self.in_warmup = false;
        warmup_res?;
        self.reset_slot_prefix_blocks(0);

        if self.gguf_pipeline.is_some() {
            // The first admitted sequence starts at position zero and overwrites its KV.
            return Ok(());
        }

        // Queue remaining CUDA graphs & prefill strip cuBLASLt shapes for post-boot idle warming!
        self.idle_warmup_queue.clear();
        if self.dspark.is_some() {
            let seeds = [2usize, 3, 4, 5, 8, 16].into_iter().filter(|&sb| sb <= max_b);
            self.idle_warmup_queue.extend(seeds.map(IdleWarmupTask::DsparkSeed));
        }
        let decode = [12usize, 15, 16, 8, 2, 3, 4, 5, 7, 9, 10, 11, 13, 14]
            .into_iter()
            .filter(|wb| *wb <= max_b && !self.real_graphs.contains_key(wb));
        self.idle_warmup_queue.extend(decode.map(IdleWarmupTask::DecodeGraph));
        let prefill = [1usize, 2, 4, 8, 16].into_iter().filter(|&pb| pb <= max_b);
        self.idle_warmup_queue.extend(prefill.map(IdleWarmupTask::PrefillSmallGraph));
        if let Some(max_pm) = self.prefill_scratch.as_ref().map(|p| p.max_m) {
            for &pm in &[8192usize, 4096, 2048, 1024, 512, 256, 128, 64] {
                if pm <= max_pm {
                    self.idle_warmup_queue
                        .push_back(IdleWarmupTask::PrefillLargeStrip(pm));
                }
            }
        }

        self.stream.sync()?;
        if let Some(ref mut ps) = self.prefill_scratch {
            for bank in &mut ps.input_banks {
                bank.in_flight = false;
            }
            ps.input_bank_idx = 0;
            ps.prefetched_engram = None;
        }
        self.flush_pending_win_blocks()?;
        self.prefill_swap_tick = 0;
        self.scratch.d_layer_uva_miss.as_mut_slice().fill(-1);
        self.scratch.d_layer_used_mask.as_mut_slice().fill(0);
        for layer in &mut self.layers {
            layer.uva_miss_hits.fill(0);
            layer.expert_activity.fill(0);
            layer.expert_last_seen.fill(0);
        }
        if let Some(ref mut dsp) = self.dspark {
            for layer in &mut dsp.layers {
                layer.window_kv.zero_async(&self.stream)?;
            }
        }
        self.scratch.window_kv.zero_async(&self.stream)?;
        // Demand-paged mapped compress_kv / index_k are strictly write-before-read from pos=0.
        for buf in &mut self.scratch.comp_kv_state { buf.zero_async(&self.stream)?; }
        for buf in &mut self.scratch.comp_sc_state { buf.zero_async(&self.stream)?; }
        self.stream.sync()?;
        Ok(())
    }

    /// Whether deferred post-boot warmup work is still queued.
    #[inline]
    pub fn has_pending_idle_warmup(&self) -> bool {
        !self.idle_warmup_queue.is_empty()
    }

    /// Execute ONE deferred post-boot warmup item (~25-40 ms) while the scheduler is idle.
    /// Immediately preemptible between items when any HTTP request arrives.
    /// Returns `false` when the queue was already empty.
    ///
    /// # Errors
    ///
    /// Returns an error when the warmup step or the cleanup after it fails.
    pub fn warmup_next_idle_task(&mut self) -> Result<bool> {
        let Some(task) = self.idle_warmup_queue.pop_front() else {
            return Ok(false);
        };
        let pad = self
            .engram_hasher
            .as_ref()
            .map_or(2, |h| h.pad_compressed_id());
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        self.in_warmup = true;
        let res: Result<()> = match task {
            IdleWarmupTask::DsparkSeed(sb) => self.dspark_seed_kv(0, 0, sb),
            IdleWarmupTask::DecodeGraph(wb) => {
                if self.real_graphs.contains_key(&wb) {
                    Ok(())
                } else {
                    let tids = vec![ds41::BOS_TOKEN_ID; wb];
                    let pos: Vec<i32> = (0..count_i32(wb)).collect();
                    let slots = vec![0i32; wb];
                    let hists = vec![[pad, pad, pad]; wb];
                    let temps = vec![0.0f32; wb];
                    let top_ps = vec![1.0f32; wb];
                    self.forward_real_step(&tids, &pos, &slots, &hists, &temps, &top_ps, &mut rng)
                        .map(|_| ())
                }
            }
            IdleWarmupTask::PrefillSmallGraph(pb) => {
                if self.real_prefill_graphs.contains_key(&pb) {
                    Ok(())
                } else {
                    let tids = vec![ds41::BOS_TOKEN_ID; pb];
                    let pos: Vec<i32> = (0..count_i32(pb)).collect();
                    let slots = vec![0i32; pb];
                    let hists = vec![[pad, pad, pad]; pb];
                    self.forward_real_prefill_step(&tids, &pos, &slots, &hists)
                }
            }
            IdleWarmupTask::PrefillLargeStrip(pm) => {
                let tids = vec![ds41::BOS_TOKEN_ID; pm];
                self.forward_real_prefill_large(
                    0,
                    0,
                    &tids,
                    None,
                    [pad, pad, pad],
                    0.0,
                    1.0,
                    true,
                    pm,
                    None,
                    None,
                    &mut rng,
                )
                .map(|_| ())
            }
        };
        self.in_warmup = false;
        self.flush_async_prefill()?;
        self.reset_slot_prefix_blocks(0);
        self.scratch.d_layer_uva_miss.as_mut_slice().fill(-1);
        self.scratch.d_layer_used_mask.as_mut_slice().fill(0);
        res?;
        Ok(true)
    }

    /// Per-op microsecond breakdown of Layer 0 for exact bottleneck localization.
    ///
    /// # Errors
    ///
    /// Returns an error when the warmup step, a timed kernel or a stream synchronization fails.
    ///
    /// # Panics
    ///
    /// Panics if the step arena cannot hold `b` positions.
    #[expect(
        clippy::too_many_lines,
        reason = "a flat list of timed kernels; each entry is independent"
    )]
    pub fn profile_layer0(&mut self, b: usize) -> Result<Vec<(&'static str, f64)>> {
        let tids = vec![100u32; b];
        let pos = vec![64i32; b];
        // Warmup once
        let _ = self.forward_step(&tids, &pos)?;

        let d = count_i32(ds41::HIDDEN_SIZE);
        let hc = count_i32(ds41::HC_MULT);
        let rows = count_i32(b);
        let s = self.stream.raw();
        let layer = &self.layers[0];
        let iters = 20usize;

        let mut out = Vec::new();
        let pos_uva = self.step_arena.alloc_slice_copy(&pos).expect("arena");
        let mut win_idxs = self.step_arena.new_vec_with_capacity::<i32>(b * 8);
        for _ in 0..b {
            for t in 0..8 {
                win_idxs.push(t);
            }
        }

        macro_rules! time_op {
            ($label:expr, $body:expr) => {{
                self.stream.sync()?;
                let t0 = Instant::now();
                for _ in 0..iters {
                    // SAFETY: The forward step above succeeded, so `b` is within the runner's
                    // `max_batch` and every scratch buffer and layer 0 weight the kernel uses
                    // holds `b` rows. All launches are ordered on the runner stream.
                    check_cuda(unsafe { $body }, $label)?;
                }
                self.stream.sync()?;
                out.push(($label, t0.elapsed().as_secs_f64() * 1e6 / size_f64(iters)));
            }};
        }

        time_op!(
            "hc_attn_sinkhorn",
            ffi::ds_hc_mixes_sinkhorn_bf16(
                self.scratch.h_hc.as_ptr(),
                layer.hc_attn_fn.as_ptr(),
                layer.hc_attn_scale.as_ptr(),
                layer.hc_attn_base.as_ptr(),
                self.scratch.next_pre_mix.as_mut_ptr(),
                self.scratch.post_mix.as_mut_ptr(),
                self.scratch.comb_mix.as_mut_ptr(),
                rows,
                d,
                hc,
                count_i32(ds41::HC_SINKHORN_ITERS),
                ds41::RMS_NORM_EPS,
                ds41::HC_EPS,
                s,
            )
        );
        time_op!(
            "hc_pre",
            ffi::ds_hc_pre_bf16(
                self.scratch.h_hc.as_ptr(),
                self.scratch.pre_mix.as_ptr(),
                self.scratch.h_flat.as_mut_ptr(),
                rows,
                d,
                hc,
                s,
            )
        );
        time_op!(
            "rmsnorm",
            ffi::ds_rmsnorm_bf16(
                self.scratch.h_flat.as_ptr(),
                layer.attn_norm.as_ptr(),
                self.scratch.h_norm.as_mut_ptr(),
                rows,
                d,
                ds41::RMS_NORM_EPS,
                s,
            )
        );
        time_op!(
            "wq_a_kv_lt",
            layer.wq_a_kv.project(
                self.scratch.h_norm.as_ptr(),
                self.scratch.qr.as_mut_ptr(),
                rows,
                s,
            )
        );
        time_op!(
            "wq_b_lt",
            layer.wq_b.project_normalized(
                self.scratch.qr.as_ptr(),
                count_i32(ds41::Q_LORA_RANK + ds41::HEAD_DIM),
                layer.q_norm.as_ptr(),
                self.scratch.qr_norm.as_mut_ptr(),
                self.scratch.q.as_mut_ptr(),
                rows,
                ds41::RMS_NORM_EPS,
                None,
                s
            )
        );
        time_op!(
            "sparse_mla_8",
            ffi::ds_sparse_mla_attn_bf16(
                self.scratch.q.as_ptr(),
                self.scratch.window_kv.as_ptr(),
                layer.attn_sink.as_ptr(),
                win_idxs.as_ptr(),
                self.scratch.attn_out.as_mut_ptr(),
                rows,
                count_i32(ds41::NUM_ATTENTION_HEADS),
                count_i32(ds41::HEAD_DIM),
                8,
                size_f32(ds41::HEAD_DIM).sqrt().recip(),
                s,
            )
        );
        time_op!(
            "grouped_wo_a_lt",
            layer.wo_a.project_grouped(
                self.scratch.attn_out.as_ptr(),
                self.scratch.o_lora.as_mut_ptr(),
                rows,
                s,
            )
        );
        time_op!(
            "wo_b_lt",
            layer.wo_b.project(
                self.scratch.o_lora.as_ptr(),
                self.scratch.sub_out.as_mut_ptr(),
                rows,
                s,
            )
        );
        time_op!(
            "hc_post",
            ffi::ds_hc_post_bf16(
                self.scratch.sub_out.as_ptr(),
                self.scratch.h_hc.as_ptr(),
                self.scratch.post_mix.as_ptr(),
                self.scratch.comb_mix.as_ptr(),
                self.scratch.h_hc_alt.as_mut_ptr(),
                rows,
                d,
                hc,
                s,
            )
        );
        time_op!(
            "moe_gate_lt",
            ffi::ds_cublaslt_bf16_gemm_f32(
                self.scratch.h_norm.as_ptr(),
                layer.gate_weight.as_ptr(),
                self.scratch.gate_logits.as_mut_ptr(),
                rows,
                count_i32(ds41::N_ROUTED_EXPERTS),
                d,
                s,
            )
        );
        time_op!(
            "shared_w13_lt",
            layer.shared_w13.project(
                self.scratch.h_norm.as_ptr(),
                self.scratch.ffn_gate.as_mut_ptr(),
                rows,
                s,
            )
        );
        time_op!(
            "shared_swiglu",
            ffi::ds_swiglu_stacked_bf16(
                self.scratch.ffn_gate.as_ptr(),
                self.scratch.ffn_act.as_mut_ptr(),
                rows,
                count_i32(ds41::MOE_INTERMEDIATE_SIZE),
                ds41::SWIGLU_LIMIT,
                s,
            )
        );
        time_op!(
            "shared_w2_lt",
            layer.shared_w2.project(
                self.scratch.ffn_act.as_ptr(),
                self.scratch.sub_out.as_mut_ptr(),
                rows,
                s,
            )
        );
        if let Some(experts) = &layer.gguf_experts {
            self.stream.sync()?;
            let start = Instant::now();
            for _ in 0..iters {
                experts.run(
                    &self.scratch,
                    b,
                    ds41::NUM_EXPERTS_PER_TOK,
                    None,
                    None,
                    &self.stream,
                )?;
            }
            self.stream.sync()?;
            out.push((
                "moe_routed_gguf",
                start.elapsed().as_secs_f64() * 1e6 / size_f64(iters),
            ));
        } else {
            let n_loaded = count_i32(layer.n_routed_experts);
            time_op!(
                "moe_grouped_mxfp4",
                ffi::ds_moe_grouped_mxfp4_forward(
                    self.scratch.h_norm.as_ptr(),
                    layer.expert_ptr_table.as_ptr(),
                    self.scratch.moe_indices.as_ptr(),
                    self.scratch.moe_weights.as_ptr(),
                    self.scratch.moe_act.as_mut_ptr(),
                    self.scratch.sub_out_f32.as_mut_ptr(),
                    self.scratch.moe_w2_partial_f32.as_mut_ptr(),
                    self.scratch.moe_group_ws.as_mut_ptr(),
                    self.scratch.sub_out.as_mut_ptr(),
                    rows,
                    count_i32(ds41::NUM_EXPERTS_PER_TOK),
                    n_loaded,
                    d,
                    count_i32(ds41::MOE_INTERMEDIATE_SIZE),
                    ds41::SWIGLU_LIMIT,
                    s,
                )
            );
            drop(win_idxs);
            let _ = pos_uva;
            self.step_arena.reset();
        }

        Ok(out)
    }
}
