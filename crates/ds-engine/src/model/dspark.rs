use super::*;

impl Gb300ModelRunner {
    /// Seed `DSpark` MTP sliding-window KV caches for `n_tokens` accepted backbone positions.
    pub fn dspark_seed_kv(&mut self, seq_slot: i32, start_pos: i32, n_tokens: usize) -> Result<()> {
        if self.dspark.is_none() || n_tokens == 0 {
            return Ok(());
        }
        {
            let dsp = self.dspark.as_mut().unwrap();
            let pos_sl = dsp.d_seed_pos.as_mut_slice();
            let slot_sl = dsp.d_seed_slots.as_mut_slice();
            for i in 0..n_tokens {
                pos_sl[i] = start_pos + i as i32;
                slot_sl[i] = seq_slot;
            }
        }
        let has_graph = self.dspark.as_ref().unwrap().seed_graphs.contains_key(&n_tokens);
        if has_graph {
            self.dspark.as_ref().unwrap().seed_graphs[&n_tokens].launch(&self.stream)?;
        } else {
            self.record_dspark_seed(n_tokens, &self.stream)?;
            self.stream.sync()?;
            let graph = CudaGraphExec::capture(&self.stream, |st| {
                self.record_dspark_seed(n_tokens, st)
            })?;
            self.dspark.as_mut().unwrap().seed_graphs.insert(n_tokens, graph);
        }
        Ok(())
    }

    /// Record the complete B=5 DSpark-5 draft graph (3 MTP layers + LM head + `k_steps` Markov steps).
    fn record_dspark_draft(&self, probabilistic: bool, k_steps: usize, stream: &CudaStream) -> Result<()> {
        let Some(ref dsp) = self.dspark else {
            return Ok(());
        };
        let b = ds41::DSPARK_BLOCK_SIZE; // 5
        let d = ds41::HIDDEN_SIZE as i32;
        let hc = ds41::HC_MULT as i32;
        let s = stream.raw();
        let h_a = self.scratch.h_hc.as_ptr().cast_mut();
        let h_b = self.scratch.h_hc_alt.as_ptr().cast_mut();
        let pm_a = self.scratch.pre_mix.as_ptr().cast_mut();
        let pm_b = self.scratch.next_pre_mix.as_ptr().cast_mut();
        let qr_kv_stride = (ds41::Q_LORA_RANK + ds41::HEAD_DIM) as i32;
        let rope_ptr = self.rope_cos_sin_sw.as_ptr();

        check_cuda(
            unsafe {
                ffi::ds_cuda_memcpy_d2d(
                    pm_a.cast(),
                    self.scratch.d_init_pre.as_ptr().cast(),
                    b * ds41::HC_MULT * 4,
                    s,
                )
            },
            "dspark_init_pre_mix",
        )?;
        if let Some(ref embed) = self.embed_weight {
            check_cuda(
                unsafe {
                    ffi::ds_embed_expand_hc_bf16(
                        dsp.d_draft_tids.as_ptr(),
                        embed.as_ptr(),
                        h_a,
                        b as i32,
                        d,
                        hc,
                        s,
                    )
                },
                "dspark_embed_expand",
            )?;
        }
        check_cuda(
            unsafe {
                ffi::ds_build_dspark_topk_idxs(
                    dsp.d_start_pos.as_ptr(),
                    dsp.d_topk_idxs.as_ptr().cast_mut(),
                    ds41::SLIDING_WINDOW as i32,
                    WINDOW_RING_CAP as i32,
                    b as i32,
                    s,
                )
            },
            "dspark_topk_idxs",
        )?;

        // Initial hc_pre + attn_norm + MXFP8 quant for mtp.0 (layers 1 & 2 are cross-layer fused!)
        check_cuda(
            unsafe {
                ffi::ds_hc_pre_rmsnorm_mxfp8_bf16(
                    h_a,
                    pm_a,
                    dsp.layers[0].attn_norm.as_ptr(),
                    self.scratch.h_norm.as_ptr().cast_mut(),
                    b as i32,
                    d,
                    hc,
                    ds41::RMS_NORM_EPS,
                    s,
                )
            },
            "dspark_l0_pre_attn_norm",
        )?;

        for (m_lid, layer) in dsp.layers.iter().enumerate() {
            let win_off = m_lid * self.scratch.max_batch * WINDOW_RING_CAP * ds41::HEAD_DIM;
            let mega_lid = (ds41::NUM_HIDDEN_LAYERS + m_lid) as i32;

            check_cuda(
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                        layer.wq_a_kv.weight.as_ptr(),
                        layer.wq_a_kv.scale_swizzled.as_ptr(),
                        self.scratch.qr.as_ptr().cast_mut(),
                        b as i32,
                        layer.wq_a_kv.n as i32,
                        layer.wq_a_kv.k as i32,
                        s,
                    )
                },
                "dspark_wq_a_kv",
            )?;
            self.ev_fork_attn.record(stream)?;
            self.ev_fork_attn.wait_on(&self.aux_stream)?;
            check_cuda(
                unsafe {
                    ffi::ds_kv_norm_rope_write_strided_bf16(
                        self.scratch.qr.as_ptr().add(ds41::Q_LORA_RANK),
                        qr_kv_stride,
                        layer.kv_norm.as_ptr(),
                        rope_ptr,
                        dsp.d_draft_pos.as_ptr(),
                        dsp.self_kv.as_ptr().cast_mut(),
                        std::ptr::null_mut(),
                        b as i32,
                        ds41::HEAD_DIM as i32,
                        ds41::QK_ROPE_HEAD_DIM as i32,
                        ds41::RMS_NORM_EPS,
                        self.aux_stream.raw(),
                    )
                },
                "dspark_self_kv_aux",
            )?;
            self.ev_join_kv.record(&self.aux_stream)?;

            check_cuda(
                unsafe {
                    ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
                        self.scratch.qr.as_ptr(),
                        qr_kv_stride,
                        layer.q_norm.as_ptr(),
                        layer.wq_b.weight.as_ptr(),
                        layer.wq_b.scale_swizzled.as_ptr(),
                        self.scratch.q.as_ptr().cast_mut(),
                        b as i32,
                        layer.wq_b.n as i32,
                        layer.wq_b.k as i32,
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "dspark_q_norm_wq_b",
            )?;

            self.ev_join_kv.wait_on(stream)?;
            self.ev_fork_shared.record(stream)?;
            self.ev_fork_shared.wait_on(&self.aux_stream)?;
            check_cuda(
                unsafe {
                    ffi::ds_sparse_mla_attn_rope_dual_mxfp8(
                        self.scratch.q.as_ptr(),
                        dsp.window_kv.as_ptr().add(win_off),
                        dsp.self_kv.as_ptr(),
                        dsp.d_draft_slots.as_ptr(),
                        layer.attn_sink.as_ptr(),
                        dsp.d_topk_idxs.as_ptr(),
                        rope_ptr,
                        dsp.d_draft_pos.as_ptr(),
                        b as i32,
                        ds41::NUM_ATTENTION_HEADS as i32,
                        ds41::HEAD_DIM as i32,
                        ds41::QK_ROPE_HEAD_DIM as i32,
                        ds41::O_GROUPS as i32,
                        WINDOW_RING_CAP as i32,
                        0, // comp_kv_seq = dsp.self_kv directly!
                        (ds41::SLIDING_WINDOW + b) as i32,
                        (ds41::HEAD_DIM as f32).sqrt().recip(),
                        s,
                    )
                },
                "dspark_mla",
            )?;
            check_cuda(
                unsafe {
                    ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                        h_a,
                        layer.hc_attn_fn.as_ptr(),
                        layer.hc_attn_scale.as_ptr(),
                        layer.hc_attn_base.as_ptr(),
                        pm_b,
                        self.scratch.post_mix.as_ptr().cast_mut(),
                        self.scratch.comb_mix.as_ptr().cast_mut(),
                        mega_lid,
                        b as i32,
                        ds41::RMS_NORM_EPS,
                        ds41::HC_EPS,
                        self.aux_stream.raw(),
                    )
                },
                "dspark_hc_attn_aux",
            )?;
            self.ev_join_attn.record(&self.aux_stream)?;

            check_cuda(
                unsafe {
                    ffi::ds_cublaslt_grouped_wo_a_mxfp8_prequant(
                        layer.wo_a.weight.as_ptr(),
                        layer.wo_a.scale_swizzled.as_ptr(),
                        self.scratch.o_lora.as_ptr().cast_mut(),
                        b as i32,
                        ds41::O_GROUPS as i32,
                        ds41::O_LORA_RANK as i32,
                        (ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM / ds41::O_GROUPS) as i32,
                        s,
                    )
                },
                "dspark_wo_a",
            )?;
            check_cuda(
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16(
                        self.scratch.o_lora.as_ptr(),
                        layer.wo_b.weight.as_ptr(),
                        layer.wo_b.scale_swizzled.as_ptr(),
                        self.scratch.sub_out.as_ptr().cast_mut(),
                        b as i32,
                        layer.wo_b.n as i32,
                        layer.wo_b.k as i32,
                        s,
                    )
                },
                "dspark_wo_b",
            )?;
            self.ev_join_attn.wait_on(stream)?;

            // Fused hc_post_attn + hc_pre_ffn_norm (+ write moe_f16 + act_fp8_aux for shared_w13_aux!)
            check_cuda(
                unsafe {
                    ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                        self.scratch.sub_out.as_ptr(),
                        std::ptr::null_mut(),
                        h_a,
                        self.scratch.post_mix.as_ptr(),
                        self.scratch.comb_mix.as_ptr(),
                        h_b,
                        pm_b,
                        layer.ffn_norm.as_ptr(),
                        self.scratch.h_norm.as_ptr().cast_mut(),
                        b as i32,
                        0,
                        0,
                        3, // write moe_f16 + act_fp8_aux!
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "dspark_hc_post_attn_pre_ffn",
            )?;
            self.ev_fork_shared.record(stream)?;
            self.ev_fork_shared.wait_on(&self.aux_stream)?;

            // Shared expert (zero act_quant!) + hc_ffn_mixes on aux_stream || 128-expert top-3 MoE on main stream
            check_cuda(
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                        layer.shared_w13.weight.as_ptr(),
                        layer.shared_w13.scale_swizzled.as_ptr(),
                        self.scratch.ffn_gate.as_ptr().cast_mut(),
                        b as i32,
                        layer.shared_w13.n as i32,
                        layer.shared_w13.k as i32,
                        self.aux_stream.raw(),
                    )
                },
                "dspark_shared_w13_aux",
            )?;
            check_cuda(
                unsafe {
                    ffi::ds_swiglu_stacked_mxfp8_aux(
                        self.scratch.ffn_gate.as_ptr(),
                        b as i32,
                        ds41::MOE_INTERMEDIATE_SIZE as i32,
                        ds41::SWIGLU_LIMIT,
                        self.aux_stream.raw(),
                    )
                },
                "dspark_shared_swiglu_aux",
            )?;
            check_cuda(
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                        layer.shared_w2.weight.as_ptr(),
                        layer.shared_w2.scale_swizzled.as_ptr(),
                        self.scratch.sub_out.as_ptr().cast_mut(),
                        b as i32,
                        layer.shared_w2.n as i32,
                        layer.shared_w2.k as i32,
                        self.aux_stream.raw(),
                    )
                },
                "dspark_shared_w2_aux",
            )?;
            check_cuda(
                unsafe {
                    ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                        h_b,
                        layer.hc_ffn_fn.as_ptr(),
                        layer.hc_ffn_scale.as_ptr(),
                        layer.hc_ffn_base.as_ptr(),
                        pm_a,
                        self.scratch.post_mix.as_ptr().cast_mut(),
                        self.scratch.comb_mix.as_ptr().cast_mut(),
                        mega_lid,
                        b as i32,
                        ds41::RMS_NORM_EPS,
                        ds41::HC_EPS,
                        self.aux_stream.raw(),
                    )
                },
                "dspark_hc_ffn_aux",
            )?;
            self.ev_join_ffn.record(&self.aux_stream)?;

            check_cuda(
                unsafe {
                    ffi::ds_dspark_router_megakernel(
                        self.scratch.h_norm.as_ptr(),
                        layer.gate_weight.as_ptr(),
                        layer.gate_bias.as_ptr(),
                        layer.expert_ptr_table.as_ptr(),
                        self.scratch.gate_logits.as_ptr().cast_mut(),
                        self.scratch.moe_weights.as_ptr().cast_mut(),
                        self.scratch.moe_indices.as_ptr().cast_mut(),
                        self.scratch.moe_group_ws.as_ptr().cast_mut(),
                        mega_lid,
                        b as i32,
                        ds41::ROUTED_SCALING_FACTOR,
                        s,
                    )
                },
                "dspark_router_megakernel",
            )?;
            check_cuda(
                unsafe {
                    ffi::ds_moe_grouped_mxfp4_forward(
                        std::ptr::null(), // moe_f16 already written!
                        layer.expert_ptr_table.as_ptr(),
                        std::ptr::null(), // group_ws already built by dspark_router_megakernel!
                        self.scratch.moe_weights.as_ptr(),
                        self.scratch.moe_act.as_ptr().cast_mut(),
                        std::ptr::null_mut(), // zero-atomic deterministic direct partials!
                        self.scratch.moe_w2_partial_f32.as_ptr().cast_mut(),
                        self.scratch.moe_group_ws.as_ptr().cast_mut(),
                        std::ptr::null_mut(),
                        b as i32,
                        ds41::DSPARK_NUM_EXPERTS_PER_TOK as i32,
                        ds41::DSPARK_N_ROUTED_EXPERTS as i32,
                        d,
                        ds41::MOE_INTERMEDIATE_SIZE as i32,
                        ds41::SWIGLU_LIMIT,
                        s,
                    )
                },
                "dspark_moe_forward",
            )?;
            self.ev_join_ffn.wait_on(stream)?;

            let is_last = m_lid + 1 == dsp.layers.len();
            let norm_w = if is_last {
                dsp.final_norm.as_ptr()
            } else {
                dsp.layers[m_lid + 1].attn_norm.as_ptr()
            };
            let out_extra = if is_last { 0 } else { 2 };
            check_cuda(
                unsafe {
                    ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                        self.scratch.sub_out.as_ptr(),
                        self.scratch.moe_w2_partial_f32.as_ptr().cast_mut(),
                        h_b,
                        self.scratch.post_mix.as_ptr(),
                        self.scratch.comb_mix.as_ptr(),
                        h_a,
                        pm_a,
                        norm_w,
                        self.scratch.h_norm.as_ptr().cast_mut(),
                        b as i32,
                        2,
                        ds41::DSPARK_NUM_EXPERTS_PER_TOK as i32,
                        out_extra,
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "dspark_hc_post_ffn_pre_next",
            )?;
        }

        if let Some(ref head) = self.head_weight {
            let logits_dst = if probabilistic {
                dsp.draft_logits.as_ptr().cast_mut()
            } else {
                self.scratch.logits.as_ptr().cast_mut()
            };
            check_cuda(
                unsafe {
                    ffi::ds_cublaslt_bf16_gemm_f32(
                        self.scratch.h_norm.as_ptr(),
                        head.as_ptr(),
                        logits_dst,
                        b as i32,
                        ds41::VOCAB_SIZE as i32,
                        d,
                        s,
                    )
                },
                "dspark_lm_head",
            )?;
            for i in 0..k_steps.min(b) {
                if probabilistic {
                    check_cuda(
                        unsafe {
                            ffi::ds_dspark_markov_add_sample_save_meta_f32(
                                logits_dst.add(i * ds41::VOCAB_SIZE),
                                dsp.markov_embed.as_ptr(),
                                dsp.markov_head.as_ptr(),
                                dsp.d_out_ids.as_ptr().add(i),
                                dsp.d_prob_temp.as_ptr(),
                                dsp.d_prob_top_p.as_ptr(),
                                dsp.d_prob_rng_u.as_ptr().add(i),
                                dsp.d_out_ids.as_ptr().cast_mut().add(i + 1),
                                ds41::VOCAB_SIZE as i32,
                                ds41::DSPARK_MARKOV_RANK as i32,
                                (6 + i) as i32,
                                s,
                            )
                        },
                        "dspark_markov_prob_step",
                    )?;
                } else {
                    check_cuda(
                        unsafe {
                            ffi::ds_dspark_markov_add_argmax_f32(
                                logits_dst.add(i * ds41::VOCAB_SIZE),
                                dsp.markov_embed.as_ptr(),
                                dsp.markov_head.as_ptr(),
                                dsp.d_out_ids.as_ptr().add(i),
                                dsp.d_out_ids.as_ptr().cast_mut().add(i + 1),
                                ds41::VOCAB_SIZE as i32,
                                ds41::DSPARK_MARKOV_RANK as i32,
                                s,
                            )
                        },
                        "dspark_markov_step",
                    )?;
                }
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
            unsafe {
                ffi::ds_sample_top_p_f32(
                    self.scratch.logits.as_ptr(),
                    self.scratch.d_sample_temps.as_ptr(),
                    self.scratch.d_sample_top_ps.as_ptr(),
                    self.scratch.d_sample_rng_u.as_ptr(),
                    self.scratch.out_ids.as_mut_ptr(),
                    b as i32,
                    ds41::VOCAB_SIZE as i32,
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
        if out_ids.iter().all(|&t| (t as usize) < vocab) {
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
            if (tok as usize) >= vocab {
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

    /// Generate 5 draft tokens in ONE parallel B=5 DSpark-5 CUDA graph launch!
    pub fn dspark_draft_5(
        &mut self,
        seq_slot: i32,
        start_pos: i32,
        first_tok: u32,
    ) -> Result<[u32; 5]> {
        ensure!(
            (first_tok as usize) < ds41::VOCAB_SIZE,
            "dspark_draft_5 first_tok ({first_tok:#x}) out of vocab bounds [0, {})",
            ds41::VOCAB_SIZE
        );
        {
            let dsp = self.dspark.as_mut().context("dspark not loaded")?;
            let tids = dsp.d_draft_tids.as_mut_slice();
            tids[0] = first_tok;
            for i in 1..5 {
                tids[i] = ds41::DSPARK_NOISE_TOKEN_ID;
            }
            let pos = dsp.d_draft_pos.as_mut_slice();
            let slots = dsp.d_draft_slots.as_mut_slice();
            for i in 0..5 {
                pos[i] = start_pos + 1 + i as i32;
                slots[i] = seq_slot;
            }
            dsp.d_start_pos.as_mut_slice()[0] = start_pos;
            dsp.d_out_ids.as_mut_slice()[0] = first_tok;
        }
        let has_graph = self.dspark.as_ref().unwrap().draft_graph.is_some();
        if has_graph {
            self.dspark
                .as_ref()
                .unwrap()
                .draft_graph
                .as_ref()
                .unwrap()
                .launch(&self.stream)?;
            self.stream.sync()?;
        } else {
            self.record_dspark_draft(false, 5, &self.stream)?;
            self.stream.sync()?;
            let graph = CudaGraphExec::capture(&self.stream, |st| self.record_dspark_draft(false, 5, st))?;
            self.dspark.as_mut().unwrap().draft_graph = Some(graph);
        }
        let draft = {
            let out = self.dspark.as_ref().unwrap().d_out_ids.as_slice();
            [out[1], out[2], out[3], out[4], out[5]]
        };
        self.validate_output_tokens("dspark_draft_5", &draft)?;
        Ok(draft)
    }

    /// Generate 5 probabilistic draft tokens (`J-M-Recipes` Card BR4) in ONE CUDA graph launch,
    /// leaving Markov-augmented `[5, vocab]` F32 draft logits in `dsp.draft_logits` for exact
    /// on-GPU speculative rejection sampling against the backbone target logits!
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
            (first_tok as usize) < ds41::VOCAB_SIZE,
            "dspark_draft_5_prob first_tok ({first_tok:#x}) out of vocab bounds [0, {})",
            ds41::VOCAB_SIZE
        );
        {
            let dsp = self.dspark.as_mut().context("dspark not loaded")?;
            let tids = dsp.d_draft_tids.as_mut_slice();
            tids[0] = first_tok;
            for i in 1..5 {
                tids[i] = ds41::DSPARK_NOISE_TOKEN_ID;
            }
            let pos = dsp.d_draft_pos.as_mut_slice();
            let slots = dsp.d_draft_slots.as_mut_slice();
            for i in 0..5 {
                pos[i] = start_pos + 1 + i as i32;
                slots[i] = seq_slot;
            }
            dsp.d_start_pos.as_mut_slice()[0] = start_pos;
            dsp.d_out_ids.as_mut_slice()[0] = first_tok;
            dsp.d_prob_temp.as_mut_slice()[0] = temperature;
            dsp.d_prob_top_p.as_mut_slice()[0] = top_p;
            let rng_u = dsp.d_prob_rng_u.as_mut_slice();
            for i in 0..5 {
                rng_u[i] = next_uniform_f32(rng_state);
            }
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        let ks = match k_steps {
            1 => 1,
            2 => 2,
            3 => 3,
            _ => 5,
        };
        let has_graph = {
            let dsp = self.dspark.as_ref().unwrap();
            match ks {
                1 => dsp.draft_prob_graph_k1.is_some(),
                2 => dsp.draft_prob_graph_k2.is_some(),
                3 => dsp.draft_prob_graph_k3.is_some(),
                _ => dsp.draft_prob_graph.is_some(),
            }
        };
        if has_graph {
            let dsp = self.dspark.as_ref().unwrap();
            let g = match ks {
                1 => dsp.draft_prob_graph_k1.as_ref().unwrap(),
                2 => dsp.draft_prob_graph_k2.as_ref().unwrap(),
                3 => dsp.draft_prob_graph_k3.as_ref().unwrap(),
                _ => dsp.draft_prob_graph.as_ref().unwrap(),
            };
            g.launch(&self.stream)?;
            if let Some(s_idx) = stash_batch_idx {
                let vocab = ds41::VOCAB_SIZE;
                let dst = unsafe {
                    dsp.draft_logits_batch.as_ptr().cast_mut().add(s_idx * k_steps * vocab)
                };
                check_cuda(
                    unsafe {
                        ffi::ds_cuda_memcpy_d2d(
                            dst.cast(),
                            dsp.draft_logits.as_ptr().cast(),
                            k_steps * vocab * std::mem::size_of::<f32>(),
                            self.stream.raw(),
                        )
                    },
                    "dspark_batch_save_draft_logits",
                )?;
                check_cuda(
                    unsafe {
                        ffi::ds_dspark_stash_draft_meta(
                            (12 + s_idx * k_steps) as i32,
                            k_steps as i32,
                            self.stream.raw(),
                        )
                    },
                    "dspark_stash_draft_meta",
                )?;
            }
            self.stream.sync()?;
        } else {
            self.record_dspark_draft(true, ks, &self.stream)?;
            self.stream.sync()?;
            let graph =
                CudaGraphExec::capture(&self.stream, |st| self.record_dspark_draft(true, ks, st))?;
            let dsp = self.dspark.as_mut().unwrap();
            match ks {
                1 => dsp.draft_prob_graph_k1 = Some(graph),
                2 => dsp.draft_prob_graph_k2 = Some(graph),
                3 => dsp.draft_prob_graph_k3 = Some(graph),
                _ => dsp.draft_prob_graph = Some(graph),
            }
            if let Some(s_idx) = stash_batch_idx {
                let dsp = self.dspark.as_ref().unwrap();
                let vocab = ds41::VOCAB_SIZE;
                let dst = unsafe {
                    dsp.draft_logits_batch.as_ptr().cast_mut().add(s_idx * k_steps * vocab)
                };
                check_cuda(
                    unsafe {
                        ffi::ds_cuda_memcpy_d2d(
                            dst.cast(),
                            dsp.draft_logits.as_ptr().cast(),
                            k_steps * vocab * std::mem::size_of::<f32>(),
                            self.stream.raw(),
                        )
                    },
                    "dspark_batch_save_draft_logits",
                )?;
                check_cuda(
                    unsafe {
                        ffi::ds_dspark_stash_draft_meta(
                            (12 + s_idx * k_steps) as i32,
                            k_steps as i32,
                            self.stream.raw(),
                        )
                    },
                    "dspark_stash_draft_meta",
                )?;
                self.stream.sync()?;
            }
        }
        let draft = {
            let out = self.dspark.as_ref().unwrap().d_out_ids.as_slice();
            [out[1], out[2], out[3], out[4], out[5]]
        };
        self.validate_output_tokens("dspark_draft_5_prob", &draft[..k_steps.min(5)])?;
        Ok(draft)
    }

}
