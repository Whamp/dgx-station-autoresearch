use super::*;
use crate::nums::{count_i32, count_u32, size_f64};

#[test]
fn draft_mxfp4_unpack_keeps_the_checkpoint_nibbles_and_scale() {
    let block = [
        127, 0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe, 0xef, 0xcd, 0xab, 0x89, 0x67,
        0x45, 0x23, 0x01,
    ];
    let mut weights = [0; 16];
    let mut scales = [0];
    unpack_mxfp4(&block, &mut weights, &mut scales);
    assert_eq!(scales, [127]);
    for i in 0..32 {
        let ggml_nibble = (block[1 + i % 16] >> (4 * (i / 16))) & 15;
        let cuda_nibble = (weights[i / 2] >> (4 * (i % 2))) & 15;
        assert_eq!(ggml_nibble, cuda_nibble);
    }
}

#[test]
fn maya_checkpoint_reads_norm_and_q6k_engram_without_cuda() -> Result<()> {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(ds_config::DEFAULT_MODEL_DIR);
    if !dir.exists() {
        return Ok(());
    }
    let store = GgufWeightStore::open(dir, ds_config::hw::DEFAULT_HOT_EXPERTS_PER_LAYER)?;
    let norm = bf16_values(&store, "norm.weight")?;
    ensure!(norm.len() == ds41::HIDDEN_SIZE);
    ensure!(norm.iter().all(|&bits| bf16::from_bits(bits).is_finite()));

    let hasher = EngramHasher::from_model_dir(store.model_dir())?;
    let tables = EngramTables::from_store(&store)?;
    let token = [ds41::BOS_TOKEN_ID];
    let histories = [[hasher.pad_compressed_id(); 3]];
    let mut values = vec![bf16::ZERO; ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM];
    for (layer, table) in tables.tables.iter().enumerate() {
        ensure!(table.format() == ds_engram::EngramFormat::Q6K);
        hasher.hash_and_gather_table_bf16(layer, &token, &histories, table, &mut values)?;
        ensure!(values.iter().all(|x| x.is_finite()));
        ensure!(values.iter().any(|&x| x != bf16::ZERO));
    }
    Ok(())
}

#[test]
fn rig_layer_zero_probe_dispatches_native_experts() -> Result<()> {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(ds_config::DEFAULT_MODEL_DIR);
    let store = GgufWeightStore::open(dir, 12)?;
    let mut runner = RigModelRunner::load_single_layer_probe(&store, 1)?;
    let breakdown = runner.profile_layer0(1)?;
    ensure!(
        breakdown
            .iter()
            .any(|&(op, elapsed)| op == "moe_routed_gguf" && elapsed > 0.0)
    );
    Ok(())
}

#[test]
fn sample_batch_logits_keeps_per_request_temperature_and_top_p() {
    // 3 sequences in one batch sharing identical logits where token 2 is highest (1.0)
    // and tokens 0, 1, 3 are close behind (0.95).
    // Seq 0: greedy (temp=0.0) -> must ALWAYS pick token 2 even with stochastic batchmates.
    // Seq 1: narrow nucleus (temp=1.0, top_p=0.01) -> must ALWAYS pick token 2.
    // Seq 2: full stochastic (temp=1.0, top_p=1.0) -> must sample non-argmax tokens across draws.
    let vocab = 4usize;
    let row = [0.95f32, 0.95, 1.0, 0.95];
    let mut logits = Vec::with_capacity(3 * vocab);
    for _ in 0..3 {
        logits.extend_from_slice(&row);
    }
    let temps = [0.0f32, 1.0, 1.0];
    let top_ps = [1.0f32, 0.01, 1.0];

    let mut rng = 0x1234_5678_9ABC_DEF0u64;
    let mut seq2_saw_non_argmax = false;
    for _ in 0..64 {
        let toks = sample_batch_logits(&logits, vocab, &temps, &top_ps, &mut rng).unwrap();
        assert_eq!(toks[0], 2, "greedy sequence must not inherit batchmate temperature");
        assert_eq!(toks[1], 2, "top_p=0.01 must stay on highest-probability token");
        if toks[2] != 2 {
            seq2_saw_non_argmax = true;
        }
    }
    assert!(
        seq2_saw_non_argmax,
        "stochastic sequence with temp=1.0, top_p=1.0 should sample beyond argmax"
    );
}

#[test]
fn sample_top_p_honors_small_and_full_nucleus_boundaries() {
    // 1. With 256 equal logits (p = 1/256 ≈ 0.0039), top_p = 0.001 must keep only 1 token.
    let equal_256 = vec![0.0f32; 256];
    let mut rng = 0xCAFE_BABE_1234_5678u64;
    for _ in 0..64 {
        let tok = sample_top_p(&equal_256, 1.0, 0.001, &mut rng).unwrap();
        assert_eq!(tok, 0, "top_p=0.001 over 256 equal logits must keep only token 0");
    }

    // 2. With 512 equal logits, top_p = 1.0 must sample across the full distribution (>= 256 included).
    let equal_512 = vec![0.0f32; 512];
    let mut saw_upper_half = false;
    let mut saw_lower_half = false;
    for _ in 0..128 {
        let tok = sample_top_p(&equal_512, 1.0, 1.0, &mut rng).unwrap();
        if tok >= 256 {
            saw_upper_half = true;
        } else {
            saw_lower_half = true;
        }
    }
    assert!(
        saw_lower_half && saw_upper_half,
        "top_p=1.0 over 512 equal logits must not truncate at 256 candidates"
    );
}

#[test]
fn sample_batch_logits_rejects_all_non_finite_rows() {
    let mut rng = 0x1234u64;
    let all_nan = [f32::NAN; 4];
    assert!(sample_batch_logits(&all_nan, 4, &[0.0], &[1.0], &mut rng).is_err());
    assert!(sample_batch_logits(&all_nan, 4, &[1.0], &[0.9], &mut rng).is_err());
    let all_neg_inf = [f32::NEG_INFINITY; 4];
    assert!(sample_batch_logits(&all_neg_inf, 4, &[0.0], &[1.0], &mut rng).is_err());
    assert!(sample_batch_logits(&all_neg_inf, 4, &[1.0], &[1.0], &mut rng).is_err());
}

#[test]
fn seq_slot_reuse_write_before_read_invariants_hold_from_pos_zero() {
    // Mirrors the exact index formulas in ds_norm_rope.cu across two back-to-back sequences
    // reusing the same seq_slot (no buffer zeroing between sequences):
    // - window_kv: writes pos % 128, reads (pos - t) % 128 for t <= pos
    // - comp_kv_state (ratio=2): writes pos & 1; at odd pos reads slot 0
    // - compress_kv/index_k: writes pos / ratio when (pos + 1) % ratio == 0,
    //   reads 0..min((pos + 1) / ratio, max_comp_len)
    const WIN: usize = ds41::SLIDING_WINDOW;
    const MAX_COMP: usize = 4096;

    // Generation tags written by sequence 1 (tag=1) then reused by sequence 2 (tag=2).
    let mut win_tag = [0u8; WIN];
    let mut comp_state_tag = [0u8; 2];
    let mut comp_kv_r2_tag = vec![0u8; MAX_COMP];
    let mut comp_kv_r1_tag = vec![0u8; MAX_COMP];

    for (seq_tag, seq_len) in [(1u8, 300usize), (2u8, 260usize)] {
        for pos in 0..seq_len {
            // 1. Sliding window write-then-read
            win_tag[pos % WIN] = seq_tag;
            for t in 0..WIN {
                if t <= pos {
                    let ring_slot = (pos - t) % WIN;
                    assert_eq!(
                        win_tag[ring_slot], seq_tag,
                        "stale window_kv read at seq={seq_tag} pos={pos} t={t}"
                    );
                }
            }

            // 2. Compressor ratio=2 pair state + compressed KV write-then-read
            let pair_slot = pos & 1;
            comp_state_tag[pair_slot] = seq_tag;
            if pair_slot == 1 {
                assert_eq!(
                    comp_state_tag[0], seq_tag,
                    "stale comp_kv_state[0] read at seq={seq_tag} pos={pos}"
                );
            }
            if (pos + 1) % 2 == 0 {
                let comp_slot = pos / 2;
                if comp_slot < MAX_COMP {
                    comp_kv_r2_tag[comp_slot] = seq_tag;
                }
            }
            let comp_len_r2 = pos.div_ceil(2).min(MAX_COMP);
            for (c, &tag) in comp_kv_r2_tag.iter().enumerate().take(comp_len_r2) {
                assert_eq!(
                    tag, seq_tag,
                    "stale compress_kv(ratio=2) read at seq={seq_tag} pos={pos} c={c}"
                );
            }

            // 3. Compressor ratio=1 compressed KV write-then-read
            if pos < MAX_COMP {
                comp_kv_r1_tag[pos] = seq_tag;
            }
            let comp_len_r1 = (pos + 1).min(MAX_COMP);
            for (c, &tag) in comp_kv_r1_tag.iter().enumerate().take(comp_len_r1) {
                assert_eq!(
                    tag, seq_tag,
                    "stale compress_kv(ratio=1) read at seq={seq_tag} pos={pos} c={c}"
                );
            }
        }
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "one flat table of boundary cases reads best as a single test"
)]
fn runner_bounds_reject_invalid_n_tokens_seq_slot_and_pos_before_cuda() {
    // Boundary: n_tokens == 64 allowed when max_batch == 64; 0 and 65 rejected.
    let tids64 = vec![1u32; MAX_RUNNER_TOKENS];
    let pos64 = vec![0i32; MAX_RUNNER_TOKENS];
    let slots64: Vec<i32> = (0..count_i32(MAX_RUNNER_TOKENS)).collect();
    let hist64 = vec![[2i64; 3]; MAX_RUNNER_TOKENS];
    let temps64 = vec![0.0f32; MAX_RUNNER_TOKENS];
    let top_ps64 = vec![1.0f32; MAX_RUNNER_TOKENS];
    validate_forward_real_step_inputs(
        &tids64,
        &pos64,
        &slots64,
        &hist64,
        &temps64,
        &top_ps64,
        MAX_RUNNER_TOKENS,
        RIG_ACTUAL_MAX_CONTEXT_TOKENS,
    )
    .expect("n_tokens=64 with max_batch=64 must pass");
    validate_forward_step_inputs(
        &tids64,
        &pos64,
        MAX_RUNNER_TOKENS,
        RIG_ACTUAL_MAX_CONTEXT_TOKENS,
    )
    .expect("forward_step n_tokens=64 must pass");

    // n_tokens == 0 rejected
    assert!(
        validate_forward_real_step_inputs(
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            8,
            RIG_ACTUAL_MAX_CONTEXT_TOKENS,
        )
        .is_err()
    );
    assert!(validate_forward_step_inputs(&[], &[], 8, RIG_ACTUAL_MAX_CONTEXT_TOKENS).is_err());

    // n_tokens == 65 rejected even if max_batch >= 65
    let tids65 = vec![1u32; MAX_RUNNER_TOKENS + 1];
    let pos65 = vec![0i32; MAX_RUNNER_TOKENS + 1];
    let slots65: Vec<i32> = (0..=count_i32(MAX_RUNNER_TOKENS)).collect();
    let hist65 = vec![[2i64; 3]; MAX_RUNNER_TOKENS + 1];
    let temps65 = vec![0.0f32; MAX_RUNNER_TOKENS + 1];
    let top_ps65 = vec![1.0f32; MAX_RUNNER_TOKENS + 1];
    let err65 = validate_forward_real_step_inputs(
        &tids65,
        &pos65,
        &slots65,
        &hist65,
        &temps65,
        &top_ps65,
        128,
        RIG_ACTUAL_MAX_CONTEXT_TOKENS,
    )
    .unwrap_err();
    assert!(err65.to_string().contains("64"));
    assert!(
        validate_forward_step_inputs(&tids65, &pos65, 128, RIG_ACTUAL_MAX_CONTEXT_TOKENS)
            .is_err()
    );

    // n_tokens > max_batch rejected
    assert!(
        validate_forward_real_step_inputs(
            &[1, 2, 3],
            &[0, 0, 0],
            &[0, 1, 0],
            &[[2; 3]; 3],
            &[0.0; 3],
            &[1.0; 3],
            2,
            RIG_ACTUAL_MAX_CONTEXT_TOKENS,
        )
        .is_err()
    );

    // seq_slot < 0 or seq_slot >= max_batch rejected
    assert!(
        validate_forward_real_step_inputs(
            &[1],
            &[0],
            &[-1],
            &[[2; 3]],
            &[0.0],
            &[1.0],
            4,
            RIG_ACTUAL_MAX_CONTEXT_TOKENS,
        )
        .is_err()
    );
    assert!(
        validate_forward_real_step_inputs(
            &[1],
            &[0],
            &[4],
            &[[2; 3]],
            &[0.0],
            &[1.0],
            4,
            RIG_ACTUAL_MAX_CONTEXT_TOKENS,
        )
        .is_err()
    );

    // pos boundaries: 1_048_575 ok, 1_048_576 and -1 rejected
    validate_forward_real_step_inputs(
        &[1],
        &[count_i32(RIG_ACTUAL_MAX_CONTEXT_TOKENS - 1)],
        &[0],
        &[[2; 3]],
        &[0.0],
        &[1.0],
        4,
        RIG_ACTUAL_MAX_CONTEXT_TOKENS,
    )
    .expect("pos=1_048_575 must pass");
    assert!(
        validate_forward_real_step_inputs(
            &[1],
            &[count_i32(RIG_ACTUAL_MAX_CONTEXT_TOKENS)],
            &[0],
            &[[2; 3]],
            &[0.0],
            &[1.0],
            4,
            RIG_ACTUAL_MAX_CONTEXT_TOKENS,
        )
        .is_err()
    );
    assert!(
        validate_forward_real_step_inputs(
            &[1],
            &[-1],
            &[0],
            &[[2; 3]],
            &[0.0],
            &[1.0],
            4,
            RIG_ACTUAL_MAX_CONTEXT_TOKENS,
        )
        .is_err()
    );

    // token_id >= VOCAB_SIZE (including u32::MAX sentinel) rejected before CUDA
    for bad_tok in [count_u32(ds41::VOCAB_SIZE), u32::MAX] {
        assert!(
            validate_forward_step_inputs(&[bad_tok], &[0], 4, RIG_ACTUAL_MAX_CONTEXT_TOKENS,)
                .is_err()
        );
        assert!(
            validate_forward_real_step_inputs(
                &[bad_tok],
                &[0],
                &[0],
                &[[2; 3]],
                &[0.0],
                &[1.0],
                4,
                RIG_ACTUAL_MAX_CONTEXT_TOKENS,
            )
            .is_err()
        );
    }
}

#[test]
fn prefill_dspark_seed_window_skips_early_chunks_and_covers_tail_ring() {
    // Short prompt (<= 257 tokens): every chunk must seed DSpark.
    assert!(prefill_chunk_needs_dspark_seed(0, 16, 64, None));
    assert!(prefill_chunk_needs_dspark_seed(0, 16, 256, Some(255)));

    // Long 16,000-token prompt with default snapshot target = plen - 1 = 15,999:
    // tail ring covers [15,743 .. 16,000).
    let plen = 16_000;
    let target = Some(plen - 1);
    assert!(!prefill_chunk_needs_dspark_seed(0, 16, plen, target));
    assert!(!prefill_chunk_needs_dspark_seed(8_000, 16, plen, target));
    assert!(!prefill_chunk_needs_dspark_seed(15_712, 16, plen, target)); // ends 15_728 <= 15_743
    assert!(prefill_chunk_needs_dspark_seed(15_728, 16, plen, target)); // ends 15_744 > 15_743 (includes 15_743!)
    assert!(prefill_chunk_needs_dspark_seed(15_984, 16, plen, target)); // final chunk

    // Explicit earlier shared-prefix snapshot target at 4,096:
    // seeds [3,840 .. 4,096) in addition to final tail [15,743 .. 16,000).
    assert!(!prefill_chunk_needs_dspark_seed(3_824, 16, plen, Some(4_096)));
    assert!(prefill_chunk_needs_dspark_seed(3_840, 16, plen, Some(4_096)));
    assert!(prefill_chunk_needs_dspark_seed(4_080, 16, plen, Some(4_096)));
    assert!(!prefill_chunk_needs_dspark_seed(4_096, 16, plen, Some(4_096)));

    // WindowBlock capture predicate: skips unseeded early blocks, enables seeded tail blocks.
    assert!(!prefill_block_has_dspark_seed(128, plen, target, 0, false));
    assert!(!prefill_block_has_dspark_seed(15_744, plen, target, 0, false)); // starts 15_616 < 15_743
    assert!(prefill_block_has_dspark_seed(15_872, plen, target, 0, false)); // starts 15_744 >= 15_743
    // Unsynced partial cache hit spanning a block boundary must not capture stale mtp_window_kv.
    assert!(!prefill_block_has_dspark_seed(256, 300, Some(299), 150, false));
    assert!(prefill_block_has_dspark_seed(256, 300, Some(299), 150, true));
}

#[test]
#[ignore = "requires a 4K or 16K retrieval fixture and an idle four-GPU rig"]
#[expect(
    clippy::too_many_lines,
    reason = "one end-to-end rig scenario: serial prefill, pipelined prefill, then comparison"
)]
fn rig_four_chunk_prefill_matches_serial_logits() -> Result<()> {
    use ds_frontend::template::{ASSISTANT_TOKEN, BOS_TOKEN, THINK_END, USER_TOKEN};

    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let dir = root.join(ds_config::DEFAULT_MODEL_DIR);
    let store = Arc::new(GgufWeightStore::open(
        &dir,
        ds_config::hw::DEFAULT_HOT_EXPERTS_PER_LAYER,
    )?);
    let tokenizer = ds_frontend::DeepSeekTokenizer::from_model_dir(&dir)?;
    let fixture = std::fs::read_to_string(std::env::var("DS_GGUF_PREFILL_PARITY_FIXTURE")?)?;
    let prompt = format!("{BOS_TOKEN}{USER_TOKEN}{fixture}{ASSISTANT_TOKEN}{THINK_END}");
    let tokens = tokenizer.encode(&prompt)?;
    ensure!(matches!(tokens.len(), 4096 | 16384));
    let mut runner = RigModelRunner::load_full_with_engram(store, None, 8, |_| {})?;
    let layout = runner
        .gguf_pipeline
        .as_ref()
        .context("missing GGUF pipeline")?
        .prefill;
    let stage_rows = layout.segment_rows(tokens.len());
    ensure!(stage_rows == 1024);
    ensure!(layout.chunks >= 4);
    let hasher = runner
        .engram_hasher
        .as_ref()
        .context("missing Engram hasher")?;
    let mut history = [hasher.pad_compressed_id(); 3];
    let histories: Vec<_> = tokens
        .iter()
        .map(|&token| {
            let input = history;
            history = [history[1], history[2], hasher.compress_id(token)];
            input
        })
        .collect();
    ensure!(tokens.len() <= layout.batch_rows());
    let positions: Vec<i32> = (0..count_i32(tokens.len())).collect();
    // The reference reads mapped experts with the same static placement.
    // Save both staging options so the rolling pass uses the tested mode.
    let pipeline = runner
        .gguf_pipeline
        .as_mut()
        .context("missing GGUF pipeline")?;
    let mut transfers = std::array::from_fn::<_, { ds_config::hw::NUM_GPUS }, _>(|gpu| {
        let stage = &mut pipeline.gpus[gpu];
        (stage.cold_expert_slabs.take(), stage.prefill_dma.take())
    });
    let read_logits = |runner: &RigModelRunner| -> Result<Vec<f32>> {
        let gpu = ds_config::hw::NUM_GPUS - 1;
        let last = &runner
            .gguf_pipeline
            .as_ref()
            .context("missing GGUF pipeline")?
            .gpus[gpu];
        runner.device.set_device(gpu)?;
        let mut logits = vec![0.0; ds41::VOCAB_SIZE];
        last.scratch
            .logits
            .copy_prefix_to_host(&mut logits, &last.stream)?;
        runner.device.set_device(0)?;
        Ok(logits)
    };
    let end_block = (tokens.len() - 1) / PREFIX_WIN_BLOCK;
    for first in (0..tokens.len()).step_by(stage_rows) {
        let end = first + stage_rows;
        let range = first..end;
        let mut rng = [0];
        runner.forward_gguf_rows(
            &tokens[range.clone()],
            &positions[range.clone()],
            &vec![0; stage_rows],
            &histories[range],
            (end == tokens.len()).then_some(GgufSampling {
                first_row: stage_rows - 1,
                temperatures: &[0.0],
                top_ps: &[1.0],
                rng_states: &mut rng,
            }),
            None,
            GgufForwardPass::Prefill {
                seed_draft: false,
                capture: None,
            },
        )?;
        let first_block = first / PREFIX_WIN_BLOCK;
        for block in first_block..(end / PREFIX_WIN_BLOCK).min(end_block) {
            runner.capture_prefill_window_block(0, (block + 1) * PREFIX_WIN_BLOCK, false)?;
        }
    }
    runner.flush_pending_win_blocks()?;
    let serial = read_logits(&runner)?;
    let pipeline = runner
        .gguf_pipeline
        .as_mut()
        .context("missing GGUF pipeline")?;
    for (stage, (slabs, dma)) in pipeline.gpus.iter_mut().zip(&mut transfers) {
        stage.cold_expert_slabs = slabs.take();
        stage.prefill_dma = dma.take();
    }
    if pipeline.prefill.wave_chunks > 1 && tokens.len() == 4096 {
        // Use two waves so a stage receives a new wave while sending its
        // previous results. One wave misses that handoff interleaving.
        pipeline.prefill.wave_chunks = 2;
        pipeline.prefill.chunks = 1;
    }
    let capture = PrefillWindowCapture {
        slot: 1,
        first_block: 0,
        end_block,
        start_pos: 0,
    };
    runner.forward_gguf_rows(
        &tokens,
        &positions,
        &vec![1; tokens.len()],
        &histories,
        Some(GgufSampling {
            first_row: tokens.len() - 1,
            temperatures: &[0.0],
            top_ps: &[1.0],
            rng_states: &mut [0],
        }),
        None,
        GgufForwardPass::Prefill {
            seed_draft: false,
            capture: Some(capture),
        },
    )?;
    runner.finish_rolling_window_capture(capture, None)?;
    ensure!(runner.slot_win_blocks[0].len() == end_block);
    ensure!(runner.slot_win_blocks[1].len() == end_block);
    for (index, (expected, actual)) in runner.slot_win_blocks[0]
        .iter()
        .zip(&runner.slot_win_blocks[1])
        .enumerate()
    {
        ensure!(
            expected.window_kv.as_ram().is_some()
                && expected.window_kv.as_ram() == actual.window_kv.as_ram(),
            "rolling prefix block {index} differs"
        );
    }
    eprintln!("{end_block} captured prefix blocks match across ring wraps");
    let pipelined = read_logits(&runner)?;
    ensure!(
        serial
            .iter()
            .chain(&pipelined)
            .all(|logit| logit.is_finite())
    );
    let max_abs = serial
        .iter()
        .zip(&pipelined)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    eprintln!(
        "{}-token serial vs four-stage prefill max absolute logit error = {max_abs:.9}",
        tokens.len(),
    );
    let rms = |values: &[f32]| {
        (values
            .iter()
            .map(|&value| f64::from(value).powi(2))
            .sum::<f64>()
            / size_f64(values.len()))
            .sqrt()
    };
    let errors: Vec<_> = serial.iter().zip(&pipelined).map(|(a, b)| a - b).collect();
    eprintln!("relative logit RMS = {:.9}", rms(&errors) / rms(&serial));
    if let Some(path) = std::env::var_os("DS_GGUF_PREFILL_PARITY_LOGITS") {
        let values: Vec<_> = serial
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        std::fs::write(path, values)?;
    }
    ensure!(max_abs == 0.0, "serial and pipelined logits differ by up to {max_abs}");
    ensure!(argmax_logits(&serial)? == argmax_logits(&pipelined)?);
    Ok(())
}

#[test]
fn prefill_segments_keep_the_dspark_tail_and_fit_stage_scratch() {
    for stage_rows in [256, 512, 1024, 2048, 4096] {
        let layout = GgufPrefillLayout {
            stage_rows,
            chunks: 4,
            wave_chunks: 1,
            adaptive: false,
        };
        for rows in [stage_rows + 1, 4 * stage_rows - 1, 4 * stage_rows] {
            let segments = layout.segments(rows);
            assert_eq!(segments.first().map(|range| range.start), Some(0));
            assert_eq!(segments.last().map(|range| range.end), Some(rows));
            assert!(
                segments
                    .last()
                    .is_some_and(|range| range.len() >= WINDOW_RING_CAP)
            );
            assert!(
                segments
                    .iter()
                    .all(|range| !range.is_empty() && range.len() <= stage_rows)
            );
            assert!(segments.windows(2).all(|pair| pair[0].end == pair[1].start));
        }
    }
    let adaptive = GgufPrefillLayout {
        stage_rows: 4096,
        chunks: 4,
        wave_chunks: 1,
        adaptive: true,
    };
    for (rows, segment_rows) in [(4096, 1024), (8192, 2048), (16384, 4096)] {
        let segments = adaptive.segments(rows);
        assert_eq!(segments.len(), 4);
        assert!(segments.iter().all(|range| range.len() == segment_rows));
    }
}

#[test]
fn restoring_backbone_tail_does_not_accept_overwritten_dspark_positions() {
    let snapshot_len = 512;
    assert!(window_snapshot_covers(
        350,
        snapshot_len,
        GGUF_WINDOW_RING_CAP
    ));
    assert!(!window_snapshot_covers(350, snapshot_len, WINDOW_RING_CAP));
    assert!(window_snapshot_covers(384, snapshot_len, WINDOW_RING_CAP));
}

#[test]
fn decode_window_block_and_speculative_dirty_tail_bounds() {
    // Speculative verification writes up to +5 rejected draft positions past snapshot_len,
    // clobbering the oldest 5 slots of each ring buffer.
    let snapshot_len = 2000;
    let ring_written_end = snapshot_len + ds41::DSPARK_BLOCK_SIZE; // 2005
    // Backbone ring (1152): oldest intact position is 2005 - 1152 = 853 -> needs prefix_len >= 981.
    // Position 976 (976 - 128 = 848 = 2000 - 1152) would have read clobbered slots without ring_written_end!
    assert!(!window_snapshot_covers(976, ring_written_end, GGUF_WINDOW_RING_CAP));
    assert!(!window_snapshot_covers(980, ring_written_end, GGUF_WINDOW_RING_CAP));
    assert!(window_snapshot_covers(981, ring_written_end, GGUF_WINDOW_RING_CAP));
    assert!(window_snapshot_covers(snapshot_len, ring_written_end, GGUF_WINDOW_RING_CAP));
    // DSpark ring (256): oldest intact position is 2005 - 256 = 1749 -> needs prefix_len >= 1877.
    assert!(!window_snapshot_covers(1872, ring_written_end, WINDOW_RING_CAP));
    assert!(!window_snapshot_covers(1876, ring_written_end, WINDOW_RING_CAP));
    assert!(window_snapshot_covers(1877, ring_written_end, WINDOW_RING_CAP));
    assert!(window_snapshot_covers(snapshot_len, ring_written_end, WINDOW_RING_CAP));

    // Exact multiple-of-128 prompt end captures the trailing block skipped by prefill (`new_pos < plen`).
    assert_eq!(
        decode_completed_window_blocks(3, 512, 512, GGUF_WINDOW_RING_CAP, MAX_PREFIX_WIN_BLOCKS_PER_SNAP),
        vec![3]
    );
    // Speculative decode jumping across a 128-token boundary captures the crossed block safely.
    assert_eq!(
        decode_completed_window_blocks(175, 22531, 22536, GGUF_WINDOW_RING_CAP, MAX_PREFIX_WIN_BLOCKS_PER_SNAP),
        vec![175]
    );
    // Two-block pipelined yield captures both blocks in order while intact in the ring.
    assert_eq!(
        decode_completed_window_blocks(175, 22656, 22656, GGUF_WINDOW_RING_CAP, MAX_PREFIX_WIN_BLOCKS_PER_SNAP),
        vec![175, 176]
    );
    // If earlier window_blocks were evicted (existing = 0 at pos = 30000), never create a gapped chain.
    assert_eq!(
        decode_completed_window_blocks(0, 30000, 30000, GGUF_WINDOW_RING_CAP, MAX_PREFIX_WIN_BLOCKS_PER_SNAP),
        Vec::<usize>::new()
    );
    // Respects max_blocks cap.
    assert_eq!(
        decode_completed_window_blocks(1023, 1025 * 128, 1025 * 128, GGUF_WINDOW_RING_CAP, 1024),
        vec![1023]
    );
}

#[test]
#[ignore = "requires an operator-approved four-GPU window, DS_GGUF_EXACT_REF=1, and DS_GGUF_PREFILL_STAGE_ROWS=256"]
fn rig_post_decode_snapshot_matches_fresh_prefill_logits_bit_exact() -> Result<()> {
    post_decode_snapshot_parity(SnapshotTier::Ram)
}

#[test]
#[ignore = "requires an operator-approved four-GPU window, DS_GGUF_EXACT_REF=1, and DS_GGUF_PREFILL_STAGE_ROWS=256"]
fn rig_post_decode_snapshot_from_nvme_matches_fresh_prefill_logits_bit_exact() -> Result<()> {
    post_decode_snapshot_parity(SnapshotTier::Disk)
}

/// Where the parity scenario keeps its prefix snapshots.
#[derive(Clone, Copy, PartialEq, Eq)]
enum SnapshotTier {
    Ram,
    Disk,
}

/// Decode, snapshot, then restore exactly and partially. With `SnapshotTier::Disk`, every
/// snapshot part and window block goes through the `NVMe` tier.
#[expect(
    clippy::too_many_lines,
    reason = "one end-to-end rig scenario: decode, snapshot, then exact and partial restores"
)]
fn post_decode_snapshot_parity(tier: SnapshotTier) -> Result<()> {
    ensure!(
        std::env::var_os("DS_GGUF_EXACT_REF").as_deref() == Some(std::ffi::OsStr::new("1"))
            && std::env::var_os("DS_GGUF_PREFILL_STAGE_ROWS").as_deref()
                == Some(std::ffi::OsStr::new("256")),
        "run with DS_GGUF_EXACT_REF=1 DS_GGUF_PREFILL_STAGE_ROWS=256"
    );
    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(ds_config::DEFAULT_MODEL_DIR);
    let tokenizer = ds_frontend::DeepSeekTokenizer::from_model_dir(&dir)?;
    let store = Arc::new(GgufWeightStore::open(
        &dir,
        ds_config::hw::DEFAULT_HOT_EXPERTS_PER_LAYER,
    )?);
    let engram_hasher = Some(Arc::new(EngramHasher::from_model_dir(&dir)?));
    let mut runner = RigModelRunner::load_full_with_engram(store, engram_hasher, 4, |_| {})?;
    ensure!(runner.scratch.window_ring_cap == ds41::SLIDING_WINDOW + 256);
    runner.prefix_disk.as_mut().context("missing NVMe prefix tier")?.force = tier == SnapshotTier::Disk;

    let read_logits = |runner: &RigModelRunner| -> Result<Vec<f32>> {
        let gpu = ds_config::hw::NUM_GPUS - 1;
        let last = &runner
            .gguf_pipeline
            .as_ref()
            .context("missing GGUF pipeline")?
            .gpus[gpu];
        runner.device.set_device(gpu)?;
        let mut logits = vec![0.0; ds41::VOCAB_SIZE];
        last.scratch
            .logits
            .copy_prefix_to_host(&mut logits, &last.stream)?;
        runner.device.set_device(0)?;
        Ok(logits)
    };
    let prefill_all = |runner: &mut RigModelRunner,
                       slot: usize,
                       tokens: &[u32],
                       start_pos: usize,
                       mut hist: [i64; 3],
                       capture_blocks: bool|
     -> Result<(u32, [i64; 3])> {
        let mut pos = start_pos;
        let mut pred = 0u32;
        let mut rng = 0u64;
        while pos < tokens.len() {
            let rem = tokens.len() - pos;
            let k = rem.min(256);
            let is_final = pos + k >= tokens.len();
            let (tok_opt, next_hist) = runner.forward_real_prefill_chunk(
                count_i32(slot),
                pos,
                &tokens[pos..pos + k],
                None,
                hist,
                0.0,
                1.0,
                is_final,
                tokens.len(),
                None,
                None,
                &mut rng,
            )?;
            pos += k;
            hist = next_hist;
            if capture_blocks {
                runner.capture_decode_window_blocks(slot, pos, pos, true)?;
            }
            if is_final {
                pred = tok_opt.context("final prefill chunk missing prediction")?;
            }
        }
        Ok((pred, hist))
    };

    let pad_cid = runner
        .engram_hasher
        .as_deref()
        .map_or(2, EngramHasher::pad_compressed_id);
    let base_text = format!(
        "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n\
         You are a precise systems engineer. {}\
         <｜User｜>Design a deterministic RFC 6902 JSON Patch engine.<｜Assistant｜><think>",
        "Keep functions small and explicit. ".repeat(35),
    );
    let turn1_prompt = tokenizer.encode(&base_text)?;
    ensure!(turn1_prompt.len() >= 180);

    // Turn 1: prefill + DSpark-5 speculative decode for >= 450 tokens (wrapping 384-token ring).
    runner.reset_slot_prefix_blocks(0);
    let (mut last_tok, mut hist) = prefill_all(&mut runner, 0, &turn1_prompt, 0, [pad_cid; 3], true)?;
    let mut full_tokens = turn1_prompt.clone();
    let mut pos = turn1_prompt.len();
    let mut dirty_end = pos;
    let mut rng = 0u64;
    while full_tokens.len() < turn1_prompt.len() + 450 {
        let (emitted, next_hist, _, _) = runner.forward_real_dspark_decode_b1(
            0, pos, last_tok, hist, 6, true, 0.0, 1.0, &mut rng,
        )?;
        full_tokens.push(last_tok);
        full_tokens.extend_from_slice(&emitted[..emitted.len() - 1]);
        last_tok = *emitted.last().context("empty speculative emission")?;
        dirty_end = dirty_end.max(pos + 1 + ds41::DSPARK_BLOCK_SIZE);
        pos += emitted.len();
        hist = next_hist;
        ensure!(full_tokens.len() == pos);
        runner.capture_decode_window_blocks(0, pos, dirty_end, true)?;
    }
    runner.save_post_decode_snapshot(0, &full_tokens, hist, true, dirty_end)?;
    if tier == SnapshotTier::Disk {
        let snap = runner.prefix_cache.last().context("post-decode snapshot was not saved")?;
        ensure!(
            snap.ram_bytes() < 2 * 1024 * 1024
                && snap.window_blocks.iter().all(|block| block.approx_bytes == 0),
            "the forced snapshot must live on NVMe: {} RAM bytes",
            snap.ram_bytes()
        );
    }

    let followup = tokenizer.encode(
        "<｜end▁of▁sentence｜><｜User｜>List the top 3 invariants.<｜Assistant｜><think>",
    )?;

    // 1. Exact post-decode restore vs LIVE slot 0 (no save/restore) AND fresh prefill from pos=0.
    let mut turn2_exact = full_tokens.clone();
    turn2_exact.extend_from_slice(&followup);
    let (restored_exact, hist_exact, dspark_exact) = runner
        .restore_prefix_snapshot(1, &turn2_exact)?
        .context("exact post-decode snapshot miss")?;
    ensure!(restored_exact == full_tokens.len());
    ensure!(dspark_exact, "exact post-decode restore must restore DSpark KV");
    let (pred_2a_live, _) = prefill_all(&mut runner, 0, &turn2_exact, full_tokens.len(), hist, false)?;
    let logits_2a_live = read_logits(&runner)?;
    let (pred_2a_cached, _) = prefill_all(&mut runner, 1, &turn2_exact, restored_exact, hist_exact, false)?;
    let logits_2a_cached = read_logits(&runner)?;
    let max_abs_live_vs_cached = logits_2a_live
        .iter()
        .zip(&logits_2a_cached)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);

    runner.reset_slot_prefix_blocks(2);
    let (pred_2a_fresh, _) = prefill_all(&mut runner, 2, &turn2_exact, 0, [pad_cid; 3], false)?;
    let logits_2a_fresh = read_logits(&runner)?;
    let max_abs_2a = logits_2a_cached
        .iter()
        .zip(&logits_2a_fresh)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    eprintln!(
        "Exact post-decode restore (len={}, dirty_end={}): live_vs_cached={max_abs_live_vs_cached:.9} (pred {pred_2a_live} vs {pred_2a_cached}), cached_vs_fresh={max_abs_2a:.9} (pred {pred_2a_cached} vs {pred_2a_fresh})",
        full_tokens.len(),
        dirty_end
    );
    ensure!(
        max_abs_live_vs_cached == 0.0,
        "exact post-decode save+restore must be bit-identical to continuing live slot 0"
    );
    ensure!(pred_2a_live == pred_2a_cached);

    // 2. Partial mid-decode WindowBlock restore outside 384-token backbone tail ring!
    let diverge_at = (turn1_prompt.len() + 180) & !1;
    ensure!(
        !window_snapshot_covers(diverge_at, dirty_end, runner.scratch.window_ring_cap),
        "diverge_at={diverge_at} must lie outside tail ring for dirty_end={dirty_end}"
    );
    let mut turn2_partial = full_tokens[..diverge_at].to_vec();
    turn2_partial.extend_from_slice(&followup);
    let (restored_partial, hist_partial, dspark_partial) = runner
        .restore_prefix_snapshot(1, &turn2_partial)?
        .context("partial decode WindowBlock snapshot miss")?;
    ensure!(restored_partial == diverge_at);
    ensure!(
        dspark_partial,
        "partial decode WindowBlock restore must also restore DSpark MTP KV"
    );
    let (pred_partial_cached, _) =
        prefill_all(&mut runner, 1, &turn2_partial, restored_partial, hist_partial, false)?;
    let logits_partial_cached = read_logits(&runner)?;

    runner.reset_slot_prefix_blocks(2);
    let (pred_partial_fresh, _) = prefill_all(&mut runner, 2, &turn2_partial, 0, [pad_cid; 3], false)?;
    let logits_partial_fresh = read_logits(&runner)?;
    let max_abs_partial = logits_partial_cached
        .iter()
        .zip(&logits_partial_fresh)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    eprintln!(
        "Partial decode WindowBlock restore (diverge_at={diverge_at}, full={}): cached_vs_fresh={max_abs_partial:.9} (pred {pred_partial_cached} vs {pred_partial_fresh})",
        full_tokens.len()
    );
    ensure!(pred_partial_cached == pred_partial_fresh, "partial decode WindowBlock restore must match fresh argmax");
    Ok(())
}

#[test]
fn prefill_window_block_and_dspark_seed_planning() {
    // Full 512-token chunk starting at 0 captures blocks 0, 1, 2, 3 when prompt_len > 512.
    assert_eq!(
        prefill_completed_window_blocks(0, 0, 512, 1000, MAX_PREFIX_WIN_BLOCKS_PER_SNAP),
        vec![0, 1, 2, 3]
    );
    // When end_pos == prompt_len (512), block 3 ends AT prompt_len so only 0, 1, 2 are captured
    // (matching `new_pos < plen` in capture_prefill_window_block).
    assert_eq!(
        prefill_completed_window_blocks(0, 0, 512, 512, MAX_PREFIX_WIN_BLOCKS_PER_SNAP),
        vec![0, 1, 2]
    );
    // Partial-prefix restore at even pos 15642 (existing_blocks = 122), chunk k = 256 -> [15642..15898).
    // Block 122 covers [15616..15744) (starts only 26 tokens before start_pos <= 128!) and 123 covers [15744..15872).
    assert_eq!(
        prefill_completed_window_blocks(122, 15642, 256, 16000, MAX_PREFIX_WIN_BLOCKS_PER_SNAP),
        vec![122, 123]
    );
    // Past MAX_PREFIX_WIN_BLOCKS_PER_SNAP (1024 blocks = 131,072 tokens), no more WindowBlocks captured.
    assert_eq!(
        prefill_completed_window_blocks(
            MAX_PREFIX_WIN_BLOCKS_PER_SNAP,
            MAX_PREFIX_WIN_BLOCKS_PER_SNAP * PREFIX_WIN_BLOCK,
            512,
            MAX_PREFIX_WIN_BLOCKS_PER_SNAP * PREFIX_WIN_BLOCK + 8192,
            MAX_PREFIX_WIN_BLOCKS_PER_SNAP
        ),
        Vec::<usize>::new()
    );

    // DSpark seed is skipped in the middle of a 64k prompt past 32k without pending blocks,
    // enabled when capturing blocks, approaching target, or within last WINDOW_RING_CAP=256 tokens.
    assert!(!prefill_needs_dspark_seed(40000, 512, 63189, Some(63188), false, false));
    assert!(prefill_needs_dspark_seed(0, 512, 63189, Some(63188), false, true));
    assert!(prefill_needs_dspark_seed(62464, 512, 63189, Some(63188), false, false));
    assert!(prefill_needs_dspark_seed(15000, 512, 63189, Some(15600), false, false));
    assert!(prefill_needs_dspark_seed(62677, 512, 63189, None, true, false));
}

#[test]
fn prefill_m8192_ring_aliases_and_strip_decomposition_invariants() {
    assert_eq!(PREFILL_MAX_M, 8192);
    assert_eq!(PREFILL_ATTN_STRIP_M, 8192);
    assert_eq!(PREFILL_DSPARK_TAIL_M, 512);
    assert_eq!(EXP_STRIDE, 18_800_640);
    // Rolling ring must hold prior SLIDING_WINDOW (128) + PREFILL_ATTN_STRIP_M (512) with zero
    // wraparound within any strip, and be an exact multiple of 128 (WindowBlock) and 256 (WINDOW_RING_CAP).
    const { assert!(PREFILL_WIN_RING >= ds41::SLIDING_WINDOW + PREFILL_ATTN_STRIP_M) };
    assert_eq!(PREFILL_WIN_RING % PREFIX_WIN_BLOCK, 0);
    assert_eq!(PREFILL_WIN_RING % WINDOW_RING_CAP, 0);
    assert_eq!(MAX_WIN_BOUNCE_SLOTS, 64);
    assert_eq!(MAX_MTP_BOUNCE_SLOTS, 4);

    // Non-overlapping alias checks:
    // 1) h_hc holds moe_a_f16 + moe_act_f16 during routed MoE
    let hc_elems = PREFILL_MAX_M * ds41::HC_MULT * ds41::HIDDEN_SIZE;
    let moe_alias_elems =
        PREFILL_MAX_M * ds41::HIDDEN_SIZE + PREFILL_MAX_M * ds41::NUM_EXPERTS_PER_TOK * ds41::MOE_INTERMEDIATE_SIZE;
    assert!(moe_alias_elems <= hc_elems);
    // 2) cand_blocks (L20..L36) holds dspark_main_hidden (L37..L39)
    let cand_bytes = PREFILL_MAX_M * ds41::CANDIDATE_TOPK_BLOCKS * std::mem::size_of::<i32>();
    let dspark_bytes = PREFILL_DSPARK_TAIL_M * 3 * ds41::HIDDEN_SIZE * std::mem::size_of::<u16>();
    assert!(dspark_bytes <= cand_bytes);
    // 3) cuBLASLt M=8192 activation & swizzled scale factor buffer bounds
    let max_act_fp8 = PREFILL_ATTN_STRIP_M * (ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM);
    assert!(max_act_fp8 <= 8192 * 32768);
    let max_act_fp8_aux = PREFILL_ATTN_STRIP_M * ds41::HIDDEN_SIZE;
    assert!(max_act_fp8_aux <= 8192 * 8192);
    let pad_m = PREFILL_ATTN_STRIP_M.div_ceil(128) * 128;
    let wo_a_group_k_blks = (ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM / ds41::O_GROUPS) / 32;
    let wo_a_pad_k = wo_a_group_k_blks.div_ceil(4) * 4;
    assert!(ds41::O_GROUPS * pad_m * wo_a_pad_k <= 16 * 1024 * 1024);
    let engram_k_blks = (ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM) / 32;
    let engram_pad_k = engram_k_blks.div_ceil(4) * 4;
    assert!(pad_m * engram_pad_k <= 16 * 1024 * 1024);
    let engram_out_elems = PREFILL_ATTN_STRIP_M * (ds41::HC_MULT + 1) * ds41::HIDDEN_SIZE;
    let q_out_elems = PREFILL_ATTN_STRIP_M * ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM;
    assert!(engram_out_elems <= q_out_elems);

    // 8192-token chunk captures 64 consecutive 128-token WindowBlocks cleanly, and per-strip
    // rolling capture partitions all 64 blocks with every block captured exactly once!
    let blocks =
        prefill_completed_window_blocks(0, 0, 8192, 16000, MAX_PREFIX_WIN_BLOCKS_PER_SNAP);
    assert_eq!(blocks, (0..64).collect::<Vec<_>>());
    let mut captured = Vec::new();
    let mut so = 0usize;
    while so < 8192 {
        let sub = prefill_strip_pow2(8192 - so, PREFILL_ATTN_STRIP_M);
        let strip_start = so;
        let strip_end = so + sub;
        for &b_idx in &blocks {
            let b_end = (b_idx + 1) * PREFIX_WIN_BLOCK;
            if b_end > strip_start && b_end <= strip_end {
                captured.push(b_idx);
            }
        }
        so += sub;
    }
    assert_eq!(captured, blocks);

    // Strip decomposition of arbitrary multiple-of-64 chunks only yields power-of-2 strips <= PREFILL_ATTN_STRIP_M (8192)!
    for &k in &[64usize, 128, 192, 512, 1024, 1408, 1728, 2048, 3456, 3776, 4096, 8192] {
        let mut so = 0usize;
        while so < k {
            let sub = prefill_strip_pow2(k - so, PREFILL_ATTN_STRIP_M);
            assert!(
                matches!(sub, 64 | 128 | 256 | 512 | 1024 | 2048 | 4096 | 8192),
                "unexpected strip {sub} for k={k}"
            );
            so += sub;
        }
        assert_eq!(so, k);
    }
}

#[test]
fn prefill_indexer_compact_stride_and_batch_planning() {
    let score_cap = 16 * 1_048_576; // 64 MiB existing idx_score_scratch
    let cand_cap = 16 * (1_048_576 / 8); // 8 MiB existing cand_block_scores
    // 8k prompt (~16k tokens): full 512-token strip fits in 1 launch across all modes!
    for &(mode, ratio, max_clen) in &[(0, 2, 524_288), (1, 1, 1_048_576), (2, 1, 1_048_576)] {
        let (ss, cs, b) =
            prefill_indexer_compact_plan(16_000, 512, ratio, max_clen, mode, score_cap, cand_cap);
        assert_eq!(b, 512);
        assert!(b * ss <= score_cap);
        if mode == 1 {
            assert!(b * cs <= cand_cap);
        }
    }
    // 32k prompt (~63.2k tokens): L2/8/14 (512), L20 (256 = exact 2 launches), L24..36 (512)!
    let (ss0, _, b0) = prefill_indexer_compact_plan(63_200, 512, 2, 524_288, 0, score_cap, cand_cap);
    assert_eq!(b0, 512);
    assert!(b0 * ss0 <= score_cap);
    let (ss1, cs1, b1) = prefill_indexer_compact_plan(63_200, 512, 1, 1_048_576, 1, score_cap, cand_cap);
    assert_eq!(b1, 256);
    assert!(b1 * ss1 <= score_cap && b1 * cs1 <= cand_cap);
    let (ss2, _, b2) = prefill_indexer_compact_plan(63_200, 512, 1, 1_048_576, 2, score_cap, cand_cap);
    assert_eq!(b2, 512);
    assert_eq!(ss2, 16_384);
    assert!(b2 * ss2 <= score_cap);
    // Full 1M context (1,048,575): scales cleanly down to 16 on L20, 32 on L2/8/14, 512 on L24..36!
    let (ss_1m, cs_1m, b_1m) =
        prefill_indexer_compact_plan(1_048_575, 512, 1, 1_048_576, 1, score_cap, cand_cap);
    assert_eq!(b_1m, 16);
    assert!(b_1m * ss_1m <= score_cap && b_1m * cs_1m <= cand_cap);
    let (_, _, b_1m_c2) =
        prefill_indexer_compact_plan(1_048_575, 512, 1, 1_048_576, 2, score_cap, cand_cap);
    assert_eq!(b_1m_c2, 512);
}

#[test]
fn bulk_index_mirrors_cover_remote_sources_through_the_last_position() {
    let layout = GgufPrefillLayout {
        stage_rows: 1024,
        chunks: 16,
        wave_chunks: 1,
        adaptive: false,
    };
    let lens = [524_288, 524_288, 524_288, 1_048_576];
    let gpus = [0, 1, 2, 3];
    assert_eq!(
        gpus.map(|gpu| layout.index_mirror_rows(gpu, Some(&lens))),
        [0, 0, 0, 1_048_576]
    );
    assert_eq!(
        gpus.map(|gpu| layout.index_mirror_rows(gpu, None)),
        [65_536, 65_536, 131_072, 131_072]
    );
    let single_chunk = GgufPrefillLayout {
        chunks: 1,
        ..layout
    };
    assert_eq!(single_chunk.index_mirror_rows(3, Some(&lens)), 0);
}

#[test]
fn everystate_conform_gguf_prefill_handoff() -> Result<()> {
    use std::io::Write as _;

    const GPUS: usize = ds_config::hw::NUM_GPUS;
    const CHUNKS: usize = 4;
    let mut produced = [0; GPUS];
    let mut received = [0; GPUS];
    let mut captured = [0; GPUS];
    let mut engram_ready = [0; 2];
    let path = std::env::temp_dir().join(format!(
        "ds-gguf-prefill-handoff-{}.jsonl",
        std::process::id()
    ));
    let mut trace = std::fs::File::create(&path)?;
    let mut write_state = |produced, received, captured, engram_ready| {
        writeln!(
            trace,
            r#"{{"state":{{"produced":{produced:?},"received":{received:?},"captured":{captured:?},"engramReady":{engram_ready:?}}}}}"#
        )
    };
    write_state(produced, received, captured, engram_ready)?;
    for wave in 0..GPUS + CHUNKS - 1 {
        if wave < CHUNKS {
            for layer in 0..engram_ready.len() {
                engram_ready[layer] += 1;
                write_state(produced, received, captured, engram_ready)?;
            }
        }
        for gpu in (1..GPUS).rev() {
            if let Some(chunk) = prefill_chunk_for_stage(wave, gpu, CHUNKS) {
                received[gpu] = chunk + 1;
                write_state(produced, received, captured, engram_ready)?;
            }
        }
        for gpu in 0..GPUS {
            if let Some(chunk) = prefill_chunk_for_stage(wave, gpu, CHUNKS) {
                produced[gpu] = chunk + 1;
                write_state(produced, received, captured, engram_ready)?;
                captured[gpu] = chunk + 1;
                write_state(produced, received, captured, engram_ready)?;
            }
        }
    }
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../specs");
    let output = std::process::Command::new("everystate")
        .arg("conform")
        .arg("-config")
        .arg(root.join("GgufPrefillHandoff.cfg"))
        .arg("-trace")
        .arg(&path)
        .arg(root.join("GgufPrefillHandoff.tla"))
        .output();
    std::fs::remove_file(path)?;
    let output = output?;
    ensure!(
        output.status.success(),
        "GgufPrefillHandoff trace diverged: {} {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    Ok(())
}

#[test]
fn everystate_conform_completed_prompt_logits() -> Result<()> {
    use std::io::Write;

    let specs = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../specs");
    let path =
        std::env::temp_dir().join(format!("ds-prompt-logits-{}.jsonl", std::process::id()));
    let mut trace = std::fs::File::create(&path)?;
    let mut state = |saved: &[u32],
                     draw: u32,
                     requested: &[u32],
                     sampled_from: &[u32],
                     needs_draft: bool,
                     seeded: bool,
                     draft_from: &[u32],
                     room: bool,
                     copied: bool| {
        writeln!(
            trace,
            r#"{{"state":{{"saved":{saved:?},"lastDraw":{draw},"requested":{requested:?},"draw":{draw},"sampledFrom":{sampled_from:?},"sampledDraw":{draw},"needsDraft":{needs_draft},"savedDraft":{seeded},"draftFrom":{draft_from:?},"room":{room},"copied":{copied}}}}}"#
        )
    };
    state(&[], 0, &[], &[], false, false, &[], false, false)?;
    let mut saved: &[u32] = &[];
    let mut row: Option<&[f32]> = None;
    let mut seeded = false;
    let a: &[u32] = &[1, 2];
    let b: &[u32] = &[1, 3];
    let longer: &[u32] = &[1, 2, 3];
    for (key, draw, needs_draft, expected_hit, available) in [
        (a, 0, false, false, 2),
        (a, 0, false, false, 10),
        (a, 1, false, true, 10),
        (a, 0, true, false, 10),
        (a, 1, true, true, 10),
        (longer, 0, true, false, 10),
        (a, 0, false, false, 10),
        (b, 1, true, false, 10),
    ] {
        let hit = completed_prompt_logits(saved, row, key, needs_draft, seeded).is_some();
        ensure!(hit == expected_hit);
        let sampled_from = if hit { saved } else { key };
        let room = prefix_budget::prefix_copy_budget(available, 3) >= 1;
        let copied = !hit && room;
        if copied {
            saved = key;
            row = Some(&[1.0, -1.0]);
            seeded = needs_draft;
        }
        let draft_from = if needs_draft { sampled_from } else { &[] };
        state(
            saved,
            draw,
            key,
            sampled_from,
            needs_draft,
            seeded,
            draft_from,
            room,
            copied,
        )?;
    }
    drop(trace);
    let output = std::process::Command::new("everystate")
        .arg("conform")
        .arg("-config")
        .arg(specs.join("PromptLogits.cfg"))
        .arg("-trace")
        .arg(&path)
        .arg(specs.join("PromptLogits.tla"))
        .output();
    std::fs::remove_file(path)?;
    let output = output?;
    ensure!(
        output.status.success(),
        "PromptLogits trace diverged: {} {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    Ok(())
}

#[test]
fn everystate_conform_gguf_prefill_kv() -> Result<()> {
    use std::io::Write as _;

    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../specs");
    let path =
        std::env::temp_dir().join(format!("ds-gguf-prefill-kv-{}.jsonl", std::process::id()));
    let mut trace = std::fs::File::create(&path)?;
    let mut write_state = |published, copied, consumed| {
        writeln!(
            trace,
            r#"{{"state":{{"published":{published},"copied":{copied},"consumed":{consumed}}}}}"#
        )
    };
    write_state(0, 0, 0)?;
    for previous in 0..3 {
        let view = previous + 1;
        write_state(view, previous, previous)?;
        write_state(view, view, previous)?;
        write_state(view, view, view)?;
    }
    let output = std::process::Command::new("everystate")
        .arg("conform")
        .arg("-config")
        .arg(root.join("GgufPrefillKv.cfg"))
        .arg("-trace")
        .arg(&path)
        .arg(root.join("GgufPrefillKv.tla"))
        .output();
    std::fs::remove_file(path)?;
    let output = output?;
    ensure!(
        output.status.success(),
        "GgufPrefillKv trace diverged: {} {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    Ok(())
}

#[test]
fn everystate_conform_gguf_gpu_expert_stage() -> Result<()> {
    use std::io::Write as _;

    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../specs");
    let path = std::env::temp_dir().join(format!(
        "ds-gguf-gpu-expert-stage-{}.jsonl",
        std::process::id()
    ));
    let mut trace = std::fs::File::create(&path)?;
    let mut write_state = |routed, staged, gate, down| {
        writeln!(
            trace,
            r#"{{"state":{{"routed":{routed},"staged":{staged},"gate":{gate},"down":{down}}}}}"#
        )
    };
    write_state(0, 0, 0, 0)?;
    // Each layer's route plan, copy, gate/up and down kernels use one stream.
    for previous in 0..3 {
        let layer = previous + 1;
        write_state(layer, previous, previous, previous)?;
        write_state(layer, layer, previous, previous)?;
        write_state(layer, layer, layer, previous)?;
        write_state(layer, layer, layer, layer)?;
    }
    let output = std::process::Command::new("everystate")
        .arg("conform")
        .arg("-config")
        .arg(root.join("GgufGpuExpertStage.cfg"))
        .arg("-trace")
        .arg(&path)
        .arg(root.join("GgufGpuExpertStage.tla"))
        .output();
    std::fs::remove_file(path)?;
    let output = output?;
    ensure!(
        output.status.success(),
        "GgufGpuExpertStage trace diverged: {} {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    Ok(())
}

#[test]
fn everystate_conform_gguf_cold_slabs() -> Result<()> {
    use std::io::Write as _;

    const LAYERS: usize = 4;
    const WAVES: usize = 2;
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../specs");
    for banks in 1..=2 {
        let path = std::env::temp_dir().join(format!(
            "ds-gguf-cold-slabs-{}-{banks}.jsonl",
            std::process::id(),
        ));
        let mut trace = std::fs::File::create(&path)?;
        let (mut uploaded, mut consumed) = (0, 0);
        let mut write_state = |uploaded, consumed, reading| {
            writeln!(
                trace,
                r#"{{"state":{{"uploaded":{uploaded},"consumed":{consumed},"reading":{reading}}}}}"#
            )
        };
        write_state(uploaded, consumed, false)?;
        for _ in 0..WAVES {
            for lid in 0..LAYERS {
                for _ in cold_slab_copy_layers(lid, 0, LAYERS, banks) {
                    uploaded += 1;
                    write_state(uploaded, consumed, false)?;
                }
                write_state(uploaded, consumed, true)?;
                consumed += 1;
                write_state(uploaded, consumed, false)?;
            }
        }
        let output = std::process::Command::new("everystate")
            .arg("conform")
            .arg("-config")
            .arg(root.join(format!("GgufColdSlabs{banks}.cfg")))
            .arg("-trace")
            .arg(&path)
            .arg(root.join("GgufColdSlabs.tla"))
            .output();
        std::fs::remove_file(path)?;
        let output = output?;
        ensure!(
            output.status.success(),
            "GgufColdSlabs trace diverged: {} {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
    }
    Ok(())
}

#[test]
fn everystate_conform_rig_engine() {
    use std::io::Write as _;
    let trace = [
        r#"{"state":{"slotPhase":{"1":"idle","2":"idle","3":"idle"},"chunksLeft":{"1":0,"2":0,"3":0},"hbmFree":3,"wedged":false,"prefillAsyncInFlight":false,"prefillSlot":0,"prefillLayer":0,"stageBankSeq":0,"bankState":{"0":"free","1":"free"},"bankCompSynced":{"0":true,"1":true},"bankOverwrites":[],"hotSwapRace":false,"engramExpected":0,"engramReady":0}}"#,
        r#"{"state":{"slotPhase":{"1":"prefill_short","2":"idle","3":"idle"},"chunksLeft":{"1":1,"2":0,"3":0},"hbmFree":3,"wedged":false,"prefillAsyncInFlight":false,"prefillSlot":0,"prefillLayer":0,"stageBankSeq":0,"bankState":{"0":"free","1":"free"},"bankCompSynced":{"0":true,"1":true},"bankOverwrites":[],"hotSwapRace":false,"engramExpected":0,"engramReady":0}}"#,
    ];
    let tmp = std::env::temp_dir().join("ds_rig_engine_conform.jsonl");
    let mut f = std::fs::File::create(&tmp).expect("create trace");
    for line in &trace {
        writeln!(f, "{line}").expect("write trace");
    }
    drop(f);
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let out = std::process::Command::new("everystate")
        .args([
            "conform",
            "-config",
            root.join("specs/RigEngine.cfg").to_str().unwrap(),
            "-trace",
            tmp.to_str().unwrap(),
            root.join("specs/RigEngine.tla").to_str().unwrap(),
        ])
        .output()
        .expect("run everystate conform");
    let _ = std::fs::remove_file(&tmp);
    assert!(
        out.status.success(),
        "RigEngine conform failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}
