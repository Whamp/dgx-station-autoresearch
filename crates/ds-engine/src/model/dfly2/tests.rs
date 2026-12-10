use super::*;
use half::bf16;
use std::{fs, path::Path, time::Instant};

pub(super) struct DraftReplayProfile {
    last_stage: Instant,
    stage_ms: [f64; GPUS.len() + 1],
}

impl DraftReplayProfile {
    pub(super) fn start(draft: &Dfly2, temperature: f32) -> Option<Self> {
        let correction = &draft.correction_graphs[usize::from(temperature > 0.0)];
        let captured = |graph: &RefCell<GgufDecodeGraph>| {
            matches!(*graph.borrow(), GgufDecodeGraph::Captured(_))
        };
        if !captured(correction) || !draft.stages.iter().all(|stage| captured(&stage.graph)) {
            return None;
        }
        Some(Self {
            last_stage: Instant::now(),
            stage_ms: [0.0; GPUS.len() + 1],
        })
    }

    pub(super) fn record(&mut self, index: usize) {
        let now = Instant::now();
        self.stage_ms[index] = (now - self.last_stage).as_secs_f64() * 1000.0;
        self.last_stage = now;
    }

    pub(super) fn print(self) {
        println!("DFly2 captured graph stage ms: {:?}", self.stage_ms);
    }
}

fn write_bf16(path: &Path, values: &[u16]) -> Result<()> {
    let bytes: Vec<_> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    Ok(fs::write(path, bytes)?)
}

#[test]
#[ignore = "requires the installed checkpoints, an idle four-GPU window, and DFLY2_PARITY_DIR"]
fn real_dfly2_forward_trace() -> Result<()> {
    let output = std::env::var("DFLY2_PARITY_DIR")?;
    let output = Path::new(&output);
    fs::create_dir_all(output)?;
    let target = GgufWeightStore::open_default()?;
    let draft_weights = GgufWeightStore::open_dfly2()?;
    let rig = RigCluster::init()?;
    let mut draft = Dfly2::load(&draft_weights, &rig)?;
    let table = GgufEmbedding::load(&target)?;
    let head = load_projection(&target, "head", &draft.correction_stream)?;
    // Use a position where all 640 context entries are distinct. Shortening the
    // retained synthetic history leaves enough high-position coverage to check YaRN.
    let position = 16_384;
    let anchor = 397_u32;
    let rope = super::super::precompute_yarn_cos_sin(
        ds41::QK_ROPE_HEAD_DIM,
        position + BLOCK,
        65_536,
        160_000.0,
        16.0,
        32.0,
        1.0,
    )?;
    let mut seed = 0x445f_9762u32;
    let mut random_bf16 = |count, scale: f32| -> Vec<u16> {
        (0..count)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                let raw = f32::from(u16::try_from(seed % 2048).unwrap());
                bf16::from_f32((raw - 1024.0) / 1024.0 * scale).to_bits()
            })
            .collect()
    };
    let hidden = random_bf16(D, 1.0);
    let hidden = PinnedHostBuf::from_slice(&hidden)?;
    write_bf16(&output.join("target-hidden.bf16"), hidden.as_slice())?;
    let mut keys = Vec::new();
    for index in 0..GPUS.len() {
        let values = random_bf16(CONTEXT_WIDTH * KV, 0.3);
        write_bf16(&output.join(format!("context.{index}.bf16")), &values)?;
        keys.push(PinnedHostBuf::from_slice(&values)?);
    }
    let indices = PinnedHostBuf::from_slice(&(0..crate::nums::count_i32(CONTEXT_WIDTH)).collect::<Vec<_>>())?;
    for (index, context) in keys.iter().enumerate() {
        // The two segments share a single allocation for this fixture, so
        // 0..127 select the near window and 128..639 select compressed KV.
        draft.prepare_context(
            index,
            indices.as_ptr(),
            context.as_ptr(),
            context.as_ptr().wrapping_add(ds41::SLIDING_WINDOW * KV),
            ds41::SLIDING_WINDOW,
            &rig,
        )?;
    }
    write_draft_trace(
        &mut draft,
        &rig,
        &TraceInputs {
            table: &table,
            head: &head,
            hidden: hidden.as_ptr(),
            rope: rope.as_ptr(),
            anchor: (anchor, position),
        },
        output,
    )
}

#[test]
#[ignore = "requires Mix-128G, DFly2, and an idle four-GPU rig"]
fn rig_dfly2_target_capture_trace() -> Result<()> {
    use super::super::{GgufForwardPass, GgufSampling, RigModelRunner};
    use ds_frontend::template::{ASSISTANT_TOKEN, BOS_TOKEN, THINK_END, USER_TOKEN};

    let dfly2 = std::env::var("DS_DRAFTER").as_deref() == Ok("dfly2");
    let bf16_kv = std::env::var(super::super::KV_FORMAT_ENV).as_deref() == Ok("bf16");
    ensure!(dfly2 && bf16_kv, "set DS_DRAFTER=dfly2 and DS_GGUF_KV_FORMAT=bf16");
    let output = std::env::var("DFLY2_PARITY_DIR")?;
    let output = Path::new(&output);
    fs::create_dir_all(output)?;
    let target = GgufWeightStore::open_default()?;
    let tokenizer = ds_frontend::DeepSeekTokenizer::from_model_dir(target.model_dir())?;
    let archive = "Audit record was checked against the public catalogue.\n".repeat(90);
    let prompt = format!(
        "{BOS_TOKEN}{USER_TOKEN}Item 05 has verified capacity 47.\n{archive}What is the verified capacity of item 05?{ASSISTANT_TOKEN}{THINK_END}"
    );
    let tokens = tokenizer.encode(&prompt)?;
    let position = tokens.len();
    ensure!(
        position > CONTEXT_WIDTH,
        "context needs both near and compressed keys"
    );
    let mut runner = RigModelRunner::load_full(&target, 1)?;
    let hasher = runner
        .engram_hasher
        .as_ref()
        .context("Engram vocabulary is missing")?;
    let mut history = [hasher.pad_compressed_id(); 3];
    let histories: Vec<_> = tokens
        .iter()
        .map(|&token| {
            let input = history;
            history = [history[1], history[2], hasher.compress_id(token)];
            input
        })
        .collect();
    let positions: Vec<_> = (0..crate::nums::count_i32(position)).collect();
    let next = runner.forward_gguf_rows(
        &tokens,
        &positions,
        &vec![0; position],
        &histories,
        Some(GgufSampling {
            first_row: position - 1,
            temperatures: &[0.0],
            top_ps: &[1.0],
            rng_states: &mut [0],
        }),
        None,
        GgufForwardPass::Prefill {
            seed_draft: false,
            capture: None,
        },
    )?;
    let anchor = *next.first().context("no target anchor")?;
    runner.prepare_dfly2_context(0, position - 1)?;
    let capture = runner
        .dfly2_capture
        .as_ref()
        .context("capture is missing")?;
    let hidden = capture.hidden(0, position - 1);
    // SAFETY: Prefill fully completed and owns this predecessor's D channels.
    write_bf16(&output.join("target-hidden.bf16"), unsafe {
        std::slice::from_raw_parts(hidden, D)
    })?;
    let draft = runner.dfly2.as_mut().context("DFly2 weights are missing")?;
    for (index, stage) in draft.stages.iter().enumerate() {
        runner.device.set_device(GPUS[index])?;
        let mut indices = vec![0; CONTEXT_WIDTH];
        stage
            .indices
            .copy_prefix_to_host(&mut indices, &stage.stream)?;
        let mut context = vec![0; CONTEXT_WIDTH * KV];
        stage.kv.copy_prefix_to_host(&mut context, &stage.stream)?;
        for (row, &entry) in indices.iter().enumerate() {
            if entry < 0 {
                context[row * KV..(row + 1) * KV].fill(0);
            }
        }
        write_bf16(&output.join(format!("context.{index}.bf16")), &context)?;
        let bytes: Vec<_> = indices
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        fs::write(output.join(format!("context.{index}.i32")), bytes)?;
    }
    let pipeline = runner
        .gguf_pipeline
        .as_ref()
        .context("GGUF pipeline is missing")?;
    write_draft_trace(
        draft,
        &runner.device,
        &TraceInputs {
            table: &pipeline.embed,
            head: &pipeline.head,
            hidden,
            rope: runner.rope_cos_sin.as_ptr(),
            anchor: (anchor, position),
        },
        output,
    )
}

/// Target-side inputs one traced draft reads.
struct TraceInputs<'a> {
    table: &'a GgufEmbedding,
    head: &'a ProjectionWeight,
    hidden: *const u16,
    rope: *const f32,
    anchor: (u32, usize),
}

fn write_draft_trace(
    draft: &mut Dfly2,
    rig: &RigCluster,
    inputs: &TraceInputs<'_>,
    output: &Path,
) -> Result<()> {
    let TraceInputs {
        table,
        head,
        hidden,
        rope,
        anchor,
    } = *inputs;
    let (token, position) = anchor;
    fs::write(
        output.join("anchor.json"),
        format!(r#"{{"token":{token},"position":{position}}}"#),
    )?;
    let tokens = draft.draft(
        rig,
        table,
        head,
        hidden,
        rope,
        anchor,
        0.0,
        1.0,
        [0.0; PROPOSALS],
        Some(&mut |name, tensor, stream| {
            let mut values = vec![0; tensor.len()];
            tensor.copy_to_host(&mut values, stream)?;
            write_bf16(&output.join(format!("{name}.bf16")), &values)
        }),
    )?;
    let mut logits = vec![0.0f32; draft.logits.len()];
    draft
        .logits
        .copy_to_host(&mut logits, &draft.stages[2].stream)?;
    let greedy_replay = |draft: &mut Dfly2| {
        draft.draft(
            rig,
            table,
            head,
            hidden,
            rope,
            anchor,
            0.0,
            1.0,
            [0.0; PROPOSALS],
            None,
        )
    };
    for _ in 0..2 {
        let replay = greedy_replay(draft)?;
        ensure!(replay == tokens, "DFly2 graph replay changed the proposal IDs");
    }
    let mut replay_logits = vec![0.0f32; draft.logits.len()];
    draft
        .logits
        .copy_to_host(&mut replay_logits, &draft.stages[2].stream)?;
    ensure!(replay_logits == logits, "DFly2 graph replay changed the logits");
    // Time actual graph replay after the eager warmup and graph capture.
    for _ in 0..12 {
        let replay = greedy_replay(draft)?;
        ensure!(
            replay == tokens,
            "timed DFly2 graph changed the proposal IDs"
        );
    }
    let bytes: Vec<_> = logits
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    fs::write(output.join("logits.f32"), bytes)?;
    fs::write(output.join("tokens.json"), format!("{tokens:?}"))?;
    println!("DFly2 proposals: {tokens:?}");
    let stochastic = |draft: &mut Dfly2| {
        draft.draft(
            rig,
            table,
            head,
            hidden,
            rope,
            anchor,
            0.7,
            0.9,
            [0.13, 0.29, 0.41, 0.61, 0.83],
            None,
        )
    };
    let eager = stochastic(draft)?;
    let replay = stochastic(draft)?;
    ensure!(
        replay == eager,
        "stochastic DFly2 graph replay differs from the eager draft"
    );
    ensure!(
        replay
            .iter()
            .all(|&token| crate::nums::id_usize(token) < ds41::VOCAB_SIZE),
        "stochastic DFly2 proposal is outside the vocabulary"
    );
    println!("DFly2 stochastic graph replay: {replay:?}");
    Ok(())
}
