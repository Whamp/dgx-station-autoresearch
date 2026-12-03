mod attention;

use super::{
    GGUF_HEAD_GPU, GGUF_UPLOAD_CHUNK_BYTES, GgufDecodeGraph, GgufEmbedding, GgufExpertMatrix,
    GgufExperts, ProjectionWeight, RigCluster, load_f32_vram, load_projection,
    load_stacked_projections, tensor_meta,
};
use anyhow::{Context, Result, ensure};
use attention::{Attention, AttentionScratch, DraftRows};
use ds_config::ds41;
use ds_config::hw::DFLY2_STAGE_GPUS as GPUS;
use ds_cuda::{CudaStream, DeviceBuf, DsGgufType, PinnedHostBuf, check_cuda, ffi};
use ds_weights::GgufWeightStore;
use std::cell::RefCell;

pub(super) const LAYERS: [usize; 3] = [28, 32, 36];
pub(super) const BLOCK: usize = 6;
pub(super) const PROPOSALS: usize = BLOCK - 1;
pub(super) const CONTEXT_WIDTH: usize = ds41::SLIDING_WINDOW + ds41::INDEX_TOPK;
const KEYS: usize = CONTEXT_WIDTH + BLOCK;
const D: usize = ds41::HIDDEN_SIZE;
const HC: usize = ds41::HC_MULT;
const HEADS: usize = ds41::NUM_ATTENTION_HEADS;
const KV: usize = ds41::HEAD_DIM;
const Q: usize = HEADS * KV;
const LOW_Q: usize = ds41::Q_LORA_RANK;
const FF: usize = ds41::MOE_INTERMEDIATE_SIZE;
const EXPERTS: usize = 128;
const TOP_K: usize = 3;
const MASK: u32 = 128_799;
// Retain every verification row, including the last accepted row after rejection.
const CAPTURE_ROWS: usize = 8;

type DraftObserver<'a> = dyn FnMut(&str, &DeviceBuf<u16>, &CudaStream) -> Result<()> + 'a;

pub(super) struct TargetCapture {
    indices: [PinnedHostBuf<i32>; 3],
    hidden: PinnedHostBuf<u16>,
}

impl TargetCapture {
    pub(super) fn alloc(slots: usize) -> Result<Self> {
        let rows = slots * CAPTURE_ROWS;
        Ok(Self {
            indices: [
                PinnedHostBuf::alloc(rows * CONTEXT_WIDTH)?,
                PinnedHostBuf::alloc(rows * CONTEXT_WIDTH)?,
                PinnedHostBuf::alloc(rows * CONTEXT_WIDTH)?,
            ],
            hidden: PinnedHostBuf::alloc(rows * D)?,
        })
    }

    pub(super) fn record_indices(
        &self,
        layer: usize,
        input: *const i32,
        positions: *const i32,
        slots: *const i32,
        rows: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let Some(index) = LAYERS.iter().position(|&target| layer == target) else {
            return Ok(());
        };
        // SAFETY: The target pass validates the slot and position of each row.
        // Distinct rows of a decode block address distinct capture entries.
        check_cuda(
            unsafe {
                ffi::ds_dfly2_capture_indices(
                    input,
                    positions,
                    slots,
                    self.indices[index].as_ptr().cast_mut(),
                    rows as i32,
                    CONTEXT_WIDTH as i32,
                    stream.raw(),
                )
            },
            "capture DFly2 target indices",
        )
    }

    pub(super) fn record_hidden(
        &self,
        input: *const u16,
        positions: *const i32,
        slots: *const i32,
        rows: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        // SAFETY: The target pass validates the slot and position of each row.
        check_cuda(
            unsafe {
                ffi::ds_dfly2_capture_hidden(
                    input,
                    positions,
                    slots,
                    self.hidden.as_ptr().cast_mut(),
                    rows as i32,
                    D as i32,
                    stream.raw(),
                )
            },
            "capture DFly2 target hidden",
        )
    }

    pub(super) fn indices(&self, layer: usize, slot: usize, position: usize) -> *const i32 {
        self.indices[layer]
            .as_ptr()
            .wrapping_add(Self::row(slot, position) * CONTEXT_WIDTH)
    }

    pub(super) fn hidden(&self, slot: usize, position: usize) -> *const u16 {
        self.hidden
            .as_ptr()
            .wrapping_add(Self::row(slot, position) * D)
    }

    fn row(slot: usize, position: usize) -> usize {
        slot * CAPTURE_ROWS + position % CAPTURE_ROWS
    }
}

pub(super) struct Dfly2 {
    stages: [Stage; 3],
    fusion: Fusion,
    correction: Correction,
    correction_stream: CudaStream,
    output_norm: DeviceBuf<f32>,
    tokens: PinnedHostBuf<u32>,
    positions: PinnedHostBuf<i32>,
    temperature: PinnedHostBuf<f32>,
    top_p: PinnedHostBuf<f32>,
    random: PinnedHostBuf<f32>,
    pub(super) logits: DeviceBuf<f32>,
    pub(super) reject_params: PinnedHostBuf<f32>,
    pub(super) reject_tokens: PinnedHostBuf<u32>,
    pub(super) reject_count: PinnedHostBuf<u32>,
    correction_graphs: [RefCell<GgufDecodeGraph>; 2],
}

struct Mixer {
    projection: DeviceBuf<f32>,
    scale: DeviceBuf<f32>,
    base: DeviceBuf<f32>,
}

struct Mix {
    pre: DeviceBuf<f32>,
    post: DeviceBuf<f32>,
    comb: DeviceBuf<f32>,
}

impl Mix {
    fn alloc() -> Result<Self> {
        Ok(Self {
            pre: DeviceBuf::alloc(BLOCK * HC)?,
            post: DeviceBuf::alloc(BLOCK * HC)?,
            comb: DeviceBuf::alloc(BLOCK * HC * HC)?,
        })
    }

    fn collapse(
        &self,
        residual: &DeviceBuf<u16>,
        output: &DeviceBuf<u16>,
        stream: &CudaStream,
    ) -> Result<()> {
        // SAFETY: The inputs and output contain all six block rows.
        check_cuda(
            unsafe {
                ffi::ds_hc_pre_bf16(
                    residual.as_ptr(),
                    self.pre.as_ptr(),
                    output.as_ptr().cast_mut(),
                    BLOCK as i32,
                    D as i32,
                    HC as i32,
                    stream.raw(),
                )
            },
            "DFly2 mHC collapse",
        )
    }

    fn distribute(
        &self,
        update: &DeviceBuf<u16>,
        residual: &DeviceBuf<u16>,
        output: &DeviceBuf<u16>,
        stream: &CudaStream,
    ) -> Result<()> {
        // SAFETY: The buffers contain six disjoint block rows and do not overlap.
        check_cuda(
            unsafe {
                ffi::ds_hc_post_bf16(
                    update.as_ptr(),
                    residual.as_ptr(),
                    self.post.as_ptr(),
                    self.comb.as_ptr(),
                    output.as_ptr().cast_mut(),
                    BLOCK as i32,
                    D as i32,
                    HC as i32,
                    stream.raw(),
                )
            },
            "DFly2 mHC distribute",
        )
    }
}

impl Mixer {
    fn load(store: &GgufWeightStore, prefix: &str, stream: &CudaStream) -> Result<Self> {
        Ok(Self {
            projection: load_f32_vram(store, &format!("{prefix}_fn.weight"), stream)?,
            scale: load_f32_vram(store, &format!("{prefix}_scale.weight"), stream)?,
            base: load_f32_vram(store, &format!("{prefix}_base.weight"), stream)?,
        })
    }

    fn forward(&self, residual: &DeviceBuf<u16>, mixes: &Mix, stream: &CudaStream) -> Result<()> {
        // SAFETY: Both buffers have space for every mix of each block row.
        check_cuda(
            unsafe {
                ffi::ds_hc_mixes_sinkhorn_bf16(
                    residual.as_ptr(),
                    self.projection.as_ptr(),
                    self.scale.as_ptr(),
                    self.base.as_ptr(),
                    mixes.pre.as_ptr().cast_mut(),
                    mixes.post.as_ptr().cast_mut(),
                    mixes.comb.as_ptr().cast_mut(),
                    BLOCK as i32,
                    D as i32,
                    HC as i32,
                    ds41::HC_SINKHORN_ITERS as i32,
                    ds41::RMS_NORM_EPS,
                    ds41::HC_EPS,
                    stream.raw(),
                )
            },
            "DFly2 mHC mixes",
        )
    }
}

struct SwiGlu {
    gate_up: ProjectionWeight,
    down: ProjectionWeight,
}

struct SwiGluScratch {
    gate_up: DeviceBuf<u16>,
    act: DeviceBuf<u16>,
}

impl SwiGluScratch {
    fn alloc(rows: usize, width: usize) -> Result<Self> {
        Ok(Self {
            gate_up: DeviceBuf::alloc(rows * 2 * width)?,
            act: DeviceBuf::alloc(rows * width)?,
        })
    }
}

impl SwiGlu {
    fn load(
        store: &GgufWeightStore,
        prefix: &str,
        suffix: &str,
        stream: &CudaStream,
    ) -> Result<Self> {
        Ok(Self {
            gate_up: load_stacked_projections(
                store,
                &format!("{prefix}.ffn_gate{suffix}"),
                &format!("{prefix}.ffn_up{suffix}"),
                stream,
            )?,
            down: load_projection(store, &format!("{prefix}.ffn_down{suffix}"), stream)?,
        })
    }

    fn forward(
        &self,
        input: &DeviceBuf<u16>,
        output: &DeviceBuf<u16>,
        scratch: &SwiGluScratch,
        rows: usize,
        width: usize,
        clamp: f32,
        stream: &CudaStream,
    ) -> Result<()> {
        let s = stream.raw();
        let n = rows as i32;
        // SAFETY: Input and scratch have the row counts and widths of the matching projections.
        unsafe {
            check_cuda(
                self.gate_up
                    .project(input.as_ptr(), scratch.gate_up.as_ptr().cast_mut(), n, s),
                "DFly2 gate/up",
            )?;
            check_cuda(
                ffi::ds_dfly2_swiglu_bf16(
                    scratch.gate_up.as_ptr(),
                    scratch.act.as_ptr().cast_mut(),
                    n,
                    width as i32,
                    clamp,
                    s,
                ),
                "DFly2 SwiGLU",
            )?;
            check_cuda(
                self.down
                    .project(scratch.act.as_ptr(), output.as_ptr().cast_mut(), n, s),
                "DFly2 FFN down",
            )
        }
    }
}

struct Stage {
    stream: CudaStream,
    graph: RefCell<GgufDecodeGraph>,
    attention: Attention,
    attn_norm: DeviceBuf<f32>,
    ffn_norm: DeviceBuf<f32>,
    attn_mixer: Mixer,
    ffn_mixer: Mixer,
    shared: SwiGlu,
    router: ProjectionWeight,
    router_bias: DeviceBuf<f32>,
    experts: GgufExperts,
    attn_mix: Mix,
    ffn_mix: Mix,
    scratch: AttentionScratch,
    shared_scratch: SwiGluScratch,
    collapsed: DeviceBuf<u16>,
    residual: DeviceBuf<u16>,
    mixed: DeviceBuf<u16>,
    norm: DeviceBuf<u16>,
    update: DeviceBuf<u16>,
    kv: DeviceBuf<u16>,
    indices: DeviceBuf<i32>,
    router_logits: DeviceBuf<f32>,
    expert_ids: DeviceBuf<i32>,
    expert_weights: DeviceBuf<f32>,
    expert_act: DeviceBuf<u16>,
    expert_plan: DeviceBuf<i32>,
    expert_partials: DeviceBuf<f32>,
}

impl Stage {
    fn load(
        store: &GgufWeightStore,
        index: usize,
        staging: &mut PinnedHostBuf<u8>,
    ) -> Result<Self> {
        let stream = CudaStream::new_with_priority(true)?;
        let prefix = format!("blk.{index}");
        let weights = |name: &str| load_f32_vram(store, &format!("{prefix}.{name}"), &stream);
        let experts = load_experts(store, &prefix, staging, &stream)?;
        let plan_len = unsafe {
            ffi::ds_gguf_moe_route_plan_elems(BLOCK as i32, TOP_K as i32, EXPERTS as i32)
        };
        Ok(Self {
            attention: Attention::load(store, &prefix, &stream)?,
            attn_norm: weights("attn_norm.weight")?,
            ffn_norm: weights("ffn_norm.weight")?,
            attn_mixer: Mixer::load(store, &format!("{prefix}.hc_attn"), &stream)?,
            ffn_mixer: Mixer::load(store, &format!("{prefix}.hc_ffn"), &stream)?,
            shared: SwiGlu::load(store, &prefix, "_shexp", &stream)?,
            router: load_projection(store, &format!("{prefix}.ffn_gate_inp"), &stream)?,
            router_bias: weights("exp_probs_b.bias")?,
            experts,
            attn_mix: Mix::alloc()?,
            ffn_mix: Mix::alloc()?,
            scratch: AttentionScratch::alloc(BLOCK)?,
            shared_scratch: SwiGluScratch::alloc(BLOCK, FF)?,
            collapsed: DeviceBuf::alloc(BLOCK * D)?,
            residual: DeviceBuf::alloc(BLOCK * HC * D)?,
            mixed: DeviceBuf::alloc(BLOCK * HC * D)?,
            norm: DeviceBuf::alloc(BLOCK * D)?,
            update: DeviceBuf::alloc(BLOCK * D)?,
            kv: DeviceBuf::alloc(KEYS * KV)?,
            indices: DeviceBuf::alloc(BLOCK * KEYS)?,
            router_logits: DeviceBuf::alloc(BLOCK * EXPERTS)?,
            expert_ids: DeviceBuf::alloc(BLOCK * TOP_K)?,
            expert_weights: DeviceBuf::alloc(BLOCK * TOP_K)?,
            expert_act: DeviceBuf::alloc(BLOCK * TOP_K * FF)?,
            expert_plan: DeviceBuf::alloc(plan_len)?,
            expert_partials: DeviceBuf::alloc(BLOCK * TOP_K * D)?,
            graph: RefCell::new(GgufDecodeGraph::Cold),
            stream,
        })
    }

    fn forward(
        &self,
        rows: &DraftRows,
        mut observe_layer_zero: Option<&mut DraftObserver<'_>>,
    ) -> Result<()> {
        let stream = &self.stream;
        self.attn_mixer
            .forward(&self.residual, &self.attn_mix, stream)?;
        rmsnorm(
            self.collapsed.as_ptr(),
            &self.attn_norm,
            self.norm.as_ptr().cast_mut(),
            D,
            D,
            BLOCK,
            stream,
        )?;
        // SAFETY: The final six rows of the KV array are private to the draft block.
        unsafe {
            self.attention.project_qkv(
                self.norm.as_ptr(),
                self.kv.as_ptr().add(CONTEXT_WIDTH * KV).cast_mut(),
                &self.scratch,
                rows,
                stream,
            )?;
        }
        if let Some(observe) = observe_layer_zero.as_mut() {
            for (name, buffer) in [
                ("blk.0.attn_norm", &self.norm),
                ("blk.0.qkv_low", &self.scratch.qkv_low),
                ("blk.0.q_norm", &self.scratch.q_norm),
                ("blk.0.query", &self.scratch.q),
                ("blk.0.kv", &self.kv),
            ] {
                observe(name, buffer, stream)?;
            }
        }
        self.attention
            .read(&self.kv, &self.indices, &self.scratch, rows, KEYS, stream)?;
        if let Some(observe) = observe_layer_zero.as_mut() {
            observe("blk.0.attention_read", &self.scratch.read, stream)?;
        }
        self.attention
            .output(&self.scratch, &self.update, rows, stream)?;

        self.attn_mix
            .distribute(&self.update, &self.residual, &self.mixed, stream)?;
        self.ffn_mixer.forward(&self.mixed, &self.ffn_mix, stream)?;
        // AngelSpec's single-pass mHC uses attention pre-mixes before the FFN.
        // Its FFN pre-mixes collapse the updated residual for the next layer.
        self.attn_mix
            .collapse(&self.mixed, &self.collapsed, stream)?;
        rmsnorm(
            self.collapsed.as_ptr(),
            &self.ffn_norm,
            self.norm.as_ptr().cast_mut(),
            D,
            D,
            BLOCK,
            stream,
        )?;
        if let Some(observe) = observe_layer_zero.as_mut() {
            observe("blk.0.attention", &self.update, stream)?;
            observe("blk.0.attn_mixed", &self.mixed, stream)?;
            observe("blk.0.ffn_norm", &self.norm, stream)?;
        }
        self.moe_forward()?;
        self.ffn_mix
            .distribute(&self.update, &self.mixed, &self.residual, stream)?;
        if let Some(observe) = observe_layer_zero.as_mut() {
            observe("blk.0.moe", &self.update, stream)?;
            observe("blk.0.residual", &self.residual, stream)?;
        }
        self.ffn_mix
            .collapse(&self.residual, &self.collapsed, stream)
    }

    fn moe_forward(&self) -> Result<()> {
        let stream = &self.stream;
        let s = stream.raw();
        let n = BLOCK as i32;
        let top_k = TOP_K as i32;
        self.shared.forward(
            &self.norm,
            &self.update,
            &self.shared_scratch,
            BLOCK,
            FF,
            ds41::SWIGLU_LIMIT,
            stream,
        )?;
        // SAFETY: The checkpoint loader requires uniform native MXFP4 expert weights.
        // Route, activation, and partial buffers have space for all six rows and three routes.
        unsafe {
            check_cuda(
                self.router.project_f32(
                    self.norm.as_ptr(),
                    self.router_logits.as_ptr().cast_mut(),
                    n,
                    s,
                ),
                "DFly2 router logits",
            )?;
            check_cuda(
                ffi::ds_moe_gate_topk(
                    self.router_logits.as_ptr(),
                    self.router_bias.as_ptr(),
                    self.expert_weights.as_ptr().cast_mut(),
                    self.expert_ids.as_ptr().cast_mut(),
                    n,
                    EXPERTS as i32,
                    top_k,
                    1.5,
                    s,
                ),
                "DFly2 routing",
            )?;
            check_cuda(
                ffi::ds_gguf_dfly2_moe(
                    self.norm.as_ptr(),
                    self.expert_ids.as_ptr(),
                    self.expert_weights.as_ptr(),
                    self.experts.table.as_ptr(),
                    self.expert_act.as_ptr().cast_mut(),
                    self.expert_partials.as_ptr().cast_mut(),
                    self.expert_plan.as_ptr().cast_mut(),
                    self.update.as_ptr().cast_mut(),
                    n,
                    D as i32,
                    FF as i32,
                    s,
                ),
                "DFly2 routed experts and shared sum",
            )
        }
    }
}

fn load_experts(
    store: &GgufWeightStore,
    prefix: &str,
    staging: &mut PinnedHostBuf<u8>,
    stream: &CudaStream,
) -> Result<GgufExperts> {
    let matrix = |projection, row, columns| -> Result<_> {
        let name = format!("{prefix}.ffn_{projection}_exps.weight");
        let meta = tensor_meta(store, &name)?;
        let bytes = store.tensor_bytes(&name)?;
        let stride = ds_weights::DType::MXFP4.tensor_byte_len(row * columns)?;
        Ok((meta.shard_idx, meta.file_offset, bytes, stride))
    };
    let matrices = [
        matrix("gate", FF, D)?,
        matrix("down", D, FF)?,
        matrix("up", FF, D)?,
    ];
    let entries = (0..EXPERTS)
        .map(|expert| {
            matrices.map(|(shard, offset, bytes, stride)| {
                let start = expert * stride;
                GgufExpertMatrix {
                    format: DsGgufType::MXFP4,
                    bytes: &bytes[start..start + stride],
                    disk_order: (shard, offset + start),
                }
            })
        })
        .collect::<Vec<_>>();
    let (weights, hot, host_bytes) = GgufExperts::load_entries(
        &entries,
        (0..EXPERTS).collect(),
        usize::MAX,
        staging,
        stream,
    )?;
    ensure!(
        hot == EXPERTS && host_bytes == 0,
        "DFly2 expert weights must reside on the layer GPU"
    );
    Ok(weights)
}

struct Fusion {
    embed_norm: DeviceBuf<f32>,
    hidden_norm: DeviceBuf<f32>,
    project: ProjectionWeight,
    gate: DeviceBuf<f32>,
    embeds: DeviceBuf<u16>,
    input: DeviceBuf<u16>,
    output: DeviceBuf<u16>,
}

impl Fusion {
    fn load(store: &GgufWeightStore, stream: &CudaStream) -> Result<Self> {
        Ok(Self {
            embed_norm: load_f32_vram(store, "fusion.enorm.weight", stream)?,
            hidden_norm: load_f32_vram(store, "fusion.hnorm.weight", stream)?,
            project: load_projection(store, "fusion.eh_proj", stream)?,
            gate: load_f32_vram(store, "fusion.gate.weight", stream)?,
            embeds: DeviceBuf::alloc(BLOCK * D)?,
            input: DeviceBuf::alloc(2 * D)?,
            output: DeviceBuf::alloc(D)?,
        })
    }

    fn forward(&self, hidden: *const u16, stage: &Stage) -> Result<()> {
        let stream = &stage.stream;
        rmsnorm(
            self.embeds.as_ptr(),
            &self.embed_norm,
            self.input.as_ptr().cast_mut(),
            D,
            D,
            1,
            stream,
        )?;
        // SAFETY: The two independent normalized rows make one concatenated projection input.
        unsafe {
            rmsnorm(
                hidden,
                &self.hidden_norm,
                self.input.as_ptr().add(D).cast_mut(),
                D,
                D,
                1,
                stream,
            )?;
            check_cuda(
                self.project.project(
                    self.input.as_ptr(),
                    self.output.as_ptr().cast_mut(),
                    1,
                    stream.raw(),
                ),
                "DFly2 fusion projection",
            )?;
            check_cuda(
                ffi::ds_dfly2_fuse_expand(
                    self.embeds.as_ptr(),
                    self.output.as_ptr(),
                    self.gate.as_ptr(),
                    stage.collapsed.as_ptr().cast_mut(),
                    stage.residual.as_ptr().cast_mut(),
                    D as i32,
                    HC as i32,
                    stream.raw(),
                ),
                "DFly2 fusion and mHC expansion",
            )
        }
    }
}

struct Correction {
    hidden_norm: DeviceBuf<f32>,
    embed_norm: DeviceBuf<f32>,
    attention: Attention,
    block_gate: ProjectionWeight,
    block_gate_bias: DeviceBuf<f32>,
    block_rel_bias: DeviceBuf<f32>,
    block_sink: DeviceBuf<f32>,
    ffn: SwiGlu,
    scratch: AttentionScratch,
    ffn_scratch: SwiGluScratch,
    hidden: DeviceBuf<u16>,
    embedding: DeviceBuf<u16>,
    input: DeviceBuf<u16>,
    block_keys: DeviceBuf<u16>,
    gate: DeviceBuf<u16>,
    output: DeviceBuf<u16>,
    ffn_output: DeviceBuf<u16>,
}

impl Correction {
    fn load(store: &GgufWeightStore, stream: &CudaStream) -> Result<Self> {
        let weights = |name| load_f32_vram(store, &format!("corr.{name}.weight"), stream);
        Ok(Self {
            hidden_norm: weights("hidden_norm")?,
            embed_norm: weights("embed_norm")?,
            attention: Attention::load(store, "corr", stream)?,
            block_gate: load_projection(store, "corr.block_gate", stream)?,
            block_gate_bias: weights("block_gate_bias")?,
            block_rel_bias: weights("block_rel_bias")?,
            block_sink: weights("block_sinks")?,
            ffn: SwiGlu::load(store, "corr", "", stream)?,
            scratch: AttentionScratch::alloc(1)?,
            ffn_scratch: SwiGluScratch::alloc(1, D)?,
            hidden: DeviceBuf::alloc(BLOCK * D)?,
            embedding: DeviceBuf::alloc(D)?,
            input: DeviceBuf::alloc(2 * D)?,
            block_keys: DeviceBuf::alloc(BLOCK * KV)?,
            gate: DeviceBuf::alloc(HEADS)?,
            output: DeviceBuf::alloc(D)?,
            ffn_output: DeviceBuf::alloc(D)?,
        })
    }

    fn forward(
        &self,
        stage: &Stage,
        slot: usize,
        rows: &DraftRows,
        stream: &CudaStream,
    ) -> Result<()> {
        let s = stream.raw();
        // SAFETY: Slot order ensures all causal keys were written earlier on this stream.
        unsafe {
            let hidden = self.hidden.as_ptr().add(slot * D);
            rmsnorm(
                hidden,
                &self.hidden_norm,
                self.input.as_ptr().cast_mut(),
                D,
                D,
                1,
                stream,
            )?;
            rmsnorm(
                self.embedding.as_ptr(),
                &self.embed_norm,
                self.input.as_ptr().add(D).cast_mut(),
                D,
                D,
                1,
                stream,
            )?;
            let rows = DraftRows {
                count: 1,
                positions: rows.positions.add(slot),
                rope: rows.rope,
            };
            self.attention.project_qkv(
                self.input.as_ptr(),
                self.block_keys.as_ptr().add(slot * KV).cast_mut(),
                &self.scratch,
                &rows,
                stream,
            )?;
            // The anchor contributes the first causal key but does not produce a proposal.
            if slot == 0 {
                return Ok(());
            }
            self.attention.read(
                &stage.kv,
                &stage.indices,
                &self.scratch,
                &rows,
                CONTEXT_WIDTH,
                stream,
            )?;
            check_cuda(
                self.block_gate
                    .project(self.input.as_ptr(), self.gate.as_ptr().cast_mut(), 1, s),
                "DFly2 correction gates",
            )?;
            check_cuda(
                ffi::ds_dfly2_add_block_attention(
                    self.scratch.q.as_ptr(),
                    self.block_keys.as_ptr(),
                    self.gate.as_ptr(),
                    self.block_gate_bias.as_ptr(),
                    self.block_rel_bias.as_ptr(),
                    self.block_sink.as_ptr(),
                    self.scratch.read.as_ptr().cast_mut(),
                    slot as i32,
                    s,
                ),
                "DFly2 correction causal attention",
            )?;
            self.attention
                .output(&self.scratch, &self.output, &rows, stream)?;
            self.ffn.forward(
                &self.input,
                &self.ffn_output,
                &self.ffn_scratch,
                1,
                D,
                0.0,
                stream,
            )?;
            check_cuda(
                ffi::ds_bf16_add_inplace(
                    self.output.as_ptr().cast_mut(),
                    self.ffn_output.as_ptr(),
                    D as i32,
                    s,
                ),
                "DFly2 correction sum",
            )?;
            check_cuda(
                ffi::ds_bf16_add_inplace(self.output.as_ptr().cast_mut(), hidden, D as i32, s),
                "DFly2 correction residual",
            )
        }
    }
}

fn rmsnorm(
    input: *const u16,
    weight: &DeviceBuf<f32>,
    output: *mut u16,
    input_stride: usize,
    output_stride: usize,
    rows: usize,
    stream: &CudaStream,
) -> Result<()> {
    // Callers pass initialized input and writable output of the width of the norm weight.
    check_cuda(
        unsafe {
            ffi::ds_dfly2_rmsnorm_bf16(
                input,
                input_stride as i32,
                weight.as_ptr(),
                output,
                output_stride as i32,
                rows as i32,
                weight.len() as i32,
                ds41::RMS_NORM_EPS,
                1,
                stream.raw(),
            )
        },
        "DFly2 RMS norm",
    )
}

fn embed(
    table: &GgufEmbedding,
    tokens: *const u32,
    out: &DeviceBuf<u16>,
    rows: usize,
    stream: &CudaStream,
) -> Result<()> {
    // SAFETY: The target's mapped lookup table and the validated token rows outlive the stream.
    check_cuda(
        unsafe {
            ffi::ds_gguf_embed_expand_hc_bf16_checked(
                table.format as i32,
                tokens,
                table.packed.as_ptr(),
                out.as_ptr().cast_mut(),
                rows as i32,
                D as i32,
                1,
                ds41::VOCAB_SIZE as u64,
                stream.raw(),
            )
        },
        "DFly2 token embedding",
    )
}

impl Dfly2 {
    pub(super) fn load(store: &GgufWeightStore, rig: &RigCluster) -> Result<Self> {
        let mut staging = PinnedHostBuf::alloc(GGUF_UPLOAD_CHUNK_BYTES)?;
        let mut stages = Vec::with_capacity(GPUS.len());
        for (index, gpu) in GPUS.into_iter().enumerate() {
            rig.set_device(gpu)?;
            stages.push(Stage::load(store, index, &mut staging)?);
        }
        let stages: [Stage; 3] = stages
            .try_into()
            .ok()
            .context("expected three DFly2 stages")?;
        rig.set_device(GPUS[0])?;
        let fusion = Fusion::load(store, &stages[0].stream)?;
        rig.set_device(GGUF_HEAD_GPU)?;
        let correction_stream = rig.create_stream()?;
        let correction = Correction::load(store, &correction_stream)?;
        let output_norm = load_f32_vram(store, "output_norm.weight", &correction_stream)?;
        Ok(Self {
            stages,
            fusion,
            correction,
            correction_stream,
            output_norm,
            tokens: PinnedHostBuf::alloc(BLOCK)?,
            positions: PinnedHostBuf::alloc(BLOCK)?,
            temperature: PinnedHostBuf::alloc(1)?,
            top_p: PinnedHostBuf::alloc(1)?,
            random: PinnedHostBuf::alloc(PROPOSALS)?,
            logits: DeviceBuf::alloc(PROPOSALS * ds41::VOCAB_SIZE)?,
            reject_params: PinnedHostBuf::alloc(PROPOSALS + 3)?,
            reject_tokens: PinnedHostBuf::alloc(BLOCK)?,
            reject_count: PinnedHostBuf::alloc(1)?,
            correction_graphs: std::array::from_fn(|_| RefCell::new(GgufDecodeGraph::Cold)),
        })
    }

    pub(super) fn proposals(&self) -> *const u32 {
        self.tokens.as_ptr().wrapping_add(1)
    }

    pub(super) fn drain(&self, rig: &RigCluster) {
        for (gpu, stage) in GPUS.into_iter().zip(&self.stages) {
            if rig.set_device(gpu).is_ok() {
                let _ = stage.stream.sync();
            }
        }
    }

    pub(super) fn prepare_context(
        &self,
        layer: usize,
        indices: *const i32,
        local: *const u16,
        compressed: *const u16,
        window_capacity: usize,
        rig: &RigCluster,
    ) -> Result<()> {
        let stage = &self.stages[layer];
        rig.set_device(GPUS[layer])?;
        // SAFETY: The input indices name rows in the two target KV segments. Both segments
        // are mapped or peer accessible and remain live until draft execution finishes.
        check_cuda(
            unsafe {
                ffi::ds_dfly2_prepare_context(
                    indices,
                    local,
                    compressed,
                    stage.kv.as_ptr().cast_mut(),
                    stage.indices.as_ptr().cast_mut(),
                    window_capacity as i32,
                    CONTEXT_WIDTH as i32,
                    stage.stream.raw(),
                )
            },
            "DFly2 target context gather",
        )
    }

    pub(super) fn draft(
        &mut self,
        rig: &RigCluster,
        table: &GgufEmbedding,
        head: &ProjectionWeight,
        hidden: *const u16,
        rope: *const f32,
        anchor: (u32, usize),
        temperature: f32,
        top_p: f32,
        random: [f32; PROPOSALS],
        mut observer: Option<&mut DraftObserver<'_>>,
    ) -> Result<[u32; PROPOSALS]> {
        #[cfg(test)]
        let mut replay_profile = if observer.is_none() {
            tests::DraftReplayProfile::start(self, temperature)
        } else {
            None
        };
        let (token, position) = anchor;
        self.tokens.as_mut_slice().fill(MASK);
        self.tokens.as_mut_slice()[0] = token;
        for (offset, pos) in self.positions.as_mut_slice().iter_mut().enumerate() {
            *pos = i32::try_from(position + offset)?;
        }
        self.temperature.as_mut_slice()[0] = temperature;
        self.top_p.as_mut_slice()[0] = top_p;
        self.random.as_mut_slice().copy_from_slice(&random);
        let rows = DraftRows {
            count: BLOCK,
            positions: self.positions.as_ptr(),
            rope,
        };

        for (index, gpu) in GPUS.into_iter().enumerate() {
            let stage = &self.stages[index];
            let stream = &stage.stream;
            rig.set_device(gpu)?;
            if index == 0 {
                embed(
                    table,
                    self.tokens.as_ptr(),
                    &self.fusion.embeds,
                    BLOCK,
                    stream,
                )?;
                self.fusion.forward(hidden, stage)?;
                if let Some(observe) = observer.as_deref_mut() {
                    observe("fusion", &stage.collapsed, stream)?;
                }
            } else {
                let previous = &self.stages[index - 1];
                // SAFETY: The previous stage has synchronized both handoff tensors.
                unsafe {
                    for (dst, src) in [
                        (&stage.collapsed, &previous.collapsed),
                        (&stage.residual, &previous.residual),
                    ] {
                        rig.memcpy_peer_async(
                            dst.as_ptr().cast_mut().cast(),
                            gpu,
                            src.as_ptr().cast(),
                            GPUS[index - 1],
                            dst.len() * size_of::<u16>(),
                            stream,
                        )?;
                    }
                }
            }
            if let Some(observe) = observer.as_deref_mut() {
                let label = ["blk.0", "blk.1", "blk.2"][index];
                stage.forward(
                    &rows,
                    if index == 0 {
                        Some(&mut *observe)
                    } else {
                        None
                    },
                )?;
                observe(label, &stage.collapsed, stream)?;
            } else {
                stage
                    .graph
                    .borrow_mut()
                    .enqueue(stream, |_| stage.forward(&rows, None))?;
            }
            stream.sync()?;
            #[cfg(test)]
            if let Some(profile) = &mut replay_profile {
                profile.record(index);
            }
        }

        // The final draft stage has synchronized its hidden state and context.
        // The correction kernels read them through peer access on the LM head GPU.
        rig.set_device(GGUF_HEAD_GPU)?;
        let stream = &self.correction_stream;
        let stochastic = temperature > 0.0;
        if observer.is_some() {
            self.correct_and_sample(table, head, &rows, stochastic, observer)?;
        } else {
            self.correction_graphs[usize::from(stochastic)]
                .borrow_mut()
                .enqueue(stream, |_| {
                    self.correct_and_sample(table, head, &rows, stochastic, None)
                })?;
        }
        stream.sync()?;
        #[cfg(test)]
        if let Some(mut profile) = replay_profile {
            profile.record(GPUS.len());
            profile.print();
        }
        let mut result = [0; PROPOSALS];
        result.copy_from_slice(&self.tokens.as_slice()[1..]);
        Ok(result)
    }

    fn correct_and_sample(
        &self,
        table: &GgufEmbedding,
        head: &ProjectionWeight,
        rows: &DraftRows,
        stochastic: bool,
        mut observer: Option<&mut DraftObserver<'_>>,
    ) -> Result<()> {
        let stage = &self.stages[2];
        let stream = &self.correction_stream;
        rmsnorm(
            stage.collapsed.as_ptr(),
            &self.output_norm,
            self.correction.hidden.as_ptr().cast_mut(),
            D,
            D,
            BLOCK,
            stream,
        )?;
        if let Some(observe) = observer.as_deref_mut() {
            observe("output_norm", &self.correction.hidden, stream)?;
        }
        for slot in 0..BLOCK {
            // Slot zero and slot one both use the anchor embedding.
            let previous = slot.saturating_sub(1);
            // SAFETY: Tokens and logits stay live on the stream. Each sample is written before the next lookup.
            unsafe {
                embed(
                    table,
                    self.tokens.as_ptr().add(previous),
                    &self.correction.embedding,
                    1,
                    stream,
                )?;
                self.correction.forward(stage, slot, rows, stream)?;
                if slot == 0 {
                    continue;
                }
                if let Some(observe) = observer.as_deref_mut() {
                    observe(
                        ["corr.1", "corr.2", "corr.3", "corr.4", "corr.5"][previous],
                        &self.correction.output,
                        stream,
                    )?;
                }
                let logits = self
                    .logits
                    .as_ptr()
                    .add(previous * ds41::VOCAB_SIZE)
                    .cast_mut();
                let vocab = ds41::VOCAB_SIZE as i32;
                check_cuda(
                    head.project_f32(self.correction.output.as_ptr(), logits, 1, stream.raw()),
                    "DFly2 LM head",
                )?;
                let output = self.tokens.as_ptr().add(slot).cast_mut();
                let status = if stochastic {
                    ffi::ds_sample_top_p_f32(
                        logits,
                        self.temperature.as_ptr(),
                        self.top_p.as_ptr(),
                        self.random.as_ptr().add(previous),
                        output,
                        1,
                        vocab,
                        stream.raw(),
                    )
                } else {
                    ffi::ds_argmax_f32(logits, output, 1, vocab, stream.raw())
                };
                check_cuda(status, "DFly2 sample proposal")?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
