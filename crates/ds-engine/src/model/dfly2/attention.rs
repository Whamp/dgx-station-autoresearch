use super::{
    CudaStream, DeviceBuf, GgufWeightStore, HEADS, KV, LOW_Q, ProjectionWeight, Q, Result,
    check_cuda, ds41, ffi, load_f32_vram, load_projection, load_stacked_projections,
};

pub(super) struct Attention {
    qkv_in: ProjectionWeight,
    q_norm: DeviceBuf<f32>,
    q_out: ProjectionWeight,
    kv_norm: DeviceBuf<f32>,
    sink: DeviceBuf<f32>,
    out_a: ProjectionWeight,
    out_b: ProjectionWeight,
}

pub(super) struct AttentionScratch {
    pub(super) qkv_low: DeviceBuf<u16>,
    pub(super) q_norm: DeviceBuf<u16>,
    pub(super) q: DeviceBuf<u16>,
    pub(super) read: DeviceBuf<u16>,
    grouped: DeviceBuf<u16>,
}

impl AttentionScratch {
    pub(super) fn alloc(rows: usize) -> Result<Self> {
        Ok(Self {
            qkv_low: DeviceBuf::alloc(rows * (LOW_Q + KV))?,
            q_norm: DeviceBuf::alloc(rows * LOW_Q)?,
            q: DeviceBuf::alloc(rows * Q)?,
            read: DeviceBuf::alloc(rows * Q)?,
            grouped: DeviceBuf::alloc(rows * ds41::O_GROUPS * ds41::O_LORA_RANK)?,
        })
    }
}

pub(super) struct DraftRows {
    pub(super) count: usize,
    pub(super) positions: *const i32,
    pub(super) rope: *const f32,
}

impl Attention {
    pub(super) fn load(store: &GgufWeightStore, prefix: &str, stream: &CudaStream) -> Result<Self> {
        Ok(Self {
            qkv_in: load_stacked_projections(
                store,
                &format!("{prefix}.attn_q_a"),
                &format!("{prefix}.attn_kv"),
                stream,
            )?,
            q_norm: load_f32_vram(store, &format!("{prefix}.attn_q_a_norm.weight"), stream)?,
            q_out: load_projection(store, &format!("{prefix}.attn_q_b"), stream)?,
            kv_norm: load_f32_vram(store, &format!("{prefix}.attn_kv_a_norm.weight"), stream)?,
            sink: load_f32_vram(store, &format!("{prefix}.attn_sinks.weight"), stream)?,
            out_a: load_projection(store, &format!("{prefix}.attn_output_a"), stream)?,
            out_b: load_projection(store, &format!("{prefix}.attn_output_b"), stream)?,
        })
    }

    // All device ranges are sized from the checkpoint layout. Each caller orders their access on one stream.
    pub(super) unsafe fn project_qkv(
        &self,
        input: *const u16,
        keys: *mut u16,
        scratch: &AttentionScratch,
        rows: &DraftRows,
        stream: &CudaStream,
    ) -> Result<()> {
        let s = stream.raw();
        let n = rows.count as i32;
        unsafe {
            check_cuda(
                self.qkv_in
                    .project(input, scratch.qkv_low.as_ptr().cast_mut(), n, s),
                "DFly2 Q/KV input projection",
            )?;
            check_cuda(
                ffi::ds_dfly2_rmsnorm_bf16(
                    scratch.qkv_low.as_ptr(),
                    (LOW_Q + KV) as i32,
                    self.q_norm.as_ptr(),
                    scratch.q_norm.as_ptr().cast_mut(),
                    LOW_Q as i32,
                    n,
                    LOW_Q as i32,
                    ds41::RMS_NORM_EPS,
                    0,
                    s,
                ),
                "DFly2 Q norm",
            )?;
            check_cuda(
                ffi::ds_dfly2_rmsnorm_bf16(
                    scratch.qkv_low.as_ptr().add(LOW_Q),
                    (LOW_Q + KV) as i32,
                    self.kv_norm.as_ptr(),
                    keys,
                    KV as i32,
                    n,
                    KV as i32,
                    ds41::RMS_NORM_EPS,
                    0,
                    s,
                ),
                "DFly2 KV norm",
            )?;
            check_cuda(
                self.q_out
                    .project(scratch.q_norm.as_ptr(), scratch.q.as_ptr().cast_mut(), n, s),
                "DFly2 Q output projection",
            )?;
            check_cuda(
                ffi::ds_rope_bf16(
                    keys,
                    rows.rope,
                    rows.positions,
                    n,
                    1,
                    KV as i32,
                    ds41::QK_ROPE_HEAD_DIM as i32,
                    0,
                    s,
                ),
                "DFly2 key RoPE",
            )?;
            check_cuda(
                ffi::ds_rope_bf16(
                    scratch.q.as_ptr().cast_mut(),
                    rows.rope,
                    rows.positions,
                    n,
                    HEADS as i32,
                    KV as i32,
                    ds41::QK_ROPE_HEAD_DIM as i32,
                    0,
                    s,
                ),
                "DFly2 query RoPE",
            )
        }
    }

    pub(super) fn read(
        &self,
        kv: &DeviceBuf<u16>,
        index: &DeviceBuf<i32>,
        scratch: &AttentionScratch,
        rows: &DraftRows,
        key_count: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        // SAFETY: Indices name initialized keys or contain -1. Correction reads one row.
        check_cuda(
            unsafe {
                ffi::ds_dfly2_sparse_mla_bf16(
                    scratch.q.as_ptr(),
                    kv.as_ptr(),
                    self.sink.as_ptr(),
                    index.as_ptr(),
                    scratch.read.as_ptr().cast_mut(),
                    rows.count as i32,
                    key_count as i32,
                    stream.raw(),
                )
            },
            "DFly2 latent attention",
        )
    }

    pub(super) fn output(
        &self,
        scratch: &AttentionScratch,
        output: &DeviceBuf<u16>,
        rows: &DraftRows,
        stream: &CudaStream,
    ) -> Result<()> {
        let s = stream.raw();
        let n = rows.count as i32;
        // SAFETY: Device arrays hold a complete attention output for each row.
        unsafe {
            check_cuda(
                ffi::ds_rope_bf16(
                    scratch.read.as_ptr().cast_mut(),
                    rows.rope,
                    rows.positions,
                    n,
                    HEADS as i32,
                    KV as i32,
                    ds41::QK_ROPE_HEAD_DIM as i32,
                    1,
                    s,
                ),
                "DFly2 inverse RoPE",
            )?;
            check_cuda(
                self.out_a.project_grouped(
                    scratch.read.as_ptr(),
                    scratch.grouped.as_ptr().cast_mut(),
                    n,
                    s,
                ),
                "DFly2 grouped attention output",
            )?;
            check_cuda(
                self.out_b
                    .project(scratch.grouped.as_ptr(), output.as_ptr().cast_mut(), n, s),
                "DFly2 attention output",
            )
        }
    }
}
