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

    /// Queues the Q/KV input projection, Q and KV norms, Q output projection and `RoPE` for
    /// `rows.count` draft rows on `stream`, writing the roped keys to `keys`.
    ///
    /// # Safety
    ///
    /// `input` must hold `rows.count` complete hidden rows, `keys` must have room for
    /// `rows.count * KV` values, `scratch` must have been allocated for at least
    /// `rows.count` rows, and `rows.positions` / `rows.rope` must cover every row. All of
    /// them must stay live until `stream` has run the queued work, and the caller orders
    /// every other access to them on that stream.
    pub(super) unsafe fn project_qkv(
        &self,
        input: *const u16,
        keys: *mut u16,
        scratch: &AttentionScratch,
        rows: &DraftRows,
        stream: &CudaStream,
    ) -> Result<()> {
        let s = stream.raw();
        let n = crate::nums::count_i32(rows.count);
        let qkv_stride = crate::nums::count_i32(LOW_Q + KV);
        let low_q = crate::nums::count_i32(LOW_Q);
        let kv = crate::nums::count_i32(KV);
        let rope_dim = crate::nums::count_i32(ds41::QK_ROPE_HEAD_DIM);
        check_cuda(
            // SAFETY: `input` holds `n` hidden rows and `qkv_low` holds `n` rows of
            // `LOW_Q + KV` (caller contract); the projection is ordered on `s`.
            unsafe {
                self.qkv_in
                    .project(input, scratch.qkv_low.as_ptr().cast_mut(), n, s)
            },
            "DFly2 Q/KV input projection",
        )?;
        check_cuda(
            // SAFETY: Reads the first `LOW_Q` columns of each `qkv_low` row written above on
            // the same stream, and writes `n` rows of `LOW_Q` into `q_norm`, which the
            // scratch sizes for at least `n` rows.
            unsafe {
                ffi::ds_dfly2_rmsnorm_bf16(
                    scratch.qkv_low.as_ptr(),
                    qkv_stride,
                    self.q_norm.as_ptr(),
                    scratch.q_norm.as_ptr().cast_mut(),
                    low_q,
                    n,
                    low_q,
                    ds41::RMS_NORM_EPS,
                    0,
                    s,
                )
            },
            "DFly2 Q norm",
        )?;
        check_cuda(
            // SAFETY: Reads the last `KV` columns of each `qkv_low` row (starting at column
            // `LOW_Q`) and writes `n` rows of `KV` into `keys` (caller contract); ordered on
            // `s` after the input projection.
            unsafe {
                ffi::ds_dfly2_rmsnorm_bf16(
                    scratch.qkv_low.as_ptr().wrapping_add(LOW_Q),
                    qkv_stride,
                    self.kv_norm.as_ptr(),
                    keys,
                    kv,
                    n,
                    kv,
                    ds41::RMS_NORM_EPS,
                    0,
                    s,
                )
            },
            "DFly2 KV norm",
        )?;
        check_cuda(
            // SAFETY: `q_norm` holds `n` normed rows written above and `q` holds `n` rows of
            // `Q`; both are scratch buffers sized for at least `n` rows, ordered on `s`.
            unsafe {
                self.q_out
                    .project(scratch.q_norm.as_ptr(), scratch.q.as_ptr().cast_mut(), n, s)
            },
            "DFly2 Q output projection",
        )?;
        check_cuda(
            // SAFETY: Ropes the `n` key rows in `keys` in place, reading one position and one
            // RoPE table row per draft row (caller contract); ordered on `s`.
            unsafe {
                ffi::ds_rope_bf16(keys, rows.rope, rows.positions, n, 1, kv, rope_dim, 0, s)
            },
            "DFly2 key RoPE",
        )?;
        check_cuda(
            // SAFETY: Ropes the `n` query rows of `HEADS` heads in `q` in place, with the same
            // positions and table as the keys; ordered on `s`.
            unsafe {
                ffi::ds_rope_bf16(
                    scratch.q.as_ptr().cast_mut(),
                    rows.rope,
                    rows.positions,
                    n,
                    crate::nums::count_i32(HEADS),
                    kv,
                    rope_dim,
                    0,
                    s,
                )
            },
            "DFly2 query RoPE",
        )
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
                    crate::nums::count_i32(rows.count),
                    crate::nums::count_i32(key_count),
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
        let n = crate::nums::count_i32(rows.count);
        // Device arrays hold a complete attention output for each row.
        check_cuda(
            // SAFETY: Inverse-ropes the `n` attention rows in `read` in place, using the
            // positions and table that roped the queries; ordered on `s` after the read.
            unsafe {
                ffi::ds_rope_bf16(
                    scratch.read.as_ptr().cast_mut(),
                    rows.rope,
                    rows.positions,
                    n,
                    crate::nums::count_i32(HEADS),
                    crate::nums::count_i32(KV),
                    crate::nums::count_i32(ds41::QK_ROPE_HEAD_DIM),
                    1,
                    s,
                )
            },
            "DFly2 inverse RoPE",
        )?;
        check_cuda(
            // SAFETY: `read` holds `n` attention rows and `grouped` holds `n` rows of
            // `O_GROUPS * O_LORA_RANK`; both scratch buffers are sized for these rows.
            unsafe {
                self.out_a.project_grouped(
                    scratch.read.as_ptr(),
                    scratch.grouped.as_ptr().cast_mut(),
                    n,
                    s,
                )
            },
            "DFly2 grouped attention output",
        )?;
        check_cuda(
            // SAFETY: `grouped` holds the `n` rows written above on `s`, and `output` holds
            // one hidden row per draft row.
            unsafe {
                self.out_b
                    .project(scratch.grouped.as_ptr(), output.as_ptr().cast_mut(), n, s)
            },
            "DFly2 attention output",
        )
    }
}
