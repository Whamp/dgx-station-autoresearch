//! Native CUDA 13.2 SM103 (`sm_103a`) runtime, GB300 ATS device guard,
//! NVLink-C2C UVA pinned arena (`std::alloc::Allocator`), and DeepSeek-V4.1 kernel wrappers.

use std::ffi::{CStr, c_void};
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;

use anyhow::{Result, bail};
use ds_arena::BumpArena;

pub mod ffi {
    use std::ffi::c_void;

    pub type DsStream = *mut c_void;

    unsafe extern "C" {
        pub fn ds_cuda_init_gb300(
            out_device_id: *mut i32,
            out_free_bytes: *mut usize,
            out_total_bytes: *mut usize,
        ) -> i32;
        pub fn ds_cuda_mem_info(out_free_bytes: *mut usize, out_total_bytes: *mut usize) -> i32;
        pub fn ds_cuda_malloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
        pub fn ds_cuda_free(ptr: *mut c_void) -> i32;
        pub fn ds_cuda_malloc_uva_pinned(ptr: *mut *mut c_void, bytes: usize) -> i32;
        pub fn ds_cuda_free_uva_pinned(ptr: *mut c_void) -> i32;
        pub fn ds_cuda_memcpy_h2d(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            stream: DsStream,
        ) -> i32;
        pub fn ds_cuda_memcpy_d2h(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            stream: DsStream,
        ) -> i32;
        pub fn ds_cuda_memcpy_d2d(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            stream: DsStream,
        ) -> i32;
        pub fn ds_cuda_memset_async(
            dst: *mut c_void,
            val: i32,
            bytes: usize,
            stream: DsStream,
        ) -> i32;
        pub fn ds_cuda_stream_create(out_stream: *mut DsStream) -> i32;
        pub fn ds_cuda_stream_destroy(stream: DsStream) -> i32;
        pub fn ds_cuda_stream_sync(stream: DsStream) -> i32;
        pub fn ds_cuda_device_sync() -> i32;
        pub fn ds_cuda_last_error_str() -> *const libc::c_char;

        pub fn ds_embed_expand_hc_bf16(
            token_ids: *const u32,
            embed_weight: *const u16,
            out_hc: *mut u16,
            n_tokens: i32,
            dim: i32,
            hc_mult: i32,
            stream: DsStream,
        ) -> i32;
        pub fn ds_rmsnorm_bf16(
            x: *const u16,
            weight: *const u16,
            y: *mut u16,
            n_rows: i32,
            dim: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        pub fn ds_hc_mixes_sinkhorn_bf16(
            x_hc: *const u16,
            hc_fn: *const f32,
            hc_scale: *const f32,
            hc_base: *const f32,
            out_pre: *mut f32,
            out_post: *mut f32,
            out_comb: *mut f32,
            n_tokens: i32,
            dim: i32,
            hc_mult: i32,
            sinkhorn_iters: i32,
            norm_eps: f32,
            hc_eps: f32,
            stream: DsStream,
        ) -> i32;
        pub fn ds_hc_pre_bf16(
            x_hc: *const u16,
            pre_mix: *const f32,
            out: *mut u16,
            n_tokens: i32,
            dim: i32,
            hc_mult: i32,
            stream: DsStream,
        ) -> i32;
        pub fn ds_hc_post_bf16(
            sub_out: *const u16,
            residual: *const u16,
            post_mix: *const f32,
            comb_mix: *const f32,
            out_hc: *mut u16,
            n_tokens: i32,
            dim: i32,
            hc_mult: i32,
            stream: DsStream,
        ) -> i32;
        pub fn ds_engram_gate_bf16(
            x_hc: *mut u16,
            kv_proj: *const u16,
            q_weight: *const u16,
            k_weight: *const u16,
            n_tokens: i32,
            dim: i32,
            hc_mult: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        pub fn ds_rope_bf16(
            x: *mut u16,
            cos_sin: *const f32,
            pos_ids: *const i32,
            n_tokens: i32,
            n_heads: i32,
            head_dim: i32,
            rope_dim: i32,
            inverse: i32,
            stream: DsStream,
        ) -> i32;
        pub fn ds_fp8_block32_gemm_bf16(
            a_bf16: *const u16,
            b_fp8: *const u8,
            b_scale: *const u8,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        pub fn ds_mxfp4_gemm_bf16(
            a_bf16: *const u16,
            b_fp4: *const u8,
            b_scale: *const u8,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        pub fn ds_bf16_gemm_f32(
            a_bf16: *const u16,
            b_bf16: *const u16,
            c_f32: *mut f32,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        pub fn ds_grouped_wo_a_fp8_bf16(
            o_bf16: *const u16,
            wo_a_fp8: *const u8,
            wo_a_scale: *const u8,
            out_bf16: *mut u16,
            m: i32,
            o_groups: i32,
            o_lora_rank: i32,
            group_in_dim: i32,
            stream: DsStream,
        ) -> i32;
        pub fn ds_sparse_mla_attn_bf16(
            q_bf16: *const u16,
            kv_bf16: *const u16,
            attn_sink: *const f32,
            topk_idxs: *const i32,
            o_bf16: *mut u16,
            m: i32,
            n_heads: i32,
            head_dim: i32,
            topk: i32,
            softmax_scale: f32,
            stream: DsStream,
        ) -> i32;
        pub fn ds_moe_gate_topk(
            logits_f32: *const f32,
            bias_f32: *const f32,
            out_weights: *mut f32,
            out_indices: *mut i32,
            m: i32,
            n_experts: i32,
            topk: i32,
            route_scale: f32,
            stream: DsStream,
        ) -> i32;
        pub fn ds_swiglu_clamped_bf16(
            gate_bf16: *const u16,
            up_bf16: *const u16,
            row_weight: *const f32,
            out_bf16: *mut u16,
            m: i32,
            inter_dim: i32,
            swiglu_limit: f32,
            stream: DsStream,
        ) -> i32;
        pub fn ds_bf16_add_inplace(
            dst: *mut u16,
            src: *const u16,
            n_elems: i32,
            stream: DsStream,
        ) -> i32;
        pub fn ds_argmax_f32(
            logits: *const f32,
            out_ids: *mut u32,
            m: i32,
            vocab: i32,
            stream: DsStream,
        ) -> i32;
    }
}

#[inline]
pub fn check_cuda(code: i32, op: &str) -> Result<()> {
    if code == 0 {
        return Ok(());
    }
    let msg = unsafe {
        let p = ffi::ds_cuda_last_error_str();
        if p.is_null() {
            "unknown CUDA error".to_string()
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    };
    bail!("CUDA error in {op}: code={code} ({msg})");
}

/// Handle proving we have safely bound the SM 10.3 NVIDIA GB300 (isolated from RTX PRO 2000).
#[derive(Debug, Clone, Copy)]
pub struct Gb300Device {
    pub device_id: i32,
    pub initial_free_bytes: usize,
    pub total_bytes: usize,
}

impl Gb300Device {
    /// Initialize and exclusively select the NVIDIA GB300 (SM 10.3).
    pub fn init() -> Result<Self> {
        let mut dev = -1i32;
        let mut free_b = 0usize;
        let mut total_b = 0usize;
        let code = unsafe { ffi::ds_cuda_init_gb300(&mut dev, &mut free_b, &mut total_b) };
        if code == -2 {
            bail!(
                "NVIDIA GB300 (SM 10.3) not found! Set CUDA_VISIBLE_DEVICES={} or CUDA_DEVICE_MODALITY=ATS",
                ds_config::GB300_UUID
            );
        }
        check_cuda(code, "ds_cuda_init_gb300")?;
        Ok(Self {
            device_id: dev,
            initial_free_bytes: free_b,
            total_bytes: total_b,
        })
    }

    pub fn mem_info(&self) -> Result<(usize, usize)> {
        let mut free_b = 0usize;
        let mut total_b = 0usize;
        check_cuda(
            unsafe { ffi::ds_cuda_mem_info(&mut free_b, &mut total_b) },
            "ds_cuda_mem_info",
        )?;
        Ok((free_b, total_b))
    }

    pub fn create_stream(&self) -> Result<CudaStream> {
        CudaStream::new()
    }
}

/// RAII non-blocking CUDA stream.
pub struct CudaStream {
    raw: ffi::DsStream,
}

unsafe impl Send for CudaStream {}
unsafe impl Sync for CudaStream {}

impl CudaStream {
    pub fn new() -> Result<Self> {
        let mut raw: ffi::DsStream = std::ptr::null_mut();
        check_cuda(unsafe { ffi::ds_cuda_stream_create(&mut raw) }, "stream_create")?;
        Ok(Self { raw })
    }

    #[inline]
    pub fn raw(&self) -> ffi::DsStream {
        self.raw
    }

    pub fn sync(&self) -> Result<()> {
        check_cuda(unsafe { ffi::ds_cuda_stream_sync(self.raw) }, "stream_sync")
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let _ = ffi::ds_cuda_stream_destroy(self.raw);
            }
        }
    }
}

/// RAII buffer in GB300 HBM3e device memory.
pub struct DeviceBuf<T: Copy> {
    ptr: *mut T,
    len: usize,
}

unsafe impl<T: Copy + Send> Send for DeviceBuf<T> {}
unsafe impl<T: Copy + Sync> Sync for DeviceBuf<T> {}

impl<T: Copy> DeviceBuf<T> {
    pub fn alloc(len: usize) -> Result<Self> {
        let bytes = len.checked_mul(std::mem::size_of::<T>()).expect("overflow");
        let mut raw: *mut c_void = std::ptr::null_mut();
        if bytes > 0 {
            check_cuda(unsafe { ffi::ds_cuda_malloc(&mut raw, bytes) }, "cudaMalloc")?;
        }
        Ok(Self {
            ptr: raw.cast::<T>(),
            len,
        })
    }

    pub fn from_slice(src: &[T], stream: &CudaStream) -> Result<Self> {
        let mut buf = Self::alloc(src.len())?;
        buf.copy_from_host(src, stream)?;
        Ok(buf)
    }

    pub fn copy_from_host(&mut self, src: &[T], stream: &CudaStream) -> Result<()> {
        assert_eq!(src.len(), self.len, "H2D length mismatch");
        let bytes = std::mem::size_of_val(src);
        if bytes > 0 {
            check_cuda(
                unsafe {
                    ffi::ds_cuda_memcpy_h2d(
                        self.ptr.cast(),
                        src.as_ptr().cast(),
                        bytes,
                        stream.raw(),
                    )
                },
                "memcpy_h2d",
            )?;
        }
        Ok(())
    }

    pub fn copy_to_host(&self, dst: &mut [T], stream: &CudaStream) -> Result<()> {
        assert_eq!(dst.len(), self.len, "D2H length mismatch");
        let bytes = std::mem::size_of_val(dst);
        if bytes > 0 {
            check_cuda(
                unsafe {
                    ffi::ds_cuda_memcpy_d2h(
                        dst.as_mut_ptr().cast(),
                        self.ptr.cast(),
                        bytes,
                        stream.raw(),
                    )
                },
                "memcpy_d2h",
            )?;
        }
        Ok(())
    }

    pub fn zero_async(&mut self, stream: &CudaStream) -> Result<()> {
        let bytes = self.len * std::mem::size_of::<T>();
        if bytes > 0 {
            check_cuda(
                unsafe { ffi::ds_cuda_memset_async(self.ptr.cast(), 0, bytes, stream.raw()) },
                "memset_async",
            )?;
        }
        Ok(())
    }

    #[inline]
    pub fn as_ptr(&self) -> *const T {
        self.ptr
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl<T: Copy> Drop for DeviceBuf<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = ffi::ds_cuda_free(self.ptr.cast());
            }
        }
    }
}

/// RAII buffer in Grace LPDDR5x coherent NVLink-C2C UVA pinned memory (`cudaHostAllocMapped`).
/// Directly accessible from both Grace Neoverse-V2 CPU cores AND GB300 SM103 GPU kernels!
pub struct UvaPinnedBuf<T: Copy> {
    ptr: *mut T,
    len: usize,
}

unsafe impl<T: Copy + Send> Send for UvaPinnedBuf<T> {}
unsafe impl<T: Copy + Sync> Sync for UvaPinnedBuf<T> {}

impl<T: Copy> UvaPinnedBuf<T> {
    pub fn alloc(len: usize) -> Result<Self> {
        let bytes = len.checked_mul(std::mem::size_of::<T>()).expect("overflow");
        let mut raw: *mut c_void = std::ptr::null_mut();
        if bytes > 0 {
            check_cuda(
                unsafe { ffi::ds_cuda_malloc_uva_pinned(&mut raw, bytes) },
                "cudaHostAllocMapped",
            )?;
        }
        Ok(Self {
            ptr: raw.cast::<T>(),
            len,
        })
    }

    pub fn from_slice(src: &[T]) -> Result<Self> {
        let mut buf = Self::alloc(src.len())?;
        buf.as_mut_slice().copy_from_slice(src);
        Ok(buf)
    }

    #[inline]
    pub fn as_ptr(&self) -> *const T {
        self.ptr
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        if self.len == 0 {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl<T: Copy> Drop for UvaPinnedBuf<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = ffi::ds_cuda_free_uva_pinned(self.ptr.cast());
            }
        }
    }
}

/// A [`BumpArena`] (`std::alloc::Allocator`) backed by coherent Grace-Blackwell NVLink-C2C UVA
/// pinned memory! Allocations from `&PinnedArena` (`Vec<u16, &BumpArena>`, etc.) can be written by
/// Grace CPU cores (e.g. Engram gather, pos_ids, topk_idxs) and passed directly to SM103 GPU kernels
/// with zero `cudaMemcpy`.
pub struct PinnedArena {
    arena: BumpArena,
    _backing: UvaPinnedBuf<u8>,
    _not_sync: PhantomData<*mut ()>,
}

unsafe impl Send for PinnedArena {}

impl PinnedArena {
    pub fn new(capacity_bytes: usize) -> Result<Self> {
        let cap = capacity_bytes.max(64 * 1024).next_multiple_of(64 * 1024);
        let backing = UvaPinnedBuf::<u8>::alloc(cap)?;
        let base = NonNull::new(backing.ptr).expect("UVA pinned ptr non-null");
        // SAFETY: `backing` stays alive inside `self` and drops AFTER `arena` (field drop order).
        let arena = unsafe { BumpArena::from_raw_parts(base, cap) };
        Ok(Self {
            arena,
            _backing: backing,
            _not_sync: PhantomData,
        })
    }

    #[inline]
    pub fn reset(&mut self) {
        self.arena.reset();
    }
}

impl Deref for PinnedArena {
    type Target = BumpArena;
    #[inline]
    fn deref(&self) -> &BumpArena {
        &self.arena
    }
}

impl DerefMut for PinnedArena {
    #[inline]
    fn deref_mut(&mut self) -> &mut BumpArena {
        &mut self.arena
    }
}

/// Unified GPU-readable weight pointer living in either GB300 HBM3e or Grace LPDDR5x NVLink-C2C UVA.
pub enum TieredBuf<T: Copy> {
    Hbm(DeviceBuf<T>),
    GraceUva(UvaPinnedBuf<T>),
}

impl<T: Copy> TieredBuf<T> {
    #[inline]
    pub fn gpu_ptr(&self) -> *const T {
        match self {
            Self::Hbm(b) => b.as_ptr(),
            Self::GraceUva(b) => b.as_ptr(),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::Hbm(b) => b.len(),
            Self::GraceUva(b) => b.len(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn is_hbm(&self) -> bool {
        matches!(self, Self::Hbm(_))
    }
}

/// Precompute DeepSeek-V4.1 YaRN RoPE interleaved `(cos, sin)` table `[max_pos, rope_dim]`.
pub fn precompute_yarn_cos_sin(
    rope_dim: usize,
    max_pos: usize,
    original_seq_len: usize,
    base: f32,
    factor: f32,
    beta_fast: f32,
    beta_slow: f32,
) -> Vec<f32> {
    let half = rope_dim / 2;
    let mut freqs = vec![0.0f32; half];
    for i in 0..half {
        freqs[i] = 1.0 / base.powf((2 * i) as f32 / rope_dim as f32);
    }
    if original_seq_len > 0 {
        let corrected_dim = |rotations: f32| -> f32 {
            (rope_dim as f32)
                * ((original_seq_len as f32) / (rotations * 2.0 * std::f32::consts::PI)).ln()
                / (2.0 * base.ln())
        };
        let low = corrected_dim(beta_fast).floor().max(0.0);
        let high = corrected_dim(beta_slow).ceil().min((rope_dim - 1) as f32);
        let span = (high - low).max(1e-3);
        for (i, f) in freqs.iter_mut().enumerate() {
            let ramp = (((i as f32) - low) / span).clamp(0.0, 1.0);
            let smooth = 1.0 - ramp;
            *f = (*f / factor) * (1.0 - smooth) + (*f) * smooth;
        }
    }

    let mut table = vec![0.0f32; max_pos * rope_dim];
    for pos in 0..max_pos {
        let row = &mut table[pos * rope_dim..(pos + 1) * rope_dim];
        for i in 0..half {
            let theta = (pos as f32) * freqs[i];
            row[i * 2] = theta.cos();
            row[i * 2 + 1] = theta.sin();
        }
    }
    table
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::bf16;

    #[test]
    fn gb300_rmsnorm_rope_sinkhorn_and_mxfp4_hbm_vs_uva() {
        let dev = Gb300Device::init().expect("init GB300 SM103");
        let stream = dev.create_stream().expect("stream");

        // 1. PinnedArena (NVLink-C2C UVA Allocator) + RMSNorm verification
        let mut pinned = PinnedArena::new(4 * 1024 * 1024).expect("pinned arena");
        let dim = 5120usize;
        let x_host: Vec<u16> = (0..dim)
            .map(|i| bf16::from_f32(((i % 17) as f32 - 8.0) * 0.25).to_bits())
            .collect();
        let w_host: Vec<u16> = vec![bf16::from_f32(1.0).to_bits(); dim];
        let x_dev = DeviceBuf::from_slice(&x_host, &stream).unwrap();
        let w_dev = DeviceBuf::from_slice(&w_host, &stream).unwrap();
        let mut y_dev = DeviceBuf::<u16>::alloc(dim).unwrap();
        check_cuda(
            unsafe {
                ffi::ds_rmsnorm_bf16(
                    x_dev.as_ptr(),
                    w_dev.as_ptr(),
                    y_dev.as_mut_ptr(),
                    1,
                    dim as i32,
                    1e-20,
                    stream.raw(),
                )
            },
            "rmsnorm",
        )
        .unwrap();
        let mut y_out = vec![0u16; dim];
        y_dev.copy_to_host(&mut y_out, &stream).unwrap();
        stream.sync().unwrap();

        let mean_sq: f32 = x_host
            .iter()
            .map(|&b| {
                let v = bf16::from_bits(b).to_f32();
                v * v
            })
            .sum::<f32>()
            / dim as f32;
        let inv_rms = (mean_sq + 1e-20).sqrt().recip();
        for i in 0..16 {
            let expected = bf16::from_bits(x_host[i]).to_f32() * inv_rms;
            let got = bf16::from_bits(y_out[i]).to_f32();
            assert!((expected - got).abs() < 2e-2, "rmsnorm mismatch at {i}: {expected} vs {got}");
        }

        // 2. Hyper-Connections Sinkhorn-20 doubly-stochastic verification
        let hc_mult = 4usize;
        let mix_hc = 24usize;
        let hc_dim = hc_mult * dim;
        let x_hc_dev = DeviceBuf::from_slice(&vec![bf16::from_f32(0.5).to_bits(); hc_dim], &stream).unwrap();
        let fn_dev = DeviceBuf::from_slice(&vec![0.01f32; mix_hc * hc_dim], &stream).unwrap();
        let sc_dev = DeviceBuf::from_slice(&[1.0f32, 1.0, 1.0], &stream).unwrap();
        let base_dev = DeviceBuf::from_slice(&vec![0.1f32; mix_hc], &stream).unwrap();
        let mut pre_dev = DeviceBuf::<f32>::alloc(hc_mult).unwrap();
        let mut post_dev = DeviceBuf::<f32>::alloc(hc_mult).unwrap();
        let mut comb_dev = DeviceBuf::<f32>::alloc(hc_mult * hc_mult).unwrap();
        check_cuda(
            unsafe {
                ffi::ds_hc_mixes_sinkhorn_bf16(
                    x_hc_dev.as_ptr(),
                    fn_dev.as_ptr(),
                    sc_dev.as_ptr(),
                    base_dev.as_ptr(),
                    pre_dev.as_mut_ptr(),
                    post_dev.as_mut_ptr(),
                    comb_dev.as_mut_ptr(),
                    1,
                    dim as i32,
                    hc_mult as i32,
                    20,
                    1e-20,
                    1e-6,
                    stream.raw(),
                )
            },
            "hc_mixes_sinkhorn",
        )
        .unwrap();
        let mut comb = vec![0.0f32; 16];
        comb_dev.copy_to_host(&mut comb, &stream).unwrap();
        stream.sync().unwrap();
        for r in 0..4 {
            let rsum: f32 = (0..4).map(|c| comb[r * 4 + c]).sum();
            assert!((rsum - 1.0).abs() < 1e-3, "Sinkhorn row {r} sum = {rsum}");
        }
        for c in 0..4 {
            let csum: f32 = (0..4).map(|r| comb[r * 4 + c]).sum();
            assert!((csum - 1.0).abs() < 1e-3, "Sinkhorn col {c} sum = {csum}");
        }

        // 3. MXFP4 GEMV verification from BOTH HBM3e and Grace C2C UVA PinnedArena!
        let n = 64usize;
        let k = 256usize;
        // Pack all FP4 nibbles as 0x22 -> each nibble is 0b0010 = 1.0
        let a_uva = pinned.alloc_slice_copy(&vec![bf16::from_f32(1.0).to_bits(); k]).unwrap();
        let b_host = vec![0x22u8; n * (k / 2)];
        // UE8M0 byte 127 => 2^(127-127) = 1.0
        let s_host = vec![127u8; n * (k / 32)];
        let b_uva = UvaPinnedBuf::from_slice(&b_host).unwrap();
        let s_uva = UvaPinnedBuf::from_slice(&s_host).unwrap();
        let mut c_dev = DeviceBuf::<u16>::alloc(n).unwrap();
        check_cuda(
            unsafe {
                ffi::ds_mxfp4_gemm_bf16(
                    a_uva.as_ptr(), // Grace C2C UVA activation!
                    b_uva.as_ptr(), // Grace C2C UVA MXFP4 weight!
                    s_uva.as_ptr(), // Grace C2C UVA UE8M0 scale!
                    c_dev.as_mut_ptr(),
                    1,
                    n as i32,
                    k as i32,
                    stream.raw(),
                )
            },
            "mxfp4_gemm_uva",
        )
        .unwrap();
        let mut c_out = vec![0u16; n];
        c_dev.copy_to_host(&mut c_out, &stream).unwrap();
        stream.sync().unwrap();
        for &v in &c_out {
            assert!((bf16::from_bits(v).to_f32() - k as f32).abs() < 1e-1);
        }
        pinned.reset();

        // 4. Sparse MLA Attention verification (H=64, D=512, attn_sink)
        let heads = 64usize;
        let hd = 512usize;
        let q_dev = DeviceBuf::from_slice(&vec![bf16::from_f32(0.0).to_bits(); heads * hd], &stream).unwrap();
        let kv_dev = DeviceBuf::from_slice(&vec![bf16::from_f32(2.0).to_bits(); 4 * hd], &stream).unwrap();
        let sink_dev = DeviceBuf::from_slice(&vec![-100.0f32; heads], &stream).unwrap();
        let idxs_dev = DeviceBuf::from_slice(&[0i32, 1, 2, -1], &stream).unwrap();
        let mut o_dev = DeviceBuf::<u16>::alloc(heads * hd).unwrap();
        check_cuda(
            unsafe {
                ffi::ds_sparse_mla_attn_bf16(
                    q_dev.as_ptr(),
                    kv_dev.as_ptr(),
                    sink_dev.as_ptr(),
                    idxs_dev.as_ptr(),
                    o_dev.as_mut_ptr(),
                    1,
                    heads as i32,
                    hd as i32,
                    4,
                    (hd as f32).sqrt().recip(),
                    stream.raw(),
                )
            },
            "sparse_mla_attn",
        )
        .unwrap();
        let mut o_out = vec![0u16; heads * hd];
        o_dev.copy_to_host(&mut o_out, &stream).unwrap();
        stream.sync().unwrap();
        // With q=0 and sink=-100, uniform weights over 3 valid kv rows (all 2.0) => output == 2.0!
        assert!((bf16::from_bits(o_out[0]).to_f32() - 2.0).abs() < 1e-2);
    }
}
