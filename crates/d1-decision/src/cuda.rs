//! Safe Rust bindings for native SM 12.0 (`sm_120a`) RTX PRO 2000 Blackwell CUDA kernels.

use std::ffi::{CStr, c_void};
use std::marker::PhantomData;

use anyhow::{Result, bail};

/// Verified UUID of this host's NVIDIA RTX PRO 2000 Blackwell (SM 12.0, 16 GiB).
pub const RTX2000_UUID: &str = "GPU-286193ac-34a5-bcf6-1b1d-516e184c0e00";
/// Verified UUID of this host's NVIDIA GB300 — NEVER allowed in the d1-decision process.
pub const GB300_UUID: &str = "GPU-266a22fe-380a-3200-afa4-40faf996ff4a";

pub mod ffi {
    use std::ffi::c_void;

    pub type D1Stream = *mut c_void;

    unsafe extern "C" {
        pub fn d1_cuda_init_rtx2000(
            out_device_id: *mut i32,
            out_free_bytes: *mut usize,
            out_total_bytes: *mut usize,
        ) -> i32;
        pub fn d1_cuda_mem_info(out_free_bytes: *mut usize, out_total_bytes: *mut usize) -> i32;
        pub fn d1_cuda_malloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
        pub fn d1_cuda_free(ptr: *mut c_void) -> i32;
        pub fn d1_cuda_memcpy_h2d(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            stream: D1Stream,
        ) -> i32;
        pub fn d1_cuda_memcpy_d2h(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            stream: D1Stream,
        ) -> i32;
        pub fn d1_cuda_stream_create(out_stream: *mut D1Stream) -> i32;
        pub fn d1_cuda_stream_destroy(stream: D1Stream) -> i32;
        pub fn d1_cuda_stream_sync(stream: D1Stream) -> i32;
        pub fn d1_cuda_last_error_str() -> *const libc::c_char;

        pub fn d1_cublaslt_bf16_gemm(
            a_bf16: *const u16,
            b_bf16: *const u16,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            beta: f32,
            stream: D1Stream,
        ) -> i32;

        pub fn d1_cublaslt_bf16_gemm_f32(
            a_bf16: *const u16,
            b_bf16: *const u16,
            c_f32: *mut f32,
            m: i32,
            n: i32,
            k: i32,
            stream: D1Stream,
        ) -> i32;

        pub fn d1_embed_gather_bf16(
            embed_table: *const u16,
            token_ids: *const i32,
            out_bf16: *mut u16,
            t: i32,
            d: i32,
            stream: D1Stream,
        ) -> i32;

        pub fn d1_rmsnorm_bf16(
            x_bf16: *const u16,
            weight_bf16: *const u16,
            out_bf16: *mut u16,
            t: i32,
            d: i32,
            eps: f32,
            stream: D1Stream,
        ) -> i32;

        pub fn d1_gather_rmsnorm_bf16(
            x_bf16: *const u16,
            leaf_indices: *const i32,
            weight_bf16: *const u16,
            out_bf16: *mut u16,
            n_leaves: i32,
            d: i32,
            eps: f32,
            stream: D1Stream,
        ) -> i32;

        pub fn d1_shortconv_tree_bf16(
            bcu_bf16: *const u16,
            conv_w_bf16: *const u16,
            out_bf16: *mut u16,
            prev1: *const i32,
            prev2: *const i32,
            t: i32,
            d: i32,
            stream: D1Stream,
        ) -> i32;

        pub fn d1_qk_norm_rope_bf16(
            q_bf16: *mut u16,
            k_bf16: *mut u16,
            q_norm_w: *const u16,
            k_norm_w: *const u16,
            positions: *const i32,
            t: i32,
            num_q_heads: i32,
            num_kv_heads: i32,
            eps: f32,
            rope_theta: f32,
            stream: D1Stream,
        ) -> i32;

        pub fn d1_tree_gqa_attn_bf16(
            q_bf16: *const u16,
            k_bf16: *const u16,
            v_bf16: *const u16,
            out_bf16: *mut u16,
            branch_start: *const i32,
            trunk_len: i32,
            t: i32,
            num_q_heads: i32,
            num_kv_heads: i32,
            scale: f32,
            stream: D1Stream,
        ) -> i32;

        pub fn d1_swiglu_split_bf16(
            gate_up_bf16: *const u16,
            out_bf16: *mut u16,
            t: i32,
            inter_size: i32,
            stream: D1Stream,
        ) -> i32;

        pub fn d1_qk_norm_rope_qkv_bf16(
            qkv_bf16: *mut u16,
            q_norm_w: *const u16,
            k_norm_w: *const u16,
            positions: *const i32,
            t: i32,
            num_q_heads: i32,
            num_kv_heads: i32,
            eps: f32,
            rope_theta: f32,
            stream: D1Stream,
        ) -> i32;

        pub fn d1_tree_gqa_attn_qkv_bf16(
            qkv_bf16: *const u16,
            out_bf16: *mut u16,
            branch_start: *const i32,
            trunk_len: i32,
            t: i32,
            num_q_heads: i32,
            num_kv_heads: i32,
            scale: f32,
            stream: D1Stream,
        ) -> i32;

        pub fn d1_readout_logits_f32(
            leaves_norm_bf16: *const u16,
            embed_table_bf16: *const u16,
            target_tok_ids: *const i32,
            out_logits_f32: *mut f32,
            n_leaves: i32,
            n_toks: i32,
            d: i32,
            stream: D1Stream,
        ) -> i32;
    }
}

pub fn check_cuda(code: i32, op: &str) -> Result<()> {
    if code == 0 {
        return Ok(());
    }
    let msg = unsafe {
        let p = ffi::d1_cuda_last_error_str();
        if p.is_null() {
            "unknown CUDA error".to_string()
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    };
    bail!("CUDA error in {op}: code={code} ({msg})");
}

/// Enforce RTX PRO 2000 Blackwell process isolation BEFORE CUDA initialization.
/// Rejects conflicting GB300 UUID or ATS modality; otherwise pins `CUDA_VISIBLE_DEVICES`
/// exclusively to `RTX2000_UUID` so this process can never touch GB300.
pub fn enforce_rtx2000_env() -> Result<()> {
    if let Ok(vis) = std::env::var("CUDA_VISIBLE_DEVICES")
        && vis.contains(GB300_UUID) {
            bail!(
                "refusing to start d1-decision with GB300 in CUDA_VISIBLE_DEVICES ({vis});                  d1-decision runs exclusively on RTX PRO 2000 ({RTX2000_UUID})"
            );
        }
    if let Ok(mod_val) = std::env::var("CUDA_DEVICE_MODALITY")
        && mod_val.eq_ignore_ascii_case("ATS") {
            bail!(
                "refusing to start d1-decision with CUDA_DEVICE_MODALITY=ATS;                  never mix GB300 ATS with RTX PRO 2000 HMM"
            );
        }
    // SAFETY: called once at startup before any threads or CUDA contexts exist.
    unsafe {
        std::env::set_var("CUDA_VISIBLE_DEVICES", RTX2000_UUID);
    }
    Ok(())
}

#[derive(Debug, Clone, Copy)]
pub struct Rtx2000Device {
    pub device_id: i32,
    pub initial_free_bytes: usize,
    pub total_bytes: usize,
}

impl Rtx2000Device {
    pub fn init() -> Result<Self> {
        let mut dev = -1i32;
        let mut free_b = 0usize;
        let mut total_b = 0usize;
        let code = unsafe { ffi::d1_cuda_init_rtx2000(&raw mut dev, &raw mut free_b, &raw mut total_b) };
        if code == -2 {
            bail!(
                "NVIDIA RTX PRO 2000 Blackwell (SM 12.0, UUID {RTX2000_UUID}) not visible as sole CUDA device"
            );
        }
        check_cuda(code, "d1_cuda_init_rtx2000")?;
        Ok(Self {
            device_id: dev,
            initial_free_bytes: free_b,
            total_bytes: total_b,
        })
    }

    pub fn mem_info() -> Result<(usize, usize)> {
        let mut free_b = 0usize;
        let mut total_b = 0usize;
        check_cuda(
            unsafe { ffi::d1_cuda_mem_info(&raw mut free_b, &raw mut total_b) },
            "d1_cuda_mem_info",
        )?;
        Ok((free_b, total_b))
    }
}

pub struct CudaStream {
    raw: ffi::D1Stream,
}

unsafe impl Send for CudaStream {}
unsafe impl Sync for CudaStream {}

impl CudaStream {
    pub fn new() -> Result<Self> {
        let mut raw = std::ptr::null_mut();
        check_cuda(unsafe { ffi::d1_cuda_stream_create(&raw mut raw) }, "stream_create")?;
        Ok(Self { raw })
    }

    pub fn raw(&self) -> ffi::D1Stream {
        self.raw
    }

    pub fn sync(&self) -> Result<()> {
        check_cuda(unsafe { ffi::d1_cuda_stream_sync(self.raw) }, "stream_sync")
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let _ = ffi::d1_cuda_stream_destroy(self.raw);
            }
        }
    }
}

pub struct DeviceBuf<T: Copy> {
    ptr: *mut T,
    len: usize,
    _marker: PhantomData<T>,
}

unsafe impl<T: Copy + Send> Send for DeviceBuf<T> {}
unsafe impl<T: Copy + Sync> Sync for DeviceBuf<T> {}

impl<T: Copy> DeviceBuf<T> {
    pub fn alloc(len: usize) -> Result<Self> {
        let bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| anyhow::anyhow!("DeviceBuf size overflow"))?;
        let mut raw: *mut c_void = std::ptr::null_mut();
        if bytes > 0 {
            check_cuda(unsafe { ffi::d1_cuda_malloc(&raw mut raw, bytes) }, "cudaMalloc")?;
        }
        Ok(Self {
            ptr: raw.cast::<T>(),
            len,
            _marker: PhantomData,
        })
    }

    pub fn as_ptr(&self) -> *const T {
        self.ptr
    }

    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn copy_from_host(&mut self, src: &[T], stream: &CudaStream) -> Result<()> {
        if src.len() > self.len {
            bail!("H2D copy overflow: src={} > dst={}", src.len(), self.len);
        }
        let bytes = std::mem::size_of_val(src);
        if bytes == 0 {
            return Ok(());
        }
        check_cuda(
            unsafe {
                ffi::d1_cuda_memcpy_h2d(
                    self.ptr.cast::<c_void>(),
                    src.as_ptr().cast::<c_void>(),
                    bytes,
                    stream.raw(),
                )
            },
            "memcpy_h2d",
        )
    }

    pub fn copy_from_bytes(&mut self, src: &[u8], stream: &CudaStream) -> Result<()> {
        let cap_bytes = self.len * std::mem::size_of::<T>();
        if src.len() > cap_bytes {
            bail!("H2D byte copy overflow: src={} > dst={cap_bytes}", src.len());
        }
        if src.is_empty() {
            return Ok(());
        }
        check_cuda(
            unsafe {
                ffi::d1_cuda_memcpy_h2d(
                    self.ptr.cast::<c_void>(),
                    src.as_ptr().cast::<c_void>(),
                    src.len(),
                    stream.raw(),
                )
            },
            "memcpy_h2d_bytes",
        )
    }

    pub fn copy_to_host(&self, dst: &mut [T], stream: &CudaStream) -> Result<()> {
        if dst.len() > self.len {
            bail!("D2H copy overflow: dst={} > src={}", dst.len(), self.len);
        }
        let bytes = std::mem::size_of_val(dst);
        if bytes == 0 {
            return Ok(());
        }
        check_cuda(
            unsafe {
                ffi::d1_cuda_memcpy_d2h(
                    dst.as_mut_ptr().cast::<c_void>(),
                    self.ptr as *const c_void,
                    bytes,
                    stream.raw(),
                )
            },
            "memcpy_d2h",
        )
    }
}

impl<T: Copy> Drop for DeviceBuf<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = ffi::d1_cuda_free(self.ptr.cast::<c_void>());
            }
        }
    }
}
