//! Safe RTX PRO 2000 Blackwell (`SM120a`) CUDA + cuBLAS wrappers for `ds-embed`.

use std::ffi::c_void;
use std::marker::PhantomData;

use anyhow::{Result, bail};

pub const RTX2000_UUID: &str = "GPU-286193ac-34a5-bcf6-1b1d-516e184c0e00";

#[expect(non_camel_case_types)]
pub type embed_stream_t = *mut c_void;
#[expect(non_camel_case_types)]
pub type embed_cublas_t = *mut c_void;

unsafe extern "C" {
    pub fn embed_cuda_set_device(dev: i32) -> i32;
    pub fn embed_cuda_mem_info(free_b: *mut usize, total_b: *mut usize) -> i32;
    pub fn embed_cuda_malloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
    pub fn embed_cuda_free(ptr: *mut c_void) -> i32;
    pub fn embed_cuda_memcpy_h2d(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        st: embed_stream_t,
    ) -> i32;
    pub fn embed_cuda_memcpy_d2h(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        st: embed_stream_t,
    ) -> i32;
    pub fn embed_stream_create(st: *mut embed_stream_t) -> i32;
    pub fn embed_stream_sync(st: embed_stream_t) -> i32;
    pub fn embed_stream_destroy(st: embed_stream_t) -> i32;
    pub fn embed_cublas_create(h: *mut embed_cublas_t, st: embed_stream_t) -> i32;
    pub fn embed_cublas_destroy(h: embed_cublas_t) -> i32;
    pub fn embed_gemm_bf16(
        h: embed_cublas_t,
        a: *const u16,
        b: *const u16,
        c: *mut u16,
        m: i32,
        n: i32,
        k: i32,
    ) -> i32;
    pub fn embed_rmsnorm_bf16(
        x: *const u16,
        w: *const u16,
        y: *mut u16,
        rows: i32,
        d: i32,
        eps: f32,
        st: embed_stream_t,
    ) -> i32;
    pub fn embed_qkv_qk_norm_rope_bf16(
        qkv: *mut u16,
        q_norm_w: *const u16,
        k_norm_w: *const u16,
        cos_tab: *const f32,
        sin_tab: *const f32,
        seq_len: i32,
        nq: i32,
        nkv: i32,
        hd: i32,
        eps: f32,
        st: embed_stream_t,
    ) -> i32;
    pub fn embed_gqa_causal_attn_bf16(
        qkv: *const u16,
        out: *mut u16,
        seq_len: i32,
        nq: i32,
        nkv: i32,
        hd: i32,
        st: embed_stream_t,
    ) -> i32;
    pub fn embed_swiglu_packed_bf16(
        gate_up: *const u16,
        out: *mut u16,
        rows: i32,
        inter: i32,
        st: embed_stream_t,
    ) -> i32;
    pub fn embed_residual_add_bf16(
        dst: *mut u16,
        src: *const u16,
        n: usize,
        st: embed_stream_t,
    ) -> i32;
}

#[inline]
pub fn check(code: i32, op: &str) -> Result<()> {
    if code == 0 {
        Ok(())
    } else {
        bail!("CUDA/cuBLAS error in {op}: code={code}")
    }
}

/// Enforce RTX PRO 2000 Blackwell isolation before CUDA init (never mix GB300 ATS!).
pub fn enforce_rtx2000_guard() -> Result<()> {
    if let Ok(vis) = std::env::var("CUDA_VISIBLE_DEVICES") {
        if vis != RTX2000_UUID {
            bail!(
                "ds-embed requires CUDA_VISIBLE_DEVICES={RTX2000_UUID}, got {vis:?} (refusing to touch GB300)"
            );
        }
    } else {
        unsafe {
            std::env::set_var("CUDA_VISIBLE_DEVICES", RTX2000_UUID);
        }
    }
    if std::env::var_os("CUDA_DEVICE_MODALITY").is_some() {
        unsafe {
            std::env::remove_var("CUDA_DEVICE_MODALITY");
        }
    }
    check(unsafe { embed_cuda_set_device(0) }, "cudaSetDevice(0)")
}

pub struct CudaStream(embed_stream_t);
unsafe impl Send for CudaStream {}

impl CudaStream {
    pub fn new() -> Result<Self> {
        let mut s = std::ptr::null_mut();
        check(unsafe { embed_stream_create(&raw mut s) }, "stream_create")?;
        Ok(Self(s))
    }
    pub fn raw(&self) -> embed_stream_t {
        self.0
    }
    pub fn sync(&self) -> Result<()> {
        check(unsafe { embed_stream_sync(self.0) }, "stream_sync")
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                let _ = embed_stream_destroy(self.0);
            }
        }
    }
}

pub struct CublasHandle(embed_cublas_t);
unsafe impl Send for CublasHandle {}

impl CublasHandle {
    pub fn new(st: &CudaStream) -> Result<Self> {
        let mut h = std::ptr::null_mut();
        check(unsafe { embed_cublas_create(&raw mut h, st.raw()) }, "cublas_create")?;
        Ok(Self(h))
    }
    pub fn raw(&self) -> embed_cublas_t {
        self.0
    }
}

impl Drop for CublasHandle {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                let _ = embed_cublas_destroy(self.0);
            }
        }
    }
}

pub struct DeviceBuf<T> {
    ptr: *mut T,
    len: usize,
    _marker: PhantomData<T>,
}
unsafe impl<T: Send> Send for DeviceBuf<T> {}

impl<T> DeviceBuf<T> {
    pub fn alloc(len: usize) -> Result<Self> {
        let bytes = len.max(1) * std::mem::size_of::<T>();
        let mut raw = std::ptr::null_mut();
        check(unsafe { embed_cuda_malloc(&raw mut raw, bytes) }, "cudaMalloc")?;
        Ok(Self {
            ptr: raw.cast(),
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
    pub fn copy_from_host(&mut self, src: &[T], st: &CudaStream) -> Result<()> {
        let bytes = std::mem::size_of_val(src);
        check(
            unsafe { embed_cuda_memcpy_h2d(self.ptr.cast(), src.as_ptr().cast(), bytes, st.raw()) },
            "memcpy_h2d",
        )
    }
    pub fn copy_to_host(&self, dst: &mut [T], st: &CudaStream) -> Result<()> {
        let bytes = std::mem::size_of_val(dst);
        check(
            unsafe { embed_cuda_memcpy_d2h(dst.as_mut_ptr().cast(), self.ptr.cast(), bytes, st.raw()) },
            "memcpy_d2h",
        )
    }
}

impl<T> Drop for DeviceBuf<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = embed_cuda_free(self.ptr.cast());
            }
        }
    }
}
