//! CUDA 12.4 runtime and Ampere kernels for the four RTX 3090 GPUs on server60.
//! Includes BF16 and GGUF inference, mapped host memory, and peer transfers.

use std::ffi::{CStr, OsStr, c_void};
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;

use anyhow::{Result, bail};
use ds_arena::BumpArena;

mod kv_host;
mod nums;
pub use kv_host::{HOST_PIN_CHUNK_BYTES, HostPinning, SlotPinnedHostBuf};
use nums::size_f32;

pub mod ffi {
    //! Raw C ABI of the CUDA kernel archive built from `csrc/`.
    //!
    //! Unless its return type says otherwise, each function returns a CUDA runtime status code,
    //! `0` on success. Functions that take a stream queue their work on it and return without
    //! waiting for it.

    use std::ffi::c_void;

    /// Opaque `cudaStream_t` handle.
    pub type DsStream = *mut c_void;
    /// Opaque `cudaEvent_t` handle.
    pub type DsEvent = *mut c_void;
    /// Opaque `cudaGraphExec_t` handle.
    pub type DsGraphExec = *mut c_void;

    /// Eight group weight pointers passed by value in CUDA launch parameters.
    #[repr(C)]
    #[derive(Clone, Copy, Debug)]
    pub struct DsGgufSlicePtrs {
        /// Device weight pointers in group order.
        pub slices: [*const u8; 8],
    }

    /// Native GGUF expert descriptors for the device-side routing table.
    #[repr(C)]
    #[derive(Clone, Copy, Debug)]
    pub struct DsGgufExpertPtrs {
        /// Gate weight pointer.
        pub w1: *const u8,
        /// Down weight pointer.
        pub w2: *const u8,
        /// Up weight pointer.
        pub w3: *const u8,
        /// Gate weight format.
        pub dtype_w1: i32,
        /// Down weight format.
        pub dtype_w2: i32,
        /// Up weight format.
        pub dtype_w3: i32,
        /// 1 for local VRAM, 0 for mapped host memory.
        pub is_vram: i32,
    }

    /// Native MXFP4 expert descriptor in the device-side expert pointer table.
    #[repr(C)]
    #[derive(Clone, Copy, Debug)]
    pub struct DsMxfp4ExpertPtrs {
        /// Gate weight blocks.
        pub w1: *const u8,
        /// Gate weight E8M0 scales.
        pub w1_scale: *const u8,
        /// Down weight blocks.
        pub w2: *const u8,
        /// Down weight E8M0 scales.
        pub w2_scale: *const u8,
        /// Up weight blocks.
        pub w3: *const u8,
        /// Up weight E8M0 scales.
        pub w3_scale: *const u8,
        /// Nonzero when the weights are in device memory, zero for mapped host memory.
        pub is_hbm: i32,
    }

    // SAFETY: `DsMxfp4ExpertPtrs` only carries addresses for CUDA kernels. Rust code copies the
    // value but never dereferences its pointers, so sending or sharing it across threads cannot
    // race in Rust; the device reads the pointed-to memory in CUDA stream order.
    unsafe impl Send for DsMxfp4ExpertPtrs {}
    // SAFETY: as for `Send` above; shared references only allow copying the addresses.
    unsafe impl Sync for DsMxfp4ExpertPtrs {}

    /// One expert pointer table entry for [`ds_patch_expert_tables`] to overwrite.
    #[repr(C)]
    #[derive(Clone, Copy, Debug)]
    pub struct DsExpertPtrPatch {
        /// Device address of the table entry to overwrite.
        pub dst: *mut DsMxfp4ExpertPtrs,
        /// New descriptor for that entry.
        pub val: DsMxfp4ExpertPtrs,
    }

    // SAFETY: `DsExpertPtrPatch` only carries addresses for CUDA kernels. Rust code copies the
    // value but never dereferences its pointers, so sending or sharing it across threads cannot
    // race in Rust; the device reads the pointed-to memory in CUDA stream order.
    unsafe impl Send for DsExpertPtrPatch {}
    // SAFETY: as for `Send` above; shared references only allow copying the addresses.
    unsafe impl Sync for DsExpertPtrPatch {}

    /// One 384-bit expert residency mask for [`ds_patch_expert_tables`] to overwrite.
    #[repr(C)]
    #[derive(Clone, Copy, Debug)]
    pub struct DsMaskPatch {
        /// Device address of the six-word mask to overwrite.
        pub dst: *mut u64,
        /// New mask words, one bit per expert.
        pub bits: [u64; 6],
    }

    // SAFETY: `DsMaskPatch` only carries addresses for CUDA kernels. Rust code copies the value but
    // never dereferences its pointers, so sending or sharing it across threads cannot race in
    // Rust; the device reads the pointed-to memory in CUDA stream order.
    unsafe impl Send for DsMaskPatch {}
    // SAFETY: as for `Send` above; shared references only allow copying the addresses.
    unsafe impl Sync for DsMaskPatch {}

    /// Events and auxiliary stream for ping-pong copies of packed expert weights.
    #[repr(C)]
    #[derive(Debug)]
    pub struct DsGgufPrefillTransfer {
        /// Stream that reads the pinned weights.
        pub stream: DsStream,
        /// One copy completion event per packed staging bank.
        pub ready: [DsEvent; 2],
        /// One compute completion event per packed staging bank.
        pub consumed: [DsEvent; 2],
    }

    unsafe extern "C" {
        /// Queue a single-block kernel that writes `n_ptr` expert pointer patches and `n_mask`
        /// 384-bit residency mask patches into their device tables.
        pub fn ds_patch_expert_tables(
            ptr_patches: *const DsExpertPtrPatch,
            n_ptr: i32,
            mask_patches: *const DsMaskPatch,
            n_mask: i32,
            stream: DsStream,
        ) -> i32;
        /// Verify the four visible devices, query VRAM, and enable supported peer access.
        pub fn ds_cuda_init_rig4x3090(
            out_num_devices: *mut i32,
            out_free_bytes_4: *mut usize,
            out_total_bytes_4: *mut usize,
            out_p2p_mask: *mut i32,
        ) -> i32;
        /// Return the calling thread’s selected CUDA device ordinal.
        pub fn ds_cuda_get_device(out_device_id: *mut i32) -> i32;
        /// Select a CUDA device on the calling thread.
        pub fn ds_cuda_set_device(device_id: i32) -> i32;
        /// Read free and total bytes for a device and restore the previous selection.
        pub fn ds_cuda_mem_info_dev(
            device_id: i32,
            out_free_bytes: *mut usize,
            out_total_bytes: *mut usize,
        ) -> i32;
        /// Queue a raw peer copy between device allocations.
        pub fn ds_cuda_memcpy_peer_async(
            dst: *mut c_void,
            dst_dev: i32,
            src: *const c_void,
            src_dev: i32,
            bytes: usize,
            stream: DsStream,
        ) -> i32;
        /// Return CUDA’s description of a runtime status code.
        pub fn ds_cuda_error_str(code: i32) -> *const std::ffi::c_char;
        /// Queue the raw `Q8_0` GGUF GEMV with BF16 activations.
        pub fn ds_gguf_q8_0_gemv_bf16(
            input: *const u16,
            weights: *const u8,
            output: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// Queue the raw `Q6_K` GGUF GEMV with BF16 activations.
        pub fn ds_gguf_q6_k_gemv_bf16(
            input: *const u16,
            weights: *const u8,
            output: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// Queue the raw `Q5_K` GGUF GEMV with BF16 activations.
        pub fn ds_gguf_q5_k_gemv_bf16(
            input: *const u16,
            weights: *const u8,
            output: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// Queue the raw `Q4_K` GGUF GEMV with BF16 activations.
        pub fn ds_gguf_q4_k_gemv_bf16(
            input: *const u16,
            weights: *const u8,
            output: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// Queue the raw `IQ2_XXS` GGUF GEMV with BF16 activations.
        pub fn ds_gguf_iq2_xxs_gemv_bf16(
            input: *const u16,
            weights: *const u8,
            output: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// Queue the raw `IQ1_S` GGUF GEMV with BF16 activations.
        pub fn ds_gguf_iq1_s_gemv_bf16(
            input: *const u16,
            weights: *const u8,
            output: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// Queue the raw GGUF `IQ1_M` GEMV.
        pub fn ds_gguf_iq1_m_gemv_bf16(
            input: *const u16,
            weights: *const u8,
            output: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// Queue the raw GGUF `IQ2_S` GEMV.
        pub fn ds_gguf_iq2_s_gemv_bf16(
            input: *const u16,
            weights: *const u8,
            output: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// Queue the raw GGUF `IQ3_XXS` GEMV.
        pub fn ds_gguf_iq3_xxs_gemv_bf16(
            input: *const u16,
            weights: *const u8,
            output: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// Queue the raw GGUF `IQ3_S` GEMV.
        pub fn ds_gguf_iq3_s_gemv_bf16(
            input: *const u16,
            weights: *const u8,
            output: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// Queue the raw GGUF MXFP4 GEMV.
        pub fn ds_gguf_mxfp4_gemv_bf16(
            input: *const u16,
            weights: *const u8,
            output: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// Quantize BF16 activations to `q8_1` and project native GGUF weights.
        pub fn ds_gguf_q8_matmul(
            format: i32,
            input: *const u16,
            weights: DsGgufSlicePtrs,
            output: *mut u16,
            scratch: *mut u16,
            scratch_elems: usize,
            m: i32,
            n: i32,
            k: i32,
            groups: i32,
            tensor: i32,
            stream: DsStream,
        ) -> i32;
        /// Run a `q8_1` projection with FP32 output.
        pub fn ds_gguf_q8_matmul_f32(
            format: i32,
            input: *const u16,
            weights: DsGgufSlicePtrs,
            output: *mut f32,
            scratch: *mut u16,
            scratch_elems: usize,
            m: i32,
            n: i32,
            k: i32,
            groups: i32,
            tensor: i32,
            stream: DsStream,
        ) -> i32;
        /// Run routed gate, up and down projections with `q8_1` activations.
        pub fn ds_gguf_q8_moe(
            input: *const u16,
            ids: *const i32,
            weights: *const f32,
            experts: *const DsGgufExpertPtrs,
            intermediate: *mut u16,
            output: *mut f32,
            m: i32,
            top_k: i32,
            hidden: i32,
            inter: i32,
            limit: f32,
            n_experts: i32,
            gate_type: i32,
            down_type: i32,
            plan: *mut i32,
            partials: *mut f32,
            scratch: *mut u16,
            scratch_elems: usize,
            tensor: i32,
            stream: DsStream,
        ) -> i32;
        /// Queue the native GGUF projection with BF16 output.
        pub fn ds_gguf_gemv_bf16(
            format: i32,
            input: *const u16,
            weights: *const u8,
            output: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// Queue the native GGUF projection with FP32 output.
        pub fn ds_gguf_gemv_f32(
            format: i32,
            input: *const u16,
            weights: *const u8,
            output: *mut f32,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// Look up and replicate `Q4_K` embeddings.
        pub fn ds_gguf_q4_k_embed_expand_hc_bf16(
            token_ids: *const u32,
            embed: *const u8,
            output: *mut u16,
            n_tokens: i32,
            dim: i32,
            hc_mult: i32,
            stream: DsStream,
        ) -> i32;
        /// Look up and replicate `Q4_K` or `Q8_0` embeddings.
        pub fn ds_gguf_embed_expand_hc_bf16(
            format: i32,
            token_ids: *const u32,
            embed: *const u8,
            output: *mut u16,
            n_tokens: i32,
            dim: i32,
            hc_mult: i32,
            stream: DsStream,
        ) -> i32;
        /// Look up and replicate embeddings, with bounds-checked IDs.
        pub fn ds_gguf_embed_expand_hc_bf16_checked(
            format: i32,
            token_ids: *const u32,
            embed: *const u8,
            output: *mut u16,
            n_tokens: i32,
            dim: i32,
            hc_mult: i32,
            vocab_size: u64,
            stream: DsStream,
        ) -> i32;
        /// Project independent slices passed in a device pointer array.
        pub fn ds_gguf_grouped_wo_a_bf16(
            format: i32,
            input: *const u16,
            slices: *const *const u8,
            output: *mut u16,
            m: i32,
            groups: i32,
            k: i32,
            rank: i32,
            stream: DsStream,
        ) -> i32;
        /// Project up to eight independent slices passed by value.
        pub fn ds_gguf_grouped_wo_a_bf16_by_value(
            format: i32,
            input: *const u16,
            slices: DsGgufSlicePtrs,
            output: *mut u16,
            m: i32,
            groups: i32,
            k: i32,
            rank: i32,
            stream: DsStream,
        ) -> i32;
        /// Queue packed GGUF dequantization to FP16. Consumers must validate exactness.
        pub fn ds_gguf_dequant_to_f16(
            dtype: i32,
            weights: *const u8,
            output: *mut u16,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// Dequantize GGUF matrix rows to BF16.
        pub fn ds_gguf_dequant_to_bf16(
            format: i32,
            weights: *const u8,
            output: *mut u16,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// Queue BF16 prefill with caller-owned staging and native FP32 weight fallback.
        pub fn ds_gguf_gemm_bf16_prefill(
            format: i32,
            input: *const u16,
            weights: *const u8,
            output: *mut u16,
            scratch: *mut u16,
            scratch_elems: usize,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// Try single-pass BF16 weight prefill for a dense matrix or contiguous equal-sized groups.
        pub fn ds_gguf_bf16_weight_prefill(
            format: i32,
            input: *const u16,
            weights: *const u8,
            output: *mut u16,
            scratch: *mut u16,
            scratch_elems: usize,
            m: i32,
            n: i32,
            k: i32,
            groups: i32,
            stream: DsStream,
        ) -> i32;
        /// Queue both routed expert stages. Nonnegative IDs must index the expert table.
        pub fn ds_gguf_moe_routed_forward(
            input: *const u16,
            topk_ids: *const i32,
            topk_weights: *const f32,
            experts: *const DsGgufExpertPtrs,
            scratch: *mut u16,
            output: *mut f32,
            m: i32,
            top_k: i32,
            hidden: i32,
            inter: i32,
            swiglu_limit: f32,
            routed_scaling_factor: f32,
            zero_out: i32,
            stream: DsStream,
        ) -> i32;
        /// Queue both routed expert stages, with bounds-checked expert IDs.
        pub fn ds_gguf_moe_routed_forward_checked(
            input: *const u16,
            topk_ids: *const i32,
            topk_weights: *const f32,
            experts: *const DsGgufExpertPtrs,
            scratch: *mut u16,
            output: *mut f32,
            m: i32,
            top_k: i32,
            hidden: i32,
            inter: i32,
            swiglu_limit: f32,
            routed_scaling_factor: f32,
            zero_out: i32,
            n_experts: i32,
            stream: DsStream,
        ) -> i32;
        /// Count `i32` elements in grouped expert route-plan scratch.
        pub fn ds_gguf_moe_route_plan_elems(m: i32, top_k: i32, n_experts: i32) -> usize;
        /// Stage selected native Maya-S matrices in the existing decode-stage workspace.
        pub fn ds_gguf_iq3_decode_table(
            ids: *const i32,
            source: *const DsGgufExpertPtrs,
            scratch: *mut c_void,
            bytes: usize,
            count: i32,
            gate_type: i32,
            down_type: i32,
            selected: *mut *const DsGgufExpertPtrs,
            stream: DsStream,
        ) -> i32;
        /// Stage selected native Maya-S matrices across `n_routes` (1..=64) in the decode workspace.
        pub fn ds_gguf_iq3_decode_table_rows(
            ids: *const i32,
            n_routes: i32,
            source: *const DsGgufExpertPtrs,
            scratch: *mut c_void,
            bytes: usize,
            count: i32,
            gate_type: i32,
            down_type: i32,
            selected: *mut *const DsGgufExpertPtrs,
            stream: DsStream,
        ) -> i32;
        /// Queue uniform-format routed experts. Non-null plan and partials enable batch grouping.
        pub fn ds_gguf_moe_routed_forward_typed(
            input: *const u16,
            topk_ids: *const i32,
            topk_weights: *const f32,
            experts: *const DsGgufExpertPtrs,
            scratch: *mut u16,
            output: *mut f32,
            m: i32,
            top_k: i32,
            hidden: i32,
            inter: i32,
            swiglu_limit: f32,
            routed_scaling_factor: f32,
            zero_out: i32,
            n_experts: i32,
            dtype_w13: i32,
            dtype_w2: i32,
            route_plan: *mut i32,
            partials: *mut f32,
            stream: DsStream,
        ) -> i32;
        /// Overlap cold Maya-S expert PCI Express staging on `stage_stream` with VRAM-resident
        /// routed expert compute on `stream` for decode batches `m in 1..=8`.
        pub fn ds_gguf_moe_routed_decode_overlapped(
            input: *const u16,
            topk_ids: *const i32,
            topk_weights: *const f32,
            source_experts: *const DsGgufExpertPtrs,
            scratch: *mut u16,
            output: *mut f32,
            m: i32,
            top_k: i32,
            hidden: i32,
            inter: i32,
            swiglu_limit: f32,
            routed_scaling_factor: f32,
            zero_out: i32,
            n_experts: i32,
            dtype_w13: i32,
            dtype_w2: i32,
            route_plan: *mut i32,
            partials: *mut f32,
            staging_scratch: *mut c_void,
            staging_bytes: usize,
            ring: *mut c_void,
            ring_slots: i32,
            stream: DsStream,
            stage_stream: DsStream,
            ev_start: *mut c_void,
            ev_done: *mut c_void,
        ) -> i32;
        /// Bytes for one layer's decode ring with `slots` expert slots (0 if out of range).
        pub fn ds_gguf_decode_ring_layer_bytes(slots: i32) -> usize;
        /// Initialize `layers` consecutive decode rings at `base` as empty.
        pub fn ds_gguf_decode_ring_init(base: *mut c_void, layers: i32, slots: i32, stream: DsStream) -> i32;
        /// Queue eager grouped expert prefill with a pinned route-descriptor buffer per stream.
        pub fn ds_gguf_moe_routed_prefill(
            input: *const u16,
            topk_ids: *const i32,
            topk_weights: *const f32,
            experts: *const DsGgufExpertPtrs,
            host_experts: *const DsGgufExpertPtrs,
            scratch: *mut u16,
            output: *mut f32,
            m: i32,
            top_k: i32,
            hidden: i32,
            inter: i32,
            swiglu_limit: f32,
            n_experts: i32,
            dtype_w13: i32,
            dtype_w2: i32,
            route_plan: *mut i32,
            partials: *mut f32,
            staging: *mut u16,
            staging_elems: usize,
            bf16_expert_min_routes: i32,
            host_busy_groups: *mut u32,
            stream: DsStream,
            transfer: *const DsGgufPrefillTransfer,
            profile: i32,
        ) -> i32;
        #[link_name = "cudaStreamIsCapturing"]
        pub(super) fn cuda_stream_is_capturing(stream: DsStream, status: *mut i32) -> i32;
        #[link_name = "cudaHostRegister"]
        pub(super) fn cuda_host_register(ptr: *mut c_void, bytes: usize, flags: u32) -> i32;
        #[link_name = "cudaHostUnregister"]
        pub(super) fn cuda_host_unregister(ptr: *mut c_void) -> i32;
        #[link_name = "cudaHostGetDevicePointer"]
        pub(super) fn cuda_host_get_device_pointer(
            device: *mut *mut c_void,
            host: *mut c_void,
            flags: u32,
        ) -> i32;
        /// Read free and total bytes of the current device.
        pub fn ds_cuda_mem_info(out_free_bytes: *mut usize, out_total_bytes: *mut usize) -> i32;
        /// Allocate device memory on the current device.
        pub fn ds_cuda_malloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
        /// Free device memory from [`ds_cuda_malloc`].
        pub fn ds_cuda_free(ptr: *mut c_void) -> i32;
        /// Allocate pinned, mapped host memory that devices can read through UVA.
        pub fn ds_cuda_malloc_uva_pinned(ptr: *mut *mut c_void, bytes: usize) -> i32;
        /// Free host memory from [`ds_cuda_malloc_uva_pinned`].
        pub fn ds_cuda_free_uva_pinned(ptr: *mut c_void) -> i32;
        /// Queue a host-to-device copy.
        pub fn ds_cuda_memcpy_h2d(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            stream: DsStream,
        ) -> i32;
        /// Queue a device-to-host copy.
        pub fn ds_cuda_memcpy_d2h(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            stream: DsStream,
        ) -> i32;
        /// Queue a device-to-device copy.
        pub fn ds_cuda_memcpy_d2d(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            stream: DsStream,
        ) -> i32;
        /// Queue a copy whose direction CUDA infers from the pointers.
        pub fn ds_cuda_memcpy_default(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            stream: DsStream,
        ) -> i32;
        /// Queue a byte fill of `bytes` bytes at `dst`.
        pub fn ds_cuda_memset_async(
            dst: *mut c_void,
            val: i32,
            bytes: usize,
            stream: DsStream,
        ) -> i32;
        /// Zero the first `touch_elems` `u16` elements of each of `n_slots` slots spaced
        /// `slot_stride` elements apart.
        pub fn ds_zero_u16_strided(
            base: *mut u16,
            slot_stride: usize,
            touch_elems: usize,
            n_slots: i32,
            stream: DsStream,
        ) -> i32;
        /// Create a non-blocking stream on the current device.
        pub fn ds_cuda_stream_create(out_stream: *mut DsStream) -> i32;
        /// Create a non-blocking stream with the device's greatest priority when `high_priority !=
        /// 0`, or its least priority otherwise.
        pub fn ds_cuda_stream_create_priority(out_stream: *mut DsStream, high_priority: i32)
        -> i32;
        /// Destroy a stream.
        pub fn ds_cuda_stream_destroy(stream: DsStream) -> i32;
        /// Block until all work on `stream` has finished.
        pub fn ds_cuda_stream_sync(stream: DsStream) -> i32;
        /// Query whether all work on `stream` has finished, without blocking.
        pub fn ds_cuda_stream_query(stream: DsStream) -> i32;
        /// Block until all work on the current device has finished.
        pub fn ds_cuda_device_sync() -> i32;
        /// Queue a kernel that spins until the mapped host flag equals the expected value.
        pub fn ds_wait_uva_flag_u32(
            flag_ptr: *const u32,
            expected_ptr: *const u32,
            stream: DsStream,
        ) -> i32;
        /// Return and clear the last CUDA error as a static C string.
        pub fn ds_cuda_last_error_str() -> *const libc::c_char;
        /// Create an event with timing disabled.
        pub fn ds_cuda_event_create(out_ev: *mut DsEvent) -> i32;
        /// Destroy an event.
        pub fn ds_cuda_event_destroy(ev: DsEvent) -> i32;
        /// Record `ev` on `stream`.
        pub fn ds_cuda_event_record(ev: DsEvent, stream: DsStream) -> i32;
        /// Query whether `ev` has completed, without blocking.
        pub fn ds_cuda_event_query(ev: DsEvent) -> i32;
        /// Block until `ev` has completed.
        pub fn ds_cuda_event_sync(ev: DsEvent) -> i32;
        /// Make later work on `stream` wait for `ev`.
        pub fn ds_cuda_stream_wait_event(stream: DsStream, ev: DsEvent) -> i32;
        /// Begin capturing `stream` into a CUDA graph.
        pub fn ds_cuda_graph_begin_capture(stream: DsStream) -> i32;
        /// End capture on `stream` and instantiate the captured graph into `out_exec`.
        pub fn ds_cuda_graph_end_capture(stream: DsStream, out_exec: *mut DsGraphExec) -> i32;
        /// Launch an instantiated graph on `stream`.
        pub fn ds_cuda_graph_launch(exec: DsGraphExec, stream: DsStream) -> i32;
        /// Destroy an instantiated graph.
        pub fn ds_cuda_graph_destroy(exec: DsGraphExec) -> i32;
        /// Fused Hyper-Connection pre-mix and RMS norm that also writes an F16 copy for the expert
        /// input.
        pub fn ds_hc_pre_rmsnorm_bf16_and_moe_f16(
            x_hc: *const u16,
            pre_mix: *const f32,
            weight: *const u16,
            out_norm: *mut u16,
            n_tokens: i32,
            dim: i32,
            hc_mult: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Fused Hyper-Connection pre-mix and RMS norm that writes MXFP8 activations to the
        /// cuBLASLt scratch.
        pub fn ds_hc_pre_rmsnorm_mxfp8_bf16(
            x_hc: *const u16,
            pre_mix: *const f32,
            weight: *const u16,
            out_norm: *mut u16,
            n_tokens: i32,
            dim: i32,
            hc_mult: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Fused Hyper-Connection pre-mix and RMS norm with BF16 output.
        pub fn ds_hc_pre_rmsnorm_bf16(
            x_hc: *const u16,
            pre_mix: *const f32,
            weight: *const u16,
            out_norm: *mut u16,
            n_tokens: i32,
            dim: i32,
            hc_mult: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;

        /// Look up BF16 embeddings and replicate each into `hc_mult` Hyper-Connection copies.
        pub fn ds_embed_expand_hc_bf16(
            token_ids: *const u32,
            embed_weight: *const u16,
            out_hc: *mut u16,
            n_tokens: i32,
            dim: i32,
            hc_mult: i32,
            stream: DsStream,
        ) -> i32;
        /// RMS norm over BF16 rows.
        pub fn ds_rmsnorm_bf16(
            x: *const u16,
            weight: *const u16,
            y: *mut u16,
            n_rows: i32,
            dim: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// RMS norm over strided BF16 rows.
        pub fn ds_rmsnorm_strided_bf16(
            x: *const u16,
            in_stride: i32,
            weight: *const u16,
            y: *mut u16,
            n_rows: i32,
            dim: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Compute the Hyper-Connection pre, post and combine mixes with `sinkhorn_iters` Sinkhorn
        /// iterations.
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
        /// Apply the Hyper-Connection pre-mix to collapse `hc_mult` copies into one row.
        pub fn ds_hc_pre_bf16(
            x_hc: *const u16,
            pre_mix: *const f32,
            out: *mut u16,
            n_tokens: i32,
            dim: i32,
            hc_mult: i32,
            stream: DsStream,
        ) -> i32;
        /// Apply the Hyper-Connection post and combine mixes to the BF16 sublayer output (which may
        /// be null) plus the FP32 sublayer output in `sub_out_f32`.
        pub fn ds_hc_post_add_f32_bf16(
            sub_out: *const u16,
            sub_out_f32: *mut f32,
            residual: *const u16,
            post_mix: *const f32,
            comb_mix: *const f32,
            out_hc: *mut u16,
            n_tokens: i32,
            dim: i32,
            hc_mult: i32,
            stream: DsStream,
        ) -> i32;
        /// Apply the Hyper-Connection post and combine mixes to the sublayer output and residual.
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
        /// Apply the Hyper-Connection post and combine mixes after adding `topk` expert partial
        /// sums.
        pub fn ds_hc_post_add_moe_partials_bf16(
            sub_out: *const u16,
            moe_w2_partial_f32: *const f32,
            residual: *const u16,
            post_mix: *const f32,
            comb_mix: *const f32,
            out_hc: *mut u16,
            topk: i32,
            dim: i32,
            hc_mult: i32,
            stream: DsStream,
        ) -> i32;
        /// Convert BF16 values to FP32.
        pub fn ds_bf16_to_f32(
            src_bf16: *const u16,
            dst_f32: *mut f32,
            n_elems: i32,
            stream: DsStream,
        ) -> i32;
        /// Batched form of [`ds_hc_post_add_moe_partials_bf16`] for `n_tokens` rows.
        pub fn ds_hc_post_add_moe_partials_batch_bf16(
            sub_out: *const u16,
            moe_w2_partial_f32: *const f32,
            residual: *const u16,
            post_mix: *const f32,
            comb_mix: *const f32,
            out_hc: *mut u16,
            n_tokens: i32,
            topk: i32,
            dim: i32,
            hc_mult: i32,
            stream: DsStream,
        ) -> i32;
        /// Fused Hyper-Connection post mix for one layer and pre-mix plus RMS norm for the next,
        /// for `dim = 5120`.
        pub fn ds_hc_post_pre_rmsnorm_5120_bf16(
            sub_out: *const u16,
            sub_out_f32: *mut f32,
            residual: *const u16,
            post_mix: *const f32,
            comb_mix: *const f32,
            out_hc: *mut u16,
            next_pre_mix: *const f32,
            norm_weight: *const u16,
            out_norm: *mut u16,
            n_tokens: i32,
            add_mode: i32,
            topk_partials: i32,
            out_extra: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Apply the Engram gate to the Hyper-Connection hidden state in place.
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
        /// Apply the checkpoint's folded FP32 Engram gate to BF16 activations.
        pub fn ds_engram_gate_folded_f32(
            x_hc: *mut u16,
            kv_proj: *const u16,
            folded_weight: *const f32,
            n_tokens: i32,
            dim: i32,
            hc_mult: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Apply `RoPE` (or its inverse when `inverse != 0`) to BF16 heads in place.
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
        /// Round indexer queries in place to the reference FP4 format (E2M1 with a power-of-two
        /// scale per 32 values).
        pub fn ds_indexer_round_queries_fp4_bf16(
            q: *mut u16,
            n_tokens: i32,
            n_heads: i32,
            head_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// RMS-normalize and rotate new KV rows, then write them to the current KV buffer and the
        /// window ring.
        pub fn ds_kv_norm_rope_write_strided_bf16(
            src_kv: *const u16,
            in_stride: i32,
            kv_norm_w: *const u16,
            cos_sin: *const f32,
            pos_ids: *const i32,
            dst_kv_cur: *mut u16,
            window_kv_slot0: *mut u16,
            n_tokens: i32,
            head_dim: i32,
            rope_dim: i32,
            eps: f32,
            reference_round: i32,
            stream: DsStream,
        ) -> i32;
        /// RMS-normalize and rotate new KV rows, then scatter them into each sequence slot's window
        /// ring.
        pub fn ds_kv_norm_rope_scatter_strided_bf16(
            src_kv: *const u16,
            in_stride: i32,
            kv_norm_w: *const u16,
            cos_sin: *const f32,
            pos_ids: *const i32,
            seq_slots: *const i32,
            window_kv_layer: *mut u16,
            window_size: i32,
            n_tokens: i32,
            head_dim: i32,
            rope_dim: i32,
            eps: f32,
            reference_round: i32,
            stream: DsStream,
        ) -> i32;
        /// Pool KV rows through the compressor state and write the normalized compressed latent.
        pub fn ds_compressor_pool_norm_bf16(
            comp_kv_f32: *const f32,
            comp_sc_f32: *const f32,
            norm_w: *const u16,
            kv_state_f32: *mut f32,
            sc_state_f32: *mut f32,
            pos_ids: *const i32,
            seq_slots: *const i32,
            out_latent_bf16: *mut u16,
            n_tokens: i32,
            head_dim: i32,
            compress_ratio: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Append indexer keys and rotated compressed latents to the caches, also writing the keys
        /// to `index_k_mirror`. `kv_format` is 0 for BF16, 1 for reference-rounded BF16 and 2
        /// for packed FP4 rows (288-byte compressed rows, 68-byte index key rows).
        pub fn ds_indexer_append_k_and_rope_latent_mirrored_bf16(
            idx_k_raw_f32: *const f32,
            idx_k_norm_w: *const u16,
            comp_latent: *const u16,
            cos_sin: *const f32,
            pos_ids: *const i32,
            seq_slots: *const i32,
            index_k_cache: *mut u16,
            index_k_mirror: *mut u16,
            compress_kv_cache: *mut u16,
            max_comp_len: i32,
            n_tokens: i32,
            compress_ratio: i32,
            head_dim: i32,
            index_head_dim: i32,
            rope_dim: i32,
            eps: f32,
            kv_format: i32,
            stream: DsStream,
        ) -> i32;
        /// Append indexer keys and rotated compressed latents to the caches.
        pub fn ds_indexer_append_k_and_rope_latent_bf16(
            idx_k_raw_f32: *const f32,
            idx_k_norm_w: *const u16,
            comp_latent: *const u16,
            cos_sin: *const f32,
            pos_ids: *const i32,
            seq_slots: *const i32,
            index_k_cache: *mut u16,
            compress_kv_cache: *mut u16,
            max_comp_len: i32,
            n_tokens: i32,
            compress_ratio: i32,
            head_dim: i32,
            index_head_dim: i32,
            rope_dim: i32,
            eps: f32,
            kv_format: i32,
            stream: DsStream,
        ) -> i32;
        /// Write the sliding-window attention indices for each token.
        pub fn ds_build_window_topk_idxs(
            pos_ids: *const i32,
            topk_idxs: *mut i32,
            n_tokens: i32,
            window_size: i32,
            stream: DsStream,
        ) -> i32;
        /// Write the sliding-window attention indices for each token as ring-buffer slots.
        pub fn ds_build_window_topk_idxs_ring(
            pos_ids: *const i32,
            topk_idxs: *mut i32,
            n_tokens: i32,
            window_size: i32,
            ring_cap: i32,
            stream: DsStream,
        ) -> i32;
        /// Lightning Indexer scoring and top-k selection with window indices as ring-buffer slots.
        pub fn ds_indexer_score_topk_ring_bf16(
            q_idx_bf16: *const u16,
            w_idx_f32: *const f32,
            index_k_cache: *const u16,
            pos_ids: *const i32,
            seq_slots: *const i32,
            score_scratch: *mut f32,
            topk_idxs: *mut i32,
            n_tokens: i32,
            window_size: i32,
            ring_cap: i32,
            index_topk: i32,
            compress_ratio: i32,
            max_comp_len: i32,
            index_n_heads: i32,
            index_head_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Two-level Lightning Indexer with candidate block pre-filtering and strided score
        /// scratch.
        pub fn ds_indexer_score_topk_candidates_ring_strided_bf16(
            q_idx_bf16: *const u16,
            w_idx_f32: *const f32,
            index_k_cache: *const u16,
            pos_ids: *const i32,
            seq_slots: *const i32,
            score_scratch: *mut f32,
            cand_block_scores: *mut f32,
            cand_blocks: *mut i32,
            topk_idxs: *mut i32,
            n_tokens: i32,
            window_size: i32,
            ring_cap: i32,
            index_topk: i32,
            compress_ratio: i32,
            max_comp_len: i32,
            score_stride: i32,
            max_cand_blocks: i32,
            cand_block_stride: i32,
            cand_topk_blocks: i32,
            cand_block_size: i32,
            cand_mode: i32,
            index_n_heads: i32,
            index_head_dim: i32,
            keys_packed: i32,
            stream: DsStream,
        ) -> i32;
        /// Two-level Lightning Indexer with candidate block pre-filtering.
        pub fn ds_indexer_score_topk_candidates_ring_bf16(
            q_idx_bf16: *const u16,
            w_idx_f32: *const f32,
            index_k_cache: *const u16,
            pos_ids: *const i32,
            seq_slots: *const i32,
            score_scratch: *mut f32,
            cand_block_scores: *mut f32,
            cand_blocks: *mut i32,
            topk_idxs: *mut i32,
            n_tokens: i32,
            window_size: i32,
            ring_cap: i32,
            index_topk: i32,
            compress_ratio: i32,
            max_comp_len: i32,
            max_cand_blocks: i32,
            cand_topk_blocks: i32,
            cand_block_size: i32,
            cand_mode: i32,
            index_n_heads: i32,
            index_head_dim: i32,
            keys_packed: i32,
            stream: DsStream,
        ) -> i32;
        /// Average the Hyper-Connection copies of each token into `out_main_hidden`.
        pub fn ds_extract_hc_mean_bf16(
            x_hc: *const u16,
            out_main_hidden: *mut u16,
            target_slot: i32,
            n_targets: i32,
            n_tokens: i32,
            dim: i32,
            hc_mult: i32,
            stream: DsStream,
        ) -> i32;
        /// Write `DSpark` draft attention indices: the window ring slots plus the causal draft
        /// block.
        pub fn ds_build_dspark_topk_idxs(
            start_pos_ptr: *const i32,
            topk_idxs: *mut i32,
            window_size: i32,
            ring_cap: i32,
            block_size: i32,
            stream: DsStream,
        ) -> i32;
        /// Add the `DSpark` Markov bigram logits for the previous token to `logits_row`, then write
        /// its argmax token to `out_tok_ptr`.
        pub fn ds_dspark_markov_add_argmax_f32(
            logits_row: *mut f32,
            m_embed: *const u16,
            m_head: *const u16,
            prev_tok_ptr: *const u32,
            out_tok_ptr: *mut u32,
            vocab: i32,
            rank: i32,
            stream: DsStream,
        ) -> i32;
        /// Write the argmax token of `logits_row` plus the `DSpark` Markov bigram logits, using the
        /// head row norms in `m_head_norm` to skip candidates that cannot win.
        pub fn ds_dspark_markov_pruned_argmax_f32(
            logits_row: *const f32,
            m_embed: *const u16,
            m_head: *const u16,
            m_head_norm: *const f32,
            prev_tok_ptr: *const u32,
            base_v0_ptr: *const u32,
            out_tok_ptr: *mut u32,
            vocab: i32,
            rank: i32,
            stream: DsStream,
        ) -> i32;
        /// Score compressed positions with the Lightning Indexer and write the window plus top-k
        /// compressed attention indices for each token.
        pub fn ds_indexer_score_topk_bf16(
            q_idx_bf16: *const u16,
            w_idx_f32: *const f32,
            index_k_cache: *const u16,
            pos_ids: *const i32,
            seq_slots: *const i32,
            score_scratch: *mut f32,
            topk_idxs: *mut i32,
            n_tokens: i32,
            window_size: i32,
            index_topk: i32,
            compress_ratio: i32,
            max_comp_len: i32,
            index_n_heads: i32,
            index_head_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// RMS-normalize strided BF16 rows, then multiply them by FP8 block-32 weights into BF16
        /// output.
        pub fn ds_rmsnorm_fp8_block32_gemm_bf16_strided(
            a_bf16: *const u16,
            in_stride: i32,
            norm_w: *const u16,
            b_fp8: *const u8,
            b_scale: *const u8,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Multiply BF16 activations by FP8 block-32 weights with UE8M0 scales into BF16 output.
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
        /// Multiply BF16 activations by MXFP4 weights with UE8M0 scales into BF16 output.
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
        /// Multiply BF16 activations by BF16 weights into FP32 output with one block per output
        /// column.
        pub fn ds_bf16_gate_coop_f32(
            a_bf16: *const u16,
            b_bf16: *const u16,
            c_f32: *mut f32,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// FP8 block-32 GEMM specialized for `k = 5120` and `m <= 8`; other shapes fall back to
        /// [`ds_fp8_block32_gemm_bf16`].
        pub fn ds_fp8_wqa_160t_bf16(
            a_bf16: *const u16,
            b_fp8: *const u8,
            b_scale: *const u8,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// Multiply BF16 activations by BF16 weights into FP32 output.
        pub fn ds_bf16_gemm_f32(
            a_bf16: *const u16,
            b_bf16: *const u16,
            c_f32: *mut f32,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// Apply the grouped FP8 `wo_a` output projection, one weight group per attention output
        /// group.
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
        /// Sparse MLA attention with inverse `RoPE` over the selected KV rows; the output goes to
        /// the MXFP8 activation scratch.
        pub fn ds_sparse_mla_attn_rope_mxfp8(
            q_bf16: *const u16,
            kv_bf16: *const u16,
            attn_sink: *const f32,
            topk_idxs: *const i32,
            cos_sin: *const f32,
            pos_ids: *const i32,
            m: i32,
            n_heads: i32,
            head_dim: i32,
            rope_dim: i32,
            o_groups: i32,
            topk: i32,
            softmax_scale: f32,
            stream: DsStream,
        ) -> i32;
        /// Gather up to eight window plus compressed decode or verification rows into a packed
        /// buffer.
        pub fn ds_gather_decode_compressed_rows(
            source: *const u16,
            slot: *const i32,
            ids: *const i32,
            packed: *mut u16,
            local_ids: *mut i32,
            ring: i32,
            max_rows: i32,
            source_packed: i32,
            rows: i32,
            stream: DsStream,
        ) -> i32;
        /// Sparse MLA attention with inverse `RoPE` that reads the window ring and the compressed
        /// KV cache per sequence slot, with BF16 output.
        pub fn ds_sparse_mla_attn_rope_dual_bf16(
            q_bf16: *const u16,
            win_kv_base: *const u16,
            comp_kv_base: *const u16,
            seq_slots: *const i32,
            attn_sink: *const f32,
            topk_idxs: *const i32,
            cos_sin: *const f32,
            pos_ids: *const i32,
            o_bf16: *mut u16,
            m: i32,
            n_heads: i32,
            head_dim: i32,
            rope_dim: i32,
            window_size: i32,
            max_comp_len: i32,
            comp_packed: i32,
            topk: i32,
            softmax_scale: f32,
            stream: DsStream,
        ) -> i32;
        /// Sparse MLA attention with inverse `RoPE` that reads the window ring and the compressed
        /// KV cache per sequence slot; the output goes to the MXFP8 activation scratch.
        pub fn ds_sparse_mla_attn_rope_dual_mxfp8(
            q_bf16: *const u16,
            win_kv_base: *const u16,
            comp_kv_base: *const u16,
            seq_slots: *const i32,
            attn_sink: *const f32,
            topk_idxs: *const i32,
            cos_sin: *const f32,
            pos_ids: *const i32,
            m: i32,
            n_heads: i32,
            head_dim: i32,
            rope_dim: i32,
            o_groups: i32,
            window_size: i32,
            max_comp_len: i32,
            topk: i32,
            softmax_scale: f32,
            stream: DsStream,
        ) -> i32;
        /// Sparse MLA attention with inverse `RoPE` over the selected KV rows, with BF16 output.
        pub fn ds_sparse_mla_attn_rope_bf16(
            q_bf16: *const u16,
            kv_bf16: *const u16,
            attn_sink: *const f32,
            topk_idxs: *const i32,
            cos_sin: *const f32,
            pos_ids: *const i32,
            o_bf16: *mut u16,
            m: i32,
            n_heads: i32,
            head_dim: i32,
            rope_dim: i32,
            topk: i32,
            softmax_scale: f32,
            stream: DsStream,
        ) -> i32;
        /// Sparse MLA attention over the selected KV rows, with BF16 output and no `RoPE`.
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
        /// Native 384-expert, top-six router that also writes the chosen expert IDs to
        /// `mapped_ids`.
        pub fn ds_moe_gate_topk_live(
            logits: *const f32,
            bias: *const f32,
            weights: *mut f32,
            indices: *mut i32,
            mapped_ids: *mut i32,
            rows: i32,
            scale: f32,
            stream: DsStream,
        ) -> i32;
        /// Select the top-k experts per row from router logits plus bias, with scaled routing
        /// weights.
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
        /// Select the top-k experts per row, count routes to experts outside HBM, and build the
        /// grouped expert work list.
        pub fn ds_moe_gate_topk_and_group(
            logits_f32: *const f32,
            bias_f32: *const f32,
            experts_ptr: *const c_void,
            hbm_mask: *const u64,
            uva_miss_out: *mut i32,
            out_weights: *mut f32,
            out_indices: *mut i32,
            group_ws: *mut i32,
            m: i32,
            n_experts: i32,
            n_loaded_experts: i32,
            topk: i32,
            route_scale: f32,
            stream: DsStream,
        ) -> i32;
        /// Fused FFN router and Hyper-Connection mix kernel: router GEMV, top-k selection,
        /// residency accounting, and the next Sinkhorn mixes.
        pub fn ds_ffn_router_hc_megakernel(
            h_norm_bf16: *const u16,
            gate_w_bf16: *const u16,
            gate_bias_f32: *const f32,
            experts: *const DsMxfp4ExpertPtrs,
            hbm_mask: *const u64,
            uva_miss_out: *mut i32,
            used_mask_out: *mut u64,
            gate_logits_f32: *mut f32,
            moe_weights_f32: *mut f32,
            moe_indices_i32: *mut i32,
            group_ws: *mut i32,
            h_b_hc: *const u16,
            hc_fn: *const f32,
            hc_scale: *const f32,
            hc_base: *const f32,
            out_pre: *mut f32,
            out_post: *mut f32,
            out_comb: *mut f32,
            layer_id: i32,
            m: i32,
            route_scale: f32,
            norm_eps: f32,
            hc_eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Fused `DSpark` router kernel: router GEMV, top-k selection and grouped expert work list.
        pub fn ds_dspark_router_megakernel(
            h_norm_bf16: *const u16,
            gate_w_bf16: *const u16,
            gate_bias_f32: *const f32,
            experts: *const DsMxfp4ExpertPtrs,
            gate_logits_f32: *mut f32,
            moe_weights_f32: *mut f32,
            moe_indices_i32: *mut i32,
            group_ws: *mut i32,
            layer_id: i32,
            m: i32,
            route_scale: f32,
            stream: DsStream,
        ) -> i32;
        /// Compute the Hyper-Connection pre, post and combine mixes with Sinkhorn normalization in
        /// one fused kernel.
        pub fn ds_hc_mixes_sinkhorn_fused_bf16(
            x_hc: *const u16,
            hc_fn: *const f32,
            hc_scale: *const f32,
            hc_base: *const f32,
            out_pre: *mut f32,
            out_post: *mut f32,
            out_comb: *mut f32,
            layer_id: i32,
            m: i32,
            norm_eps: f32,
            hc_eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Clamped `SwiGLU` of separate gate and up rows, scaled by an optional per-row weight.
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
        /// Fused FP8 block-32 gate and up projections followed by clamped `SwiGLU`.
        pub fn ds_fp8_w13_swiglu_bf16(
            a_bf16: *const u16,
            w1_fp8: *const u8,
            w1_scale: *const u8,
            w3_fp8: *const u8,
            w3_scale: *const u8,
            out_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            swiglu_limit: f32,
            stream: DsStream,
        ) -> i32;
        /// Routed MXFP4 gate and up projections with clamped `SwiGLU` for each selected expert.
        pub fn ds_moe_routed_w13_swiglu_mxfp4(
            a_bf16: *const u16,
            experts: *const DsMxfp4ExpertPtrs,
            moe_indices: *const i32,
            moe_weights: *const f32,
            out_act_bf16: *mut u16,
            m: i32,
            topk: i32,
            n_loaded_experts: i32,
            inter_dim: i32,
            k: i32,
            swiglu_limit: f32,
            stream: DsStream,
        ) -> i32;
        /// Routed MXFP4 down projections, reduced over the selected experts and added into
        /// `dst_add_bf16`.
        pub fn ds_moe_routed_w2_reduce_mxfp4(
            act_bf16: *const u16,
            experts: *const DsMxfp4ExpertPtrs,
            moe_indices: *const i32,
            dst_add_bf16: *mut u16,
            m: i32,
            topk: i32,
            n_loaded_experts: i32,
            hidden_dim: i32,
            inter_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Grouped MXFP4 routed expert forward pass that adds the result into `dst_add_bf16`.
        pub fn ds_moe_grouped_mxfp4_forward(
            a_bf16: *const u16,
            experts: *const DsMxfp4ExpertPtrs,
            moe_indices: *const i32,
            moe_weights: *const f32,
            moe_act_bf16: *mut u16,
            sub_out_f32: *mut f32,
            moe_w2_partial_f32: *mut f32,
            group_ws: *mut i32,
            dst_add_bf16: *mut u16,
            m: i32,
            topk: i32,
            n_loaded_experts: i32,
            hidden_dim: i32,
            inter_dim: i32,
            swiglu_limit: f32,
            stream: DsStream,
        ) -> i32;
        /// Grouped MXFP4 expert prefill with BF16 activations and FP32 accumulation.
        pub fn ds_moe_prefill_mxfp4_forward(
            a_bf16: *const u16,
            experts: *const DsMxfp4ExpertPtrs,
            hbm_mask: *const u64,
            moe_indices: *const i32,
            moe_weights: *const f32,
            a_bf16_ws: *mut u16,
            w13_bf16_ws: *mut u16,
            moe_act_bf16_ws: *mut u16,
            sub_out_f32: *mut f32,
            group_ws: *mut i32,
            m: i32,
            topk: i32,
            n_loaded_experts: i32,
            hidden_dim: i32,
            inter_dim: i32,
            swiglu_limit: f32,
            stream: DsStream,
        ) -> i32;
        /// Split expert prefill, stage 1: partition device and cold tiles, write cold routing
        /// metadata to mapped host memory, record `routes_ready_ev`, and accumulate the
        /// device-resident experts.
        pub fn ds_moe_prefill_mxfp4_prepare_and_hbm(
            a_bf16: *const u16,
            experts: *const DsMxfp4ExpertPtrs,
            hbm_mask: *const u64,
            moe_indices: *const i32,
            moe_weights: *const f32,
            a_bf16_ws: *mut u16,
            moe_act_bf16_ws: *mut u16,
            sub_out_f32: *mut f32,
            group_ws: *mut i32,
            cold_meta_uva: *mut i32,
            routes_ready_ev: DsEvent,
            zero_sub_out: i32,
            m: i32,
            topk: i32,
            n_loaded_experts: i32,
            hidden_dim: i32,
            inter_dim: i32,
            swiglu_limit: f32,
            stream: DsStream,
        ) -> i32;
        /// Split expert prefill, stage 2: accumulate the cold tile range `tile_start..tile_end`,
        /// reading weights from the staging bank or, when it is null, the original expert pointers.
        pub fn ds_moe_prefill_mxfp4_cold_range(
            a_bf16_ws: *const u16,
            experts: *const DsMxfp4ExpertPtrs,
            stage_bank_base: *const u8,
            se_list: *const i32,
            n_se: i32,
            moe_weights: *const f32,
            moe_act_bf16_ws: *mut u16,
            sub_out_f32: *mut f32,
            group_ws: *const i32,
            tile_start: i32,
            tile_end: i32,
            m: i32,
            topk: i32,
            hidden_dim: i32,
            inter_dim: i32,
            swiglu_limit: f32,
            stream: DsStream,
        ) -> i32;
        /// Copy the previous window KV rows from the persistent ring into the larger prefill ring.
        pub fn ds_prefill_window_kv_prepare_bf16(
            src_ring_slot: *const u16,
            dst_prefill_ring: *mut u16,
            start_pos: i32,
            copy_prev: i32,
            src_ring_cap: i32,
            dst_ring_cap: i32,
            head_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Copy the newest prefill KV rows back into the persistent window ring.
        pub fn ds_prefill_window_kv_commit_bf16(
            src_prefill_ring: *const u16,
            dst_ring_slot: *mut u16,
            start_pos: i32,
            n_tokens: i32,
            src_ring_cap: i32,
            dst_ring_cap: i32,
            head_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Add FP32 values into a BF16 buffer in place.
        pub fn ds_add_f32_to_bf16_inplace(
            dst_bf16: *mut u16,
            src_f32: *const f32,
            n_elems: i32,
            stream: DsStream,
        ) -> i32;
        /// Add a BF16 buffer into another BF16 buffer in place.
        pub fn ds_bf16_add_inplace(
            dst: *mut u16,
            src: *const u16,
            n_elems: i32,
            stream: DsStream,
        ) -> i32;
        /// Clamped `SwiGLU` over rows that hold the gate and up halves side by side.
        pub fn ds_swiglu_stacked_bf16(
            w13_out: *const u16,
            out_bf16: *mut u16,
            m: i32,
            inter_dim: i32,
            swiglu_limit: f32,
            stream: DsStream,
        ) -> i32;
        /// Create the cuBLASLt handle for the current device if it does not exist yet.
        pub fn ds_cublaslt_init() -> i32;
        /// Queue FP16 Tensor Core GEMM with FP32 accumulation and output.
        pub fn ds_cublaslt_f16_gemm_f32(
            input: *const u16,
            weights: *const u16,
            output: *mut f32,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// cuBLASLt BF16 GEMM with FP32 output.
        pub fn ds_cublaslt_bf16_gemm_f32(
            a_bf16: *const u16,
            b_bf16: *const u16,
            c_f32: *mut f32,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// Write the argmax token ID of each FP32 logits row.
        pub fn ds_argmax_f32(
            logits: *const f32,
            out_ids: *mut u32,
            m: i32,
            vocab: i32,
            stream: DsStream,
        ) -> i32;
        /// Sample one token per logits row with per-row temperature, top-p and uniform random
        /// input.
        pub fn ds_sample_top_p_f32(
            logits: *const f32,
            temps: *const f32,
            top_ps: *const f32,
            rng_u: *const f32,
            out_ids: *mut u32,
            m: i32,
            vocab: i32,
            stream: DsStream,
        ) -> i32;
        /// Add the `DSpark` Markov bigram logits, sample one draft token, and save the draft
        /// distribution metadata in `save_meta_slot` for a later rejection step.
        pub fn ds_dspark_markov_add_sample_save_meta_f32(
            logits_row: *mut f32,
            m_embed: *const u16,
            m_head: *const u16,
            prev_tok_ptr: *const u32,
            temp_ptr: *const f32,
            top_p_ptr: *const f32,
            rng_u_ptr: *const f32,
            out_tok_ptr: *mut u32,
            vocab: i32,
            rank: i32,
            save_meta_slot: i32,
            stream: DsStream,
        ) -> i32;
        /// Add the `DSpark` Markov bigram logits to `logits_row` and sample one draft token.
        pub fn ds_dspark_markov_add_sample_f32(
            logits_row: *mut f32,
            m_embed: *const u16,
            m_head: *const u16,
            prev_tok_ptr: *const u32,
            temp_ptr: *const f32,
            top_p_ptr: *const f32,
            rng_u_ptr: *const f32,
            out_tok_ptr: *mut u32,
            vocab: i32,
            rank: i32,
            stream: DsStream,
        ) -> i32;
        /// Speculative rejection sampling over `k_drafts` draft tokens; writes the accepted tokens
        /// and their count.
        pub fn ds_dspark_reject_sample_k_f32(
            target_logits: *const f32,
            draft_logits: *const f32,
            draft_ids: *const u32,
            params: *const f32,
            out_tokens: *mut u32,
            out_count: *mut u32,
            k_drafts: i32,
            vocab: i32,
            stream: DsStream,
        ) -> i32;
        /// Rejection-sample one draft position, reusing the saved draft metadata in
        /// `draft_meta_slot`.
        pub fn ds_dspark_reject_one_f32(
            target_row: *const f32,
            draft_row: *const f32,
            draft_id: *const u32,
            params: *const f32,
            out_token: *mut u32,
            out_accepted: *mut u32,
            draft_meta_slot: i32,
            vocab: i32,
            stream: DsStream,
        ) -> i32;
        /// Copy `k_drafts` saved draft metadata entries to `dst_base` in the sampling workspace.
        pub fn ds_dspark_stash_draft_meta(dst_base: i32, k_drafts: i32, stream: DsStream) -> i32;
        /// Rejection sampling over `k_drafts` drafts that reuses the draft metadata saved at
        /// `draft_meta_base`.
        pub fn ds_dspark_reject_sample_k_reuse_f32(
            target_logits: *const f32,
            draft_logits: *const f32,
            draft_ids: *const u32,
            params: *const f32,
            out_tokens: *mut u32,
            out_count: *mut u32,
            k_drafts: i32,
            draft_meta_base: i32,
            vocab: i32,
            stream: DsStream,
        ) -> i32;
        /// Rejection sampling over five draft tokens: [`ds_dspark_reject_sample_k_f32`] with
        /// `k_drafts = 5`.
        pub fn ds_dspark_reject_sample_f32(
            target_logits: *const f32,
            draft_logits: *const f32,
            draft_ids: *const u32,
            params: *const f32,
            out_tokens: *mut u32,
            out_count: *mut u32,
            vocab: i32,
            stream: DsStream,
        ) -> i32;
        /// Single-sequence rejection sampling that reuses the five saved draft metadata entries and
        /// computes only the six target rows.
        pub fn ds_dspark_reject_sample_b6_reuse_f32(
            target_logits: *const f32,
            draft_logits: *const f32,
            draft_ids: *const u32,
            params: *const f32,
            out_tokens: *mut u32,
            out_count: *mut u32,
            vocab: i32,
            stream: DsStream,
        ) -> i32;
        /// cuBLASLt BF16 GEMM with BF16 output.
        pub fn ds_cublaslt_bf16_gemm_bf16(
            a_bf16: *const u16,
            b_bf16: *const u16,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// RMS norm with FP32 weights over strided BF16 rows for the `dfly2` draft model.
        pub fn ds_dfly2_rmsnorm_bf16(
            input: *const u16,
            input_stride: i32,
            weight: *const f32,
            output: *mut u16,
            output_stride: i32,
            rows: i32,
            dim: i32,
            eps: f32,
            round_before_weight: i32,
            stream: DsStream,
        ) -> i32;
        /// Clamped `SwiGLU` over stacked gate and up rows for the `dfly2` draft model.
        pub fn ds_dfly2_swiglu_bf16(
            input: *const u16,
            output: *mut u16,
            rows: i32,
            width: i32,
            limit: f32,
            stream: DsStream,
        ) -> i32;
        /// Sparse MLA attention for the `dfly2` draft model.
        pub fn ds_dfly2_sparse_mla_bf16(
            q: *const u16,
            kv: *const u16,
            sink: *const f32,
            indices: *const i32,
            output: *mut u16,
            rows: i32,
            topk: i32,
            stream: DsStream,
        ) -> i32;
        /// Routed and shared GGUF experts for the `dfly2` draft model.
        pub fn ds_gguf_dfly2_moe(
            input: *const u16,
            ids: *const i32,
            weights: *const f32,
            experts: *const DsGgufExpertPtrs,
            intermediate: *mut u16,
            partials: *mut f32,
            plan: *mut i32,
            shared: *mut u16,
            rows: i32,
            hidden: i32,
            inter: i32,
            stream: DsStream,
        ) -> i32;
        /// Fuse the draft embedding with the target hidden state and expand it into
        /// Hyper-Connection copies for the `dfly2` draft model.
        pub fn ds_dfly2_fuse_expand(
            embed: *const u16,
            fusion: *const u16,
            gate: *const f32,
            collapsed: *mut u16,
            residual: *mut u16,
            dim: i32,
            copies: i32,
            stream: DsStream,
        ) -> i32;
        /// Gather window and compressed KV rows into the `dfly2` draft attention context.
        pub fn ds_dfly2_prepare_context(
            source_indices: *const i32,
            local: *const u16,
            compressed: *const u16,
            kv: *mut u16,
            indices: *mut i32,
            window_capacity: i32,
            context_width: i32,
            stream: DsStream,
        ) -> i32;
        /// Copy attention indices for selected positions and slots into the `dfly2` capture buffer.
        pub fn ds_dfly2_capture_indices(
            input: *const i32,
            positions: *const i32,
            slots: *const i32,
            output: *mut i32,
            rows: i32,
            width: i32,
            stream: DsStream,
        ) -> i32;
        /// Copy hidden rows for selected positions and slots into the `dfly2` capture buffer.
        pub fn ds_dfly2_capture_hidden(
            input: *const u16,
            positions: *const i32,
            slots: *const i32,
            output: *mut u16,
            rows: i32,
            width: i32,
            stream: DsStream,
        ) -> i32;
        /// Add gated block attention for one draft slot of the `dfly2` draft model.
        pub fn ds_dfly2_add_block_attention(
            query: *const u16,
            block_kv: *const u16,
            gate: *const u16,
            gate_bias: *const f32,
            relative_bias: *const f32,
            sink: *const f32,
            attention: *mut u16,
            slot: i32,
            stream: DsStream,
        ) -> i32;
        /// Add a BF16 bias row to each of `n` rows of width `d`.
        pub fn ds_vision_add_bias_bf16(
            x: *mut u16,
            bias: *const u16,
            n: i32,
            d: i32,
            stream: DsStream,
        ) -> i32;
        /// Add `src` into `dst` element-wise for the vision encoder.
        pub fn ds_vision_add_residual_bf16(
            dst: *mut u16,
            src: *const u16,
            total: i32,
            stream: DsStream,
        ) -> i32;
        /// RMS norm over BF16 rows for the vision encoder.
        pub fn ds_vision_rmsnorm_bf16(
            x: *const u16,
            w: *const u16,
            out: *mut u16,
            n: i32,
            d: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Split fused QKV rows and apply 2D `RoPE` for the vision encoder.
        pub fn ds_vision_rope_2d_split_qkv_bf16(
            qkv: *const u16,
            q_out: *mut u16,
            k_out: *mut u16,
            v_out: *mut u16,
            n_h: i32,
            n_w: i32,
            n_heads: i32,
            head_dim: i32,
            theta: f32,
            stream: DsStream,
        ) -> i32;
        /// Bidirectional scaled dot-product attention for the vision encoder.
        pub fn ds_vision_sdpa_bidirectional_bf16(
            q: *const u16,
            k: *const u16,
            v: *const u16,
            out: *mut u16,
            n: i32,
            n_heads: i32,
            scale: f32,
            stream: DsStream,
        ) -> i32;
        /// `SwiGLU` over stacked gate and up rows for the vision encoder.
        pub fn ds_vision_swiglu_bf16(
            inp: *const u16,
            out: *mut u16,
            n: i32,
            inter: i32,
            stream: DsStream,
        ) -> i32;
        /// `GELU` in place for the vision encoder.
        pub fn ds_vision_gelu_bf16(x: *mut u16, total: i32, stream: DsStream) -> i32;
        /// Unfold the `n_h` by `n_w` patch grid into padded `r` by `r` blocks, giving `d * r * r`
        /// channels per output token.
        pub fn ds_vision_unfold_3x3_bf16(
            x: *const u16,
            out: *mut u16,
            n_h: i32,
            n_w: i32,
            d: i32,
            r: i32,
            stream: DsStream,
        ) -> i32;
        /// Write projected image tokens and image marker embeddings into the Hyper-Connection
        /// hidden state.
        pub fn ds_vision_inject_hc_bf16(
            h_hc: *mut u16,
            aligner: *const u16,
            img_start: *const u16,
            img_end: *const u16,
            img_nl: *const u16,
            types: *const u8,
            img_idxs: *const i32,
            chunk_offset: i32,
            span_len: i32,
            d: i32,
            hc_mult: i32,
            stream: DsStream,
        ) -> i32;
    }
}

/// Turn a CUDA runtime status into a Rust result with the operation name.
///
/// # Errors
/// Returns an error when the status code is nonzero.
#[inline]
pub fn check_cuda(code: i32, op: &str) -> Result<()> {
    if code == 0 {
        return Ok(());
    }
    // SAFETY: This function takes any status code and returns a static string pointer.
    let error = unsafe { ffi::ds_cuda_error_str(code) };
    if error.is_null() {
        bail!("CUDA error in {op}: code={code}");
    }
    // SAFETY: CUDA's non-null error string is NUL-terminated and static.
    let message = unsafe { CStr::from_ptr(error) }.to_string_lossy();
    bail!("CUDA error in {op}: code={code} ({message})");
}

const RIG_GPU_COUNT: usize = ds_config::hw::NUM_GPUS;
const _: () = assert!(
    RIG_GPU_COUNT == 4,
    "the CUDA rig ABI writes four VRAM entries"
);

fn cuda_device_id(device: usize) -> Result<i32> {
    if device >= RIG_GPU_COUNT {
        bail!("RTX 3090 ordinal {device} is outside 0..{RIG_GPU_COUNT}");
    }
    Ok(i32::try_from(device)?)
}

fn current_cuda_device() -> Result<i32> {
    let mut ordinal = -1;
    // SAFETY: CUDA writes one int to a live local variable.
    let status = unsafe { ffi::ds_cuda_get_device(&raw mut ordinal) };
    check_cuda(status, "cudaGetDevice")?;
    Ok(ordinal)
}

fn check_non_ats_modality() -> Result<()> {
    if std::env::var_os("CUDA_DEVICE_MODALITY").as_deref() == Some(OsStr::new("ATS")) {
        bail!("CUDA_DEVICE_MODALITY=ATS is incompatible with the RTX 3090 rig");
    }
    Ok(())
}

/// Initialized RTX 3090 rig in the fixed server60 UUID order.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct RigCluster {
    /// Free VRAM snapshot in bytes for each GPU at initialization.
    pub free_bytes_per_gpu: [usize; RIG_GPU_COUNT],
    /// Total VRAM in bytes for each GPU.
    pub total_bytes_per_gpu: [usize; RIG_GPU_COUNT],
    /// Bit `device * 4 + peer` records direct access from `device` to `peer`.
    pub p2p_mask: u16,
}

impl RigCluster {
    /// Set the fixed CUDA UUID mask if it is absent.
    ///
    /// # Errors
    /// Returns an error for a conflicting UUID mask or ATS modality.
    ///
    /// # Safety
    /// Call at process startup, before CUDA initialization and before any other
    /// thread can access the process environment.
    pub unsafe fn configure_visibility() -> Result<()> {
        check_non_ats_modality()?;
        let expected = OsStr::new(ds_config::CUDA_VISIBLE_DEVICES_4X3090);
        match std::env::var_os("CUDA_VISIBLE_DEVICES") {
            Some(value) if value == expected => Ok(()),
            Some(value) => {
                bail!(
                    "CUDA_VISIBLE_DEVICES={} conflicts with the fixed RTX 3090 UUID mask",
                    value.to_string_lossy()
                )
            }
            None => {
                // SAFETY: The caller guarantees there are no concurrent environment accesses.
                unsafe { std::env::set_var("CUDA_VISIBLE_DEVICES", expected) };
                Ok(())
            }
        }
    }

    /// Verify the fixed UUID mask, enable supported directed peer links, and select GPU 0.
    ///
    /// # Errors
    /// Returns an error if the UUID mask is absent or invalid, ATS is enabled, or CUDA fails.
    pub fn init() -> Result<Self> {
        check_non_ats_modality()?;
        let expected = OsStr::new(ds_config::CUDA_VISIBLE_DEVICES_4X3090);
        if std::env::var_os("CUDA_VISIBLE_DEVICES").as_deref() != Some(expected) {
            bail!(
                "CUDA_VISIBLE_DEVICES must be set to the fixed RTX 3090 UUID mask {} before CUDA initialization",
                ds_config::CUDA_VISIBLE_DEVICES_4X3090
            );
        }
        let mut count = 0;
        let mut free = [0; RIG_GPU_COUNT];
        let mut total = [0; RIG_GPU_COUNT];
        let mut mask = 0;
        // SAFETY: Both writable array arguments contain exactly four elements.
        let status = unsafe {
            ffi::ds_cuda_init_rig4x3090(
                &raw mut count,
                free.as_mut_ptr(),
                total.as_mut_ptr(),
                &raw mut mask,
            )
        };
        check_cuda(status, "initialize fixed four-RTX-3090 rig")?;
        anyhow::ensure!(
            usize::try_from(count)? == RIG_GPU_COUNT,
            "unexpected RTX 3090 count {count}"
        );
        Ok(Self {
            free_bytes_per_gpu: free,
            total_bytes_per_gpu: total,
            p2p_mask: u16::try_from(mask)?,
        })
    }

    /// Sum the four free VRAM snapshots taken at initialization.
    pub fn total_free_bytes(&self) -> usize {
        self.free_bytes_per_gpu.iter().sum()
    }

    /// Test whether `device` can directly access memory on `peer`.
    pub fn peer_access_enabled(&self, device: usize, peer: usize) -> bool {
        device < RIG_GPU_COUNT
            && peer < RIG_GPU_COUNT
            && (self.p2p_mask & (1 << (device * RIG_GPU_COUNT + peer))) != 0
    }

    /// Select a GPU for subsequent CUDA work on the calling thread.
    ///
    /// # Errors
    /// Returns an error for an out-of-range ordinal or a CUDA runtime failure.
    pub fn set_device(&self, device: usize) -> Result<()> {
        let device = cuda_device_id(device)?;
        // SAFETY: The device ordinal is in the fixed rig's range.
        check_cuda(unsafe { ffi::ds_cuda_set_device(device) }, "cudaSetDevice")
    }

    /// Query current free and total VRAM in bytes for the specified GPU.
    ///
    /// # Errors
    /// Returns an error for an out-of-range ordinal or a CUDA runtime failure.
    pub fn mem_info_dev(&self, device: usize) -> Result<(usize, usize)> {
        let device = cuda_device_id(device)?;
        let mut free = 0;
        let mut total = 0;
        // SAFETY: Both output pointers refer to writable size_t-sized locals.
        let status = unsafe { ffi::ds_cuda_mem_info_dev(device, &raw mut free, &raw mut total) };
        check_cuda(status, "cudaMemGetInfo for rig device")?;
        Ok((free, total))
    }

    /// Query free and total VRAM in bytes on the currently selected GPU.
    ///
    /// # Errors
    /// Returns an error if the CUDA memory query fails.
    pub fn mem_info(&self) -> Result<(usize, usize)> {
        let mut free = 0;
        let mut total = 0;
        // SAFETY: Both output pointers refer to writable size_t-sized locals.
        let status = unsafe { ffi::ds_cuda_mem_info(&raw mut free, &raw mut total) };
        check_cuda(status, "cudaMemGetInfo")?;
        Ok((free, total))
    }

    /// Queue a device-to-device copy on a stream owned by the destination GPU.
    ///
    /// # Errors
    /// Returns an error for an invalid ordinal, a stream/device mismatch, or a CUDA failure.
    ///
    /// # Safety
    /// Both pointers must refer to the indicated GPUs' nonoverlapping device memory
    /// ranges of at least `bytes` bytes. The caller must keep both ranges alive and
    /// order other accesses until the copy completes. A cross-device copy may require
    /// an explicit stream event to order work on the source GPU.
    pub unsafe fn memcpy_peer_async(
        &self,
        dst: *mut c_void,
        dst_device: usize,
        src: *const c_void,
        src_device: usize,
        bytes: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let dst_device = cuda_device_id(dst_device)?;
        let src_device = cuda_device_id(src_device)?;
        anyhow::ensure!(
            dst_device == stream.device_id && dst_device == current_cuda_device()?,
            "peer copy requires the destination GPU selected with a stream on that GPU"
        );
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: The caller guarantees the ranges and asynchronous access ordering.
        let status = unsafe {
            ffi::ds_cuda_memcpy_peer_async(dst, dst_device, src, src_device, bytes, stream.raw())
        };
        check_cuda(status, "cudaMemcpyPeerAsync")
    }

    /// Create a non-blocking stream on the currently selected GPU.
    ///
    /// # Errors
    /// Returns an error if CUDA cannot create the stream.
    pub fn create_stream(&self) -> Result<CudaStream> {
        CudaStream::new()
    }

    /// Create a non-blocking stream at the requested priority on the selected GPU.
    ///
    /// # Errors
    /// Returns an error if CUDA cannot create the stream.
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "public API called with a bool priority flag from ds-engine"
    )]
    pub fn create_stream_with_priority(&self, high_priority: bool) -> Result<CudaStream> {
        CudaStream::new_with_priority(high_priority)
    }
}

/// RAII non-blocking CUDA stream.
#[derive(Debug)]
pub struct CudaStream {
    raw: ffi::DsStream,
    device_id: i32,
}

// SAFETY: `raw` is an opaque CUDA stream handle owned by this value. The CUDA runtime API is
// thread-safe, so the stream may be used and destroyed from any thread.
unsafe impl Send for CudaStream {}
// SAFETY: `&self` methods only pass the handle to thread-safe CUDA runtime calls.
unsafe impl Sync for CudaStream {}

impl CudaStream {
    /// Create a non-blocking stream on the currently selected GPU.
    ///
    /// # Errors
    /// Returns an error if the device query or stream creation fails.
    pub fn new() -> Result<Self> {
        let device_id = current_cuda_device()?;
        let mut raw: ffi::DsStream = std::ptr::null_mut();
        // SAFETY: CUDA writes the stream handle to a live local variable.
        let status = unsafe { ffi::ds_cuda_stream_create(&raw mut raw) };
        check_cuda(status, "stream_create")?;
        Ok(Self { raw, device_id })
    }

    /// Create a non-blocking stream on the currently selected GPU, at the device's greatest
    /// priority when `high_priority` is set and its least priority otherwise.
    ///
    /// # Errors
    /// Returns an error if the device query or stream creation fails.
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "public API called with a bool priority flag from ds-engine"
    )]
    pub fn new_with_priority(high_priority: bool) -> Result<Self> {
        let device_id = current_cuda_device()?;
        let mut raw: ffi::DsStream = std::ptr::null_mut();
        // SAFETY: CUDA writes the stream handle to a live local variable.
        let status =
            unsafe { ffi::ds_cuda_stream_create_priority(&raw mut raw, i32::from(high_priority)) };
        check_cuda(status, "stream_create_priority")?;
        Ok(Self { raw, device_id })
    }

    /// Raw stream handle for FFI calls; valid while `self` lives.
    #[inline]
    pub fn raw(&self) -> ffi::DsStream {
        self.raw
    }

    /// CUDA device ordinal that owns this stream.
    pub fn device_id(&self) -> i32 {
        self.device_id
    }

    /// Block until all work queued on this stream has finished.
    ///
    /// # Errors
    /// Returns an error if CUDA reports a failure.
    pub fn sync(&self) -> Result<()> {
        // SAFETY: `self.raw` is a live stream created in `new` and destroyed only in `Drop`.
        check_cuda(unsafe { ffi::ds_cuda_stream_sync(self.raw) }, "stream_sync")
    }

    /// Return whether all work queued on this stream has finished, without blocking.
    ///
    /// # Errors
    /// Returns an error if CUDA reports a failure.
    pub fn is_idle(&self) -> Result<bool> {
        // SAFETY: `self.raw` is a live stream created in `new` and destroyed only in `Drop`.
        let rc = unsafe { ffi::ds_cuda_stream_query(self.raw) };
        if rc == 1 {
            Ok(true)
        } else if rc == 0 {
            Ok(false)
        } else {
            check_cuda(-rc, "stream_query")?;
            Ok(false)
        }
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `self.raw` is the live stream owned by `self`; this is its only destroy.
            unsafe {
                let _ = ffi::ds_cuda_stream_destroy(self.raw);
            }
        }
    }
}

/// RAII CUDA event with timing disabled.
#[derive(Debug)]
pub struct CudaEvent {
    raw: ffi::DsEvent,
}

// SAFETY: `raw` is an opaque CUDA event handle owned by this value. The CUDA runtime API is
// thread-safe, so the event may be used and destroyed from any thread.
unsafe impl Send for CudaEvent {}
// SAFETY: `&self` methods only pass the handle to thread-safe CUDA runtime calls.
unsafe impl Sync for CudaEvent {}

impl CudaEvent {
    /// Create an event on the currently selected GPU.
    ///
    /// # Errors
    /// Returns an error if CUDA cannot create the event.
    pub fn new() -> Result<Self> {
        let mut raw: ffi::DsEvent = std::ptr::null_mut();
        check_cuda(
            // SAFETY: CUDA writes the event handle to the live local `raw`.
            unsafe { ffi::ds_cuda_event_create(&raw mut raw) },
            "event_create",
        )?;
        Ok(Self { raw })
    }

    /// Record this event at the current end of `stream`.
    ///
    /// # Errors
    /// Returns an error if CUDA reports a failure.
    #[inline]
    pub fn record(&self, stream: &CudaStream) -> Result<()> {
        check_cuda(
            // SAFETY: `self.raw` and `stream` are live handles owned by their RAII wrappers.
            unsafe { ffi::ds_cuda_event_record(self.raw, stream.raw()) },
            "event_record",
        )
    }

    /// Return whether the work before the last record has finished, without blocking.
    ///
    /// # Errors
    /// Returns an error if CUDA reports a failure.
    #[inline]
    pub fn is_complete(&self) -> Result<bool> {
        // SAFETY: `self.raw` is a live event created in `new` and destroyed only in `Drop`.
        let rc = unsafe { ffi::ds_cuda_event_query(self.raw) };
        if rc == 1 {
            Ok(true)
        } else if rc == 0 {
            Ok(false)
        } else {
            check_cuda(-rc, "event_query")?;
            Ok(false)
        }
    }

    /// Raw event handle for FFI calls; valid while `self` lives.
    #[inline]
    pub fn raw(&self) -> ffi::DsEvent {
        self.raw
    }

    /// Block until the work before the last record has finished.
    ///
    /// # Errors
    /// Returns an error if CUDA reports a failure.
    #[inline]
    pub fn sync(&self) -> Result<()> {
        // SAFETY: `self.raw` is a live event created in `new` and destroyed only in `Drop`.
        check_cuda(unsafe { ffi::ds_cuda_event_sync(self.raw) }, "event_sync")
    }

    /// Make later work on `stream` wait for this event's last record.
    ///
    /// # Errors
    /// Returns an error if CUDA reports a failure.
    #[inline]
    pub fn wait_on(&self, stream: &CudaStream) -> Result<()> {
        check_cuda(
            // SAFETY: `self.raw` and `stream` are live handles owned by their RAII wrappers.
            unsafe { ffi::ds_cuda_stream_wait_event(stream.raw(), self.raw) },
            "stream_wait_event",
        )
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `self.raw` is the live event owned by `self`; this is its only destroy.
            unsafe {
                let _ = ffi::ds_cuda_event_destroy(self.raw);
            }
        }
    }
}

/// RAII captured CUDA Graph executable (eliminates host launch overhead per layer!).
#[derive(Debug)]
pub struct CudaGraphExec {
    raw: ffi::DsGraphExec,
}

// SAFETY: `raw` is an opaque CUDA graph executable owned by this value. The CUDA runtime API is
// thread-safe, so the graph may be launched and destroyed from any thread.
unsafe impl Send for CudaGraphExec {}
// SAFETY: `&self` methods only pass the handle to thread-safe CUDA runtime calls.
unsafe impl Sync for CudaGraphExec {}

impl CudaGraphExec {
    /// Capture the work that `record` queues on `stream` into an instantiated graph.
    ///
    /// Capture ends even when `record` fails.
    ///
    /// # Errors
    /// Returns `record`'s error, or an error if CUDA cannot begin or end the capture.
    pub fn capture<F>(stream: &CudaStream, record: F) -> Result<Self>
    where
        F: FnOnce(&CudaStream) -> Result<()>,
    {
        check_cuda(
            // SAFETY: `stream` is a live stream borrowed for the whole capture.
            unsafe { ffi::ds_cuda_graph_begin_capture(stream.raw()) },
            "cudaStreamBeginCapture",
        )?;
        let res = record(stream);
        let mut raw: ffi::DsGraphExec = std::ptr::null_mut();
        // SAFETY: `stream` is live and capturing since the begin call above succeeded; CUDA
        // writes the executable handle to the live local `raw`.
        let end_code = unsafe { ffi::ds_cuda_graph_end_capture(stream.raw(), &raw mut raw) };
        res?;
        check_cuda(end_code, "cudaStreamEndCapture")?;
        Ok(Self { raw })
    }

    /// Launch the captured graph on `stream`.
    ///
    /// The graph replays the raw device pointers recorded during capture. The caller must keep
    /// every buffer used during capture alive while the graph can run.
    ///
    /// # Errors
    /// Returns an error if CUDA reports a failure.
    #[inline]
    pub fn launch(&self, stream: &CudaStream) -> Result<()> {
        check_cuda(
            // SAFETY: `self.raw` and `stream` are live handles. The captured kernels use raw
            // device pointers whose lifetimes this type does not track; the caller keeps them
            // alive (see the method docs).
            unsafe { ffi::ds_cuda_graph_launch(self.raw, stream.raw()) },
            "cudaGraphLaunch",
        )
    }
}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `self.raw` is the live executable owned by `self`; this is its only destroy.
            unsafe {
                let _ = ffi::ds_cuda_graph_destroy(self.raw);
            }
        }
    }
}

/// RAII buffer in the selected GPU’s device memory.
#[derive(Debug)]
pub struct DeviceBuf<T: Copy> {
    ptr: *mut T,
    len: usize,
    device_id: i32,
}

// SAFETY: `DeviceBuf` owns its device allocation and never dereferences `ptr` on the host.
// Moving it moves that ownership, and `cudaFree` may run on any thread.
unsafe impl<T: Copy + Send> Send for DeviceBuf<T> {}
// SAFETY: `&self` methods only expose the pointer and length and queue device-to-host copies
// through thread-safe CUDA calls; host writes need `&mut` access to the destination.
unsafe impl<T: Copy + Sync> Sync for DeviceBuf<T> {}

impl<T: Copy> DeviceBuf<T> {
    /// Allocate uninitialized device memory for `len` elements on the currently selected GPU.
    ///
    /// # Errors
    /// Returns an error if the byte size overflows, the device query fails, or `cudaMalloc`
    /// fails.
    pub fn alloc(len: usize) -> Result<Self> {
        let bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| anyhow::anyhow!("device buffer size overflow"))?;
        let device_id = current_cuda_device()?;
        let mut raw: *mut c_void = std::ptr::null_mut();
        if bytes > 0 {
            check_cuda(
                // SAFETY: CUDA writes the new allocation's address to the live local `raw`.
                unsafe { ffi::ds_cuda_malloc(&raw mut raw, bytes) },
                "cudaMalloc",
            )?;
        }
        Ok(Self {
            ptr: raw.cast::<T>(),
            len,
            device_id,
        })
    }

    /// Allocate a buffer the size of `src` and queue a copy of `src` into it on `stream`.
    ///
    /// # Errors
    /// Returns an error if allocation or the copy fails.
    pub fn from_slice(src: &[T], stream: &CudaStream) -> Result<Self> {
        let mut buf = Self::alloc(src.len())?;
        buf.copy_from_host(src, stream)?;
        Ok(buf)
    }

    /// Queue a host-to-device copy of `src` into this buffer on `stream`.
    ///
    /// # Errors
    /// Returns an error if CUDA cannot queue the copy.
    ///
    /// # Panics
    /// Panics if `src.len()` differs from the buffer length.
    #[expect(
        clippy::panic_in_result_fn,
        reason = "a length mismatch is a caller bug; keeps the existing panic behavior"
    )]
    pub fn copy_from_host(&mut self, src: &[T], stream: &CudaStream) -> Result<()> {
        assert_eq!(src.len(), self.len, "H2D length mismatch");
        let bytes = std::mem::size_of_val(src);
        if bytes > 0 {
            check_cuda(
                // SAFETY: `self.ptr` is this buffer's live allocation of `self.len` elements and
                // `src` has the same length (asserted above), so both ranges hold `bytes` bytes.
                // CUDA stages a pageable `src` before returning. A page-locked `src` may still be
                // read after this returns, and nothing here keeps it alive or unchanged.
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

    /// Copy the whole buffer into `dst` on `stream` and wait for the copy.
    ///
    /// # Errors
    /// Returns an error if the copy or the stream synchronization fails.
    ///
    /// # Panics
    /// Panics if `dst.len()` differs from the buffer length.
    #[expect(
        clippy::panic_in_result_fn,
        reason = "a length mismatch is a caller bug; keeps the existing panic behavior"
    )]
    pub fn copy_to_host(&self, dst: &mut [T], stream: &CudaStream) -> Result<()> {
        assert_eq!(dst.len(), self.len, "D2H length mismatch");
        self.copy_prefix_to_host(dst, stream)
    }

    /// Copy the first `dst.len()` elements into `dst` on `stream` and wait for the copy.
    ///
    /// # Errors
    /// Returns an error if the copy or the stream synchronization fails.
    ///
    /// # Panics
    /// Panics if `dst` is longer than the buffer.
    #[expect(
        clippy::panic_in_result_fn,
        reason = "a length mismatch is a caller bug; keeps the existing panic behavior"
    )]
    pub fn copy_prefix_to_host(&self, dst: &mut [T], stream: &CudaStream) -> Result<()> {
        assert!(
            dst.len() <= self.len,
            "D2H prefix length {} exceeds device buffer length {}",
            dst.len(),
            self.len
        );
        let bytes = std::mem::size_of_val(dst);
        if bytes > 0 {
            check_cuda(
                // SAFETY: `dst` holds at most `self.len` elements (asserted above), so `bytes`
                // fits both `dst` and this live allocation. `stream.sync()` below waits for the
                // copy while `dst` is still mutably borrowed.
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
            stream.sync()?;
        }
        Ok(())
    }

    /// Queue a fill of the whole buffer with zero bytes on `stream`.
    ///
    /// # Errors
    /// Returns an error if CUDA cannot queue the fill.
    pub fn zero_async(&mut self, stream: &CudaStream) -> Result<()> {
        let bytes = self.len * std::mem::size_of::<T>();
        if bytes > 0 {
            check_cuda(
                // SAFETY: `self.ptr` is this buffer's live allocation of exactly `bytes` bytes.
                unsafe { ffi::ds_cuda_memset_async(self.ptr.cast(), 0, bytes, stream.raw()) },
                "memset_async",
            )?;
        }
        Ok(())
    }

    /// Device pointer to the first element; null for an empty buffer.
    #[inline]
    pub fn as_ptr(&self) -> *const T {
        self.ptr
    }

    /// Mutable device pointer to the first element; null for an empty buffer.
    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr
    }

    /// CUDA device ordinal that owns this buffer.
    pub fn device_id(&self) -> i32 {
        self.device_id
    }

    /// Number of elements in the buffer.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Test whether the buffer holds zero elements.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl<T: Copy> Drop for DeviceBuf<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` is the live `cudaMalloc` allocation owned by `self`; this is
            // its only free.
            unsafe {
                let _ = ffi::ds_cuda_free(self.ptr.cast());
            }
        }
    }
}

/// Native GGUF block formats supported by the Ampere kernels.
#[expect(
    clippy::exhaustive_enums,
    reason = "closed set mirroring the kernel ABI codes; matched exhaustively in other crates"
)]
#[repr(i32)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[expect(
    non_camel_case_types,
    reason = "variants use the checkpoint's GGUF names"
)]
pub enum DsGgufType {
    /// One FP16 scale and 32 signed bytes.
    Q8_0 = 0,
    /// 256 K-quant values at six bits.
    Q6_K = 1,
    /// 256 K-quant values at five bits.
    Q5_K = 2,
    /// 256 K-quant values at four bits.
    Q4_K = 3,
    /// IQ1 codebook with one shift per 32 values.
    IQ1_S = 4,
    /// IQ1 codebook with one shift per eight values.
    IQ1_M = 5,
    /// Compact IQ2 codebook and parity signs.
    IQ2_XXS = 6,
    /// IQ2 codebook with explicit signs.
    IQ2_S = 7,
    /// Compact IQ3 codebook and parity signs.
    IQ3_XXS = 8,
    /// IQ3 codebook with explicit signs.
    IQ3_S = 9,
    /// E8M0 scale and 32 packed E2M1 values.
    MXFP4 = 10,
}

impl DsGgufType {
    /// Kernel ABI code for this format: its `#[repr(i32)]` discriminant.
    #[expect(
        clippy::as_conversions,
        reason = "reading the discriminant of a fieldless #[repr(i32)] enum is lossless"
    )]
    const fn abi_code(self) -> i32 {
        self as i32
    }

    /// Number of unpacked weights in one block.
    pub const fn block_values(self) -> usize {
        match self {
            Self::Q8_0 | Self::MXFP4 => 32,
            _ => 256,
        }
    }

    /// Byte length of one packed block.
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::Q8_0 => 34,
            Self::Q6_K => 210,
            Self::Q5_K => 176,
            Self::Q4_K => 144,
            Self::IQ1_S => 50,
            Self::IQ1_M => 56,
            Self::IQ2_XXS => 66,
            Self::IQ2_S => 82,
            Self::IQ3_XXS => 98,
            Self::IQ3_S => 110,
            Self::MXFP4 => 17,
        }
    }

    /// Packed byte length, or `None` if the row is empty, unaligned, or too large.
    pub fn row_bytes(self, k: usize) -> Option<usize> {
        let block = self.block_values();
        if k == 0 || !k.is_multiple_of(block) {
            return None;
        }
        (k / block).checked_mul(self.block_bytes())
    }

    fn matrix_bytes(self, n: usize, k: usize) -> Option<usize> {
        self.row_bytes(k)?.checked_mul(n)
    }
}

fn check_gguf_device(stream: &CudaStream, devices: &[i32]) -> Result<()> {
    let device = stream.device_id();
    anyhow::ensure!(
        devices.iter().all(|&id| id == device) && current_cuda_device()? == device,
        "GGUF buffers, stream, and selected device must use the same GPU"
    );
    let mut capture_status = 0;
    // SAFETY: The stream is live and CUDA writes one status enum to the local.
    let status = unsafe { ffi::cuda_stream_is_capturing(stream.raw(), &raw mut capture_status) };
    check_cuda(status, "cudaStreamIsCapturing")?;
    anyhow::ensure!(
        capture_status == 0,
        "GGUF buffer borrows cannot outlive graph capture"
    );
    Ok(())
}

fn check_gguf_gemv<T: Copy>(
    format: DsGgufType,
    input: &DeviceBuf<u16>,
    weights: &DeviceBuf<u8>,
    output: &DeviceBuf<T>,
    (m, n, k): (usize, usize, usize),
    stream: &CudaStream,
) -> Result<(i32, i32, i32)> {
    anyhow::ensure!(
        m > 0
            && n > 0
            && m.checked_mul(k) == Some(input.len())
            && m.checked_mul(n) == Some(output.len())
            && format.matrix_bytes(n, k) == Some(weights.len()),
        "GGUF GEMV buffers do not match {format:?} M={m}, N={n}, K={k}"
    );
    check_gguf_device(
        stream,
        &[input.device_id(), weights.device_id(), output.device_id()],
    )?;
    Ok((m.try_into()?, n.try_into()?, k.try_into()?))
}

/// Queue a GGUF matrix projection with BF16 input `[m, k]` and BF16 output `[m, n]`.
///
/// Weights are native packed rows `[n, k]`. Order cross-stream consumers with a CUDA event.
///
/// # Errors
/// Returns an error if shapes or devices disagree, during graph capture, or if CUDA fails.
#[expect(
    clippy::too_many_arguments,
    reason = "public kernel wrapper keeps the existing shape-argument signature"
)]
pub fn gguf_gemv_bf16(
    format: DsGgufType,
    input: &DeviceBuf<u16>,
    weights: &DeviceBuf<u8>,
    output: &mut DeviceBuf<u16>,
    m: usize,
    n: usize,
    k: usize,
    stream: &CudaStream,
) -> Result<()> {
    let (m, n, k) = check_gguf_gemv(format, input, weights, output, (m, n, k), stream)?;
    // SAFETY: The live allocations fit the validated shapes and are on this stream's device.
    check_cuda(
        unsafe {
            ffi::ds_gguf_gemv_bf16(
                format.abi_code(),
                input.as_ptr(),
                weights.as_ptr(),
                output.as_mut_ptr(),
                m,
                n,
                k,
                stream.raw(),
            )
        },
        "ds_gguf_gemv_bf16",
    )
}

/// Queue a GGUF matrix projection with BF16 input `[m, k]` and FP32 output `[m, n]`.
///
/// # Errors
/// Returns an error if shapes or devices disagree, during graph capture, or if CUDA fails.
#[expect(
    clippy::too_many_arguments,
    reason = "public kernel wrapper keeps the existing shape-argument signature"
)]
pub fn gguf_gemv_f32(
    format: DsGgufType,
    input: &DeviceBuf<u16>,
    weights: &DeviceBuf<u8>,
    output: &mut DeviceBuf<f32>,
    m: usize,
    n: usize,
    k: usize,
    stream: &CudaStream,
) -> Result<()> {
    let (m, n, k) = check_gguf_gemv(format, input, weights, output, (m, n, k), stream)?;
    // SAFETY: The live allocations fit the validated shapes and are on this stream's device.
    check_cuda(
        unsafe {
            ffi::ds_gguf_gemv_f32(
                format.abi_code(),
                input.as_ptr(),
                weights.as_ptr(),
                output.as_mut_ptr(),
                m,
                n,
                k,
                stream.raw(),
            )
        },
        "ds_gguf_gemv_f32",
    )
}

macro_rules! gguf_gemv_wrapper {
    ($name:ident, $format:ident) => {
        #[doc = concat!("Queue the BF16 GEMV for native ", stringify!($format), " weights.")]
        ///
        /// # Errors
        /// Returns an error if shapes or devices disagree, during graph capture, or if CUDA fails.
        pub fn $name(
            input: &DeviceBuf<u16>,
            weights: &DeviceBuf<u8>,
            output: &mut DeviceBuf<u16>,
            m: usize,
            n: usize,
            k: usize,
            stream: &CudaStream,
        ) -> Result<()> {
            gguf_gemv_bf16(DsGgufType::$format, input, weights, output, m, n, k, stream)
        }
    };
}

gguf_gemv_wrapper!(gguf_q8_0_gemv_bf16, Q8_0);
gguf_gemv_wrapper!(gguf_q6_k_gemv_bf16, Q6_K);
gguf_gemv_wrapper!(gguf_q5_k_gemv_bf16, Q5_K);
gguf_gemv_wrapper!(gguf_q4_k_gemv_bf16, Q4_K);
gguf_gemv_wrapper!(gguf_iq1_s_gemv_bf16, IQ1_S);
gguf_gemv_wrapper!(gguf_iq1_m_gemv_bf16, IQ1_M);
gguf_gemv_wrapper!(gguf_iq2_xxs_gemv_bf16, IQ2_XXS);
gguf_gemv_wrapper!(gguf_iq2_s_gemv_bf16, IQ2_S);
gguf_gemv_wrapper!(gguf_iq3_xxs_gemv_bf16, IQ3_XXS);
gguf_gemv_wrapper!(gguf_iq3_s_gemv_bf16, IQ3_S);
gguf_gemv_wrapper!(gguf_mxfp4_gemv_bf16, MXFP4);

/// Queue dequantization of native GGUF rows into row-major BF16 `[n, k]`.
///
/// # Errors
/// Returns an error if shapes or devices disagree, during graph capture, or if CUDA fails.
pub fn gguf_dequant_to_bf16(
    format: DsGgufType,
    weights: &DeviceBuf<u8>,
    output: &mut DeviceBuf<u16>,
    n: usize,
    k: usize,
    stream: &CudaStream,
) -> Result<()> {
    anyhow::ensure!(
        n > 0
            && format.matrix_bytes(n, k) == Some(weights.len())
            && n.checked_mul(k) == Some(output.len()),
        "GGUF dequantization buffers do not match {format:?} N={n}, K={k}"
    );
    check_gguf_device(stream, &[weights.device_id(), output.device_id()])?;
    // SAFETY: The checked buffers are disjoint and sized for all packed and unpacked rows.
    check_cuda(
        unsafe {
            ffi::ds_gguf_dequant_to_bf16(
                format.abi_code(),
                weights.as_ptr(),
                output.as_mut_ptr(),
                n.try_into()?,
                k.try_into()?,
                stream.raw(),
            )
        },
        "ds_gguf_dequant_to_bf16",
    )
}

/// Queue GGUF prefill into row-major BF16 output using native quantized weights.
/// The integer MMA path applies the checkpoint scales in FP32. Other shapes
/// use the native FP32 decoder where weight staging would round.
///
/// # Errors
/// Returns an error for invalid buffer lengths, devices, graph capture, or a CUDA failure.
#[expect(
    clippy::too_many_arguments,
    reason = "public kernel wrapper keeps the existing shape-argument signature"
)]
pub fn gguf_gemm_bf16_prefill(
    format: DsGgufType,
    input: &DeviceBuf<u16>,
    weights: &DeviceBuf<u8>,
    output: &mut DeviceBuf<u16>,
    scratch: &mut DeviceBuf<u16>,
    m: usize,
    n: usize,
    k: usize,
    stream: &CudaStream,
) -> Result<()> {
    let (m, n, k) = check_gguf_gemv(format, input, weights, output, (m, n, k), stream)?;
    anyhow::ensure!(
        scratch.len() > usize::try_from(k)? && scratch.device_id() == stream.device_id(),
        "GGUF prefill scratch must contain at least K+1 elements on the stream's GPU"
    );
    // SAFETY: The allocations are disjoint, on the current GPU, and fit the checked shapes.
    check_cuda(
        unsafe {
            ffi::ds_gguf_gemm_bf16_prefill(
                format.abi_code(),
                input.as_ptr(),
                weights.as_ptr(),
                output.as_mut_ptr(),
                scratch.as_mut_ptr(),
                scratch.len(),
                m,
                n,
                k,
                stream.raw(),
            )
        },
        "ds_gguf_gemm_bf16_prefill",
    )
}

/// Queue `Q4_K` or `Q8_0` embedding lookup and replicate rows into `[tokens, hc_mult, dim]`.
/// Out-of-range token IDs produce zeros.
///
/// # Errors
/// Returns an error for an unsupported format, invalid shapes or devices, graph capture,
/// or a CUDA failure.
pub fn gguf_embed_expand_hc_bf16(
    format: DsGgufType,
    token_ids: &DeviceBuf<u32>,
    embed: &DeviceBuf<u8>,
    output: &mut DeviceBuf<u16>,
    dim: usize,
    hc_mult: usize,
    stream: &CudaStream,
) -> Result<()> {
    anyhow::ensure!(
        matches!(format, DsGgufType::Q4_K | DsGgufType::Q8_0),
        "unsupported GGUF embedding type"
    );
    let row = format
        .row_bytes(dim)
        .ok_or_else(|| anyhow::anyhow!("invalid GGUF embedding width {dim}"))?;
    anyhow::ensure!(
        hc_mult > 0
            && !embed.is_empty()
            && embed.len().is_multiple_of(row)
            && token_ids
                .len()
                .checked_mul(hc_mult)
                .and_then(|n| n.checked_mul(dim))
                == Some(output.len()),
        "invalid GGUF embedding buffer lengths"
    );
    check_gguf_device(
        stream,
        &[token_ids.device_id(), embed.device_id(), output.device_id()],
    )?;
    // SAFETY: The checked kernel uses the row count derived from the embedding allocation.
    check_cuda(
        unsafe {
            ffi::ds_gguf_embed_expand_hc_bf16_checked(
                format.abi_code(),
                token_ids.as_ptr(),
                embed.as_ptr(),
                output.as_mut_ptr(),
                token_ids.len().try_into()?,
                dim.try_into()?,
                hc_mult.try_into()?,
                (embed.len() / row).try_into()?,
                stream.raw(),
            )
        },
        "ds_gguf_embed_expand_hc_bf16_checked",
    )
}

/// Queue `Q4_K` embedding lookup and replication into `[tokens, hc_mult, dim]`.
///
/// # Errors
/// Returns an error if shapes or devices disagree, during graph capture, or if CUDA fails.
pub fn gguf_q4_k_embed_expand_hc_bf16(
    token_ids: &DeviceBuf<u32>,
    embed: &DeviceBuf<u8>,
    output: &mut DeviceBuf<u16>,
    dim: usize,
    hc_mult: usize,
    stream: &CudaStream,
) -> Result<()> {
    gguf_embed_expand_hc_bf16(
        DsGgufType::Q4_K,
        token_ids,
        embed,
        output,
        dim,
        hc_mult,
        stream,
    )
}

/// Queue up to eight block-diagonal projections in one launch.
/// Input is `[m, groups, k]`, slices are `[rank, k]`, and output is `[m, groups, rank]`.
///
/// # Errors
/// Returns an error if shapes or devices disagree, during graph capture, or if CUDA fails.
#[expect(
    clippy::too_many_arguments,
    reason = "public kernel wrapper keeps the existing shape-argument signature"
)]
pub fn gguf_grouped_wo_a_bf16(
    format: DsGgufType,
    input: &DeviceBuf<u16>,
    slices: &[&DeviceBuf<u8>],
    output: &mut DeviceBuf<u16>,
    m: usize,
    k: usize,
    rank: usize,
    stream: &CudaStream,
) -> Result<()> {
    anyhow::ensure!(
        (1..=8).contains(&slices.len()),
        "GGUF grouped projection needs 1 to 8 slices"
    );
    let jobs = m.checked_mul(slices.len());
    let slice_bytes = format.matrix_bytes(rank, k);
    anyhow::ensure!(
        m > 0
            && rank > 0
            && jobs.and_then(|jobs| jobs.checked_mul(k)) == Some(input.len())
            && jobs.and_then(|jobs| jobs.checked_mul(rank)) == Some(output.len())
            && slices
                .iter()
                .all(|slice| slice_bytes == Some(slice.len())
                    && slice.device_id() == stream.device_id()),
        "GGUF grouped projection slice shape or device mismatch"
    );
    check_gguf_device(stream, &[input.device_id(), output.device_id()])?;
    let mut pointers = ffi::DsGgufSlicePtrs {
        slices: [std::ptr::null(); 8],
    };
    for (dst, slice) in pointers.slices.iter_mut().zip(slices) {
        *dst = slice.as_ptr();
    }
    // SAFETY: Each pointer is to a live validated device slice, and CUDA copies the array by value.
    check_cuda(
        unsafe {
            ffi::ds_gguf_grouped_wo_a_bf16_by_value(
                format.abi_code(),
                input.as_ptr(),
                pointers,
                output.as_mut_ptr(),
                m.try_into()?,
                slices.len().try_into()?,
                k.try_into()?,
                rank.try_into()?,
                stream.raw(),
            )
        },
        "ds_gguf_grouped_wo_a_bf16_by_value",
    )
}

/// Packed expert weights with their format and storage.
#[expect(
    clippy::exhaustive_enums,
    reason = "closed set: weights live either on the GPU or in mapped host memory"
)]
#[derive(Clone, Copy, Debug)]
pub enum GgufExpertWeight<'a> {
    /// Weights on the stream's CUDA device.
    Device(DsGgufType, &'a DeviceBuf<u8>),
    /// GPU-mapped, page-locked host weights.
    Mapped(DsGgufType, &'a PinnedHostBuf<u8>),
}

impl GgufExpertWeight<'_> {
    fn checked_ptr(self, n: usize, k: usize, device: i32) -> Result<(i32, *const u8, bool)> {
        let (format, ptr, len, in_vram) = match self {
            Self::Device(format, weights) => {
                anyhow::ensure!(
                    weights.device_id() == device,
                    "GGUF expert is on a different GPU"
                );
                (format, weights.as_ptr(), weights.len(), true)
            }
            Self::Mapped(format, weights) => (format, weights.as_ptr(), weights.len(), false),
        };
        anyhow::ensure!(
            format.matrix_bytes(n, k) == Some(len),
            "GGUF expert block size mismatch for {format:?} N={n}, K={k}"
        );
        Ok((format.abi_code(), ptr, in_vram))
    }
}

/// Gate, down, and up matrices for one routed expert.
#[derive(Clone, Copy, Debug)]
pub struct GgufExpert<'a> {
    /// Gate projection `[inter, hidden]`.
    pub w1: GgufExpertWeight<'a>,
    /// Down projection `[hidden, inter]`.
    pub w2: GgufExpertWeight<'a>,
    /// Up projection `[inter, hidden]`.
    pub w3: GgufExpertWeight<'a>,
}

/// Reusable device table borrowing the packed expert allocations.
#[derive(Debug)]
pub struct GgufExpertTable<'a> {
    entries: DeviceBuf<ffi::DsGgufExpertPtrs>,
    hidden: usize,
    inter: usize,
    uniform_formats: Option<(i32, i32)>,
    weights: PhantomData<&'a GgufExpert<'a>>,
}

impl<'a> GgufExpertTable<'a> {
    /// Validate the three matrices per expert and upload their descriptors to the GPU.
    ///
    /// # Errors
    /// Returns an error for empty or mismatched dimensions, invalid devices, graph capture,
    /// or a CUDA failure.
    pub fn new(
        experts: &[GgufExpert<'a>],
        hidden: usize,
        inter: usize,
        stream: &CudaStream,
    ) -> Result<Self> {
        anyhow::ensure!(
            !experts.is_empty() && hidden > 0 && inter > 0,
            "empty GGUF expert table or dimension"
        );
        i32::try_from(experts.len())?;
        i32::try_from(hidden)?;
        i32::try_from(inter)?;
        check_gguf_device(stream, &[])?;
        let device = stream.device_id();
        let mut descriptors = Vec::with_capacity(experts.len());
        for expert in experts {
            let (dtype_w1, w1, gate_vram) = expert.w1.checked_ptr(inter, hidden, device)?;
            let (dtype_w2, w2, down_vram) = expert.w2.checked_ptr(hidden, inter, device)?;
            let (dtype_w3, w3, up_vram) = expert.w3.checked_ptr(inter, hidden, device)?;
            descriptors.push(ffi::DsGgufExpertPtrs {
                w1,
                w2,
                w3,
                dtype_w1,
                dtype_w2,
                dtype_w3,
                is_vram: i32::from(gate_vram && down_vram && up_vram),
            });
        }
        let uniform_formats = descriptors.first().and_then(|first| {
            descriptors
                .iter()
                .all(|entry| {
                    entry.dtype_w1 == first.dtype_w1
                        && entry.dtype_w3 == first.dtype_w1
                        && entry.dtype_w2 == first.dtype_w2
                })
                .then_some((first.dtype_w1, first.dtype_w2))
        });
        let entries = DeviceBuf::from_slice(&descriptors, stream)?;
        stream.sync()?;
        Ok(Self {
            entries,
            hidden,
            inter,
            uniform_formats,
            weights: PhantomData,
        })
    }
}

/// Routing and accumulation settings for a GGUF routed expert pass.
#[derive(Clone, Copy, Debug)]
pub struct GgufMoeOptions {
    /// Entries per token in the routing ID and weight matrices.
    pub top_k: usize,
    /// `DeepSeek` `SwiGLU` clamp. Nonpositive values disable the clamp.
    pub swiglu_limit: f32,
    /// Scale applied to each routing weight.
    pub routed_scaling_factor: f32,
    /// Initialize output from zero. Otherwise add to the existing FP32 output.
    pub zero_out: bool,
}

/// Reusable device scratch for expert grouping and FP32 route partials.
#[derive(Debug)]
pub struct GgufMoeWorkspace {
    routes: DeviceBuf<i32>,
    partials: DeviceBuf<f32>,
}

impl GgufMoeWorkspace {
    /// Allocate scratch for a batch shape on the expert table's current device.
    ///
    /// # Errors
    /// Returns an error if the grouping shape or current device is invalid, or allocation fails.
    pub fn new(experts: &GgufExpertTable<'_>, m: usize, top_k: usize) -> Result<Self> {
        // SAFETY: This query only uses scalar dimensions.
        let plan_elems = unsafe {
            ffi::ds_gguf_moe_route_plan_elems(
                m.try_into()?,
                top_k.try_into()?,
                experts.entries.len().try_into()?,
            )
        };
        anyhow::ensure!(
            plan_elems > 0,
            "GGUF MoE batch shape exceeds grouping limits"
        );
        let partials = m
            .checked_mul(top_k)
            .and_then(|routes| routes.checked_mul(experts.hidden))
            .ok_or_else(|| anyhow::anyhow!("GGUF MoE partial count overflow"))?;
        let workspace = Self {
            routes: DeviceBuf::alloc(plan_elems)?,
            partials: DeviceBuf::alloc(partials)?,
        };
        anyhow::ensure!(
            workspace.routes.device_id() == experts.entries.device_id(),
            "GGUF MoE workspace must be allocated on the expert table's GPU"
        );
        Ok(workspace)
    }
}

/// Run the fused gate/up and deterministic down projections and wait for both.
/// Input is `[m, hidden]`, scratch is `[m, top_k, inter]`, and output is `[m, hidden]`.
/// Invalid route IDs contribute zero. Waiting keeps borrowed mapped weights live and
/// immutable through the `PCIe` reads.
///
/// # Errors
/// Returns an error if shapes or devices disagree, during graph capture, or if CUDA fails.
#[expect(
    clippy::too_many_arguments,
    reason = "public kernel wrapper keeps the existing shape-argument signature"
)]
pub fn gguf_moe_routed_forward(
    input: &DeviceBuf<u16>,
    topk_ids: &DeviceBuf<i32>,
    topk_weights: &DeviceBuf<f32>,
    experts: &GgufExpertTable<'_>,
    scratch: &mut DeviceBuf<u16>,
    output: &mut DeviceBuf<f32>,
    options: GgufMoeOptions,
    stream: &CudaStream,
) -> Result<()> {
    gguf_moe_forward(
        input,
        topk_ids,
        topk_weights,
        experts,
        scratch,
        output,
        options,
        None,
        stream,
    )
}

/// Run expert-grouped `MoE` with reusable caller-owned scratch. Uniform expert
/// tables share native packed weights across routes and use Tensor Cores
/// for larger compatible groups. Other tables use the native mixed-format
/// kernels. Waits for all mapped reads.
///
/// # Errors
/// Returns an error if shapes, scratch, or devices disagree, during graph capture, or if CUDA fails.
#[expect(
    clippy::too_many_arguments,
    reason = "public kernel wrapper keeps the existing shape-argument signature"
)]
pub fn gguf_moe_routed_forward_grouped(
    input: &DeviceBuf<u16>,
    topk_ids: &DeviceBuf<i32>,
    topk_weights: &DeviceBuf<f32>,
    experts: &GgufExpertTable<'_>,
    scratch: &mut DeviceBuf<u16>,
    output: &mut DeviceBuf<f32>,
    options: GgufMoeOptions,
    workspace: &mut GgufMoeWorkspace,
    stream: &CudaStream,
) -> Result<()> {
    gguf_moe_forward(
        input,
        topk_ids,
        topk_weights,
        experts,
        scratch,
        output,
        options,
        Some(workspace),
        stream,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared body of the two public routed-forward wrappers, which take the same arguments"
)]
fn gguf_moe_forward(
    input: &DeviceBuf<u16>,
    topk_ids: &DeviceBuf<i32>,
    topk_weights: &DeviceBuf<f32>,
    experts: &GgufExpertTable<'_>,
    scratch: &mut DeviceBuf<u16>,
    output: &mut DeviceBuf<f32>,
    options: GgufMoeOptions,
    workspace: Option<&mut GgufMoeWorkspace>,
    stream: &CudaStream,
) -> Result<()> {
    let m = input.len() / experts.hidden;
    let routes = m.checked_mul(options.top_k);
    anyhow::ensure!(
        m > 0
            && options.top_k > 0
            && input.len().is_multiple_of(experts.hidden)
            && routes == Some(topk_ids.len())
            && routes == Some(topk_weights.len())
            && routes.and_then(|routes| routes.checked_mul(experts.inter)) == Some(scratch.len())
            && input.len() == output.len(),
        "GGUF routed forward buffer lengths do not match the expert table and routing shape"
    );
    check_gguf_device(
        stream,
        &[
            input.device_id(),
            topk_ids.device_id(),
            topk_weights.device_id(),
            experts.entries.device_id(),
            scratch.device_id(),
            output.device_id(),
        ],
    )?;
    let m = m.try_into()?;
    let top_k = options.top_k.try_into()?;
    let hidden = experts.hidden.try_into()?;
    let inter = experts.inter.try_into()?;
    let n_experts = experts.entries.len().try_into()?;
    let (route_plan, partials) = if let Some(workspace) = workspace {
        // SAFETY: This query only uses scalar dimensions.
        let plan = unsafe { ffi::ds_gguf_moe_route_plan_elems(m, top_k, n_experts) };
        anyhow::ensure!(
            plan == 0
                || (workspace.routes.len() >= plan
                    && topk_ids
                        .len()
                        .checked_mul(experts.hidden)
                        .is_some_and(|required| workspace.partials.len() >= required)),
            "GGUF MoE grouping workspace is too small"
        );
        check_gguf_device(
            stream,
            &[workspace.routes.device_id(), workspace.partials.device_id()],
        )?;
        (
            workspace.routes.as_mut_ptr(),
            workspace.partials.as_mut_ptr(),
        )
    } else {
        (std::ptr::null_mut(), std::ptr::null_mut())
    };
    // Synchronize even if a later launch fails while earlier work reads pinned weights.
    let status = if let Some((w13, w2)) = experts.uniform_formats {
        // SAFETY: All buffers have validated shapes and devices. The table owns validated format
        // metadata, and `w13`/`w2` are the formats every table entry shares.
        unsafe {
            ffi::ds_gguf_moe_routed_forward_typed(
                input.as_ptr(),
                topk_ids.as_ptr(),
                topk_weights.as_ptr(),
                experts.entries.as_ptr(),
                scratch.as_mut_ptr(),
                output.as_mut_ptr(),
                m,
                top_k,
                hidden,
                inter,
                options.swiglu_limit,
                options.routed_scaling_factor,
                i32::from(options.zero_out),
                n_experts,
                w13,
                w2,
                route_plan,
                partials,
                stream.raw(),
            )
        }
    } else {
        // SAFETY: All buffers have validated shapes and devices. The table owns validated format
        // metadata, which the checked kernel reads per expert.
        unsafe {
            ffi::ds_gguf_moe_routed_forward_checked(
                input.as_ptr(),
                topk_ids.as_ptr(),
                topk_weights.as_ptr(),
                experts.entries.as_ptr(),
                scratch.as_mut_ptr(),
                output.as_mut_ptr(),
                m,
                top_k,
                hidden,
                inter,
                options.swiglu_limit,
                options.routed_scaling_factor,
                i32::from(options.zero_out),
                n_experts,
                stream.raw(),
            )
        }
    };
    let completed = stream.sync();
    check_cuda(status, "GGUF routed MoE forward")?;
    completed
}

/// Page-locked host memory mapped into all four GPUs' virtual address spaces over `PCIe`.
#[derive(Debug)]
pub struct PinnedHostBuf<T: Copy> {
    ptr: *mut T,
    len: usize,
}

// SAFETY: The allocation has a single owner and CUDA host allocations can be freed on other threads.
unsafe impl<T: Copy + Send> Send for PinnedHostBuf<T> {}
// SAFETY: Shared Rust borrows expose only immutable data. Writing through CUDA requires unsafe code.
unsafe impl<T: Copy + Sync> Sync for PinnedHostBuf<T> {}

impl<T: Copy> PinnedHostBuf<T> {
    fn alloc_uninitialized(len: usize) -> Result<Self> {
        let bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .filter(|&bytes| isize::try_from(bytes).is_ok())
            .ok_or_else(|| anyhow::anyhow!("pinned host buffer size overflow"))?;
        let mut raw: *mut c_void = std::ptr::null_mut();
        if bytes > 0 {
            check_cuda(
                // SAFETY: CUDA writes the new mapped host allocation's address to the live local
                // `raw`.
                unsafe { ffi::ds_cuda_malloc_uva_pinned(&raw mut raw, bytes) },
                "cudaHostAllocMapped",
            )?;
        }
        let buf = Self {
            ptr: if bytes == 0 {
                NonNull::<T>::dangling().as_ptr()
            } else {
                raw.cast::<T>()
            },
            len,
        };
        anyhow::ensure!(
            buf.ptr.is_aligned(),
            "cudaHostAlloc returned a misaligned host allocation"
        );
        Ok(buf)
    }

    /// Allocate pinned elements initialized with `T::default()`.
    ///
    /// # Errors
    /// Returns an error when the size is invalid or the CUDA allocation fails.
    pub fn alloc(len: usize) -> Result<Self>
    where
        T: Default,
    {
        let buf = Self::alloc_uninitialized(len)?;
        // SAFETY: This owned allocation fits len elements, and uninitialized elements
        // can be represented as MaybeUninit<T> until all slots have been written.
        let slots = unsafe {
            std::slice::from_raw_parts_mut(buf.ptr.cast::<std::mem::MaybeUninit<T>>(), len)
        };
        let value = T::default();
        for slot in slots {
            slot.write(value);
        }
        Ok(buf)
    }

    /// Copy initialized host elements into pinned, GPU-mapped memory.
    ///
    /// # Errors
    /// Returns an error when the size is invalid or the CUDA allocation fails.
    pub fn from_slice(src: &[T]) -> Result<Self> {
        let buf = Self::alloc_uninitialized(src.len())?;
        // SAFETY: The allocation fits src, does not alias it, and is initialized by this copy.
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), buf.ptr, src.len()) };
        Ok(buf)
    }

    /// Host pointer to the first element, also valid as a device pointer through UVA.
    #[inline]
    pub fn as_ptr(&self) -> *const T {
        self.ptr
    }

    /// Mutable host pointer to the first element, also valid as a device pointer through UVA.
    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr
    }

    /// Borrow the initialized elements.
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: `self.ptr` is this value's live, aligned allocation of `self.len` elements,
            // all initialized by `alloc` or `from_slice`. The shared borrow of `self` blocks Rust
            // writes; GPU writes need an unsafe FFI call whose caller orders them against it.
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    /// Mutably borrow the initialized elements.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        if self.len == 0 {
            &mut []
        } else {
            // SAFETY: `self.ptr` is this value's live, aligned allocation of `self.len` elements,
            // all initialized by `alloc` or `from_slice`. The mutable borrow of `self` makes this
            // the only Rust access; GPU access needs an unsafe FFI call whose caller orders it.
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }

    /// Number of elements in the buffer.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Test whether the buffer holds zero elements.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl<T: Copy> Drop for PinnedHostBuf<T> {
    fn drop(&mut self) {
        if self.len != 0 && std::mem::size_of::<T>() != 0 {
            // SAFETY: A nonzero byte size means `self.ptr` came from `cudaHostAlloc` in
            // `alloc_uninitialized` and is owned by `self`; this is its only free.
            unsafe {
                let _ = ffi::ds_cuda_free_uva_pinned(self.ptr.cast());
            }
        }
    }
}

/// Pageable CPU-only storage for explicit host-to-device staging copies.
#[derive(Debug)]
pub struct HostStagingBuf<T: Copy> {
    elements: Vec<T>,
}

impl<T: Copy> HostStagingBuf<T> {
    /// Allocate host storage and initialize it with `T::default()`.
    ///
    /// # Errors
    /// Returns an error if the allocation fails or exceeds Rust's allocation limit.
    pub fn alloc(len: usize) -> Result<Self>
    where
        T: Default,
    {
        let mut elements = Vec::new();
        elements.try_reserve_exact(len)?;
        elements.resize(len, T::default());
        Ok(Self { elements })
    }

    /// Borrow the pageable buffer's CPU pointer.
    pub fn as_ptr(&self) -> *const T {
        self.elements.as_ptr()
    }

    /// Borrow the pageable buffer's mutable CPU pointer.
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.elements.as_mut_ptr()
    }

    /// Borrow the initialized host buffer.
    pub fn as_slice(&self) -> &[T] {
        &self.elements
    }

    /// Mutably borrow the initialized host buffer.
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.elements
    }

    /// Return the number of elements in the host allocation.
    pub fn len(&self) -> usize {
        self.elements.len()
    }

    /// Test whether the host buffer contains zero elements.
    pub fn is_empty(&self) -> bool {
        self.elements.is_empty()
    }
}

/// A [`BumpArena`] whose pinned host backing can be read by kernels over `PCIe`.
pub struct PinnedArena {
    arena: BumpArena,
    _backing: PinnedHostBuf<u8>,
    _not_sync: PhantomData<*mut ()>,
}

impl std::fmt::Debug for PinnedArena {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PinnedArena")
            .field("capacity", &self.arena.capacity())
            .finish_non_exhaustive()
    }
}

// SAFETY: The data fields, `BumpArena` and `PinnedHostBuf<u8>`, are both `Send`, and the arena
// points into the backing that moves with it. The `_not_sync` marker only opts out of `Sync`.
unsafe impl Send for PinnedArena {}

impl PinnedArena {
    /// Allocate a pinned, GPU-mapped arena of at least `capacity_bytes`, rounded up to a
    /// multiple of 64 KiB with a 64 KiB minimum.
    ///
    /// # Errors
    /// Returns an error if the pinned allocation fails.
    ///
    /// # Panics
    /// Panics if CUDA reports success but returns a null pointer.
    pub fn new(capacity_bytes: usize) -> Result<Self> {
        let cap = capacity_bytes.max(64 * 1024).next_multiple_of(64 * 1024);
        let backing = PinnedHostBuf::<u8>::alloc(cap)?;
        let base = NonNull::new(backing.ptr).expect("UVA pinned ptr non-null");
        // SAFETY: `backing` stays alive inside `self` and drops AFTER `arena` (field drop order).
        let arena = unsafe { BumpArena::from_raw_parts(base, cap) };
        Ok(Self {
            arena,
            _backing: backing,
            _not_sync: PhantomData,
        })
    }

    /// Reclaim every arena allocation in O(1).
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

/// GPU-readable weights in device memory or pinned host memory mapped over `PCIe`.
#[expect(
    clippy::exhaustive_enums,
    reason = "closed set: weights live either on the GPU or in mapped host memory"
)]
#[derive(Debug)]
pub enum TieredBuf<T: Copy> {
    /// Weights resident on one GPU.
    Device(DeviceBuf<T>),
    /// Weights resident in page-locked host memory.
    MappedHost(PinnedHostBuf<T>),
}

impl<T: Copy> TieredBuf<T> {
    /// Pointer the GPU can read: a device pointer or a mapped host pointer.
    #[inline]
    pub fn gpu_ptr(&self) -> *const T {
        match self {
            Self::Device(b) => b.as_ptr(),
            Self::MappedHost(b) => b.as_ptr(),
        }
    }

    /// Number of elements in the buffer.
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::Device(b) => b.len(),
            Self::MappedHost(b) => b.len(),
        }
    }

    /// Test whether the buffer holds zero elements.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Test whether the weights are resident on a GPU.
    #[inline]
    pub fn is_device(&self) -> bool {
        matches!(self, Self::Device(_))
    }
}

/// Precompute DeepSeek-V4.1 `YaRN` `RoPE` interleaved `(cos, sin)` table `[max_pos, rope_dim]`.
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
    for (i, freq) in freqs.iter_mut().enumerate() {
        *freq = 1.0 / base.powf(size_f32(2 * i) / size_f32(rope_dim));
    }
    if original_seq_len > 0 {
        let corrected_dim = |rotations: f32| -> f32 {
            size_f32(rope_dim)
                * (size_f32(original_seq_len) / (rotations * 2.0 * std::f32::consts::PI)).ln()
                / (2.0 * base.ln())
        };
        let low = corrected_dim(beta_fast).floor().max(0.0);
        let high = corrected_dim(beta_slow).ceil().min(size_f32(rope_dim - 1));
        let span = (high - low).max(1e-3);
        for (i, f) in freqs.iter_mut().enumerate() {
            let ramp = ((size_f32(i) - low) / span).clamp(0.0, 1.0);
            let smooth = 1.0 - ramp;
            *f = (*f / factor) * (1.0 - smooth) + (*f) * smooth;
        }
    }

    let mut table = vec![0.0f32; max_pos * rope_dim];
    for pos in 0..max_pos {
        let row = &mut table[pos * rope_dim..(pos + 1) * rope_dim];
        for i in 0..half {
            let theta = size_f32(pos) * freqs[i];
            row[i * 2] = theta.cos();
            row[i * 2 + 1] = theta.sin();
        }
    }
    table
}

#[cfg(test)]
#[expect(
    clippy::panic_in_result_fn,
    reason = "tests assert inside Result-returning test functions; a failed assertion is the test \
              failure"
)]
mod kv_rounding_tests;

#[cfg(test)]
#[expect(
    clippy::too_many_lines,
    reason = "each GPU test sets up and checks one end-to-end kernel scenario; splitting them would \
              scatter shared setup across helpers"
)]
#[expect(
    clippy::panic_in_result_fn,
    reason = "tests assert inside Result-returning test functions; a failed assertion is the test \
              failure"
)]
mod tests {
    use super::*;
    use half::bf16;

    /// Narrows a test shape, count or index into the `i32` kernel ABI; test values always fit.
    fn i32_of(v: usize) -> i32 {
        i32::try_from(v).expect("test value fits i32")
    }

    /// Low byte of a wider codebook index, exactly what `as u8` gives; the high bits are packed
    /// separately.
    fn low_byte(v: usize) -> u8 {
        v.to_le_bytes()[0]
    }

    /// Converts a test count to `f64` exactly; test counts stay below 2^32.
    fn f64_of(v: usize) -> f64 {
        f64::from(u32::try_from(v).expect("test count fits u32"))
    }

    /// Rounds an `f64` reference value to the nearest `f32` for a kernel input.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::as_conversions,
        reason = "intentional round-to-nearest of reference log-probabilities to f32 kernel inputs"
    )]
    fn f64_to_f32(v: f64) -> f32 {
        v as f32
    }

    const GGUF_TEST_FORMATS: [DsGgufType; 11] = [
        DsGgufType::Q8_0,
        DsGgufType::Q6_K,
        DsGgufType::Q5_K,
        DsGgufType::Q4_K,
        DsGgufType::IQ1_S,
        DsGgufType::IQ1_M,
        DsGgufType::IQ2_XXS,
        DsGgufType::IQ2_S,
        DsGgufType::IQ3_XXS,
        DsGgufType::IQ3_S,
        DsGgufType::MXFP4,
    ];

    fn gguf_test_block(format: DsGgufType, seed: usize) -> (Vec<u8>, Vec<f32>) {
        use DsGgufType as Ty;
        // Selected entries from Maya's GGML CPU codebooks. IQ1 uses signed bytes
        // here, independently of the GPU's biased, nibble-packed representation.
        const IQ1: [(usize, u64); 4] = [
            (17, 0xffff_ffff_01ff_ff01),
            (300, 0xff00_0000_ff00_ff00),
            (1544, 0x01ff_0001_00ff_ff00),
            (2047, 0x0101_0101_0101_0101),
        ];
        const IQ2_XXS: [(usize, u64); 4] = [
            (0, 0x0808_0808_0808_0808),
            (17, 0x0808_0808_2b08_0808),
            (99, 0x0819_2b08_0808_0819),
            (255, 0x2b2b_2b19_0808_1908),
        ];
        const IQ2_S: [(usize, u64); 4] = [
            (17, 0x0808_0808_1919_0808),
            (256, 0x0819_0819_1919_1919),
            (513, 0x1908_0819_1908_0819),
            (771, 0x192b_0808_192b_0808),
        ];
        const IQ3_XXS: [(usize, u32); 4] = [
            (0, 0x0404_0404),
            (7, 0x0404_1414),
            (127, 0x141c_0c24),
            (255, 0x3e34_1c04),
        ];
        const IQ3_S: [(usize, u32); 4] = [
            (0, 0x0101_0101),
            (127, 0x0303_0101),
            (256, 0x0509_0507),
            (511, 0x0f0f_0101),
        ];
        const MXFP4: [f32; 16] = [
            0., 0.5, 1., 1.5, 2., 3., 4., 6., 0., -0.5, -1., -1.5, -2., -3., -4., -6.,
        ];
        let mut packed = vec![0u8; format.block_bytes()];
        let mut values = vec![0.0; format.block_values()];
        let d = [1. / 64., 1. / 32., 3. / 64., 5. / 128.][seed % 4];
        let d_bits = half::f16::from_f32(d).to_bits();
        packed[..2].copy_from_slice(&d_bits.to_le_bytes());
        match format {
            Ty::Q8_0 => {
                for (i, value) in values.iter_mut().enumerate() {
                    let q = i8::try_from((i * 13 + seed) % 37).unwrap() - 18;
                    packed[2 + i] = q.cast_unsigned();
                    *value = d * f32::from(q);
                }
            }
            Ty::MXFP4 => {
                let exponent = 122 + u8::try_from(seed % 4).unwrap();
                packed[0] = exponent;
                for (i, value) in values.iter_mut().enumerate() {
                    let q = (i * 5 + i / 16 * 7 + seed) % 16;
                    if i < 16 {
                        packed[1 + i] = u8::try_from(q).unwrap();
                    } else {
                        packed[i - 15] |= u8::try_from(q).unwrap() << 4;
                    }
                    *value = 2.0f32.powi(i32::from(exponent) - 127) * MXFP4[q];
                }
            }
            Ty::Q6_K => {
                packed[208..210].copy_from_slice(&d_bits.to_le_bytes());
                packed[..2].fill(0);
                for (i, value) in values.iter_mut().enumerate() {
                    let q = (i * 11 + seed) % 64;
                    let quarter = (i % 128) / 32;
                    let scale = i8::try_from((i / 16 + seed) % 9).unwrap() - 4;
                    let low = (i / 128) * 64 + i % 64;
                    packed[low] |= u8::try_from(q & 15).unwrap() << (4 * (quarter / 2));
                    packed[128 + (i / 128) * 32 + i % 32] |= u8::try_from(q >> 4).unwrap() << (2 * quarter);
                    packed[192 + i / 16] = scale.cast_unsigned();
                    *value = d * f32::from(scale) * (size_f32(q) - 32.0);
                }
            }
            Ty::Q4_K | Ty::Q5_K => {
                let min = 1.0 / 128.0;
                packed[2..4].copy_from_slice(&half::f16::from_f32(min).to_bits().to_le_bytes());
                for sub in 0..8 {
                    let scale = u8::try_from((sub + seed) * 13 % 64).unwrap();
                    let offset = u8::try_from((sub + seed) * 17 % 64).unwrap();
                    let scales = &mut packed[4..16];
                    if sub < 4 {
                        scales[sub] = scale;
                        scales[sub + 4] = offset;
                    } else {
                        scales[sub - 4] |= (scale >> 4) << 6;
                        scales[sub] |= (offset >> 4) << 6;
                        scales[sub + 4] = (offset << 4) | (scale & 15);
                    }
                    for lane in 0..32 {
                        let levels = if format == Ty::Q4_K { 16 } else { 32 };
                        let q = u8::try_from((lane * 5 + sub * 7 + seed) % levels).unwrap();
                        let bytes = if format == Ty::Q4_K { 16 } else { 48 };
                        packed[bytes + sub / 2 * 32 + lane] |= (q & 15) << (4 * (sub % 2));
                        if format == Ty::Q5_K {
                            packed[16 + lane] |= (q >> 4) << sub;
                        }
                        values[sub * 32 + lane] =
                            d * f32::from(scale) * f32::from(q) - min * f32::from(offset);
                    }
                }
            }
            Ty::IQ1_S | Ty::IQ1_M => {
                if format == Ty::IQ1_M {
                    packed[..2].fill(0);
                }
                for chunk in 0..8 {
                    let mut headers = 0u16;
                    let mut scales = 0u16;
                    for group in 0..4 {
                        let (index, grid) = IQ1[(group + chunk + seed) % IQ1.len()];
                        let shift = if format == Ty::IQ1_S { 0 } else { group / 2 };
                        let scale = (chunk + shift + seed) % 8;
                        let negative =
                            !(chunk + group * usize::from(format == Ty::IQ1_M) + seed).is_multiple_of(2);
                        if format == Ty::IQ1_S {
                            packed[2 + 4 * chunk + group] = low_byte(index);
                            headers |= u16::try_from(index >> 8).unwrap() << (3 * group);
                            headers |= u16::try_from(scale).unwrap() << 12 | (u16::from(negative) << 15);
                        } else {
                            packed[4 * chunk + group] = low_byte(index);
                            headers |=
                                (u16::try_from(index >> 8).unwrap() | (u16::from(negative) << 3)) << (4 * group);
                            scales |= u16::try_from(scale).unwrap() << (3 * shift);
                        }
                        let delta = if negative { -0.125 } else { 0.125 };
                        for (j, q) in grid.to_le_bytes().into_iter().enumerate() {
                            values[32 * chunk + 8 * group + j] =
                                d * size_f32(2 * scale + 1) * (f32::from(q.cast_signed()) + delta);
                        }
                    }
                    let header_offset = if format == Ty::IQ1_S { 34 } else { 32 } + 2 * chunk;
                    packed[header_offset..header_offset + 2]
                        .copy_from_slice(&headers.to_le_bytes());
                    if format == Ty::IQ1_M {
                        let offset = 48 + 2 * (chunk / 2);
                        let word = u16::from_le_bytes([packed[offset], packed[offset + 1]]);
                        let base_nibble = ((d_bits >> (4 * (chunk / 2))) & 15) << 12;
                        let word = word | base_nibble | (scales << (6 * (chunk % 2)));
                        packed[offset..offset + 2].copy_from_slice(&word.to_le_bytes());
                    }
                }
            }
            Ty::IQ2_XXS | Ty::IQ2_S | Ty::IQ3_XXS | Ty::IQ3_S => {
                for chunk in 0..8 {
                    let primary = (chunk * 3 + seed) % 16;
                    let secondary = (primary + 7) % 16;
                    let mut aux = u32::try_from(primary).unwrap() << 28;
                    for group in 0..4 {
                        let sample = (group + chunk + seed) % 4;
                        let sign = u8::try_from((sample * 37 + chunk + seed) % 128).unwrap();
                        let (grid, signs, scale) = match format {
                            Ty::IQ2_XXS => {
                                let (index, grid) = IQ2_XXS[sample];
                                packed[2 + chunk * 8 + group] = u8::try_from(index).unwrap();
                                aux |= u32::from(sign) << (7 * group);
                                (
                                    grid.to_le_bytes(),
                                    sign | ((u8::try_from(sign.count_ones()).unwrap() & 1) << 7),
                                    d * (size_f32(primary) + 0.5) / 4.,
                                )
                            }
                            Ty::IQ2_S => {
                                let (index, grid) = IQ2_S[sample];
                                packed[2 + chunk * 4 + group] = low_byte(index);
                                packed[66 + chunk] |= u8::try_from(index >> 8).unwrap() << (2 * group);
                                let signs = sign ^ 0xa5;
                                packed[34 + chunk * 4 + group] = signs;
                                packed[74 + chunk] = u8::try_from(primary | (secondary << 4)).unwrap();
                                let scale = if group < 2 { primary } else { secondary };
                                (grid.to_le_bytes(), signs, d * (size_f32(scale) + 0.5) / 4.)
                            }
                            Ty::IQ3_XXS | Ty::IQ3_S => {
                                let codebook = if format == Ty::IQ3_XXS {
                                    IQ3_XXS
                                } else {
                                    IQ3_S
                                };
                                let (lo, grid_lo) = codebook[sample];
                                let (hi, grid_hi) = codebook[(sample + 2) % 4];
                                let offset = 2 + 8 * chunk + 2 * group;
                                packed[offset] = low_byte(lo);
                                packed[offset + 1] = low_byte(hi);
                                let codes =
                                    (u64::from(grid_lo) | (u64::from(grid_hi) << 32)).to_le_bytes();
                                if format == Ty::IQ3_XXS {
                                    aux |= u32::from(sign) << (7 * group);
                                    (
                                        codes,
                                        sign | ((u8::try_from(sign.count_ones()).unwrap() & 1) << 7),
                                        d * (size_f32(primary) + 0.5) / 2.,
                                    )
                                } else {
                                    let signs = sign ^ 0xa5;
                                    packed[66 + chunk] |=
                                        u8::try_from((lo >> 8) | ((hi >> 8) << 1)).unwrap() << (2 * group);
                                    packed[74 + chunk * 4 + group] = signs;
                                    packed[106 + chunk / 2] |= u8::try_from(primary).unwrap() << (4 * (chunk % 2));
                                    (codes, signs, d * size_f32(2 * primary + 1))
                                }
                            }
                            _ => unreachable!("test only packs IQ2 or IQ3 here"),
                        };
                        for (j, q) in grid.into_iter().enumerate() {
                            let polarity = if signs & (1 << j) == 0 { 1.0 } else { -1.0 };
                            values[chunk * 32 + group * 8 + j] = scale * f32::from(q) * polarity;
                        }
                    }
                    let offset = match format {
                        Ty::IQ2_XXS => Some(6 + chunk * 8),
                        Ty::IQ3_XXS => Some(66 + chunk * 4),
                        _ => None,
                    };
                    if let Some(offset) = offset {
                        packed[offset..offset + 4].copy_from_slice(&aux.to_le_bytes());
                    }
                }
            }
        }
        (packed, values)
    }

    fn gguf_test_matrix(
        format: DsGgufType,
        n: usize,
        k: usize,
        seed: usize,
    ) -> (Vec<u8>, Vec<f32>) {
        let blocks = k / format.block_values();
        let mut packed = Vec::with_capacity(n * blocks * format.block_bytes());
        let mut values = Vec::with_capacity(n * k);
        for i in 0..n * blocks {
            let (block, decoded) = gguf_test_block(format, seed + i);
            packed.extend(block);
            values.extend(decoded);
        }
        (packed, values)
    }

    fn gguf_test_input(n: usize) -> Vec<u16> {
        (0..n)
            .map(|i| gguf_test_bf16((size_f32((i * 19 + i / 97) % 31) - 15.0) / 512.0))
            .collect()
    }

    fn gguf_test_bf16(value: f32) -> u16 {
        bf16::from_f32(value).to_bits()
    }

    fn gguf_test_float(bits: u16) -> f32 {
        bf16::from_bits(bits).to_f32()
    }

    fn gguf_cpu_dot(input: &[u16], weights: &[f32]) -> f32 {
        input
            .iter()
            .zip(weights)
            .fold(0.0, |sum, (&x, &w)| gguf_test_float(x).mul_add(w, sum))
    }

    fn gguf_max_abs(got: &[f32], expected: &[f32]) -> f32 {
        assert_eq!(got.len(), expected.len());
        got.iter()
            .zip(expected)
            .fold(0.0, |max, (&got, &expected)| {
                assert!(
                    got.is_finite() && expected.is_finite(),
                    "{got} vs {expected}"
                );
                max.max((got - expected).abs())
            })
    }

    #[test]
    fn engram_folded_gate_uses_fp32_checkpoint_weights() -> Result<()> {
        let rig = RigCluster::init()?;
        let stream = rig.create_stream()?;
        let mut hidden = DeviceBuf::from_slice(&[bf16::ONE.to_bits(); 4], &stream)?;
        let kv = [
            bf16::ONE.to_bits(),
            bf16::ONE.to_bits(),
            bf16::ONE.to_bits(),
            bf16::ONE.to_bits(),
            bf16::from_f32(128.0).to_bits(),
            bf16::from_f32(128.0).to_bits(),
            bf16::from_f32(128.0).to_bits(),
            bf16::from_f32(128.0).to_bits(),
        ];
        let kv = DeviceBuf::from_slice(&kv, &stream)?;
        let weights = [1.001_f32, -1.0, 0.0, 0.0];
        let folded = DeviceBuf::from_slice(&weights, &stream)?;
        let eps = 1e-6;
        check_cuda(
            // SAFETY: The inputs and weights contain one complete four-element row on the stream's
            // GPU.
            unsafe {
                ffi::ds_engram_gate_folded_f32(
                    hidden.as_mut_ptr(),
                    kv.as_ptr(),
                    folded.as_ptr(),
                    1,
                    4,
                    1,
                    eps,
                    stream.raw(),
                )
            },
            "folded Engram gate",
        )?;
        let mut result = [0; 4];
        hidden.copy_prefix_to_host(&mut result, &stream)?;
        let ndot = weights.iter().sum::<f32>() / (2.0 * (1.0 + eps));
        let expected = bf16::from_f32(1.0 + 128.0 / (1.0 + (-ndot.sqrt()).exp())).to_bits();
        let rounded_gate = bf16::from_f32(1.0 + 128.0 / (1.0 + (-0.001_f32).exp())).to_bits();
        assert_ne!(
            expected, rounded_gate,
            "the fixture must detect BF16 rounding of the gate"
        );
        assert_eq!(result, [expected; 4]);
        Ok(())
    }

    #[test]
    fn cublaslt_tensor_types_match_every_gpu_after_device_switch() -> Result<()> {
        const M: usize = 16;
        const N: usize = 24;
        const K: usize = 32;
        let rig = RigCluster::init()?;
        for gpu in [0, 1, 2, 3, 0] {
            rig.set_device(gpu)?;
            let stream = rig.create_stream()?;
            let row_value = |row| size_f32(row % 7 + gpu + 1);
            let col_value = |col| size_f32(col % 5 + 1);
            let input = (0..M * K)
                .map(|i| gguf_test_bf16(row_value(i / K)))
                .collect::<Vec<_>>();
            let weights = (0..N * K)
                .map(|i| gguf_test_bf16(col_value(i / K)))
                .collect::<Vec<_>>();
            let as_half = |bits| half::f16::from_f32(bf16::from_bits(bits).to_f32()).to_bits();
            let half_input = DeviceBuf::from_slice(
                &input.iter().copied().map(as_half).collect::<Vec<_>>(),
                &stream,
            )?;
            let half_weights = DeviceBuf::from_slice(
                &weights.iter().copied().map(as_half).collect::<Vec<_>>(),
                &stream,
            )?;
            let input = DeviceBuf::from_slice(&input, &stream)?;
            let weights = DeviceBuf::from_slice(&weights, &stream)?;
            let mut bf16_out = DeviceBuf::alloc(M * N)?;
            let mut f32_out = DeviceBuf::alloc(M * N)?;
            let mut half_out = DeviceBuf::alloc(M * N)?;
            // SAFETY: This call takes no pointers; it initializes cuBLASLt on the selected GPU.
            check_cuda(unsafe { ffi::ds_cublaslt_init() }, "cuBLASLt initialize selected GPU")?;
            check_cuda(
                // SAFETY: `input` holds `M * K` elements, `weights` `N * K` and `bf16_out` `M * N`,
                // all on the selected GPU with `stream`.
                unsafe {
                    ffi::ds_cublaslt_bf16_gemm_bf16(
                        input.as_ptr(),
                        weights.as_ptr(),
                        bf16_out.as_mut_ptr(),
                        i32_of(M),
                        i32_of(N),
                        i32_of(K),
                        stream.raw(),
                    )
                },
                "cuBLASLt BF16 output on selected GPU",
            )?;
            check_cuda(
                // SAFETY: `input` holds `M * K` elements, `weights` `N * K` and `f32_out` `M * N`,
                // all on the selected GPU with `stream`.
                unsafe {
                    ffi::ds_cublaslt_bf16_gemm_f32(
                        input.as_ptr(),
                        weights.as_ptr(),
                        f32_out.as_mut_ptr(),
                        i32_of(M),
                        i32_of(N),
                        i32_of(K),
                        stream.raw(),
                    )
                },
                "cuBLASLt FP32 output on selected GPU",
            )?;
            check_cuda(
                // SAFETY: `half_input` holds `M * K` elements, `half_weights` `N * K` and
                // `half_out` `M * N`, all on the selected GPU with `stream`.
                unsafe {
                    ffi::ds_cublaslt_f16_gemm_f32(
                        half_input.as_ptr(),
                        half_weights.as_ptr(),
                        half_out.as_mut_ptr(),
                        i32_of(M),
                        i32_of(N),
                        i32_of(K),
                        stream.raw(),
                    )
                },
                "cuBLASLt FP16 input on selected GPU",
            )?;
            let mut bf16_result = vec![0; M * N];
            let mut f32_result = vec![0.0; M * N];
            bf16_out.copy_to_host(&mut bf16_result, &stream)?;
            f32_out.copy_to_host(&mut f32_result, &stream)?;
            let mut half_result = vec![0.0; M * N];
            half_out.copy_to_host(&mut half_result, &stream)?;
            assert_eq!(f32_result, half_result, "GPU {gpu} FP16 input");
            for (i, (&got_bf16, got_f32)) in bf16_result.iter().zip(f32_result).enumerate() {
                let expected = row_value(i / N) * col_value(i % N) * size_f32(K);
                assert_eq!(got_bf16, gguf_test_bf16(expected), "GPU {gpu}, index {i}");
                assert_eq!(
                    got_f32.to_bits(),
                    expected.to_bits(),
                    "GPU {gpu}, index {i}"
                );
            }
        }
        Ok(())
    }

    fn measure_gguf_test(
        stream: &CudaStream,
        mut launch: impl FnMut() -> Result<()>,
    ) -> Result<f64> {
        const RUNS: u32 = 24;
        launch()?;
        stream.sync()?;
        let start = std::time::Instant::now();
        for _ in 0..RUNS {
            launch()?;
        }
        stream.sync()?;
        Ok(start.elapsed().as_secs_f64() * 1e6 / f64::from(RUNS))
    }

    #[test]
    fn gguf_prefill_m64_preserves_tiled_output_and_native_weight_precision() -> Result<()> {
        const M: usize = 64;
        const N: usize = 2304;
        const K: usize = 5120;
        const TILE: usize = 1024;
        const SMALL_N: usize = 16;
        const SMALL_K: usize = 64;
        let rig = RigCluster::init()?;
        rig.set_device(0)?;
        let stream = rig.create_stream()?;
        // Q8_0 rows with exactly representable weights, different row scales and
        // more than one tile. Each row's dot product is exactly representable in FP32.
        let mut packed = vec![0; N * K / 32 * 34];
        for (row, blocks) in packed.as_chunks_mut::<{ K / 32 * 34 }>().0.iter_mut().enumerate() {
            for block in blocks.as_chunks_mut::<34>().0.iter_mut() {
                block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
                block[2..].fill(u8::try_from(row % 7 + 1).unwrap());
            }
        }
        let input: Vec<_> = (0..M * K)
            .map(|i| gguf_test_bf16(size_f32(i / K % 5 + 1)))
            .collect();
        let input = DeviceBuf::from_slice(&input, &stream)?;
        let weights = DeviceBuf::from_slice(&packed, &stream)?;
        let mut native = DeviceBuf::alloc(M * N)?;
        let mut staged = DeviceBuf::alloc(M * N)?;
        let mut scratch = DeviceBuf::alloc(TILE * (K + 1))?;
        let format = DsGgufType::Q8_0;
        let native_us = measure_gguf_test(&stream, || {
            gguf_gemv_bf16(format, &input, &weights, &mut native, M, N, K, &stream)
        })?;
        let staged_us = measure_gguf_test(&stream, || {
            gguf_gemm_bf16_prefill(
                format,
                &input,
                &weights,
                &mut staged,
                &mut scratch,
                M,
                N,
                K,
                &stream,
            )
        })?;
        let mut expected = vec![0; M * N];
        let mut got = vec![0; M * N];
        native.copy_to_host(&mut expected, &stream)?;
        staged.copy_to_host(&mut got, &stream)?;
        assert_eq!(got, expected);
        for (i, value) in got.into_iter().enumerate() {
            let expected = (i / N % 5 + 1) * (i % N % 7 + 1) * K;
            assert_eq!(value, gguf_test_bf16(size_f32(expected)), "output index {i}");
        }
        eprintln!(
            "GGUF Q8_0 prefill M={M}, N={N}, K={K}: native={native_us:.3} us, tiled={staged_us:.3} us, speedup={:.3}x",
            native_us / staged_us
        );

        let mut mixed_rows = vec![0; SMALL_N * 2 * 34];
        for (row, blocks) in mixed_rows.as_chunks_mut::<68>().0.iter_mut().enumerate() {
            let delta: u16 = if row % 2 == 0 { 0x3c00 } else { 0x3c01 };
            blocks[..2].copy_from_slice(&delta.to_le_bytes());
            blocks[2] = 1;
            blocks[34..36].copy_from_slice(&0x3c00u16.to_le_bytes());
            blocks[36] = (-1i8).cast_unsigned();
        }
        let input = DeviceBuf::from_slice(&vec![gguf_test_bf16(1.0); M * SMALL_K], &stream)?;
        let weights = DeviceBuf::from_slice(&mixed_rows, &stream)?;
        let mut staged = DeviceBuf::alloc(M * SMALL_N)?;
        let mut scratch = DeviceBuf::alloc(8 * (SMALL_K + 1))?;
        gguf_gemm_bf16_prefill(
            format,
            &input,
            &weights,
            &mut staged,
            &mut scratch,
            M,
            SMALL_N,
            SMALL_K,
            &stream,
        )?;
        let mut got = vec![0; M * SMALL_N];
        staged.copy_to_host(&mut got, &stream)?;
        for (i, value) in got.into_iter().enumerate() {
            let expected = if i % 2 == 0 { 0.0 } else { 1.0 / 1024.0 };
            assert_eq!(value, gguf_test_bf16(expected), "output index {i}");
        }
        Ok(())
    }

    #[test]
    fn gguf_prefill_preserves_weight_residual_and_large_bf16_activations() -> Result<()> {
        const M: usize = 16;
        const N: usize = 16;
        const K: usize = 256;
        let rig = RigCluster::init()?;
        rig.set_device(0)?;
        let stream = rig.create_stream()?;
        let mut packed = vec![0; N * K / 32 * 34];
        for (row, blocks) in packed.as_chunks_mut::<{ K / 32 * 34 }>().0.iter_mut().enumerate() {
            let scale = if row % 2 == 0 { 0x3c00u16 } else { 0x3c01 };
            blocks[..2].copy_from_slice(&scale.to_le_bytes());
            blocks[2] = 3;
            blocks[34..36].copy_from_slice(&0x3c00u16.to_le_bytes());
            blocks[36] = (-3i8).cast_unsigned();
        }
        let input_value = |row| if row % 2 == 0 { 1.0 } else { 131_072.0 };
        let input = DeviceBuf::from_slice(
            &(0..M * K)
                .map(|i| gguf_test_bf16(input_value(i / K)))
                .collect::<Vec<_>>(),
            &stream,
        )?;
        let weights = DeviceBuf::from_slice(&packed, &stream)?;
        let mut output = DeviceBuf::alloc(M * N)?;
        let mut scratch = DeviceBuf::alloc(M * K + M + N * (K + 1 + 2 * M))?;
        gguf_gemm_bf16_prefill(
            DsGgufType::Q8_0,
            &input,
            &weights,
            &mut output,
            &mut scratch,
            M,
            N,
            K,
            &stream,
        )?;
        let mut actual = vec![0; M * N];
        output.copy_to_host(&mut actual, &stream)?;
        for (i, got) in actual.into_iter().enumerate() {
            let expected = if (i % N).is_multiple_of(2) {
                0.0
            } else {
                3.0 / 1024.0 * input_value(i / N)
            };
            assert_eq!(got, gguf_test_bf16(expected), "output index {i}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the installed Mix-128G checkpoint and an idle GPU rig"]
    fn gguf_small_batches_match_independent_single_row_projections() -> Result<()> {
        use anyhow::Context as _;
        use ds_weights::DType;

        const N: usize = 129; // Exercises an incomplete 16-channel output tile.
        const ROWS: [usize; 5] = [2, 4, 5, 6, 8];
        let checkpoint = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/deepseek-4.1-flash-1017");
        let store = ds_weights::GgufWeightStore::open(checkpoint, 0)?;
        let rig = RigCluster::init()?;
        rig.set_device(0)?;
        let stream = rig.create_stream()?;
        for (dtype, format) in [
            (DType::Q4_K, DsGgufType::Q4_K),
            (DType::Q5_K, DsGgufType::Q5_K),
            (DType::Q6_K, DsGgufType::Q6_K),
            (DType::Q8_0, DsGgufType::Q8_0),
            (DType::IQ1_S, DsGgufType::IQ1_S),
            (DType::IQ1_M, DsGgufType::IQ1_M),
            (DType::IQ2_XXS, DsGgufType::IQ2_XXS),
        ] {
            let tensor = store
                .iter_metas()
                .filter(|meta| {
                    meta.dtype == dtype
                        && !meta.big_endian
                        && meta.shape.len() == 2
                        && meta.shape[0] >= N
                        && meta.shape[1] >= 512
                        && meta.shape[1].is_multiple_of(256)
                        && !meta.name.contains("engram")
                })
                .min_by(|a, b| a.name.cmp(&b.name))
                .with_context(|| format!("Mix-128G fixture for {dtype:?}"))?;
            let k = tensor.shape[1];
            let bytes = store.tensor_bytes(&tensor.name)?;
            let matrix_bytes = format
                .matrix_bytes(N, k)
                .context("invalid fixture dimensions")?;
            let weights = DeviceBuf::from_slice(&bytes[..matrix_bytes], &stream)?;
            let activations = gguf_test_input(8 * k);
            let mut reference = vec![0.0_f32; 8 * N];
            let mut single = DeviceBuf::alloc(N)?;
            for (row, expected) in activations
                .chunks_exact(k)
                .zip(reference.as_chunks_mut::<N>().0.iter_mut())
            {
                let single_input = DeviceBuf::from_slice(row, &stream)?;
                gguf_gemv_f32(
                    format,
                    &single_input,
                    &weights,
                    &mut single,
                    1,
                    N,
                    k,
                    &stream,
                )?;
                single.copy_to_host(expected, &stream)?;
            }
            for m in ROWS {
                let input = DeviceBuf::from_slice(&activations[..m * k], &stream)?;
                let mut batch = DeviceBuf::alloc(m * N)?;
                gguf_gemv_f32(format, &input, &weights, &mut batch, m, N, k, &stream)?;
                let mut actual = vec![0.0_f32; m * N];
                batch.copy_to_host(&mut actual, &stream)?;
                let expected = &reference[..m * N];
                let error = actual
                    .iter()
                    .zip(expected)
                    .map(|(&a, &b)| f64::from(a - b).powi(2))
                    .sum::<f64>();
                let norm = expected.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>();
                let relative_rms = (error / norm).sqrt();
                eprintln!("{format:?} M={m}, K={k}, relative RMS {relative_rms:.8}");
                assert!(
                    relative_rms < 1e-4,
                    "{format:?} M={m}, K={k}, relative RMS {relative_rms}"
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the installed Mix-128G checkpoint and an idle GPU rig"]
    fn gguf_prefill_matches_native_fp32_on_mix_128g() -> Result<()> {
        const ROWS: [usize; 11] = [2, 4, 5, 6, 8, 16, 32, 64, 65, 256, 1024];
        const MAX_ROWS: usize = 1024;
        use anyhow::Context as _;
        use ds_weights::DType;

        let checkpoint = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/deepseek-4.1-flash-1017");
        let store = ds_weights::GgufWeightStore::open(checkpoint, 0)?;
        let rig = RigCluster::init()?;
        rig.set_device(0)?;
        let stream = rig.create_stream()?;
        for (dtype, format) in [
            (DType::Q4_K, DsGgufType::Q4_K),
            (DType::Q5_K, DsGgufType::Q5_K),
            (DType::Q6_K, DsGgufType::Q6_K),
            (DType::Q8_0, DsGgufType::Q8_0),
            (DType::IQ1_S, DsGgufType::IQ1_S),
            (DType::IQ1_M, DsGgufType::IQ1_M),
            (DType::IQ2_XXS, DsGgufType::IQ2_XXS),
        ] {
            // Mix-128G uses IQ2_XXS for the transposed down-projection shape.
            let (n, k) = if format == DsGgufType::IQ2_XXS {
                (5120, 2304)
            } else {
                (2304, 5120)
            };
            let tensor = store
                .iter_metas()
                .filter(|meta| {
                    meta.dtype == dtype
                        && !meta.big_endian
                        && meta.shape.len() >= 2
                        && meta.shape.last() == Some(&k)
                        && meta.shape[..meta.shape.len() - 1].iter().product::<usize>() >= n
                        && !meta.name.contains("engram")
                })
                .min_by(|a, b| a.name.cmp(&b.name))
                .with_context(|| format!("Mix-128G n={n}, k={k} fixture for {dtype:?}"))?;
            let bytes = store.tensor_bytes(&tensor.name)?;
            let matrix_bytes = format
                .matrix_bytes(n, k)
                .context("invalid fixture dimensions")?;
            let weights = DeviceBuf::from_slice(&bytes[..matrix_bytes], &stream)?;
            let activations = gguf_test_input(MAX_ROWS * k);
            let full_input = DeviceBuf::from_slice(&activations, &stream)?;
            let independent = DeviceBuf::<f32>::alloc(MAX_ROWS * n)?;
            for row in 0..MAX_ROWS {
                check_cuda(
                    // SAFETY: Each launch reads one full input row and writes a distinct output
                    // row; `row < MAX_ROWS` keeps both offsets inside the `MAX_ROWS`-row
                    // allocations, which outlive the stream sync.
                    unsafe {
                        ffi::ds_gguf_gemv_f32(
                            format.abi_code(),
                            full_input.as_ptr().wrapping_add(row * k),
                            weights.as_ptr(),
                            independent.as_ptr().cast_mut().wrapping_add(row * n),
                            1,
                            i32_of(n),
                            i32_of(k),
                            stream.raw(),
                        )
                    },
                    "reference single-row GGUF projection",
                )?;
            }
            let mut reference = vec![0.0; MAX_ROWS * n];
            independent.copy_to_host(&mut reference, &stream)?;
            let mut scratch =
                DeviceBuf::alloc(MAX_ROWS * k + MAX_ROWS + n * (k + 1 + 2 * MAX_ROWS))?;

            for m in ROWS {
                let expected = &reference[..m * n];
                let input = DeviceBuf::from_slice(&activations[..m * k], &stream)?;
                let mut native = DeviceBuf::alloc(m * n)?;
                let mut staged = DeviceBuf::alloc(m * n)?;
                gguf_gemv_f32(format, &input, &weights, &mut native, m, n, k, &stream)?;
                gguf_gemm_bf16_prefill(
                    format,
                    &input,
                    &weights,
                    &mut staged,
                    &mut scratch,
                    m,
                    n,
                    k,
                    &stream,
                )?;
                let mut native_result = vec![0.0; m * n];
                let mut result = vec![0; m * n];
                native.copy_to_host(&mut native_result, &stream)?;
                staged.copy_to_host(&mut result, &stream)?;
                let norm = expected.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>();
                let relative_rms = |actual: &[f32]| {
                    (actual
                        .iter()
                        .zip(expected)
                        .map(|(a, b)| f64::from(a - b).powi(2))
                        .sum::<f64>()
                        / norm)
                        .sqrt()
                };
                let native_rms = relative_rms(&native_result);
                let actual: Vec<_> = result.into_iter().map(gguf_test_float).collect();
                let bf16_rms = relative_rms(&actual);
                eprintln!(
                    "{format:?} {}: M={m}, FP32 relative RMS {native_rms:.9}, BF16 relative RMS {bf16_rms:.7}",
                    tensor.name
                );
                assert!(
                    native_rms < 1e-5,
                    "{format:?} M={m} FP32 relative RMS {native_rms}"
                );
                assert!(
                    bf16_rms < 0.0035,
                    "{format:?} M={m} BF16 relative RMS {bf16_rms}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn gguf_expert_prefill_handles_busy_mapped_and_sparse_resident_routes() -> Result<()> {
        const M: usize = 16;
        const TOP_K: usize = 2;
        const HIDDEN: usize = 512;
        const INTER: usize = 256;
        let rig = RigCluster::init()?;
        rig.set_device(0)?;
        let stream = rig.create_stream()?;
        let format = DsGgufType::IQ1_S;
        let mut cold_matrices = Vec::new();
        let mut resident_matrices = Vec::new();
        for (index, (n, k)) in [(INTER, HIDDEN), (HIDDEN, INTER), (INTER, HIDDEN)]
            .into_iter()
            .cycle()
            .take(15)
            .enumerate()
        {
            let (packed, _) = gguf_test_matrix(format, n, k, index + 3);
            if index < 12 {
                cold_matrices.push(PinnedHostBuf::from_slice(&packed)?);
            } else {
                resident_matrices.push(DeviceBuf::from_slice(&packed, &stream)?);
                stream.sync()?;
            }
        }
        let experts: [_; 5] = std::array::from_fn(|expert| {
            let matrix = |i: usize| {
                if expert < 4 {
                    GgufExpertWeight::Mapped(format, &cold_matrices[3 * expert + i])
                } else {
                    GgufExpertWeight::Device(format, &resident_matrices[i])
                }
            };
            GgufExpert {
                w1: matrix(0),
                w2: matrix(1),
                w3: matrix(2),
            }
        });
        let table = GgufExpertTable::new(&experts, HIDDEN, INTER, &stream)?;
        let mut descriptors = [ffi::DsGgufExpertPtrs {
            w1: std::ptr::null(),
            w2: std::ptr::null(),
            w3: std::ptr::null(),
            dtype_w1: 0,
            dtype_w2: 0,
            dtype_w3: 0,
            is_vram: 0,
        }; 5];
        table.entries.copy_to_host(&mut descriptors, &stream)?;
        let mut ids = [0; M * TOP_K];
        for (index, row) in ids.as_chunks_mut::<TOP_K>().0.iter_mut().enumerate() {
            *row = [i32_of(index / 4), -1];
        }
        ids[1] = 4;
        let ids = DeviceBuf::from_slice(&ids, &stream)?;
        let weights = DeviceBuf::from_slice(&[0.75; M * TOP_K], &stream)?;
        let mut workspace = GgufMoeWorkspace::new(&table, M, TOP_K)?;
        let mut intermediate = DeviceBuf::alloc(M * TOP_K * INTER)?;
        let mut staged = DeviceBuf::alloc(M * HIDDEN)?;
        let mut native = DeviceBuf::alloc(M * HIDDEN)?;
        let mut staging = DeviceBuf::alloc(1024 * 1024)?;
        let aux = rig.create_stream()?;
        let ready = [CudaEvent::new()?, CudaEvent::new()?];
        let consumed = [CudaEvent::new()?, CudaEvent::new()?];
        let transfer = ffi::DsGgufPrefillTransfer {
            stream: aux.raw(),
            ready: [ready[0].raw(), ready[1].raw()],
            consumed: [consumed[0].raw(), consumed[1].raw()],
        };
        for overflow in [false, true] {
            let mut input = gguf_test_input(M * HIDDEN);
            if overflow {
                input[HIDDEN + 7] = gguf_test_bf16(131_072.0);
            }
            let input = DeviceBuf::from_slice(&input, &stream)?;
            let options = GgufMoeOptions {
                top_k: TOP_K,
                swiglu_limit: 7.0,
                routed_scaling_factor: 1.0,
                zero_out: true,
            };
            gguf_moe_routed_forward_grouped(
                &input,
                &ids,
                &weights,
                &table,
                &mut intermediate,
                &mut native,
                options,
                &mut workspace,
                &stream,
            )?;
            // SAFETY: Both descriptors use one format for all matrices, and
            // their allocations and the workspace remain live through sync.
            let code = unsafe {
                ffi::ds_gguf_moe_routed_prefill(
                    input.as_ptr(),
                    ids.as_ptr(),
                    weights.as_ptr(),
                    table.entries.as_ptr(),
                    descriptors.as_ptr(),
                    intermediate.as_mut_ptr(),
                    staged.as_mut_ptr(),
                    i32_of(M),
                    i32_of(TOP_K),
                    i32_of(HIDDEN),
                    i32_of(INTER),
                    7.0,
                    i32_of(experts.len()),
                    format.abi_code(),
                    format.abi_code(),
                    workspace.routes.as_mut_ptr(),
                    workspace.partials.as_mut_ptr(),
                    staging.as_mut_ptr(),
                    staging.len(),
                    0,
                    std::ptr::null_mut(),
                    stream.raw(),
                    &raw const transfer,
                    0,
                )
            };
            check_cuda(code, "GGUF busy expert prefill")?;
            let mut expected = vec![0.0; M * HIDDEN];
            let mut actual = vec![0.0; M * HIDDEN];
            native.copy_to_host(&mut expected, &stream)?;
            staged.copy_to_host(&mut actual, &stream)?;
            if overflow {
                assert_eq!(actual, expected, "overflow must use native calculation");
            } else {
                let error = gguf_max_abs(&actual, &expected);
                let peak = expected
                    .iter()
                    .fold(0.0_f32, |peak, value| peak.max(value.abs()));
                assert!(peak > 0.0 && error / peak < 0.012, "{error} / {peak}");
                // This route table drives both resident and mapped experts and
                // contains jobs on both sides of the q8 tensor threshold.
                check_cuda(
                    // SAFETY: The buffers cover all token and route rows, and the workspace and
                    // staging buffers belong to this table and stream.
                    unsafe {
                        ffi::ds_gguf_q8_moe(
                            input.as_ptr(),
                            ids.as_ptr(),
                            weights.as_ptr(),
                            table.entries.as_ptr(),
                            intermediate.as_mut_ptr(),
                            staged.as_mut_ptr(),
                            i32_of(M),
                            i32_of(TOP_K),
                            i32_of(HIDDEN),
                            i32_of(INTER),
                            7.0,
                            i32_of(experts.len()),
                            format.abi_code(),
                            format.abi_code(),
                            workspace.routes.as_mut_ptr(),
                            workspace.partials.as_mut_ptr(),
                            staging.as_mut_ptr(),
                            staging.len(),
                            1,
                            stream.raw(),
                        )
                    },
                    "q8_1 mixed resident and mapped expert routes",
                )?;
                staged.copy_to_host(&mut actual, &stream)?;
                let quant_error = gguf_max_abs(&actual, &expected);
                assert!(
                    quant_error / peak < 0.05,
                    "q8_1 routed error {quant_error} / {peak}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn gguf_grouped_moe_matches_direct_with_device_and_mapped_experts() -> Result<()> {
        const HIDDEN: usize = 5120;
        const INTER: usize = 2304;
        const TOP_K: usize = 6;
        let rig = RigCluster::init()?;
        rig.set_device(0)?;
        let stream = rig.create_stream()?;
        let format = DsGgufType::IQ1_S;
        let weight_bytes = format.matrix_bytes(INTER, HIDDEN).unwrap();
        let mut all_device = Vec::new();
        for i in 0..TOP_K * 3 {
            // Valid IQ1_S blocks, with a different scale and grid pattern per matrix.
            let mut bytes = vec![u8::try_from(22 + i).unwrap(); weight_bytes];
            for block in bytes.as_chunks_mut::<50>().0.iter_mut() {
                block[..2].copy_from_slice(&(0x2000 + u16::try_from(i).unwrap() * 48).to_le_bytes());
            }
            all_device.push(DeviceBuf::from_slice(&bytes, &stream)?);
        }
        let mut mapped = Vec::new();
        for weight in &all_device[(TOP_K - 1) * 3..] {
            let mut host = PinnedHostBuf::<u8>::alloc(weight_bytes)?;
            weight.copy_to_host(host.as_mut_slice(), &stream)?;
            mapped.push(host);
        }

        for cold in [false, true] {
            let experts = (0..TOP_K)
                .map(|expert| {
                    let matrix = |role| {
                        if cold && expert == TOP_K - 1 {
                            GgufExpertWeight::Mapped(format, &mapped[role])
                        } else {
                            GgufExpertWeight::Device(format, &all_device[expert * 3 + role])
                        }
                    };
                    GgufExpert {
                        w1: matrix(0),
                        w2: matrix(1),
                        w3: matrix(2),
                    }
                })
                .collect::<Vec<_>>();
            let table = GgufExpertTable::new(&experts, HIDDEN, INTER, &stream)?;
            for m in [1, 2, 4, 8, 64] {
                let routes = m * TOP_K;
                let input = DeviceBuf::from_slice(&gguf_test_input(m * HIDDEN), &stream)?;
                let mut ids = (0..routes)
                    .map(|i| i32_of((i / TOP_K + i % TOP_K) % TOP_K))
                    .collect::<Vec<_>>();
                let weights = (0..routes)
                    .map(|i| size_f32(i % TOP_K + 1) / 32.0)
                    .collect::<Vec<_>>();
                let mut device_ids = DeviceBuf::from_slice(&ids, &stream)?;
                let device_weights = DeviceBuf::from_slice(&weights, &stream)?;
                let mut native_scratch = DeviceBuf::alloc(routes * INTER)?;
                let mut typed_scratch = DeviceBuf::alloc(routes * INTER)?;
                let mut native = DeviceBuf::alloc(m * HIDDEN)?;
                let mut typed = DeviceBuf::alloc(m * HIDDEN)?;
                let mut workspace = if m > 1 {
                    Some(GgufMoeWorkspace::new(&table, m, TOP_K)?)
                } else {
                    None
                };
                let mut run = |native_mode: bool, device_ids: &DeviceBuf<i32>, zero_out: bool| {
                    let zero_out = i32::from(zero_out);
                    let status = if native_mode {
                        // SAFETY: Every buffer matches the `m`-token, `TOP_K`-route shapes passed
                        // here, and `table` describes all routed experts.
                        unsafe {
                            ffi::ds_gguf_moe_routed_forward_checked(
                                input.as_ptr(),
                                device_ids.as_ptr(),
                                device_weights.as_ptr(),
                                table.entries.as_ptr(),
                                native_scratch.as_mut_ptr(),
                                native.as_mut_ptr(),
                                i32_of(m),
                                i32_of(TOP_K),
                                i32_of(HIDDEN),
                                i32_of(INTER),
                                7.0,
                                1.75,
                                zero_out,
                                i32_of(TOP_K),
                                stream.raw(),
                            )
                        }
                    } else {
                        let (plan, partials) = workspace
                            .as_mut()
                            .map_or((std::ptr::null_mut(), std::ptr::null_mut()), |w| {
                                (w.routes.as_mut_ptr(), w.partials.as_mut_ptr())
                            });
                        // SAFETY: The workspace is exclusive until stream sync, and every buffer
                        // matches the `m`-token, `TOP_K`-route shapes passed here.
                        unsafe {
                            ffi::ds_gguf_moe_routed_forward_typed(
                                input.as_ptr(),
                                device_ids.as_ptr(),
                                device_weights.as_ptr(),
                                table.entries.as_ptr(),
                                typed_scratch.as_mut_ptr(),
                                typed.as_mut_ptr(),
                                i32_of(m),
                                i32_of(TOP_K),
                                i32_of(HIDDEN),
                                i32_of(INTER),
                                7.0,
                                1.75,
                                zero_out,
                                i32_of(TOP_K),
                                format.abi_code(),
                                format.abi_code(),
                                plan,
                                partials,
                                stream.raw(),
                            )
                        }
                    };
                    check_cuda(status, "GGUF direct or expert-grouped test pass")
                };
                let baseline = measure_gguf_test(&stream, || run(true, &device_ids, true))?;
                let candidate = measure_gguf_test(&stream, || run(false, &device_ids, true))?;
                eprintln!(
                    "GGUF IQ1_S MoE M={m}, mapped={cold}: direct={baseline:.3} us, typed={candidate:.3} us"
                );

                ids[0] = -1;
                ids[routes - 1] = i32_of(TOP_K);
                device_ids.copy_from_host(&ids, &stream)?;
                run(true, &device_ids, false)?;
                let options = GgufMoeOptions {
                    top_k: TOP_K,
                    swiglu_limit: 7.0,
                    routed_scaling_factor: 1.75,
                    zero_out: false,
                };
                if let Some(workspace) = workspace.as_mut() {
                    gguf_moe_routed_forward_grouped(
                        &input,
                        &device_ids,
                        &device_weights,
                        &table,
                        &mut typed_scratch,
                        &mut typed,
                        options,
                        workspace,
                        &stream,
                    )?;
                } else {
                    gguf_moe_routed_forward(
                        &input,
                        &device_ids,
                        &device_weights,
                        &table,
                        &mut typed_scratch,
                        &mut typed,
                        options,
                        &stream,
                    )?;
                }
                let mut native_got = vec![0.0; m * HIDDEN];
                let mut typed_got = vec![0.0; m * HIDDEN];
                native.copy_to_host(&mut native_got, &stream)?;
                typed.copy_to_host(&mut typed_got, &stream)?;
                for (i, (native_value, typed_value)) in
                    native_got.into_iter().zip(typed_got).enumerate()
                {
                    if m < 16 {
                        assert_eq!(
                            native_value.to_bits(),
                            typed_value.to_bits(),
                            "M={m}, mapped={cold}, index={i}"
                        );
                    } else {
                        // Tensor Cores change the FP32 reduction order.
                        let tolerance = 1e-7 + native_value.abs() * 8e-6;
                        assert!(
                            (native_value - typed_value).abs() <= tolerance,
                            "M={m}, mapped={cold}, index={i}: {native_value} vs {typed_value}"
                        );
                    }
                }
                let mut native_got = vec![0; routes * INTER];
                let mut typed_got = vec![0; routes * INTER];
                native_scratch.copy_to_host(&mut native_got, &stream)?;
                typed_scratch.copy_to_host(&mut typed_got, &stream)?;
                assert_eq!(native_got, typed_got, "M={m}, mapped={cold}");
            }
        }
        Ok(())
    }

    #[test]
    fn gguf_q8_activation_kernels_match_scalar() -> Result<()> {
        const M: usize = 1024;
        const N: usize = 35;
        const K: usize = 512;
        let rig = RigCluster::init()?;
        rig.set_device(0)?;
        let stream = rig.create_stream()?;
        let mut input = gguf_test_input(M * K);
        input[..32].fill(0);
        let quantized: Vec<_> = input
            .as_chunks::<32>().0.iter()
            .flat_map(|block| {
                let peak = block
                    .iter()
                    .copied()
                    .map(gguf_test_float)
                    .map(f32::abs)
                    .fold(0.0, f32::max);
                let scale = peak / 127.0;
                block.iter().copied().map(move |q| {
                    if peak == 0.0 {
                        0.0
                    } else {
                        (gguf_test_float(q) * (127.0 / peak)).round_ties_even() * scale
                    }
                })
            })
            .collect();
        let input_dev = DeviceBuf::from_slice(&input, &stream)?;
        let scratch = DeviceBuf::<u16>::alloc(M * K)?;
        let mut output = DeviceBuf::<f32>::alloc(M * N)?;
        for format in GGUF_TEST_FORMATS
            .into_iter()
            .filter(|f| *f != DsGgufType::MXFP4)
        {
            let (packed, weights) = gguf_test_matrix(format, N, K, 5);
            let device_weights = DeviceBuf::from_slice(&packed, &stream)?;
            let mut slices = [std::ptr::null(); 8];
            slices[0] = device_weights.as_ptr();
            for (rows, tensor) in [(1, 0), (5, 0), (8, 0), (29, 1), (M, 1)] {
                let run = || {
                    // SAFETY: Test buffers cover the complete projection and its q8_1 blocks.
                    check_cuda(
                        unsafe {
                            ffi::ds_gguf_q8_matmul_f32(
                                format.abi_code(),
                                input_dev.as_ptr(),
                                ffi::DsGgufSlicePtrs { slices },
                                output.as_ptr().cast_mut(),
                                scratch.as_ptr().cast_mut(),
                                scratch.len(),
                                i32_of(rows),
                                i32_of(N),
                                i32_of(K),
                                1,
                                tensor,
                                stream.raw(),
                            )
                        },
                        "test q8_1 projection",
                    )
                };
                run()?;
                let mut actual = vec![0.0; rows * N];
                output.copy_prefix_to_host(&mut actual, &stream)?;
                let expected: Vec<_> = quantized[..rows * K]
                    .as_chunks::<K>().0.iter()
                    .flat_map(|x| {
                        weights
                            .as_chunks::<K>().0.iter()
                            .map(move |w| x.iter().zip(w).map(|(a, b)| a * b).sum::<f32>())
                    })
                    .collect();
                let peak = expected.iter().map(|v| v.abs()).fold(0.0, f32::max);
                let error = gguf_max_abs(&actual, &expected);
                assert!(
                    error <= peak * 1e-4 + 1e-6,
                    "{format:?} M={rows}: max error {error} (peak {peak})"
                );
                if rows == M {
                    let q8_us = measure_gguf_test(&stream, run)?;
                    let native_us = measure_gguf_test(&stream, || {
                        gguf_gemv_f32(
                            format,
                            &input_dev,
                            &device_weights,
                            &mut output,
                            M,
                            N,
                            K,
                            &stream,
                        )
                    })?;
                    eprintln!(
                        "{format:?} M={M} N={N} K={K} max error {error:.8}: INT8 {q8_us:.2} µs, native {native_us:.2} µs"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn gguf_native_formats_dequant_and_gemv_match_scalar() {
        const M: usize = 17;
        const N: usize = 5;
        const K: usize = 512;
        let rig = RigCluster::init().expect("initialize RTX 3090 rig");
        let stream = rig.create_stream().expect("create CUDA stream");
        let input = gguf_test_input(M * K);
        let input_dev = DeviceBuf::from_slice(&input, &stream).unwrap();
        let mut dequant = DeviceBuf::alloc(N * K).unwrap();
        let mut out_bf16 = DeviceBuf::alloc(M * N).unwrap();
        let mut out_f32 = DeviceBuf::alloc(M * N).unwrap();
        for format in GGUF_TEST_FORMATS {
            let (packed, weights) = gguf_test_matrix(format, N, K, 1);
            let packed_dev = DeviceBuf::from_slice(&packed, &stream).unwrap();
            gguf_dequant_to_bf16(format, &packed_dev, &mut dequant, N, K, &stream).unwrap();
            gguf_gemv_bf16(
                format,
                &input_dev,
                &packed_dev,
                &mut out_bf16,
                M,
                N,
                K,
                &stream,
            )
            .unwrap();
            gguf_gemv_f32(
                format,
                &input_dev,
                &packed_dev,
                &mut out_f32,
                M,
                N,
                K,
                &stream,
            )
            .unwrap();

            let mut got_dequant = vec![0; N * K];
            let mut got_bf16 = vec![0; M * N];
            let mut got_f32 = vec![0.0; M * N];
            dequant.copy_to_host(&mut got_dequant, &stream).unwrap();
            out_bf16.copy_to_host(&mut got_bf16, &stream).unwrap();
            out_f32.copy_to_host(&mut got_f32, &stream).unwrap();
            let expected_dequant: Vec<_> = weights.iter().copied().map(gguf_test_bf16).collect();
            let expected_f32: Vec<_> = input
                .as_chunks::<K>().0.iter()
                .flat_map(|token| {
                    weights
                        .as_chunks::<K>().0.iter()
                        .map(move |row| gguf_cpu_dot(token, row))
                })
                .collect();
            let expected_bf16: Vec<_> = expected_f32.iter().copied().map(gguf_test_bf16).collect();
            let err = gguf_max_abs(&got_f32, &expected_f32);
            println!(
                "{format:?}: max abs error dequant BF16={:.8}, GEMV BF16={:.8}, GEMV FP32={err:.8}",
                gguf_max_abs(
                    &got_dequant
                        .iter()
                        .copied()
                        .map(gguf_test_float)
                        .collect::<Vec<_>>(),
                    &expected_dequant
                        .iter()
                        .copied()
                        .map(gguf_test_float)
                        .collect::<Vec<_>>()
                ),
                gguf_max_abs(
                    &got_bf16
                        .iter()
                        .copied()
                        .map(gguf_test_float)
                        .collect::<Vec<_>>(),
                    &expected_bf16
                        .iter()
                        .copied()
                        .map(gguf_test_float)
                        .collect::<Vec<_>>()
                )
            );
            assert_eq!(got_dequant, expected_dequant, "{format:?} BF16 dequant");
            assert_eq!(got_bf16, expected_bf16, "{format:?} BF16 projection");
            assert!(err <= 2.0e-6, "{format:?} FP32 projection error {err}");
        }

        // Exponent bytes 0 and 1 represent the two subnormal FP32 scales.
        let mut packed = vec![0x11; 2 * 17];
        packed[0] = 0;
        packed[17] = 1;
        let packed_dev = DeviceBuf::from_slice(&packed, &stream).unwrap();
        let mut subnormals = DeviceBuf::<u16>::alloc(64).unwrap();
        gguf_dequant_to_bf16(
            DsGgufType::MXFP4,
            &packed_dev,
            &mut subnormals,
            2,
            32,
            &stream,
        )
        .unwrap();
        let mut decoded = [0; 64];
        subnormals.copy_to_host(&mut decoded, &stream).unwrap();
        assert_eq!(decoded[..32], [0x20; 32]);
        assert_eq!(decoded[32..], [0x40; 32]);
    }

    #[test]
    fn gguf_batched_gemv_keeps_fp32_dot_products_with_bf16_inputs() -> Result<()> {
        const N: usize = 8;
        const K: usize = 1280;
        let rig = RigCluster::init()?;
        rig.set_device(0)?;
        let stream = rig.create_stream()?;
        let input = gguf_test_input(6 * K);
        for format in GGUF_TEST_FORMATS {
            let (packed, weight_values) = gguf_test_matrix(format, N, K, 3);
            let weights = DeviceBuf::from_slice(&packed, &stream)?;
            for rows in [2, 4, 5, 6] {
                let device_input = DeviceBuf::from_slice(&input[..rows * K], &stream)?;
                let mut result = DeviceBuf::alloc(rows * N)?;
                gguf_gemv_f32(
                    format,
                    &device_input,
                    &weights,
                    &mut result,
                    rows,
                    N,
                    K,
                    &stream,
                )?;
                let mut actual = vec![0.0; rows * N];
                result.copy_to_host(&mut actual, &stream)?;
                let expected: Vec<_> = input[..rows * K]
                    .as_chunks::<K>().0.iter()
                    .flat_map(|x| {
                        weight_values
                            .as_chunks::<K>().0.iter()
                            .map(move |w| gguf_cpu_dot(x, w))
                    })
                    .collect();
                let err = gguf_max_abs(&actual, &expected);
                assert!(err <= 3e-6, "{format:?}, M={rows}, FP32 error {err}");
            }
        }
        Ok(())
    }

    #[test]
    fn gguf_embeddings_expand_hyperconnections() {
        const DIM: usize = 5120;
        const HC: usize = 4;
        let rig = RigCluster::init().expect("initialize RTX 3090 rig");
        let stream = rig.create_stream().expect("create CUDA stream");
        let ids = [2u32, 0, 2, u32::MAX, 1];
        let ids_dev = DeviceBuf::from_slice(&ids, &stream).unwrap();
        let mut output = DeviceBuf::alloc(ids.len() * HC * DIM).unwrap();
        for format in [DsGgufType::Q4_K, DsGgufType::Q8_0] {
            let (packed, weights) = gguf_test_matrix(format, 3, DIM, 3);
            let packed_dev = DeviceBuf::from_slice(&packed, &stream).unwrap();
            gguf_embed_expand_hc_bf16(format, &ids_dev, &packed_dev, &mut output, DIM, HC, &stream)
                .unwrap();
            let mut got = vec![0; output.len()];
            output.copy_to_host(&mut got, &stream).unwrap();
            let zero = vec![0.0; DIM];
            for (token, &id) in got.as_chunks::<{ HC * DIM }>().0.iter().zip(&ids) {
                let expected = if id < 3 {
                    &weights[usize::try_from(id).unwrap() * DIM..][..DIM]
                } else {
                    &zero[..]
                };
                for copy in token.as_chunks::<DIM>().0 {
                    assert!(
                        copy.iter()
                            .zip(expected)
                            .all(|(&bits, &weight)| bits == gguf_test_bf16(weight))
                    );
                }
            }
            println!("{format:?} embedding: max abs error vs BF16 oracle = 0");
        }
    }

    #[test]
    fn gguf_grouped_wo_a_keeps_groups_and_tokens_independent() {
        const GROUPS: usize = 8;
        const K: usize = 4096;
        const RANK: usize = 5;
        let rig = RigCluster::init().expect("initialize RTX 3090 rig");
        let stream = rig.create_stream().expect("create CUDA stream");
        for m in [1, 2, 3, 17] {
            let input = gguf_test_input(m * GROUPS * K);
            let input_dev = DeviceBuf::from_slice(&input, &stream).unwrap();
            let mut output = DeviceBuf::alloc(m * GROUPS * RANK).unwrap();
            for format in [DsGgufType::Q5_K, DsGgufType::Q8_0] {
                let matrices: Vec<_> = (0..GROUPS)
                    .map(|g| gguf_test_matrix(format, RANK, K, g))
                    .collect();
                let device_slices: Vec<_> = matrices
                    .iter()
                    .map(|(packed, _)| DeviceBuf::from_slice(packed, &stream).unwrap())
                    .collect();
                let slices: Vec<_> = device_slices.iter().collect();
                gguf_grouped_wo_a_bf16(
                    format,
                    &input_dev,
                    &slices,
                    &mut output,
                    m,
                    K,
                    RANK,
                    &stream,
                )
                .unwrap();
                let mut got = vec![0; output.len()];
                output.copy_to_host(&mut got, &stream).unwrap();
                for (job, (x, actual)) in input
                    .as_chunks::<K>().0.iter()
                    .zip(got.as_chunks::<RANK>().0.iter())
                    .enumerate()
                {
                    let weights = &matrices[job % GROUPS].1;
                    let expected: Vec<_> = weights
                        .as_chunks::<K>().0.iter()
                        .map(|row| gguf_test_bf16(gguf_cpu_dot(x, row)))
                        .collect();
                    assert_eq!(actual[..], expected, "{format:?} job {job}");
                }
                println!("{format:?} grouped wo_a: max abs error vs BF16 oracle = 0");
            }
        }
        // Also verify diag4 MMA SplitK=true (n <= 2048, k >= 1024) at m in {1, 2}.
        for format in [DsGgufType::Q4_K, DsGgufType::Q5_K] {
            const SK_N: usize = 64;
            const SK_K: usize = 2048;
            let (packed, weights) = gguf_test_matrix(format, SK_N, SK_K, 7);
            let packed_dev = DeviceBuf::from_slice(&packed, &stream).unwrap();
            for m in [1usize, 2] {
                let inp = gguf_test_input(m * SK_K);
                let inp_dev = DeviceBuf::from_slice(&inp, &stream).unwrap();
                let mut out_f32 = DeviceBuf::alloc(m * SK_N).unwrap();
                gguf_gemv_f32(format, &inp_dev, &packed_dev, &mut out_f32, m, SK_N, SK_K, &stream)
                    .unwrap();
                let mut got = vec![0.0f32; m * SK_N];
                out_f32.copy_to_host(&mut got, &stream).unwrap();
                let mut max_err = 0.0f32;
                for row in 0..m {
                    let x = &inp[row * SK_K..(row + 1) * SK_K];
                    for col in 0..SK_N {
                        let expected = gguf_cpu_dot(x, &weights[col * SK_K..(col + 1) * SK_K]);
                        max_err = max_err.max((got[row * SK_N + col] - expected).abs());
                    }
                }
                println!("{format:?} diag4 SplitK m={m} N={SK_N} K={SK_K}: max_err={max_err:.3e}");
                assert!(max_err < 1e-3, "{format:?} SplitK m={m} max_err={max_err}");
            }
        }
    }

    #[test]
    fn gguf_moe_mixed_dtypes_and_mapped_experts_are_deterministic() {
        const M: usize = 3;
        const TOP_K: usize = 3;
        const HIDDEN: usize = 512;
        const INTER: usize = 256;
        const LIMIT: f32 = 0.25;
        const ROUTING_SCALE: f32 = 1.25;
        let rig = RigCluster::init().expect("initialize RTX 3090 rig");
        let stream = rig.create_stream().expect("create CUDA stream");
        let formats = [
            [DsGgufType::IQ1_S, DsGgufType::IQ2_XXS, DsGgufType::IQ1_M],
            [DsGgufType::IQ3_XXS, DsGgufType::MXFP4, DsGgufType::IQ3_S],
        ];
        let specs = [(INTER, HIDDEN), (HIDDEN, INTER), (INTER, HIDDEN)];
        let matrices = formats.map(|formats| {
            std::array::from_fn::<_, 3, _>(|role| {
                let (n, k) = specs[role];
                gguf_test_matrix(formats[role], n, k, role + 1)
            })
        });
        let vram = matrices[0]
            .each_ref()
            .map(|(packed, _)| DeviceBuf::from_slice(packed, &stream).unwrap());
        let mapped = matrices[1]
            .each_ref()
            .map(|(packed, _)| PinnedHostBuf::from_slice(packed).unwrap());
        let weights = [
            std::array::from_fn::<_, 3, _>(|role| {
                GgufExpertWeight::Device(formats[0][role], &vram[role])
            }),
            std::array::from_fn::<_, 3, _>(|role| {
                GgufExpertWeight::Mapped(formats[1][role], &mapped[role])
            }),
        ];
        let experts = weights.map(|[w1, w2, w3]| GgufExpert { w1, w2, w3 });
        let table = GgufExpertTable::new(&experts, HIDDEN, INTER, &stream).unwrap();
        let input: Vec<_> = gguf_test_input(M * HIDDEN)
            .into_iter()
            .map(|x| gguf_test_bf16(gguf_test_float(x) * 12.0))
            .collect();
        let ids = [0, 1, 0, 1, 0, -1, 0, 9, 1];
        let routing = [0.5, 0.25, 0.125, 0.25, 0.75, 1.0, 0.25, 1.0, 0.5];
        let x_dev = DeviceBuf::from_slice(&input, &stream).unwrap();
        let ids_dev = DeviceBuf::from_slice(&ids, &stream).unwrap();
        let routing_dev = DeviceBuf::from_slice(&routing, &stream).unwrap();
        let mut scratch = DeviceBuf::alloc(M * TOP_K * INTER).unwrap();
        let mut output = DeviceBuf::alloc(M * HIDDEN).unwrap();

        let mut checked_gate_lower_bound = false;
        let mut expected_inter = vec![0; scratch.len()];
        let mut cpu_parts = vec![0.0; M * TOP_K * HIDDEN];
        for (route, &id) in ids.iter().enumerate() {
            let Some(matrix) = usize::try_from(id).ok().and_then(|id| matrices.get(id)) else {
                continue;
            };
            let x = &input[route / TOP_K * HIDDEN..][..HIDDEN];
            let act = &mut expected_inter[route * INTER..][..INTER];
            for (row, scratch) in act.iter_mut().enumerate() {
                let gate = gguf_cpu_dot(x, &matrix[0].1[row * HIDDEN..][..HIDDEN]);
                let up = gguf_cpu_dot(x, &matrix[2].1[row * HIDDEN..][..HIDDEN]);
                checked_gate_lower_bound |= gate < -LIMIT && up.abs() > 0.01;
                let g = gate.min(LIMIT);
                *scratch = gguf_test_bf16((g / (1.0 + (-g).exp())) * up.clamp(-LIMIT, LIMIT));
            }
            for (row, w2) in matrix[1].1.as_chunks::<INTER>().0.iter().enumerate() {
                cpu_parts[route * HIDDEN + row] = gguf_cpu_dot(act, w2);
            }
        }
        assert!(
            checked_gate_lower_bound,
            "fixture must distinguish an upper-only gate clamp"
        );

        let mut prev = vec![0.0; output.len()];
        for rep in 0..4 {
            let zero_out = rep != 3;
            gguf_moe_routed_forward(
                &x_dev,
                &ids_dev,
                &routing_dev,
                &table,
                &mut scratch,
                &mut output,
                GgufMoeOptions {
                    top_k: TOP_K,
                    swiglu_limit: LIMIT,
                    routed_scaling_factor: ROUTING_SCALE,
                    zero_out,
                },
                &stream,
            )
            .unwrap();
            let mut got_inter = vec![0; scratch.len()];
            let mut got = vec![0.0; output.len()];
            scratch.copy_to_host(&mut got_inter, &stream).unwrap();
            output.copy_to_host(&mut got, &stream).unwrap();
            assert_eq!(got_inter, expected_inter, "mixed MoE intermediate");
            if (1..3).contains(&rep) {
                assert_eq!(
                    got.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    prev.iter().map(|x: &f32| x.to_bits()).collect::<Vec<_>>(),
                    "MoE output changed across launches"
                );
            }
            let mut expected = if zero_out {
                vec![0.0; got.len()]
            } else {
                prev.clone()
            };
            for (i, sum) in expected.iter_mut().enumerate() {
                for slot in 0..TOP_K {
                    let route = i / HIDDEN * TOP_K + slot;
                    *sum = (routing[route] * ROUTING_SCALE)
                        .mul_add(cpu_parts[route * HIDDEN + i % HIDDEN], *sum);
                }
            }
            let err = gguf_max_abs(&got, &expected);
            println!(
                "mixed GPU/mapped MoE zero_out={zero_out}: max abs error scratch=0, FP32={err:.9e}"
            );
            assert!(err <= 1.0e-6, "mixed MoE FP32 error {err}");
            prev = got;
        }
    }

    #[test]
    fn gguf_gemv_reads_native_blocks_for_each_decode_batch() {
        const K: usize = 256;
        const N: usize = 2;
        type Kernel = fn(
            &DeviceBuf<u16>,
            &DeviceBuf<u8>,
            &mut DeviceBuf<u16>,
            usize,
            usize,
            usize,
            &CudaStream,
        ) -> Result<()>;
        let rig = RigCluster::init().expect("initialize RTX 3090 rig");
        let stream = rig.create_stream().expect("create CUDA stream");
        let columns = [0, 1, 7, 31, 32, 85, 160, 255];

        // Each input row isolates one weight. The second output row uses double
        // the scale to expose errors in the packed row stride or output layout.
        let unit = bf16::from_f32(1.0).to_bits();
        let mut input_values = vec![0; columns.len() * K];
        for (token, col) in columns.into_iter().enumerate() {
            input_values[token * K + col] = unit;
        }
        let check = |kernel: Kernel, packed: Vec<u8>, expected: [f32; 8]| {
            let weights = DeviceBuf::from_slice(&packed, &stream).expect("copy packed weights");
            for m in 1..=columns.len() {
                let input =
                    DeviceBuf::from_slice(&input_values[..m * K], &stream).expect("copy input");
                let mut output = DeviceBuf::alloc(m * N).expect("allocate output");
                kernel(&input, &weights, &mut output, m, N, K, &stream).expect("launch GGUF GEMV");
                let mut actual = vec![0; m * N];
                output
                    .copy_to_host(&mut actual, &stream)
                    .expect("copy GEMV output");
                let expected: Vec<_> = expected[..m]
                    .iter()
                    .flat_map(|&value| {
                        [
                            bf16::from_f32(value).to_bits(),
                            bf16::from_f32(value * 2.0).to_bits(),
                        ]
                    })
                    .collect();
                assert_eq!(actual, expected, "GGUF GEMV result differs for M={m}");
            }
        };
        let set_scale = |block: &mut [u8], offset: usize, bits: u16| {
            block[offset..offset + 2].copy_from_slice(&bits.to_le_bytes());
        };

        let mut q8 = [0; 34];
        set_scale(&mut q8, 0, 0x3c00);
        q8[2] = 253; // signed -3
        q8[3] = 5;
        q8[33] = 7;
        let mut rows = q8.repeat(8);
        set_scale(&mut q8, 0, 0x4000);
        rows.extend(q8.repeat(8));
        check(
            gguf_q8_0_gemv_bf16,
            rows,
            [-3., 5., 0., 7., -3., 0., -3., 7.],
        );

        let mut q6 = vec![0x11; 210];
        q6[31] = 0x19;
        q6[128..192].fill(0xaa);
        q6[192..208].fill(1);
        q6[207] = 254; // signed -2
        set_scale(&mut q6, 208, 0x3c00);
        let mut rows = q6.clone();
        set_scale(&mut q6, 208, 0x4000);
        rows.extend(q6);
        check(gguf_q6_k_gemv_bf16, rows, [1., 1., 1., 9., 1., 1., 1., -2.]);

        let cases: [(Kernel, usize, [f32; 8]); 2] = [
            (
                gguf_q4_k_gemv_bf16,
                0,
                [17., 17., 17., 17., 34., 17., 2., 2.],
            ),
            (
                gguf_q5_k_gemv_bf16,
                32,
                [17., 17., 17., 17., 306., 17., 2., 18.],
            ),
        ];
        for (kernel, high_bytes, expected) in cases {
            let mut block = vec![0x32; 144 + high_bytes];
            set_scale(&mut block, 0, 0x3c00);
            set_scale(&mut block, 2, 0x3c00);
            block[4..16].fill(0x11);
            block[16..16 + high_bytes].fill(0x82);
            let mut rows = block.clone();
            set_scale(&mut block, 0, 0x4000);
            set_scale(&mut block, 2, 0x4000);
            rows.extend(block);
            check(kernel, rows, expected);
        }

        let mut iq2 = vec![0; 66];
        set_scale(&mut iq2, 0, 0x3c00);
        iq2[6] = 1; // sign code 1 sets bits 0 and 7
        iq2[10] = 1; // the next chunk's first grid entry starts at 43
        iq2[65] = 0xf0;
        let mut rows = iq2.clone();
        set_scale(&mut iq2, 0, 0x4000);
        rows.extend(iq2);
        check(
            gguf_iq2_xxs_gemv_bf16,
            rows,
            [-1., 1., -1., 1., 5.375, 1., 1., 31.],
        );

        let mut iq1 = vec![0; 50];
        set_scale(&mut iq1, 0, 0x3c00);
        iq1[2] = 1; // grid entry 1 starts at +1
        set_scale(&mut iq1, 48, 0x9000); // last chunk: scale 3, negative delta
        let mut rows = iq1.clone();
        set_scale(&mut iq1, 0, 0x4000);
        rows.extend(iq1);
        check(
            gguf_iq1_s_gemv_bf16,
            rows,
            [
                1.125, -0.875, -0.875, -0.875, -0.875, -0.875, -0.875, -3.375,
            ],
        );
    }

    #[test]
    fn ampere_rmsnorm_rope_sinkhorn_and_mxfp4_hbm_vs_uva() {
        let dev = RigCluster::init().expect("initialize RTX 3090 rig");
        let stream = dev.create_stream().expect("stream");

        // 1. PinnedArena (NVLink-C2C UVA Allocator) + RMSNorm verification
        let mut pinned = PinnedArena::new(4 * 1024 * 1024).expect("pinned arena");
        let dim = 5120usize;
        let x_host: Vec<u16> = (0..dim)
            .map(|i| bf16::from_f32((size_f32(i % 17) - 8.0) * 0.25).to_bits())
            .collect();
        let w_host: Vec<u16> = vec![bf16::from_f32(1.0).to_bits(); dim];
        let x_dev = DeviceBuf::from_slice(&x_host, &stream).unwrap();
        let w_dev = DeviceBuf::from_slice(&w_host, &stream).unwrap();
        let mut y_dev = DeviceBuf::<u16>::alloc(dim).unwrap();
        check_cuda(
            // SAFETY: `x_dev`, `w_dev` and `y_dev` each hold `dim` BF16 values for this one-row
            // call.
            unsafe {
                ffi::ds_rmsnorm_bf16(
                    x_dev.as_ptr(),
                    w_dev.as_ptr(),
                    y_dev.as_mut_ptr(),
                    1,
                    i32_of(dim),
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
            / size_f32(dim);
        let inv_rms = (mean_sq + 1e-20).sqrt().recip();
        for i in 0..16 {
            let expected = bf16::from_bits(x_host[i]).to_f32() * inv_rms;
            let got = bf16::from_bits(y_out[i]).to_f32();
            assert!(
                (expected - got).abs() < 2e-2,
                "rmsnorm mismatch at {i}: {expected} vs {got}"
            );
        }

        // 2. Hyper-Connections Sinkhorn-20 doubly-stochastic verification
        let hc_mult = 4usize;
        let mix_hc = 24usize;
        let hc_dim = hc_mult * dim;
        let x_hc_dev =
            DeviceBuf::from_slice(&vec![bf16::from_f32(0.5).to_bits(); hc_dim], &stream).unwrap();
        let fn_dev = DeviceBuf::from_slice(&vec![0.01f32; mix_hc * hc_dim], &stream).unwrap();
        let sc_dev = DeviceBuf::from_slice(&[1.0f32, 1.0, 1.0], &stream).unwrap();
        let base_dev = DeviceBuf::from_slice(&vec![0.1f32; mix_hc], &stream).unwrap();
        let mut pre_dev = DeviceBuf::<f32>::alloc(hc_mult).unwrap();
        let mut post_dev = DeviceBuf::<f32>::alloc(hc_mult).unwrap();
        let mut comb_dev = DeviceBuf::<f32>::alloc(hc_mult * hc_mult).unwrap();
        check_cuda(
            // SAFETY: `x_hc_dev` holds one `hc_mult * dim` row, `fn_dev` `mix_hc * hc_dim` weights,
            // `sc_dev` three scales and `base_dev` `mix_hc` biases; the outputs hold `hc_mult`,
            // `hc_mult` and `hc_mult * hc_mult` values.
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
                    i32_of(dim),
                    i32_of(hc_mult),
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

        // 3. MXFP4 GEMV verification from BOTH VRAM and mapped-host UVA PinnedArena!
        let n = 64usize;
        let k = 256usize;
        // Pack all FP4 nibbles as 0x22 -> each nibble is 0b0010 = 1.0
        let a_uva = pinned
            .alloc_slice_copy(&vec![bf16::from_f32(1.0).to_bits(); k])
            .unwrap();
        let b_host = vec![0x22u8; n * (k / 2)];
        // UE8M0 byte 127 => 2^(127-127) = 1.0
        let s_host = vec![127u8; n * (k / 32)];
        let b_uva = PinnedHostBuf::from_slice(&b_host).unwrap();
        let s_uva = PinnedHostBuf::from_slice(&s_host).unwrap();
        let mut c_dev = DeviceBuf::<u16>::alloc(n).unwrap();
        check_cuda(
            // SAFETY: `a_uva` holds `k` BF16 values, `b_uva` `n * k / 2` packed bytes and `s_uva`
            // `n * k / 32` scales, all in GPU-mapped host memory; `c_dev` holds `n` outputs.
            unsafe {
                ffi::ds_mxfp4_gemm_bf16(
                    a_uva.as_ptr(), // mapped-host UVA activation!
                    b_uva.as_ptr(), // mapped-host UVA MXFP4 weight!
                    s_uva.as_ptr(), // mapped-host UVA UE8M0 scale!
                    c_dev.as_mut_ptr(),
                    1,
                    i32_of(n),
                    i32_of(k),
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
            assert!((bf16::from_bits(v).to_f32() - size_f32(k)).abs() < 1e-1);
        }
        pinned.reset();

        // 4. Sparse MLA Attention verification (H=64, D=512, attn_sink)
        let heads = 64usize;
        let hd = 512usize;
        let q_dev =
            DeviceBuf::from_slice(&vec![bf16::from_f32(0.0).to_bits(); heads * hd], &stream)
                .unwrap();
        let kv_dev =
            DeviceBuf::from_slice(&vec![bf16::from_f32(2.0).to_bits(); 4 * hd], &stream).unwrap();
        let sink_dev = DeviceBuf::from_slice(&vec![-100.0f32; heads], &stream).unwrap();
        let idxs_dev = DeviceBuf::from_slice(&[0i32, 1, 2, -1], &stream).unwrap();
        let mut o_dev = DeviceBuf::<u16>::alloc(heads * hd).unwrap();
        check_cuda(
            // SAFETY: `q_dev` and `o_dev` hold `heads * hd` values, `kv_dev` four rows of `hd`,
            // `sink_dev` `heads` sinks and `idxs_dev` four indices that are below four or -1.
            unsafe {
                ffi::ds_sparse_mla_attn_bf16(
                    q_dev.as_ptr(),
                    kv_dev.as_ptr(),
                    sink_dev.as_ptr(),
                    idxs_dev.as_ptr(),
                    o_dev.as_mut_ptr(),
                    1,
                    i32_of(heads),
                    i32_of(hd),
                    4,
                    size_f32(hd).sqrt().recip(),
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

        // 4b. Full-shape (H=64, D=512, topk=640) Tensor Core Split-KV FlashMLA parity vs FP32 CPU ref
        {
            let (h64, d512, topk640, kv_len) = (64usize, 512usize, 640usize, 700usize);
            let scale = size_f32(d512).sqrt().recip();
            let q_tc: Vec<u16> = (0..h64 * d512)
                .map(|i| bf16::from_f32((size_f32((i * 17 + 3) % 29) - 14.0) * 0.05).to_bits())
                .collect();
            let kv_tc: Vec<u16> = (0..kv_len * d512)
                .map(|i| bf16::from_f32((size_f32((i * 31 + 7) % 23) - 11.0) * 0.06).to_bits())
                .collect();
            let sink_tc: Vec<f32> = (0..h64).map(|h| -1.5 + size_f32(h) * 0.05).collect();
            let idxs_tc: Vec<i32> = (0..topk640)
                .map(|t| {
                    if t % 19 == 17 {
                        -1
                    } else {
                        i32_of((t * 7 + 5) % kv_len)
                    }
                })
                .collect();
            let q_tc_dev = DeviceBuf::from_slice(&q_tc, &stream).unwrap();
            let kv_tc_dev = DeviceBuf::from_slice(&kv_tc, &stream).unwrap();
            let sink_tc_dev = DeviceBuf::from_slice(&sink_tc, &stream).unwrap();
            let idxs_tc_dev = DeviceBuf::from_slice(&idxs_tc, &stream).unwrap();
            let mut o_tc_dev = DeviceBuf::<u16>::alloc(h64 * d512).unwrap();
            check_cuda(
                // SAFETY: `q_tc_dev` and `o_tc_dev` hold `h64 * d512` values, `kv_tc_dev` `kv_len`
                // rows of `d512`, `sink_tc_dev` `h64` sinks and `idxs_tc_dev` `topk640` indices
                // below `kv_len` or -1.
                unsafe {
                    ffi::ds_sparse_mla_attn_bf16(
                        q_tc_dev.as_ptr(),
                        kv_tc_dev.as_ptr(),
                        sink_tc_dev.as_ptr(),
                        idxs_tc_dev.as_ptr(),
                        o_tc_dev.as_mut_ptr(),
                        1,
                        i32_of(h64),
                        i32_of(d512),
                        i32_of(topk640),
                        scale,
                        stream.raw(),
                    )
                },
                "sparse_mla_attn_tc_640",
            )
            .unwrap();
            let mut o_tc_out = vec![0u16; h64 * d512];
            o_tc_dev.copy_to_host(&mut o_tc_out, &stream).unwrap();
            stream.sync().unwrap();

            for &h in &[0usize, 15, 16, 31, 47, 63] {
                let mut scores = Vec::with_capacity(topk640);
                let mut max_s = -1e30f32;
                for &idx in &idxs_tc {
                    if idx < 0 {
                        scores.push(-1e30f32);
                        continue;
                    }
                    let mut dot = 0.0f32;
                    let q_off = h * d512;
                    let k_off = usize::try_from(idx).unwrap() * d512;
                    for d in 0..d512 {
                        dot += bf16::from_bits(q_tc[q_off + d]).to_f32()
                            * bf16::from_bits(kv_tc[k_off + d]).to_f32();
                    }
                    let sc = dot * scale;
                    max_s = max_s.max(sc);
                    scores.push(sc);
                }
                let mut denom = (sink_tc[h] - max_s).exp();
                let mut probs = vec![0.0f32; topk640];
                for (t, &sc) in scores.iter().enumerate() {
                    if idxs_tc[t] >= 0 {
                        let p = (sc - max_s).exp();
                        probs[t] = p;
                        denom += p;
                    }
                }
                let mut max_err = 0.0f32;
                for d in 0..d512 {
                    let mut ref_v = 0.0f32;
                    for (t, &idx) in idxs_tc.iter().enumerate() {
                        if idx >= 0 {
                            ref_v += probs[t]
                                * bf16::from_bits(kv_tc[usize::try_from(idx).unwrap() * d512 + d]).to_f32();
                        }
                    }
                    ref_v /= denom;
                    let got = bf16::from_bits(o_tc_out[h * d512 + d]).to_f32();
                    max_err = max_err.max((got - ref_v).abs());
                }
                assert!(
                    max_err < 2e-2,
                    "Tensor Core Split-KV FlashMLA head={h} max_err={max_err} exceeded tolerance"
                );
            }
        }

        // 5. Batched (M=8) FP8 + MXFP4 + Fused Routed MoE numerical accuracy vs FP32 CPU ref
        let (m8, n_inter, k_dim) = (8usize, 64usize, 128usize);
        let a_m8: Vec<u16> = (0..m8 * k_dim)
            .map(|i| bf16::from_f32((size_f32(i % 13) - 6.0) * 0.1).to_bits())
            .collect();
        let a_m8_dev = DeviceBuf::from_slice(&a_m8, &stream).unwrap();
        // FP8 weights: 0x38 = 1.0 in E4M3FN, scale 127 = 2^0 = 1.0
        let b_fp8_dev = DeviceBuf::from_slice(&vec![0x38u8; n_inter * k_dim], &stream).unwrap();
        let s_fp8_dev =
            DeviceBuf::from_slice(&vec![127u8; (n_inter / 32) * (k_dim / 32)], &stream).unwrap();
        let mut c_fp8_dev = DeviceBuf::<u16>::alloc(m8 * n_inter).unwrap();
        check_cuda(
            // SAFETY: `a_m8_dev` holds `m8 * k_dim` BF16 values, `b_fp8_dev` `n_inter * k_dim` FP8
            // bytes, `s_fp8_dev` one scale per 32x32 block and `c_fp8_dev` `m8 * n_inter` outputs.
            unsafe {
                ffi::ds_fp8_block32_gemm_bf16(
                    a_m8_dev.as_ptr(),
                    b_fp8_dev.as_ptr(),
                    s_fp8_dev.as_ptr(),
                    c_fp8_dev.as_mut_ptr(),
                    i32_of(m8),
                    i32_of(n_inter),
                    i32_of(k_dim),
                    stream.raw(),
                )
            },
            "fp8_m8_check",
        )
        .unwrap();
        let mut c_fp8_out = vec![0u16; m8 * n_inter];
        c_fp8_dev.copy_to_host(&mut c_fp8_out, &stream).unwrap();
        stream.sync().unwrap();
        for mi in 0..m8 {
            let ref_sum: f32 = (0..k_dim)
                .map(|ki| bf16::from_bits(a_m8[mi * k_dim + ki]).to_f32())
                .sum();
            let got = bf16::from_bits(c_fp8_out[mi * n_inter]).to_f32();
            assert!(
                (ref_sum - got).abs() < 0.25,
                "fp8 M=8 mismatch at m={mi}: ref={ref_sum} got={got}"
            );
        }

        // MXFP4 M=8: 0x22 => (1.0, 1.0), scale 127 => 1.0
        let b_fp4_dev =
            DeviceBuf::from_slice(&vec![0x22u8; n_inter * (k_dim / 2)], &stream).unwrap();
        let s_fp4_dev =
            DeviceBuf::from_slice(&vec![127u8; n_inter * (k_dim / 32)], &stream).unwrap();
        let mut c_fp4_dev = DeviceBuf::<u16>::alloc(m8 * n_inter).unwrap();
        check_cuda(
            // SAFETY: `a_m8_dev` holds `m8 * k_dim` BF16 values, `b_fp4_dev` `n_inter * k_dim / 2`
            // packed bytes, `s_fp4_dev` one scale per 32 weights and `c_fp4_dev` `m8 * n_inter`
            // outputs.
            unsafe {
                ffi::ds_mxfp4_gemm_bf16(
                    a_m8_dev.as_ptr(),
                    b_fp4_dev.as_ptr(),
                    s_fp4_dev.as_ptr(),
                    c_fp4_dev.as_mut_ptr(),
                    i32_of(m8),
                    i32_of(n_inter),
                    i32_of(k_dim),
                    stream.raw(),
                )
            },
            "mxfp4_m8_check",
        )
        .unwrap();
        let mut c_fp4_out = vec![0u16; m8 * n_inter];
        c_fp4_dev.copy_to_host(&mut c_fp4_out, &stream).unwrap();
        stream.sync().unwrap();
        for mi in 0..m8 {
            let ref_sum: f32 = (0..k_dim)
                .map(|ki| bf16::from_bits(a_m8[mi * k_dim + ki]).to_f32())
                .sum();
            let got = bf16::from_bits(c_fp4_out[mi * n_inter]).to_f32();
            assert!(
                (ref_sum - got).abs() < 0.25,
                "mxfp4 M=8 mismatch at m={mi}: ref={ref_sum} got={got}"
            );
        }

        // BF16 Tensor Core GEMM has the same row-major output as the reference sum.
        let all_ones = DeviceBuf::from_slice(
            &vec![bf16::from_f32(1.0).to_bits(); n_inter * k_dim],
            &stream,
        )
        .unwrap();
        let mut c_lt_bf16 = DeviceBuf::<u16>::alloc(m8 * n_inter).unwrap();
        let mut c_lt_f32 = DeviceBuf::<f32>::alloc(m8 * n_inter).unwrap();
        check_cuda(
            // SAFETY: `a_m8_dev` holds `m8 * k_dim` and `all_ones` `n_inter * k_dim` BF16 values;
            // `c_lt_bf16` holds `m8 * n_inter` outputs.
            unsafe {
                ffi::ds_cublaslt_bf16_gemm_bf16(
                    a_m8_dev.as_ptr(),
                    all_ones.as_ptr(),
                    c_lt_bf16.as_mut_ptr(),
                    i32_of(m8),
                    i32_of(n_inter),
                    i32_of(k_dim),
                    stream.raw(),
                )
            },
            "cublaslt_bf16_gemm_bf16",
        )
        .unwrap();
        check_cuda(
            // SAFETY: `a_m8_dev` holds `m8 * k_dim` and `all_ones` `n_inter * k_dim` BF16 values;
            // `c_lt_f32` holds `m8 * n_inter` outputs.
            unsafe {
                ffi::ds_cublaslt_bf16_gemm_f32(
                    a_m8_dev.as_ptr(),
                    all_ones.as_ptr(),
                    c_lt_f32.as_mut_ptr(),
                    i32_of(m8),
                    i32_of(n_inter),
                    i32_of(k_dim),
                    stream.raw(),
                )
            },
            "cublaslt_bf16_gemm_f32",
        )
        .unwrap();
        let mut bf16_out = vec![0; m8 * n_inter];
        let mut f32_out = vec![0.0; m8 * n_inter];
        c_lt_bf16.copy_to_host(&mut bf16_out, &stream).unwrap();
        c_lt_f32.copy_to_host(&mut f32_out, &stream).unwrap();
        for (row, values) in a_m8.chunks_exact(k_dim).enumerate() {
            let expected: f32 = values.iter().map(|&x| bf16::from_bits(x).to_f32()).sum();
            assert_eq!(bf16_out[row * n_inter], bf16::from_f32(expected).to_bits());
            assert!((f32_out[row * n_inter] - expected).abs() < 1e-4);
        }
    }

    #[test]
    fn ampere_deterministic_moe_m1_and_indexer_topk_above_512() {
        let _dev = RigCluster::init().expect("initialize RTX 3090 rig");
        let stream = CudaStream::new().unwrap();

        // 1. M=1 routed MoE W2 deterministic accumulation (6 experts, caller-owned partial buffer).
        // Construct 6 experts whose per-row FP32 W2 contributions exhibit catastrophic cancellation
        // across sum orders: large +ve, tiny +ve, large -ve, tiny +ve, etc.
        let hidden = 5120usize;
        let inter = 2304usize;
        let topk = 6usize;
        let a_host = vec![bf16::from_f32(1.0).to_bits(); hidden];
        let a_dev = DeviceBuf::from_slice(&a_host, &stream).unwrap();

        // FP4 E2M1 nibble 0x2 = +1.0, 0xA = -1.0; UE8M0 scale = 127 + exp.
        // Choose w1/w3 = +1.0 with UE8M0=115 (2^-12) so gate = up = 5120 * 2^-12 = 1.25 (below swiglu_limit=10).
        // Choose w2 nibbles & scales across the 6 experts to produce order-sensitive FP32 sums:
        let w2_specs: [(u8, u8, f32); 6] = [
            (0x22, 135, 1.0),  // +large
            (0x22, 113, 1.0),  // +tiny (lost when added to +large before -large cancels it!)
            (0xAA, 135, 1.0),  // -large
            (0x22, 113, 1.0),  // +tiny (preserved after cancellation!)
            (0x22, 115, 0.75), // +small
            (0x22, 113, 1.0),  // +tiny
        ];
        let mut w1_bufs = Vec::with_capacity(topk);
        let mut w1_scale_bufs = Vec::with_capacity(topk);
        let mut w2_bufs = Vec::with_capacity(topk);
        let mut w2_scale_bufs = Vec::with_capacity(topk);
        let mut w3_bufs = Vec::with_capacity(topk);
        let mut w3_scale_bufs = Vec::with_capacity(topk);
        let mut ptrs_host = Vec::with_capacity(topk);
        let mut wts_host = Vec::with_capacity(topk);
        for &(w2_byte, w2_sc, rw) in &w2_specs {
            let w1_h = vec![0x22u8; inter * (hidden / 2)];
            let w1_scale_h = vec![115u8; inter * (hidden / 32)];
            let w2_h = vec![w2_byte; hidden * (inter / 2)];
            let w2_scale_h = vec![w2_sc; hidden * (inter / 32)];
            let w3_h = vec![0x22u8; inter * (hidden / 2)];
            let w3_scale_h = vec![115u8; inter * (hidden / 32)];
            let w1 = DeviceBuf::from_slice(&w1_h, &stream).unwrap();
            let w1_scale = DeviceBuf::from_slice(&w1_scale_h, &stream).unwrap();
            let w2 = DeviceBuf::from_slice(&w2_h, &stream).unwrap();
            let w2_scale = DeviceBuf::from_slice(&w2_scale_h, &stream).unwrap();
            let w3 = DeviceBuf::from_slice(&w3_h, &stream).unwrap();
            let w3_scale = DeviceBuf::from_slice(&w3_scale_h, &stream).unwrap();
            stream.sync().unwrap();
            ptrs_host.push(ffi::DsMxfp4ExpertPtrs {
                w1: w1.as_ptr(),
                w1_scale: w1_scale.as_ptr(),
                w2: w2.as_ptr(),
                w2_scale: w2_scale.as_ptr(),
                w3: w3.as_ptr(),
                w3_scale: w3_scale.as_ptr(),
                is_hbm: 1,
            });
            wts_host.push(rw);
            w1_bufs.push(w1);
            w1_scale_bufs.push(w1_scale);
            w2_bufs.push(w2);
            w2_scale_bufs.push(w2_scale);
            w3_bufs.push(w3);
            w3_scale_bufs.push(w3_scale);
        }
        let ptrs_dev = DeviceBuf::from_slice(&ptrs_host, &stream).unwrap();
        let idx_dev = DeviceBuf::from_slice(&[0i32, 1, 2, 3, 4, 5], &stream).unwrap();
        let wts_dev = DeviceBuf::from_slice(&wts_host, &stream).unwrap();
        let mut act_dev = DeviceBuf::<u16>::alloc(topk * inter).unwrap();
        let mut out_f32_dev = DeviceBuf::<f32>::alloc(hidden).unwrap();
        let mut partial_dev = DeviceBuf::<f32>::alloc(topk * hidden).unwrap();
        let mut group_ws_dev = DeviceBuf::<i32>::alloc(4096).unwrap();

        // Null partial buffer must fail cleanly with cudaErrorInvalidValue for M=1.
        // SAFETY: The buffers above are sized for one token routed to `topk` experts. The null
        // partial buffer is the invalid argument under test, which the launcher must reject
        // (asserted below).
        let null_rc = unsafe {
            ffi::ds_moe_grouped_mxfp4_forward(
                a_dev.as_ptr(),
                ptrs_dev.as_ptr(),
                idx_dev.as_ptr(),
                wts_dev.as_ptr(),
                act_dev.as_mut_ptr(),
                out_f32_dev.as_mut_ptr(),
                std::ptr::null_mut(),
                group_ws_dev.as_mut_ptr(),
                std::ptr::null_mut(),
                1,
                i32_of(topk),
                i32_of(topk),
                i32_of(hidden),
                i32_of(inter),
                10.0,
                stream.raw(),
            )
        };
        assert_ne!(
            null_rc, 0,
            "M=1 with null moe_w2_partial_f32 must return error"
        );

        let mut first_out = vec![0.0f32; hidden];
        let mut cur_out = vec![0.0f32; hidden];
        let mut partial_host = vec![0.0f32; topk * hidden];
        for rep in 0..8 {
            out_f32_dev.zero_async(&stream).unwrap();
            check_cuda(
                // SAFETY: The buffers above are sized for one token routed to `topk` experts with
                // `hidden` and `inter` widths, and `group_ws_dev` is the 4096-entry grouping workspace.
                unsafe {
                    ffi::ds_moe_grouped_mxfp4_forward(
                        a_dev.as_ptr(),
                        ptrs_dev.as_ptr(),
                        idx_dev.as_ptr(),
                        wts_dev.as_ptr(),
                        act_dev.as_mut_ptr(),
                        out_f32_dev.as_mut_ptr(),
                        partial_dev.as_mut_ptr(),
                        group_ws_dev.as_mut_ptr(),
                        std::ptr::null_mut(),
                        1,
                        i32_of(topk),
                        i32_of(topk),
                        i32_of(hidden),
                        i32_of(inter),
                        10.0,
                        stream.raw(),
                    )
                },
                "moe_m1_det",
            )
            .unwrap();
            out_f32_dev.copy_to_host(&mut cur_out, &stream).unwrap();
            if rep == 0 {
                partial_dev
                    .copy_to_host(&mut partial_host, &stream)
                    .unwrap();
            }
            stream.sync().unwrap();
            if rep == 0 {
                first_out.copy_from_slice(&cur_out);
                // Verify the 6 partial contributions actually distinguish sum orders in FP32,
                // and that GPU output matches the exact fixed 0..topk sum bit-for-bit!
                let contribs: Vec<f32> = (0..topk).map(|s| partial_host[s * hidden]).collect();
                let fwd_sum: f32 = contribs.iter().copied().fold(0.0f32, |acc, v| acc + v);
                let alt_sum: f32 = contribs[0]
                    + contribs[2]
                    + contribs[1]
                    + contribs[3]
                    + contribs[4]
                    + contribs[5];
                assert_ne!(
                    fwd_sum.to_bits(),
                    alt_sum.to_bits(),
                    "test fixture must distinguish FP32 sum orders: contribs={contribs:?} fwd={fwd_sum} alt={alt_sum}"
                );
                for row in 0..hidden {
                    let expected = (0..topk)
                        .map(|s| partial_host[s * hidden + row])
                        .fold(0.0f32, |acc, v| acc + v);
                    assert_eq!(
                        first_out[row].to_bits(),
                        expected.to_bits(),
                        "M=1 MoE W2 row={row} did not match exact fixed-order 0..topk FP32 sum"
                    );
                }
            } else {
                for i in 0..hidden {
                    assert_eq!(
                        first_out[i].to_bits(),
                        cur_out[i].to_bits(),
                        "M=1 MoE W2 non-deterministic at rep={rep} row={i}"
                    );
                }
            }
        }

        // 2. Indexer exact ordered-FP32 top-512 selection vs independent CPU oracle.
        // Tests: (a) general pos=510/511/512/599, (b) [0, 2^-30, 1, ..., 1] dynamic-range counterexample,
        // (c) single-BF16-ULP gap around 1.0, (d) cutoff tie splitting (>512 ties), (e) all-equal 0.0 scores.
        let win = 128usize;
        let index_topk = 512usize;
        let max_comp = 640usize;
        let n_heads = 32usize;
        let head_dim = 128usize;
        let q_host = vec![bf16::from_f32(1.0).to_bits(); n_heads * head_dim];
        let w_host = vec![1.0f32; n_heads];
        let q_dev = DeviceBuf::from_slice(&q_host, &stream).unwrap();
        let w_dev = DeviceBuf::from_slice(&w_host, &stream).unwrap();
        let slots_dev = DeviceBuf::from_slice(&[0i32], &stream).unwrap();
        let mut score_dev = DeviceBuf::<f32>::alloc(max_comp).unwrap();
        let mut topk_dev = DeviceBuf::<i32>::alloc(win + index_topk).unwrap();

        let score_to_key = |f: f32| -> u32 {
            if f.is_nan() {
                return 0;
            }
            let mut u = f.to_bits();
            if u == 0x8000_0000 {
                u = 0;
            }
            if (u & 0x8000_0000) != 0 {
                !u
            } else {
                u ^ 0x8000_0000
            }
        };

        let mut run_and_verify_indexer = |label: &str, k_vals: &[f32], pos: i32| {
            let comp_len = usize::try_from(pos + 1).unwrap();
            assert!(k_vals.len() >= comp_len && comp_len <= max_comp);
            let mut k_host = vec![0u16; max_comp * head_dim];
            for t in 0..comp_len {
                let b = bf16::from_f32(k_vals[t]).to_bits();
                for j in 0..head_dim {
                    k_host[t * head_dim + j] = b;
                }
            }
            let k_dev = DeviceBuf::from_slice(&k_host, &stream).unwrap();
            let pos_dev = DeviceBuf::from_slice(&[pos], &stream).unwrap();
            let mut first_idxs = vec![0i32; win + index_topk];
            let mut cur_idxs = vec![0i32; win + index_topk];
            let mut gpu_scores = vec![0.0f32; max_comp];
            for rep in 0..4 {
                check_cuda(
                    // SAFETY: The query, weight, key, position and slot buffers describe one token
                    // with `max_comp` compressed positions; `score_dev` holds `max_comp` scores and
                    // `topk_dev` `win + index_topk` indices.
                    unsafe {
                        ffi::ds_indexer_score_topk_bf16(
                            q_dev.as_ptr(),
                            w_dev.as_ptr(),
                            k_dev.as_ptr(),
                            pos_dev.as_ptr(),
                            slots_dev.as_ptr(),
                            score_dev.as_mut_ptr(),
                            topk_dev.as_mut_ptr(),
                            1,
                            i32_of(win),
                            i32_of(index_topk),
                            1,
                            i32_of(max_comp),
                            i32_of(n_heads),
                            i32_of(head_dim),
                            stream.raw(),
                        )
                    },
                    "indexer_topk_det",
                )
                .unwrap();
                topk_dev.copy_to_host(&mut cur_idxs, &stream).unwrap();
                if rep == 0 {
                    score_dev.copy_to_host(&mut gpu_scores, &stream).unwrap();
                }
                stream.sync().unwrap();
                if rep == 0 {
                    first_idxs.copy_from_slice(&cur_idxs);
                } else {
                    assert_eq!(
                        first_idxs, cur_idxs,
                        "indexer topk non-deterministic in case={label} pos={pos} rep={rep}"
                    );
                }
            }
            let got = &first_idxs[win..win + index_topk];
            let expected: Vec<i32> = if comp_len <= index_topk {
                (0..index_topk)
                    .map(|t| if t < comp_len { i32_of(win + t) } else { -1 })
                    .collect()
            } else {
                // Independent CPU oracle on the exact GPU-computed FP32 scores:
                // sort by (ordered_key DESC, index ASC), take top index_topk, then sort index ASC.
                let mut pairs: Vec<(u32, usize)> = (0..comp_len)
                    .map(|t| (score_to_key(gpu_scores[t]), t))
                    .collect();
                pairs.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                let mut sel: Vec<i32> = pairs[..index_topk]
                    .iter()
                    .map(|&(_, t)| i32_of(win + t))
                    .collect();
                sel.sort_unstable();
                sel
            };
            assert_eq!(
                got,
                expected.as_slice(),
                "indexer topk mismatch vs CPU oracle in case={label} pos={pos}"
            );
        };

        // Case (a): boundaries 510/511/512/599 with non-monotonic scores
        let general_k: Vec<f32> = (0..600_usize)
            .map(|t| 0.1 + size_f32((t * 73 + 19) % 600) * 0.002)
            .collect();
        for &pos in &[510i32, 511, 512, 599] {
            run_and_verify_indexer("general", &general_k, pos);
        }

        // Case (b): exact dynamic-range counterexample [0.0, 2^-30, 1.0, ..., 1.0] (len=513)
        let mut tiny_k = vec![1.0f32; 513];
        tiny_k[0] = 0.0;
        tiny_k[1] = 2.0f32.powi(-30);
        run_and_verify_indexer("tiny_2e-30_vs_0", &tiny_k, 512);

        // Case (c): single-BF16-ULP gap around 1.0 (len=513)
        let one_bits = bf16::from_f32(1.0).to_bits();
        let mut ulp_k = vec![bf16::from_bits(one_bits + 2).to_f32(); 513];
        ulp_k[0] = bf16::from_bits(one_bits).to_f32();
        ulp_k[1] = bf16::from_bits(one_bits + 1).to_f32();
        run_and_verify_indexer("single_bf16_ulp", &ulp_k, 512);

        // Case (d): cutoff tie splitting (len=600: 500 > 0.5, 50 == 0.5, 50 < 0.5)
        let mut tie_k = vec![0.25f32; 600];
        for (t, k) in tie_k.iter_mut().enumerate().take(500) {
            *k = 1.0 + size_f32(t) * 0.01;
        }
        for k in &mut tie_k[500..550] {
            *k = 0.5;
        }
        run_and_verify_indexer("cutoff_tie_split", &tie_k, 599);

        // Case (e): all 600 identical 0.0 scores -> exact 0..512
        let zero_k = vec![0.0f32; 600];
        run_and_verify_indexer("all_zero_600", &zero_k, 599);
    }

    #[test]
    fn test_dspark_markov_pruned_argmax_bit_exact() {
        let dev = RigCluster::init().expect("initialize RTX 3090 rig");
        let stream = dev.create_stream().expect("stream");
        let vocab = 16_384usize;
        let rank = 256usize;

        let mut h_embed = vec![0u16; 4 * rank];
        for (i, e) in h_embed.iter_mut().enumerate() {
            let v = (size_f32((i * 37 + 11) % 200) - 100.0) * 0.015;
            *e = bf16::from_f32(v).to_bits();
        }
        let mut h_head = vec![0u16; vocab * rank];
        let mut h_head_norm = vec![0.0f32; vocab];
        for v in 0..vocab {
            let mut s2 = 0.0f32;
            for k in 0..rank {
                let x = (size_f32((v * 131 + k * 17 + 7) % 199) - 99.0) * 0.01;
                let b = bf16::from_f32(x);
                h_head[v * rank + k] = b.to_bits();
                let xf = b.to_f32();
                s2 += xf * xf;
            }
            h_head_norm[v] = s2.sqrt() * 1.001 + 1e-4;
        }
        let d_embed = DeviceBuf::from_slice(&h_embed, &stream).unwrap();
        let d_head = DeviceBuf::from_slice(&h_head, &stream).unwrap();
        let d_head_norm = DeviceBuf::from_slice(&h_head_norm, &stream).unwrap();
        let d_prev = DeviceBuf::from_slice(&[2u32], &stream).unwrap();
        let d_base = DeviceBuf::<u32>::alloc(1).unwrap();
        let d_out_ref = DeviceBuf::<u32>::alloc(1).unwrap();
        let d_out_pruned = DeviceBuf::<u32>::alloc(1).unwrap();

        // Test peaked, near-tie (where markov flips winner!), flat-zero, and negative logits
        let cases: Vec<(&str, Vec<f32>)> = vec![
            ("peaked_flip", {
                let mut l = vec![-12.0f32; vocab];
                l[1234] = 10.0;
                l[7777] = 9.5;
                l[15000] = 9.8;
                l
            }),
            (
                "near_tie",
                (0..vocab).map(|v| size_f32((v * 29) % 100) * 0.01).collect(),
            ),
            ("all_zero", vec![0.0f32; vocab]),
            (
                "all_neg",
                (0..vocab)
                    .map(|v| -500.0 - size_f32((v * 13) % 50) * 0.1)
                    .collect(),
            ),
        ];

        for (name, logits) in cases {
            let d_logits = DeviceBuf::from_slice(&logits, &stream).unwrap();
            check_cuda(
                // SAFETY: `d_logits` holds one `vocab` row and `d_base` one output token.
                unsafe {
                    ffi::ds_argmax_f32(
                        d_logits.as_ptr(),
                        d_base.as_ptr().cast_mut(),
                        1,
                        i32_of(vocab),
                        stream.raw(),
                    )
                },
                "base_argmax",
            )
            .unwrap();
            check_cuda(
                // SAFETY: `d_logits` holds one `vocab` row, `d_embed` and `d_head` the
                // `vocab * rank` Markov factors, and `d_prev` and `d_out_ref` one token each.
                unsafe {
                    ffi::ds_dspark_markov_add_argmax_f32(
                        d_logits.as_ptr().cast_mut(),
                        d_embed.as_ptr(),
                        d_head.as_ptr(),
                        d_prev.as_ptr(),
                        d_out_ref.as_ptr().cast_mut(),
                        i32_of(vocab),
                        i32_of(rank),
                        stream.raw(),
                    )
                },
                "markov_ref",
            )
            .unwrap();
            check_cuda(
                // SAFETY: As for the reference call, plus `d_head_norm` with `vocab` head row norms
                // and `d_base` and `d_out_pruned` one token each.
                unsafe {
                    ffi::ds_dspark_markov_pruned_argmax_f32(
                        d_logits.as_ptr(),
                        d_embed.as_ptr(),
                        d_head.as_ptr(),
                        d_head_norm.as_ptr(),
                        d_prev.as_ptr(),
                        d_base.as_ptr(),
                        d_out_pruned.as_ptr().cast_mut(),
                        i32_of(vocab),
                        i32_of(rank),
                        stream.raw(),
                    )
                },
                "markov_pruned",
            )
            .unwrap();
            let mut ref_id = [0u32; 1];
            let mut pru_id = [0u32; 1];
            d_out_ref.copy_to_host(&mut ref_id, &stream).unwrap();
            d_out_pruned.copy_to_host(&mut pru_id, &stream).unwrap();
            assert_eq!(
                pru_id[0], ref_id[0],
                "pruned markov argmax mismatch in case={name}: got {} expected {}",
                pru_id[0], ref_id[0]
            );
        }
    }

    #[test]
    fn test_argmax_and_dspark_markov_invalid_logits_and_chained_oob_safety() {
        const INVALID_TOKEN_ID: u32 = u32::MAX;
        let dev = RigCluster::init().expect("initialize RTX 3090 rig");
        let stream = dev.create_stream().expect("stream");

        // 1. ds_argmax_f32 two-stage (vocab >= 4096) & single-stage fallback (vocab < 4096):
        //    all-NaN and all-(-inf) must return INVALID_TOKEN_ID (never silently token 0),
        //    and valid values below -1e30f (e.g. -1e35f) must still return the true argmax.
        for vocab in [16_384usize, 512usize] {
            let d_out = DeviceBuf::<u32>::alloc(3).unwrap();
            let mut logits = vec![f32::NAN; 3 * vocab];
            // Row 0: all NaN -> INVALID_TOKEN_ID
            // Row 1: all -inf -> INVALID_TOKEN_ID
            for v in 0..vocab {
                logits[vocab + v] = f32::NEG_INFINITY;
            }
            // Row 2: all -2e35f except index 321 = -1e35f -> 321
            for v in 0..vocab {
                logits[2 * vocab + v] = -2.0e35f32;
            }
            logits[2 * vocab + 321] = -1.0e35f32;
            let d_logits = DeviceBuf::from_slice(&logits, &stream).unwrap();
            check_cuda(
                // SAFETY: `d_logits` holds three `vocab` rows and `d_out` three output tokens.
                unsafe {
                    ffi::ds_argmax_f32(
                        d_logits.as_ptr(),
                        d_out.as_ptr().cast_mut(),
                        3,
                        i32_of(vocab),
                        stream.raw(),
                    )
                },
                "argmax_invalid_cases",
            )
            .unwrap();
            let mut out = [0u32; 3];
            d_out.copy_to_host(&mut out, &stream).unwrap();
            assert_eq!(
                out[0], INVALID_TOKEN_ID,
                "vocab={vocab} all-NaN must return INVALID_TOKEN_ID"
            );
            assert_eq!(
                out[1], INVALID_TOKEN_ID,
                "vocab={vocab} all--inf must return INVALID_TOKEN_ID"
            );
            assert_eq!(
                out[2], 321,
                "vocab={vocab} very negative finite logits must return true argmax"
            );
        }

        // 2. Chained 5-step ds_dspark_markov_add_argmax_f32 (mirrors record_dspark_draft):
        //    step 0 valid -> step 1 all-NaN emits 0xFFFFFFFF -> steps 2..4 read prev_tok=0xFFFFFFFF
        //    and MUST NOT dereference m_embed OOB (CUDA error 700) or corrupt done_counter!
        let vocab = 16_384usize;
        let rank = 256usize;
        let mut h_embed = vec![0u16; vocab * rank];
        let mut h_head = vec![0u16; vocab * rank];
        let mut h_head_norm = vec![0.0f32; vocab];
        for v in 0..vocab {
            let mut s2 = 0.0f32;
            for k in 0..rank {
                let x = (size_f32((v * 131 + k * 17 + 7) % 199) - 99.0) * 0.005;
                let b = bf16::from_f32(x);
                h_head[v * rank + k] = b.to_bits();
                h_embed[v * rank + k] = b.to_bits();
                let xf = b.to_f32();
                s2 += xf * xf;
            }
            h_head_norm[v] = s2.sqrt() * 1.001 + 1e-4;
        }
        let d_embed = DeviceBuf::from_slice(&h_embed, &stream).unwrap();
        let d_head = DeviceBuf::from_slice(&h_head, &stream).unwrap();
        let d_head_norm = DeviceBuf::from_slice(&h_head_norm, &stream).unwrap();

        let mut chain_logits = vec![-10.0f32; 5 * vocab];
        chain_logits[1234] = 12.0; // step 0 valid winner
        for v in 0..vocab {
            chain_logits[vocab + v] = f32::NAN; // step 1 all-NaN -> emits INVALID_TOKEN_ID
        }
        chain_logits[2 * vocab + 55] = 12.0; // step 2 receives prev_tok = INVALID_TOKEN_ID
        chain_logits[3 * vocab + 66] = 12.0; // step 3 receives prev_tok = INVALID_TOKEN_ID
        chain_logits[4 * vocab + 77] = 12.0; // step 4 receives prev_tok = INVALID_TOKEN_ID
        let d_chain_logits = DeviceBuf::from_slice(&chain_logits, &stream).unwrap();
        let d_chain_ids = DeviceBuf::from_slice(&[2u32, 0, 0, 0, 0, 0], &stream).unwrap();

        for i in 0..5 {
            check_cuda(
                // SAFETY: `i < 5`, so the offsets stay inside `d_chain_logits` (five `vocab` rows)
                // and `d_chain_ids` (six tokens): step `i` reads token `i` and writes token
                // `i + 1`.
                unsafe {
                    ffi::ds_dspark_markov_add_argmax_f32(
                        d_chain_logits.as_ptr().cast_mut().wrapping_add(i * vocab),
                        d_embed.as_ptr(),
                        d_head.as_ptr(),
                        d_chain_ids.as_ptr().wrapping_add(i),
                        d_chain_ids.as_ptr().cast_mut().wrapping_add(i + 1),
                        i32_of(vocab),
                        i32_of(rank),
                        stream.raw(),
                    )
                },
                "markov_chain_step",
            )
            .unwrap();
        }
        stream
            .sync()
            .expect("chained markov with NaN step must not trigger CUDA error 700");
        let mut chain_out = [0u32; 6];
        d_chain_ids.copy_to_host(&mut chain_out, &stream).unwrap();
        assert_eq!(chain_out[1], 1234, "step 0 valid logits must pick 1234");
        assert_eq!(
            chain_out[2], INVALID_TOKEN_ID,
            "step 1 all-NaN must emit INVALID_TOKEN_ID"
        );
        assert_eq!(
            chain_out[3], INVALID_TOKEN_ID,
            "step 2 with prev_tok=INVALID must propagate INVALID_TOKEN_ID"
        );
        assert_eq!(
            chain_out[4], INVALID_TOKEN_ID,
            "step 3 with prev_tok=INVALID must propagate INVALID_TOKEN_ID"
        );
        assert_eq!(
            chain_out[5], INVALID_TOKEN_ID,
            "step 4 with prev_tok=INVALID must propagate INVALID_TOKEN_ID"
        );

        // 3. Pruned Markov with invalid prev_tok and invalid v0 must also fail safely without OOB
        //    and leave done_counter clean for a subsequent healthy call.
        let d_bad_tok = DeviceBuf::from_slice(&[INVALID_TOKEN_ID], &stream).unwrap();
        let d_good_tok = DeviceBuf::from_slice(&[2u32], &stream).unwrap();
        let d_pruned_out = DeviceBuf::<u32>::alloc(1).unwrap();
        check_cuda(
            // SAFETY: `d_chain_logits` holds five `vocab` rows and the token buffers one token
            // each. The invalid previous token is the input under test, which the kernel must
            // handle without out-of-bounds reads.
            unsafe {
                ffi::ds_dspark_markov_pruned_argmax_f32(
                    d_chain_logits.as_ptr(),
                    d_embed.as_ptr(),
                    d_head.as_ptr(),
                    d_head_norm.as_ptr(),
                    d_bad_tok.as_ptr(),
                    d_good_tok.as_ptr(),
                    d_pruned_out.as_ptr().cast_mut(),
                    i32_of(vocab),
                    i32_of(rank),
                    stream.raw(),
                )
            },
            "markov_pruned_bad_prev",
        )
        .unwrap();
        let mut p_out = [0u32; 1];
        d_pruned_out.copy_to_host(&mut p_out, &stream).unwrap();
        assert_eq!(
            p_out[0], INVALID_TOKEN_ID,
            "pruned markov bad prev_tok must return INVALID_TOKEN_ID"
        );

        // Follow-up healthy call proves done_counter was not corrupted by early exits.
        let d_base = DeviceBuf::from_slice(&[1234u32], &stream).unwrap();
        let d_ref_out = DeviceBuf::<u32>::alloc(1).unwrap();
        check_cuda(
            // SAFETY: `d_chain_logits` holds five `vocab` rows, `d_embed` and `d_head` the
            // `vocab * rank` Markov factors, and the token buffers one token each.
            unsafe {
                ffi::ds_dspark_markov_add_argmax_f32(
                    d_chain_logits.as_ptr().cast_mut(),
                    d_embed.as_ptr(),
                    d_head.as_ptr(),
                    d_good_tok.as_ptr(),
                    d_ref_out.as_ptr().cast_mut(),
                    i32_of(vocab),
                    i32_of(rank),
                    stream.raw(),
                )
            },
            "markov_followup_ref",
        )
        .unwrap();
        check_cuda(
            // SAFETY: `d_chain_logits` holds five `vocab` rows, the Markov factors and
            // `d_head_norm` match `vocab` and `rank`, and the token buffers hold one token each.
            unsafe {
                ffi::ds_dspark_markov_pruned_argmax_f32(
                    d_chain_logits.as_ptr(),
                    d_embed.as_ptr(),
                    d_head.as_ptr(),
                    d_head_norm.as_ptr(),
                    d_good_tok.as_ptr(),
                    d_base.as_ptr(),
                    d_pruned_out.as_ptr().cast_mut(),
                    i32_of(vocab),
                    i32_of(rank),
                    stream.raw(),
                )
            },
            "markov_followup_pruned",
        )
        .unwrap();
        let mut r_out = [0u32; 1];
        d_ref_out.copy_to_host(&mut r_out, &stream).unwrap();
        d_pruned_out.copy_to_host(&mut p_out, &stream).unwrap();
        assert_eq!(r_out[0], 1234);
        assert_eq!(p_out[0], 1234);
    }

    #[test]
    fn test_mapped_host_and_two_level_indexer_candidates_exact() {
        let dev = RigCluster::init().expect("initialize RTX 3090 rig");
        let stream = dev.create_stream().expect("stream");

        // Exercise the indexer and graph replay with a mapped host KV buffer.
        let n_comp = 24_005usize; // > 2048 * 8 = 16,384 (exercises two-level candidate filtering + partial last block!)
        let max_comp_len = 32_768usize;
        let max_cand_blocks = max_comp_len / 8;
        let cand_topk_blocks = 2_048usize;
        let index_topk = 512usize;
        let window_size = 128usize;
        let ring_cap = 256usize;
        let d_idx = 128usize;
        let n_heads = 32usize;

        // Allocate 2 slots of mapped host index_k [2, max_comp_len, 128]
        let mut mapped_index_k =
            PinnedHostBuf::<u16>::alloc(2 * max_comp_len * d_idx).expect("mapped index cache");
        let slot = 1usize;
        let mut k_scalar = vec![0.0f32; n_comp];
        {
            let slice = mapped_index_k.as_mut_slice();
            let base_slot = slot * max_comp_len * d_idx;
            for t in 0..n_comp {
                // Deterministic varied signal with strong peaks scattered across blocks 0..3000
                // plus weak values in the partial last block (block 3000 = [24000..24005])
                let v = if t >= 24_000 {
                    0.001f32
                } else if t % 17 == 3 {
                    3.0 + size_f32((t * 31) % 97) * 0.02
                } else {
                    size_f32((t * 13 + 5) % 200) * 0.01
                };
                let b = bf16::from_f32(v);
                k_scalar[t] = b.to_f32();
                slice[base_slot + t * d_idx] = b.to_bits();
            }
        }

        // Verify ds_cuda_memcpy_default between pinned host buffers
        let mut copy_dst = PinnedHostBuf::<u16>::alloc(d_idx).unwrap();
        check_cuda(
            // SAFETY: `copy_dst` holds `d_idx` `u16` values (`d_idx * 2` bytes), and the source is
            // row 1234 of slot `slot` in `mapped_index_k`, which holds `max_comp_len` rows of
            // `d_idx` per slot.
            unsafe {
                ffi::ds_cuda_memcpy_default(
                    copy_dst.as_mut_ptr().cast(),
                    mapped_index_k
                        .as_ptr()
                        .wrapping_add((slot * max_comp_len + 1234) * d_idx)
                        .cast(),
                    d_idx * 2,
                    stream.raw(),
                )
            },
            "memcpy_default_mapped_host",
        )
        .unwrap();
        stream.sync().unwrap();
        assert_eq!(
            copy_dst.as_slice()[0],
            mapped_index_k.as_slice()[(slot * max_comp_len + 1234) * d_idx]
        );

        // Layer-20 query q20: head 0 has dim0 = 1.0, weight[0] = 64.0 (so score20[t] == k_scalar[t])
        // Layer-24 query q24: head 0 has dim0 = 1.0, head 1 has dim0 = 2.0 -> different weights/scores!
        let mut q20 = vec![0u16; n_heads * d_idx];
        q20[0] = bf16::from_f32(1.0).to_bits();
        let mut w20 = vec![0.0f32; n_heads];
        w20[0] = 64.0;

        // For Layer 24, also put a dim1 signal so Layer 24's ranking differs from Layer 20's!
        let mut k_dim1 = vec![0.0f32; n_comp];
        {
            let slice = mapped_index_k.as_mut_slice();
            let base_slot = slot * max_comp_len * d_idx;
            for t in 0..n_comp {
                // Make partial last block (24000..24005) have HUGE dim1 score so we verify last-block pinning!
                let v1 = if t >= 24_000 {
                    100.0f32
                } else {
                    size_f32((t * 53 + 11) % 300) * 0.02
                };
                let b1 = bf16::from_f32(v1);
                k_dim1[t] = b1.to_f32();
                slice[base_slot + t * d_idx + 1] = b1.to_bits();
            }
        }
        let mut q24 = vec![0u16; n_heads * d_idx];
        q24[1] = bf16::from_f32(1.0).to_bits(); // head 0 reads dim 1!
        let mut w24 = vec![0.0f32; n_heads];
        w24[0] = 64.0;

        let d_q20 = DeviceBuf::from_slice(&q20, &stream).unwrap();
        let d_weights20 = DeviceBuf::from_slice(&w20, &stream).unwrap();
        let d_q24 = DeviceBuf::from_slice(&q24, &stream).unwrap();
        let d_weights24 = DeviceBuf::from_slice(&w24, &stream).unwrap();
        let d_pos = DeviceBuf::from_slice(&[i32_of(n_comp - 1)], &stream).unwrap();
        let d_slot = DeviceBuf::from_slice(&[i32_of(slot)], &stream).unwrap();
        let d_scores = DeviceBuf::<f32>::alloc(max_comp_len).unwrap();
        let d_blk_scores = DeviceBuf::<f32>::alloc(max_cand_blocks).unwrap();
        let d_cand_blocks = DeviceBuf::<i32>::alloc(cand_topk_blocks).unwrap();
        let d_out20 = DeviceBuf::<i32>::alloc(window_size + index_topk).unwrap();
        let d_out24 = DeviceBuf::<i32>::alloc(window_size + index_topk).unwrap();

        // Capture & replay BOTH Level-1 (Layer 20) and Level-2 (Layer 24) inside a CUDA graph over mapped host memory.
        let record_both = |st: &CudaStream| -> Result<()> {
            check_cuda(
                // SAFETY: The query, weight, mapped key cache, position, slot, score, candidate and
                // output buffers above are sized for one token with `max_comp_len` positions,
                // `max_cand_blocks` candidate blocks and `window_size + index_topk` outputs, and
                // stay alive while the captured graph runs.
                unsafe {
                    ffi::ds_indexer_score_topk_candidates_ring_bf16(
                        d_q20.as_ptr(),
                        d_weights20.as_ptr(),
                        mapped_index_k.as_ptr(),
                        d_pos.as_ptr(),
                        d_slot.as_ptr(),
                        d_scores.as_ptr().cast_mut(),
                        d_blk_scores.as_ptr().cast_mut(),
                        d_cand_blocks.as_ptr().cast_mut(),
                        d_out20.as_ptr().cast_mut(),
                        1,
                        i32_of(window_size),
                        i32_of(ring_cap),
                        i32_of(index_topk),
                        1,
                        i32_of(max_comp_len),
                        i32_of(max_cand_blocks),
                        i32_of(cand_topk_blocks),
                        8,
                        1, // cand_mode=1 (Layer 20 candidate source)
                        i32_of(n_heads),
                        i32_of(d_idx),
                        0,
                        st.raw(),
                    )
                },
                "indexer_l20",
            )?;
            check_cuda(
                // SAFETY: The query, weight, mapped key cache, position, slot, score, candidate and
                // output buffers above are sized for one token with `max_comp_len` positions,
                // `max_cand_blocks` candidate blocks and `window_size + index_topk` outputs, and
                // stay alive while the captured graph runs.
                unsafe {
                    ffi::ds_indexer_score_topk_candidates_ring_bf16(
                        d_q24.as_ptr(),
                        d_weights24.as_ptr(),
                        mapped_index_k.as_ptr(),
                        d_pos.as_ptr(),
                        d_slot.as_ptr(),
                        d_scores.as_ptr().cast_mut(),
                        d_blk_scores.as_ptr().cast_mut(),
                        d_cand_blocks.as_ptr().cast_mut(),
                        d_out24.as_ptr().cast_mut(),
                        1,
                        i32_of(window_size),
                        i32_of(ring_cap),
                        i32_of(index_topk),
                        1,
                        i32_of(max_comp_len),
                        i32_of(max_cand_blocks),
                        i32_of(cand_topk_blocks),
                        8,
                        2, // cand_mode=2 (Layer 24 candidate consumer)
                        i32_of(n_heads),
                        i32_of(d_idx),
                        0,
                        st.raw(),
                    )
                },
                "indexer_l24",
            )?;
            Ok(())
        };
        let graph =
            CudaGraphExec::capture(&stream, record_both).expect("capture ATS indexer graph");
        graph.launch(&stream).expect("launch ATS indexer graph");
        stream.sync().expect("sync ATS indexer graph");

        let mut got_cands = vec![0i32; cand_topk_blocks];
        let mut got_out24 = vec![0i32; window_size + index_topk];
        d_cand_blocks.copy_to_host(&mut got_cands, &stream).unwrap();
        d_out24.copy_to_host(&mut got_out24, &stream).unwrap();

        // Exact CPU reference matching inference/model.py:select_candidate_blocks + masked_fill + topk
        let num_blocks = n_comp.div_ceil(8);
        let last_blk = (n_comp - 1) / 8;
        let mut blk_pairs: Vec<(f32, usize)> = (0..num_blocks)
            .map(|b| {
                if b == last_blk {
                    (f32::INFINITY, b)
                } else {
                    let s = b * 8;
                    let e = (s + 8).min(n_comp);
                    let mx = k_scalar[s..e]
                        .iter()
                        .copied()
                        .fold(f32::NEG_INFINITY, f32::max);
                    (mx, b)
                }
            })
            .collect();
        blk_pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut exp_cands: Vec<i32> = blk_pairs[..cand_topk_blocks]
            .iter()
            .map(|&(_, b)| i32_of(b))
            .collect();
        exp_cands.sort_unstable();
        assert_eq!(
            got_cands, exp_cands,
            "Layer 20 candidate blocks must match model.py bit-for-bit"
        );
        assert!(
            got_cands.contains(&i32_of(last_blk)),
            "partial last block {last_blk} must be pinned into candidates"
        );

        let mut l24_pairs: Vec<(f32, i32)> = Vec::with_capacity(cand_topk_blocks * 8);
        for &b in &exp_cands {
            let s = usize::try_from(b).unwrap() * 8;
            let e = (s + 8).min(n_comp);
            for (t, &k) in k_dim1.iter().enumerate().take(e).skip(s) {
                l24_pairs.push((k, i32_of(t)));
            }
        }
        l24_pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut exp_top512: Vec<i32> = l24_pairs[..index_topk]
            .iter()
            .map(|&(_, t)| i32_of(ring_cap) + t)
            .collect();
        exp_top512.sort_unstable();
        assert_eq!(
            &got_out24[window_size..],
            &exp_top512[..],
            "Layer 24 two-level candidate top-512 must match model.py bit-for-bit"
        );
        // Verify all 5 positions of the pinned partial last block made top-512!
        for t in 24_000..24_005 {
            assert!(
                got_out24[window_size..].contains(&(i32_of(ring_cap) + t)),
                "pinned partial last block position {t} missing from Layer 24 top-512"
            );
        }
    }

    #[test]
    fn test_sample_top_p_f32_exact_and_nan_safe() {
        const INVALID_TOKEN_ID: u32 = u32::MAX;
        let dev = RigCluster::init().expect("initialize RTX 3090 rig");
        let stream = dev.create_stream().expect("stream");
        let vocab = 129_280usize;

        // 4 rows:
        //   row 0: greedy (temp=0.0) -> exact argmax (tok 77777)
        //   row 1: narrow nucleus (temp=1.0, top_p=0.50) where tok 10 has prob ~0.64 -> ALWAYS tok 10
        //   row 2: 3-token nucleus (tok 100=3.0, tok 200=2.0, tok 300=1.0, rest=-30.0) at temp=1.0, top_p=0.90
        //          exact probs: e^3/(e^3+e^2+e^1)=0.66524, e^2/...=0.24473 (cum=0.90997 >= 0.90 -> nucleus={100,200}!)
        //   row 3: all-NaN -> INVALID_TOKEN_ID (never silently token 0)
        let mut h_logits = vec![-30.0f32; 4 * vocab];
        h_logits[77_777] = 5.0;
        h_logits[vocab + 10] = 4.0;
        h_logits[vocab + 20] = 3.0;
        h_logits[vocab + 30] = 2.5;
        h_logits[2 * vocab + 100] = 3.0;
        h_logits[2 * vocab + 200] = 2.0;
        h_logits[2 * vocab + 300] = 1.0;
        for v in 0..vocab {
            h_logits[3 * vocab + v] = f32::NAN;
        }
        let d_logits = DeviceBuf::from_slice(&h_logits, &stream).unwrap();
        let mut d_temps = PinnedHostBuf::<f32>::alloc(4).unwrap();
        let mut d_top_ps = PinnedHostBuf::<f32>::alloc(4).unwrap();
        let mut d_u = PinnedHostBuf::<f32>::alloc(4).unwrap();
        let mut d_out = PinnedHostBuf::<u32>::alloc(4).unwrap();
        d_temps
            .as_mut_slice()
            .copy_from_slice(&[0.0, 1.0, 1.0, 0.8]);
        d_top_ps
            .as_mut_slice()
            .copy_from_slice(&[1.0, 0.50, 0.90, 0.95]);

        let mut c100 = 0usize;
        let mut c200 = 0usize;
        let n_draws = 512usize;
        for step in 0..n_draws {
            let u = (size_f32(step) + 0.5) / size_f32(n_draws);
            d_u.as_mut_slice().copy_from_slice(&[u, u, u, u]);
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            check_cuda(
                // SAFETY: `d_logits` holds four `vocab` rows, and the mapped `d_temps`, `d_top_ps`,
                // `d_u` and `d_out` hold four entries each. The host writes `d_u` before the launch
                // (release fence) and reads `d_out` after synchronizing.
                unsafe {
                    ffi::ds_sample_top_p_f32(
                        d_logits.as_ptr(),
                        d_temps.as_ptr(),
                        d_top_ps.as_ptr(),
                        d_u.as_ptr(),
                        d_out.as_mut_ptr(),
                        4,
                        i32_of(vocab),
                        stream.raw(),
                    )
                },
                "ds_sample_top_p_f32",
            )
            .unwrap();
            stream.sync().unwrap();
            let got = d_out.as_slice();
            assert_eq!(got[0], 77_777, "row 0 greedy must pick argmax");
            assert_eq!(got[1], 10, "row 1 narrow top_p=0.50 must pick top token");
            assert_eq!(
                got[3], INVALID_TOKEN_ID,
                "row 3 all-NaN must return INVALID_TOKEN_ID"
            );
            match got[2] {
                100 => c100 += 1,
                200 => c200 += 1,
                other => panic!(
                    "row 2 top_p=0.90 sampled outside exact nucleus {{100,200}}: got {other}"
                ),
            }
        }
        // Expected conditional probability of 100 in {100, 200}: e^3 / (e^3 + e^2) = 0.73106
        let p100 = f64_of(c100) / f64_of(n_draws);
        assert!(
            (p100 - 0.73106).abs() < 0.02,
            "row 2 empirical p(100)={p100:.4} (c100={c100}, c200={c200}) deviated from 0.7311"
        );
    }

    // All rejection-sampling GPU tests share the per-device `mb_sample_workspace` singleton.
    static REJECT_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn test_dspark_reject_sample_f32_preserves_target_distribution() {
        let _guard = REJECT_TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        // Verify exact Leviathan/Chen rejection sampling over a 3-token support where
        // target p = [0.60, 0.30, 0.10] and skewed draft q = [0.20, 0.50, 0.30].
        // Regardless of q's mismatch, the emitted token at position 0 MUST match target p!
        let dev = RigCluster::init().expect("initialize RTX 3090 rig");
        let stream = dev.create_stream().expect("stream");
        let vocab = 1024usize;
        let p_true = [0.60f64, 0.30, 0.10];
        let q_true = [0.20f64, 0.50, 0.30];

        let mut h_target = vec![-40.0f32; 6 * vocab];
        let mut h_draft = vec![-40.0f32; 5 * vocab];
        for k in 0..6 {
            for i in 0..3 {
                h_target[k * vocab + i] = f64_to_f32(p_true[i].ln());
            }
        }
        for k in 0..5 {
            for i in 0..3 {
                h_draft[k * vocab + i] = f64_to_f32(q_true[i].ln());
            }
        }
        let d_target = DeviceBuf::from_slice(&h_target, &stream).unwrap();
        let d_draft = DeviceBuf::from_slice(&h_draft, &stream).unwrap();
        let mut d_ids = PinnedHostBuf::<u32>::alloc(5).unwrap();
        let mut d_params = PinnedHostBuf::<f32>::alloc(8).unwrap();
        let mut d_out_toks = PinnedHostBuf::<u32>::alloc(6).unwrap();
        let mut d_out_cnt = PinnedHostBuf::<u32>::alloc(1).unwrap();

        let mut rng: u64 = 0xCAFE_BABE_1234_5678u64;
        let next_u = |s: &mut u64| -> f32 {
            *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = *s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            size_f32(usize::try_from(z >> 40).unwrap()) / size_f32(1 << 24)
        };

        let mut counts = [0usize; 3];
        let n_trials = 1500usize;
        for _ in 0..n_trials {
            // Sample draft[0..5] from q_true
            let ids = d_ids.as_mut_slice();
            for id in ids.iter_mut().take(5) {
                let u = f64::from(next_u(&mut rng));
                *id = if u < q_true[0] {
                    0
                } else if u < q_true[0] + q_true[1] {
                    1
                } else {
                    2
                };
            }
            let p = d_params.as_mut_slice();
            p[0] = 1.0; // temp
            p[1] = 1.0; // top_p
            for k in 0..5 {
                p[2 + k] = next_u(&mut rng);
            }
            p[7] = next_u(&mut rng);
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            check_cuda(
                // SAFETY: `d_target` and `d_draft` hold the target and draft `vocab` rows for five
                // drafts, `d_ids` five draft tokens and `d_params` eight parameters; `d_out_toks`
                // holds six tokens and `d_out_cnt` one count.
                unsafe {
                    ffi::ds_dspark_reject_sample_f32(
                        d_target.as_ptr(),
                        d_draft.as_ptr(),
                        d_ids.as_ptr(),
                        d_params.as_ptr(),
                        d_out_toks.as_mut_ptr(),
                        d_out_cnt.as_mut_ptr(),
                        i32_of(vocab),
                        stream.raw(),
                    )
                },
                "ds_dspark_reject_sample_f32",
            )
            .unwrap();
            stream.sync().unwrap();
            let cnt = usize::try_from(d_out_cnt.as_slice()[0]).unwrap();
            assert!((1..=6).contains(&cnt));
            let tok0 = usize::try_from(d_out_toks.as_slice()[0]).unwrap();
            assert!(tok0 < 3, "sampled out of support: {tok0}");
            counts[tok0] += 1;
        }
        for i in 0..3 {
            let emp = f64_of(counts[i]) / f64_of(n_trials);
            assert!(
                (emp - p_true[i]).abs() < 0.04,
                "token {i} empirical freq {emp:.4} deviated from exact target {:.4} (counts={counts:?})",
                p_true[i]
            );
        }
    }

    #[test]
    fn test_dspark_reject_sample_k_deterministic_one_hot_preserves_target_distribution() {
        let _guard = REJECT_TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        // Verify exact one-hot rejection sampling (draft_logits == nullptr) for BOTH the
        // single-block small-vocab path (vocab < 4096) and the multi-block large-vocab path
        // (vocab = 129280), including out-of-nucleus proposals (u_acc == 0.0), deterministic
        // all-accept bonus draws, and the 2+3 pipelined split used by GGUF verification.
        let dev = RigCluster::init().expect("initialize RTX 3090 rig");
        let stream = dev.create_stream().expect("stream");

        let mut rng: u64 = 0xD15E_A5E0_9876_5432u64;
        let mut next_u = || -> f32 {
            rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            size_f32(usize::try_from(z >> 40).unwrap()) / size_f32(1 << 24)
        };

        for &vocab in &[1024usize, 129_280usize] {
            let p_true = [0.55f64, 0.30, 0.15];
            let mut h_target = vec![-40.0f32; 6 * vocab];
            for k in 0..6 {
                for i in 0..3 {
                    h_target[k * vocab + i] = f64_to_f32(p_true[i].ln());
                }
            }
            let d_target = DeviceBuf::from_slice(&h_target, &stream).unwrap();
            let mut d_ids = PinnedHostBuf::<u32>::alloc(5).unwrap();
            let mut d_params = PinnedHostBuf::<f32>::alloc(8).unwrap();
            let mut d_out_toks = PinnedHostBuf::<u32>::alloc(6).unwrap();
            let mut d_out_cnt = PinnedHostBuf::<u32>::alloc(1).unwrap();

            // 1. Fixed deterministic proposal [1, 2, 0, 1, 2]: token 0 must still follow p_true,
            // and acceptance of proposal[0] == 1 must match p_true[1] == 0.30.
            d_ids.as_mut_slice().copy_from_slice(&[1, 2, 0, 1, 2]);
            let mut counts0 = [0usize; 3];
            let mut accepted0 = 0usize;
            let n_trials = 2000usize;
            for _ in 0..n_trials {
                let p = d_params.as_mut_slice();
                p[0] = 1.0;
                p[1] = 1.0;
                for k in 0..5 {
                    p[2 + k] = next_u();
                }
                p[7] = next_u();
                std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
                check_cuda(
                    // SAFETY: `d_target` holds the target `vocab` rows, `d_ids` the draft tokens
                    // and `d_params` eight parameters; `d_out_toks` holds six tokens and
                    // `d_out_cnt` one count. The mapped inputs are written before the launch
                    // (release fence). Null draft logits select one-hot drafts.
                    unsafe {
                        ffi::ds_dspark_reject_sample_k_f32(
                            d_target.as_ptr(),
                            std::ptr::null(),
                            d_ids.as_ptr(),
                            d_params.as_ptr(),
                            d_out_toks.as_mut_ptr(),
                            d_out_cnt.as_mut_ptr(),
                            5,
                            i32_of(vocab),
                            stream.raw(),
                        )
                    },
                    "ds_dspark_reject_sample_k_f32 deterministic",
                )
                .unwrap();
                stream.sync().unwrap();
                let cnt = usize::try_from(d_out_cnt.as_slice()[0]).unwrap();
                assert!((1..=6).contains(&cnt));
                let tok0 = usize::try_from(d_out_toks.as_slice()[0]).unwrap();
                assert!(tok0 < 3, "vocab={vocab}: sampled out of support: {tok0}");
                counts0[tok0] += 1;
                if cnt >= 2 {
                    assert_eq!(tok0, 1, "vocab={vocab}: accepted token 0 must equal draft[0]");
                    accepted0 += 1;
                }
            }
            for i in 0..3 {
                let emp = f64_of(counts0[i]) / f64_of(n_trials);
                assert!(
                    (emp - p_true[i]).abs() < 0.035,
                    "vocab={vocab}: token {i} empirical freq {emp:.4} deviated from {:.4} (counts={counts0:?})",
                    p_true[i]
                );
            }
            let emp_acc = f64_of(accepted0) / f64_of(n_trials);
            assert!(
                (emp_acc - p_true[1]).abs() < 0.035,
                "vocab={vocab}: accept rate {emp_acc:.4} deviated from {:.4}",
                p_true[1]
            );

            // 2. Out-of-nucleus proposal with u_acc == 0.0 MUST reject (never accept 0-prob token).
            d_ids.as_mut_slice().copy_from_slice(&[999, 999, 999, 999, 999]);
            let p = d_params.as_mut_slice();
            p[0] = 1.0;
            p[1] = 0.90; // excludes token 999 (logit -40)
            for k in 0..5 {
                p[2 + k] = 0.0;
            }
            p[7] = 0.25;
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            check_cuda(
                // SAFETY: `d_target` holds the target `vocab` rows, `d_ids` the draft tokens and
                // `d_params` eight parameters; `d_out_toks` holds six tokens and `d_out_cnt` one
                // count. The mapped inputs are written before the launch (release fence). Null
                // draft logits select one-hot drafts.
                unsafe {
                    ffi::ds_dspark_reject_sample_k_f32(
                        d_target.as_ptr(),
                        std::ptr::null(),
                        d_ids.as_ptr(),
                        d_params.as_ptr(),
                        d_out_toks.as_mut_ptr(),
                        d_out_cnt.as_mut_ptr(),
                        2,
                        i32_of(vocab),
                        stream.raw(),
                    )
                },
                "ds_dspark_reject_sample_k_f32 zero-prob reject",
            )
            .unwrap();
            stream.sync().unwrap();
            assert_eq!(d_out_cnt.as_slice()[0], 1, "vocab={vocab}: zero-prob draft must reject");
            assert!(
                d_out_toks.as_slice()[0] < 3,
                "vocab={vocab}: resampled token must be in support"
            );

            // 3. Deterministic all-accept path (mass 1.0 on token 7 -> accepts all 5 + bonus 7).
            let mut h_det = vec![-80.0f32; 6 * vocab];
            for k in 0..6 {
                h_det[k * vocab + 7] = 0.0;
            }
            let d_det = DeviceBuf::from_slice(&h_det, &stream).unwrap();
            d_ids.as_mut_slice().copy_from_slice(&[7, 7, 7, 7, 7]);
            let p = d_params.as_mut_slice();
            p[0] = 1.0;
            p[1] = 0.95;
            for k in 0..5 {
                p[2 + k] = 0.999_999;
            }
            p[7] = 0.5;
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            check_cuda(
                // SAFETY: `d_det` holds the target `vocab` rows, `d_ids` the draft tokens and
                // `d_params` eight parameters; `d_out_toks` holds six tokens and `d_out_cnt` one
                // count. Null draft logits select one-hot drafts.
                unsafe {
                    ffi::ds_dspark_reject_sample_k_f32(
                        d_det.as_ptr(),
                        std::ptr::null(),
                        d_ids.as_ptr(),
                        d_params.as_ptr(),
                        d_out_toks.as_mut_ptr(),
                        d_out_cnt.as_mut_ptr(),
                        5,
                        i32_of(vocab),
                        stream.raw(),
                    )
                },
                "ds_dspark_reject_sample_k_f32 all-accept",
            )
            .unwrap();
            stream.sync().unwrap();
            assert_eq!(d_out_cnt.as_slice()[0], 6, "vocab={vocab}: all 5 drafts + bonus must emit");
            assert_eq!(&d_out_toks.as_slice()[..6], &[7, 7, 7, 7, 7, 7]);
        }
    }

    #[test]
    fn test_dspark_reject_one_f32_preserves_target_distribution_both_modes() {
        let _guard = REJECT_TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let dev = RigCluster::init().expect("initialize RTX 3090 rig");
        let stream = dev.create_stream().expect("stream");
        let mut rng: u64 = 0xABCD_EF01_2345_6789u64;
        let mut next_u = || -> f32 {
            rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            size_f32(usize::try_from(z >> 40).unwrap()) / size_f32(1 << 24)
        };

        for &vocab in &[1024usize, 129_280usize] {
            let p_true = [0.60f64, 0.25, 0.15];
            let q_true = [0.20f64, 0.50, 0.30];
            let mut h_target = vec![-40.0f32; vocab];
            let mut h_draft = vec![-40.0f32; vocab];
            for i in 0..3 {
                h_target[i] = f64_to_f32(p_true[i].ln());
                h_draft[i] = f64_to_f32(q_true[i].ln());
            }
            let d_target = DeviceBuf::from_slice(&h_target, &stream).unwrap();
            let d_draft = DeviceBuf::from_slice(&h_draft, &stream).unwrap();
            let mut d_id = PinnedHostBuf::<u32>::alloc(1).unwrap();
            let mut d_params = PinnedHostBuf::<f32>::alloc(8).unwrap();
            let mut d_tok = PinnedHostBuf::<u32>::alloc(1).unwrap();
            let mut d_acc = PinnedHostBuf::<u32>::alloc(1).unwrap();

            for &one_hot in &[false, true] {
                let mut counts = [0usize; 3];
                let n_trials = 1500usize;
                for trial in 0..n_trials {
                    let x = if one_hot {
                        1u32
                    } else {
                        let u = f64::from(next_u());
                        if u < q_true[0] {
                            0
                        } else if u < q_true[0] + q_true[1] {
                            1
                        } else {
                            2
                        }
                    };
                    d_id.as_mut_slice()[0] = x;
                    let p = d_params.as_mut_slice();
                    p[0] = 1.0;
                    p[1] = 1.0;
                    p[2] = next_u();
                    p[7] = next_u();
                    std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
                    check_cuda(
                        // SAFETY: `d_target` holds one target `vocab` row and `d_draft` one draft
                        // row (null selects a one-hot draft); `d_id`, `d_tok` and `d_acc` hold one
                        // value each and `d_params` the sampling parameters. Slot -1 means no saved
                        // draft metadata.
                        unsafe {
                            ffi::ds_dspark_reject_one_f32(
                                d_target.as_ptr(),
                                if one_hot { std::ptr::null() } else { d_draft.as_ptr() },
                                d_id.as_ptr(),
                                d_params.as_ptr(),
                                d_tok.as_mut_ptr(),
                                d_acc.as_mut_ptr(),
                                -1,
                                i32_of(vocab),
                                stream.raw(),
                            )
                        },
                        "ds_dspark_reject_one_f32",
                    )
                    .unwrap();
                    stream.sync().unwrap();
                    let tok = usize::try_from(d_tok.as_slice()[0]).unwrap();
                    let acc = d_acc.as_slice()[0];
                    assert!(acc <= 1);
                    if acc == 1 {
                        assert_eq!(
                            tok, usize::try_from(x).unwrap(),
                            "vocab={vocab} one_hot={one_hot} trial={trial} acc={acc}"
                        );
                    }
                    assert!(tok < 3, "vocab={vocab} one_hot={one_hot}: out of support {tok}");
                    counts[tok] += 1;
                }
                for i in 0..3 {
                    let emp = f64_of(counts[i]) / f64_of(n_trials);
                    assert!(
                        (emp - p_true[i]).abs() < 0.04,
                        "vocab={vocab} one_hot={one_hot} tok={i}: emp={emp:.4} vs {:.4} ({counts:?})",
                        p_true[i]
                    );
                }
            }
        }
    }

    #[test]
    fn test_gguf_mxfp4_dspark_moe_matches_cpu_reference() {
        const M: usize = 5;
        const TOP_K: usize = 3;
        const HIDDEN: usize = 512;
        const INTER: usize = 256;
        const N_EXP: usize = 8;
        const LIMIT: f32 = 7.0;
        const SCALE: f32 = 2.5;
        let rig = RigCluster::init().expect("initialize RTX 3090 rig");
        rig.set_device(0).unwrap();
        let stream = rig.create_stream().unwrap();

        let specs = [(INTER, HIDDEN), (HIDDEN, INTER), (INTER, HIDDEN)];
        let matrices: Vec<[_; 3]> = (0..N_EXP)
            .map(|e| {
                std::array::from_fn(|role| {
                    let (n, k) = specs[role];
                    gguf_test_matrix(DsGgufType::MXFP4, n, k, e * 3 + role + 1)
                })
            })
            .collect();
        let vram: Vec<[_; 3]> = matrices
            .iter()
            .map(|mats| {
                mats.each_ref()
                    .map(|(packed, _)| DeviceBuf::from_slice(packed, &stream).unwrap())
            })
            .collect();
        let experts: Vec<GgufExpert<'_>> = vram
            .iter()
            .map(|[w1, w2, w3]| GgufExpert {
                w1: GgufExpertWeight::Device(DsGgufType::MXFP4, w1),
                w2: GgufExpertWeight::Device(DsGgufType::MXFP4, w2),
                w3: GgufExpertWeight::Device(DsGgufType::MXFP4, w3),
            })
            .collect();
        let table = GgufExpertTable::new(&experts, HIDDEN, INTER, &stream).unwrap();
        let input: Vec<u16> = gguf_test_input(M * HIDDEN)
            .into_iter()
            .map(|x| gguf_test_bf16(gguf_test_float(x) * 4.0))
            .collect();
        // Mix of shared experts (count=5, 3, 2) and singleton experts (count=1).
        let ids: [i32; M * TOP_K] = [0, 1, 2, 0, 1, 3, 0, 2, 4, 0, 1, 5, 0, 6, 7];
        let routing: [f32; M * TOP_K] = [
            0.5, 0.3, 0.2, 0.4, 0.35, 0.25, 0.6, 0.2, 0.2, 0.45, 0.35, 0.2, 0.5, 0.25, 0.25,
        ];
        let x_dev = DeviceBuf::from_slice(&input, &stream).unwrap();
        let ids_dev = DeviceBuf::from_slice(&ids, &stream).unwrap();
        let routing_dev = DeviceBuf::from_slice(&routing, &stream).unwrap();
        let mut scratch = DeviceBuf::<u16>::alloc(M * TOP_K * INTER).unwrap();
        let mut output = DeviceBuf::<f32>::alloc(M * HIDDEN).unwrap();
        // SAFETY: This query only uses scalar dimensions.
        let plan_elems = unsafe { ffi::ds_gguf_moe_route_plan_elems(i32_of(M), i32_of(TOP_K), i32_of(N_EXP)) };
        assert!(plan_elems > 0);
        let mut plan = DeviceBuf::<i32>::alloc(plan_elems).unwrap();
        let mut partials = DeviceBuf::<f32>::alloc(M * TOP_K * HIDDEN).unwrap();

        // SAFETY: The buffers above hold `M` input rows, `M * TOP_K` routes and weights, `M * TOP_K
        // * INTER` scratch, `M * HIDDEN` outputs, a `plan_elems` route plan and `M * TOP_K *
        // HIDDEN` partials; `table` describes `N_EXP` MXFP4 experts.
        let status = unsafe {
            ffi::ds_gguf_moe_routed_forward_typed(
                x_dev.as_ptr(),
                ids_dev.as_ptr(),
                routing_dev.as_ptr(),
                table.entries.as_ptr(),
                scratch.as_mut_ptr(),
                output.as_mut_ptr(),
                i32_of(M),
                i32_of(TOP_K),
                i32_of(HIDDEN),
                i32_of(INTER),
                LIMIT,
                SCALE,
                1,
                i32_of(N_EXP),
                DsGgufType::MXFP4.abi_code(),
                DsGgufType::MXFP4.abi_code(),
                plan.as_mut_ptr(),
                partials.as_mut_ptr(),
                stream.raw(),
            )
        };
        check_cuda(status, "ds_gguf_moe_routed_forward_typed mxfp4").unwrap();
        let mut got = vec![0.0f32; M * HIDDEN];
        output.copy_to_host(&mut got, &stream).unwrap();

        let mut expected = vec![0.0f32; M * HIDDEN];
        for token in 0..M {
            let x = &input[token * HIDDEN..(token + 1) * HIDDEN];
            for slot in 0..TOP_K {
                let route = token * TOP_K + slot;
                let eid = usize::try_from(ids[route]).unwrap();
                let mut act = vec![0u16; INTER];
                for row in 0..INTER {
                    let g = gguf_cpu_dot(x, &matrices[eid][0].1[row * HIDDEN..(row + 1) * HIDDEN])
                        .min(LIMIT);
                    let u = gguf_cpu_dot(x, &matrices[eid][2].1[row * HIDDEN..(row + 1) * HIDDEN])
                        .clamp(-LIMIT, LIMIT);
                    act[row] = gguf_test_bf16((g / (1.0 + (-g).exp())) * u);
                }
                let w = routing[route] * SCALE;
                for row in 0..HIDDEN {
                    let d = gguf_cpu_dot(&act, &matrices[eid][1].1[row * INTER..(row + 1) * INTER]);
                    expected[token * HIDDEN + row] += w * d;
                }
            }
        }
        let max_err = gguf_max_abs(&got, &expected);
        assert!(
            max_err <= 2.0e-3,
            "MXFP4 DSpark MoE max_err={max_err} exceeds tolerance"
        );
    }

    /// Timing probe for the Maya-S dense `Q8_0` decode projections at their real shapes.
    ///
    /// Run alone on an idle GPU (ignored by default), optionally under Nsight Compute. Prints one
    /// `DENSE_Q8_PROBE` line per shape and row count with the mean time and weight bandwidth.
    #[test]
    #[ignore = "GPU timing probe; run explicitly on an idle RTX 3090"]
    fn gguf_q8_0_decode_dense_probe() {
        const COPIES: usize = 3;
        const ITERS: usize = 60;
        let rig = RigCluster::init().expect("initialize RTX 3090 rig");
        rig.set_device(0).unwrap();
        let stream = rig.create_stream().unwrap();
        let rows_env = std::env::var("DS_PROBE_ROWS").unwrap_or_else(|_| "1,2".to_owned());
        let rows_list: Vec<usize> = rows_env.split(',').map(|s| s.trim().parse().unwrap()).collect();
        // (name, n, k): attn_q_b, attn_output_b, shared gate/up, shared down, attn_q_a.
        for (name, n, k) in [("q_b", 32768usize, 1280usize), ("o_b", 5120, 8192), ("shexp_gate", 2304, 5120),
                             ("shexp_down", 5120, 2304), ("q_a", 1280, 5120)] {
            let bytes = n * k / 32 * 34;
            let mut host = vec![0u8; bytes];
            for (b, block) in host.as_chunks_mut::<34>().0.iter_mut().enumerate() {
                block[0] = 0x10;
                block[1] = 0x18;
                for (j, q) in block[2..].iter_mut().enumerate() {
                    *q = u8::try_from((b * 13 + j * 7) & 0xff).unwrap();
                }
            }
            let copies: Vec<DeviceBuf<u8>> = (0..COPIES).map(|_| DeviceBuf::from_slice(&host, &stream).unwrap()).collect();
            let x = DeviceBuf::from_slice(&gguf_test_input(8 * k), &stream).unwrap();
            let mut y = DeviceBuf::<u16>::alloc(8 * n).unwrap();
            for &m in &rows_list {
                let mut run = |i: usize| {
                    check_cuda(
                        // SAFETY: `x` holds 8 rows of `k` inputs, `y` 8 rows of `n` outputs, and each
                        // copy holds the `n * k` Q8_0 weights; `m <= 8`.
                        unsafe {
                            ffi::ds_gguf_gemv_bf16(
                                DsGgufType::Q8_0.abi_code(), x.as_ptr(), copies[i % COPIES].as_ptr(),
                                y.as_mut_ptr(), i32_of(m), i32_of(n), i32_of(k), stream.raw(),
                            )
                        },
                        "probe q8_0 gemv",
                    )
                    .unwrap();
                };
                for i in 0..4 {
                    run(i);
                }
                stream.sync().unwrap();
                let t = std::time::Instant::now();
                for i in 0..ITERS {
                    run(i);
                }
                stream.sync().unwrap();
                let us = t.elapsed().as_secs_f64() * 1e6 / f64::from(i32_of(ITERS));
                eprintln!(
                    "DENSE_Q8_PROBE {name} n={n} k={k} m={m} us_per_call={us:.1} weight_GBps={:.0}",
                    f64::from(i32_of(bytes)) / us / 1e3
                );
            }
        }
    }

    /// Timing probe for the Maya-S decode expert kernels with every expert in VRAM.
    ///
    /// Run alone on an idle GPU (it is ignored by default), optionally under
    /// `ncu --launch-skip 3 --launch-count 1`. Prints one `VRAM_EXPERT_PROBE` line per
    /// format pair and row count with the mean time per call and the achieved weight
    /// bandwidth over the distinct experts read.
    #[test]
    #[ignore = "GPU timing probe; run explicitly on an idle RTX 3090"]
    fn gguf_iq_decode_vram_expert_probe() {
        const HIDDEN: usize = 5120;
        const INTER: usize = 2304;
        const TOP_K: usize = 6;
        const N_EXP: usize = 60;
        const BLOCKS: usize = HIDDEN * INTER / 256;
        const ITERS: usize = 60;
        let rig = RigCluster::init().expect("initialize RTX 3090 rig");
        rig.set_device(0).unwrap();
        let stream = rig.create_stream().unwrap();
        let stage_stream = rig.create_stream().unwrap();
        let ev_start = CudaEvent::new().unwrap();
        let ev_done = CudaEvent::new().unwrap();
        let rows_env = std::env::var("DS_PROBE_ROWS").unwrap_or_else(|_| "1,2".to_owned());
        let rows_list: Vec<usize> = rows_env.split(',').map(|s| s.trim().parse().unwrap()).collect();
        for (w13, w2) in [(DsGgufType::IQ2_XXS, DsGgufType::IQ3_XXS), (DsGgufType::IQ2_S, DsGgufType::IQ3_S)] {
            let gate_block = w13.block_bytes();
            let down_block = w2.block_bytes();
            let gate_bytes = BLOCKS * gate_block;
            let down_bytes = BLOCKS * down_block;
            let exp_bytes = 2 * gate_bytes + down_bytes;
            let mut host = vec![0u8; N_EXP * exp_bytes];
            for (e, expert) in host.chunks_exact_mut(exp_bytes).enumerate() {
                for (part, (offset, len, block)) in [
                    (0, gate_bytes, gate_block),
                    (gate_bytes, down_bytes, down_block),
                    (gate_bytes + down_bytes, gate_bytes, gate_block),
                ]
                .into_iter()
                .enumerate()
                {
                    for b in 0..len / block {
                        let base = offset + b * block;
                        expert[base] = 0x10;
                        expert[base + 1] = 0x18;
                        for j in 2..block {
                            expert[base + j] = u8::try_from((b * 31 + j * 17 + e * 53 + part * 7) & 0xff).unwrap();
                        }
                    }
                }
            }
            let slab = DeviceBuf::from_slice(&host, &stream).unwrap();
            drop(host);
            let table: Vec<_> = (0..N_EXP)
                .map(|e| {
                    let base = slab.as_ptr().wrapping_add(e * exp_bytes);
                    ffi::DsGgufExpertPtrs {
                        w1: base,
                        w2: base.wrapping_add(gate_bytes),
                        w3: base.wrapping_add(gate_bytes + down_bytes),
                        is_vram: 1,
                        dtype_w1: w13.abi_code(),
                        dtype_w2: w2.abi_code(),
                        dtype_w3: w13.abi_code(),
                    }
                })
                .collect();
            let table_dev = DeviceBuf::from_slice(&table, &stream).unwrap();
            let staging_bytes = 64 * 1024 * 1024usize;
            let staging = DeviceBuf::<u8>::alloc(staging_bytes).unwrap();
            let mut scratch = DeviceBuf::<u16>::alloc(8 * TOP_K * INTER).unwrap();
            let mut out = DeviceBuf::<f32>::alloc(8 * HIDDEN).unwrap();
            // SAFETY: This query only uses scalar dimensions.
            let plan_elems = unsafe { ffi::ds_gguf_moe_route_plan_elems(8, i32_of(TOP_K), i32_of(N_EXP)) };
            let mut plan = DeviceBuf::<i32>::alloc(plan_elems).unwrap();
            let mut partials = DeviceBuf::<f32>::alloc(8 * TOP_K * HIDDEN).unwrap();
            let x_dev = DeviceBuf::from_slice(&gguf_test_input(8 * HIDDEN), &stream).unwrap();
            for &m in &rows_list {
                // Each call reads m * TOP_K distinct experts; consecutive calls rotate through
                // the slab so the 6 MiB L2 holds no weights from the previous call.
                let calls: Vec<(DeviceBuf<i32>, DeviceBuf<f32>)> = (0..ITERS)
                    .map(|i| {
                        let ids: Vec<i32> = (0..m * TOP_K).map(|r| i32_of((i * m * TOP_K + r) % N_EXP)).collect();
                        let weights: Vec<f32> = (0..m * TOP_K).map(|r| 0.15 + 0.02 * size_f32(r % TOP_K)).collect();
                        (DeviceBuf::from_slice(&ids, &stream).unwrap(), DeviceBuf::from_slice(&weights, &stream).unwrap())
                    })
                    .collect();
                let (scratch_ptr, out_ptr) = (scratch.as_mut_ptr(), out.as_mut_ptr());
                let mut run = |ids: &DeviceBuf<i32>, w: &DeviceBuf<f32>| {
                    check_cuda(
                        // SAFETY: ids, weights, outputs, scratch, plan and partials are sized for
                        // up to 8 tokens; `staging` holds `staging_bytes`; no ring is passed;
                        // both streams and events are live.
                        unsafe {
                            ffi::ds_gguf_moe_routed_decode_overlapped(
                                x_dev.as_ptr(), ids.as_ptr(), w.as_ptr(), table_dev.as_ptr(),
                                scratch_ptr, out_ptr,
                                i32_of(m), i32_of(TOP_K), i32_of(HIDDEN), i32_of(INTER), 7.0, 1.0, 1,
                                i32_of(N_EXP), w13.abi_code(), w2.abi_code(),
                                plan.as_mut_ptr(), partials.as_mut_ptr(),
                                staging.as_ptr().cast_mut().cast(), staging_bytes,
                                std::ptr::null_mut(), 0,
                                stream.raw(), stage_stream.raw(), ev_start.raw(), ev_done.raw(),
                            )
                        },
                        "probe decode",
                    )
                    .unwrap();
                };
                for (ids, w) in calls.iter().take(4) {
                    run(ids, w);
                }
                stream.sync().unwrap();
                let t = std::time::Instant::now();
                for (ids, w) in &calls {
                    run(ids, w);
                }
                stream.sync().unwrap();
                let us = t.elapsed().as_secs_f64() * 1e6 / f64::from(i32_of(ITERS));
                let bytes = f64::from(i32_of(m * TOP_K * exp_bytes));
                eprintln!(
                    "VRAM_EXPERT_PROBE w13={w13:?} w2={w2:?} m={m} experts={} us_per_call={us:.1} weight_GBps={:.0}",
                    m * TOP_K,
                    bytes / us / 1e3
                );
                // Fold the output bits of eight calls into one FNV-1a hash, so two builds can
                // be compared bit for bit on the same inputs.
                let mut host_out = vec![0.0f32; m * HIDDEN];
                let mut hash = 0xcbf2_9ce4_8422_2325u64;
                for (ids, w) in calls.iter().take(8) {
                    run(ids, w);
                    out.copy_prefix_to_host(&mut host_out, &stream).unwrap();
                    for value in &host_out {
                        hash = (hash ^ u64::from(value.to_bits())).wrapping_mul(0x0100_0000_01b3);
                    }
                }
                eprintln!("VRAM_EXPERT_HASH w13={w13:?} w2={w2:?} m={m} hash={hash:016x}");
            }
        }
    }

    #[test]
    fn gguf_iq3_decode_ring_reuses_staged_experts_bit_exactly() {
        const HIDDEN: usize = 5120;
        const INTER: usize = 2304;
        const TOP_K: usize = 6;
        const N_VRAM: usize = 16;
        const N_COLD: usize = 12;
        const N_EXP: usize = N_VRAM + N_COLD;
        const BLOCKS: usize = HIDDEN * INTER / 256;
        const GATE_BYTES: usize = BLOCKS * 82; // IQ2_S
        const DOWN_BYTES: usize = BLOCKS * 110; // IQ3_S
        const EXP_BYTES: usize = 2 * GATE_BYTES + DOWN_BYTES;
        const RING_SLOTS: i32 = 2;
        let rig = RigCluster::init().expect("initialize RTX 3090 rig");
        rig.set_device(0).unwrap();
        let stream = rig.create_stream().unwrap();
        let stage_stream = rig.create_stream().unwrap();
        let ev_start = CudaEvent::new().unwrap();
        let ev_done = CudaEvent::new().unwrap();

        // Distinct contents per expert so a wrong slot mapping changes the output.
        let expert_bytes = |seed: usize| -> Vec<u8> {
            let mut out = vec![0u8; EXP_BYTES];
            for (part, (offset, len, block)) in [
                (0, GATE_BYTES, 82usize),
                (GATE_BYTES, DOWN_BYTES, 110),
                (GATE_BYTES + DOWN_BYTES, GATE_BYTES, 82),
            ]
            .into_iter()
            .enumerate()
            {
                for b in 0..len / block {
                    let base = offset + b * block;
                    out[base] = 0x10;
                    out[base + 1] = 0x18;
                    for j in 2..block {
                        out[base + j] = u8::try_from((b * 31 + j * 17 + seed * 53 + part * 7) & 0xff).unwrap();
                    }
                }
            }
            out
        };
        let vram_slab = DeviceBuf::<u8>::alloc(N_VRAM * EXP_BYTES).unwrap();
        let mut host_slab = PinnedHostBuf::<u8>::alloc(N_COLD * EXP_BYTES).unwrap();
        for e in 0..N_VRAM {
            let bytes = expert_bytes(e);
            // SAFETY: `e < N_VRAM`, so the destination is expert `e`'s `EXP_BYTES` range in
            // `vram_slab`; `bytes` holds `EXP_BYTES` pageable bytes, which CUDA stages before
            // returning.
            unsafe {
                check_cuda(
                    ffi::ds_cuda_memcpy_h2d(
                        vram_slab.as_ptr().wrapping_add(e * EXP_BYTES).cast_mut().cast(),
                        bytes.as_ptr().cast(),
                        EXP_BYTES,
                        stream.raw(),
                    ),
                    "copy vram expert",
                )
                .unwrap();
            }
            stream.sync().unwrap();
        }
        for e in 0..N_COLD {
            host_slab.as_mut_slice()[e * EXP_BYTES..(e + 1) * EXP_BYTES]
                .copy_from_slice(&expert_bytes(N_VRAM + e));
        }
        let table_host: Vec<_> = (0..N_EXP)
            .map(|e| {
                let (base, is_vram) = if e < N_VRAM {
                    (vram_slab.as_ptr().wrapping_add(e * EXP_BYTES), 1)
                } else {
                    (host_slab.as_ptr().wrapping_add((e - N_VRAM) * EXP_BYTES), 0)
                };
                ffi::DsGgufExpertPtrs {
                    w1: base,
                    w2: base.wrapping_add(GATE_BYTES),
                    w3: base.wrapping_add(GATE_BYTES + DOWN_BYTES),
                    is_vram,
                    dtype_w1: DsGgufType::IQ2_S.abi_code(),
                    dtype_w2: DsGgufType::IQ3_S.abi_code(),
                    dtype_w3: DsGgufType::IQ2_S.abi_code(),
                }
            })
            .collect();
        let table_dev = DeviceBuf::from_slice(&table_host, &stream).unwrap();
        let staging_bytes = 64 * 1024 * 1024usize;
        let staging = DeviceBuf::<u8>::alloc(staging_bytes).unwrap();
        // SAFETY: This query only uses the scalar slot count.
        let ring_bytes = unsafe { ffi::ds_gguf_decode_ring_layer_bytes(RING_SLOTS) };
        assert!(ring_bytes >= usize::try_from(RING_SLOTS).unwrap() * EXP_BYTES);
        let ring_buf = DeviceBuf::<u8>::alloc(ring_bytes).unwrap();
        // SAFETY: `ring_buf` holds `ring_bytes`, the size `ds_gguf_decode_ring_layer_bytes` reported
        // for one layer of `RING_SLOTS` slots.
        unsafe {
            check_cuda(
                ffi::ds_gguf_decode_ring_init(ring_buf.as_ptr().cast_mut().cast(), 1, RING_SLOTS, stream.raw()),
                "init ring",
            )
            .unwrap();
        }
        let mut scratch = DeviceBuf::<u16>::alloc(8 * TOP_K * INTER).unwrap();
        let mut out_ref = DeviceBuf::<f32>::alloc(8 * HIDDEN).unwrap();
        let mut out_ring = DeviceBuf::<f32>::alloc(8 * HIDDEN).unwrap();
        // SAFETY: This query only uses scalar dimensions.
        let plan_elems = unsafe { ffi::ds_gguf_moe_route_plan_elems(8, i32_of(TOP_K), i32_of(N_EXP)) };
        let mut plan = DeviceBuf::<i32>::alloc(plan_elems).unwrap();
        let mut partials = DeviceBuf::<f32>::alloc(8 * TOP_K * HIDDEN).unwrap();
        let x_dev = DeviceBuf::from_slice(&gguf_test_input(8 * HIDDEN), &stream).unwrap();

        let run = |ids_dev: &DeviceBuf<i32>, w_dev: &DeviceBuf<f32>, m: usize, out: &mut DeviceBuf<f32>,
                   scratch: &mut DeviceBuf<u16>, plan: &mut DeviceBuf<i32>, partials: &mut DeviceBuf<f32>,
                   ring_ptr: *mut c_void, slots: i32| {
            check_cuda(
                // SAFETY: Callers pass ids, weights, outputs, scratch, plan and partials sized for
                // `m` tokens; `staging` holds `staging_bytes`, `ring_ptr` is null or a ring
                // initialized for `slots` slots, and both streams and events are live.
                unsafe {
                    ffi::ds_gguf_moe_routed_decode_overlapped(
                        x_dev.as_ptr(), ids_dev.as_ptr(), w_dev.as_ptr(), table_dev.as_ptr(),
                        scratch.as_mut_ptr(), out.as_mut_ptr(),
                        i32_of(m), i32_of(TOP_K), i32_of(HIDDEN), i32_of(INTER), 7.0, 1.0, 1,
                        i32_of(N_EXP), DsGgufType::IQ2_S.abi_code(), DsGgufType::IQ3_S.abi_code(),
                        plan.as_mut_ptr(), partials.as_mut_ptr(),
                        staging.as_ptr().cast_mut().cast(), staging_bytes,
                        ring_ptr, slots,
                        stream.raw(), stage_stream.raw(), ev_start.raw(), ev_done.raw(),
                    )
                },
                "overlapped decode",
            )
            .unwrap();
        };
        // Steps cover a miss, a hit, eviction of the least recently used slot,
        // a re-miss after eviction, and M=6 overflow from the ring into the buffer.
        let cold = |i: usize| i32_of(N_VRAM + i);
        let steps: Vec<Vec<i32>> = vec![
            vec![0, 1, 2, cold(0), 4, 5],
            vec![0, cold(0), 2, 3, 4, 5],
            vec![cold(1), 1, cold(0), 3, 4, 5],
            vec![0, 1, 2, cold(2), 4, 5],
            vec![cold(1), 1, 2, 3, 4, 5],
            vec![0, cold(0), 2, 3, 4, 5],
            (0..36).map(|r| if r % 5 == 0 { cold(3 + (r / 5) % 8) } else { i32_of(r % N_VRAM) }).collect(),
            vec![0, cold(0), cold(1), cold(3), 4, 5, 6, 7, cold(4), 9, 10, 11],
        ];
        for (step, ids) in steps.iter().enumerate() {
            let m = ids.len() / TOP_K;
            let weights: Vec<f32> = (0..ids.len()).map(|r| 0.15 + 0.02 * size_f32(r % TOP_K)).collect();
            let ids_dev = DeviceBuf::from_slice(ids, &stream).unwrap();
            let w_dev = DeviceBuf::from_slice(&weights, &stream).unwrap();
            run(&ids_dev, &w_dev, m, &mut out_ref, &mut scratch, &mut plan, &mut partials,
                std::ptr::null_mut(), 0);
            run(&ids_dev, &w_dev, m, &mut out_ring, &mut scratch, &mut plan, &mut partials,
                ring_buf.as_ptr().cast_mut().cast(), RING_SLOTS);
            stream.sync().unwrap();
            let mut a = vec![0.0f32; 8 * HIDDEN];
            let mut b = vec![0.0f32; 8 * HIDDEN];
            out_ref.copy_to_host(&mut a, &stream).unwrap();
            out_ring.copy_to_host(&mut b, &stream).unwrap();
            let n = m * HIDDEN;
            assert!(
                a[..n].iter().zip(&b[..n]).all(|(x, y)| x.to_bits() == y.to_bits()),
                "ring output differs at step {step} (M={m}): max_diff={}",
                gguf_max_abs(&a[..n], &b[..n])
            );
        }

        // Repeated single-row cold expert: every call after the first is a ring hit.
        let ids = vec![0, 1, cold(5), 3, 4, 5];
        let weights: Vec<f32> = (0..TOP_K).map(|r| 0.15 + 0.02 * size_f32(r)).collect();
        let ids_dev = DeviceBuf::from_slice(&ids, &stream).unwrap();
        let w_dev = DeviceBuf::from_slice(&weights, &stream).unwrap();
        let mut time = |ring_ptr: *mut c_void, slots: i32| {
            run(&ids_dev, &w_dev, 1, &mut out_ring, &mut scratch, &mut plan, &mut partials, ring_ptr, slots);
            stream.sync().unwrap();
            let t = std::time::Instant::now();
            for _ in 0..20 {
                run(&ids_dev, &w_dev, 1, &mut out_ring, &mut scratch, &mut plan, &mut partials, ring_ptr, slots);
            }
            stream.sync().unwrap();
            t.elapsed().as_secs_f64() * 1e6 / 20.0
        };
        let no_ring_us = time(std::ptr::null_mut(), 0);
        let ring_us = time(ring_buf.as_ptr().cast_mut().cast(), RING_SLOTS);
        eprintln!("MAYA_S_RING M=1 repeated cold=1: no_ring={no_ring_us:.1}us ring_hit={ring_us:.1}us speedup={:.2}x", no_ring_us / ring_us);
    }

    #[test]
    fn gguf_iq3_decode_overlapped_matches_sequential_and_measures_speedup() {
        const HIDDEN: usize = 5120;
        const INTER: usize = 2304;
        const TOP_K: usize = 6;
        const N_VRAM: usize = 24;
        const N_COLD: usize = 8;
        const N_EXP: usize = N_VRAM + N_COLD;
        const BLOCKS: usize = HIDDEN * INTER / 256;
        const GATE_BYTES: usize = BLOCKS * 82; // IQ2_S
        const DOWN_BYTES: usize = BLOCKS * 110; // IQ3_S
        const LIMIT: f32 = 7.0;
        let rig = RigCluster::init().expect("initialize RTX 3090 rig");
        rig.set_device(0).unwrap();
        let stream = rig.create_stream().unwrap();
        let stage_stream = rig.create_stream().unwrap();
        let ev_start = CudaEvent::new().unwrap();
        let ev_done = CudaEvent::new().unwrap();

        // Deterministic valid IQ2_S / IQ3_S raw bytes (small fp16 scales).
        let make_block_bytes = |n_blocks: usize, block_sz: usize, seed: u8| -> Vec<u8> {
            let mut out = vec![0u8; n_blocks * block_sz];
            for b in 0..n_blocks {
                let base = b * block_sz;
                // fp16 d = ~0.004 (0x1810)
                out[base] = 0x10;
                out[base + 1] = 0x18;
                for j in 2..block_sz {
                    out[base + j] = u8::try_from((b.wrapping_mul(31) + j.wrapping_mul(17) + usize::from(seed)) & 0xff).unwrap();
                }
            }
            out
        };
        let gate_proto = make_block_bytes(BLOCKS, 82, 3);
        let up_proto = make_block_bytes(BLOCKS, 82, 11);
        let down_proto = make_block_bytes(BLOCKS, 110, 29);

        // Allocate N_VRAM experts in device memory and N_COLD in pinned host memory.
        let exp_bytes = 2 * GATE_BYTES + DOWN_BYTES;
        let vram_slab = DeviceBuf::<u8>::alloc(N_VRAM * exp_bytes).unwrap();
        let mut host_slab = PinnedHostBuf::<u8>::alloc(N_COLD * exp_bytes).unwrap();
        for e in 0..N_VRAM {
            let base = e * exp_bytes;
            check_cuda(
                // SAFETY: The destination is the `GATE_BYTES` gate range of expert `e` inside
                // `vram_slab` (`e < N_VRAM`), and `gate_proto` holds `GATE_BYTES` pageable bytes,
                // which CUDA stages before returning.
                unsafe {
                    ffi::ds_cuda_memcpy_h2d(
                        vram_slab.as_ptr().wrapping_add(base).cast_mut().cast(),
                        gate_proto.as_ptr().cast(),
                        GATE_BYTES,
                        stream.raw(),
                    )
                },
                "copy vram w1",
            )
            .unwrap();
            check_cuda(
                // SAFETY: The destination is the `DOWN_BYTES` down range of expert `e` inside
                // `vram_slab` (`e < N_VRAM`), and `down_proto` holds `DOWN_BYTES` pageable bytes,
                // which CUDA stages before returning.
                unsafe {
                    ffi::ds_cuda_memcpy_h2d(
                        vram_slab.as_ptr().wrapping_add(base + GATE_BYTES).cast_mut().cast(),
                        down_proto.as_ptr().cast(),
                        DOWN_BYTES,
                        stream.raw(),
                    )
                },
                "copy vram w2",
            )
            .unwrap();
            check_cuda(
                // SAFETY: The destination is the `GATE_BYTES` up range of expert `e` inside
                // `vram_slab` (`e < N_VRAM`), and `up_proto` holds `GATE_BYTES` pageable bytes,
                // which CUDA stages before returning.
                unsafe {
                    ffi::ds_cuda_memcpy_h2d(
                        vram_slab.as_ptr().wrapping_add(base + GATE_BYTES + DOWN_BYTES).cast_mut().cast(),
                        up_proto.as_ptr().cast(),
                        GATE_BYTES,
                        stream.raw(),
                    )
                },
                "copy vram w3",
            )
            .unwrap();
        }
        stream.sync().unwrap();
        for e in 0..N_COLD {
            let base = e * exp_bytes;
            host_slab.as_mut_slice()[base..base + GATE_BYTES].copy_from_slice(&gate_proto);
            host_slab.as_mut_slice()[base + GATE_BYTES..base + GATE_BYTES + DOWN_BYTES].copy_from_slice(&down_proto);
            host_slab.as_mut_slice()[base + GATE_BYTES + DOWN_BYTES..base + exp_bytes].copy_from_slice(&up_proto);
        }

        let mut table_host = Vec::with_capacity(N_EXP);
        for e in 0..N_VRAM {
            let base = vram_slab.as_ptr().wrapping_add(e * exp_bytes);
            table_host.push(ffi::DsGgufExpertPtrs {
                w1: base,
                w2: base.wrapping_add(GATE_BYTES),
                w3: base.wrapping_add(GATE_BYTES + DOWN_BYTES),
                is_vram: 1,
                dtype_w1: DsGgufType::IQ2_S.abi_code(),
                dtype_w2: DsGgufType::IQ3_S.abi_code(),
                dtype_w3: DsGgufType::IQ2_S.abi_code(),
            });
        }
        for e in 0..N_COLD {
            let base = host_slab.as_ptr().wrapping_add(e * exp_bytes);
            table_host.push(ffi::DsGgufExpertPtrs {
                w1: base,
                w2: base.wrapping_add(GATE_BYTES),
                w3: base.wrapping_add(GATE_BYTES + DOWN_BYTES),
                is_vram: 0,
                dtype_w1: DsGgufType::IQ2_S.abi_code(),
                dtype_w2: DsGgufType::IQ3_S.abi_code(),
                dtype_w3: DsGgufType::IQ2_S.abi_code(),
            });
        }
        let table_dev = DeviceBuf::from_slice(&table_host, &stream).unwrap();
        let staging_bytes = 64 * 1024 * 1024usize;
        let staging = DeviceBuf::<u8>::alloc(staging_bytes).unwrap();
        let mut scratch = DeviceBuf::<u16>::alloc(8 * TOP_K * INTER).unwrap();
        let mut out_seq = DeviceBuf::<f32>::alloc(8 * HIDDEN).unwrap();
        let mut out_ovl = DeviceBuf::<f32>::alloc(8 * HIDDEN).unwrap();
        // SAFETY: This query only uses scalar dimensions.
        let plan_elems = unsafe { ffi::ds_gguf_moe_route_plan_elems(8, i32_of(TOP_K), i32_of(N_EXP)) };
        let mut plan = DeviceBuf::<i32>::alloc(plan_elems).unwrap();
        let mut partials = DeviceBuf::<f32>::alloc(8 * TOP_K * HIDDEN).unwrap();

        let input_host: Vec<u16> = gguf_test_input(8 * HIDDEN);
        let x_dev = DeviceBuf::from_slice(&input_host, &stream).unwrap();

        // Test cases: (M, cold_count) including 0 cold, 1-4 cold, and overflow (7 cold > 5 capacity).
        let cases: &[(usize, usize)] = &[
            (1, 0),
            (1, 1),
            (1, 2),
            (2, 0),
            (2, 2),
            (3, 2),
            (4, 3),
            (6, 0),
            (6, 3),
            (6, 7),
        ];
        for &(m, n_cold) in cases {
            let routes = m * TOP_K;
            let mut ids = Vec::with_capacity(routes);
            let mut weights = Vec::with_capacity(routes);
            let mut cold_placed = 0usize;
            for r in 0..routes {
                // Spread cold experts across tokens, reusing some experts for realistic grouping.
                let eid = if cold_placed < n_cold && (r % (routes / n_cold.max(1)).max(1) == 0 || routes - r <= n_cold - cold_placed) {
                    let c = N_VRAM + (cold_placed % N_COLD);
                    cold_placed += 1;
                    i32_of(c)
                } else {
                    i32_of(r % N_VRAM)
                };
                ids.push(eid);
                weights.push(0.15 + 0.02 * size_f32(r % TOP_K));
            }
            let ids_dev = DeviceBuf::from_slice(&ids, &stream).unwrap();
            let w_dev = DeviceBuf::from_slice(&weights, &stream).unwrap();

            // 1. Sequential reference
            let mut sel = table_dev.as_ptr();
            check_cuda(
                // SAFETY: The routes, table and staging buffers above match `routes` and `N_EXP`;
                // `sel` is a live local that receives the selected table pointer.
                unsafe {
                    ffi::ds_gguf_iq3_decode_table_rows(
                        ids_dev.as_ptr(), i32_of(routes), table_dev.as_ptr(),
                        staging.as_ptr().cast_mut().cast(), staging_bytes,
                        i32_of(N_EXP), DsGgufType::IQ2_S.abi_code(), DsGgufType::IQ3_S.abi_code(),
                        &raw mut sel, stream.raw(),
                    )
                },
                "seq stage",
            ).unwrap();
            check_cuda(
                // SAFETY: The buffers above match `m` tokens and `TOP_K` routes, and `sel` points
                // at a table of `N_EXP` experts staged by the previous call.
                unsafe {
                    ffi::ds_gguf_moe_routed_forward_typed(
                        x_dev.as_ptr(), ids_dev.as_ptr(), w_dev.as_ptr(), sel,
                        scratch.as_mut_ptr(), out_seq.as_mut_ptr(),
                        i32_of(m), i32_of(TOP_K), i32_of(HIDDEN), i32_of(INTER), LIMIT, 1.0, 1,
                        i32_of(N_EXP), DsGgufType::IQ2_S.abi_code(), DsGgufType::IQ3_S.abi_code(),
                        plan.as_mut_ptr(), partials.as_mut_ptr(), stream.raw(),
                    )
                },
                "seq fwd",
            ).unwrap();
            // 2. Overlapped candidate
            check_cuda(
                // SAFETY: The buffers above match `m` tokens and `TOP_K` routes, `staging` holds
                // `staging_bytes`, the ring is disabled with a null pointer, and both streams and
                // events are live.
                unsafe {
                    ffi::ds_gguf_moe_routed_decode_overlapped(
                        x_dev.as_ptr(), ids_dev.as_ptr(), w_dev.as_ptr(), table_dev.as_ptr(),
                        scratch.as_mut_ptr(), out_ovl.as_mut_ptr(),
                        i32_of(m), i32_of(TOP_K), i32_of(HIDDEN), i32_of(INTER), LIMIT, 1.0, 1,
                        i32_of(N_EXP), DsGgufType::IQ2_S.abi_code(), DsGgufType::IQ3_S.abi_code(),
                        plan.as_mut_ptr(), partials.as_mut_ptr(),
                        staging.as_ptr().cast_mut().cast(), staging_bytes,
                        std::ptr::null_mut(), 0,
                        stream.raw(), stage_stream.raw(), ev_start.raw(), ev_done.raw(),
                    )
                },
                "ovl fwd",
            ).unwrap();
            stream.sync().unwrap();
            let mut seq_h = vec![0.0f32; 8 * HIDDEN];
            let mut ovl_h = vec![0.0f32; 8 * HIDDEN];
            out_seq.copy_to_host(&mut seq_h, &stream).unwrap();
            out_ovl.copy_to_host(&mut ovl_h, &stream).unwrap();
            let max_diff = gguf_max_abs(&seq_h[..m * HIDDEN], &ovl_h[..m * HIDDEN]);
            let tol = if m >= 3 { 0.0f32 } else { 1.0e-5f32 };
            assert!(
                max_diff <= tol,
                "overlapped mismatch M={m} cold={n_cold}: max_diff={max_diff} > {tol}"
            );

            // Timed A/B (10 iterations)
            let iters = 10usize;
            stream.sync().unwrap();
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                let mut sptr = table_dev.as_ptr();
                // SAFETY: The routes, table and staging buffers above match `routes` and `N_EXP`;
                // `sptr` is a live local that receives the selected table pointer.
                unsafe {
                    ffi::ds_gguf_iq3_decode_table_rows(
                        ids_dev.as_ptr(), i32_of(routes), table_dev.as_ptr(),
                        staging.as_ptr().cast_mut().cast(), staging_bytes,
                        i32_of(N_EXP), DsGgufType::IQ2_S.abi_code(), DsGgufType::IQ3_S.abi_code(),
                        &raw mut sptr, stream.raw(),
                    );
                }
                // SAFETY: The buffers above match `m` tokens and `TOP_K` routes, and `sptr` points
                // at a table of `N_EXP` experts staged by the previous call.
                unsafe {
                    ffi::ds_gguf_moe_routed_forward_typed(
                        x_dev.as_ptr(), ids_dev.as_ptr(), w_dev.as_ptr(), sptr,
                        scratch.as_mut_ptr(), out_seq.as_mut_ptr(),
                        i32_of(m), i32_of(TOP_K), i32_of(HIDDEN), i32_of(INTER), LIMIT, 1.0, 1,
                        i32_of(N_EXP), DsGgufType::IQ2_S.abi_code(), DsGgufType::IQ3_S.abi_code(),
                        plan.as_mut_ptr(), partials.as_mut_ptr(), stream.raw(),
                    );
                }
            }
            stream.sync().unwrap();
            let seq_us = t0.elapsed().as_secs_f64() * 1e6 / f64_of(iters);

            let t1 = std::time::Instant::now();
            for _ in 0..iters {
                // SAFETY: The buffers above match `m` tokens and `TOP_K` routes, `staging` holds
                // `staging_bytes`, the ring is disabled with a null pointer, and both streams and
                // events are live.
                unsafe {
                    ffi::ds_gguf_moe_routed_decode_overlapped(
                        x_dev.as_ptr(), ids_dev.as_ptr(), w_dev.as_ptr(), table_dev.as_ptr(),
                        scratch.as_mut_ptr(), out_ovl.as_mut_ptr(),
                        i32_of(m), i32_of(TOP_K), i32_of(HIDDEN), i32_of(INTER), LIMIT, 1.0, 1,
                        i32_of(N_EXP), DsGgufType::IQ2_S.abi_code(), DsGgufType::IQ3_S.abi_code(),
                        plan.as_mut_ptr(), partials.as_mut_ptr(),
                        staging.as_ptr().cast_mut().cast(), staging_bytes,
                        std::ptr::null_mut(), 0,
                        stream.raw(), stage_stream.raw(), ev_start.raw(), ev_done.raw(),
                    );
                }
            }
            stream.sync().unwrap();
            let ovl_us = t1.elapsed().as_secs_f64() * 1e6 / f64_of(iters);
            eprintln!(
                "MAYA_S_OVL M={m} cold={n_cold}: seq={seq_us:.1}us ovl={ovl_us:.1}us speedup={:.3}x max_diff={max_diff:.2e}",
                seq_us / ovl_us
            );
        }
    }
}
