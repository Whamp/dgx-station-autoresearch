#include "ds_common.cuh"
#include "ds_kernels.h"

#include <stdio.h>
#include <string.h>

extern "C" {

int ds_cuda_init_gb300(int* out_device_id, size_t* out_free_bytes, size_t* out_total_bytes) {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count == 0) {
        return err == cudaSuccess ? -1 : static_cast<int>(err);
    }

    int chosen = -1;
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp prop;
        if (cudaGetDeviceProperties(&prop, i) != cudaSuccess) continue;
        // Strict hardware fit: ONLY bind NVIDIA GB300 (SM 10.3), NEVER RTX PRO 2000 (SM 12.0).
        if (prop.major == 10 && prop.minor == 3) {
            chosen = i;
            break;
        }
        if (strstr(prop.name, "GB300") != nullptr) {
            chosen = i;
            break;
        }
    }
    if (chosen < 0) {
        return -2; // GB300 not visible (check CUDA_VISIBLE_DEVICES / CUDA_DEVICE_MODALITY=ATS)
    }

    err = cudaSetDevice(chosen);
    if (err != cudaSuccess) return static_cast<int>(err);

    size_t free_b = 0, total_b = 0;
    err = cudaMemGetInfo(&free_b, &total_b);
    if (err != cudaSuccess) return static_cast<int>(err);

    if (out_device_id) *out_device_id = chosen;
    if (out_free_bytes) *out_free_bytes = free_b;
    if (out_total_bytes) *out_total_bytes = total_b;
    return 0;
}

int ds_cuda_mem_info(size_t* out_free_bytes, size_t* out_total_bytes) {
    return static_cast<int>(cudaMemGetInfo(out_free_bytes, out_total_bytes));
}

int ds_cuda_malloc(void** ptr, size_t bytes) {
    return static_cast<int>(cudaMalloc(ptr, bytes));
}

int ds_cuda_free(void* ptr) {
    return static_cast<int>(cudaFree(ptr));
}

int ds_cuda_malloc_uva_pinned(void** ptr, size_t bytes) {
    // Grace-Blackwell NVLink-C2C coherent pinned host memory directly addressable by SM103 kernels.
    return static_cast<int>(cudaHostAlloc(ptr, bytes, cudaHostAllocMapped));
}

int ds_cuda_free_uva_pinned(void* ptr) {
    return static_cast<int>(cudaFreeHost(ptr));
}

int ds_cuda_memcpy_h2d(void* dst, const void* src, size_t bytes, ds_stream_t stream) {
    return static_cast<int>(
        cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)));
}

int ds_cuda_memcpy_d2h(void* dst, const void* src, size_t bytes, ds_stream_t stream) {
    return static_cast<int>(
        cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(stream)));
}

int ds_cuda_memcpy_d2d(void* dst, const void* src, size_t bytes, ds_stream_t stream) {
    return static_cast<int>(
        cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(stream)));
}

int ds_cuda_memset_async(void* dst, int val, size_t bytes, ds_stream_t stream) {
    return static_cast<int>(cudaMemsetAsync(dst, val, bytes, static_cast<cudaStream_t>(stream)));
}

int ds_cuda_stream_create(ds_stream_t* out_stream) {
    cudaStream_t s = nullptr;
    cudaError_t err = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    if (err == cudaSuccess) *out_stream = static_cast<ds_stream_t>(s);
    return static_cast<int>(err);
}

int ds_cuda_stream_create_priority(ds_stream_t* out_stream, int high_priority) {
    int least = 0, greatest = 0;
    cudaDeviceGetStreamPriorityRange(&least, &greatest);
    int prio = high_priority ? greatest : least;
    cudaStream_t s = nullptr;
    cudaError_t err = cudaStreamCreateWithPriority(&s, cudaStreamNonBlocking, prio);
    if (err == cudaSuccess) *out_stream = static_cast<ds_stream_t>(s);
    return static_cast<int>(err);
}

int ds_cuda_stream_destroy(ds_stream_t stream) {
    return static_cast<int>(cudaStreamDestroy(static_cast<cudaStream_t>(stream)));
}

int ds_cuda_stream_sync(ds_stream_t stream) {
    return static_cast<int>(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
}

int ds_cuda_device_sync(void) {
    return static_cast<int>(cudaDeviceSynchronize());
}

const char* ds_cuda_last_error_str(void) {
    return cudaGetErrorString(cudaGetLastError());
}

int ds_cuda_event_create(ds_event_t* out_ev) {
    cudaEvent_t ev = nullptr;
    cudaError_t err = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
    if (err == cudaSuccess) *out_ev = static_cast<ds_event_t>(ev);
    return static_cast<int>(err);
}

int ds_cuda_event_destroy(ds_event_t ev) {
    if (!ev) return 0;
    return static_cast<int>(cudaEventDestroy(static_cast<cudaEvent_t>(ev)));
}

int ds_cuda_event_record(ds_event_t ev, ds_stream_t stream) {
    return static_cast<int>(
        cudaEventRecord(static_cast<cudaEvent_t>(ev), static_cast<cudaStream_t>(stream)));
}

int ds_cuda_stream_wait_event(ds_stream_t stream, ds_event_t ev) {
    return static_cast<int>(
        cudaStreamWaitEvent(static_cast<cudaStream_t>(stream), static_cast<cudaEvent_t>(ev), 0));
}

int ds_cuda_graph_begin_capture(ds_stream_t stream) {
    return static_cast<int>(cudaStreamBeginCapture(
        static_cast<cudaStream_t>(stream), cudaStreamCaptureModeThreadLocal));
}

int ds_cuda_graph_end_capture(ds_stream_t stream, ds_graph_exec_t* out_exec) {
    cudaGraph_t graph = nullptr;
    cudaError_t err = cudaStreamEndCapture(static_cast<cudaStream_t>(stream), &graph);
    if (err != cudaSuccess) return static_cast<int>(err);
    cudaGraphExec_t exec = nullptr;
    err = cudaGraphInstantiate(&exec, graph, 0);
    cudaGraphDestroy(graph);
    if (err != cudaSuccess) return static_cast<int>(err);
    *out_exec = static_cast<ds_graph_exec_t>(exec);
    return 0;
}

int ds_cuda_graph_launch(ds_graph_exec_t exec, ds_stream_t stream) {
    return static_cast<int>(cudaGraphLaunch(
        static_cast<cudaGraphExec_t>(exec), static_cast<cudaStream_t>(stream)));
}

int ds_cuda_graph_destroy(ds_graph_exec_t exec) {
    if (!exec) return 0;
    return static_cast<int>(cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(exec)));
}

} // extern "C"

// -----------------------------------------------------------------------------
// Kernels
// -----------------------------------------------------------------------------

__global__ void embed_expand_hc_kernel(
    const uint32_t* __restrict__ token_ids,
    const uint16_t* __restrict__ embed_weight,
    uint16_t* __restrict__ out_hc,
    int dim,
    int hc_mult) {
    int tok = blockIdx.x;
    uint32_t tid = token_ids[tok];
    const uint16_t* src = embed_weight + static_cast<size_t>(tid) * dim;
    uint16_t* dst_base = out_hc + static_cast<size_t>(tok) * hc_mult * dim;

    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        uint16_t v = src[d];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < hc_mult) {
                dst_base[c * dim + d] = v;
            }
        }
    }
}

__global__ void rmsnorm_bf16_kernel(
    const uint16_t* __restrict__ x,
    int in_stride,
    const uint16_t* __restrict__ weight,
    uint16_t* __restrict__ y,
    int dim,
    float eps) {
    int row = blockIdx.x;
    const uint4* xr4 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * in_stride);
    const uint4* wr4 = reinterpret_cast<const uint4*>(weight);
    uint4* yr4 = reinterpret_cast<uint4*>(y + static_cast<size_t>(row) * dim);
    int dim8 = dim >> 3; // 8 BF16 per uint4 (5120 / 8 = 640)

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < dim8; i += blockDim.x) {
        uint4 xv = xr4[i];
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(x2[j]);
            sum_sq = fmaf(f.x, f.x, sum_sq);
            sum_sq = fmaf(f.y, f.y, sum_sq);
        }
    }

    __shared__ float warp_sums[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0) warp_sums[warp] = sum_sq;
    __syncthreads();

    int n_warps = blockDim.x >> 5;
    float total = (threadIdx.x < n_warps) ? warp_sums[threadIdx.x] : 0.0f;
    if (warp == 0) {
        total = warp_reduce_sum(total);
        if (lane == 0) {
            warp_sums[0] = rsqrtf(total / static_cast<float>(dim) + eps);
        }
    }
    __syncthreads();

    float inv_rms = warp_sums[0];
    for (int i = threadIdx.x; i < dim8; i += blockDim.x) {
        uint4 xv = xr4[i];
        uint4 wv = wr4[i];
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        uint4 yv;
        __nv_bfloat162* y2 = reinterpret_cast<__nv_bfloat162*>(&yv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(x2[j]);
            float2 wf = __bfloat1622float2(w2[j]);
            y2[j] = __floats2bfloat162_rn(xf.x * inv_rms * wf.x, xf.y * inv_rms * wf.y);
        }
        yr4[i] = yv;
    }
}

// Parallel Split-K=8 Zero-Atomic SM103 Hyper-Connections + 16-Lane Warp-Parallel Sinkhorn-20!
// Stage 1: Grid (24 * 8 = 192, n_tokens) saturates all 160 SM103 SMs even at B=1!
static constexpr int HC_K_SPLITS = 8;
static float* g_hc_partials = nullptr;
static constexpr size_t HC_PARTIALS_CAP = 64ULL * 24ULL * HC_K_SPLITS;

static inline float* get_hc_partials() {
    if (!g_hc_partials) {
        cudaMalloc(&g_hc_partials, HC_PARTIALS_CAP * sizeof(float));
    }
    return g_hc_partials;
}

__global__ void hc_mixes_dot_splitk_kernel(
    const uint16_t* __restrict__ x_hc, // [N, hc_dim]
    const float* __restrict__ hc_fn,   // [24, hc_dim]
    float* __restrict__ partials,      // [N, 24, HC_K_SPLITS]
    int hc_dim,
    int hc_mult) {
    int row = blockIdx.x / HC_K_SPLITS;
    int split = blockIdx.x % HC_K_SPLITS;
    int tok = blockIdx.y;
    int mix_hc = (2 + hc_mult) * hc_mult;
    if (row >= mix_hc) return;

    int hc_dim8 = hc_dim >> 3;
    int chunk = (hc_dim8 + HC_K_SPLITS - 1) / HC_K_SPLITS;
    int start = split * chunk;
    int end = min(start + chunk, hc_dim8);

    const uint4* x4 = reinterpret_cast<const uint4*>(x_hc + static_cast<size_t>(tok) * hc_dim);
    const float4* fn4 = reinterpret_cast<const float4*>(hc_fn + static_cast<size_t>(row) * hc_dim);

    float acc = 0.0f;
    for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
        uint4 xv = __ldg(x4 + i);
        float4 f0 = fn4[i * 2];
        float4 f1 = fn4[i * 2 + 1];
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
        float2 a0 = __bfloat1622float2(x2[0]);
        float2 a1 = __bfloat1622float2(x2[1]);
        float2 a2 = __bfloat1622float2(x2[2]);
        float2 a3 = __bfloat1622float2(x2[3]);
        acc = fmaf(a0.x, f0.x, acc);
        acc = fmaf(a0.y, f0.y, acc);
        acc = fmaf(a1.x, f0.z, acc);
        acc = fmaf(a1.y, f0.w, acc);
        acc = fmaf(a2.x, f1.x, acc);
        acc = fmaf(a2.y, f1.y, acc);
        acc = fmaf(a3.x, f1.z, acc);
        acc = fmaf(a3.y, f1.w, acc);
    }

    __shared__ float s_warp[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    acc = warp_reduce_sum(acc);
    if (lane == 0) s_warp[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        int n_warps = blockDim.x >> 5;
        float tot = (lane < n_warps) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) {
            partials[(static_cast<size_t>(tok) * mix_hc + row) * HC_K_SPLITS + split] = tot;
        }
    }
}

// Stage 2: Parallel rsqrt(mean(x_hc^2) + eps) + 16-Lane Warp-Shuffle Sinkhorn-20 (<0.2 us!)
__global__ void hc_sinkhorn_finalize_kernel(
    const uint16_t* __restrict__ x_hc,
    const float* __restrict__ partials,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ out_pre,
    float* __restrict__ out_post,
    float* __restrict__ out_comb,
    int hc_dim,
    int hc_mult,
    int sinkhorn_iters,
    float norm_eps,
    float hc_eps) {
    int tok = blockIdx.x;
    int mix_hc = (2 + hc_mult) * hc_mult;
    const uint4* x4 = reinterpret_cast<const uint4*>(x_hc + static_cast<size_t>(tok) * hc_dim);
    int hc_dim8 = hc_dim >> 3;

    float sq = 0.0f;
    for (int i = threadIdx.x; i < hc_dim8; i += blockDim.x) {
        uint4 xv = x4[i];
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(x2[j]);
            sq = fmaf(f.x, f.x, sq);
            sq = fmaf(f.y, f.y, sq);
        }
    }

    __shared__ float s_warp[8];
    __shared__ float s_mixes[24];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    sq = warp_reduce_sum(sq);
    if (lane == 0) s_warp[warp] = sq;
    if (threadIdx.x < mix_hc) {
        const float* pr = partials + (static_cast<size_t>(tok) * mix_hc + threadIdx.x) * HC_K_SPLITS;
        float s = 0.0f;
#pragma unroll
        for (int sp = 0; sp < HC_K_SPLITS; ++sp) s += pr[sp];
        s_mixes[threadIdx.x] = s;
    }
    __syncthreads();

    if (warp == 0) {
        int n_warps = blockDim.x >> 5;
        float tot = (lane < n_warps) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        float rsqrt_val = __shfl_sync(0xFFFFFFFFu, rsqrtf(tot / static_cast<float>(hc_dim) + norm_eps), 0);

        float sc0 = hc_scale[0];
        float sc1 = hc_scale[1];
        float sc2 = hc_scale[2];

        // Lanes 0..3 compute pre; lanes 4..7 compute post
        if (lane < 4) {
            float p = s_mixes[lane] * rsqrt_val * sc0 + hc_base[lane];
            out_pre[static_cast<size_t>(tok) * hc_mult + lane] = 1.0f / (1.0f + expf(-p)) + hc_eps;
        } else if (lane < 8) {
            int j = lane - 4;
            float q = s_mixes[4 + j] * rsqrt_val * sc1 + hc_base[4 + j];
            out_post[static_cast<size_t>(tok) * hc_mult + j] = 2.0f / (1.0f + expf(-q));
        }

        // Lanes 0..15 execute 4x4 Sinkhorn-20 completely in parallel via warp butterfly shuffles!
        // j = lane >> 2 (row 0..3), k = lane & 3 (col 0..3)
        float val = (lane < 16) ? (s_mixes[8 + lane] * rsqrt_val * sc2 + hc_base[8 + lane]) : 0.0f;

        // Initial row softmax + eps
        float rmax = val;
        rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
        rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
        val = expf(val - rmax);
        float rsum = val;
        rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
        rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
        val = val / rsum + hc_eps;

        // First column normalization (bits 2,3 = xor 4, 8)
        float csum = val;
        csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 4);
        csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 8);
        val *= __frcp_rn(csum + hc_eps);

        // Remaining (sinkhorn_iters - 1) row + col normalizations
        for (int it = 1; it < sinkhorn_iters; ++it) {
            float rs = val;
            rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 1);
            rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 2);
            val *= __frcp_rn(rs + hc_eps);

            float cs = val;
            cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 4);
            cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 8);
            val *= __frcp_rn(cs + hc_eps);
        }

        if (lane < 16) {
            out_comb[static_cast<size_t>(tok) * 16 + lane] = val;
        }
    }
}

// Fused hc_pre + RMSNorm in 1 kernel!
// Reads x_hc [N, 4, D] once, collapses into registers (holding 20 floats/thread across 256 threads
// for D=5120 -> 20 elements/thread = 10 bf162s!), computes sum_sq, normalizes * weight -> out_norm!
extern "C" __half* ds_moe_get_a_f16_ptr();
extern "C" void ds_cublaslt_get_main_act_ptrs(uint8_t** out_fp8, uint8_t** out_sf);

__device__ __forceinline__ float2 nr_fma_f32x2(float2 a, float2 b, float2 c) {
    uint64_t da = *reinterpret_cast<const uint64_t*>(&a);
    uint64_t db = *reinterpret_cast<const uint64_t*>(&b);
    uint64_t dc = *reinterpret_cast<const uint64_t*>(&c);
    uint64_t dd;
    asm("fma.rn.f32x2 %0, %1, %2, %3;" : "=l"(dd) : "l"(da), "l"(db), "l"(dc));
    return *reinterpret_cast<const float2*>(&dd);
}

__device__ __forceinline__ float2 nr_mul_f32x2(float2 a, float2 b) {
    uint64_t da = *reinterpret_cast<const uint64_t*>(&a);
    uint64_t db = *reinterpret_cast<const uint64_t*>(&b);
    uint64_t dd;
    asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(dd) : "l"(da), "l"(db));
    return *reinterpret_cast<const float2*>(&dd);
}

__device__ __forceinline__ size_t nr_swizzle_sf_idx(int r, int c, int padded_cols) {
    int rb = r >> 7;
    int cb = c >> 2;
    int r_in = r & 127;
    int c_in = c & 3;
    int r32 = r_in & 31;
    int r4 = r_in >> 5;
    size_t tile_idx = static_cast<size_t>(rb) * (padded_cols >> 2) + cb;
    return tile_idx * 512 + r32 * 16 + r4 * 4 + c_in;
}

__device__ __forceinline__ void emit_mxfp8_quad_8(
    const __nv_bfloat162* ob2,
    uint8_t* out_fp8,
    uint8_t* out_sf,
    int tok,
    int tid) {
    float2 qf[4];
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        qf[j] = __bfloat1622float2(ob2[j]);
        amax = fmaxf(amax, fmaxf(fabsf(qf[j].x), fabsf(qf[j].y)));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, 1e-4f);
    float scaled = amax * (1.0f / 448.0f);
    uint32_t bits = __float_as_uint(scaled);
    int exp_unbiased = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    if ((bits & 0x7FFFFFu) != 0) exp_unbiased += 1;
    int ue8m0_i = exp_unbiased + 127;
    if (ue8m0_i < 1) ue8m0_i = 1;
    if (ue8m0_i > 254) ue8m0_i = 254;
    uint8_t ue8m0 = static_cast<uint8_t>(ue8m0_i);
    float inv_scale = __uint_as_float(static_cast<uint32_t>(254 - ue8m0) << 23);

    uint2 packed;
    uint8_t* pb = reinterpret_cast<uint8_t*>(&packed);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float vx = fminf(fmaxf(qf[j].x * inv_scale, -448.0f), 448.0f);
        float vy = fminf(fmaxf(qf[j].y * inv_scale, -448.0f), 448.0f);
        __nv_fp8_e4m3 qx(vx), qy(vy);
        pb[j * 2 + 0] = qx.__x;
        pb[j * 2 + 1] = qy.__x;
    }
    reinterpret_cast<uint2*>(out_fp8 + static_cast<size_t>(tok) * 5120)[tid] = packed;
    if ((tid & 3) == 0) {
        out_sf[nr_swizzle_sf_idx(tok, tid >> 2, 160)] = ue8m0;
    }
}

// 1-pass zero-loop 640-thread uint4 hc_pre + RMSNorm for dim=5120 (1 uint4/thread -> 0B stack frame!)
template <bool WRITE_F16, bool WRITE_MXFP8 = false>
__global__ void hc_pre_rmsnorm_5120_kernel(
    const uint16_t* __restrict__ x_hc,
    const float* __restrict__ pre_mix,
    const uint16_t* __restrict__ weight,
    uint16_t* __restrict__ out_norm,
    __half* __restrict__ out_f16,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sf,
    float eps) {
    int tok = blockIdx.x;
    int tid = threadIdx.x; // 0..639 (640 * 8 = 5120)
    const uint4* x4 = reinterpret_cast<const uint4*>(x_hc + static_cast<size_t>(tok) * 4 * 5120);
    const float* pm = pre_mix + static_cast<size_t>(tok) * 4;
    const uint4* w4 = reinterpret_cast<const uint4*>(weight);
    uint4* dst4 = reinterpret_cast<uint4*>(out_norm + static_cast<size_t>(tok) * 5120);

    float2 p0 = make_float2(pm[0], pm[0]), p1 = make_float2(pm[1], pm[1]);
    float2 p2 = make_float2(pm[2], pm[2]), p3 = make_float2(pm[3], pm[3]);
    uint4 u0 = __ldg(x4 + tid);
    uint4 u1 = __ldg(x4 + 640 + tid);
    uint4 u2 = __ldg(x4 + 1280 + tid);
    uint4 u3 = __ldg(x4 + 1920 + tid);
    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u2);
    const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&u3);

    float2 vals[4];
    float2 sq2 = make_float2(0.0f, 0.0f);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 a = nr_fma_f32x2(
            p3, __bfloat1622float2(b3[j]),
            nr_fma_f32x2(
                p2, __bfloat1622float2(b2[j]),
                nr_fma_f32x2(
                    p1, __bfloat1622float2(b1[j]),
                    nr_mul_f32x2(p0, __bfloat1622float2(b0[j])))));
        vals[j] = a;
        sq2 = nr_fma_f32x2(a, a, sq2);
    }
    float sum_sq = sq2.x + sq2.y;

    __shared__ float s_warp[20];
    int lane = tid & 31;
    int warp = tid >> 5;
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0) s_warp[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 20) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_warp[0] = rsqrtf(tot * (1.0f / 5120.0f) + eps);
    }
    __syncthreads();

    float inv_rms = s_warp[0];
    uint4 wv = __ldg(w4 + tid);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
    uint4 ob, of16;
    __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&ob);
    __half2* oh2 = reinterpret_cast<__half2*>(&of16);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 wf = __bfloat1622float2(wb[j]);
        float ox = vals[j].x * inv_rms * wf.x;
        float oy = vals[j].y * inv_rms * wf.y;
        ob2[j] = __floats2bfloat162_rn(ox, oy);
        if constexpr (WRITE_F16) oh2[j] = __floats2half2_rn(ox, oy);
    }
    dst4[tid] = ob;
    if constexpr (WRITE_F16) {
        reinterpret_cast<uint4*>(out_f16 + static_cast<size_t>(tok) * 5120)[tid] = of16;
    }
    if constexpr (WRITE_MXFP8) {
        emit_mxfp8_quad_8(ob2, out_fp8, out_sf, tok, tid);
    }
}

// Vectorized uint4 (128-bit, 8 BF16/load) 512-thread hc_pre + RMSNorm (generic fallback)
template <bool WRITE_F16>
__global__ void hc_pre_rmsnorm_bf16_kernel(
    const uint16_t* __restrict__ x_hc,
    const float* __restrict__ pre_mix,
    const uint16_t* __restrict__ weight,
    uint16_t* __restrict__ out_norm,
    __half* __restrict__ out_f16,
    int dim,
    int hc_mult,
    float eps) {
    int tok = blockIdx.x;
    int dim8 = dim >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(x_hc + static_cast<size_t>(tok) * hc_mult * dim);
    const float* pm = pre_mix + static_cast<size_t>(tok) * hc_mult;
    const uint4* w4 = reinterpret_cast<const uint4*>(weight);
    uint4* dst4 = reinterpret_cast<uint4*>(out_norm + static_cast<size_t>(tok) * dim);

    float p0 = pm[0], p1 = pm[1], p2 = pm[2], p3 = pm[3];
    float2 vals[8];
    float sum_sq = 0.0f;
    int cnt = 0;
    for (int i = threadIdx.x; i < dim8; i += blockDim.x) {
        uint4 u0 = x4[i];
        uint4 u1 = x4[dim8 + i];
        uint4 u2 = x4[2 * dim8 + i];
        uint4 u3 = x4[3 * dim8 + i];
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u2);
        const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&u3);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 v0 = __bfloat1622float2(b0[j]);
            float2 v1 = __bfloat1622float2(b1[j]);
            float2 v2 = __bfloat1622float2(b2[j]);
            float2 v3 = __bfloat1622float2(b3[j]);
            float ax = fmaf(p3, v3.x, fmaf(p2, v2.x, fmaf(p1, v1.x, p0 * v0.x)));
            float ay = fmaf(p3, v3.y, fmaf(p2, v2.y, fmaf(p1, v1.y, p0 * v0.y)));
            vals[cnt++] = make_float2(ax, ay);
            sum_sq = fmaf(ax, ax, fmaf(ay, ay, sum_sq));
        }
    }

    __shared__ float s_warp[16];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0) s_warp[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        int nw = blockDim.x >> 5;
        float tot = (lane < nw) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_warp[0] = rsqrtf(tot / static_cast<float>(dim) + eps);
    }
    __syncthreads();

    float inv_rms = s_warp[0];
    uint4* dst_f16_4 = WRITE_F16
        ? reinterpret_cast<uint4*>(out_f16 + static_cast<size_t>(tok) * dim)
        : nullptr;
    int idx = 0;
    for (int i = threadIdx.x; i < dim8; i += blockDim.x) {
        uint4 wv = w4[i];
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        uint4 ob, of16;
        __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&ob);
        __half2* oh2 = reinterpret_cast<__half2*>(&of16);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = vals[idx++];
            float2 wf = __bfloat1622float2(wb[j]);
            float ox = f.x * inv_rms * wf.x;
            float oy = f.y * inv_rms * wf.y;
            ob2[j] = __floats2bfloat162_rn(ox, oy);
            if constexpr (WRITE_F16) oh2[j] = __floats2half2_rn(ox, oy);
        }
        dst4[i] = ob;
        if constexpr (WRITE_F16) dst_f16_4[i] = of16;
    }
}

__global__ void hc_pre_kernel(
    const uint16_t* __restrict__ x_hc,
    const float* __restrict__ pre_mix,
    uint16_t* __restrict__ out,
    int dim,
    int hc_mult) {
    int tok = blockIdx.y;
    int dim2 = dim >> 1;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dim2) return;

    const __nv_bfloat162* xt =
        reinterpret_cast<const __nv_bfloat162*>(x_hc + static_cast<size_t>(tok) * hc_mult * dim);
    const float* pm = pre_mix + static_cast<size_t>(tok) * hc_mult;
    __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(tok) * dim);

    float ax = 0.0f, ay = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c < hc_mult) {
            float2 v = __bfloat1622float2(xt[c * dim2 + idx]);
            float w = pm[c];
            ax = fmaf(w, v.x, ax);
            ay = fmaf(w, v.y, ay);
        }
    }
    dst[idx] = __floats2bfloat162_rn(ax, ay);
}

template <bool ADD_F32>
__global__ void hc_post_kernel(
    const uint16_t* __restrict__ sub_out,
    float* __restrict__ sub_out_f32,
    const uint16_t* __restrict__ residual,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    uint16_t* __restrict__ out_hc,
    int dim,
    int hc_mult) {
    int tok = blockIdx.y;
    int dim8 = dim >> 3;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dim8) return;

    const uint4* st4 = reinterpret_cast<const uint4*>(sub_out + static_cast<size_t>(tok) * dim);
    const uint4* rt4 = reinterpret_cast<const uint4*>(residual + static_cast<size_t>(tok) * hc_mult * dim);
    const float* post = post_mix + static_cast<size_t>(tok) * hc_mult;
    const float* comb = comb_mix + static_cast<size_t>(tok) * hc_mult * hc_mult;
    uint4* dst4 = reinterpret_cast<uint4*>(out_hc + static_cast<size_t>(tok) * hc_mult * dim);

    uint4 su = st4[idx];
    const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&su);
    float4 fa0 = make_float4(0, 0, 0, 0), fa1 = make_float4(0, 0, 0, 0);
    if constexpr (ADD_F32) {
        float4* f4 = reinterpret_cast<float4*>(sub_out_f32 + static_cast<size_t>(tok) * dim);
        fa0 = f4[idx * 2];
        fa1 = f4[idx * 2 + 1];
        f4[idx * 2] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        f4[idx * 2 + 1] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    uint4 r0 = rt4[idx];
    uint4 r1 = (1 < hc_mult) ? rt4[dim8 + idx] : r0;
    uint4 r2 = (2 < hc_mult) ? rt4[2 * dim8 + idx] : r0;
    uint4 r3 = (3 < hc_mult) ? rt4[3 * dim8 + idx] : r0;
    const __nv_bfloat162* rb0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
    const __nv_bfloat162* rb1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
    const __nv_bfloat162* rb2 = reinterpret_cast<const __nv_bfloat162*>(&r2);
    const __nv_bfloat162* rb3 = reinterpret_cast<const __nv_bfloat162*>(&r3);

    float2 sv[4], v0[4], v1[4], v2[4], v3[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        sv[j] = __bfloat1622float2(sb[j]);
        if constexpr (ADD_F32) {
            if (j == 0) { sv[j].x += fa0.x; sv[j].y += fa0.y; }
            else if (j == 1) { sv[j].x += fa0.z; sv[j].y += fa0.w; }
            else if (j == 2) { sv[j].x += fa1.x; sv[j].y += fa1.y; }
            else { sv[j].x += fa1.z; sv[j].y += fa1.w; }
        }
        v0[j] = __bfloat1622float2(rb0[j]);
        v1[j] = __bfloat1622float2(rb1[j]);
        v2[j] = __bfloat1622float2(rb2[j]);
        v3[j] = __bfloat1622float2(rb3[j]);
    }

#pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (k < hc_mult) {
            float2 pk = make_float2(post[k], post[k]);
            float2 c0 = make_float2(comb[0 * hc_mult + k], comb[0 * hc_mult + k]);
            float c1s = (1 < hc_mult) ? comb[1 * hc_mult + k] : 0.0f;
            float c2s = (2 < hc_mult) ? comb[2 * hc_mult + k] : 0.0f;
            float c3s = (3 < hc_mult) ? comb[3 * hc_mult + k] : 0.0f;
            float2 c1 = make_float2(c1s, c1s), c2 = make_float2(c2s, c2s), c3 = make_float2(c3s, c3s);
            uint4 ov;
            __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 res = nr_fma_f32x2(
                    c3, v3[j],
                    nr_fma_f32x2(
                        c2, v2[j],
                        nr_fma_f32x2(
                            c1, v1[j],
                            nr_fma_f32x2(c0, v0[j], nr_mul_f32x2(pk, sv[j])))));
                ob[j] = __floats2bfloat162_rn(res.x, res.y);
            }
            dst4[k * dim8 + idx] = ov;
        }
    }
}

__global__ void engram_gate_kernel(
    uint16_t* __restrict__ x_hc,
    const uint16_t* __restrict__ kv_proj,
    const uint16_t* __restrict__ q_weight,
    const uint16_t* __restrict__ k_weight,
    int dim,
    int hc_mult,
    float eps) {
    // Grid: (n_tokens, hc_mult)
    int tok = blockIdx.x;
    int c = blockIdx.y;
    uint16_t* h_ptr = x_hc + (static_cast<size_t>(tok) * hc_mult + c) * dim;
    const uint16_t* kv_tok = kv_proj + static_cast<size_t>(tok) * (hc_mult + 1) * dim;
    const uint16_t* key_ptr = kv_tok + static_cast<size_t>(c) * dim;
    const uint16_t* val_ptr = kv_tok + static_cast<size_t>(hc_mult) * dim;
    const uint16_t* qw = q_weight + static_cast<size_t>(c) * dim;
    const uint16_t* kw = k_weight + static_cast<size_t>(c) * dim;

    float h_sq = 0.0f, k_sq = 0.0f, dot = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float hv = bf16_to_f32(h_ptr[d]);
        float kv = bf16_to_f32(key_ptr[d]);
        float w = bf16_to_f32(qw[d]) * bf16_to_f32(kw[d]);
        h_sq += hv * hv;
        k_sq += kv * kv;
        dot += hv * w * kv;
    }

    __shared__ float sh_h[32], sh_k[32], sh_d[32], s_gate;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    h_sq = warp_reduce_sum(h_sq);
    k_sq = warp_reduce_sum(k_sq);
    dot = warp_reduce_sum(dot);
    if (lane == 0) {
        sh_h[warp] = h_sq;
        sh_k[warp] = k_sq;
        sh_d[warp] = dot;
    }
    __syncthreads();

    int n_warps = blockDim.x >> 5;
    if (warp == 0) {
        float th = (lane < n_warps) ? sh_h[lane] : 0.0f;
        float tk = (lane < n_warps) ? sh_k[lane] : 0.0f;
        float td = (lane < n_warps) ? sh_d[lane] : 0.0f;
        th = warp_reduce_sum(th);
        tk = warp_reduce_sum(tk);
        td = warp_reduce_sum(td);
        if (lane == 0) {
            float rstd = rsqrtf(th / static_cast<float>(dim) + eps)
                       * rsqrtf(tk / static_cast<float>(dim) + eps);
            float ndot = td * rstd * rsqrtf(static_cast<float>(dim));
            float signed_sqrt = copysignf(sqrtf(fmaxf(fabsf(ndot), 1e-6f)), ndot);
            s_gate = 1.0f / (1.0f + expf(-signed_sqrt));
        }
    }
    __syncthreads();

    float g = s_gate;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float hv = bf16_to_f32(h_ptr[d]);
        float vv = bf16_to_f32(val_ptr[d]);
        h_ptr[d] = f32_to_bf16(hv + g * vv);
    }
}

__global__ void rope_bf16_kernel(
    uint16_t* __restrict__ x,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    int n_heads,
    int head_dim,
    int rope_dim,
    int inverse) {
    int tok = blockIdx.x;
    int head = blockIdx.y;
    int half_rd = rope_dim >> 1;
    int pair = threadIdx.x;
    if (pair >= half_rd) return;

    int pos = pos_ids[tok];
    const float* cs = cos_sin + static_cast<size_t>(pos) * rope_dim;
    float c = cs[pair * 2];
    float s = cs[pair * 2 + 1];
    if (inverse) s = -s;

    int offset = head_dim - rope_dim;
    uint16_t* p = x + (static_cast<size_t>(tok) * n_heads + head) * head_dim + offset + pair * 2;
    float x0 = bf16_to_f32(p[0]);
    float x1 = bf16_to_f32(p[1]);
    p[0] = f32_to_bf16(x0 * c - x1 * s);
    p[1] = f32_to_bf16(x0 * s + x1 * c);
}

__global__ void kv_norm_rope_write_strided_bf16_kernel(
    const uint16_t* __restrict__ src_kv,
    int in_stride,
    const uint16_t* __restrict__ kv_norm_w,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    uint16_t* __restrict__ dst_kv_cur,
    uint16_t* __restrict__ window_kv_slot0,
    int head_dim,
    int rope_dim,
    float eps) {
    int tok = blockIdx.x;
    int tid = threadIdx.x;
    int dim2 = head_dim >> 1;
    const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(
        src_kv + static_cast<size_t>(tok) * in_stride);
    __nv_bfloat162* d2 = reinterpret_cast<__nv_bfloat162*>(
        dst_kv_cur + static_cast<size_t>(tok) * head_dim);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(kv_norm_w);

    float2 x = (tid < dim2) ? __bfloat1622float2(s2[tid]) : make_float2(0.0f, 0.0f);
    float sq = x.x * x.x + x.y * x.y;

    __shared__ float s_warp[8];
    int lane = tid & 31;
    int warp = tid >> 5;
    sq = warp_reduce_sum(sq);
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_warp[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();

    if (tid < dim2) {
        float inv_rms = s_warp[0];
        float2 wf = __bfloat1622float2(w2[tid]);
        __nv_bfloat162 normed = __floats2bfloat162_rn(x.x * inv_rms * wf.x, x.y * inv_rms * wf.y);
        int rope_start_pair = (head_dim - rope_dim) >> 1;
        if (tid >= rope_start_pair) {
            int pair = tid - rope_start_pair;
            int pos = pos_ids[tok];
            const float* cs = cos_sin + static_cast<size_t>(pos) * rope_dim;
            float c = cs[pair * 2];
            float s = cs[pair * 2 + 1];
            float2 nf = __bfloat1622float2(normed);
            normed = __floats2bfloat162_rn(nf.x * c - nf.y * s, nf.x * s + nf.y * c);
        }
        d2[tid] = normed;
        if (tok == 0 && window_kv_slot0 != nullptr) {
            reinterpret_cast<__nv_bfloat162*>(window_kv_slot0)[tid] = normed;
        }
    }
}

// Per-sequence strided kv_norm + RoPE + scatter directly into window_kv[seq_slot][pos % window_size]
__global__ void kv_norm_rope_scatter_strided_bf16_kernel(
    const uint16_t* __restrict__ src_kv,
    int in_stride,
    const uint16_t* __restrict__ kv_norm_w,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ seq_slots,
    uint16_t* __restrict__ window_kv_layer,
    int window_size,
    int head_dim,
    int rope_dim,
    float eps) {
    int tok = blockIdx.x;
    int tid = threadIdx.x;
    int dim2 = head_dim >> 1;
    const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(
        src_kv + static_cast<size_t>(tok) * in_stride);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(kv_norm_w);

    float2 x = (tid < dim2) ? __bfloat1622float2(s2[tid]) : make_float2(0.0f, 0.0f);
    float sq = x.x * x.x + x.y * x.y;

    __shared__ float s_warp[8];
    int lane = tid & 31;
    int warp = tid >> 5;
    sq = warp_reduce_sum(sq);
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_warp[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();

    if (tid < dim2) {
        float inv_rms = s_warp[0];
        float2 wf = __bfloat1622float2(w2[tid]);
        __nv_bfloat162 normed = __floats2bfloat162_rn(x.x * inv_rms * wf.x, x.y * inv_rms * wf.y);
        int pos = pos_ids[tok];
        int rope_start_pair = (head_dim - rope_dim) >> 1;
        if (tid >= rope_start_pair) {
            int pair = tid - rope_start_pair;
            const float* cs = cos_sin + static_cast<size_t>(pos) * rope_dim;
            float c = cs[pair * 2];
            float s = cs[pair * 2 + 1];
            float2 nf = __bfloat1622float2(normed);
            normed = __floats2bfloat162_rn(nf.x * c - nf.y * s, nf.x * s + nf.y * c);
        }
        int seq_slot = seq_slots[tok];
        int ring_slot = pos % window_size;
        __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(
            window_kv_layer + (static_cast<size_t>(seq_slot) * window_size + ring_slot) * head_dim);
        dst2[tid] = normed;
    }
}

// DeepSeek-V4.1 Compressor: ratio=1 RMSNorm(wkv(x)) or ratio=2 softmax-gated 2-token pool + RMSNorm!
__global__ void compressor_pool_norm_bf16_kernel(
    const float* __restrict__ comp_kv_f32,
    const float* __restrict__ comp_sc_f32,
    const uint16_t* __restrict__ norm_w,
    float* __restrict__ kv_state_f32,
    float* __restrict__ sc_state_f32,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ seq_slots,
    uint16_t* __restrict__ out_latent_bf16,
    int head_dim,
    int compress_ratio,
    float eps) {
    int tok = blockIdx.x;
    int tid = threadIdx.x; // 0..255 (256 pairs = 512 dims)
    int dim2 = head_dim >> 1;
    int pos = pos_ids[tok];
    int seq_slot = seq_slots[tok];

    float2 kv_val = (tid < dim2)
        ? reinterpret_cast<const float2*>(comp_kv_f32 + static_cast<size_t>(tok) * head_dim)[tid]
        : make_float2(0.0f, 0.0f);

    if (compress_ratio == 2) {
        float2 sc_val = (tid < dim2)
            ? reinterpret_cast<const float2*>(comp_sc_f32 + static_cast<size_t>(tok) * head_dim)[tid]
            : make_float2(0.0f, 0.0f);
        int slot = pos & 1;
        size_t base = static_cast<size_t>(seq_slot) * 2 * head_dim;
        if (tid < dim2) {
            reinterpret_cast<float2*>(kv_state_f32 + base + static_cast<size_t>(slot) * head_dim)[tid] = kv_val;
            reinterpret_cast<float2*>(sc_state_f32 + base + static_cast<size_t>(slot) * head_dim)[tid] = sc_val;
        }
        if (slot == 0) {
            return; // Wait for 2nd token of pair!
        }
        if (tid < dim2) {
            float2 k0 = reinterpret_cast<const float2*>(kv_state_f32 + base)[tid];
            float2 s0 = reinterpret_cast<const float2*>(sc_state_f32 + base)[tid];
            // Softmax over [s0, kv_sc] independently per dimension
            float mx = fmaxf(s0.x, sc_val.x);
            float e0x = expf(s0.x - mx), e1x = expf(sc_val.x - mx);
            float px = (e0x * k0.x + e1x * kv_val.x) / (e0x + e1x);
            float my = fmaxf(s0.y, sc_val.y);
            float e0y = expf(s0.y - my), e1y = expf(sc_val.y - my);
            float py = (e0y * k0.y + e1y * kv_val.y) / (e0y + e1y);
            // Match model.py: kv.to(bf16) before norm
            __nv_bfloat162 b = __floats2bfloat162_rn(px, py);
            kv_val = __bfloat1622float2(b);
        }
    } else if (tid < dim2) {
        __nv_bfloat162 b = __floats2bfloat162_rn(kv_val.x, kv_val.y);
        kv_val = __bfloat1622float2(b);
    }

    float sq = kv_val.x * kv_val.x + kv_val.y * kv_val.y;
    __shared__ float s_warp[8];
    int lane = tid & 31;
    int warp = tid >> 5;
    sq = warp_reduce_sum(sq);
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_warp[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();

    if (tid < dim2) {
        float inv_rms = s_warp[0];
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(norm_w);
        float2 wf = __bfloat1622float2(w2[tid]);
        reinterpret_cast<__nv_bfloat162*>(out_latent_bf16 + static_cast<size_t>(tok) * head_dim)[tid] =
            __floats2bfloat162_rn(kv_val.x * inv_rms * wf.x, kv_val.y * inv_rms * wf.y);
    }
}

// Appends index_k (k_norm + RoPE -> index_k_cache) AND RoPE'd compressed latent (-> compress_kv_cache)!
__global__ void indexer_append_k_and_rope_latent_bf16_kernel(
    const float* __restrict__ idx_k_raw_f32,
    const uint16_t* __restrict__ idx_k_norm_w,
    const uint16_t* __restrict__ comp_latent,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ seq_slots,
    uint16_t* __restrict__ index_k_cache,
    uint16_t* __restrict__ compress_kv_cache,
    int max_comp_len,
    int compress_ratio,
    int head_dim,
    int index_head_dim,
    int rope_dim,
    float eps) {
    int tok = blockIdx.x;
    int tid = threadIdx.x; // 0..255
    int pos = pos_ids[tok];
    if (((pos + 1) % compress_ratio) != 0) return;

    int comp_slot = pos / compress_ratio;
    if (comp_slot >= max_comp_len) return;
    int group_pos = pos + 1 - compress_ratio;
    int seq_slot = seq_slots[tok];
    const float* cs = cos_sin + static_cast<size_t>(group_pos) * rope_dim;

    // 1. Index K: 128 dims = 64 pairs (threads 0..63, warps 0..1)
    int kdim2 = index_head_dim >> 1; // 64
    __shared__ float s_kw[2];
    float2 kv = (tid < kdim2)
        ? reinterpret_cast<const float2*>(idx_k_raw_f32 + static_cast<size_t>(tok) * index_head_dim)[tid]
        : make_float2(0.0f, 0.0f);
    if (tid < 64) {
        __nv_bfloat162 kb = __floats2bfloat162_rn(kv.x, kv.y);
        kv = __bfloat1622float2(kb);
        float ksq = kv.x * kv.x + kv.y * kv.y;
        ksq = warp_reduce_sum(ksq);
        if ((tid & 31) == 0) s_kw[tid >> 5] = ksq;
    }
    __syncthreads();
    if (tid < kdim2) {
        float inv_rms = rsqrtf((s_kw[0] + s_kw[1]) / static_cast<float>(index_head_dim) + eps);
        const __nv_bfloat162* kw2 = reinterpret_cast<const __nv_bfloat162*>(idx_k_norm_w);
        float2 wf = __bfloat1622float2(kw2[tid]);
        __nv_bfloat162 kn = __floats2bfloat162_rn(kv.x * inv_rms * wf.x, kv.y * inv_rms * wf.y);
        int k_rope_start = (index_head_dim - rope_dim) >> 1; // 32
        if (tid >= k_rope_start) {
            int pair = tid - k_rope_start;
            float c = cs[pair * 2], s = cs[pair * 2 + 1];
            float2 nf = __bfloat1622float2(kn);
            kn = __floats2bfloat162_rn(nf.x * c - nf.y * s, nf.x * s + nf.y * c);
        }
        __nv_bfloat162* kdst = reinterpret_cast<__nv_bfloat162*>(
            index_k_cache + (static_cast<size_t>(seq_slot) * max_comp_len + comp_slot) * index_head_dim);
        kdst[tid] = kn;
    }

    // 2. Compressed KV latent: 512 dims = 256 pairs (threads 0..255)
    int hdim2 = head_dim >> 1;
    if (tid < hdim2) {
        __nv_bfloat162 lv = reinterpret_cast<const __nv_bfloat162*>(
            comp_latent + static_cast<size_t>(tok) * head_dim)[tid];
        int l_rope_start = (head_dim - rope_dim) >> 1; // 224
        if (tid >= l_rope_start) {
            int pair = tid - l_rope_start;
            float c = cs[pair * 2], s = cs[pair * 2 + 1];
            float2 lf = __bfloat1622float2(lv);
            lv = __floats2bfloat162_rn(lf.x * c - lf.y * s, lf.x * s + lf.y * c);
        }
        __nv_bfloat162* cdst = reinterpret_cast<__nv_bfloat162*>(
            compress_kv_cache + (static_cast<size_t>(seq_slot) * max_comp_len + comp_slot) * head_dim);
        cdst[tid] = lv;
    }
}

__global__ void build_window_topk_idxs_kernel(
    const int32_t* __restrict__ pos_ids,
    int32_t* __restrict__ topk_idxs,
    int window_size) {
    int tok = blockIdx.x;
    int t = threadIdx.x;
    if (t >= window_size) return;
    int pos = pos_ids[tok];
    topk_idxs[static_cast<size_t>(tok) * window_size + t] = (t <= pos) ? ((pos - t) % window_size) : -1;
}

__global__ void indexer_score_topk_bf16_kernel(
    const uint16_t* __restrict__ q_idx_bf16,
    const float* __restrict__ w_idx_f32,
    const uint16_t* __restrict__ index_k_cache,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ seq_slots,
    float* __restrict__ score_scratch,
    int32_t* __restrict__ topk_idxs,
    int window_size,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int index_n_heads,
    int index_head_dim) {
    int tok = blockIdx.x;
    int tid = threadIdx.x;
    int pos = pos_ids[tok];
    int seq_slot = seq_slots[tok];
    int row_stride = window_size + index_topk;
    int32_t* out_row = topk_idxs + static_cast<size_t>(tok) * row_stride;

    // 1. Always populate sliding window slots [0..window_size)
    if (tid < window_size) {
        out_row[tid] = (tid <= pos) ? ((pos - tid) % window_size) : -1;
    }

    int compress_len = min((pos + 1) / compress_ratio, max_comp_len);
    // 2. Fast exact path when all reachable compressed slots fit inside index_topk (<= 512)
    if (compress_len <= index_topk) {
        for (int t = tid; t < index_topk; t += blockDim.x) {
            out_row[window_size + t] = (t < compress_len) ? (window_size + t) : -1;
        }
        return;
    }

    // 3. Full DeepSeek-V4.1 Lightning Indexer scoring when compress_len > index_topk
    __shared__ float s_w[32];
    if (tid < index_n_heads) {
        float scale = rsqrtf(static_cast<float>(index_head_dim * index_n_heads));
        s_w[tid] = w_idx_f32[static_cast<size_t>(tok) * index_n_heads + tid] * scale;
    }
    __syncthreads();

    const uint16_t* q_tok = q_idx_bf16 + static_cast<size_t>(tok) * index_n_heads * index_head_dim;
    const uint16_t* k_seq = index_k_cache + static_cast<size_t>(seq_slot) * max_comp_len * index_head_dim;
    float* scores = score_scratch + static_cast<size_t>(tok) * max_comp_len;

    int warp = tid >> 5;
    int lane = tid & 31; // 1 lane per index head (32 heads!)
    int n_warps = blockDim.x >> 5;
    float local_min = 1e30f, local_max = -1e30f;

    for (int t = warp; t < compress_len; t += n_warps) {
        const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(k_seq + static_cast<size_t>(t) * index_head_dim);
        const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(q_tok + static_cast<size_t>(lane) * index_head_dim);
        float dot = 0.0f;
#pragma unroll 4
        for (int j = 0; j < 64; ++j) {
            float2 qf = __bfloat1622float2(q2[j]);
            float2 kf = __bfloat1622float2(k2[j]);
            dot = fmaf(qf.x, kf.x, fmaf(qf.y, kf.y, dot));
        }
        float contrib = fmaxf(dot, 0.0f) * s_w[lane];
        float sc = warp_reduce_sum(contrib);
        if (lane == 0) {
            scores[t] = sc;
            local_min = fminf(local_min, sc);
            local_max = fmaxf(local_max, sc);
        }
    }

    __shared__ float s_lo[8], s_hi[8];
    if (lane == 0) {
        s_lo[warp] = local_min;
        s_hi[warp] = local_max;
    }
    __syncthreads();

    __shared__ float s_thresh;
    __shared__ int s_cnt_gt;
    __shared__ int s_out_pos;
    if (tid == 0) {
        float lo = s_lo[0], hi = s_hi[0];
        for (int w = 1; w < n_warps; ++w) {
            lo = fminf(lo, s_lo[w]);
            hi = fmaxf(hi, s_hi[w]);
        }
        s_lo[0] = lo;
        s_hi[0] = hi;
    }
    __syncthreads();

    // 24-step parallel binary search for exact top-K score threshold (FP32 precision, zero atomics)
    __shared__ int s_warp_a[8];
    __shared__ int s_warp_b[8];
    __shared__ int s_warp_c[8];
    float lo = s_lo[0], hi = s_hi[0];
    for (int iter = 0; iter < 24; ++iter) {
        float mid = 0.5f * (lo + hi);
        int c = 0;
        for (int t = tid; t < compress_len; t += blockDim.x) {
            if (scores[t] > mid) ++c;
        }
        c = static_cast<int>(warp_reduce_sum(static_cast<float>(c)));
        if (lane == 0) s_warp_a[warp] = c;
        __syncthreads();
        if (tid == 0) {
            int tot = 0;
            for (int w = 0; w < n_warps; ++w) tot += s_warp_a[w];
            s_cnt_gt = tot;
        }
        __syncthreads();
        if (s_cnt_gt >= index_topk) lo = mid; else hi = mid;
    }
    if (tid == 0) {
        s_thresh = 0.5f * (lo + hi);
    }
    __syncthreads();

    float thr = s_thresh;
    // Count strictly-greater elements so ties only fill remaining slots up to index_topk.
    int gt_local = 0;
    for (int t = tid; t < compress_len; t += blockDim.x) {
        if (scores[t] > thr) ++gt_local;
    }
    gt_local = static_cast<int>(warp_reduce_sum(static_cast<float>(gt_local)));
    if (lane == 0) s_warp_a[warp] = gt_local;
    __syncthreads();
    if (tid == 0) {
        int tot = 0;
        for (int w = 0; w < n_warps; ++w) tot += s_warp_a[w];
        s_cnt_gt = tot;
        s_out_pos = 0;
    }
    __syncthreads();

    int ties_allowed = max(0, index_topk - s_cnt_gt);
    int gt_written = 0;
    int eq_written = 0;
    int out_written = 0;
    unsigned lane_lt_mask = (1u << lane) - 1u;

    // Single deterministic pass in strictly ascending position order (matches model.py .sort()).
    for (int base = 0; base < compress_len && out_written < index_topk; base += blockDim.x) {
        int t = base + tid;
        int is_gt = (t < compress_len && scores[t] > thr) ? 1 : 0;
        int is_eq = (t < compress_len && !is_gt && scores[t] >= lo) ? 1 : 0;

        unsigned gt_ballot = __ballot_sync(0xFFFFFFFFu, is_gt);
        unsigned eq_ballot = __ballot_sync(0xFFFFFFFFu, is_eq);
        int gt_w_pre = __popc(gt_ballot & lane_lt_mask);
        int eq_w_pre = __popc(eq_ballot & lane_lt_mask);
        if (lane == 0) {
            s_warp_a[warp] = __popc(gt_ballot);
            s_warp_b[warp] = __popc(eq_ballot);
        }
        __syncthreads();

        int gt_b_pre = gt_w_pre;
        int eq_b_pre = eq_w_pre;
        int gt_chunk = 0;
        int eq_chunk = 0;
        for (int w = 0; w < n_warps; ++w) {
            if (w < warp) {
                gt_b_pre += s_warp_a[w];
                eq_b_pre += s_warp_b[w];
            }
            gt_chunk += s_warp_a[w];
            eq_chunk += s_warp_b[w];
        }

        int sel = ((is_gt && (gt_written + gt_b_pre) < index_topk) ||
                   (is_eq && (eq_written + eq_b_pre) < ties_allowed)) ? 1 : 0;
        unsigned sel_ballot = __ballot_sync(0xFFFFFFFFu, sel);
        int sel_w_pre = __popc(sel_ballot & lane_lt_mask);
        if (lane == 0) s_warp_c[warp] = __popc(sel_ballot);
        __syncthreads();

        int sel_b_pre = sel_w_pre;
        int sel_chunk = 0;
        for (int w = 0; w < n_warps; ++w) {
            if (w < warp) sel_b_pre += s_warp_c[w];
            sel_chunk += s_warp_c[w];
        }

        if (sel) {
            int p = out_written + sel_b_pre;
            if (p < index_topk) out_row[window_size + p] = window_size + t;
        }
        gt_written += gt_chunk;
        eq_written += eq_chunk;
        out_written += sel_chunk;
        __syncthreads();
    }
    for (int t = out_written + tid; t < index_topk; t += blockDim.x) {
        out_row[window_size + t] = -1;
    }
}

extern "C" {

int ds_embed_expand_hc_bf16(
    const uint32_t* token_ids,
    const uint16_t* embed_weight,
    uint16_t* out_hc,
    int n_tokens,
    int dim,
    int hc_mult,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    embed_expand_hc_kernel<<<n_tokens, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        token_ids, embed_weight, out_hc, dim, hc_mult);
    return static_cast<int>(cudaGetLastError());
}

int ds_rmsnorm_strided_bf16(
    const uint16_t* x,
    int in_stride,
    const uint16_t* weight,
    uint16_t* y,
    int n_rows,
    int dim,
    float eps,
    ds_stream_t stream) {
    if (n_rows <= 0) return 0;
    int threads = (dim >= 1024) ? 256 : 128;
    rmsnorm_bf16_kernel<<<n_rows, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        x, in_stride, weight, y, dim, eps);
    return static_cast<int>(cudaGetLastError());
}

int ds_rmsnorm_bf16(
    const uint16_t* x,
    const uint16_t* weight,
    uint16_t* y,
    int n_rows,
    int dim,
    float eps,
    ds_stream_t stream) {
    return ds_rmsnorm_strided_bf16(x, dim, weight, y, n_rows, dim, eps, stream);
}

int ds_hc_mixes_sinkhorn_bf16(
    const uint16_t* x_hc,
    const float* hc_fn,
    const float* hc_scale,
    const float* hc_base,
    float* out_pre,
    float* out_post,
    float* out_comb,
    int n_tokens,
    int dim,
    int hc_mult,
    int sinkhorn_iters,
    float norm_eps,
    float hc_eps,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    float* partials = get_hc_partials();
    int mix_hc = (2 + hc_mult) * hc_mult;
    dim3 dot_grid(mix_hc * HC_K_SPLITS, n_tokens);
    hc_mixes_dot_splitk_kernel<<<dot_grid, 128, 0, st>>>(
        x_hc, hc_fn, partials, dim * hc_mult, hc_mult);
    hc_sinkhorn_finalize_kernel<<<n_tokens, 256, 0, st>>>(
        x_hc, partials, hc_scale, hc_base, out_pre, out_post, out_comb,
        dim * hc_mult, hc_mult, sinkhorn_iters, norm_eps, hc_eps);
    return static_cast<int>(cudaGetLastError());
}

int ds_hc_pre_rmsnorm_bf16(
    const uint16_t* x_hc,
    const float* pre_mix,
    const uint16_t* weight,
    uint16_t* out_norm,
    int n_tokens,
    int dim,
    int hc_mult,
    float eps,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    if (dim == 5120 && hc_mult == 4) {
        hc_pre_rmsnorm_5120_kernel<false, false><<<n_tokens, 640, 0, st>>>(
            x_hc, pre_mix, weight, out_norm, nullptr, nullptr, nullptr, eps);
    } else {
        hc_pre_rmsnorm_bf16_kernel<false><<<n_tokens, 512, 0, st>>>(
            x_hc, pre_mix, weight, out_norm, nullptr, dim, hc_mult, eps);
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_hc_pre_rmsnorm_bf16_and_moe_f16(
    const uint16_t* x_hc,
    const float* pre_mix,
    const uint16_t* weight,
    uint16_t* out_norm,
    int n_tokens,
    int dim,
    int hc_mult,
    float eps,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    __half* dst_f16 = ds_moe_get_a_f16_ptr();
    if (dim == 5120 && hc_mult == 4) {
        hc_pre_rmsnorm_5120_kernel<true, false><<<n_tokens, 640, 0, st>>>(
            x_hc, pre_mix, weight, out_norm, dst_f16, nullptr, nullptr, eps);
    } else {
        hc_pre_rmsnorm_bf16_kernel<true><<<n_tokens, 512, 0, st>>>(
            x_hc, pre_mix, weight, out_norm, dst_f16, dim, hc_mult, eps);
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_hc_pre_rmsnorm_mxfp8_bf16(
    const uint16_t* x_hc,
    const float* pre_mix,
    const uint16_t* weight,
    uint16_t* out_norm,
    int n_tokens,
    int dim,
    int hc_mult,
    float eps,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    uint8_t *dst_fp8 = nullptr, *dst_sf = nullptr;
    ds_cublaslt_get_main_act_ptrs(&dst_fp8, &dst_sf);
    if (dim == 5120 && hc_mult == 4) {
        hc_pre_rmsnorm_5120_kernel<false, true><<<n_tokens, 640, 0, st>>>(
            x_hc, pre_mix, weight, out_norm, nullptr, dst_fp8, dst_sf, eps);
    } else {
        hc_pre_rmsnorm_bf16_kernel<false><<<n_tokens, 512, 0, st>>>(
            x_hc, pre_mix, weight, out_norm, nullptr, dim, hc_mult, eps);
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_hc_pre_bf16(
    const uint16_t* x_hc,
    const float* pre_mix,
    uint16_t* out,
    int n_tokens,
    int dim,
    int hc_mult,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    int dim2 = dim >> 1;
    dim3 grid((dim2 + 255) / 256, n_tokens);
    hc_pre_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x_hc, pre_mix, out, dim, hc_mult);
    return static_cast<int>(cudaGetLastError());
}

int ds_hc_post_bf16(
    const uint16_t* sub_out,
    const uint16_t* residual,
    const float* post_mix,
    const float* comb_mix,
    uint16_t* out_hc,
    int n_tokens,
    int dim,
    int hc_mult,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    int dim8 = dim >> 3;
    dim3 grid((dim8 + 127) / 128, n_tokens);
    hc_post_kernel<false><<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        sub_out, nullptr, residual, post_mix, comb_mix, out_hc, dim, hc_mult);
    return static_cast<int>(cudaGetLastError());
}

int ds_hc_post_add_f32_bf16(
    const uint16_t* sub_out,
    float* sub_out_f32,
    const uint16_t* residual,
    const float* post_mix,
    const float* comb_mix,
    uint16_t* out_hc,
    int n_tokens,
    int dim,
    int hc_mult,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    int dim8 = dim >> 3;
    dim3 grid((dim8 + 127) / 128, n_tokens);
    hc_post_kernel<true><<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        sub_out, sub_out_f32, residual, post_mix, comb_mix, out_hc, dim, hc_mult);
    return static_cast<int>(cudaGetLastError());
}

int ds_engram_gate_bf16(
    uint16_t* x_hc,
    const uint16_t* kv_proj,
    const uint16_t* q_weight,
    const uint16_t* k_weight,
    int n_tokens,
    int dim,
    int hc_mult,
    float eps,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    dim3 grid(n_tokens, hc_mult);
    engram_gate_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x_hc, kv_proj, q_weight, k_weight, dim, hc_mult, eps);
    return static_cast<int>(cudaGetLastError());
}

int ds_rope_bf16(
    uint16_t* x,
    const float* cos_sin,
    const int32_t* pos_ids,
    int n_tokens,
    int n_heads,
    int head_dim,
    int rope_dim,
    int inverse,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    dim3 grid(n_tokens, n_heads);
    rope_bf16_kernel<<<grid, rope_dim / 2, 0, static_cast<cudaStream_t>(stream)>>>(
        x, cos_sin, pos_ids, n_heads, head_dim, rope_dim, inverse);
    return static_cast<int>(cudaGetLastError());
}

int ds_kv_norm_rope_write_strided_bf16(
    const uint16_t* src_kv,
    int in_stride,
    const uint16_t* kv_norm_w,
    const float* cos_sin,
    const int32_t* pos_ids,
    uint16_t* dst_kv_cur,
    uint16_t* window_kv_slot0,
    int n_tokens,
    int head_dim,
    int rope_dim,
    float eps,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    kv_norm_rope_write_strided_bf16_kernel<<<n_tokens, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        src_kv, in_stride, kv_norm_w, cos_sin, pos_ids, dst_kv_cur, window_kv_slot0, head_dim, rope_dim, eps);
    return static_cast<int>(cudaGetLastError());
}

int ds_kv_norm_rope_scatter_strided_bf16(
    const uint16_t* src_kv,
    int in_stride,
    const uint16_t* kv_norm_w,
    const float* cos_sin,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    uint16_t* window_kv_layer,
    int window_size,
    int n_tokens,
    int head_dim,
    int rope_dim,
    float eps,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    kv_norm_rope_scatter_strided_bf16_kernel<<<n_tokens, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        src_kv, in_stride, kv_norm_w, cos_sin, pos_ids, seq_slots, window_kv_layer,
        window_size, head_dim, rope_dim, eps);
    return static_cast<int>(cudaGetLastError());
}

int ds_compressor_pool_norm_bf16(
    const float* comp_kv_f32,
    const float* comp_sc_f32,
    const uint16_t* norm_w,
    float* kv_state_f32,
    float* sc_state_f32,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    uint16_t* out_latent_bf16,
    int n_tokens,
    int head_dim,
    int compress_ratio,
    float eps,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    compressor_pool_norm_bf16_kernel<<<n_tokens, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        comp_kv_f32, comp_sc_f32, norm_w, kv_state_f32, sc_state_f32,
        pos_ids, seq_slots, out_latent_bf16, head_dim, compress_ratio, eps);
    return static_cast<int>(cudaGetLastError());
}

int ds_indexer_append_k_and_rope_latent_bf16(
    const float* idx_k_raw_f32,
    const uint16_t* idx_k_norm_w,
    const uint16_t* comp_latent,
    const float* cos_sin,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    uint16_t* index_k_cache,
    uint16_t* compress_kv_cache,
    int max_comp_len,
    int n_tokens,
    int compress_ratio,
    int head_dim,
    int index_head_dim,
    int rope_dim,
    float eps,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    indexer_append_k_and_rope_latent_bf16_kernel<<<n_tokens, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        idx_k_raw_f32, idx_k_norm_w, comp_latent, cos_sin, pos_ids, seq_slots,
        index_k_cache, compress_kv_cache, max_comp_len, compress_ratio,
        head_dim, index_head_dim, rope_dim, eps);
    return static_cast<int>(cudaGetLastError());
}

int ds_build_window_topk_idxs(
    const int32_t* pos_ids,
    int32_t* topk_idxs,
    int n_tokens,
    int window_size,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    build_window_topk_idxs_kernel<<<n_tokens, window_size, 0, static_cast<cudaStream_t>(stream)>>>(
        pos_ids, topk_idxs, window_size);
    return static_cast<int>(cudaGetLastError());
}

int ds_indexer_score_topk_bf16(
    const uint16_t* q_idx_bf16,
    const float* w_idx_f32,
    const uint16_t* index_k_cache,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    float* score_scratch,
    int32_t* topk_idxs,
    int n_tokens,
    int window_size,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int index_n_heads,
    int index_head_dim,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    indexer_score_topk_bf16_kernel<<<n_tokens, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        q_idx_bf16, w_idx_f32, index_k_cache, pos_ids, seq_slots, score_scratch, topk_idxs,
        window_size, index_topk, compress_ratio, max_comp_len, index_n_heads, index_head_dim);
    return static_cast<int>(cudaGetLastError());
}

} // extern "C"
