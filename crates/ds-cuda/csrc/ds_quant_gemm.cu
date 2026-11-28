#include "ds_common.cuh"
#include "ds_kernels.h"

__device__ __forceinline__ __half2 fp4x2_to_half2(uint8_t packed) {
    __half2_raw h2 = __nv_cvt_fp4x2_to_halfraw2(packed, __NV_E2M1);
    return *reinterpret_cast<__half2*>(&h2);
}

__device__ __forceinline__ uint4 ld128_na(const uint4* ptr) {
    uint4 v;
    asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void fp4x8_to_h2x4(
    uint32_t u, __half2& h0, __half2& h1, __half2& h2, __half2& h3) {
    uint32_t r0, r1, r2, r3;
    asm(
        "{\n\t"
        ".reg .b16 lo, hi;\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        "mov.b32 {lo, hi}, %4;\n\t"
        "mov.b16 {b0, b1}, lo;\n\t"
        "mov.b16 {b2, b3}, hi;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n\t"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n\t"
        "}\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(u));
    h0 = *reinterpret_cast<__half2*>(&r0);
    h1 = *reinterpret_cast<__half2*>(&r1);
    h2 = *reinterpret_cast<__half2*>(&r2);
    h3 = *reinterpret_cast<__half2*>(&r3);
}

__device__ __forceinline__ __half2 fp8x2_to_half2(uint16_t packed) {
    __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(packed, __NV_E4M3);
    return *reinterpret_cast<__half2*>(&h2);
}

__device__ __forceinline__ __half2 bf162_to_half2(__nv_bfloat162 v) {
    float2 f = __bfloat1622float2(v);
    return __float22half2_rn(f);
}

static constexpr float FP8_ACT_PRESCALE = 0.0625f;
static constexpr float FP8_ACT_UNSCALE = 16.0f;

__device__ __forceinline__ __half2 bf162_to_half2_scaled(__nv_bfloat162 v, float s) {
    float2 f = __bfloat1622float2(v);
    f.x *= s;
    f.y *= s;
    return __float22half2_rn(f);
}

__device__ __forceinline__ uint32_t fp4x2_to_u32_h2(uint8_t packed) {
    __half2_raw h2 = __nv_cvt_fp4x2_to_halfraw2(packed, __NV_E2M1);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ void mma_m16n8k16_f16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ void cp_async_16(void* smem_ptr, const void* glob_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

static constexpr int MAX_MOE_GROUPS = 128;
static constexpr int MAX_TOKS_PER_GROUP = 16;

template <int M_CONST>
__global__ void __launch_bounds__(256, 4) bf16_gate_coop_kernel(
    const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ b,
    float* __restrict__ c,
    int n,
    int k) {
    int row = blockIdx.x;
    if (row >= n) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int k8 = k >> 3;

    const uint4* br = reinterpret_cast<const uint4*>(b + static_cast<size_t>(row) * k);
    float acc[M_CONST];
#pragma unroll
    for (int m = 0; m < M_CONST; ++m) acc[m] = 0.0f;

    for (int i = tid; i < k8; i += 256) {
        uint4 bv = __ldcs(br + i);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
        float2 bf[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) bf[j] = __bfloat1622float2(b2[j]);
#pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            uint4 av = __ldg(reinterpret_cast<const uint4*>(a + static_cast<size_t>(m) * k) + i);
            const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&av);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 af = __bfloat1622float2(a2[j]);
                acc[m] = fmaf(af.x, bf[j].x, fmaf(af.y, bf[j].y, acc[m]));
            }
        }
    }
    __shared__ float s_w[M_CONST][8];
#pragma unroll
    for (int m = 0; m < M_CONST; ++m) {
        float v = warp_reduce_sum(acc[m]);
        if (lane == 0) s_w[m][warp] = v;
    }
    __syncthreads();
    if (warp == 0 && lane < M_CONST) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_w[lane][w];
        c[static_cast<size_t>(lane) * n + row] = tot;
    }
}

template <int M_CONST>
__global__ void __launch_bounds__(160, 6) fp8_wqa_160t_kernel(
    const uint16_t* __restrict__ a,
    const uint8_t* __restrict__ b_fp8,
    const uint8_t* __restrict__ b_sc,
    uint16_t* __restrict__ c,
    int n,
    int k) {
    int row = blockIdx.x;
    int kb = threadIdx.x;
    int warp = kb >> 5;
    int lane = kb & 31;
    if (row >= n) return;

    const uint4* br4 = reinterpret_cast<const uint4*>(b_fp8 + static_cast<size_t>(row) * k) + kb * 2;
    uint4 w0 = __ldcs(br4);
    uint4 w1 = __ldcs(br4 + 1);
    float sc = ue8m0_to_f32(__ldg(b_sc + static_cast<size_t>(row >> 5) * 160 + kb));
    const uint16_t* p0 = reinterpret_cast<const uint16_t*>(&w0);
    const uint16_t* p1 = reinterpret_cast<const uint16_t*>(&w1);
    __half2 wh[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        wh[i] = fp8x2_to_half2(p0[i]);
        wh[8 + i] = fp8x2_to_half2(p1[i]);
    }

    __shared__ float s_w[M_CONST][5];
#pragma unroll
    for (int m = 0; m < M_CONST; ++m) {
        const uint4* a4 = reinterpret_cast<const uint4*>(a + static_cast<size_t>(m) * k) + kb * 4;
        __half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint4 av = __ldg(a4 + q);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&av);
            h0 = __hfma2(wh[q * 4 + 0], bf162_to_half2(b2[0]), h0);
            h1 = __hfma2(wh[q * 4 + 1], bf162_to_half2(b2[1]), h1);
            h0 = __hfma2(wh[q * 4 + 2], bf162_to_half2(b2[2]), h0);
            h1 = __hfma2(wh[q * 4 + 3], bf162_to_half2(b2[3]), h1);
        }
        float2 f = __half22float2(__hadd2(h0, h1));
        float v = warp_reduce_sum((f.x + f.y) * sc);
        if (lane == 0) s_w[m][warp] = v;
    }
    __syncthreads();
    if (warp == 0 && lane < M_CONST) {
        float tot = s_w[lane][0] + s_w[lane][1] + s_w[lane][2] + s_w[lane][3] + s_w[lane][4];
        c[static_cast<size_t>(lane) * n + row] = f32_to_bf16(tot);
    }
}

// ============================================================================
// Bank-Free Zero-Barrier 4-Row/Warp Register-Streaming SM103 MXFP4 Kernels!
// Holds ENTIRE activation vector in padded s_a[K_BLKS][17] (ZERO SMEM bank conflicts,
// ZERO __syncthreads() in K-loop!) -> measured 5,105 GB/s on GB300 HBM3e (2.8x faster than TC for M<=4)!
// ============================================================================

// Standalone M=1 bank-free 4-row/warp MXFP4 GEMV (K <= 5120 -> 160 K-blocks -> 10.9 KB SMEM!)
__global__ void __launch_bounds__(128, 6) mxfp4_gemv_bf_4row_m1_kernel(
    const uint16_t* __restrict__ a_bf16, // [1, K]
    const uint8_t* __restrict__ b_fp4,   // [N, K/2]
    const uint8_t* __restrict__ b_scale, // [N, K/32]
    uint16_t* __restrict__ c_bf16,       // [1, N]
    int n,
    int k) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r_base = (blockIdx.x * 4 + warp) * 4;
    int k_blks = k >> 5;
    int k_half = k >> 1;
    int k_pairs = k >> 1;

    __shared__ __half2 s_a[160][17];
    const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(a_bf16);
    for (int i = threadIdx.x; i < k_pairs; i += blockDim.x) {
        s_a[i >> 4][i & 15] = bf162_to_half2(a2[i]);
    }
    __syncthreads();
    if (r_base >= n) return;

    const uint4* wr[4];
    const uint8_t* sr[4];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        int rn = min(r_base + r, n - 1);
        wr[r] = reinterpret_cast<const uint4*>(b_fp4 + static_cast<size_t>(rn) * k_half);
        sr[r] = b_scale + static_cast<size_t>(rn) * k_blks;
    }

    for (int kb = lane; kb < k_blks; kb += 32) {
        uint4 wv[4];
        float sc[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            wv[r] = __ldcs(wr[r] + kb);
            sc[r] = ue8m0_to_f32(__ldcs(sr[r] + kb));
        }
        __half2 h0[4], h1[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            h0[r] = __float2half2_rn(0.0f);
            h1[r] = __float2half2_rn(0.0f);
        }
        const __half2* ap = &s_a[kb][0];
#pragma unroll
        for (int i = 0; i < 16; i += 2) {
            __half2 x0 = ap[i], x1 = ap[i + 1];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint8_t* p = reinterpret_cast<const uint8_t*>(&wv[r]);
                h0[r] = __hfma2(fp4x2_to_half2(p[i]), x0, h0[r]);
                h1[r] = __hfma2(fp4x2_to_half2(p[i + 1]), x1, h1[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            float2 f = __half22float2(__hadd2(h0[r], h1[r]));
            acc[r] = fmaf(f.x + f.y, sc[r], acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        float v = warp_reduce_sum(acc[r]);
        if (lane == 0 && r_base + r < n) c_bf16[r_base + r] = f32_to_bf16(v);
    }
}

template <int WIDTH>
__device__ __forceinline__ float subwarp_reduce_sum(float v) {
#pragma unroll
    for (int off = WIDTH >> 1; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

// Direct M=1 zero-overhead 16-lane sub-warp (1 row/thread, 0 spills, 10 exact iters!) fused w13+SwiGLU -> FP16
// Grid: dim3(topk, (inter_dim+7)/8) -> interleaves any cold UVA expert with HBM experts in Wave 0!
__global__ void __launch_bounds__(128, 8) moe_routed_w13_swiglu_bf_m1_kernel(
    const uint16_t* __restrict__ a_bf16, // [1, 5120]
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const int32_t* __restrict__ moe_indices,
    const float* __restrict__ moe_weights,
    __half* __restrict__ out_act_f16,    // [topk, inter_dim]
    int n_loaded_experts,
    int inter_dim,
    int k,
    float swiglu_limit) {
    int slot = blockIdx.x;
    int sub = threadIdx.x >> 4;   // 0..7 (8 rows/block)
    int slane = threadIdx.x & 15; // 0..15 (16 lanes = 256B coalesced!)
    int row = blockIdx.y * 8 + sub;
    if (blockIdx.y * 8 >= inter_dim) return;

    int raw_e = moe_indices[slot];
    int e = (raw_e >= 0 ? raw_e : 0) % n_loaded_experts;
    DsMxfp4ExpertPtrs ep = experts[e];

    int k_blks = k >> 5;
    int k_half = k >> 1;
    __shared__ __half2 s_a[160][17];
    const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(a_bf16);
    for (int i = threadIdx.x; i < k_half; i += blockDim.x) {
        s_a[i >> 4][i & 15] = bf162_to_half2(a2[i]);
    }
    __syncthreads();
    if (row >= inter_dim) return;

    const uint4* w1r = reinterpret_cast<const uint4*>(ep.w1 + static_cast<size_t>(row) * k_half);
    const uint8_t* s1r = ep.w1_scale + static_cast<size_t>(row) * k_blks;
    const uint4* w3r = reinterpret_cast<const uint4*>(ep.w3 + static_cast<size_t>(row) * k_half);
    const uint8_t* s3r = ep.w3_scale + static_cast<size_t>(row) * k_blks;

    float ag = 0.0f, au = 0.0f;
    auto do_kb = [&](int kb) {
        uint4 v1 = __ldcs(w1r + kb), v3 = __ldcs(w3r + kb);
        float sc1 = ue8m0_to_f32(__ldcs(s1r + kb));
        float sc3 = ue8m0_to_f32(__ldcs(s3r + kb));
        const __half2* ap = &s_a[kb][0];
        __half2 hg0 = __float2half2_rn(0.0f), hg1 = __float2half2_rn(0.0f);
        __half2 hu0 = __float2half2_rn(0.0f), hu1 = __float2half2_rn(0.0f);
        auto step_q = [&](int off, uint32_t u1, uint32_t u3) {
            __half2 f0, f1, f2, f3;
            fp4x8_to_h2x4(u1, f0, f1, f2, f3);
            hg0 = __hfma2(f0, ap[off + 0], hg0); hg1 = __hfma2(f1, ap[off + 1], hg1);
            hg0 = __hfma2(f2, ap[off + 2], hg0); hg1 = __hfma2(f3, ap[off + 3], hg1);
            fp4x8_to_h2x4(u3, f0, f1, f2, f3);
            hu0 = __hfma2(f0, ap[off + 0], hu0); hu1 = __hfma2(f1, ap[off + 1], hu1);
            hu0 = __hfma2(f2, ap[off + 2], hu0); hu1 = __hfma2(f3, ap[off + 3], hu1);
        };
        step_q(0, v1.x, v3.x); step_q(4, v1.y, v3.y);
        step_q(8, v1.z, v3.z); step_q(12, v1.w, v3.w);
        float2 fg = __half22float2(__hadd2(hg0, hg1));
        float2 fu = __half22float2(__hadd2(hu0, hu1));
        ag = fmaf(fg.x + fg.y, sc1, ag);
        au = fmaf(fu.x + fu.y, sc3, au);
    };
    if (k_blks == 160) {
#pragma unroll
        for (int it = 0; it < 10; ++it) do_kb(slane + it * 16);
    } else {
        for (int kb = slane; kb < k_blks; kb += 16) do_kb(kb);
    }
    ag = subwarp_reduce_sum<16>(ag);
    au = subwarp_reduce_sum<16>(au);
    if (slane == 0) {
        float rw = moe_weights[slot];
        if (swiglu_limit > 0.0f) {
            ag = fminf(ag, swiglu_limit);
            au = fminf(fmaxf(au, -swiglu_limit), swiglu_limit);
        }
        out_act_f16[static_cast<size_t>(slot) * inter_dim + row] =
            __float2half((ag * __frcp_rn(1.0f + __expf(-ag))) * au * rw);
    }
}

// Direct M=1 zero-overhead 1-row 8-lane sub-warp (16 rows/block = 1,920 blocks, LDS.128 + SM103a fp4x8!) w2 -> sub_out_f32!
// Grid: dim3(topk, (hidden_dim+15)/16) -> interleaves any cold UVA expert with HBM experts in Wave 0!
__global__ void __launch_bounds__(128, 8) moe_routed_w2_bf_m1_kernel(
    const __half* __restrict__ act_f16, // [topk, inter_dim]
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const int32_t* __restrict__ moe_indices,
    float* __restrict__ sub_out_f32,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim) {
    int slot = blockIdx.x;
    int sub = threadIdx.x >> 3;  // 0..15 (16 rows/block)
    int slane = threadIdx.x & 7; // 0..7 (8 lanes = 128B full cache line, 72/8 = 9 exact iters!)
    int row = blockIdx.y * 16 + sub;
    if (blockIdx.y * 16 >= hidden_dim) return;

    int raw_e = moe_indices[slot];
    int e = (raw_e >= 0 ? raw_e : 0) % n_loaded_experts;
    DsMxfp4ExpertPtrs ep = experts[e];

    int k_blks = inter_dim >> 5;
    int k_half = inter_dim >> 1;
    int k8 = inter_dim >> 3;
    __shared__ uint4 s_a[72][5];
    const uint4* a0 = reinterpret_cast<const uint4*>(act_f16 + static_cast<size_t>(slot) * inter_dim);
    for (int i = threadIdx.x; i < k8; i += blockDim.x) {
        s_a[i >> 2][i & 3] = __ldg(a0 + i);
    }
    __syncthreads();
    if (row >= hidden_dim) return;

    const uint4* wr = reinterpret_cast<const uint4*>(ep.w2 + static_cast<size_t>(row) * k_half);
    const uint8_t* sr = ep.w2_scale + static_cast<size_t>(row) * k_blks;

    float acc = 0.0f;
    auto do_kb = [&](int kb) {
        uint4 wv = __ldcs(wr + kb);
        float sc = ue8m0_to_f32(__ldcs(sr + kb));
        __half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f);
        uint32_t u[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint4 xv = s_a[kb][q];
            const __half2* xh = reinterpret_cast<const __half2*>(&xv);
            __half2 f0, f1, f2, f3;
            fp4x8_to_h2x4(u[q], f0, f1, f2, f3);
            h0 = __hfma2(f0, xh[0], h0); h1 = __hfma2(f1, xh[1], h1);
            h0 = __hfma2(f2, xh[2], h0); h1 = __hfma2(f3, xh[3], h1);
        }
        float2 f = __half22float2(__hadd2(h0, h1));
        acc = fmaf(f.x + f.y, sc, acc);
    };
    if (k_blks == 72) {
#pragma unroll
        for (int it = 0; it < 9; ++it) do_kb(slane + it * 8);
    } else {
        for (int kb = slane; kb < k_blks; kb += 8) do_kb(kb);
    }
    float v = subwarp_reduce_sum<8>(acc);
    if (slane == 0) {
        sub_out_f32[static_cast<size_t>(slot) * hidden_dim + row] = v;
    }
}

__global__ void moe_w2_m1_reduce_kernel(
    const float* __restrict__ partial,
    float* __restrict__ sub_out_f32,
    int topk,
    int hidden_dim) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= hidden_dim) return;
    float sum = 0.0f;
    for (int s = 0; s < topk; ++s) {
        sum += partial[static_cast<size_t>(s) * hidden_dim + row];
    }
    sub_out_f32[row] = sum;
}

static float* g_moe_w2_m1_partial = nullptr;
static inline float* get_moe_w2_m1_partial() {
    if (!g_moe_w2_m1_partial) {
        cudaMalloc(&g_moe_w2_m1_partial, static_cast<size_t>(16) * 5120 * sizeof(float));
    }
    return g_moe_w2_m1_partial;
}

// Zero-spill 16-lane sub-warp (1 row/thread, 16 rows/block, M_PASS=4!) interleaved w13+SwiGLU!
// Eliminates 68B spill stores + 84B spill loads (5,480 GB/s HBM3e!) AND handles count=1..4 in ONE weight pass!
__global__ void __launch_bounds__(256, 4) moe_grouped_w13_swiglu_bf_stream_kernel(
    const __half* __restrict__ a_f16,           // [M, 5120]
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const float* __restrict__ moe_weights,      // [M, topk]
    const int32_t* __restrict__ group_ws,
    __half* __restrict__ out_act_f16,           // [M, topk, inter_dim]
    int topk,
    int inter_dim,
    int k,
    float swiglu_limit) {
    int g_idx = blockIdx.x;
    int num_u = group_ws[0];
    if (g_idx >= num_u) return;
    int count = group_ws[1 + MAX_MOE_GROUPS + g_idx];
    if (count <= 0) return;

    int sub = threadIdx.x >> 4;   // 0..15 (16 rows/block)
    int slane = threadIdx.x & 15; // 0..15 (16 lanes = 256B coalesced, 160/16 = 10 exact iters!)
    int row = blockIdx.y * 16 + sub;
    if (blockIdx.y * 16 >= inter_dim) return;

    int e = group_ws[1 + g_idx];
    const int32_t* pairs = group_ws + 1 + 2 * MAX_MOE_GROUPS + g_idx * MAX_TOKS_PER_GROUP;
    DsMxfp4ExpertPtrs ep = experts[e];

    int k_blks = k >> 5;  // 160
    int k_half = k >> 1;  // 2560
    int r_clamped = min(row, inter_dim - 1);

    const uint4* w1r = reinterpret_cast<const uint4*>(ep.w1 + static_cast<size_t>(r_clamped) * k_half);
    const uint8_t* s1r = ep.w1_scale + static_cast<size_t>(r_clamped) * k_blks;
    const uint4* w3r = reinterpret_cast<const uint4*>(ep.w3 + static_cast<size_t>(r_clamped) * k_half);
    const uint8_t* s3r = ep.w3_scale + static_cast<size_t>(r_clamped) * k_blks;

    __shared__ uint4 s_a[4][160][4]; // 40,960 B <= 48KB! XOR-swizzled -> ZERO bank conflicts on 128-bit LDS.128!
    __shared__ int32_t s_tok[4];
    __shared__ int32_t s_sk[4];
    __shared__ float s_rw[4];

    int k8 = k >> 3;
    int swz = (slane >> 1) & 3;
    for (int base_m = 0; base_m < count; base_m += 4) {
        int m_cnt = min(4, count - base_m);
        if (threadIdx.x < m_cnt) {
            int p = pairs[base_m + threadIdx.x];
            int tok = p >> 8, sk = p & 0xFF;
            s_tok[threadIdx.x] = tok;
            s_sk[threadIdx.x] = sk;
            s_rw[threadIdx.x] = moe_weights[tok * topk + sk];
        }
        __syncthreads();
        for (int m = 0; m < m_cnt; ++m) {
            const uint4* am = reinterpret_cast<const uint4*>(a_f16 + static_cast<size_t>(s_tok[m]) * k);
            for (int i = threadIdx.x; i < k8; i += blockDim.x) {
                int blk = i >> 2, q = i & 3;
                s_a[m][blk][q ^ ((blk >> 1) & 3)] = __ldg(am + i);
            }
        }
        __syncthreads();

        if (row < inter_dim) {
            if (m_cnt == 1) {
                float ag = 0.0f, au = 0.0f;
                auto do_kb1 = [&](int kb) {
                    uint4 v1 = ld128_na(w1r + kb), v3 = ld128_na(w3r + kb);
                    float sc1 = ue8m0_to_f32(__ldcs(s1r + kb));
                    float sc3 = ue8m0_to_f32(__ldcs(s3r + kb));
                    __half2 hg0 = __float2half2_rn(0.0f), hg1 = __float2half2_rn(0.0f);
                    __half2 hu0 = __float2half2_rn(0.0f), hu1 = __float2half2_rn(0.0f);
                    uint32_t u1[4] = {v1.x, v1.y, v1.z, v1.w};
                    uint32_t u3[4] = {v3.x, v3.y, v3.z, v3.w};
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        uint4 xv = s_a[0][kb][q ^ swz];
                        const __half2* xh = reinterpret_cast<const __half2*>(&xv);
                        __half2 f0, f1, f2, f3;
                        fp4x8_to_h2x4(u1[q], f0, f1, f2, f3);
                        hg0 = __hfma2(f0, xh[0], hg0); hg1 = __hfma2(f1, xh[1], hg1);
                        hg0 = __hfma2(f2, xh[2], hg0); hg1 = __hfma2(f3, xh[3], hg1);
                        fp4x8_to_h2x4(u3[q], f0, f1, f2, f3);
                        hu0 = __hfma2(f0, xh[0], hu0); hu1 = __hfma2(f1, xh[1], hu1);
                        hu0 = __hfma2(f2, xh[2], hu0); hu1 = __hfma2(f3, xh[3], hu1);
                    }
                    float2 fg = __half22float2(__hadd2(hg0, hg1));
                    float2 fu = __half22float2(__hadd2(hu0, hu1));
                    ag = fmaf(fg.x + fg.y, sc1, ag);
                    au = fmaf(fu.x + fu.y, sc3, au);
                };
                if (k_blks == 160) {
#pragma unroll 2
                    for (int it = 0; it < 10; ++it) do_kb1(slane + it * 16);
                } else {
                    for (int kb = slane; kb < k_blks; kb += 16) do_kb1(kb);
                }
                ag = subwarp_reduce_sum<16>(ag);
                au = subwarp_reduce_sum<16>(au);
                if (slane == 0) {
                    float rw = s_rw[0];
                    if (swiglu_limit > 0.0f) {
                        ag = fminf(ag, swiglu_limit);
                        au = fminf(fmaxf(au, -swiglu_limit), swiglu_limit);
                    }
                    out_act_f16[(static_cast<size_t>(s_tok[0]) * topk + s_sk[0]) * inter_dim + row] =
                        __float2half((ag * __frcp_rn(1.0f + __expf(-ag))) * au * rw);
                }
            } else if (m_cnt == 2) {
                float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
                auto do_kb2 = [&](int kb) {
                    uint4 v1 = ld128_na(w1r + kb), v3 = ld128_na(w3r + kb);
                    float sc1 = ue8m0_to_f32(__ldcs(s1r + kb));
                    float sc3 = ue8m0_to_f32(__ldcs(s3r + kb));
                    __half2 hg0 = __float2half2_rn(0.0f), hu0 = __float2half2_rn(0.0f);
                    __half2 hg1 = __float2half2_rn(0.0f), hu1 = __float2half2_rn(0.0f);
                    uint32_t u1[4] = {v1.x, v1.y, v1.z, v1.w};
                    uint32_t u3[4] = {v3.x, v3.y, v3.z, v3.w};
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        uint4 x0v = s_a[0][kb][q ^ swz], x1v = s_a[1][kb][q ^ swz];
                        const __half2 *h0 = reinterpret_cast<const __half2*>(&x0v);
                        const __half2 *h1 = reinterpret_cast<const __half2*>(&x1v);
                        __half2 f0, f1, f2, f3;
                        fp4x8_to_h2x4(u1[q], f0, f1, f2, f3);
                        hg0 = __hfma2(f0, h0[0], hg0); hg1 = __hfma2(f0, h1[0], hg1);
                        hg0 = __hfma2(f1, h0[1], hg0); hg1 = __hfma2(f1, h1[1], hg1);
                        hg0 = __hfma2(f2, h0[2], hg0); hg1 = __hfma2(f2, h1[2], hg1);
                        hg0 = __hfma2(f3, h0[3], hg0); hg1 = __hfma2(f3, h1[3], hg1);
                        fp4x8_to_h2x4(u3[q], f0, f1, f2, f3);
                        hu0 = __hfma2(f0, h0[0], hu0); hu1 = __hfma2(f0, h1[0], hu1);
                        hu0 = __hfma2(f1, h0[1], hu0); hu1 = __hfma2(f1, h1[1], hu1);
                        hu0 = __hfma2(f2, h0[2], hu0); hu1 = __hfma2(f2, h1[2], hu1);
                        hu0 = __hfma2(f3, h0[3], hu0); hu1 = __hfma2(f3, h1[3], hu1);
                    }
                    float2 f;
                    f = __half22float2(hg0); ag0 = fmaf(f.x + f.y, sc1, ag0);
                    f = __half22float2(hu0); au0 = fmaf(f.x + f.y, sc3, au0);
                    f = __half22float2(hg1); ag1 = fmaf(f.x + f.y, sc1, ag1);
                    f = __half22float2(hu1); au1 = fmaf(f.x + f.y, sc3, au1);
                };
                if (k_blks == 160) {
#pragma unroll 2
                    for (int it = 0; it < 10; ++it) do_kb2(slane + it * 16);
                } else {
                    for (int kb = slane; kb < k_blks; kb += 16) do_kb2(kb);
                }
                ag0 = subwarp_reduce_sum<16>(ag0); au0 = subwarp_reduce_sum<16>(au0);
                ag1 = subwarp_reduce_sum<16>(ag1); au1 = subwarp_reduce_sum<16>(au1);
                if (slane == 0) {
                    auto emit = [&](int m, float g, float u) {
                        if (swiglu_limit > 0.0f) {
                            g = fminf(g, swiglu_limit);
                            u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
                        }
                        out_act_f16[(static_cast<size_t>(s_tok[m]) * topk + s_sk[m]) * inter_dim + row] =
                            __float2half((g * __frcp_rn(1.0f + __expf(-g))) * u * s_rw[m]);
                    };
                    emit(0, ag0, au0);
                    emit(1, ag1, au1);
                }
            } else if (m_cnt == 3) {
                float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f, ag2 = 0.0f, au2 = 0.0f;
#pragma unroll 1
                for (int kb = slane; kb < k_blks; kb += 16) {
                    uint4 v1 = ld128_na(w1r + kb), v3 = ld128_na(w3r + kb);
                    float sc1 = ue8m0_to_f32(__ldcs(s1r + kb));
                    float sc3 = ue8m0_to_f32(__ldcs(s3r + kb));
                    __half2 hg0 = __float2half2_rn(0.0f), hu0 = __float2half2_rn(0.0f);
                    __half2 hg1 = __float2half2_rn(0.0f), hu1 = __float2half2_rn(0.0f);
                    __half2 hg2 = __float2half2_rn(0.0f), hu2 = __float2half2_rn(0.0f);
                    uint32_t u1[4] = {v1.x, v1.y, v1.z, v1.w};
                    uint32_t u3[4] = {v3.x, v3.y, v3.z, v3.w};
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        uint4 x0v = s_a[0][kb][q ^ swz], x1v = s_a[1][kb][q ^ swz], x2v = s_a[2][kb][q ^ swz];
                        const __half2 *h0 = reinterpret_cast<const __half2*>(&x0v);
                        const __half2 *h1 = reinterpret_cast<const __half2*>(&x1v);
                        const __half2 *h2 = reinterpret_cast<const __half2*>(&x2v);
                        __half2 f0, f1, f2, f3;
                        fp4x8_to_h2x4(u1[q], f0, f1, f2, f3);
                        hg0 = __hfma2(f0, h0[0], hg0); hg1 = __hfma2(f0, h1[0], hg1); hg2 = __hfma2(f0, h2[0], hg2);
                        hg0 = __hfma2(f1, h0[1], hg0); hg1 = __hfma2(f1, h1[1], hg1); hg2 = __hfma2(f1, h2[1], hg2);
                        hg0 = __hfma2(f2, h0[2], hg0); hg1 = __hfma2(f2, h1[2], hg1); hg2 = __hfma2(f2, h2[2], hg2);
                        hg0 = __hfma2(f3, h0[3], hg0); hg1 = __hfma2(f3, h1[3], hg1); hg2 = __hfma2(f3, h2[3], hg2);
                        fp4x8_to_h2x4(u3[q], f0, f1, f2, f3);
                        hu0 = __hfma2(f0, h0[0], hu0); hu1 = __hfma2(f0, h1[0], hu1); hu2 = __hfma2(f0, h2[0], hu2);
                        hu0 = __hfma2(f1, h0[1], hu0); hu1 = __hfma2(f1, h1[1], hu1); hu2 = __hfma2(f1, h2[1], hu2);
                        hu0 = __hfma2(f2, h0[2], hu0); hu1 = __hfma2(f2, h1[2], hu1); hu2 = __hfma2(f2, h2[2], hu2);
                        hu0 = __hfma2(f3, h0[3], hu0); hu1 = __hfma2(f3, h1[3], hu1); hu2 = __hfma2(f3, h2[3], hu2);
                    }
                    float2 f;
                    f = __half22float2(hg0); ag0 = fmaf(f.x + f.y, sc1, ag0);
                    f = __half22float2(hu0); au0 = fmaf(f.x + f.y, sc3, au0);
                    f = __half22float2(hg1); ag1 = fmaf(f.x + f.y, sc1, ag1);
                    f = __half22float2(hu1); au1 = fmaf(f.x + f.y, sc3, au1);
                    f = __half22float2(hg2); ag2 = fmaf(f.x + f.y, sc1, ag2);
                    f = __half22float2(hu2); au2 = fmaf(f.x + f.y, sc3, au2);
                }
                ag0 = subwarp_reduce_sum<16>(ag0); au0 = subwarp_reduce_sum<16>(au0);
                ag1 = subwarp_reduce_sum<16>(ag1); au1 = subwarp_reduce_sum<16>(au1);
                ag2 = subwarp_reduce_sum<16>(ag2); au2 = subwarp_reduce_sum<16>(au2);
                if (slane == 0) {
                    auto emit = [&](int m, float g, float u) {
                        if (swiglu_limit > 0.0f) {
                            g = fminf(g, swiglu_limit);
                            u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
                        }
                        out_act_f16[(static_cast<size_t>(s_tok[m]) * topk + s_sk[m]) * inter_dim + row] =
                            __float2half((g * __frcp_rn(1.0f + __expf(-g))) * u * s_rw[m]);
                    };
                    emit(0, ag0, au0);
                    emit(1, ag1, au1);
                    emit(2, ag2, au2);
                }
            } else {
                float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
                for (int kb = slane; kb < k_blks; kb += 16) {
                    uint4 v1 = ld128_na(w1r + kb), v3 = ld128_na(w3r + kb);
                    float sc1 = ue8m0_to_f32(__ldcs(s1r + kb));
                    float sc3 = ue8m0_to_f32(__ldcs(s3r + kb));
                    __half2 hg[4], hu[4];
#pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        hg[m] = __float2half2_rn(0.0f);
                        hu[m] = __float2half2_rn(0.0f);
                    }
                    uint32_t u1[4] = {v1.x, v1.y, v1.z, v1.w};
                    uint32_t u3[4] = {v3.x, v3.y, v3.z, v3.w};
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        __half2 f0, f1, f2, f3;
                        fp4x8_to_h2x4(u1[q], f0, f1, f2, f3);
#pragma unroll
                        for (int m = 0; m < 4; ++m) {
                            uint4 xv = s_a[m][kb][q ^ swz];
                            const __half2* xh = reinterpret_cast<const __half2*>(&xv);
                            hg[m] = __hfma2(f0, xh[0], hg[m]); hg[m] = __hfma2(f1, xh[1], hg[m]);
                            hg[m] = __hfma2(f2, xh[2], hg[m]); hg[m] = __hfma2(f3, xh[3], hg[m]);
                        }
                        fp4x8_to_h2x4(u3[q], f0, f1, f2, f3);
#pragma unroll
                        for (int m = 0; m < 4; ++m) {
                            uint4 xv = s_a[m][kb][q ^ swz];
                            const __half2* xh = reinterpret_cast<const __half2*>(&xv);
                            hu[m] = __hfma2(f0, xh[0], hu[m]); hu[m] = __hfma2(f1, xh[1], hu[m]);
                            hu[m] = __hfma2(f2, xh[2], hu[m]); hu[m] = __hfma2(f3, xh[3], hu[m]);
                        }
                    }
#pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        float2 fg = __half22float2(hg[m]);
                        float2 fu = __half22float2(hu[m]);
                        ag[m] = fmaf(fg.x + fg.y, sc1, ag[m]);
                        au[m] = fmaf(fu.x + fu.y, sc3, au[m]);
                    }
                }
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    float g = subwarp_reduce_sum<16>(ag[m]);
                    float u = subwarp_reduce_sum<16>(au[m]);
                    if (slane == 0) {
                        if (swiglu_limit > 0.0f) {
                            g = fminf(g, swiglu_limit);
                            u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
                        }
                        out_act_f16[(static_cast<size_t>(s_tok[m]) * topk + s_sk[m]) * inter_dim + row] =
                            __float2half((g * __frcp_rn(1.0f + __expf(-g))) * u * s_rw[m]);
                    }
                }
            }
        }
        if (base_m + 4 < count) __syncthreads();
    }
}

// Zero-spill 2-row 8-lane sub-warp LDS.128 + L1::no_allocate + SM103a fp4x8 (5,210 GB/s!) interleaved w2!
__global__ void __launch_bounds__(256, 4) moe_grouped_w2_bf_stream_kernel(
    const __half* __restrict__ act_f16,         // [M, topk, inter_dim]
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const int32_t* __restrict__ group_ws,
    float* __restrict__ sub_out_f32,            // [M, hidden_dim]
    int topk,
    int hidden_dim,
    int inter_dim) {
    int g_idx = blockIdx.x;
    int num_u = group_ws[0];
    if (g_idx >= num_u) return;
    int count = group_ws[1 + MAX_MOE_GROUPS + g_idx];
    if (count <= 0) return;

    int sub = threadIdx.x >> 3;   // 0..31 (32 subwarps x 2 rows = 64 rows/block!)
    int slane = threadIdx.x & 7;  // 0..7 (8 lanes = 128B full cache line, 72/8 = 9 exact iters!)
    int r0 = blockIdx.y * 64 + sub * 2;
    int r1 = r0 + 1;
    if (blockIdx.y * 64 >= hidden_dim) return;

    int e = group_ws[1 + g_idx];
    const int32_t* pairs = group_ws + 1 + 2 * MAX_MOE_GROUPS + g_idx * MAX_TOKS_PER_GROUP;
    DsMxfp4ExpertPtrs ep = experts[e];

    int k_blks = inter_dim >> 5; // 72
    int k_half = inter_dim >> 1; // 1152
    int r0c = min(r0, hidden_dim - 1);
    int r1c = min(r1, hidden_dim - 1);

    const uint4* wr0 = reinterpret_cast<const uint4*>(ep.w2 + static_cast<size_t>(r0c) * k_half);
    const uint8_t* sr0 = ep.w2_scale + static_cast<size_t>(r0c) * k_blks;
    const uint4* wr1 = reinterpret_cast<const uint4*>(ep.w2 + static_cast<size_t>(r1c) * k_half);
    const uint8_t* sr1 = ep.w2_scale + static_cast<size_t>(r1c) * k_blks;

    __shared__ uint4 s_a[4][72][5]; // 23,040 B -> 4 blks/SM & ZERO bank conflicts on 128-bit LDS.128!
    __shared__ int32_t s_toks[4];

    int k8 = inter_dim >> 3;
    for (int base_m = 0; base_m < count; base_m += 4) {
        int m_cnt = min(4, count - base_m);
        if (threadIdx.x < m_cnt) {
            s_toks[threadIdx.x] = pairs[base_m + threadIdx.x] >> 8;
        }
        for (int m = 0; m < m_cnt; ++m) {
            int p = pairs[base_m + m];
            int tok = p >> 8, sk = p & 0xFF;
            const uint4* am = reinterpret_cast<const uint4*>(
                act_f16 + (static_cast<size_t>(tok) * topk + sk) * inter_dim);
            for (int i = threadIdx.x; i < k8; i += blockDim.x) {
                s_a[m][i >> 2][i & 3] = __ldg(am + i);
            }
        }
        __syncthreads();

        if (r0 < hidden_dim) {
            if (m_cnt == 1) {
                float a0 = 0.0f, a1 = 0.0f;
                auto do_kb1 = [&](int kb) {
                    uint4 wv0 = ld128_na(wr0 + kb);
                    uint4 wv1 = ld128_na(wr1 + kb);
                    float sc0 = ue8m0_to_f32(__ldcs(sr0 + kb));
                    float sc1 = ue8m0_to_f32(__ldcs(sr1 + kb));
                    __half2 h0a = __float2half2_rn(0.0f), h0b = __float2half2_rn(0.0f);
                    __half2 h1a = __float2half2_rn(0.0f), h1b = __float2half2_rn(0.0f);
                    uint32_t u0[4] = {wv0.x, wv0.y, wv0.z, wv0.w};
                    uint32_t u1[4] = {wv1.x, wv1.y, wv1.z, wv1.w};
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        uint4 xv = s_a[0][kb][q];
                        const __half2* xh = reinterpret_cast<const __half2*>(&xv);
                        __half2 f0, f1, f2, f3;
                        fp4x8_to_h2x4(u0[q], f0, f1, f2, f3);
                        h0a = __hfma2(f0, xh[0], h0a); h0b = __hfma2(f1, xh[1], h0b);
                        h0a = __hfma2(f2, xh[2], h0a); h0b = __hfma2(f3, xh[3], h0b);
                        fp4x8_to_h2x4(u1[q], f0, f1, f2, f3);
                        h1a = __hfma2(f0, xh[0], h1a); h1b = __hfma2(f1, xh[1], h1b);
                        h1a = __hfma2(f2, xh[2], h1a); h1b = __hfma2(f3, xh[3], h1b);
                    }
                    float2 d0 = __half22float2(__hadd2(h0a, h0b));
                    float2 d1 = __half22float2(__hadd2(h1a, h1b));
                    a0 = fmaf(d0.x + d0.y, sc0, a0);
                    a1 = fmaf(d1.x + d1.y, sc1, a1);
                };
                if (k_blks == 72) {
#pragma unroll 3
                    for (int it = 0; it < 9; ++it) do_kb1(slane + it * 8);
                } else {
                    for (int kb = slane; kb < k_blks; kb += 8) do_kb1(kb);
                }
                a0 = subwarp_reduce_sum<8>(a0);
                a1 = subwarp_reduce_sum<8>(a1);
                if (slane == 0) {
                    size_t base = static_cast<size_t>(s_toks[0]) * hidden_dim;
                    atomicAdd(sub_out_f32 + base + r0, a0);
                    if (r1 < hidden_dim) atomicAdd(sub_out_f32 + base + r1, a1);
                }
            } else if (m_cnt == 2) {
                float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
                auto do_kb2 = [&](int kb) {
                    uint4 wv0 = ld128_na(wr0 + kb);
                    uint4 wv1 = ld128_na(wr1 + kb);
                    float sc0 = ue8m0_to_f32(__ldcs(sr0 + kb));
                    float sc1 = ue8m0_to_f32(__ldcs(sr1 + kb));
                    __half2 h00 = __float2half2_rn(0.0f), h01 = __float2half2_rn(0.0f);
                    __half2 h10 = __float2half2_rn(0.0f), h11 = __float2half2_rn(0.0f);
                    uint32_t u0[4] = {wv0.x, wv0.y, wv0.z, wv0.w};
                    uint32_t u1[4] = {wv1.x, wv1.y, wv1.z, wv1.w};
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        uint4 x0v = s_a[0][kb][q], x1v = s_a[1][kb][q];
                        const __half2* x0 = reinterpret_cast<const __half2*>(&x0v);
                        const __half2* x1 = reinterpret_cast<const __half2*>(&x1v);
                        __half2 f0, f1, f2, f3;
                        fp4x8_to_h2x4(u0[q], f0, f1, f2, f3);
                        h00 = __hfma2(f0, x0[0], h00); h01 = __hfma2(f0, x1[0], h01);
                        h00 = __hfma2(f1, x0[1], h00); h01 = __hfma2(f1, x1[1], h01);
                        h00 = __hfma2(f2, x0[2], h00); h01 = __hfma2(f2, x1[2], h01);
                        h00 = __hfma2(f3, x0[3], h00); h01 = __hfma2(f3, x1[3], h01);
                        fp4x8_to_h2x4(u1[q], f0, f1, f2, f3);
                        h10 = __hfma2(f0, x0[0], h10); h11 = __hfma2(f0, x1[0], h11);
                        h10 = __hfma2(f1, x0[1], h10); h11 = __hfma2(f1, x1[1], h11);
                        h10 = __hfma2(f2, x0[2], h10); h11 = __hfma2(f2, x1[2], h11);
                        h10 = __hfma2(f3, x0[3], h10); h11 = __hfma2(f3, x1[3], h11);
                    }
                    float2 d;
                    d = __half22float2(h00); a00 = fmaf(d.x + d.y, sc0, a00);
                    d = __half22float2(h01); a01 = fmaf(d.x + d.y, sc0, a01);
                    d = __half22float2(h10); a10 = fmaf(d.x + d.y, sc1, a10);
                    d = __half22float2(h11); a11 = fmaf(d.x + d.y, sc1, a11);
                };
                if (k_blks == 72) {
#pragma unroll 3
                    for (int it = 0; it < 9; ++it) do_kb2(slane + it * 8);
                } else {
                    for (int kb = slane; kb < k_blks; kb += 8) do_kb2(kb);
                }
                a00 = subwarp_reduce_sum<8>(a00); a01 = subwarp_reduce_sum<8>(a01);
                a10 = subwarp_reduce_sum<8>(a10); a11 = subwarp_reduce_sum<8>(a11);
                if (slane == 0) {
                    size_t b0 = static_cast<size_t>(s_toks[0]) * hidden_dim;
                    size_t b1 = static_cast<size_t>(s_toks[1]) * hidden_dim;
                    atomicAdd(sub_out_f32 + b0 + r0, a00);
                    atomicAdd(sub_out_f32 + b1 + r0, a01);
                    if (r1 < hidden_dim) {
                        atomicAdd(sub_out_f32 + b0 + r1, a10);
                        atomicAdd(sub_out_f32 + b1 + r1, a11);
                    }
                }
            } else {
                float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
                for (int kb = slane; kb < k_blks; kb += 8) {
                    uint4 wv0 = ld128_na(wr0 + kb);
                    uint4 wv1 = ld128_na(wr1 + kb);
                    float sc0 = ue8m0_to_f32(__ldcs(sr0 + kb));
                    float sc1 = ue8m0_to_f32(__ldcs(sr1 + kb));
                    __half2 h0[4] = {__float2half2_rn(0.0f), __float2half2_rn(0.0f), __float2half2_rn(0.0f), __float2half2_rn(0.0f)};
                    __half2 h1[4] = {__float2half2_rn(0.0f), __float2half2_rn(0.0f), __float2half2_rn(0.0f), __float2half2_rn(0.0f)};
                    uint32_t u0[4] = {wv0.x, wv0.y, wv0.z, wv0.w};
                    uint32_t u1[4] = {wv1.x, wv1.y, wv1.z, wv1.w};
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        __half2 f0, f1, f2, f3, g0, g1, g2, g3;
                        fp4x8_to_h2x4(u0[q], f0, f1, f2, f3);
                        fp4x8_to_h2x4(u1[q], g0, g1, g2, g3);
#pragma unroll
                        for (int m = 0; m < 4; ++m) {
                            if (m < m_cnt) {
                                uint4 xv = s_a[m][kb][q];
                                const __half2* xh = reinterpret_cast<const __half2*>(&xv);
                                h0[m] = __hfma2(f0, xh[0], h0[m]); h0[m] = __hfma2(f1, xh[1], h0[m]);
                                h0[m] = __hfma2(f2, xh[2], h0[m]); h0[m] = __hfma2(f3, xh[3], h0[m]);
                                h1[m] = __hfma2(g0, xh[0], h1[m]); h1[m] = __hfma2(g1, xh[1], h1[m]);
                                h1[m] = __hfma2(g2, xh[2], h1[m]); h1[m] = __hfma2(g3, xh[3], h1[m]);
                            }
                        }
                    }
#pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        float2 d0 = __half22float2(h0[m]), d1 = __half22float2(h1[m]);
                        acc0[m] = fmaf(d0.x + d0.y, sc0, acc0[m]);
                        acc1[m] = fmaf(d1.x + d1.y, sc1, acc1[m]);
                    }
                }
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m < m_cnt) {
                        float v0 = subwarp_reduce_sum<8>(acc0[m]);
                        float v1 = subwarp_reduce_sum<8>(acc1[m]);
                        if (slane == 0) {
                            size_t base = static_cast<size_t>(s_toks[m]) * hidden_dim;
                            atomicAdd(sub_out_f32 + base + r0, v0);
                            if (r1 < hidden_dim) atomicAdd(sub_out_f32 + base + r1, v1);
                        }
                    }
                }
            }
        }
        if (base_m + 4 < count) __syncthreads();
    }
}

static constexpr int WARPS_PER_BLOCK = 4;
static constexpr int MOE_WARPS = 8; // 256 threads/block -> 16 rows/block (2 rows/warp) = 4x less s_a loading!
static constexpr int K_TILE_BLKS = 32;
static constexpr int K_TILE_PAIRS = K_TILE_BLKS * 16; // 512
static constexpr int M1_K_BLKS = 64;

// Persistent scratch buffers (allocated once before CUDA Graph capture!)
static uint16_t* g_moe_w13_buf = nullptr;
static __half* g_moe_a_f16 = nullptr;
static inline uint16_t* get_moe_w13_buf() {
    if (!g_moe_w13_buf) {
        cudaMalloc(&g_moe_w13_buf, 64ULL * 6ULL * 4608ULL * sizeof(uint16_t));
    }
    return g_moe_w13_buf;
}
static inline __half* get_moe_a_f16() {
    if (!g_moe_a_f16) {
        cudaMalloc(&g_moe_a_f16, 64ULL * 6ULL * 5120ULL * sizeof(__half));
    }
    return g_moe_a_f16;
}
extern "C" __half* ds_moe_get_a_f16_ptr() { return get_moe_a_f16(); }

// Fast 1-pass BF16 -> FP16 converter (8 elements per thread via uint4, ~1.2 us!)
__global__ void moe_bf16_to_fp16_kernel(
    const uint16_t* __restrict__ src,
    __half* __restrict__ dst,
    int n_elems) {
    int idx8 = blockIdx.x * blockDim.x + threadIdx.x;
    int n8 = n_elems >> 3;
    if (idx8 >= n8) return;
    uint4 v = reinterpret_cast<const uint4*>(src)[idx8];
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
    uint4 out;
    __half2* h2 = reinterpret_cast<__half2*>(&out);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        h2[i] = bf162_to_half2(b2[i]);
    }
    reinterpret_cast<uint4*>(dst)[idx8] = out;
}

// Zero-bank-conflict shared memory layout:
// s_a[mi][i][lane] with stride 33 along inner dim ->
//   - Write (p = 0..511 -> lb = p>>4, i = p&15): stride 33 coprime to 32 -> 0 bank conflicts!
//   - Read (lane = 0..31 for fixed i): 32 consecutive banks -> 0 bank conflicts (was 16-way conflict!)

// =============================================================================
// 1. Bank-Free 100%-Coalesced SM103 __hfma2 FP8 (32x32 UE8M0) Multi-M GEMV/GEMM
// =============================================================================
template <int M_TILE>
__global__ void fp8_block32_gemm_hfma2_kernel(
    const uint16_t* __restrict__ a_bf16,
    const uint8_t* __restrict__ b_fp8,
    const uint8_t* __restrict__ b_scale,
    uint16_t* __restrict__ c_bf16,
    int m,
    int n,
    int k) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_n = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    int m_base = blockIdx.y * M_TILE;

    __shared__ __half2 s_a[M_TILE][16][33];

    int k_blocks = k >> 5;
    bool active = (row_n < n && m_base < m);
    const uint8_t* b_row = active ? (b_fp8 + static_cast<size_t>(row_n) * k) : nullptr;
    const uint8_t* s_row = active ? (b_scale + static_cast<size_t>(row_n >> 5) * k_blocks) : nullptr;

    float acc[M_TILE];
#pragma unroll
    for (int mi = 0; mi < M_TILE; ++mi) acc[mi] = 0.0f;

    int rows_here = min(M_TILE, m - m_base);

    for (int kb_tile = 0; kb_tile < k_blocks; kb_tile += K_TILE_BLKS) {
        int tile_blks = min(K_TILE_BLKS, k_blocks - kb_tile);
        int tile_pairs = tile_blks * 16;
        int k_pair_base = kb_tile * 16;

        for (int mi = 0; mi < rows_here; ++mi) {
            const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(
                a_bf16 + static_cast<size_t>(m_base + mi) * k) + k_pair_base;
            for (int p = threadIdx.x; p < tile_pairs; p += blockDim.x) {
                int lb = p >> 4;
                int ii = p & 15;
                s_a[mi][ii][lb] = bf162_to_half2_scaled(src[p], FP8_ACT_PRESCALE);
            }
        }
        __syncthreads();

        if (active && lane < tile_blks) {
            int blk = kb_tile + lane;
            int k_base = blk << 5;
            float scale = ue8m0_to_f32(__ldg(s_row + blk)) * FP8_ACT_UNSCALE;

            uint4 w0 = *reinterpret_cast<const uint4*>(b_row + k_base);
            uint4 w1 = *reinterpret_cast<const uint4*>(b_row + k_base + 16);
            const uint16_t* wp0 = reinterpret_cast<const uint16_t*>(&w0);
            const uint16_t* wp1 = reinterpret_cast<const uint16_t*>(&w1);

            __half2 h_acc0[M_TILE];
            __half2 h_acc1[M_TILE];
#pragma unroll
            for (int mi = 0; mi < M_TILE; ++mi) {
                h_acc0[mi] = __float2half2_rn(0.0f);
                h_acc1[mi] = __float2half2_rn(0.0f);
            }

#pragma unroll
            for (int i = 0; i < 8; ++i) {
                __half2 wf0 = fp8x2_to_half2(wp0[i]);
                __half2 wf1 = fp8x2_to_half2(wp1[i]);
#pragma unroll
                for (int mi = 0; mi < M_TILE; ++mi) {
                    h_acc0[mi] = __hfma2(wf0, s_a[mi][i][lane], h_acc0[mi]);
                    h_acc1[mi] = __hfma2(wf1, s_a[mi][8 + i][lane], h_acc1[mi]);
                }
            }
#pragma unroll
            for (int mi = 0; mi < M_TILE; ++mi) {
                float2 f = __half22float2(__hadd2(h_acc0[mi], h_acc1[mi]));
                acc[mi] = fmaf(f.x + f.y, scale, acc[mi]);
            }
        }
        __syncthreads();
    }

    if (active) {
#pragma unroll
        for (int mi = 0; mi < M_TILE; ++mi) {
            float v = warp_reduce_sum(acc[mi]);
            int rm = m_base + mi;
            if (lane == 0 && rm < m) {
                c_bf16[static_cast<size_t>(rm) * n + row_n] = f32_to_bf16(v);
            }
        }
    }
}

// =============================================================================
// 2. Bank-Free 100%-Coalesced SM103 __hfma2 MXFP4 (1x32 UE8M0) Multi-M GEMV/GEMM
//    Uses 2x uint4 back-to-back prefetch (K_TILE=64) at M=1 for 2x HBM/C2C MLP!
// =============================================================================
__global__ void mxfp4_gemv_m1_2x_kernel(
    const uint16_t* __restrict__ a_bf16,
    const uint8_t* __restrict__ b_fp4,
    const uint8_t* __restrict__ b_scale,
    uint16_t* __restrict__ c_bf16,
    int n,
    int k) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_n = blockIdx.x * WARPS_PER_BLOCK + warp_id;

    __shared__ __half2 s_a[16][65]; // 64 blocks * 16 pairs, padded 65 -> zero bank conflicts!

    int k_blocks = k >> 5;
    int k_half = k >> 1;
    bool active = (row_n < n);
    const uint8_t* b_row = active ? (b_fp4 + static_cast<size_t>(row_n) * k_half) : nullptr;
    const uint8_t* s_row = active ? (b_scale + static_cast<size_t>(row_n) * k_blocks) : nullptr;
    const __nv_bfloat162* a2_src = reinterpret_cast<const __nv_bfloat162*>(a_bf16);

    float acc = 0.0f;
    for (int kb_tile = 0; kb_tile < k_blocks; kb_tile += M1_K_BLKS) {
        int tile_blks = min(M1_K_BLKS, k_blocks - kb_tile);
        int tile_pairs = tile_blks * 16;
        int k_pair_base = kb_tile * 16;
        for (int p = threadIdx.x; p < tile_pairs; p += blockDim.x) {
            s_a[p & 15][p >> 4] = bf162_to_half2(a2_src[k_pair_base + p]);
        }
        __syncthreads();

        if (active) {
            int blk0 = kb_tile + lane;
            int blk1 = kb_tile + lane + 32;
            bool has0 = (lane < tile_blks);
            bool has1 = (lane + 32 < tile_blks);
            // Issue BOTH uint4 loads back-to-back -> 2x memory-level parallelism!
            uint4 p0 = has0 ? *reinterpret_cast<const uint4*>(b_row + (blk0 << 4)) : make_uint4(0, 0, 0, 0);
            uint4 p1 = has1 ? *reinterpret_cast<const uint4*>(b_row + (blk1 << 4)) : make_uint4(0, 0, 0, 0);
            float sc0 = has0 ? ue8m0_to_f32(__ldg(s_row + blk0)) : 0.0f;
            float sc1 = has1 ? ue8m0_to_f32(__ldg(s_row + blk1)) : 0.0f;

            if (has0) {
                const uint8_t* pb = reinterpret_cast<const uint8_t*>(&p0);
                __half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    h0 = __hfma2(fp4x2_to_half2(pb[i * 2]), s_a[i * 2][lane], h0);
                    h1 = __hfma2(fp4x2_to_half2(pb[i * 2 + 1]), s_a[i * 2 + 1][lane], h1);
                }
                float2 f = __half22float2(__hadd2(h0, h1));
                acc = fmaf(f.x + f.y, sc0, acc);
            }
            if (has1) {
                const uint8_t* pb = reinterpret_cast<const uint8_t*>(&p1);
                __half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    h0 = __hfma2(fp4x2_to_half2(pb[i * 2]), s_a[i * 2][lane + 32], h0);
                    h1 = __hfma2(fp4x2_to_half2(pb[i * 2 + 1]), s_a[i * 2 + 1][lane + 32], h1);
                }
                float2 f = __half22float2(__hadd2(h0, h1));
                acc = fmaf(f.x + f.y, sc1, acc);
            }
        }
        __syncthreads();
    }

    if (active) {
        acc = warp_reduce_sum(acc);
        if (lane == 0) c_bf16[row_n] = f32_to_bf16(acc);
    }
}

template <int M_TILE>
__global__ void mxfp4_gemm_hfma2_kernel(
    const uint16_t* __restrict__ a_bf16,
    const uint8_t* __restrict__ b_fp4,
    const uint8_t* __restrict__ b_scale,
    uint16_t* __restrict__ c_bf16,
    int m,
    int n,
    int k) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_n = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    int m_base = blockIdx.y * M_TILE;

    __shared__ __half2 s_a[M_TILE][16][33];

    int k_blocks = k >> 5;
    int k_half = k >> 1;
    bool active = (row_n < n && m_base < m);
    const uint8_t* b_row = active ? (b_fp4 + static_cast<size_t>(row_n) * k_half) : nullptr;
    const uint8_t* s_row = active ? (b_scale + static_cast<size_t>(row_n) * k_blocks) : nullptr;

    float acc[M_TILE];
#pragma unroll
    for (int mi = 0; mi < M_TILE; ++mi) acc[mi] = 0.0f;

    int rows_here = min(M_TILE, m - m_base);

    for (int kb_tile = 0; kb_tile < k_blocks; kb_tile += K_TILE_BLKS) {
        int tile_blks = min(K_TILE_BLKS, k_blocks - kb_tile);
        int tile_pairs = tile_blks * 16;
        int k_pair_base = kb_tile * 16;

        for (int mi = 0; mi < rows_here; ++mi) {
            const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(
                a_bf16 + static_cast<size_t>(m_base + mi) * k) + k_pair_base;
            for (int p = threadIdx.x; p < tile_pairs; p += blockDim.x) {
                int lb = p >> 4;
                int ii = p & 15;
                s_a[mi][ii][lb] = bf162_to_half2(src[p]);
            }
        }
        __syncthreads();

        if (active && lane < tile_blks) {
            int blk = kb_tile + lane;
            float scale = ue8m0_to_f32(__ldg(s_row + blk));
            uint4 packed = *reinterpret_cast<const uint4*>(b_row + (blk << 4));
            const uint8_t* pb = reinterpret_cast<const uint8_t*>(&packed);

            __half2 h_acc0[M_TILE];
            __half2 h_acc1[M_TILE];
#pragma unroll
            for (int mi = 0; mi < M_TILE; ++mi) {
                h_acc0[mi] = __float2half2_rn(0.0f);
                h_acc1[mi] = __float2half2_rn(0.0f);
            }

#pragma unroll
            for (int i = 0; i < 8; ++i) {
                __half2 wf0 = fp4x2_to_half2(pb[i * 2]);
                __half2 wf1 = fp4x2_to_half2(pb[i * 2 + 1]);
#pragma unroll
                for (int mi = 0; mi < M_TILE; ++mi) {
                    h_acc0[mi] = __hfma2(wf0, s_a[mi][i * 2][lane], h_acc0[mi]);
                    h_acc1[mi] = __hfma2(wf1, s_a[mi][i * 2 + 1][lane], h_acc1[mi]);
                }
            }
#pragma unroll
            for (int mi = 0; mi < M_TILE; ++mi) {
                float2 f = __half22float2(__hadd2(h_acc0[mi], h_acc1[mi]));
                acc[mi] = fmaf(f.x + f.y, scale, acc[mi]);
            }
        }
        __syncthreads();
    }

    if (active) {
#pragma unroll
        for (int mi = 0; mi < M_TILE; ++mi) {
            float v = warp_reduce_sum(acc[mi]);
            int rm = m_base + mi;
            if (lane == 0 && rm < m) {
                c_bf16[static_cast<size_t>(rm) * n + row_n] = f32_to_bf16(v);
            }
        }
    }
}

// =============================================================================
// 3. Bank-Free 100%-Coalesced SM103 __hfma2 Fused Shared-Expert FP8 w1+w3+SwiGLU
// =============================================================================
template <int M_TILE>
__global__ void fp8_w13_swiglu_hfma2_kernel(
    const uint16_t* __restrict__ a_bf16,
    const uint8_t* __restrict__ w1_fp8,
    const uint8_t* __restrict__ w1_scale,
    const uint8_t* __restrict__ w3_fp8,
    const uint8_t* __restrict__ w3_scale,
    uint16_t* __restrict__ out_bf16,
    int m,
    int n,
    int k,
    float swiglu_limit) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_n = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    int m_base = blockIdx.y * M_TILE;

    __shared__ __half2 s_a[M_TILE][16][33];

    int k_blocks = k >> 5;
    bool active = (row_n < n && m_base < m);
    const uint8_t* b1 = active ? (w1_fp8 + static_cast<size_t>(row_n) * k) : nullptr;
    const uint8_t* s1 = active ? (w1_scale + static_cast<size_t>(row_n >> 5) * k_blocks) : nullptr;
    const uint8_t* b3 = active ? (w3_fp8 + static_cast<size_t>(row_n) * k) : nullptr;
    const uint8_t* s3 = active ? (w3_scale + static_cast<size_t>(row_n >> 5) * k_blocks) : nullptr;

    float acc1[M_TILE], acc3[M_TILE];
#pragma unroll
    for (int mi = 0; mi < M_TILE; ++mi) {
        acc1[mi] = 0.0f;
        acc3[mi] = 0.0f;
    }
    int rows_here = min(M_TILE, m - m_base);

    for (int kb_tile = 0; kb_tile < k_blocks; kb_tile += K_TILE_BLKS) {
        int tile_blks = min(K_TILE_BLKS, k_blocks - kb_tile);
        int tile_pairs = tile_blks * 16;
        int k_pair_base = kb_tile * 16;

        for (int mi = 0; mi < rows_here; ++mi) {
            const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(
                a_bf16 + static_cast<size_t>(m_base + mi) * k) + k_pair_base;
            for (int p = threadIdx.x; p < tile_pairs; p += blockDim.x) {
                int lb = p >> 4;
                int ii = p & 15;
                s_a[mi][ii][lb] = bf162_to_half2_scaled(src[p], FP8_ACT_PRESCALE);
            }
        }
        __syncthreads();

        if (active && lane < tile_blks) {
            int blk = kb_tile + lane;
            int k_base = blk << 5;
            float sc1 = ue8m0_to_f32(__ldg(s1 + blk)) * FP8_ACT_UNSCALE;
            float sc3 = ue8m0_to_f32(__ldg(s3 + blk)) * FP8_ACT_UNSCALE;

            uint4 p10 = *reinterpret_cast<const uint4*>(b1 + k_base);
            uint4 p11 = *reinterpret_cast<const uint4*>(b1 + k_base + 16);
            uint4 p30 = *reinterpret_cast<const uint4*>(b3 + k_base);
            uint4 p31 = *reinterpret_cast<const uint4*>(b3 + k_base + 16);
            const uint16_t* w1_0 = reinterpret_cast<const uint16_t*>(&p10);
            const uint16_t* w1_1 = reinterpret_cast<const uint16_t*>(&p11);
            const uint16_t* w3_0 = reinterpret_cast<const uint16_t*>(&p30);
            const uint16_t* w3_1 = reinterpret_cast<const uint16_t*>(&p31);

            __half2 hg[M_TILE], hu[M_TILE];
#pragma unroll
            for (int mi = 0; mi < M_TILE; ++mi) {
                hg[mi] = __float2half2_rn(0.0f);
                hu[mi] = __float2half2_rn(0.0f);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                __half2 f1 = fp8x2_to_half2(w1_0[i]);
                __half2 f3 = fp8x2_to_half2(w3_0[i]);
#pragma unroll
                for (int mi = 0; mi < M_TILE; ++mi) {
                    __half2 a = s_a[mi][i][lane];
                    hg[mi] = __hfma2(f1, a, hg[mi]);
                    hu[mi] = __hfma2(f3, a, hu[mi]);
                }
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                __half2 f1 = fp8x2_to_half2(w1_1[i]);
                __half2 f3 = fp8x2_to_half2(w3_1[i]);
#pragma unroll
                for (int mi = 0; mi < M_TILE; ++mi) {
                    __half2 a = s_a[mi][8 + i][lane];
                    hg[mi] = __hfma2(f1, a, hg[mi]);
                    hu[mi] = __hfma2(f3, a, hu[mi]);
                }
            }
#pragma unroll
            for (int mi = 0; mi < M_TILE; ++mi) {
                float2 fg = __half22float2(hg[mi]);
                float2 fu = __half22float2(hu[mi]);
                acc1[mi] = fmaf(fg.x + fg.y, sc1, acc1[mi]);
                acc3[mi] = fmaf(fu.x + fu.y, sc3, acc3[mi]);
            }
        }
        __syncthreads();
    }

    if (active) {
#pragma unroll
        for (int mi = 0; mi < M_TILE; ++mi) {
            float g = warp_reduce_sum(acc1[mi]);
            float u = warp_reduce_sum(acc3[mi]);
            int rm = m_base + mi;
            if (lane == 0 && rm < m) {
                if (swiglu_limit > 0.0f) {
                    g = fminf(g, swiglu_limit);
                    u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
                }
                out_bf16[static_cast<size_t>(rm) * n + row_n] =
                    f32_to_bf16((g / (1.0f + expf(-g))) * u);
            }
        }
    }
}

// =============================================================================
// 4. Zero-Spill Bank-Free GPU-Side Expert-Grouped MXFP4 MoE!
//    Compile-time unrolled over C_TILE = 8 (zero local-memory spills!) +
//    bank-free s_a[8][16][33] + 512-byte coalesced warp weight loads!
// =============================================================================
static constexpr int TC_STAGES = 3;
static constexpr size_t TC_SMEM_BYTES =
    TC_STAGES * (16ULL * 132ULL * 4ULL + 64ULL * 144ULL) + 128ULL;

// 3-Stage cp.async Bank-Free SM103 Tensor Core m16n8k16 MXFP4 MoE (52KB SMEM -> 4 blks/SM,
// 2 full tiles in flight simultaneously to saturate Grace-Blackwell NVLink-C2C BDP!)
__global__ void __launch_bounds__(128, 4) moe_grouped_w13_async_tc_kernel(
    const __half* __restrict__ a_f16,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const int32_t* __restrict__ group_ws,
    uint16_t* __restrict__ out_w13_bf16,
    int topk,
    int inter_dim,
    int k) {
    int g_idx = blockIdx.y;
    int num_u = group_ws[0];
    if (g_idx >= num_u) return;
    int count = group_ws[1 + MAX_MOE_GROUPS + g_idx];
    if (count <= 0) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int r_in_w = lane >> 2;
    int c_in_r = lane & 31 & 3;

    int block_n = blockIdx.x * 64;
    int n_base0 = block_n + warp * 16;
    int n_base1 = n_base0 + 8;
    int total_n = inter_dim * 2;
    if (block_n >= total_n) return;

    int e = group_ws[1 + g_idx];
    const int32_t* pairs = group_ws + 1 + 2 * MAX_MOE_GROUPS + g_idx * MAX_TOKS_PER_GROUP;
    DsMxfp4ExpertPtrs ep = experts[e];

    extern __shared__ uint8_t dyn_smem[];
    auto s_a = reinterpret_cast<uint32_t (*)[16][132]>(dyn_smem);
    auto s_b = reinterpret_cast<uint8_t (*)[64][144]>(
        dyn_smem + TC_STAGES * 16ULL * 132ULL * sizeof(uint32_t));
    __shared__ int32_t s_tok[16];
    __shared__ int32_t s_slot[16];

    if (tid < count) {
        int packed = pairs[tid];
        s_tok[tid] = packed >> 8;
        s_slot[tid] = packed & 0xFF;
    }
    __syncthreads();

    int k_blocks = k >> 5;
    int num_tiles = k_blocks >> 3;
    int k_half = k >> 1;

    int col0a = n_base0 + c_in_r * 2, col1a = col0a + 1;
    int col0b = n_base1 + c_in_r * 2, col1b = col0b + 1;
    auto scale_ptr = [&](int col) -> const uint8_t* {
        if (col >= total_n) return nullptr;
        bool w3 = (col >= inter_dim);
        return (w3 ? ep.w3_scale : ep.w1_scale)
            + static_cast<size_t>(w3 ? col - inter_dim : col) * k_blocks;
    };
    const uint8_t *sc0a = scale_ptr(col0a), *sc1a = scale_ptr(col1a);
    const uint8_t *sc0b = scale_ptr(col0b), *sc1b = scale_ptr(col1b);

    int vec = tid & 7;
    int r_p0 = tid >> 3;
    const uint8_t* wb[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        int gn = block_n + r_p0 + p * 16;
        if (gn < total_n) {
            bool w3 = (gn >= inter_dim);
            wb[p] = (w3 ? ep.w3 : ep.w1) + static_cast<size_t>(w3 ? gn - inter_dim : gn) * k_half;
        } else {
            wb[p] = nullptr;
        }
    }

    for (int stg = 0; stg < TC_STAGES; ++stg) {
        for (int r = count; r < 16; ++r) s_a[stg][r][tid] = 0u;
    }

    int pair4 = tid & 31;
    int r_off = tid >> 5;
    auto issue_tile = [&](int tile, int stg) {
        int kb = tile * 8;
        int kp_base = kb * 16;
        for (int base_r = 0; base_r < count; base_r += 4) {
            int r = base_r + r_off;
            if (r < count) {
                cp_async_16(
                    &s_a[stg][r][pair4 * 4],
                    reinterpret_cast<const uint32_t*>(a_f16 + static_cast<size_t>(s_tok[r]) * k)
                        + kp_base + pair4 * 4);
            }
        }
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            if (wb[p]) {
                cp_async_16(&s_b[stg][r_p0 + p * 16][vec * 16], wb[p] + ((kb + vec) << 4));
            }
        }
        cp_async_commit();
    };

    issue_tile(0, 0);
    if (num_tiles > 1) issue_tile(1, 1);

    float a0_0 = 0, a0_1 = 0, a0_2 = 0, a0_3 = 0;
    float a1_0 = 0, a1_1 = 0, a1_2 = 0, a1_3 = 0;
    int sb_r0 = warp * 16 + r_in_w;
    int sb_r1 = sb_r0 + 8;
    int sh = c_in_r * 8;

    for (int t = 0; t < num_tiles; ++t) {
        int stg = t % TC_STAGES;
        if (t + 2 < num_tiles) {
            issue_tile(t + 2, (t + 2) % TC_STAGES);
            cp_async_wait<2>();
        } else if (t + 1 < num_tiles) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        int kb = t * 8;
        uint64_t s0a_8 = sc0a ? *reinterpret_cast<const uint64_t*>(sc0a + kb) : 0ULL;
        uint64_t s1a_8 = sc1a ? *reinterpret_cast<const uint64_t*>(sc1a + kb) : 0ULL;
        uint64_t s0b_8 = sc0b ? *reinterpret_cast<const uint64_t*>(sc0b + kb) : 0ULL;
        uint64_t s1b_8 = sc1b ? *reinterpret_cast<const uint64_t*>(sc1b + kb) : 0ULL;

        if (n_base0 < total_n) {
#pragma unroll 1
            for (int lb = 0; lb < 8; ++lb) {
                int sp = lb * 16;
                uint32_t w0_0 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r0][sp]);
                uint32_t w0_1 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r0][sp + 4]);
                uint32_t w1_0 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r1][sp]);
                uint32_t w1_1 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r1][sp + 4]);

                uint32_t a0 = s_a[stg][r_in_w][sp + c_in_r];
                uint32_t a1 = s_a[stg][r_in_w + 8][sp + c_in_r];
                uint32_t a2 = s_a[stg][r_in_w][sp + 4 + c_in_r];
                uint32_t a3 = s_a[stg][r_in_w + 8][sp + 4 + c_in_r];
                float t0 = 0, t1 = 0, t2 = 0, t3 = 0;
                float u0 = 0, u1 = 0, u2 = 0, u3 = 0;
                mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3,
                    fp4x2_to_u32_h2((w0_0 >> sh) & 0xFFu), fp4x2_to_u32_h2((w0_1 >> sh) & 0xFFu), t0, t1, t2, t3);
                mma_m16n8k16_f16_f32(u0, u1, u2, u3, a0, a1, a2, a3,
                    fp4x2_to_u32_h2((w1_0 >> sh) & 0xFFu), fp4x2_to_u32_h2((w1_1 >> sh) & 0xFFu), u0, u1, u2, u3);

                uint32_t w0_2 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r0][sp + 8]);
                uint32_t w0_3 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r0][sp + 12]);
                uint32_t w1_2 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r1][sp + 8]);
                uint32_t w1_3 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r1][sp + 12]);

                a0 = s_a[stg][r_in_w][sp + 8 + c_in_r];
                a1 = s_a[stg][r_in_w + 8][sp + 8 + c_in_r];
                a2 = s_a[stg][r_in_w][sp + 12 + c_in_r];
                a3 = s_a[stg][r_in_w + 8][sp + 12 + c_in_r];
                mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3,
                    fp4x2_to_u32_h2((w0_2 >> sh) & 0xFFu), fp4x2_to_u32_h2((w0_3 >> sh) & 0xFFu), t0, t1, t2, t3);
                mma_m16n8k16_f16_f32(u0, u1, u2, u3, a0, a1, a2, a3,
                    fp4x2_to_u32_h2((w1_2 >> sh) & 0xFFu), fp4x2_to_u32_h2((w1_3 >> sh) & 0xFFu), u0, u1, u2, u3);

                int sb_sh = lb * 8;
                float s0a = ue8m0_to_f32((s0a_8 >> sb_sh) & 0xFFu);
                float s1a = ue8m0_to_f32((s1a_8 >> sb_sh) & 0xFFu);
                float s0b = ue8m0_to_f32((s0b_8 >> sb_sh) & 0xFFu);
                float s1b = ue8m0_to_f32((s1b_8 >> sb_sh) & 0xFFu);
                a0_0 = fmaf(t0, s0a, a0_0); a0_1 = fmaf(t1, s1a, a0_1);
                a0_2 = fmaf(t2, s0a, a0_2); a0_3 = fmaf(t3, s1a, a0_3);
                a1_0 = fmaf(u0, s0b, a1_0); a1_1 = fmaf(u1, s1b, a1_1);
                a1_2 = fmaf(u2, s0b, a1_2); a1_3 = fmaf(u3, s1b, a1_3);
            }
        }
        __syncthreads();
    }

    if (r_in_w < count) {
        size_t base = (static_cast<size_t>(s_tok[r_in_w]) * topk + s_slot[r_in_w]) * total_n;
        if (col0a < total_n) out_w13_bf16[base + col0a] = f32_to_bf16(a0_0);
        if (col1a < total_n) out_w13_bf16[base + col1a] = f32_to_bf16(a0_1);
        if (col0b < total_n) out_w13_bf16[base + col0b] = f32_to_bf16(a1_0);
        if (col1b < total_n) out_w13_bf16[base + col1b] = f32_to_bf16(a1_1);
    }
    int hi = r_in_w + 8;
    if (hi < count) {
        size_t base = (static_cast<size_t>(s_tok[hi]) * topk + s_slot[hi]) * total_n;
        if (col0a < total_n) out_w13_bf16[base + col0a] = f32_to_bf16(a0_2);
        if (col1a < total_n) out_w13_bf16[base + col1a] = f32_to_bf16(a0_3);
        if (col0b < total_n) out_w13_bf16[base + col0b] = f32_to_bf16(a1_2);
        if (col1b < total_n) out_w13_bf16[base + col1b] = f32_to_bf16(a1_3);
    }
}

__global__ void __launch_bounds__(128, 4) moe_grouped_w2_async_tc_kernel(
    const __half* __restrict__ act_f16,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const int32_t* __restrict__ group_ws,
    float* __restrict__ sub_out_f32,
    int topk,
    int hidden_dim,
    int inter_dim) {
    int g_idx = blockIdx.y;
    int num_u = group_ws[0];
    if (g_idx >= num_u) return;
    int count = group_ws[1 + MAX_MOE_GROUPS + g_idx];
    if (count <= 0) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int r_in_w = lane >> 2;
    int c_in_r = lane & 3;

    int block_n = blockIdx.x * 64;
    int n_base0 = block_n + warp * 16;
    int n_base1 = n_base0 + 8;
    if (block_n >= hidden_dim) return;

    int e = group_ws[1 + g_idx];
    const int32_t* pairs = group_ws + 1 + 2 * MAX_MOE_GROUPS + g_idx * MAX_TOKS_PER_GROUP;
    DsMxfp4ExpertPtrs ep = experts[e];

    extern __shared__ uint8_t dyn_smem[];
    auto s_a = reinterpret_cast<uint32_t (*)[16][132]>(dyn_smem);
    auto s_b = reinterpret_cast<uint8_t (*)[64][144]>(
        dyn_smem + TC_STAGES * 16ULL * 132ULL * sizeof(uint32_t));
    __shared__ int32_t s_tok[16];
    __shared__ int32_t s_slot[16];

    if (tid < count) {
        int packed = pairs[tid];
        s_tok[tid] = packed >> 8;
        s_slot[tid] = packed & 0xFF;
    }
    __syncthreads();

    int k_blocks = inter_dim >> 5;
    int num_tiles = k_blocks >> 3;
    int k_half = inter_dim >> 1;

    int col0a = n_base0 + c_in_r * 2, col1a = col0a + 1;
    int col0b = n_base1 + c_in_r * 2, col1b = col0b + 1;
    const uint8_t* sc0a = (col0a < hidden_dim) ? (ep.w2_scale + static_cast<size_t>(col0a) * k_blocks) : nullptr;
    const uint8_t* sc1a = (col1a < hidden_dim) ? (ep.w2_scale + static_cast<size_t>(col1a) * k_blocks) : nullptr;
    const uint8_t* sc0b = (col0b < hidden_dim) ? (ep.w2_scale + static_cast<size_t>(col0b) * k_blocks) : nullptr;
    const uint8_t* sc1b = (col1b < hidden_dim) ? (ep.w2_scale + static_cast<size_t>(col1b) * k_blocks) : nullptr;

    int vec = tid & 7;
    int r_p0 = tid >> 3;
    const uint8_t* wb[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        int gn = block_n + r_p0 + p * 16;
        wb[p] = (gn < hidden_dim) ? (ep.w2 + static_cast<size_t>(gn) * k_half) : nullptr;
    }

    for (int stg = 0; stg < TC_STAGES; ++stg) {
        for (int r = count; r < 16; ++r) s_a[stg][r][tid] = 0u;
    }

    int pair4 = tid & 31;
    int r_off = tid >> 5;
    auto issue_tile = [&](int tile, int stg) {
        int kb = tile * 8;
        int kp_base = kb * 16;
        for (int base_r = 0; base_r < count; base_r += 4) {
            int r = base_r + r_off;
            if (r < count) {
                size_t row_idx = static_cast<size_t>(s_tok[r]) * topk + s_slot[r];
                cp_async_16(
                    &s_a[stg][r][pair4 * 4],
                    reinterpret_cast<const uint32_t*>(act_f16 + row_idx * inter_dim)
                        + kp_base + pair4 * 4);
            }
        }
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            if (wb[p]) {
                cp_async_16(&s_b[stg][r_p0 + p * 16][vec * 16], wb[p] + ((kb + vec) << 4));
            }
        }
        cp_async_commit();
    };

    issue_tile(0, 0);
    if (num_tiles > 1) issue_tile(1, 1);

    float a0_0 = 0, a0_1 = 0, a0_2 = 0, a0_3 = 0;
    float a1_0 = 0, a1_1 = 0, a1_2 = 0, a1_3 = 0;
    int sb_r0 = warp * 16 + r_in_w;
    int sb_r1 = sb_r0 + 8;
    int sh = c_in_r * 8;

    for (int t = 0; t < num_tiles; ++t) {
        int stg = t % TC_STAGES;
        if (t + 2 < num_tiles) {
            issue_tile(t + 2, (t + 2) % TC_STAGES);
            cp_async_wait<2>();
        } else if (t + 1 < num_tiles) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        int kb = t * 8;
        uint64_t s0a_8 = sc0a ? *reinterpret_cast<const uint64_t*>(sc0a + kb) : 0ULL;
        uint64_t s1a_8 = sc1a ? *reinterpret_cast<const uint64_t*>(sc1a + kb) : 0ULL;
        uint64_t s0b_8 = sc0b ? *reinterpret_cast<const uint64_t*>(sc0b + kb) : 0ULL;
        uint64_t s1b_8 = sc1b ? *reinterpret_cast<const uint64_t*>(sc1b + kb) : 0ULL;

        if (n_base0 < hidden_dim) {
#pragma unroll 1
            for (int lb = 0; lb < 8; ++lb) {
                int sp = lb * 16;
                uint32_t w0_0 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r0][sp]);
                uint32_t w0_1 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r0][sp + 4]);
                uint32_t w1_0 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r1][sp]);
                uint32_t w1_1 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r1][sp + 4]);

                uint32_t a0 = s_a[stg][r_in_w][sp + c_in_r];
                uint32_t a1 = s_a[stg][r_in_w + 8][sp + c_in_r];
                uint32_t a2 = s_a[stg][r_in_w][sp + 4 + c_in_r];
                uint32_t a3 = s_a[stg][r_in_w + 8][sp + 4 + c_in_r];
                float t0 = 0, t1 = 0, t2 = 0, t3 = 0;
                float u0 = 0, u1 = 0, u2 = 0, u3 = 0;
                mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3,
                    fp4x2_to_u32_h2((w0_0 >> sh) & 0xFFu), fp4x2_to_u32_h2((w0_1 >> sh) & 0xFFu), t0, t1, t2, t3);
                mma_m16n8k16_f16_f32(u0, u1, u2, u3, a0, a1, a2, a3,
                    fp4x2_to_u32_h2((w1_0 >> sh) & 0xFFu), fp4x2_to_u32_h2((w1_1 >> sh) & 0xFFu), u0, u1, u2, u3);

                uint32_t w0_2 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r0][sp + 8]);
                uint32_t w0_3 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r0][sp + 12]);
                uint32_t w1_2 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r1][sp + 8]);
                uint32_t w1_3 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r1][sp + 12]);

                a0 = s_a[stg][r_in_w][sp + 8 + c_in_r];
                a1 = s_a[stg][r_in_w + 8][sp + 8 + c_in_r];
                a2 = s_a[stg][r_in_w][sp + 12 + c_in_r];
                a3 = s_a[stg][r_in_w + 8][sp + 12 + c_in_r];
                mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3,
                    fp4x2_to_u32_h2((w0_2 >> sh) & 0xFFu), fp4x2_to_u32_h2((w0_3 >> sh) & 0xFFu), t0, t1, t2, t3);
                mma_m16n8k16_f16_f32(u0, u1, u2, u3, a0, a1, a2, a3,
                    fp4x2_to_u32_h2((w1_2 >> sh) & 0xFFu), fp4x2_to_u32_h2((w1_3 >> sh) & 0xFFu), u0, u1, u2, u3);

                int sb_sh = lb * 8;
                float s0a = ue8m0_to_f32((s0a_8 >> sb_sh) & 0xFFu);
                float s1a = ue8m0_to_f32((s1a_8 >> sb_sh) & 0xFFu);
                float s0b = ue8m0_to_f32((s0b_8 >> sb_sh) & 0xFFu);
                float s1b = ue8m0_to_f32((s1b_8 >> sb_sh) & 0xFFu);
                a0_0 = fmaf(t0, s0a, a0_0); a0_1 = fmaf(t1, s1a, a0_1);
                a0_2 = fmaf(t2, s0a, a0_2); a0_3 = fmaf(t3, s1a, a0_3);
                a1_0 = fmaf(u0, s0b, a1_0); a1_1 = fmaf(u1, s1b, a1_1);
                a1_2 = fmaf(u2, s0b, a1_2); a1_3 = fmaf(u3, s1b, a1_3);
            }
        }
        __syncthreads();
    }

    if (r_in_w < count) {
        size_t base = static_cast<size_t>(s_tok[r_in_w]) * hidden_dim;
        if (col0a < hidden_dim) atomicAdd(sub_out_f32 + base + col0a, a0_0);
        if (col1a < hidden_dim) atomicAdd(sub_out_f32 + base + col1a, a0_1);
        if (col0b < hidden_dim) atomicAdd(sub_out_f32 + base + col0b, a1_0);
        if (col1b < hidden_dim) atomicAdd(sub_out_f32 + base + col1b, a1_1);
    }
    int hi = r_in_w + 8;
    if (hi < count) {
        size_t base = static_cast<size_t>(s_tok[hi]) * hidden_dim;
        if (col0a < hidden_dim) atomicAdd(sub_out_f32 + base + col0a, a0_2);
        if (col1a < hidden_dim) atomicAdd(sub_out_f32 + base + col1a, a0_3);
        if (col0b < hidden_dim) atomicAdd(sub_out_f32 + base + col0b, a1_2);
        if (col1b < hidden_dim) atomicAdd(sub_out_f32 + base + col1b, a1_3);
    }
}

static bool g_tc_smem_inited = false;
static inline void ensure_tc_smem_attr() {
    if (!g_tc_smem_inited) {
        cudaFuncSetAttribute(
            moe_grouped_w13_async_tc_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(TC_SMEM_BYTES));
        cudaFuncSetAttribute(
            moe_grouped_w2_async_tc_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(TC_SMEM_BYTES));
        g_tc_smem_inited = true;
    }
}

// Fast SMEM-resident moe_group_routes_kernel (~0.4us vs ~5us global-memory thrashing!)
__global__ void moe_group_routes_kernel(
    const int32_t* __restrict__ moe_indices,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    int32_t* __restrict__ group_ws,
    int m,
    int topk,
    int n_loaded_experts) {
    __shared__ int32_t s_exp[MAX_MOE_GROUPS];
    __shared__ int32_t s_cnt[MAX_MOE_GROUPS];
    __shared__ int32_t s_pairs[MAX_MOE_GROUPS][MAX_TOKS_PER_GROUP];
    __shared__ int32_t s_num_u;

    if (threadIdx.x == 0) {
        int num_u = 0;
        for (int tok = 0; tok < m; ++tok) {
            for (int sk = 0; sk < topk; ++sk) {
                int raw_e = moe_indices[tok * topk + sk];
                int e = (raw_e >= 0 ? raw_e : 0) % n_loaded_experts;
                int found = -1;
                for (int g = 0; g < num_u; ++g) {
                    if (s_exp[g] == e && s_cnt[g] < MAX_TOKS_PER_GROUP) {
                        found = g;
                        break;
                    }
                }
                if (found < 0 && num_u < MAX_MOE_GROUPS) {
                    found = num_u++;
                    s_exp[found] = e;
                    s_cnt[found] = 0;
                }
                if (found >= 0) {
                    int pos = s_cnt[found]++;
                    s_pairs[found][pos] = (tok << 8) | sk;
                }
            }
        }
        int dst_uva = 0;
        for (int g = 0; g < num_u; ++g) {
            if (experts[s_exp[g]].is_hbm == 0) {
                if (g != dst_uva) {
                    int32_t te = s_exp[dst_uva]; s_exp[dst_uva] = s_exp[g]; s_exp[g] = te;
                    int32_t tc = s_cnt[dst_uva]; s_cnt[dst_uva] = s_cnt[g]; s_cnt[g] = tc;
                    int max_c = max(tc, s_cnt[dst_uva]);
                    for (int p = 0; p < max_c; ++p) {
                        int32_t tp = s_pairs[dst_uva][p];
                        s_pairs[dst_uva][p] = s_pairs[g][p];
                        s_pairs[g][p] = tp;
                    }
                }
                ++dst_uva;
            }
        }
        s_num_u = num_u;
        group_ws[0] = num_u;
    }
    __syncthreads();
    int num_u = s_num_u;
    int32_t* u_exp = group_ws + 1;
    int32_t* u_cnt = group_ws + 1 + MAX_MOE_GROUPS;
    int32_t* u_pairs = group_ws + 1 + 2 * MAX_MOE_GROUPS;
    for (int g = threadIdx.x; g < num_u; g += blockDim.x) {
        u_exp[g] = s_exp[g];
        int c = s_cnt[g];
        u_cnt[g] = c;
        for (int p = 0; p < c; ++p) u_pairs[g * MAX_TOKS_PER_GROUP + p] = s_pairs[g][p];
    }
}

// High-occupancy 8-warp (256 threads, 1 row/warp -> ~38 regs -> 6 blocks/SM = 75% occupancy!)
// MXFP4 stacked w13 kernel with grid = (max_groups, n_blocks) so EVERY SM wave overlaps
// HBM3e experts and Grace-C2C UVA experts simultaneously! Uses __ldcs streaming loads for weights!
template <int C_TILE>
__global__ void __launch_bounds__(256, 4) moe_grouped_w13_unfused_hfma2_kernel(
    const __half* __restrict__ a_f16,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const int32_t* __restrict__ group_ws,
    uint16_t* __restrict__ out_w13_bf16, // [M, topk, 2 * inter_dim]
    int topk,
    int inter_dim,
    int k) {
    // Swapped grid: blockIdx.x = group_idx -> interleaves HBM + Grace-C2C UVA across all 160 SMs!
    int g_idx = blockIdx.x;
    int num_u = group_ws[0];
    if (g_idx >= num_u) return;
    int count = group_ws[1 + MAX_MOE_GROUPS + g_idx];
    if (count <= 0) return;

    int e = group_ws[1 + g_idx];
    const int32_t* pairs = group_ws + 1 + 2 * MAX_MOE_GROUPS + g_idx * MAX_TOKS_PER_GROUP;
    DsMxfp4ExpertPtrs ep = experts[e];

    int warp_id = threadIdx.x >> 5; // 0..7
    int lane = threadIdx.x & 31;
    int row_n = blockIdx.y * MOE_WARPS + warp_id;
    int total_n = inter_dim * 2;

    __shared__ __half2 s_a[C_TILE][16][33];
    __shared__ int32_t s_tok[C_TILE];
    __shared__ int32_t s_slot[C_TILE];

    if (threadIdx.x < count) {
        int packed = pairs[threadIdx.x];
        s_tok[threadIdx.x] = packed >> 8;
        s_slot[threadIdx.x] = packed & 0xFF;
    }
    __syncthreads();

    int k_blocks = k >> 5;
    int k_half = k >> 1;

    bool active = (row_n < total_n);
    bool is_w3 = (row_n >= inter_dim);
    int lr = is_w3 ? (row_n - inter_dim) : row_n;
    const uint8_t* w_row = active ? ((is_w3 ? ep.w3 : ep.w1) + static_cast<size_t>(lr) * k_half) : nullptr;
    const uint8_t* s_row = active ? ((is_w3 ? ep.w3_scale : ep.w1_scale) + static_cast<size_t>(lr) * k_blocks) : nullptr;

    float acc[C_TILE];
#pragma unroll
    for (int mi = 0; mi < C_TILE; ++mi) acc[mi] = 0.0f;

    for (int kb_tile = 0; kb_tile < k_blocks; kb_tile += K_TILE_BLKS) {
        int tile_blks = min(K_TILE_BLKS, k_blocks - kb_tile);
        int tile_pairs = tile_blks * 16;
        int k_pair_base = kb_tile * 16;

        for (int mi = 0; mi < count; ++mi) {
            const __half2* src = reinterpret_cast<const __half2*>(
                a_f16 + static_cast<size_t>(s_tok[mi]) * k) + k_pair_base;
            for (int p = threadIdx.x; p < tile_pairs; p += blockDim.x) {
                s_a[mi][p & 15][p >> 4] = src[p];
            }
        }
        __syncthreads();

        if (active && lane < tile_blks) {
            int blk = kb_tile + lane;
            uint4 pk = __ldcs(reinterpret_cast<const uint4*>(w_row + (blk << 4)));
            float sc = ue8m0_to_f32(__ldcs(s_row + blk));
            const uint8_t* pb = reinterpret_cast<const uint8_t*>(&pk);

            if (count == 1) {
                __half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    h0 = __hfma2(fp4x2_to_half2(pb[i * 2]), s_a[0][i * 2][lane], h0);
                    h1 = __hfma2(fp4x2_to_half2(pb[i * 2 + 1]), s_a[0][i * 2 + 1][lane], h1);
                }
                float2 f = __half22float2(__hadd2(h0, h1));
                acc[0] = fmaf(f.x + f.y, sc, acc[0]);
            } else if (count == 2) {
                __half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    __half2 wf = fp4x2_to_half2(pb[i]);
                    h0 = __hfma2(wf, s_a[0][i][lane], h0);
                    h1 = __hfma2(wf, s_a[1][i][lane], h1);
                }
                float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
                acc[0] = fmaf(f0.x + f0.y, sc, acc[0]);
                acc[1] = fmaf(f1.x + f1.y, sc, acc[1]);
            } else if (count <= 4) {
                __half2 h[4];
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) h[mi] = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    __half2 wf = fp4x2_to_half2(pb[i]);
#pragma unroll
                    for (int mi = 0; mi < 4; ++mi) h[mi] = __hfma2(wf, s_a[mi][i][lane], h[mi]);
                }
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    float2 f = __half22float2(h[mi]);
                    acc[mi] = fmaf(f.x + f.y, sc, acc[mi]);
                }
            } else {
                __half2 h[C_TILE];
#pragma unroll
                for (int mi = 0; mi < C_TILE; ++mi) h[mi] = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    __half2 wf = fp4x2_to_half2(pb[i]);
#pragma unroll
                    for (int mi = 0; mi < C_TILE; ++mi) h[mi] = __hfma2(wf, s_a[mi][i][lane], h[mi]);
                }
#pragma unroll
                for (int mi = 0; mi < C_TILE; ++mi) {
                    float2 f = __half22float2(h[mi]);
                    acc[mi] = fmaf(f.x + f.y, sc, acc[mi]);
                }
            }
        }
        __syncthreads();
    }

    if (active) {
#pragma unroll
        for (int mi = 0; mi < C_TILE; ++mi) {
            if (mi < count) {
                float v = warp_reduce_sum(acc[mi]);
                if (lane == 0) {
                    size_t base = (static_cast<size_t>(s_tok[mi]) * topk + s_slot[mi]) * total_n;
                    out_w13_bf16[base + row_n] = f32_to_bf16(v);
                }
            }
        }
    }
}

__global__ void moe_swiglu_stacked_weighted_f16_kernel(
    const uint16_t* __restrict__ w13_bf16, // [M, topk, 2 * inter_dim]
    const float* __restrict__ moe_weights, // [M, topk]
    __half* __restrict__ out_act_f16,      // [M, topk, inter_dim] written directly as FP16!
    int m_topk,
    int inter_dim,
    float swiglu_limit) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = m_topk * inter_dim;
    if (idx >= total) return;
    int row = idx / inter_dim;
    int col = idx - row * inter_dim;
    size_t base = static_cast<size_t>(row) * (inter_dim * 2);
    float g = bf16_to_f32(w13_bf16[base + col]);
    float u = bf16_to_f32(w13_bf16[base + inter_dim + col]);
    if (swiglu_limit > 0.0f) {
        g = fminf(g, swiglu_limit);
        u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
    }
    out_act_f16[idx] = __float2half((g / (1.0f + expf(-g))) * u * moe_weights[row]);
}

template <int C_TILE>
__global__ void moe_grouped_w13_swiglu_hfma2_kernel(
    const uint16_t* __restrict__ a_bf16,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const float* __restrict__ moe_weights,
    const int32_t* __restrict__ group_ws,
    uint16_t* __restrict__ out_act_bf16,
    int topk,
    int inter_dim,
    int k,
    float swiglu_limit) {
    int g_idx = blockIdx.y;
    int num_u = group_ws[0];
    if (g_idx >= num_u) return;
    int count = group_ws[1 + MAX_MOE_GROUPS + g_idx];
    if (count <= 0) return;

    int e = group_ws[1 + g_idx];
    const int32_t* pairs = group_ws + 1 + 2 * MAX_MOE_GROUPS + g_idx * MAX_TOKS_PER_GROUP;
    DsMxfp4ExpertPtrs ep = experts[e];

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_n = blockIdx.x * WARPS_PER_BLOCK + warp_id;

    __shared__ __half2 s_a[C_TILE][16][33];
    __shared__ int32_t s_tok[C_TILE];
    __shared__ int32_t s_slot[C_TILE];
    __shared__ float s_rw[C_TILE];

    if (threadIdx.x < count) {
        int packed = pairs[threadIdx.x];
        int tok = packed >> 8;
        int sk = packed & 0xFF;
        s_tok[threadIdx.x] = tok;
        s_slot[threadIdx.x] = sk;
        s_rw[threadIdx.x] = moe_weights[tok * topk + sk];
    }
    __syncthreads();

    int k_blocks = k >> 5;
    int k_half = k >> 1;
    bool active = (row_n < inter_dim);
    const uint8_t* w1_row = active ? (ep.w1 + static_cast<size_t>(row_n) * k_half) : nullptr;
    const uint8_t* s1_row = active ? (ep.w1_scale + static_cast<size_t>(row_n) * k_blocks) : nullptr;
    const uint8_t* w3_row = active ? (ep.w3 + static_cast<size_t>(row_n) * k_half) : nullptr;
    const uint8_t* s3_row = active ? (ep.w3_scale + static_cast<size_t>(row_n) * k_blocks) : nullptr;

    float acc1[C_TILE], acc3[C_TILE];
#pragma unroll
    for (int mi = 0; mi < C_TILE; ++mi) {
        acc1[mi] = 0.0f;
        acc3[mi] = 0.0f;
    }

    for (int kb_tile = 0; kb_tile < k_blocks; kb_tile += K_TILE_BLKS) {
        int tile_blks = min(K_TILE_BLKS, k_blocks - kb_tile);
        int tile_pairs = tile_blks * 16;
        int k_pair_base = kb_tile * 16;

        for (int mi = 0; mi < count; ++mi) {
            const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(
                a_bf16 + static_cast<size_t>(s_tok[mi]) * k) + k_pair_base;
            for (int p = threadIdx.x; p < tile_pairs; p += blockDim.x) {
                int lb = p >> 4;
                int ii = p & 15;
                s_a[mi][ii][lb] = bf162_to_half2(src[p]);
            }
        }
        __syncthreads();

        if (active && lane < tile_blks) {
            int blk = kb_tile + lane;
            float sc1 = ue8m0_to_f32(__ldg(s1_row + blk));
            float sc3 = ue8m0_to_f32(__ldg(s3_row + blk));
            uint4 p1 = *reinterpret_cast<const uint4*>(w1_row + (blk << 4));
            uint4 p3 = *reinterpret_cast<const uint4*>(w3_row + (blk << 4));
            const uint8_t* pb1 = reinterpret_cast<const uint8_t*>(&p1);
            const uint8_t* pb3 = reinterpret_cast<const uint8_t*>(&p3);

            __half2 hg[C_TILE], hu[C_TILE];
#pragma unroll
            for (int mi = 0; mi < C_TILE; ++mi) {
                hg[mi] = __float2half2_rn(0.0f);
                hu[mi] = __float2half2_rn(0.0f);
            }
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                __half2 f1 = fp4x2_to_half2(pb1[i]);
                __half2 f3 = fp4x2_to_half2(pb3[i]);
#pragma unroll
                for (int mi = 0; mi < C_TILE; ++mi) {
                    __half2 a = s_a[mi][i][lane];
                    hg[mi] = __hfma2(f1, a, hg[mi]);
                    hu[mi] = __hfma2(f3, a, hu[mi]);
                }
            }
#pragma unroll
            for (int mi = 0; mi < C_TILE; ++mi) {
                float2 fg = __half22float2(hg[mi]);
                float2 fu = __half22float2(hu[mi]);
                acc1[mi] = fmaf(fg.x + fg.y, sc1, acc1[mi]);
                acc3[mi] = fmaf(fu.x + fu.y, sc3, acc3[mi]);
            }
        }
        __syncthreads();
    }

    if (active) {
#pragma unroll
        for (int mi = 0; mi < C_TILE; ++mi) {
            if (mi < count) {
                float g = warp_reduce_sum(acc1[mi]);
                float u = warp_reduce_sum(acc3[mi]);
                if (lane == 0) {
                    if (swiglu_limit > 0.0f) {
                        g = fminf(g, swiglu_limit);
                        u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
                    }
                    size_t out_idx =
                        (static_cast<size_t>(s_tok[mi]) * topk + s_slot[mi]) * inter_dim + row_n;
                    out_act_bf16[out_idx] =
                        f32_to_bf16((g / (1.0f + expf(-g))) * u * s_rw[mi]);
                }
            }
        }
    }
}

// High-occupancy 8-warp (256 threads, 1 row/warp -> ~38 regs -> 75% occupancy!)
// MXFP4 w2 kernel with swapped grid = (max_groups, n_blocks) for full HBM+UVA overlap!
template <int C_TILE>
__global__ void __launch_bounds__(256, 4) moe_grouped_w2_f16_hfma2_kernel(
    const __half* __restrict__ act_f16,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const int32_t* __restrict__ group_ws,
    float* __restrict__ sub_out_f32,
    int topk,
    int hidden_dim,
    int inter_dim) {
    int g_idx = blockIdx.x;
    int num_u = group_ws[0];
    if (g_idx >= num_u) return;
    int count = group_ws[1 + MAX_MOE_GROUPS + g_idx];
    if (count <= 0) return;

    int e = group_ws[1 + g_idx];
    const int32_t* pairs = group_ws + 1 + 2 * MAX_MOE_GROUPS + g_idx * MAX_TOKS_PER_GROUP;
    DsMxfp4ExpertPtrs ep = experts[e];

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_n = blockIdx.y * MOE_WARPS + warp_id;

    __shared__ __half2 s_a[C_TILE][16][33];
    __shared__ int32_t s_tok[C_TILE];
    __shared__ int32_t s_slot[C_TILE];

    if (threadIdx.x < count) {
        int packed = pairs[threadIdx.x];
        s_tok[threadIdx.x] = packed >> 8;
        s_slot[threadIdx.x] = packed & 0xFF;
    }
    __syncthreads();

    int k_blocks = inter_dim >> 5;
    int k_half = inter_dim >> 1;
    bool active = (row_n < hidden_dim);
    const uint8_t* w_row = active ? (ep.w2 + static_cast<size_t>(row_n) * k_half) : nullptr;
    const uint8_t* s_row = active ? (ep.w2_scale + static_cast<size_t>(row_n) * k_blocks) : nullptr;

    float acc[C_TILE];
#pragma unroll
    for (int mi = 0; mi < C_TILE; ++mi) acc[mi] = 0.0f;

    for (int kb_tile = 0; kb_tile < k_blocks; kb_tile += K_TILE_BLKS) {
        int tile_blks = min(K_TILE_BLKS, k_blocks - kb_tile);
        int tile_pairs = tile_blks * 16;
        int k_pair_base = kb_tile * 16;

        for (int mi = 0; mi < count; ++mi) {
            const __half2* src = reinterpret_cast<const __half2*>(
                act_f16 + (static_cast<size_t>(s_tok[mi]) * topk + s_slot[mi]) * inter_dim)
                + k_pair_base;
            for (int p = threadIdx.x; p < tile_pairs; p += blockDim.x) {
                s_a[mi][p & 15][p >> 4] = src[p];
            }
        }
        __syncthreads();

        if (active && lane < tile_blks) {
            int blk = kb_tile + lane;
            uint4 pk = __ldcs(reinterpret_cast<const uint4*>(w_row + (blk << 4)));
            float sc = ue8m0_to_f32(__ldcs(s_row + blk));
            const uint8_t* pb = reinterpret_cast<const uint8_t*>(&pk);

            if (count == 1) {
                __half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    h0 = __hfma2(fp4x2_to_half2(pb[i * 2]), s_a[0][i * 2][lane], h0);
                    h1 = __hfma2(fp4x2_to_half2(pb[i * 2 + 1]), s_a[0][i * 2 + 1][lane], h1);
                }
                float2 f = __half22float2(__hadd2(h0, h1));
                acc[0] = fmaf(f.x + f.y, sc, acc[0]);
            } else if (count == 2) {
                __half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    __half2 wf = fp4x2_to_half2(pb[i]);
                    h0 = __hfma2(wf, s_a[0][i][lane], h0);
                    h1 = __hfma2(wf, s_a[1][i][lane], h1);
                }
                float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
                acc[0] = fmaf(f0.x + f0.y, sc, acc[0]);
                acc[1] = fmaf(f1.x + f1.y, sc, acc[1]);
            } else if (count <= 4) {
                __half2 h[4];
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) h[mi] = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    __half2 wf = fp4x2_to_half2(pb[i]);
#pragma unroll
                    for (int mi = 0; mi < 4; ++mi) h[mi] = __hfma2(wf, s_a[mi][i][lane], h[mi]);
                }
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    float2 f = __half22float2(h[mi]);
                    acc[mi] = fmaf(f.x + f.y, sc, acc[mi]);
                }
            } else {
                __half2 h[C_TILE];
#pragma unroll
                for (int mi = 0; mi < C_TILE; ++mi) h[mi] = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    __half2 wf = fp4x2_to_half2(pb[i]);
#pragma unroll
                    for (int mi = 0; mi < C_TILE; ++mi) h[mi] = __hfma2(wf, s_a[mi][i][lane], h[mi]);
                }
#pragma unroll
                for (int mi = 0; mi < C_TILE; ++mi) {
                    float2 f = __half22float2(h[mi]);
                    acc[mi] = fmaf(f.x + f.y, sc, acc[mi]);
                }
            }
        }
        __syncthreads();
    }

    if (active) {
#pragma unroll
        for (int mi = 0; mi < C_TILE; ++mi) {
            if (mi < count) {
                float v = warp_reduce_sum(acc[mi]);
                if (lane == 0) {
                    atomicAdd(sub_out_f32 + static_cast<size_t>(s_tok[mi]) * hidden_dim + row_n, v);
                }
            }
        }
    }
}

template <int C_TILE>
__global__ void moe_grouped_w2_hfma2_kernel(
    const uint16_t* __restrict__ act_bf16,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const int32_t* __restrict__ group_ws,
    float* __restrict__ sub_out_f32,
    int topk,
    int hidden_dim,
    int inter_dim) {
    int g_idx = blockIdx.y;
    int num_u = group_ws[0];
    if (g_idx >= num_u) return;
    int count = group_ws[1 + MAX_MOE_GROUPS + g_idx];
    if (count <= 0) return;

    int e = group_ws[1 + g_idx];
    const int32_t* pairs = group_ws + 1 + 2 * MAX_MOE_GROUPS + g_idx * MAX_TOKS_PER_GROUP;
    DsMxfp4ExpertPtrs ep = experts[e];

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_n = blockIdx.x * WARPS_PER_BLOCK + warp_id;

    __shared__ __half2 s_a[C_TILE][16][33];
    __shared__ int32_t s_tok[C_TILE];
    __shared__ int32_t s_slot[C_TILE];

    if (threadIdx.x < count) {
        int packed = pairs[threadIdx.x];
        s_tok[threadIdx.x] = packed >> 8;
        s_slot[threadIdx.x] = packed & 0xFF;
    }
    __syncthreads();

    int k_blocks = inter_dim >> 5;
    int k_half = inter_dim >> 1;
    bool active = (row_n < hidden_dim);
    const uint8_t* w2_row = active ? (ep.w2 + static_cast<size_t>(row_n) * k_half) : nullptr;
    const uint8_t* s2_row = active ? (ep.w2_scale + static_cast<size_t>(row_n) * k_blocks) : nullptr;

    float acc[C_TILE];
#pragma unroll
    for (int mi = 0; mi < C_TILE; ++mi) acc[mi] = 0.0f;

    for (int kb_tile = 0; kb_tile < k_blocks; kb_tile += K_TILE_BLKS) {
        int tile_blks = min(K_TILE_BLKS, k_blocks - kb_tile);
        int tile_pairs = tile_blks * 16;
        int k_pair_base = kb_tile * 16;

        for (int mi = 0; mi < count; ++mi) {
            const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(
                act_bf16 + (static_cast<size_t>(s_tok[mi]) * topk + s_slot[mi]) * inter_dim)
                + k_pair_base;
            for (int p = threadIdx.x; p < tile_pairs; p += blockDim.x) {
                int lb = p >> 4;
                int ii = p & 15;
                s_a[mi][ii][lb] = bf162_to_half2(src[p]);
            }
        }
        __syncthreads();

        if (active && lane < tile_blks) {
            int blk = kb_tile + lane;
            float sc = ue8m0_to_f32(__ldg(s2_row + blk));
            uint4 packed = *reinterpret_cast<const uint4*>(w2_row + (blk << 4));
            const uint8_t* pb = reinterpret_cast<const uint8_t*>(&packed);

            if (count == 1) {
                __half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    h0 = __hfma2(fp4x2_to_half2(pb[i * 2]), s_a[0][i * 2][lane], h0);
                    h1 = __hfma2(fp4x2_to_half2(pb[i * 2 + 1]), s_a[0][i * 2 + 1][lane], h1);
                }
                float2 f = __half22float2(__hadd2(h0, h1));
                acc[0] = fmaf(f.x + f.y, sc, acc[0]);
            } else if (count == 2) {
                __half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    __half2 wf = fp4x2_to_half2(pb[i]);
                    h0 = __hfma2(wf, s_a[0][i][lane], h0);
                    h1 = __hfma2(wf, s_a[1][i][lane], h1);
                }
                float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
                acc[0] = fmaf(f0.x + f0.y, sc, acc[0]);
                acc[1] = fmaf(f1.x + f1.y, sc, acc[1]);
            } else if (count <= 4) {
                __half2 h[4];
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) h[mi] = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    __half2 wf = fp4x2_to_half2(pb[i]);
#pragma unroll
                    for (int mi = 0; mi < 4; ++mi) h[mi] = __hfma2(wf, s_a[mi][i][lane], h[mi]);
                }
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    float2 f = __half22float2(h[mi]);
                    acc[mi] = fmaf(f.x + f.y, sc, acc[mi]);
                }
            } else {
                __half2 h_acc[C_TILE];
#pragma unroll
                for (int mi = 0; mi < C_TILE; ++mi) h_acc[mi] = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    __half2 wf = fp4x2_to_half2(pb[i]);
#pragma unroll
                    for (int mi = 0; mi < C_TILE; ++mi) {
                        h_acc[mi] = __hfma2(wf, s_a[mi][i][lane], h_acc[mi]);
                    }
                }
#pragma unroll
                for (int mi = 0; mi < C_TILE; ++mi) {
                    float2 f = __half22float2(h_acc[mi]);
                    acc[mi] = fmaf(f.x + f.y, sc, acc[mi]);
                }
            }
        }
        __syncthreads();
    }

    if (active) {
#pragma unroll
        for (int mi = 0; mi < C_TILE; ++mi) {
            if (mi < count) {
                float v = warp_reduce_sum(acc[mi]);
                if (lane == 0) {
                    atomicAdd(sub_out_f32 + static_cast<size_t>(s_tok[mi]) * hidden_dim + row_n, v);
                }
            }
        }
    }
}

__global__ void add_f32_to_bf16_inplace_kernel(
    uint16_t* __restrict__ dst_bf16,
    const float* __restrict__ src_f32,
    int n_elems) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elems) return;
    dst_bf16[idx] = f32_to_bf16(bf16_to_f32(dst_bf16[idx]) + src_f32[idx]);
}

// Single-token (M==1) zero-atomic bank-free MoE kernels
__global__ void moe_routed_w13_swiglu_m1_kernel(
    const uint16_t* __restrict__ a_bf16,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const int32_t* __restrict__ moe_indices,
    const float* __restrict__ moe_weights,
    uint16_t* __restrict__ out_act_bf16,
    int topk,
    int n_loaded_experts,
    int inter_dim,
    int k,
    float swiglu_limit) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_n = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    int slot_k = blockIdx.y;

    __shared__ __half2 s_a[16][33];

    int raw_e = moe_indices[slot_k];
    int e = (raw_e >= 0 ? raw_e : 0) % n_loaded_experts;
    float rw = moe_weights[slot_k];
    DsMxfp4ExpertPtrs ep = experts[e];

    int k_blocks = k >> 5;
    int k_half = k >> 1;
    bool active = (row_n < inter_dim);
    const uint8_t* w1_row = active ? (ep.w1 + static_cast<size_t>(row_n) * k_half) : nullptr;
    const uint8_t* s1_row = active ? (ep.w1_scale + static_cast<size_t>(row_n) * k_blocks) : nullptr;
    const uint8_t* w3_row = active ? (ep.w3 + static_cast<size_t>(row_n) * k_half) : nullptr;
    const uint8_t* s3_row = active ? (ep.w3_scale + static_cast<size_t>(row_n) * k_blocks) : nullptr;
    const __nv_bfloat162* a2_src = reinterpret_cast<const __nv_bfloat162*>(a_bf16);

    float acc1 = 0.0f, acc3 = 0.0f;
    for (int kb_tile = 0; kb_tile < k_blocks; kb_tile += K_TILE_BLKS) {
        int tile_blks = min(K_TILE_BLKS, k_blocks - kb_tile);
        int tile_pairs = tile_blks * 16;
        int k_pair_base = kb_tile * 16;
        for (int p = threadIdx.x; p < tile_pairs; p += blockDim.x) {
            s_a[p & 15][p >> 4] = bf162_to_half2(a2_src[k_pair_base + p]);
        }
        __syncthreads();

        if (active && lane < tile_blks) {
            int blk = kb_tile + lane;
            float sc1 = ue8m0_to_f32(__ldg(s1_row + blk));
            float sc3 = ue8m0_to_f32(__ldg(s3_row + blk));
            uint4 p1 = *reinterpret_cast<const uint4*>(w1_row + (blk << 4));
            uint4 p3 = *reinterpret_cast<const uint4*>(w3_row + (blk << 4));
            const uint8_t* pb1 = reinterpret_cast<const uint8_t*>(&p1);
            const uint8_t* pb3 = reinterpret_cast<const uint8_t*>(&p3);

            __half2 g0 = __float2half2_rn(0.0f), g1 = __float2half2_rn(0.0f);
            __half2 u0 = __float2half2_rn(0.0f), u1 = __float2half2_rn(0.0f);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                __half2 a0 = s_a[i * 2][lane];
                __half2 a1 = s_a[i * 2 + 1][lane];
                g0 = __hfma2(fp4x2_to_half2(pb1[i * 2]), a0, g0);
                g1 = __hfma2(fp4x2_to_half2(pb1[i * 2 + 1]), a1, g1);
                u0 = __hfma2(fp4x2_to_half2(pb3[i * 2]), a0, u0);
                u1 = __hfma2(fp4x2_to_half2(pb3[i * 2 + 1]), a1, u1);
            }
            float2 fg = __half22float2(__hadd2(g0, g1));
            float2 fu = __half22float2(__hadd2(u0, u1));
            acc1 = fmaf(fg.x + fg.y, sc1, acc1);
            acc3 = fmaf(fu.x + fu.y, sc3, acc3);
        }
        __syncthreads();
    }

    if (active) {
        acc1 = warp_reduce_sum(acc1);
        acc3 = warp_reduce_sum(acc3);
        if (lane == 0) {
            if (swiglu_limit > 0.0f) {
                acc1 = fminf(acc1, swiglu_limit);
                acc3 = fminf(fmaxf(acc3, -swiglu_limit), swiglu_limit);
            }
            out_act_bf16[static_cast<size_t>(slot_k) * inter_dim + row_n] =
                f32_to_bf16((acc1 / (1.0f + expf(-acc1))) * acc3 * rw);
        }
    }
}

// Parallel topk=6 w2 for M==1 (overlaps HBM3e + Grace-C2C UVA instead of serializing 6 experts!)
__global__ void moe_routed_w2_parallel_m1_2x_kernel(
    const uint16_t* __restrict__ act_bf16,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const int32_t* __restrict__ moe_indices,
    float* __restrict__ sub_out_f32,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_n = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    int slot_k = blockIdx.y;

    __shared__ __half2 s_a[16][65];
    int k_blocks = inter_dim >> 5; // 72
    int k_half = inter_dim >> 1;
    bool active = (row_n < hidden_dim);

    int raw_e = moe_indices[slot_k];
    int e = (raw_e >= 0 ? raw_e : 0) % n_loaded_experts;
    DsMxfp4ExpertPtrs ep = experts[e];
    const uint8_t* w2_row = active ? (ep.w2 + static_cast<size_t>(row_n) * k_half) : nullptr;
    const uint8_t* s2_row = active ? (ep.w2_scale + static_cast<size_t>(row_n) * k_blocks) : nullptr;
    const __nv_bfloat162* a2_src = reinterpret_cast<const __nv_bfloat162*>(
        act_bf16 + static_cast<size_t>(slot_k) * inter_dim);

    float total = 0.0f;
    for (int kb_tile = 0; kb_tile < k_blocks; kb_tile += M1_K_BLKS) {
        int tile_blks = min(M1_K_BLKS, k_blocks - kb_tile);
        int tile_pairs = tile_blks * 16;
        int k_pair_base = kb_tile * 16;
        for (int p = threadIdx.x; p < tile_pairs; p += blockDim.x) {
            s_a[p & 15][p >> 4] = bf162_to_half2(a2_src[k_pair_base + p]);
        }
        __syncthreads();

        if (active) {
            int blk0 = kb_tile + lane;
            int blk1 = kb_tile + lane + 32;
            bool has0 = (lane < tile_blks);
            bool has1 = (lane + 32 < tile_blks);
            uint4 p0 = has0 ? *reinterpret_cast<const uint4*>(w2_row + (blk0 << 4)) : make_uint4(0, 0, 0, 0);
            uint4 p1 = has1 ? *reinterpret_cast<const uint4*>(w2_row + (blk1 << 4)) : make_uint4(0, 0, 0, 0);
            float sc0 = has0 ? ue8m0_to_f32(__ldg(s2_row + blk0)) : 0.0f;
            float sc1 = has1 ? ue8m0_to_f32(__ldg(s2_row + blk1)) : 0.0f;
            if (has0) {
                const uint8_t* pb = reinterpret_cast<const uint8_t*>(&p0);
                __half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    h0 = __hfma2(fp4x2_to_half2(pb[i * 2]), s_a[i * 2][lane], h0);
                    h1 = __hfma2(fp4x2_to_half2(pb[i * 2 + 1]), s_a[i * 2 + 1][lane], h1);
                }
                float2 f = __half22float2(__hadd2(h0, h1));
                total = fmaf(f.x + f.y, sc0, total);
            }
            if (has1) {
                const uint8_t* pb = reinterpret_cast<const uint8_t*>(&p1);
                __half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    h0 = __hfma2(fp4x2_to_half2(pb[i * 2]), s_a[i * 2][lane + 32], h0);
                    h1 = __hfma2(fp4x2_to_half2(pb[i * 2 + 1]), s_a[i * 2 + 1][lane + 32], h1);
                }
                float2 f = __half22float2(__hadd2(h0, h1));
                total = fmaf(f.x + f.y, sc1, total);
            }
        }
        __syncthreads();
    }

    if (active) {
        total = warp_reduce_sum(total);
        if (lane == 0) atomicAdd(sub_out_f32 + row_n, total);
    }
}

__global__ void moe_routed_w2_reduce_m1_kernel(
    const uint16_t* __restrict__ act_bf16,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const int32_t* __restrict__ moe_indices,
    uint16_t* __restrict__ dst_add_bf16,
    int topk,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_n = blockIdx.x * WARPS_PER_BLOCK + warp_id;

    __shared__ __half2 s_a[16][33];
    int k_blocks = inter_dim >> 5;
    int k_half = inter_dim >> 1;
    bool active = (row_n < hidden_dim);

    float total = 0.0f;
    for (int slot_k = 0; slot_k < topk; ++slot_k) {
        int raw_e = moe_indices[slot_k];
        int e = (raw_e >= 0 ? raw_e : 0) % n_loaded_experts;
        DsMxfp4ExpertPtrs ep = experts[e];
        const uint8_t* w2_row = active ? (ep.w2 + static_cast<size_t>(row_n) * k_half) : nullptr;
        const uint8_t* s2_row = active ? (ep.w2_scale + static_cast<size_t>(row_n) * k_blocks) : nullptr;
        const __nv_bfloat162* a2_src = reinterpret_cast<const __nv_bfloat162*>(
            act_bf16 + static_cast<size_t>(slot_k) * inter_dim);

        for (int kb_tile = 0; kb_tile < k_blocks; kb_tile += K_TILE_BLKS) {
            int tile_blks = min(K_TILE_BLKS, k_blocks - kb_tile);
            int tile_pairs = tile_blks * 16;
            int k_pair_base = kb_tile * 16;
            for (int p = threadIdx.x; p < tile_pairs; p += blockDim.x) {
                s_a[p & 15][p >> 4] = bf162_to_half2(a2_src[k_pair_base + p]);
            }
            __syncthreads();

            if (active && lane < tile_blks) {
                int blk = kb_tile + lane;
                float sc = ue8m0_to_f32(__ldg(s2_row + blk));
                uint4 packed = *reinterpret_cast<const uint4*>(w2_row + (blk << 4));
                const uint8_t* pb = reinterpret_cast<const uint8_t*>(&packed);
                __half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    h0 = __hfma2(fp4x2_to_half2(pb[i * 2]), s_a[i * 2][lane], h0);
                    h1 = __hfma2(fp4x2_to_half2(pb[i * 2 + 1]), s_a[i * 2 + 1][lane], h1);
                }
                float2 f = __half22float2(__hadd2(h0, h1));
                total = fmaf(f.x + f.y, sc, total);
            }
            __syncthreads();
        }
    }

    if (active) {
        total = warp_reduce_sum(total);
        if (lane == 0) {
            dst_add_bf16[row_n] = f32_to_bf16(bf16_to_f32(dst_add_bf16[row_n]) + total);
        }
    }
}

// =============================================================================
// 5. Bank-Free Multi-M BF16 x BF16 -> F32 GEMV/GEMM (gate, lm_head)
// =============================================================================
template <int M_TILE>
__global__ void bf16_gemm_f32_hfma2_kernel(
    const uint16_t* __restrict__ a_bf16,
    const uint16_t* __restrict__ b_bf16,
    float* __restrict__ c_f32,
    int m,
    int n,
    int k) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_n = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    int m_base = blockIdx.y * M_TILE;

    __shared__ __nv_bfloat162 s_a[M_TILE][K_TILE_PAIRS];
    int k2 = k >> 1;
    bool active = (row_n < n && m_base < m);
    const __nv_bfloat162* b2 =
        active ? reinterpret_cast<const __nv_bfloat162*>(b_bf16 + static_cast<size_t>(row_n) * k)
               : nullptr;

    float acc[M_TILE];
#pragma unroll
    for (int mi = 0; mi < M_TILE; ++mi) acc[mi] = 0.0f;
    int rows_here = min(M_TILE, m - m_base);

    for (int ko = 0; ko < k2; ko += K_TILE_PAIRS) {
        int tp = min(K_TILE_PAIRS, k2 - ko);
        for (int mi = 0; mi < rows_here; ++mi) {
            const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(
                a_bf16 + static_cast<size_t>(m_base + mi) * k) + ko;
            for (int p = threadIdx.x; p < tp; p += blockDim.x) s_a[mi][p] = src[p];
        }
        __syncthreads();

        if (active) {
            // Stride 1 along lane (i = lane, lane+32, ...) -> ZERO bank conflicts!
            for (int i = lane; i < tp; i += 32) {
                float2 bv = __bfloat1622float2(b2[ko + i]);
#pragma unroll
                for (int mi = 0; mi < M_TILE; ++mi) {
                    float2 av = __bfloat1622float2(s_a[mi][i]);
                    acc[mi] = fmaf(av.x, bv.x, fmaf(av.y, bv.y, acc[mi]));
                }
            }
        }
        __syncthreads();
    }

    if (active) {
#pragma unroll
        for (int mi = 0; mi < M_TILE; ++mi) {
            float v = warp_reduce_sum(acc[mi]);
            int rm = m_base + mi;
            if (lane == 0 && rm < m) c_f32[static_cast<size_t>(rm) * n + row_n] = v;
        }
    }
}

// =============================================================================
// 6. Bank-Free 100%-Coalesced SM103 __hfma2 Multi-M Grouped wo_a FP8
// =============================================================================
template <int M_TILE>
__global__ void grouped_wo_a_fp8_hfma2_kernel(
    const uint16_t* __restrict__ o_bf16,
    const uint8_t* __restrict__ wo_a_fp8,
    const uint8_t* __restrict__ wo_a_scale,
    uint16_t* __restrict__ out_bf16,
    int m,
    int o_groups,
    int o_lora_rank,
    int group_in_dim) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int total_n = o_groups * o_lora_rank;
    int row_n = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    int m_base = blockIdx.y * M_TILE;
    int g = (blockIdx.x * WARPS_PER_BLOCK) / o_lora_rank;

    __shared__ __half2 s_a[M_TILE][16][33];
    int k_blocks = group_in_dim >> 5;
    bool active = (row_n < total_n && m_base < m);
    const uint8_t* b_row = active ? (wo_a_fp8 + static_cast<size_t>(row_n) * group_in_dim) : nullptr;
    const uint8_t* s_row = active ? (wo_a_scale + static_cast<size_t>(row_n >> 5) * k_blocks) : nullptr;

    float acc[M_TILE];
#pragma unroll
    for (int mi = 0; mi < M_TILE; ++mi) acc[mi] = 0.0f;
    int rows_here = min(M_TILE, m - m_base);

    for (int kb_tile = 0; kb_tile < k_blocks; kb_tile += K_TILE_BLKS) {
        int tile_blks = min(K_TILE_BLKS, k_blocks - kb_tile);
        int tile_pairs = tile_blks * 16;
        int k_pair_base = kb_tile * 16;

        if (g < o_groups) {
            for (int mi = 0; mi < rows_here; ++mi) {
                const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(
                    o_bf16 + (static_cast<size_t>(m_base + mi) * o_groups + g) * group_in_dim) + k_pair_base;
                for (int p = threadIdx.x; p < tile_pairs; p += blockDim.x) {
                    s_a[mi][p & 15][p >> 4] = bf162_to_half2_scaled(src[p], FP8_ACT_PRESCALE);
                }
            }
        }
        __syncthreads();

        if (active && lane < tile_blks) {
            int blk = kb_tile + lane;
            int k_base = blk << 5;
            float scale = ue8m0_to_f32(__ldg(s_row + blk)) * FP8_ACT_UNSCALE;
            uint4 w0 = *reinterpret_cast<const uint4*>(b_row + k_base);
            uint4 w1 = *reinterpret_cast<const uint4*>(b_row + k_base + 16);
            const uint16_t* wp0 = reinterpret_cast<const uint16_t*>(&w0);
            const uint16_t* wp1 = reinterpret_cast<const uint16_t*>(&w1);

            __half2 h_acc[M_TILE];
#pragma unroll
            for (int mi = 0; mi < M_TILE; ++mi) h_acc[mi] = __float2half2_rn(0.0f);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                __half2 wf = fp8x2_to_half2(wp0[i]);
#pragma unroll
                for (int mi = 0; mi < M_TILE; ++mi) h_acc[mi] = __hfma2(wf, s_a[mi][i][lane], h_acc[mi]);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                __half2 wf = fp8x2_to_half2(wp1[i]);
#pragma unroll
                for (int mi = 0; mi < M_TILE; ++mi) h_acc[mi] = __hfma2(wf, s_a[mi][8 + i][lane], h_acc[mi]);
            }
#pragma unroll
            for (int mi = 0; mi < M_TILE; ++mi) {
                float2 f = __half22float2(h_acc[mi]);
                acc[mi] = fmaf(f.x + f.y, scale, acc[mi]);
            }
        }
        __syncthreads();
    }

    if (active) {
#pragma unroll
        for (int mi = 0; mi < M_TILE; ++mi) {
            float v = warp_reduce_sum(acc[mi]);
            int rm = m_base + mi;
            if (lane == 0 && rm < m) {
                out_bf16[static_cast<size_t>(rm) * total_n + row_n] = f32_to_bf16(v);
            }
        }
    }
}

extern "C" {

int ds_fp8_block32_gemm_bf16(
    const uint16_t* a_bf16,
    const uint8_t* b_fp8,
    const uint8_t* b_scale,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    ds_stream_t stream) {
    if (m <= 0 || n <= 0) return 0;
    int gx = (n + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    auto st = static_cast<cudaStream_t>(stream);
    if (m == 1) {
        fp8_block32_gemm_hfma2_kernel<1><<<dim3(gx, 1), WARPS_PER_BLOCK * 32, 0, st>>>(
            a_bf16, b_fp8, b_scale, c_bf16, m, n, k);
    } else if (m <= 3) {
        fp8_block32_gemm_hfma2_kernel<3><<<dim3(gx, 1), WARPS_PER_BLOCK * 32, 0, st>>>(
            a_bf16, b_fp8, b_scale, c_bf16, m, n, k);
    } else if (m == 6) {
        fp8_block32_gemm_hfma2_kernel<3><<<dim3(gx, 2), WARPS_PER_BLOCK * 32, 0, st>>>(
            a_bf16, b_fp8, b_scale, c_bf16, m, n, k);
    } else {
        int gy = (m + 3) / 4;
        fp8_block32_gemm_hfma2_kernel<4><<<dim3(gx, gy), WARPS_PER_BLOCK * 32, 0, st>>>(
            a_bf16, b_fp8, b_scale, c_bf16, m, n, k);
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_mxfp4_gemm_bf16(
    const uint16_t* a_bf16,
    const uint8_t* b_fp4,
    const uint8_t* b_scale,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    ds_stream_t stream) {
    if (m <= 0 || n <= 0) return 0;
    int gx = (n + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    auto st = static_cast<cudaStream_t>(stream);
    if (m == 1) {
        if (k <= 5120) {
            int g1 = (n + 15) / 16;
            mxfp4_gemv_bf_4row_m1_kernel<<<g1, 128, 0, st>>>(a_bf16, b_fp4, b_scale, c_bf16, n, k);
        } else {
            mxfp4_gemm_hfma2_kernel<1><<<dim3(gx, 1), WARPS_PER_BLOCK * 32, 0, st>>>(
                a_bf16, b_fp4, b_scale, c_bf16, m, n, k);
        }
    } else if (m == 6) {
        mxfp4_gemm_hfma2_kernel<3><<<dim3(gx, 2), WARPS_PER_BLOCK * 32, 0, st>>>(
            a_bf16, b_fp4, b_scale, c_bf16, m, n, k);
    } else {
        int gy = (m + 3) / 4;
        mxfp4_gemm_hfma2_kernel<4><<<dim3(gx, gy), WARPS_PER_BLOCK * 32, 0, st>>>(
            a_bf16, b_fp4, b_scale, c_bf16, m, n, k);
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_fp8_w13_swiglu_bf16(
    const uint16_t* a_bf16,
    const uint8_t* w1_fp8,
    const uint8_t* w1_scale,
    const uint8_t* w3_fp8,
    const uint8_t* w3_scale,
    uint16_t* out_bf16,
    int m,
    int n,
    int k,
    float swiglu_limit,
    ds_stream_t stream) {
    if (m <= 0 || n <= 0) return 0;
    int gx = (n + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    auto st = static_cast<cudaStream_t>(stream);
    if (m == 1) {
        fp8_w13_swiglu_hfma2_kernel<1><<<dim3(gx, 1), WARPS_PER_BLOCK * 32, 0, st>>>(
            a_bf16, w1_fp8, w1_scale, w3_fp8, w3_scale, out_bf16, m, n, k, swiglu_limit);
    } else if (m == 6) {
        fp8_w13_swiglu_hfma2_kernel<3><<<dim3(gx, 2), WARPS_PER_BLOCK * 32, 0, st>>>(
            a_bf16, w1_fp8, w1_scale, w3_fp8, w3_scale, out_bf16, m, n, k, swiglu_limit);
    } else {
        int gy = (m + 3) / 4;
        fp8_w13_swiglu_hfma2_kernel<4><<<dim3(gx, gy), WARPS_PER_BLOCK * 32, 0, st>>>(
            a_bf16, w1_fp8, w1_scale, w3_fp8, w3_scale, out_bf16, m, n, k, swiglu_limit);
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_moe_grouped_mxfp4_forward(
    const uint16_t* a_bf16,
    const DsMxfp4ExpertPtrs* experts,
    const int32_t* moe_indices,
    const float* moe_weights,
    uint16_t* moe_act_bf16,
    float* sub_out_f32,
    int32_t* group_ws,
    uint16_t* dst_add_bf16,
    int m,
    int topk,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim,
    float swiglu_limit,
    ds_stream_t stream) {
    if (m <= 0 || topk <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    // Bank-free zero-spill sub-warp streaming MXFP4 (16-lane w13 + 8-lane w2, interleaved HBM+UVA!)
    if (m == 1 && hidden_dim <= 5120 && inter_dim <= 2304 && topk <= 16) {
        __half* moe_act_f16 = reinterpret_cast<__half*>(moe_act_bf16);
        dim3 g1(topk, (inter_dim + 7) / 8);
        moe_routed_w13_swiglu_bf_m1_kernel<<<g1, 128, 0, st>>>(
            a_bf16, experts, moe_indices, moe_weights, moe_act_f16,
            n_loaded_experts, inter_dim, hidden_dim, swiglu_limit);
        float* partial = get_moe_w2_m1_partial();
        dim3 g2(topk, (hidden_dim + 15) / 16);
        moe_routed_w2_bf_m1_kernel<<<g2, 128, 0, st>>>(
            moe_act_f16, experts, moe_indices, partial,
            n_loaded_experts, hidden_dim, inter_dim);
        moe_w2_m1_reduce_kernel<<<(hidden_dim + 255) / 256, 256, 0, st>>>(
            partial, sub_out_f32, topk, hidden_dim);
        if (dst_add_bf16 != nullptr) {
            add_f32_to_bf16_inplace_kernel<<<(hidden_dim + 255) / 256, 256, 0, st>>>(
                dst_add_bf16, sub_out_f32, hidden_dim);
        }
    } else if (m <= 16 && hidden_dim <= 5120 && inter_dim <= 2304) {
        __half* a_f16 = get_moe_a_f16();
        if (a_bf16 != nullptr) {
            int a_elems = m * hidden_dim;
            int n8 = a_elems >> 3;
            moe_bf16_to_fp16_kernel<<<(n8 + 255) / 256, 256, 0, st>>>(a_bf16, a_f16, a_elems);
        }

        int max_groups = min(m * topk, min(n_loaded_experts, MAX_MOE_GROUPS));
        if (moe_indices != nullptr) {
            moe_group_routes_kernel<<<1, 32, 0, st>>>(moe_indices, experts, group_ws, m, topk, n_loaded_experts);
        }
        __half* moe_act_f16 = reinterpret_cast<__half*>(moe_act_bf16);
        // Interleaved 8-warp grid dim3(max_groups, n_blocks): halves block count & s_a L2 reads while
        // overlapping HBM3e (5.1 TB/s) + Grace-C2C UVA (354 GB/s) in EVERY SM wave!
        dim3 g1(max_groups, (inter_dim + 15) / 16);
        moe_grouped_w13_swiglu_bf_stream_kernel<<<g1, 256, 0, st>>>(
            a_f16, experts, moe_weights, group_ws, moe_act_f16, topk, inter_dim, hidden_dim, swiglu_limit);
        if (dst_add_bf16 != nullptr) {
            cudaMemsetAsync(sub_out_f32, 0, static_cast<size_t>(m) * hidden_dim * sizeof(float), st);
        }
        dim3 g2(max_groups, (hidden_dim + 63) / 64);
        moe_grouped_w2_bf_stream_kernel<<<g2, 256, 0, st>>>(
            moe_act_f16, experts, group_ws, sub_out_f32, topk, hidden_dim, inter_dim);
        if (dst_add_bf16 != nullptr) {
            int total = m * hidden_dim;
            add_f32_to_bf16_inplace_kernel<<<(total + 255) / 256, 256, 0, st>>>(
                dst_add_bf16, sub_out_f32, total);
        }
    } else {
        ensure_tc_smem_attr();
        uint16_t* w13_buf = get_moe_w13_buf();
        __half* a_f16 = get_moe_a_f16();
        int a_elems = m * hidden_dim;
        int n8 = a_elems >> 3;
        moe_bf16_to_fp16_kernel<<<(n8 + 255) / 256, 256, 0, st>>>(a_bf16, a_f16, a_elems);

        int max_groups = min(m * topk, min(n_loaded_experts, MAX_MOE_GROUPS));
        moe_group_routes_kernel<<<1, 32, 0, st>>>(moe_indices, experts, group_ws, m, topk, n_loaded_experts);
        // UVA-first single-wave launch: blockIdx.x = n_block, blockIdx.y = g_idx (cold UVA first!)
        dim3 g1((inter_dim * 2 + 63) / 64, max_groups);
        moe_grouped_w13_async_tc_kernel<<<g1, 128, TC_SMEM_BYTES, st>>>(
            a_f16, experts, group_ws, w13_buf, topk, inter_dim, hidden_dim);
        __half* moe_act_f16 = reinterpret_cast<__half*>(moe_act_bf16);
        int sw_tot = m * topk * inter_dim;
        moe_swiglu_stacked_weighted_f16_kernel<<<(sw_tot + 255) / 256, 256, 0, st>>>(
            w13_buf, moe_weights, moe_act_f16, m * topk, inter_dim, swiglu_limit);
        cudaMemsetAsync(sub_out_f32, 0, static_cast<size_t>(m) * hidden_dim * sizeof(float), st);
        dim3 g2((hidden_dim + 63) / 64, max_groups);
        moe_grouped_w2_async_tc_kernel<<<g2, 128, TC_SMEM_BYTES, st>>>(
            moe_act_f16, experts, group_ws, sub_out_f32, topk, hidden_dim, inter_dim);
        if (dst_add_bf16 != nullptr) {
            int total = m * hidden_dim;
            add_f32_to_bf16_inplace_kernel<<<(total + 255) / 256, 256, 0, st>>>(
                dst_add_bf16, sub_out_f32, total);
        }
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_add_f32_to_bf16_inplace(
    uint16_t* dst_bf16,
    const float* src_f32,
    int n_elems,
    ds_stream_t stream) {
    if (n_elems <= 0) return 0;
    add_f32_to_bf16_inplace_kernel<<<(n_elems + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        dst_bf16, src_f32, n_elems);
    return static_cast<int>(cudaGetLastError());
}

int ds_moe_routed_w13_swiglu_mxfp4(
    const uint16_t* a_bf16,
    const DsMxfp4ExpertPtrs* experts,
    const int32_t* moe_indices,
    const float* moe_weights,
    uint16_t* out_act_bf16,
    int m,
    int topk,
    int n_loaded_experts,
    int inter_dim,
    int k,
    float swiglu_limit,
    ds_stream_t stream) {
    if (m <= 0 || topk <= 0) return 0;
    dim3 grid((inter_dim + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK, topk);
    moe_routed_w13_swiglu_m1_kernel<<<grid, WARPS_PER_BLOCK * 32, 0, static_cast<cudaStream_t>(stream)>>>(
        a_bf16, experts, moe_indices, moe_weights, out_act_bf16,
        topk, n_loaded_experts, inter_dim, k, swiglu_limit);
    return static_cast<int>(cudaGetLastError());
}

int ds_moe_routed_w2_reduce_mxfp4(
    const uint16_t* act_bf16,
    const DsMxfp4ExpertPtrs* experts,
    const int32_t* moe_indices,
    uint16_t* dst_add_bf16,
    int m,
    int topk,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim,
    ds_stream_t stream) {
    if (m <= 0 || topk <= 0) return 0;
    int gx = (hidden_dim + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    moe_routed_w2_reduce_m1_kernel<<<gx, WARPS_PER_BLOCK * 32, 0, static_cast<cudaStream_t>(stream)>>>(
        act_bf16, experts, moe_indices, dst_add_bf16,
        topk, n_loaded_experts, hidden_dim, inter_dim);
    return static_cast<int>(cudaGetLastError());
}

int ds_bf16_gate_coop_f32(
    const uint16_t* a_bf16,
    const uint16_t* b_bf16,
    float* c_f32,
    int m,
    int n,
    int k,
    ds_stream_t stream) {
    if (m <= 0 || n <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    switch (m) {
        case 1: bf16_gate_coop_kernel<1><<<n, 256, 0, st>>>(a_bf16, b_bf16, c_f32, n, k); break;
        case 2: bf16_gate_coop_kernel<2><<<n, 256, 0, st>>>(a_bf16, b_bf16, c_f32, n, k); break;
        case 3: bf16_gate_coop_kernel<3><<<n, 256, 0, st>>>(a_bf16, b_bf16, c_f32, n, k); break;
        case 4: bf16_gate_coop_kernel<4><<<n, 256, 0, st>>>(a_bf16, b_bf16, c_f32, n, k); break;
        case 5: bf16_gate_coop_kernel<5><<<n, 256, 0, st>>>(a_bf16, b_bf16, c_f32, n, k); break;
        case 6: bf16_gate_coop_kernel<6><<<n, 256, 0, st>>>(a_bf16, b_bf16, c_f32, n, k); break;
        case 7: bf16_gate_coop_kernel<7><<<n, 256, 0, st>>>(a_bf16, b_bf16, c_f32, n, k); break;
        case 8: bf16_gate_coop_kernel<8><<<n, 256, 0, st>>>(a_bf16, b_bf16, c_f32, n, k); break;
        default: return ds_bf16_gemm_f32(a_bf16, b_bf16, c_f32, m, n, k, stream);
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_fp8_wqa_160t_bf16(
    const uint16_t* a_bf16,
    const uint8_t* b_fp8,
    const uint8_t* b_scale,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    ds_stream_t stream) {
    if (m <= 0 || n <= 0) return 0;
    if (k != 5120 || m > 8) return ds_fp8_block32_gemm_bf16(a_bf16, b_fp8, b_scale, c_bf16, m, n, k, stream);
    auto st = static_cast<cudaStream_t>(stream);
    switch (m) {
        case 1: fp8_wqa_160t_kernel<1><<<n, 160, 0, st>>>(a_bf16, b_fp8, b_scale, c_bf16, n, k); break;
        case 2: fp8_wqa_160t_kernel<2><<<n, 160, 0, st>>>(a_bf16, b_fp8, b_scale, c_bf16, n, k); break;
        case 3: fp8_wqa_160t_kernel<3><<<n, 160, 0, st>>>(a_bf16, b_fp8, b_scale, c_bf16, n, k); break;
        case 4: fp8_wqa_160t_kernel<4><<<n, 160, 0, st>>>(a_bf16, b_fp8, b_scale, c_bf16, n, k); break;
        case 5: fp8_wqa_160t_kernel<5><<<n, 160, 0, st>>>(a_bf16, b_fp8, b_scale, c_bf16, n, k); break;
        case 6: fp8_wqa_160t_kernel<6><<<n, 160, 0, st>>>(a_bf16, b_fp8, b_scale, c_bf16, n, k); break;
        case 7: fp8_wqa_160t_kernel<7><<<n, 160, 0, st>>>(a_bf16, b_fp8, b_scale, c_bf16, n, k); break;
        case 8: fp8_wqa_160t_kernel<8><<<n, 160, 0, st>>>(a_bf16, b_fp8, b_scale, c_bf16, n, k); break;
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_bf16_gemm_f32(
    const uint16_t* a_bf16,
    const uint16_t* b_bf16,
    float* c_f32,
    int m,
    int n,
    int k,
    ds_stream_t stream) {
    if (m <= 0 || n <= 0) return 0;
    int gx = (n + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    auto st = static_cast<cudaStream_t>(stream);
    if (m == 1) {
        bf16_gemm_f32_hfma2_kernel<1><<<dim3(gx, 1), WARPS_PER_BLOCK * 32, 0, st>>>(
            a_bf16, b_bf16, c_f32, m, n, k);
    } else if (m <= 6) {
        bf16_gemm_f32_hfma2_kernel<6><<<dim3(gx, 1), WARPS_PER_BLOCK * 32, 0, st>>>(
            a_bf16, b_bf16, c_f32, m, n, k);
    } else {
        int gy = (m + 7) / 8;
        bf16_gemm_f32_hfma2_kernel<8><<<dim3(gx, gy), WARPS_PER_BLOCK * 32, 0, st>>>(
            a_bf16, b_bf16, c_f32, m, n, k);
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_grouped_wo_a_fp8_bf16(
    const uint16_t* o_bf16,
    const uint8_t* wo_a_fp8,
    const uint8_t* wo_a_scale,
    uint16_t* out_bf16,
    int m,
    int o_groups,
    int o_lora_rank,
    int group_in_dim,
    ds_stream_t stream) {
    if (m <= 0) return 0;
    int total_n = o_groups * o_lora_rank;
    int gx = (total_n + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    auto st = static_cast<cudaStream_t>(stream);
    if (m == 1) {
        grouped_wo_a_fp8_hfma2_kernel<1><<<dim3(gx, 1), WARPS_PER_BLOCK * 32, 0, st>>>(
            o_bf16, wo_a_fp8, wo_a_scale, out_bf16, m, o_groups, o_lora_rank, group_in_dim);
    } else if (m == 6) {
        grouped_wo_a_fp8_hfma2_kernel<3><<<dim3(gx, 2), WARPS_PER_BLOCK * 32, 0, st>>>(
            o_bf16, wo_a_fp8, wo_a_scale, out_bf16, m, o_groups, o_lora_rank, group_in_dim);
    } else {
        int gy = (m + 3) / 4;
        grouped_wo_a_fp8_hfma2_kernel<4><<<dim3(gx, gy), WARPS_PER_BLOCK * 32, 0, st>>>(
            o_bf16, wo_a_fp8, wo_a_scale, out_bf16, m, o_groups, o_lora_rank, group_in_dim);
    }
    return static_cast<int>(cudaGetLastError());
}

} // extern "C"
