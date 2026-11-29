#include "ds_common.cuh"
#include "ds_kernels.h"
#include <cuda_fp8.h>

extern "C" void ds_cublaslt_get_main_act_ptrs(uint8_t** out_fp8, uint8_t** out_sf);

static constexpr int MLA_MAX_TOTAL_SPLITS = 64;
static float* g_mla_split_o = nullptr;    // [MLA_MAX_TOTAL_SPLITS, 64, 512]
static float2* g_mla_split_ml = nullptr;  // [MLA_MAX_TOTAL_SPLITS, 64]

static inline void ensure_mla_split_ws() {
    if (!g_mla_split_o) {
        cudaMalloc(&g_mla_split_o, static_cast<size_t>(MLA_MAX_TOTAL_SPLITS) * 64 * 512 * sizeof(float));
        cudaMalloc(&g_mla_split_ml, static_cast<size_t>(MLA_MAX_TOTAL_SPLITS) * 64 * sizeof(float2));
    }
}

__device__ __forceinline__ void mla_mma_m16n8k16_bf16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ uint32_t mla_apply_rope_u32(uint32_t u, float c, float s) {
    __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&u);
    float2 f = __bfloat1622float2(b2);
    __nv_bfloat162 r = __floats2bfloat162_rn(f.x * c - f.y * s, f.x * s + f.y * c);
    return *reinterpret_cast<const uint32_t*>(&r);
}

__device__ __forceinline__ void mla_cp_async_16(void* smem_ptr, const void* glob_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
}

__device__ __forceinline__ void mla_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void mla_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ float2 attn_fma_f32x2(float2 a, float2 b, float2 c) {
    uint64_t da = *reinterpret_cast<const uint64_t*>(&a);
    uint64_t db = *reinterpret_cast<const uint64_t*>(&b);
    uint64_t dc = *reinterpret_cast<const uint64_t*>(&c);
    uint64_t dd;
    asm("fma.rn.f32x2 %0, %1, %2, %3;" : "=l"(dd) : "l"(da), "l"(db), "l"(dc));
    return *reinterpret_cast<const float2*>(&dd);
}

__device__ __forceinline__ float2 attn_mul_f32x2(float2 a, float2 b) {
    uint64_t da = *reinterpret_cast<const uint64_t*>(&a);
    uint64_t db = *reinterpret_cast<const uint64_t*>(&b);
    uint64_t dd;
    asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(dd) : "l"(da), "l"(db));
    return *reinterpret_cast<const float2*>(&dd);
}

__device__ __forceinline__ float2 attn_add_f32x2(float2 a, float2 b) {
    uint64_t da = *reinterpret_cast<const uint64_t*>(&a);
    uint64_t db = *reinterpret_cast<const uint64_t*>(&b);
    uint64_t dd;
    asm("add.rn.f32x2 %0, %1, %2;" : "=l"(dd) : "l"(da), "l"(db));
    return *reinterpret_cast<const float2*>(&dd);
}

__device__ __forceinline__ size_t mla_swizzle_sf_idx(int r, int c, int padded_cols) {
    int rb = r >> 7;
    int r_in = r & 127;
    int cb = c >> 2;
    int c_in = c & 3;
    int r32 = r_in & 31;
    int r4 = r_in >> 5;
    size_t tile_idx = static_cast<size_t>(rb) * (padded_cols >> 2) + cb;
    return tile_idx * 512 + r32 * 16 + r4 * 4 + c_in;
}

// SM103 Zero-Barrier Warp-Split FlashAttention for DeepSeek-V4.1 Sparse MLA (H=64, D=512).
// Each of the 8 warps in a block independently holds all D=512 elements (16 elems/lane via 2x uint4!)
// in registers and runs online FlashAttention over 1/8th of topk with ZERO __syncthreads() in the loop!
// Only ONE shared-memory log-sum-exp merge runs across the 8 warps at the end + learned attn_sink.
static constexpr int MLA_WARPS = 8;

template <bool FUSED_ROPE, bool WRITE_MXFP8, bool DUAL_KV = false, int N_WARPS = MLA_WARPS>
__global__ void sparse_mla_attn_bf16_warp_split_kernel(
    const uint16_t* __restrict__ q_bf16,       // [M, n_heads, 512]
    const uint16_t* __restrict__ kv_bf16,      // [kv_len, 512] or [max_batch, window_size, 512]
    const uint16_t* __restrict__ comp_kv_base, // [max_batch, max_comp_len, 512] (when DUAL_KV)
    const int32_t* __restrict__ seq_slots,     // [M] (when DUAL_KV)
    const float* __restrict__ attn_sink,       // [n_heads]
    const int32_t* __restrict__ topk_idxs,     // [M, topk]
    const float* __restrict__ cos_sin,         // [max_pos, rope_dim] (when FUSED_ROPE)
    const int32_t* __restrict__ pos_ids,       // [M] (when FUSED_ROPE)
    uint16_t* __restrict__ o_bf16,             // [M, n_heads, 512] (when !WRITE_MXFP8)
    uint8_t* __restrict__ o_fp8_grouped,       // [o_groups, M, group_in_dim] (when WRITE_MXFP8)
    uint8_t* __restrict__ o_sf_grouped,        // [o_groups, pad_M * pad_K] (when WRITE_MXFP8)
    int m,
    int n_heads,
    int head_dim,
    int rope_dim,
    int o_groups,
    int window_size,
    int max_comp_len,
    int topk,
    float softmax_scale) {
    int m_idx = blockIdx.x;
    int h_idx = blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    // Special fast path for DeepSeek-V4.1 head_dim == 512 (16 BF16 = 2 uint4 per lane!)
    const uint4* q4 = reinterpret_cast<const uint4*>(
        q_bf16 + (static_cast<size_t>(m_idx) * n_heads + h_idx) * head_dim);
    const int32_t* idx_row = topk_idxs + static_cast<size_t>(m_idx) * topk;

    // Load 16 Q elements per lane (2 x uint4) into registers
    float q_reg[16];
    float acc_o[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc_o[i] = 0.0f;

    uint4 qv0 = q4[lane];
    uint4 qv1 = q4[lane + 32];
    const __nv_bfloat162* q2_0 = reinterpret_cast<const __nv_bfloat162*>(&qv0);
    const __nv_bfloat162* q2_1 = reinterpret_cast<const __nv_bfloat162*>(&qv1);
#pragma unroll
    // Preload RoPE cos/sin into registers for lanes 24..31 (dims 448..511 = last 64 dims!)
    float rc[4], rs[4];
    if constexpr (FUSED_ROPE) {
        if (lane >= 24) {
            int pos = pos_ids[m_idx];
            const float* cs = cos_sin + static_cast<size_t>(pos) * rope_dim + (lane - 24) * 8;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                rc[j] = cs[j * 2];
                rs[j] = cs[j * 2 + 1];
            }
        }
    }

    for (int j = 0; j < 4; ++j) {
        float2 f0 = __bfloat1622float2(q2_0[j]);
        float2 f1 = __bfloat1622float2(q2_1[j]);
        q_reg[j * 2] = f0.x;
        q_reg[j * 2 + 1] = f0.y;
        if constexpr (FUSED_ROPE) {
            if (lane >= 24) {
                float x0 = f1.x, x1 = f1.y;
                q_reg[8 + j * 2] = x0 * rc[j] - x1 * rs[j];
                q_reg[8 + j * 2 + 1] = x0 * rs[j] + x1 * rc[j];
            } else {
                q_reg[8 + j * 2] = f1.x;
                q_reg[8 + j * 2 + 1] = f1.y;
            }
        } else {
            q_reg[8 + j * 2] = f1.x;
            q_reg[8 + j * 2 + 1] = f1.y;
        }
    }

    float max_s = -1e30f;
    float sum_exp = 0.0f;

    const uint16_t* win_kv_seq = kv_bf16;
    const uint16_t* comp_kv_seq = comp_kv_base;
    if constexpr (DUAL_KV) {
        int seq_slot = seq_slots[m_idx];
        win_kv_seq = kv_bf16 + static_cast<size_t>(seq_slot) * window_size * head_dim;
        if (comp_kv_base != nullptr) {
            comp_kv_seq = comp_kv_base + static_cast<size_t>(seq_slot) * max_comp_len * head_dim;
        }
    }

    // Each warp strides over topk independently -> ZERO __syncthreads() in loop!
    for (int t = warp; t < topk; t += N_WARPS) {
        int32_t kv_idx = __ldg(idx_row + t);
        if (kv_idx < 0) continue;

        const uint16_t* kv_ptr;
        if constexpr (DUAL_KV) {
            if (kv_idx < window_size) {
                kv_ptr = win_kv_seq + static_cast<size_t>(kv_idx) * head_dim;
            } else {
                kv_ptr = comp_kv_seq + static_cast<size_t>(kv_idx - window_size) * head_dim;
            }
        } else {
            kv_ptr = kv_bf16 + static_cast<size_t>(kv_idx) * head_dim;
        }
        const uint4* kv4 = reinterpret_cast<const uint4*>(kv_ptr);
        uint4 kvv0 = __ldg(kv4 + lane);
        uint4 kvv1 = __ldg(kv4 + lane + 32);
        const __nv_bfloat162* k2_0 = reinterpret_cast<const __nv_bfloat162*>(&kvv0);
        const __nv_bfloat162* k2_1 = reinterpret_cast<const __nv_bfloat162*>(&kvv1);

        float2 kv_reg[8];
        float2 dot0 = make_float2(0.0f, 0.0f), dot1 = make_float2(0.0f, 0.0f);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(k2_0[j]);
            float2 f1 = __bfloat1622float2(k2_1[j]);
            kv_reg[j] = f0;
            kv_reg[4 + j] = f1;
            dot0 = attn_fma_f32x2(make_float2(q_reg[j * 2], q_reg[j * 2 + 1]), f0, dot0);
            dot1 = attn_fma_f32x2(make_float2(q_reg[8 + j * 2], q_reg[8 + j * 2 + 1]), f1, dot1);
        }

        // Warp-only butterfly reduction -> all 32 lanes get exact `sc` in 5 shuffle cycles!
        float2 dsum = attn_add_f32x2(dot0, dot1);
        float dot = dsum.x + dsum.y;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        }
        float sc = dot * softmax_scale;

        float new_max = fmaxf(max_s, sc);
        float scale_prev = expf(max_s - new_max);
        float p = expf(sc - new_max);
        sum_exp = sum_exp * scale_prev + p;
        max_s = new_max;

        float2 p2 = make_float2(p, p);
        float2 sp2 = make_float2(scale_prev, scale_prev);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float2 cur = make_float2(acc_o[i * 2], acc_o[i * 2 + 1]);
            float2 nxt = attn_fma_f32x2(p2, kv_reg[i], attn_mul_f32x2(cur, sp2));
            acc_o[i * 2] = nxt.x;
            acc_o[i * 2 + 1] = nxt.y;
        }
    }

    // Merge the N_WARPS warps via exact online log-sum-exp in shared memory (8 KB for 4w, 16 KB for 8w)
    __shared__ float s_max[N_WARPS];
    __shared__ float s_sum[N_WARPS];
    __shared__ float s_out[N_WARPS][512];

    if (lane == 0) {
        s_max[warp] = max_s;
        s_sum[warp] = sum_exp;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_out[warp][lane * 8 + i] = acc_o[i];
        s_out[warp][(lane + 32) * 8 + i] = acc_o[8 + i];
    }
    __syncthreads();

    // Warp 0 reduces across all N_WARPS warps + adds attn_sink and writes final output
    if (warp == 0) {
        float g_max = -1e30f;
#pragma unroll
        for (int w = 0; w < N_WARPS; ++w) {
            g_max = fmaxf(g_max, s_max[w]);
        }

        float w_scale[N_WARPS];
        float g_sum = expf(attn_sink[h_idx] - g_max);
#pragma unroll
        for (int w = 0; w < N_WARPS; ++w) {
            float sc = (s_sum[w] > 0.0f) ? expf(s_max[w] - g_max) : 0.0f;
            w_scale[w] = sc;
            g_sum += s_sum[w] * sc;
        }
        float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;

        float v0[8], v1[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
            int idx0 = lane * 8 + j * 2;
            int idx1 = (lane + 32) * 8 + j * 2;
#pragma unroll
            for (int w = 0; w < N_WARPS; ++w) {
                float sc = w_scale[w];
                a0 = fmaf(sc, s_out[w][idx0], a0);
                a1 = fmaf(sc, s_out[w][idx0 + 1], a1);
                b0 = fmaf(sc, s_out[w][idx1], b0);
                b1 = fmaf(sc, s_out[w][idx1 + 1], b1);
            }
            v0[j * 2] = a0 * inv_sum;
            v0[j * 2 + 1] = a1 * inv_sum;
            float ob0 = b0 * inv_sum, ob1 = b1 * inv_sum;
            if constexpr (FUSED_ROPE) {
                if (lane >= 24) {
                    // Inverse RoPE (-s) on output dims 448..511 directly in registers!
                    float r0 = ob0 * rc[j] + ob1 * rs[j];
                    float r1 = -ob0 * rs[j] + ob1 * rc[j];
                    ob0 = r0;
                    ob1 = r1;
                }
            }
            v1[j * 2] = ob0;
            v1[j * 2 + 1] = ob1;
        }

        if constexpr (WRITE_MXFP8) {
            // Direct register-to-MXFP8 grouped output for grouped_wo_a (eliminates 524KB BF16 round-trip!)
            int heads_per_g = n_heads / o_groups;
            int g = h_idx / heads_per_g;
            int h_in_g = h_idx - g * heads_per_g;
            int group_in_dim = heads_per_g * head_dim;
            int k_blks = group_in_dim >> 5;
            int pad_k = ((k_blks + 3) / 4) * 4;
            int pad_m = ((m + 127) / 128) * 128;
            size_t per_g_a_bytes = static_cast<size_t>(m) * group_in_dim;
            size_t per_g_sa_bytes = static_cast<size_t>(pad_m) * pad_k;
            uint8_t* dst_fp8 = o_fp8_grouped + g * per_g_a_bytes + static_cast<size_t>(m_idx) * group_in_dim;
            uint8_t* dst_sf = o_sf_grouped + g * per_g_sa_bytes;

            auto emit_half = [&](const float vv[8], int half_off) {
                float amax = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(vv[i]));
                // 4 consecutive lanes (lane & ~3 .. +3) form 1 exact 32-element MXFP8 block!
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                amax = fmaxf(amax, 1e-4f);
                float scaled = amax * (1.0f / 448.0f);
                uint32_t bits = __float_as_uint(scaled);
                int exp_u = static_cast<int>((bits >> 23) & 0xFFu) - 127;
                if ((bits & 0x7FFFFFu) != 0) exp_u += 1;
                uint8_t ue8m0 = static_cast<uint8_t>(max(1, min(254, exp_u + 127)));
                float inv_s = __uint_as_float(static_cast<uint32_t>(254 - ue8m0) << 23);

                uint8_t qbytes[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float q = fminf(fmaxf(vv[i] * inv_s, -448.0f), 448.0f);
                    qbytes[i] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(q, __NV_SATFINITE, __NV_E4M3));
                }
                int col = h_in_g * head_dim + half_off + lane * 8;
                *reinterpret_cast<uint2*>(dst_fp8 + col) = *reinterpret_cast<const uint2*>(qbytes);
                if ((lane & 3) == 0) {
                    int blk = col >> 5;
                    dst_sf[mla_swizzle_sf_idx(m_idx, blk, pad_k)] = ue8m0;
                }
            };
            emit_half(v0, 0);
            emit_half(v1, 256);
        } else {
            uint4* o4 = reinterpret_cast<uint4*>(
                o_bf16 + (static_cast<size_t>(m_idx) * n_heads + h_idx) * head_dim);
            uint4 ov0, ov1;
            __nv_bfloat162* o2_0 = reinterpret_cast<__nv_bfloat162*>(&ov0);
            __nv_bfloat162* o2_1 = reinterpret_cast<__nv_bfloat162*>(&ov1);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                o2_0[j] = __floats2bfloat162_rn(v0[j * 2], v0[j * 2 + 1]);
                o2_1[j] = __floats2bfloat162_rn(v1[j * 2], v1[j * 2 + 1]);
            }
            o4[lane] = ov0;
            o4[lane + 32] = ov1;
        }
    }
}

// Ultra-fast 1-warp-per-head (4 heads/block = 128 threads, 0B SMEM, 0 __syncthreads(), 8x fewer Q loads!)
// for short-window Sparse MLA (topk <= 16)! Eliminates 16KB SMEM merge + 8x redundant Q loads (~2us vs 9.3us!).
template <bool FUSED_ROPE, bool WRITE_MXFP8, bool DUAL_KV = false>
__global__ void sparse_mla_attn_bf16_1warp_kernel(
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ kv_bf16,
    const uint16_t* __restrict__ comp_kv_base,
    const int32_t* __restrict__ seq_slots,
    const float* __restrict__ attn_sink,
    const int32_t* __restrict__ topk_idxs,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    uint16_t* __restrict__ o_bf16,
    uint8_t* __restrict__ o_fp8_grouped,
    uint8_t* __restrict__ o_sf_grouped,
    int m,
    int n_heads,
    int head_dim,
    int rope_dim,
    int o_groups,
    int window_size,
    int max_comp_len,
    int topk,
    float softmax_scale) {
    int m_idx = blockIdx.x;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int h_idx = blockIdx.y * (blockDim.x >> 5) + warp;
    if (h_idx >= n_heads) return;

    const uint4* q4 = reinterpret_cast<const uint4*>(
        q_bf16 + (static_cast<size_t>(m_idx) * n_heads + h_idx) * head_dim);
    const int32_t* idx_row = topk_idxs + static_cast<size_t>(m_idx) * topk;

    float q_reg[16];
    float acc_o[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc_o[i] = 0.0f;

    uint4 qv0 = __ldg(q4 + lane);
    uint4 qv1 = __ldg(q4 + lane + 32);
    const __nv_bfloat162* q2_0 = reinterpret_cast<const __nv_bfloat162*>(&qv0);
    const __nv_bfloat162* q2_1 = reinterpret_cast<const __nv_bfloat162*>(&qv1);

    float rc[4], rs[4];
    if constexpr (FUSED_ROPE) {
        if (lane >= 24) {
            int pos = pos_ids[m_idx];
            const float* cs = cos_sin + static_cast<size_t>(pos) * rope_dim + (lane - 24) * 8;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                rc[j] = cs[j * 2];
                rs[j] = cs[j * 2 + 1];
            }
        }
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f0 = __bfloat1622float2(q2_0[j]);
        float2 f1 = __bfloat1622float2(q2_1[j]);
        q_reg[j * 2] = f0.x;
        q_reg[j * 2 + 1] = f0.y;
        if constexpr (FUSED_ROPE) {
            if (lane >= 24) {
                float x0 = f1.x, x1 = f1.y;
                q_reg[8 + j * 2] = x0 * rc[j] - x1 * rs[j];
                q_reg[8 + j * 2 + 1] = x0 * rs[j] + x1 * rc[j];
            } else {
                q_reg[8 + j * 2] = f1.x;
                q_reg[8 + j * 2 + 1] = f1.y;
            }
        } else {
            q_reg[8 + j * 2] = f1.x;
            q_reg[8 + j * 2 + 1] = f1.y;
        }
    }

    float max_s = -1e30f;
    float sum_exp = 0.0f;

    const uint16_t* win_kv_seq = kv_bf16;
    const uint16_t* comp_kv_seq = comp_kv_base;
    if constexpr (DUAL_KV) {
        int seq_slot = seq_slots[m_idx];
        win_kv_seq = kv_bf16 + static_cast<size_t>(seq_slot) * window_size * head_dim;
        if (comp_kv_base != nullptr) {
            comp_kv_seq = comp_kv_base + static_cast<size_t>(seq_slot) * max_comp_len * head_dim;
        }
    }

    for (int t = 0; t < topk; ++t) {
        int32_t kv_idx = __ldg(idx_row + t);
        if (kv_idx < 0) continue;

        const uint16_t* kv_ptr;
        if constexpr (DUAL_KV) {
            kv_ptr = (kv_idx < window_size)
                ? (win_kv_seq + static_cast<size_t>(kv_idx) * head_dim)
                : (comp_kv_seq + static_cast<size_t>(kv_idx - window_size) * head_dim);
        } else {
            kv_ptr = kv_bf16 + static_cast<size_t>(kv_idx) * head_dim;
        }
        const uint4* kv4 = reinterpret_cast<const uint4*>(kv_ptr);
        uint4 kvv0 = __ldg(kv4 + lane);
        uint4 kvv1 = __ldg(kv4 + lane + 32);
        const __nv_bfloat162* k2_0 = reinterpret_cast<const __nv_bfloat162*>(&kvv0);
        const __nv_bfloat162* k2_1 = reinterpret_cast<const __nv_bfloat162*>(&kvv1);

        float2 kv_reg[8];
        float2 dot0 = make_float2(0.0f, 0.0f), dot1 = make_float2(0.0f, 0.0f);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(k2_0[j]);
            float2 f1 = __bfloat1622float2(k2_1[j]);
            kv_reg[j] = f0;
            kv_reg[4 + j] = f1;
            dot0 = attn_fma_f32x2(make_float2(q_reg[j * 2], q_reg[j * 2 + 1]), f0, dot0);
            dot1 = attn_fma_f32x2(make_float2(q_reg[8 + j * 2], q_reg[8 + j * 2 + 1]), f1, dot1);
        }

        float2 dsum = attn_add_f32x2(dot0, dot1);
        float dot = dsum.x + dsum.y;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        }
        float sc = dot * softmax_scale;

        float new_max = fmaxf(max_s, sc);
        float scale_prev = expf(max_s - new_max);
        float p = expf(sc - new_max);
        sum_exp = sum_exp * scale_prev + p;
        max_s = new_max;
        float2 p2 = make_float2(p, p);
        float2 sp2 = make_float2(scale_prev, scale_prev);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float2 cur = make_float2(acc_o[i * 2], acc_o[i * 2 + 1]);
            float2 nxt = attn_fma_f32x2(p2, kv_reg[i], attn_mul_f32x2(cur, sp2));
            acc_o[i * 2] = nxt.x;
            acc_o[i * 2 + 1] = nxt.y;
        }
    }

    float g_sum = sum_exp + expf(attn_sink[h_idx] - max_s);
    float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;

    float v0[8], v1[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v0[j * 2] = acc_o[j * 2] * inv_sum;
        v0[j * 2 + 1] = acc_o[j * 2 + 1] * inv_sum;
        float ob0 = acc_o[8 + j * 2] * inv_sum;
        float ob1 = acc_o[8 + j * 2 + 1] * inv_sum;
        if constexpr (FUSED_ROPE) {
            if (lane >= 24) {
                float r0 = ob0 * rc[j] + ob1 * rs[j];
                float r1 = -ob0 * rs[j] + ob1 * rc[j];
                ob0 = r0;
                ob1 = r1;
            }
        }
        v1[j * 2] = ob0;
        v1[j * 2 + 1] = ob1;
    }

    if constexpr (WRITE_MXFP8) {
        int heads_per_g = n_heads / o_groups;
        int g = h_idx / heads_per_g;
        int h_in_g = h_idx - g * heads_per_g;
        int group_in_dim = heads_per_g * head_dim;
        int k_blks = group_in_dim >> 5;
        int pad_k = ((k_blks + 3) / 4) * 4;
        int pad_m = ((m + 127) / 128) * 128;
        size_t per_g_a_bytes = static_cast<size_t>(m) * group_in_dim;
        size_t per_g_sa_bytes = static_cast<size_t>(pad_m) * pad_k;
        uint8_t* dst_fp8 = o_fp8_grouped + g * per_g_a_bytes + static_cast<size_t>(m_idx) * group_in_dim;
        uint8_t* dst_sf = o_sf_grouped + g * per_g_sa_bytes;

        auto emit_half = [&](const float vv[8], int half_off) {
            float amax = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(vv[i]));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            amax = fmaxf(amax, 1e-4f);
            float scaled = amax * (1.0f / 448.0f);
            uint32_t bits = __float_as_uint(scaled);
            int exp_u = static_cast<int>((bits >> 23) & 0xFFu) - 127;
            if ((bits & 0x7FFFFFu) != 0) exp_u += 1;
            uint8_t ue8m0 = static_cast<uint8_t>(max(1, min(254, exp_u + 127)));
            float inv_s = __uint_as_float(static_cast<uint32_t>(254 - ue8m0) << 23);

            uint8_t qbytes[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float q = fminf(fmaxf(vv[i] * inv_s, -448.0f), 448.0f);
                qbytes[i] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(q, __NV_SATFINITE, __NV_E4M3));
            }
            int col = h_in_g * head_dim + half_off + lane * 8;
            *reinterpret_cast<uint2*>(dst_fp8 + col) = *reinterpret_cast<const uint2*>(qbytes);
            if ((lane & 3) == 0) {
                int blk = col >> 5;
                dst_sf[mla_swizzle_sf_idx(m_idx, blk, pad_k)] = ue8m0;
            }
        };
        emit_half(v0, 0);
        emit_half(v1, 256);
    } else {
        uint4* o4 = reinterpret_cast<uint4*>(
            o_bf16 + (static_cast<size_t>(m_idx) * n_heads + h_idx) * head_dim);
        uint4 ov0, ov1;
        __nv_bfloat162* o2_0 = reinterpret_cast<__nv_bfloat162*>(&ov0);
        __nv_bfloat162* o2_1 = reinterpret_cast<__nv_bfloat162*>(&ov1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            o2_0[j] = __floats2bfloat162_rn(v0[j * 2], v0[j * 2 + 1]);
            o2_1[j] = __floats2bfloat162_rn(v1[j * 2], v1[j * 2 + 1]);
        }
        o4[lane] = ov0;
        o4[lane + 32] = ov1;
    }
}

__device__ __forceinline__ void mla_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

__device__ __forceinline__ void mla_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

// ============================================================================
// SM103 Tensor Core Split-KV FlashMLA (H=64 in 4x16 head-groups, D=512 split 4x128)
// cp.async double-buffered KV tiles overlap HBM3e loads with Q load and Tensor Core QK^T/PV!
// ============================================================================
template <bool FUSED_ROPE, bool DUAL_KV>
__global__ void __launch_bounds__(128, 4) sparse_mla_tc_splitkv_stage1_kernel(
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ kv_bf16,
    const uint16_t* __restrict__ comp_kv_base,
    const int32_t* __restrict__ seq_slots,
    const int32_t* __restrict__ topk_idxs,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    float* __restrict__ split_o,
    float2* __restrict__ split_ml,
    int n_heads,
    int rope_dim,
    int window_size,
    int max_comp_len,
    int topk,
    int num_splits,
    float softmax_scale) {
    int sp = blockIdx.x;
    int hgrp = blockIdx.y;
    int m_idx = blockIdx.z;
    int h_base = hgrp * 16;

    int tid = threadIdx.x;
    int warp = tid >> 5;   // 0..3 -> D slices [0..127], [128..255], [256..383], [384..511]
    int lane = tid & 31;
    int gid = lane >> 2;   // 0..7
    int tid4 = lane & 3;   // 0..3
    int d_warp_base = warp * 128;

    int n_tiles = (topk + 15) >> 4;
    int tiles_per_sp = (n_tiles + num_splits - 1) / num_splits;
    int tile_begin = sp * tiles_per_sp;
    int tile_end = min(n_tiles, tile_begin + tiles_per_sp);

    // Double-buffered bank-conflict-free SMEM: 2 x 16 x 260 u32 = 33.28 KB
    __shared__ uint32_t s_kv[2][16][260];
    __shared__ float s_scores[4][16][17];
    __shared__ uint32_t s_p[16][8];
    __shared__ float s_max[16];
    __shared__ float s_sum[16];
    __shared__ float s_scale_prev[16];
    __shared__ int32_t s_kv_idx[2][16];
    __shared__ int s_any_valid[2];

    if (tid < 16) {
        s_max[tid] = -1e30f;
        s_sum[tid] = 0.0f;
    }

    const int32_t* idx_row = topk_idxs + static_cast<size_t>(m_idx) * topk;
    const uint16_t* win_kv_seq = kv_bf16;
    const uint16_t* comp_kv_seq = comp_kv_base;
    if constexpr (DUAL_KV) {
        int seq_slot = seq_slots[m_idx];
        win_kv_seq = kv_bf16 + static_cast<size_t>(seq_slot) * window_size * 512;
        if (comp_kv_base != nullptr) {
            comp_kv_seq = comp_kv_base + static_cast<size_t>(seq_slot) * max_comp_len * 512;
        }
    }

    const int load_r_sub = tid >> 6; // 0 or 1
    const int load_c4 = tid & 63;    // 0..63 (64 uint4 = 512 BF16)
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    auto prefetch_tile = [&](int tile, int buf) {
        int t_start = tile << 4;
        // Warp-level ballot + shuffle across all 4 warps (16 int32s = 64B L1 hit): ZERO __syncthreads() inside prefetch!
        int32_t my_kv = (lane < 16 && (t_start + lane) < topk) ? __ldg(idx_row + t_start + lane) : -1;
        uint32_t vmask = __ballot_sync(0xFFFFFFFFu, (lane < 16) && (my_kv >= 0));
        if (tid < 16) {
            s_kv_idx[buf][tid] = my_kv;
        }
        if (tid == 0) {
            s_any_valid[buf] = (vmask != 0u) ? 1 : 0;
        }
        if (vmask != 0u) {
#pragma unroll
            for (int rb = 0; rb < 16; rb += 2) {
                int r = rb + load_r_sub;
                int32_t kv_i = __shfl_sync(0xFFFFFFFFu, my_kv, r);
                uint4* dst4 = reinterpret_cast<uint4*>(s_kv[buf][r]);
                if (kv_i >= 0) {
                    const uint16_t* kv_ptr;
                    if constexpr (DUAL_KV) {
                        kv_ptr = (kv_i < window_size)
                            ? (win_kv_seq + static_cast<size_t>(kv_i) * 512)
                            : (comp_kv_seq + static_cast<size_t>(kv_i - window_size) * 512);
                    } else {
                        kv_ptr = kv_bf16 + static_cast<size_t>(kv_i) * 512;
                    }
                    mla_cp_async_16(dst4 + load_c4, reinterpret_cast<const uint4*>(kv_ptr) + load_c4);
                } else {
                    dst4[load_c4] = zero4;
                }
            }
        }
        mla_cp_async_commit();
    };

    // Kick off async prefetch of tile 0 BEFORE loading Q so KV latency overlaps Q load!
    if (tile_begin < tile_end) {
        prefetch_tile(tile_begin, 0);
    }

    int h_lo = h_base + gid;
    int h_hi = h_base + gid + 8;

    // Load Q[16, 128] permanently into registers (32 u32 regs/thread) + fused RoPE on dims 448..511
    const uint32_t* q_lo_row = reinterpret_cast<const uint32_t*>(
        q_bf16 + (static_cast<size_t>(m_idx) * n_heads + h_lo) * 512 + d_warp_base);
    const uint32_t* q_hi_row = reinterpret_cast<const uint32_t*>(
        q_bf16 + (static_cast<size_t>(m_idx) * n_heads + h_hi) * 512 + d_warp_base);

    const float* cs_ptr = nullptr;
    if constexpr (FUSED_ROPE) {
        if (warp == 3) {
            int pos = pos_ids[m_idx];
            cs_ptr = cos_sin + static_cast<size_t>(pos) * rope_dim;
        }
    }

    uint32_t qa0[8], qa1[8], qa2[8], qa3[8];
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        uint32_t a0 = __ldg(q_lo_row + ks * 8 + tid4);
        uint32_t a2 = __ldg(q_lo_row + ks * 8 + 4 + tid4);
        uint32_t a1 = __ldg(q_hi_row + ks * 8 + tid4);
        uint32_t a3 = __ldg(q_hi_row + ks * 8 + 4 + tid4);
        if constexpr (FUSED_ROPE) {
            if (warp == 3 && ks >= 4) {
                int p0 = (ks - 4) * 8 + tid4;
                int p1 = p0 + 4;
                float c0 = __ldg(cs_ptr + p0 * 2);
                float s0 = __ldg(cs_ptr + p0 * 2 + 1);
                float c1 = __ldg(cs_ptr + p1 * 2);
                float s1 = __ldg(cs_ptr + p1 * 2 + 1);
                a0 = mla_apply_rope_u32(a0, c0, s0);
                a1 = mla_apply_rope_u32(a1, c0, s0);
                a2 = mla_apply_rope_u32(a2, c1, s1);
                a3 = mla_apply_rope_u32(a3, c1, s1);
            }
        }
        qa0[ks] = a0;
        qa1[ks] = a1;
        qa2[ks] = a2;
        qa3[ks] = a3;
    }

    float acc_o[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        acc_o[dt][0] = 0.0f;
        acc_o[dt][1] = 0.0f;
        acc_o[dt][2] = 0.0f;
        acc_o[dt][3] = 0.0f;
    }

    const int sh = tid >> 3;         // 0..15
    const int sj = (tid & 7) * 2;    // 0,2,..,14
    const int r0 = tid4 * 2;
    const int r1 = r0 + 1;
    const int r2 = 8 + r0;
    const int r3 = 8 + r1;

    int cur_buf = 0;
    for (int tile = tile_begin; tile < tile_end; ++tile) {
        int nxt_buf = cur_buf ^ 1;
        bool has_next = (tile + 1 < tile_end);
        if (has_next) {
            // Ensure previous iteration finished reading s_kv[nxt_buf] before overwriting it.
            if (tile > tile_begin) __syncthreads();
            prefetch_tile(tile + 1, nxt_buf);
            mla_cp_async_wait<1>();
        } else {
            mla_cp_async_wait<0>();
        }
        __syncthreads();

        if (s_any_valid[cur_buf] != 0) {
            const uint32_t (*kv_cur)[260] = s_kv[cur_buf];

            // 2. Q @ K^T on SM103 Tensor Cores (16x128 x 128x16 per warp) via hardware ldmatrix.x4!
            float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
            float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
            int d_u32_base = d_warp_base >> 1;
            int mat = lane >> 3;
            int qk_lrow = (lane & 7) + ((mat >> 1) << 3);
            int qk_lcol = (mat & 1) << 2;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t kb0_0, kb1_0, kb0_1, kb1_1;
                mla_ldmatrix_x4(
                    kb0_0, kb1_0, kb0_1, kb1_1,
                    &kv_cur[qk_lrow][d_u32_base + ks * 8 + qk_lcol]);
                mla_mma_m16n8k16_bf16_f32(
                    s0_0, s0_1, s0_2, s0_3,
                    qa0[ks], qa1[ks], qa2[ks], qa3[ks],
                    kb0_0, kb1_0,
                    s0_0, s0_1, s0_2, s0_3);
                mla_mma_m16n8k16_bf16_f32(
                    s1_0, s1_1, s1_2, s1_3,
                    qa0[ks], qa1[ks], qa2[ks], qa3[ks],
                    kb0_1, kb1_1,
                    s1_0, s1_1, s1_2, s1_3);
            }
            s_scores[warp][gid][tid4 * 2] = s0_0;
            s_scores[warp][gid][tid4 * 2 + 1] = s0_1;
            s_scores[warp][gid + 8][tid4 * 2] = s0_2;
            s_scores[warp][gid + 8][tid4 * 2 + 1] = s0_3;
            s_scores[warp][gid][8 + tid4 * 2] = s1_0;
            s_scores[warp][gid][8 + tid4 * 2 + 1] = s1_1;
            s_scores[warp][gid + 8][8 + tid4 * 2] = s1_2;
            s_scores[warp][gid + 8][8 + tid4 * 2 + 1] = s1_3;
            __syncthreads();

            // 3. Parallel online softmax across all 16 heads (8 threads per head)
            int32_t idx0 = s_kv_idx[cur_buf][sj];
            int32_t idx1 = s_kv_idx[cur_buf][sj + 1];
            float sc0 = (idx0 >= 0)
                ? ((s_scores[0][sh][sj] + s_scores[1][sh][sj] + s_scores[2][sh][sj] + s_scores[3][sh][sj]) * softmax_scale)
                : -1e30f;
            float sc1 = (idx1 >= 0)
                ? ((s_scores[0][sh][sj + 1] + s_scores[1][sh][sj + 1] + s_scores[2][sh][sj + 1] + s_scores[3][sh][sj + 1]) * softmax_scale)
                : -1e30f;
            float tmax = fmaxf(sc0, sc1);
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 4));

            float old_m = s_max[sh];
            float new_m = fmaxf(old_m, tmax);
            float sp_prev = (old_m > -1e29f) ? expf(old_m - new_m) : 0.0f;
            float p0 = (idx0 >= 0) ? expf(sc0 - new_m) : 0.0f;
            float p1 = (idx1 >= 0) ? expf(sc1 - new_m) : 0.0f;
            float tsum = p0 + p1;
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 1);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 2);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 4);

            __nv_bfloat162 p2 = __floats2bfloat162_rn(p0, p1);
            s_p[sh][tid & 7] = *reinterpret_cast<const uint32_t*>(&p2);
            if ((tid & 7) == 0) {
                s_scale_prev[sh] = sp_prev;
                s_max[sh] = new_m;
                s_sum[sh] = s_sum[sh] * sp_prev + tsum;
            }
            __syncthreads();

            // 4. Rescale O + P @ V on SM103 Tensor Cores (16x16 x 16x128 per warp)
            float sc_lo = s_scale_prev[gid];
            float sc_hi = s_scale_prev[gid + 8];
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                acc_o[dt][0] *= sc_lo;
                acc_o[dt][1] *= sc_lo;
                acc_o[dt][2] *= sc_hi;
                acc_o[dt][3] *= sc_hi;
            }
            uint32_t pa0 = s_p[gid][tid4];
            uint32_t pa1 = s_p[gid + 8][tid4];
            uint32_t pa2 = s_p[gid][4 + tid4];
            uint32_t pa3 = s_p[gid + 8][4 + tid4];

            int pv_lrow = (lane & 7) + ((mat & 1) << 3);
            int pv_lcol = (mat >> 1) << 2;
#pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                int dt0 = dp * 2;
                int dt1 = dt0 + 1;
                uint32_t vb0_0, vb1_0, vb0_1, vb1_1;
                mla_ldmatrix_x4_trans(
                    vb0_0, vb1_0, vb0_1, vb1_1,
                    &kv_cur[pv_lrow][d_u32_base + dp * 8 + pv_lcol]);
                mla_mma_m16n8k16_bf16_f32(
                    acc_o[dt0][0], acc_o[dt0][1], acc_o[dt0][2], acc_o[dt0][3],
                    pa0, pa1, pa2, pa3,
                    vb0_0, vb1_0,
                    acc_o[dt0][0], acc_o[dt0][1], acc_o[dt0][2], acc_o[dt0][3]);
                mla_mma_m16n8k16_bf16_f32(
                    acc_o[dt1][0], acc_o[dt1][1], acc_o[dt1][2], acc_o[dt1][3],
                    pa0, pa1, pa2, pa3,
                    vb0_1, vb1_1,
                    acc_o[dt1][0], acc_o[dt1][1], acc_o[dt1][2], acc_o[dt1][3]);
            }
        }
        cur_buf = nxt_buf;
    }

    // 5. Store partial O and (max, sum) for Stage 2 merge
    size_t sp_slot = static_cast<size_t>(m_idx) * num_splits + sp;
    float* dst_lo = split_o + (sp_slot * n_heads + h_lo) * 512 + d_warp_base;
    float* dst_hi = split_o + (sp_slot * n_heads + h_hi) * 512 + d_warp_base;
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        int off = dt * 8 + tid4 * 2;
        *reinterpret_cast<float2*>(dst_lo + off) = make_float2(acc_o[dt][0], acc_o[dt][1]);
        *reinterpret_cast<float2*>(dst_hi + off) = make_float2(acc_o[dt][2], acc_o[dt][3]);
    }
    if (tid < 16) {
        split_ml[sp_slot * n_heads + h_base + tid] = make_float2(s_max[tid], s_sum[tid]);
    }
}

// Stage 2 Split-KV Merge: 2 CTAs per head (dim3(m, n_heads, 2) = 128 CTAs at B=1!), 2 warps/CTA = 64t!
// Each CTA handles 256 dims (blockIdx.z * 256), with 4x-unrolled parallel float4 split loads!
// ZERO local memory spills, ZERO SMEM, ZERO __syncthreads()!
template <bool FUSED_ROPE, bool WRITE_MXFP8>
__global__ void __launch_bounds__(64, 16) sparse_mla_tc_splitkv_merge_kernel(
    const float* __restrict__ split_o,
    const float2* __restrict__ split_ml,
    const float* __restrict__ attn_sink,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    uint16_t* __restrict__ o_bf16,
    uint8_t* __restrict__ o_fp8_grouped,
    uint8_t* __restrict__ o_sf_grouped,
    int m,
    int m_off,
    int n_heads,
    int rope_dim,
    int o_groups,
    int num_splits) {
    int m_idx = blockIdx.x;
    int global_m = m_off + m_idx;
    int h_idx = blockIdx.y;
    int half_z = blockIdx.z;                  // 0 -> dims 0..255, 1 -> dims 256..511
    int warp_global = half_z * 2 + (threadIdx.x >> 5); // 0..3 -> 128 dims per warp
    int lane = threadIdx.x & 31;              // 4 dims per lane = 1 float4!

    size_t base_slot = static_cast<size_t>(m_idx) * num_splits;
    float2 ml = (lane < num_splits)
        ? __ldg(split_ml + (base_slot + lane) * n_heads + h_idx)
        : make_float2(-1e30f, 0.0f);
    float m_v = (ml.y > 0.0f) ? ml.x : -1e30f;
    float g_max = m_v;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        g_max = fmaxf(g_max, __shfl_xor_sync(0xFFFFFFFFu, g_max, off));
    }

    float my_sc = (lane < num_splits && ml.y > 0.0f) ? expf(ml.x - g_max) : 0.0f;
    float sum_l = (lane < num_splits) ? (ml.y * my_sc) : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_l += __shfl_xor_sync(0xFFFFFFFFu, sum_l, off);
    }
    float g_sum = sum_l + expf(__ldg(attn_sink + h_idx) - g_max);
    float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;

    uint32_t active_mask = __ballot_sync(0xFFFFFFFFu, my_sc > 0.0f);
    int d_off = warp_global * 128 + lane * 4;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;

    const size_t sp_stride = static_cast<size_t>(n_heads) * 512;
    const float* base_src = split_o + (base_slot * n_heads + h_idx) * 512 + d_off;

    if (__popc(active_mask) == num_splits && (num_splits & 3) == 0) {
        // Fast decode path: 4x-unrolled parallel float4 loads hide L2/HBM latency!
        for (int sp = 0; sp < num_splits; sp += 4) {
            float sc0 = __shfl_sync(0xFFFFFFFFu, my_sc, sp);
            float sc1 = __shfl_sync(0xFFFFFFFFu, my_sc, sp + 1);
            float sc2 = __shfl_sync(0xFFFFFFFFu, my_sc, sp + 2);
            float sc3 = __shfl_sync(0xFFFFFFFFu, my_sc, sp + 3);
            float4 a0 = __ldg(reinterpret_cast<const float4*>(base_src + sp * sp_stride));
            float4 a1 = __ldg(reinterpret_cast<const float4*>(base_src + (sp + 1) * sp_stride));
            float4 a2 = __ldg(reinterpret_cast<const float4*>(base_src + (sp + 2) * sp_stride));
            float4 a3 = __ldg(reinterpret_cast<const float4*>(base_src + (sp + 3) * sp_stride));
            v0 = fmaf(sc3, a3.x, fmaf(sc2, a2.x, fmaf(sc1, a1.x, fmaf(sc0, a0.x, v0))));
            v1 = fmaf(sc3, a3.y, fmaf(sc2, a2.y, fmaf(sc1, a1.y, fmaf(sc0, a0.y, v1))));
            v2 = fmaf(sc3, a3.z, fmaf(sc2, a2.z, fmaf(sc1, a1.z, fmaf(sc0, a0.z, v2))));
            v3 = fmaf(sc3, a3.w, fmaf(sc2, a2.w, fmaf(sc1, a1.w, fmaf(sc0, a0.w, v3))));
        }
    } else if (__popc(active_mask) == num_splits && num_splits == 7) {
        // B=5 DSpark draft fast path: all 7 float4 loads in flight simultaneously (100% bit-exact fmaf order!)
        float sc0 = __shfl_sync(0xFFFFFFFFu, my_sc, 0);
        float sc1 = __shfl_sync(0xFFFFFFFFu, my_sc, 1);
        float sc2 = __shfl_sync(0xFFFFFFFFu, my_sc, 2);
        float sc3 = __shfl_sync(0xFFFFFFFFu, my_sc, 3);
        float sc4 = __shfl_sync(0xFFFFFFFFu, my_sc, 4);
        float sc5 = __shfl_sync(0xFFFFFFFFu, my_sc, 5);
        float sc6 = __shfl_sync(0xFFFFFFFFu, my_sc, 6);
        float4 a0 = __ldg(reinterpret_cast<const float4*>(base_src + 0 * sp_stride));
        float4 a1 = __ldg(reinterpret_cast<const float4*>(base_src + 1 * sp_stride));
        float4 a2 = __ldg(reinterpret_cast<const float4*>(base_src + 2 * sp_stride));
        float4 a3 = __ldg(reinterpret_cast<const float4*>(base_src + 3 * sp_stride));
        float4 a4 = __ldg(reinterpret_cast<const float4*>(base_src + 4 * sp_stride));
        float4 a5 = __ldg(reinterpret_cast<const float4*>(base_src + 5 * sp_stride));
        float4 a6 = __ldg(reinterpret_cast<const float4*>(base_src + 6 * sp_stride));
        v0 = fmaf(sc6, a6.x, fmaf(sc5, a5.x, fmaf(sc4, a4.x, fmaf(sc3, a3.x, fmaf(sc2, a2.x, fmaf(sc1, a1.x, fmaf(sc0, a0.x, v0)))))));
        v1 = fmaf(sc6, a6.y, fmaf(sc5, a5.y, fmaf(sc4, a4.y, fmaf(sc3, a3.y, fmaf(sc2, a2.y, fmaf(sc1, a1.y, fmaf(sc0, a0.y, v1)))))));
        v2 = fmaf(sc6, a6.z, fmaf(sc5, a5.z, fmaf(sc4, a4.z, fmaf(sc3, a3.z, fmaf(sc2, a2.z, fmaf(sc1, a1.z, fmaf(sc0, a0.z, v2)))))));
        v3 = fmaf(sc6, a6.w, fmaf(sc5, a5.w, fmaf(sc4, a4.w, fmaf(sc3, a3.w, fmaf(sc2, a2.w, fmaf(sc1, a1.w, fmaf(sc0, a0.w, v3)))))));
    } else if (__popc(active_mask) == num_splits && num_splits == 6) {
        // B=6 DSpark verify fast path: all 6 float4 loads in flight simultaneously (100% bit-exact fmaf order!)
        float sc0 = __shfl_sync(0xFFFFFFFFu, my_sc, 0);
        float sc1 = __shfl_sync(0xFFFFFFFFu, my_sc, 1);
        float sc2 = __shfl_sync(0xFFFFFFFFu, my_sc, 2);
        float sc3 = __shfl_sync(0xFFFFFFFFu, my_sc, 3);
        float sc4 = __shfl_sync(0xFFFFFFFFu, my_sc, 4);
        float sc5 = __shfl_sync(0xFFFFFFFFu, my_sc, 5);
        float4 a0 = __ldg(reinterpret_cast<const float4*>(base_src + 0 * sp_stride));
        float4 a1 = __ldg(reinterpret_cast<const float4*>(base_src + 1 * sp_stride));
        float4 a2 = __ldg(reinterpret_cast<const float4*>(base_src + 2 * sp_stride));
        float4 a3 = __ldg(reinterpret_cast<const float4*>(base_src + 3 * sp_stride));
        float4 a4 = __ldg(reinterpret_cast<const float4*>(base_src + 4 * sp_stride));
        float4 a5 = __ldg(reinterpret_cast<const float4*>(base_src + 5 * sp_stride));
        v0 = fmaf(sc5, a5.x, fmaf(sc4, a4.x, fmaf(sc3, a3.x, fmaf(sc2, a2.x, fmaf(sc1, a1.x, fmaf(sc0, a0.x, v0))))));
        v1 = fmaf(sc5, a5.y, fmaf(sc4, a4.y, fmaf(sc3, a3.y, fmaf(sc2, a2.y, fmaf(sc1, a1.y, fmaf(sc0, a0.y, v1))))));
        v2 = fmaf(sc5, a5.z, fmaf(sc4, a4.z, fmaf(sc3, a3.z, fmaf(sc2, a2.z, fmaf(sc1, a1.z, fmaf(sc0, a0.z, v2))))));
        v3 = fmaf(sc5, a5.w, fmaf(sc4, a4.w, fmaf(sc3, a3.w, fmaf(sc2, a2.w, fmaf(sc1, a1.w, fmaf(sc0, a0.w, v3))))));
    } else if (__popc(active_mask) == num_splits && num_splits == 2) {
        // B=16 fast path: both float4 loads in flight simultaneously (100% bit-exact!)
        float sc0 = __shfl_sync(0xFFFFFFFFu, my_sc, 0);
        float sc1 = __shfl_sync(0xFFFFFFFFu, my_sc, 1);
        float4 a0 = __ldg(reinterpret_cast<const float4*>(base_src + 0 * sp_stride));
        float4 a1 = __ldg(reinterpret_cast<const float4*>(base_src + 1 * sp_stride));
        v0 = fmaf(sc1, a1.x, fmaf(sc0, a0.x, v0));
        v1 = fmaf(sc1, a1.y, fmaf(sc0, a0.y, v1));
        v2 = fmaf(sc1, a1.z, fmaf(sc0, a0.z, v2));
        v3 = fmaf(sc1, a1.w, fmaf(sc0, a0.w, v3));
    } else {
        while (active_mask) {
            int sp = __ffs(active_mask) - 1;
            active_mask &= (active_mask - 1u);
            float sc = __shfl_sync(0xFFFFFFFFu, my_sc, sp);
            float4 a = __ldg(reinterpret_cast<const float4*>(base_src + sp * sp_stride));
            v0 = fmaf(sc, a.x, v0);
            v1 = fmaf(sc, a.y, v1);
            v2 = fmaf(sc, a.z, v2);
            v3 = fmaf(sc, a.w, v3);
        }
    }

    v0 *= inv_sum;
    v1 *= inv_sum;
    v2 *= inv_sum;
    v3 *= inv_sum;

    if constexpr (FUSED_ROPE) {
        if (warp_global == 3 && lane >= 16) {
            int pos = pos_ids[m_idx];
            const float* cs = cos_sin + static_cast<size_t>(pos) * rope_dim + (lane - 16) * 4;
            float4 cs4 = __ldg(reinterpret_cast<const float4*>(cs));
            float r0 = v0 * cs4.x + v1 * cs4.y;
            float r1 = -v0 * cs4.y + v1 * cs4.x;
            float r2 = v2 * cs4.z + v3 * cs4.w;
            float r3 = -v2 * cs4.w + v3 * cs4.z;
            v0 = r0;
            v1 = r1;
            v2 = r2;
            v3 = r3;
        }
    }

    if constexpr (WRITE_MXFP8) {
        // 8 consecutive lanes x 4 elems = 1 exact 32-element MXFP8 block!
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, 1e-4f);
        float scaled = amax * (1.0f / 448.0f);
        uint32_t bits = __float_as_uint(scaled);
        int exp_u = static_cast<int>((bits >> 23) & 0xFFu) - 127;
        if ((bits & 0x7FFFFFu) != 0) exp_u += 1;
        uint8_t ue8m0 = static_cast<uint8_t>(max(1, min(254, exp_u + 127)));
        float inv_s = __uint_as_float(static_cast<uint32_t>(254 - ue8m0) << 23);

        uint8_t qbytes[4];
        qbytes[0] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(fminf(fmaxf(v0 * inv_s, -448.0f), 448.0f), __NV_SATFINITE, __NV_E4M3));
        qbytes[1] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(fminf(fmaxf(v1 * inv_s, -448.0f), 448.0f), __NV_SATFINITE, __NV_E4M3));
        qbytes[2] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(fminf(fmaxf(v2 * inv_s, -448.0f), 448.0f), __NV_SATFINITE, __NV_E4M3));
        qbytes[3] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(fminf(fmaxf(v3 * inv_s, -448.0f), 448.0f), __NV_SATFINITE, __NV_E4M3));

        int heads_per_g = n_heads / o_groups;
        int g = h_idx / heads_per_g;
        int h_in_g = h_idx - g * heads_per_g;
        int group_in_dim = heads_per_g * 512;
        int k_blks = group_in_dim >> 5;
        int pad_k = ((k_blks + 3) / 4) * 4;
        int pad_m = ((m + 127) / 128) * 128;
        size_t per_g_a_bytes = static_cast<size_t>(m) * group_in_dim;
        size_t per_g_sa_bytes = static_cast<size_t>(pad_m) * pad_k;
        uint8_t* dst_fp8 = o_fp8_grouped + g * per_g_a_bytes + static_cast<size_t>(global_m) * group_in_dim;
        uint8_t* dst_sf = o_sf_grouped + g * per_g_sa_bytes;

        int col = h_in_g * 512 + d_off;
        *reinterpret_cast<uint32_t*>(dst_fp8 + col) = *reinterpret_cast<const uint32_t*>(qbytes);
        if ((lane & 7) == 0) {
            int blk = col >> 5;
            dst_sf[mla_swizzle_sf_idx(global_m, blk, pad_k)] = ue8m0;
        }
    } else {
        uint2 ov;
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
        o2[0] = __floats2bfloat162_rn(v0, v1);
        o2[1] = __floats2bfloat162_rn(v2, v3);
        uint16_t* dst = o_bf16 + (static_cast<size_t>(global_m) * n_heads + h_idx) * 512 + d_off;
        *reinterpret_cast<uint2*>(dst) = ov;
    }
}

static inline int choose_mla_splits(int m, int n_heads, int topk) {
    int n_tiles = (topk + 15) >> 4;
    int n_hgrp = n_heads >> 4;
    int max_sp = min(32, MLA_MAX_TOTAL_SPLITS / max(1, m));
    int want_sp = (128 + m * n_hgrp - 1) / (m * n_hgrp);
    if (m == 1 && n_tiles == 40) want_sp = 20; // exact 2 tiles/CTA, 80 CTAs, zero wave tail
    if (m == 2 && n_tiles == 40) want_sp = 10; // exact 4 tiles/CTA, 80 CTAs
    int sp = min(n_tiles, min(max_sp, want_sp));
    return max(1, sp);
}

extern "C" {

int ds_sparse_mla_attn_bf16(
    const uint16_t* q_bf16,
    const uint16_t* kv_bf16,
    const float* attn_sink,
    const int32_t* topk_idxs,
    uint16_t* o_bf16,
    int m,
    int n_heads,
    int head_dim,
    int topk,
    float softmax_scale,
    ds_stream_t stream) {
    if (m <= 0 || n_heads <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    if (head_dim == 512 && (n_heads & 15) == 0 && n_heads <= 64 && topk >= 32 && m <= MLA_MAX_TOTAL_SPLITS) {
        ensure_mla_split_ws();
        int sp = choose_mla_splits(m, n_heads, topk);
        dim3 g1(sp, n_heads >> 4, m);
        sparse_mla_tc_splitkv_stage1_kernel<false, false><<<g1, 128, 0, st>>>(
            q_bf16, kv_bf16, nullptr, nullptr, topk_idxs, nullptr, nullptr,
            g_mla_split_o, g_mla_split_ml, n_heads, 0, 0, 0, topk, sp, softmax_scale);
        dim3 g2(m, n_heads, 2);
        sparse_mla_tc_splitkv_merge_kernel<false, false><<<g2, 64, 0, st>>>(
            g_mla_split_o, g_mla_split_ml, attn_sink, nullptr, nullptr, o_bf16,
            nullptr, nullptr, m, 0, n_heads, 0, 1, sp);
        return static_cast<int>(cudaGetLastError());
    }
    dim3 grid(m, n_heads);
    sparse_mla_attn_bf16_warp_split_kernel<false, false, false><<<grid, MLA_WARPS * 32, 0, st>>>(
        q_bf16, kv_bf16, nullptr, nullptr, attn_sink, topk_idxs, nullptr, nullptr, o_bf16,
        nullptr, nullptr, m, n_heads, head_dim, 0, 1, 0, 0, topk, softmax_scale);
    return static_cast<int>(cudaGetLastError());
}

int ds_sparse_mla_attn_rope_bf16(
    const uint16_t* q_bf16,
    const uint16_t* kv_bf16,
    const float* attn_sink,
    const int32_t* topk_idxs,
    const float* cos_sin,
    const int32_t* pos_ids,
    uint16_t* o_bf16,
    int m,
    int n_heads,
    int head_dim,
    int rope_dim,
    int topk,
    float softmax_scale,
    ds_stream_t stream) {
    if (m <= 0 || n_heads <= 0) return 0;
    dim3 grid(m, n_heads);
    sparse_mla_attn_bf16_warp_split_kernel<true, false, false><<<grid, MLA_WARPS * 32, 0, static_cast<cudaStream_t>(stream)>>>(
        q_bf16, kv_bf16, nullptr, nullptr, attn_sink, topk_idxs, cos_sin, pos_ids, o_bf16,
        nullptr, nullptr, m, n_heads, head_dim, rope_dim, 1, 0, 0, topk, softmax_scale);
    return static_cast<int>(cudaGetLastError());
}

int ds_sparse_mla_attn_rope_mxfp8(
    const uint16_t* q_bf16,
    const uint16_t* kv_bf16,
    const float* attn_sink,
    const int32_t* topk_idxs,
    const float* cos_sin,
    const int32_t* pos_ids,
    int m,
    int n_heads,
    int head_dim,
    int rope_dim,
    int o_groups,
    int topk,
    float softmax_scale,
    ds_stream_t stream) {
    if (m <= 0 || n_heads <= 0) return 0;
    uint8_t *dst_fp8 = nullptr, *dst_sf = nullptr;
    ds_cublaslt_get_main_act_ptrs(&dst_fp8, &dst_sf);
    if (topk <= 16 && head_dim == 512 && m > 8) {
        dim3 grid(m, (n_heads + 3) / 4);
        sparse_mla_attn_bf16_1warp_kernel<true, true, false><<<grid, 4 * 32, 0, static_cast<cudaStream_t>(stream)>>>(
            q_bf16, kv_bf16, nullptr, nullptr, attn_sink, topk_idxs, cos_sin, pos_ids, nullptr,
            dst_fp8, dst_sf, m, n_heads, head_dim, rope_dim, o_groups, 0, 0, topk, softmax_scale);
    } else if (topk <= 16 && head_dim == 512) {
        dim3 grid(m, n_heads);
        sparse_mla_attn_bf16_warp_split_kernel<true, true, false, 4><<<grid, 4 * 32, 0, static_cast<cudaStream_t>(stream)>>>(
            q_bf16, kv_bf16, nullptr, nullptr, attn_sink, topk_idxs, cos_sin, pos_ids, nullptr,
            dst_fp8, dst_sf, m, n_heads, head_dim, rope_dim, o_groups, 0, 0, topk, softmax_scale);
    } else {
        dim3 grid(m, n_heads);
        sparse_mla_attn_bf16_warp_split_kernel<true, true, false, MLA_WARPS><<<grid, MLA_WARPS * 32, 0, static_cast<cudaStream_t>(stream)>>>(
            q_bf16, kv_bf16, nullptr, nullptr, attn_sink, topk_idxs, cos_sin, pos_ids, nullptr,
            dst_fp8, dst_sf, m, n_heads, head_dim, rope_dim, o_groups, 0, 0, topk, softmax_scale);
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_sparse_mla_attn_rope_dual_bf16(
    const uint16_t* q_bf16,
    const uint16_t* win_kv_base,
    const uint16_t* comp_kv_base,
    const int32_t* seq_slots,
    const float* attn_sink,
    const int32_t* topk_idxs,
    const float* cos_sin,
    const int32_t* pos_ids,
    uint16_t* o_bf16,
    int m,
    int n_heads,
    int head_dim,
    int rope_dim,
    int window_size,
    int max_comp_len,
    int topk,
    float softmax_scale,
    ds_stream_t stream) {
    if (m <= 0 || n_heads <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    if (head_dim == 512 && rope_dim == 64 && (n_heads & 15) == 0 && n_heads <= 64 && topk >= 32) {
        ensure_mla_split_ws();
        for (int m0 = 0; m0 < m; m0 += MLA_MAX_TOTAL_SPLITS) {
            int sub_m = min(MLA_MAX_TOTAL_SPLITS, m - m0);
            int sp = choose_mla_splits(sub_m, n_heads, topk);
            dim3 g1(sp, n_heads >> 4, sub_m);
            sparse_mla_tc_splitkv_stage1_kernel<true, true><<<g1, 128, 0, st>>>(
                q_bf16 + static_cast<size_t>(m0) * n_heads * 512,
                win_kv_base, comp_kv_base, seq_slots + m0,
                topk_idxs + static_cast<size_t>(m0) * topk,
                cos_sin, pos_ids + m0,
                g_mla_split_o, g_mla_split_ml, n_heads, rope_dim, window_size, max_comp_len, topk, sp, softmax_scale);
            dim3 g2(sub_m, n_heads, 2);
            sparse_mla_tc_splitkv_merge_kernel<true, false><<<g2, 64, 0, st>>>(
                g_mla_split_o, g_mla_split_ml, attn_sink, cos_sin, pos_ids + m0, o_bf16,
                nullptr, nullptr, m, m0, n_heads, rope_dim, 1, sp);
        }
        return static_cast<int>(cudaGetLastError());
    }
    dim3 grid(m, n_heads);
    sparse_mla_attn_bf16_warp_split_kernel<true, false, true, MLA_WARPS><<<grid, MLA_WARPS * 32, 0, st>>>(
        q_bf16, win_kv_base, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids, o_bf16,
        nullptr, nullptr, m, n_heads, head_dim, rope_dim, 1, window_size, max_comp_len, topk, softmax_scale);
    return static_cast<int>(cudaGetLastError());
}

int ds_sparse_mla_attn_rope_dual_mxfp8(
    const uint16_t* q_bf16,
    const uint16_t* win_kv_base,
    const uint16_t* comp_kv_base,
    const int32_t* seq_slots,
    const float* attn_sink,
    const int32_t* topk_idxs,
    const float* cos_sin,
    const int32_t* pos_ids,
    int m,
    int n_heads,
    int head_dim,
    int rope_dim,
    int o_groups,
    int window_size,
    int max_comp_len,
    int topk,
    float softmax_scale,
    ds_stream_t stream) {
    if (m <= 0 || n_heads <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    uint8_t *dst_fp8 = nullptr, *dst_sf = nullptr;
    ds_cublaslt_get_main_act_ptrs(&dst_fp8, &dst_sf);
    if (head_dim == 512 && rope_dim == 64 && (n_heads & 15) == 0 && n_heads <= 64 && topk >= 32) {
        ensure_mla_split_ws();
        for (int m0 = 0; m0 < m; m0 += MLA_MAX_TOTAL_SPLITS) {
            int sub_m = min(MLA_MAX_TOTAL_SPLITS, m - m0);
            int sp = choose_mla_splits(sub_m, n_heads, topk);
            dim3 g1(sp, n_heads >> 4, sub_m);
            sparse_mla_tc_splitkv_stage1_kernel<true, true><<<g1, 128, 0, st>>>(
                q_bf16 + static_cast<size_t>(m0) * n_heads * 512,
                win_kv_base, comp_kv_base, seq_slots + m0,
                topk_idxs + static_cast<size_t>(m0) * topk,
                cos_sin, pos_ids + m0,
                g_mla_split_o, g_mla_split_ml, n_heads, rope_dim, window_size, max_comp_len, topk, sp, softmax_scale);
            dim3 g2(sub_m, n_heads, 2);
            sparse_mla_tc_splitkv_merge_kernel<true, true><<<g2, 64, 0, st>>>(
                g_mla_split_o, g_mla_split_ml, attn_sink, cos_sin, pos_ids + m0, nullptr,
                dst_fp8, dst_sf, m, m0, n_heads, rope_dim, o_groups, sp);
        }
        return static_cast<int>(cudaGetLastError());
    }
    if (topk <= 16 && head_dim == 512 && m > 8) {
        dim3 grid(m, (n_heads + 3) / 4);
        sparse_mla_attn_bf16_1warp_kernel<true, true, true><<<grid, 4 * 32, 0, st>>>(
            q_bf16, win_kv_base, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids, nullptr,
            dst_fp8, dst_sf, m, n_heads, head_dim, rope_dim, o_groups, window_size, max_comp_len, topk, softmax_scale);
    } else if (topk <= 16 && head_dim == 512) {
        dim3 grid(m, n_heads);
        sparse_mla_attn_bf16_warp_split_kernel<true, true, true, 4><<<grid, 4 * 32, 0, st>>>(
            q_bf16, win_kv_base, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids, nullptr,
            dst_fp8, dst_sf, m, n_heads, head_dim, rope_dim, o_groups, window_size, max_comp_len, topk, softmax_scale);
    } else {
        dim3 grid(m, n_heads);
        sparse_mla_attn_bf16_warp_split_kernel<true, true, true, MLA_WARPS><<<grid, MLA_WARPS * 32, 0, st>>>(
            q_bf16, win_kv_base, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids, nullptr,
            dst_fp8, dst_sf, m, n_heads, head_dim, rope_dim, o_groups, window_size, max_comp_len, topk, softmax_scale);
    }
    return static_cast<int>(cudaGetLastError());
}

} // extern "C"
