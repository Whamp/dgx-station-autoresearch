#include "ds_common.cuh"
#include "ds_kernels.h"
#include <cuda_fp8.h>

extern "C" void ds_cublaslt_get_main_act_ptrs(uint8_t** out_fp8, uint8_t** out_sf);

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
    dim3 grid(m, n_heads);
    sparse_mla_attn_bf16_warp_split_kernel<false, false, false><<<grid, MLA_WARPS * 32, 0, static_cast<cudaStream_t>(stream)>>>(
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
    uint8_t *dst_fp8 = nullptr, *dst_sf = nullptr;
    ds_cublaslt_get_main_act_ptrs(&dst_fp8, &dst_sf);
    if (topk <= 16 && head_dim == 512 && m > 8) {
        dim3 grid(m, (n_heads + 3) / 4);
        sparse_mla_attn_bf16_1warp_kernel<true, true, true><<<grid, 4 * 32, 0, static_cast<cudaStream_t>(stream)>>>(
            q_bf16, win_kv_base, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids, nullptr,
            dst_fp8, dst_sf, m, n_heads, head_dim, rope_dim, o_groups, window_size, max_comp_len, topk, softmax_scale);
    } else if (topk <= 16 && head_dim == 512) {
        dim3 grid(m, n_heads);
        sparse_mla_attn_bf16_warp_split_kernel<true, true, true, 4><<<grid, 4 * 32, 0, static_cast<cudaStream_t>(stream)>>>(
            q_bf16, win_kv_base, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids, nullptr,
            dst_fp8, dst_sf, m, n_heads, head_dim, rope_dim, o_groups, window_size, max_comp_len, topk, softmax_scale);
    } else {
        dim3 grid(m, n_heads);
        sparse_mla_attn_bf16_warp_split_kernel<true, true, true, MLA_WARPS><<<grid, MLA_WARPS * 32, 0, static_cast<cudaStream_t>(stream)>>>(
            q_bf16, win_kv_base, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids, nullptr,
            dst_fp8, dst_sf, m, n_heads, head_dim, rope_dim, o_groups, window_size, max_comp_len, topk, softmax_scale);
    }
    return static_cast<int>(cudaGetLastError());
}

} // extern "C"
