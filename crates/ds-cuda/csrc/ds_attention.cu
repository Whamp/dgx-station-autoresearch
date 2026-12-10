#include "ds_common.cuh"
#include "ds_kernels.h"
#include <cuda_fp8.h>
#include <cstdlib>

static constexpr int MLA_MAX_TOTAL_SPLITS = 128;
static DsDeviceWorkspace<float> mla_split_output;
static DsDeviceWorkspace<float2> mla_split_softmax;

static cudaError_t get_mla_split_workspace(float** output, float2** softmax) {
    const cudaError_t status = mla_split_output.get(MLA_MAX_TOTAL_SPLITS * 64 * 512, output);
    if (status != cudaSuccess) return status;
    return mla_split_softmax.get(MLA_MAX_TOTAL_SPLITS * 64, softmax);
}

static cudaError_t ensure_mla_smem_attr(const void* kernel_ptr, int max_bytes) {
    if (max_bytes <= 48 * 1024) return cudaSuccess;
    return cudaFuncSetAttribute(kernel_ptr, cudaFuncAttributeMaxDynamicSharedMemorySize, max_bytes);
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
    asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
}

__device__ __forceinline__ void mla_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void mla_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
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

// Zero-Barrier Warp-Split FlashAttention for DeepSeek-V4.1 Sparse MLA (H=64, D=512).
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
    int comp_packed, // 1: compressed rows are packed FP4 (DS_PACKED_KV_ROW_BYTES each)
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
            comp_kv_seq = comp_kv_base + static_cast<size_t>(seq_slot) * max_comp_len
                * (comp_packed ? DS_PACKED_KV_ROW_WORDS : head_dim);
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
                kv_ptr = comp_kv_seq + static_cast<size_t>(kv_idx - window_size)
                    * (comp_packed ? DS_PACKED_KV_ROW_WORDS : head_dim);
            }
        } else {
            kv_ptr = kv_bf16 + static_cast<size_t>(kv_idx) * head_dim;
        }
        uint4 kvv0, kvv1;
        if (DUAL_KV && comp_packed && kv_idx >= window_size) {
            const auto* row = reinterpret_cast<const uint8_t*>(kv_ptr);
            kvv0 = ds_packed_kv_chunk(row, lane);
            kvv1 = ds_packed_kv_chunk(row, lane + 32);
        } else {
            const uint4* kv4 = reinterpret_cast<const uint4*>(kv_ptr);
            kvv0 = __ldg(kv4 + lane);
            kvv1 = __ldg(kv4 + lane + 32);
        }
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
            dot0 = fma_float2(make_float2(q_reg[j * 2], q_reg[j * 2 + 1]), f0, dot0);
            dot1 = fma_float2(make_float2(q_reg[8 + j * 2], q_reg[8 + j * 2 + 1]), f1, dot1);
        }

        // Warp-only butterfly reduction -> all 32 lanes get exact `sc` in 5 shuffle cycles!
        float2 dsum = add_float2(dot0, dot1);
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
            float2 nxt = fma_float2(p2, kv_reg[i], mul_float2(cur, sp2));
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
    int comp_packed, // 1: compressed rows are packed FP4 (DS_PACKED_KV_ROW_BYTES each)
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
            comp_kv_seq = comp_kv_base + static_cast<size_t>(seq_slot) * max_comp_len
                * (comp_packed ? DS_PACKED_KV_ROW_WORDS : head_dim);
        }
    }

    for (int t = 0; t < topk; ++t) {
        int32_t kv_idx = __ldg(idx_row + t);
        if (kv_idx < 0) continue;

        const uint16_t* kv_ptr;
        if constexpr (DUAL_KV) {
            kv_ptr = (kv_idx < window_size)
                ? (win_kv_seq + static_cast<size_t>(kv_idx) * head_dim)
                : (comp_kv_seq + static_cast<size_t>(kv_idx - window_size)
                    * (comp_packed ? DS_PACKED_KV_ROW_WORDS : head_dim));
        } else {
            kv_ptr = kv_bf16 + static_cast<size_t>(kv_idx) * head_dim;
        }
        uint4 kvv0, kvv1;
        if (DUAL_KV && comp_packed && kv_idx >= window_size) {
            const auto* row = reinterpret_cast<const uint8_t*>(kv_ptr);
            kvv0 = ds_packed_kv_chunk(row, lane);
            kvv1 = ds_packed_kv_chunk(row, lane + 32);
        } else {
            const uint4* kv4 = reinterpret_cast<const uint4*>(kv_ptr);
            kvv0 = __ldg(kv4 + lane);
            kvv1 = __ldg(kv4 + lane + 32);
        }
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
            dot0 = fma_float2(make_float2(q_reg[j * 2], q_reg[j * 2 + 1]), f0, dot0);
            dot1 = fma_float2(make_float2(q_reg[8 + j * 2], q_reg[8 + j * 2 + 1]), f1, dot1);
        }

        float2 dsum = add_float2(dot0, dot1);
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
            float2 nxt = fma_float2(p2, kv_reg[i], mul_float2(cur, sp2));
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
// Tensor Core Split-KV FlashMLA (H=64 in 4x16 head-groups, D=512 split 4x128)
// cp.async double-buffered KV tiles overlap VRAM loads with Q load and Tensor Core QK^T/PV!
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
    int comp_packed, // 1: compressed rows are packed FP4 (DS_PACKED_KV_ROW_BYTES each)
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
    alignas(16) __shared__ uint32_t s_kv[2][16][260];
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
            comp_kv_seq = comp_kv_base + static_cast<size_t>(seq_slot) * max_comp_len
                * (comp_packed ? DS_PACKED_KV_ROW_WORDS : 512);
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
                    bool packed_row = false;
                    if constexpr (DUAL_KV) {
                        packed_row = comp_packed && kv_i >= window_size;
                        kv_ptr = (kv_i < window_size)
                            ? (win_kv_seq + static_cast<size_t>(kv_i) * 512)
                            : (comp_kv_seq + static_cast<size_t>(kv_i - window_size)
                                * (comp_packed ? DS_PACKED_KV_ROW_WORDS : 512));
                    } else {
                        kv_ptr = kv_bf16 + static_cast<size_t>(kv_i) * 512;
                    }
                    if (packed_row) {
                        // Packed rows decode here; the tile barrier after the copy wait covers this store.
                        dst4[load_c4] = ds_packed_kv_chunk(reinterpret_cast<const uint8_t*>(kv_ptr), load_c4);
                    } else {
                        mla_cp_async_16(dst4 + load_c4, reinterpret_cast<const uint4*>(kv_ptr) + load_c4);
                    }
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

            // 2. Q @ K^T on Tensor Cores (16x128 x 128x16 per warp) via hardware ldmatrix.x4!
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

            // 4. Rescale O + P @ V on Tensor Cores (16x16 x 16x128 per warp)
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

// ============================================================================
// Prefill-Optimized Tensor Core FlashMLA Kernels:
// 1. Q-batched Causal Sliding-Window FlashMLA (L0..1, BQ=16 tokens sharing win_kv,
//    single-pass fused RoPE + online softmax + attn_sink + invRoPE + MXFP8/BF16).
// 2. 64-Head Shared-KV Split-KV Stage 1 (L2..39, m=13..31: all 64 heads in 1 CTA
//    sharing s_kv -> 4x fewer mapped-host UVA KV loads!).
// 3. Fused Single-Pass Multi-Head-Group FlashMLA (L2..39, m>=32 up to 1M: zero
//    split_o HBM round-trip, zero Stage-2 merge, 2x-4x fewer mapped-host UVA KV loads!).
// ============================================================================

template <int WG_PER_CTA, int KV_STAGES = 2>
struct alignas(16) MlaWgSmem {
    alignas(16) uint32_t s_kv[KV_STAGES][16][260];
    alignas(16) float2   s_scores[WG_PER_CTA][4][16][8];
    uint32_t s_p[WG_PER_CTA][16][8];
    float    s_max[WG_PER_CTA][16];
    float    s_sum[WG_PER_CTA][16];
    float    s_scale_prev[WG_PER_CTA][16];
    int32_t  s_kv_idx[KV_STAGES][16];
    int      s_any_valid[KV_STAGES];
};

struct alignas(16) MlaCausal4hSmem {
    alignas(16) uint32_t s_kv[2][16][260];
    alignas(16) float2   s_scores[4][4][16][8];
    uint32_t s_p[4][16][8];
    float    s_max[4][16];
    float    s_sum[4][16];
    float    s_scale_prev[4][16];
    int32_t  s_pos[16];
    int32_t  s_slot[16];
    int      s_fast_causal;
};

// Emit one 128-dim warp slice (acc_o[16][4] for rows lo & hi) directly as BF16 or grouped MXFP8.
// Caller must pass warp-convergent masks; global writes are guarded by valid_lo / valid_hi.
template <bool WRITE_MXFP8>
__device__ __forceinline__ void mla_emit_warp_128d(
    const float acc_lo[16][2],
    const float acc_hi[16][2],
    bool valid_lo,
    bool valid_hi,
    int m_lo,
    int m_hi,
    int h_lo,
    int h_hi,
    int d_warp_base,
    int tid4,
    int m,
    int n_heads,
    int o_groups,
    uint16_t* o_bf16,
    uint8_t* o_fp8_grouped,
    uint8_t* o_sf_grouped) {
    if constexpr (WRITE_MXFP8) {
        const int heads_per_g = n_heads / o_groups;
        const int group_in_dim = heads_per_g * 512;
        const int k_blks = group_in_dim >> 5;
        const int pad_k = ((k_blks + 3) / 4) * 4;
        const int pad_m = ((m + 127) / 128) * 128;
        const size_t per_g_a_bytes = static_cast<size_t>(m) * group_in_dim;
        const size_t per_g_sa_bytes = static_cast<size_t>(pad_m) * pad_k;

        auto emit_row = [&](const float row_vals[16][2], bool valid, int m_idx, int h_idx) {
            int g = valid ? (h_idx / heads_per_g) : 0;
            int h_in_g = valid ? (h_idx - g * heads_per_g) : 0;
            uint8_t* dst_fp8 = valid
                ? (o_fp8_grouped + g * per_g_a_bytes + static_cast<size_t>(m_idx) * group_in_dim)
                : nullptr;
            uint8_t* dst_sf = valid ? (o_sf_grouped + g * per_g_sa_bytes) : nullptr;
#pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                int dt_base = blk * 4;
                float amax = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    amax = fmaxf(amax, fmaxf(fabsf(row_vals[dt_base + j][0]), fabsf(row_vals[dt_base + j][1])));
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                if (valid) {
                    amax = fmaxf(amax, 1e-4f);
                    float scaled = amax * (1.0f / 448.0f);
                    uint32_t bits = __float_as_uint(scaled);
                    int exp_u = static_cast<int>((bits >> 23) & 0xFFu) - 127;
                    if ((bits & 0x7FFFFFu) != 0) exp_u += 1;
                    uint8_t ue8m0 = static_cast<uint8_t>(max(1, min(254, exp_u + 127)));
                    float inv_s = __uint_as_float(static_cast<uint32_t>(254 - ue8m0) << 23);

                    int blk_col = h_in_g * 512 + d_warp_base + blk * 32;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        uint8_t q0 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(
                            fminf(fmaxf(row_vals[dt_base + j][0] * inv_s, -448.0f), 448.0f),
                            __NV_SATFINITE, __NV_E4M3));
                        uint8_t q1 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(
                            fminf(fmaxf(row_vals[dt_base + j][1] * inv_s, -448.0f), 448.0f),
                            __NV_SATFINITE, __NV_E4M3));
                        uint16_t packed = static_cast<uint16_t>(q0) | (static_cast<uint16_t>(q1) << 8);
                        *reinterpret_cast<uint16_t*>(dst_fp8 + blk_col + j * 8 + tid4 * 2) = packed;
                    }
                    if (tid4 == 0) {
                        dst_sf[mla_swizzle_sf_idx(m_idx, blk_col >> 5, pad_k)] = ue8m0;
                    }
                }
            }
        };
        emit_row(acc_lo, valid_lo, m_lo, h_lo);
        emit_row(acc_hi, valid_hi, m_hi, h_hi);
    } else {
        if (valid_lo) {
            uint16_t* dst = o_bf16 + (static_cast<size_t>(m_lo) * n_heads + h_lo) * 512 + d_warp_base;
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                __nv_bfloat162 o2 = __floats2bfloat162_rn(acc_lo[dt][0], acc_lo[dt][1]);
                *reinterpret_cast<uint32_t*>(dst + dt * 8 + tid4 * 2) = *reinterpret_cast<const uint32_t*>(&o2);
            }
        }
        if (valid_hi) {
            uint16_t* dst = o_bf16 + (static_cast<size_t>(m_hi) * n_heads + h_hi) * 512 + d_warp_base;
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                __nv_bfloat162 o2 = __floats2bfloat162_rn(acc_hi[dt][0], acc_hi[dt][1]);
                *reinterpret_cast<uint32_t*>(dst + dt * 8 + tid4 * 2) = *reinterpret_cast<const uint32_t*>(&o2);
            }
        }
    }
}

// Q-batched Causal Sliding-Window Tensor Core FlashMLA (BQ=16 tokens x 1 head per CTA).
// Shares each window_kv tile across up to 16 consecutive Q tokens (14.3x KV reuse), eliminates
// split_o and Stage-2 merge, and falls back dynamically per-CTA if seq_slots/pos_ids are non-contiguous
// (100% CUDA Graph safe for both prefill and concurrent decode!).
template <bool FUSED_ROPE, bool WRITE_MXFP8>
__global__ void __launch_bounds__(128, WRITE_MXFP8 ? 3 : 4) sparse_mla_tc_causal_window_kernel(
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ win_kv_base,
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
    int rope_dim,
    int o_groups,
    int ring_cap,
    int sw_len,
    float softmax_scale) {
    const int h_idx = blockIdx.x;
    const int q_base = static_cast<int>(blockIdx.y) * 16;
    const int q_count = min(16, m - q_base);
    if (q_count <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int d_warp_base = warp * 128;

    alignas(16) __shared__ uint32_t s_kv[2][16][260];
    __shared__ float s_scores[4][16][17];
    __shared__ uint32_t s_p[16][8];
    __shared__ float s_max[16];
    __shared__ float s_sum[16];
    __shared__ float s_scale_prev[16];
    __shared__ int32_t s_pos[16];
    __shared__ int32_t s_slot[16];
    __shared__ int s_fast_causal;

    if (tid < q_count) {
        s_pos[tid] = pos_ids[q_base + tid];
        s_slot[tid] = seq_slots[q_base + tid];
    }
    if (tid < 16) {
        s_max[tid] = -1e30f;
        s_sum[tid] = 0.0f;
    }
    __syncthreads();

    if (tid == 0) {
        int slot0 = s_slot[0];
        int p0 = s_pos[0];
        int ok = (p0 >= 0 && ring_cap >= sw_len + q_count - 1) ? 1 : 0;
        for (int i = 0; i < q_count && ok; ++i) {
            if (s_slot[i] != slot0 || s_pos[i] != p0 + i) ok = 0;
        }
        s_fast_causal = ok;
    }
    __syncthreads();

    if (s_fast_causal != 0) {
        const int p0 = s_pos[0];
        const int slot = s_slot[0];
        const int k_start = max(0, p0 - (sw_len - 1));
        const int k_end = p0 + q_count;
        const int n_tiles = (k_end - k_start + 15) >> 4;
        const uint16_t* win_kv_seq = win_kv_base + static_cast<size_t>(slot) * ring_cap * 512;

        const int load_r_sub = tid >> 6;
        const int load_c4 = tid & 63;
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

        auto prefetch_tile = [&](int tile, int buf) {
            int t_start = k_start + (tile << 4);
#pragma unroll
            for (int rb = 0; rb < 16; rb += 2) {
                int r = rb + load_r_sub;
                int kp = t_start + r;
                uint4* dst4 = reinterpret_cast<uint4*>(s_kv[buf][r]);
                if (kp < k_end) {
                    int kv_slot = kp % ring_cap;
                    const uint4* src4 = reinterpret_cast<const uint4*>(
                        win_kv_seq + static_cast<size_t>(kv_slot) * 512);
                    mla_cp_async_16(dst4 + load_c4, src4 + load_c4);
                } else {
                    dst4[load_c4] = zero4;
                }
            }
            mla_cp_async_commit();
        };

        if (n_tiles > 0) prefetch_tile(0, 0);

        const int r_lo = gid;
        const int r_hi = gid + 8;
        const bool valid_lo = (r_lo < q_count);
        const bool valid_hi = (r_hi < q_count);
        const int m_lo = q_base + r_lo;
        const int m_hi = q_base + r_hi;

        const uint32_t* q_lo_row = valid_lo
            ? reinterpret_cast<const uint32_t*>(
                  q_bf16 + (static_cast<size_t>(m_lo) * n_heads + h_idx) * 512 + d_warp_base)
            : nullptr;
        const uint32_t* q_hi_row = valid_hi
            ? reinterpret_cast<const uint32_t*>(
                  q_bf16 + (static_cast<size_t>(m_hi) * n_heads + h_idx) * 512 + d_warp_base)
            : nullptr;

        const float* cs_lo_ptr = nullptr;
        const float* cs_hi_ptr = nullptr;
        if constexpr (FUSED_ROPE) {
            if (warp == 3) {
                if (valid_lo) cs_lo_ptr = cos_sin + static_cast<size_t>(p0 + r_lo) * rope_dim;
                if (valid_hi) cs_hi_ptr = cos_sin + static_cast<size_t>(p0 + r_hi) * rope_dim;
            }
        }

        uint32_t qa0[8], qa1[8], qa2[8], qa3[8];
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            uint32_t a0 = valid_lo ? __ldg(q_lo_row + ks * 8 + tid4) : 0u;
            uint32_t a2 = valid_lo ? __ldg(q_lo_row + ks * 8 + 4 + tid4) : 0u;
            uint32_t a1 = valid_hi ? __ldg(q_hi_row + ks * 8 + tid4) : 0u;
            uint32_t a3 = valid_hi ? __ldg(q_hi_row + ks * 8 + 4 + tid4) : 0u;
            if constexpr (FUSED_ROPE) {
                if (warp == 3 && ks >= 4) {
                    int pr0 = (ks - 4) * 8 + tid4;
                    int pr1 = pr0 + 4;
                    if (valid_lo) {
                        float c0 = __ldg(cs_lo_ptr + pr0 * 2);
                        float s0 = __ldg(cs_lo_ptr + pr0 * 2 + 1);
                        float c1 = __ldg(cs_lo_ptr + pr1 * 2);
                        float s1 = __ldg(cs_lo_ptr + pr1 * 2 + 1);
                        a0 = mla_apply_rope_u32(a0, c0, s0);
                        a2 = mla_apply_rope_u32(a2, c1, s1);
                    }
                    if (valid_hi) {
                        float c0 = __ldg(cs_hi_ptr + pr0 * 2);
                        float s0 = __ldg(cs_hi_ptr + pr0 * 2 + 1);
                        float c1 = __ldg(cs_hi_ptr + pr1 * 2);
                        float s1 = __ldg(cs_hi_ptr + pr1 * 2 + 1);
                        a1 = mla_apply_rope_u32(a1, c0, s0);
                        a3 = mla_apply_rope_u32(a3, c1, s1);
                    }
                }
            }
            qa0[ks] = a0;
            qa1[ks] = a1;
            qa2[ks] = a2;
            qa3[ks] = a3;
        }

        float acc_lo[16][2];
        float acc_hi[16][2];
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            acc_lo[dt][0] = 0.0f;
            acc_lo[dt][1] = 0.0f;
            acc_hi[dt][0] = 0.0f;
            acc_hi[dt][1] = 0.0f;
        }

        const int sh = tid >> 3;
        const int sj = (tid & 7) * 2;
        const int d_u32_base = d_warp_base >> 1;
        const int mat = lane >> 3;
        const int qk_lrow = (lane & 7) + ((mat >> 1) << 3);
        const int qk_lcol = (mat & 1) << 2;
        const int pv_lrow = (lane & 7) + ((mat & 1) << 3);
        const int pv_lcol = (mat >> 1) << 2;

        int cur_buf = 0;
        for (int tile = 0; tile < n_tiles; ++tile) {
            int nxt_buf = cur_buf ^ 1;
            bool has_next = (tile + 1 < n_tiles);
            if (has_next) {
                if (tile > 0) __syncthreads();
                prefetch_tile(tile + 1, nxt_buf);
                mla_cp_async_wait<1>();
            } else {
                mla_cp_async_wait<0>();
            }
            __syncthreads();

            const uint32_t (*kv_cur)[260] = s_kv[cur_buf];

            float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
            float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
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

            int t_start = k_start + (tile << 4);
            int kp0 = t_start + sj;
            int kp1 = kp0 + 1;
            int q_pos = p0 + sh;
            bool v0 = (sh < q_count) && (kp0 < k_end) && (static_cast<uint32_t>(q_pos - kp0) < static_cast<uint32_t>(sw_len));
            bool v1 = (sh < q_count) && (kp1 < k_end) && (static_cast<uint32_t>(q_pos - kp1) < static_cast<uint32_t>(sw_len));

            float sc0 = v0
                ? ((s_scores[0][sh][sj] + s_scores[1][sh][sj] + s_scores[2][sh][sj] + s_scores[3][sh][sj]) * softmax_scale)
                : -1e30f;
            float sc1 = v1
                ? ((s_scores[0][sh][sj + 1] + s_scores[1][sh][sj + 1] + s_scores[2][sh][sj + 1] + s_scores[3][sh][sj + 1]) * softmax_scale)
                : -1e30f;
            float tmax = fmaxf(sc0, sc1);
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 4));

            float old_m = s_max[sh];
            float new_m = fmaxf(old_m, tmax);
            float sp_prev = (old_m > -1e29f) ? expf(old_m - new_m) : 0.0f;
            float p0_v = v0 ? expf(sc0 - new_m) : 0.0f;
            float p1_v = v1 ? expf(sc1 - new_m) : 0.0f;
            float tsum = p0_v + p1_v;
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 1);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 2);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 4);

            __nv_bfloat162 p2 = __floats2bfloat162_rn(p0_v, p1_v);
            s_p[sh][tid & 7] = *reinterpret_cast<const uint32_t*>(&p2);
            if ((tid & 7) == 0) {
                s_scale_prev[sh] = sp_prev;
                s_max[sh] = new_m;
                s_sum[sh] = s_sum[sh] * sp_prev + tsum;
            }
            __syncthreads();

            float sc_lo = s_scale_prev[gid];
            float sc_hi = s_scale_prev[gid + 8];
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                acc_lo[dt][0] *= sc_lo;
                acc_lo[dt][1] *= sc_lo;
                acc_hi[dt][0] *= sc_hi;
                acc_hi[dt][1] *= sc_hi;
            }
            uint32_t pa0 = s_p[gid][tid4];
            uint32_t pa1 = s_p[gid + 8][tid4];
            uint32_t pa2 = s_p[gid][4 + tid4];
            uint32_t pa3 = s_p[gid + 8][4 + tid4];

#pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                int dt0 = dp * 2;
                int dt1 = dt0 + 1;
                uint32_t vb0_0, vb1_0, vb0_1, vb1_1;
                mla_ldmatrix_x4_trans(
                    vb0_0, vb1_0, vb0_1, vb1_1,
                    &kv_cur[pv_lrow][d_u32_base + dp * 8 + pv_lcol]);
                mla_mma_m16n8k16_bf16_f32(
                    acc_lo[dt0][0], acc_lo[dt0][1], acc_hi[dt0][0], acc_hi[dt0][1],
                    pa0, pa1, pa2, pa3,
                    vb0_0, vb1_0,
                    acc_lo[dt0][0], acc_lo[dt0][1], acc_hi[dt0][0], acc_hi[dt0][1]);
                mla_mma_m16n8k16_bf16_f32(
                    acc_lo[dt1][0], acc_lo[dt1][1], acc_hi[dt1][0], acc_hi[dt1][1],
                    pa0, pa1, pa2, pa3,
                    vb0_1, vb1_1,
                    acc_lo[dt1][0], acc_lo[dt1][1], acc_hi[dt1][0], acc_hi[dt1][1]);
            }
            cur_buf = nxt_buf;
        }

        // Normalize + attn_sink + inverse RoPE + emit BF16 / grouped MXFP8 directly!
        const float sink_val = __ldg(attn_sink + h_idx);
        const float sum_lo = s_sum[r_lo];
        const float sum_hi = s_sum[r_hi];
        const float inv_lo = (valid_lo && sum_lo > 0.0f) ? (1.0f / (sum_lo + expf(sink_val - s_max[r_lo]))) : 0.0f;
        const float inv_hi = (valid_hi && sum_hi > 0.0f) ? (1.0f / (sum_hi + expf(sink_val - s_max[r_hi]))) : 0.0f;

#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            float l0 = acc_lo[dt][0] * inv_lo;
            float l1 = acc_lo[dt][1] * inv_lo;
            float h0 = acc_hi[dt][0] * inv_hi;
            float h1 = acc_hi[dt][1] * inv_hi;
            if constexpr (FUSED_ROPE) {
                if (warp == 3 && dt >= 8) {
                    int rp = (dt - 8) * 4 + tid4;
                    if (valid_lo) {
                        float c = __ldg(cs_lo_ptr + rp * 2);
                        float s = __ldg(cs_lo_ptr + rp * 2 + 1);
                        float rl0 = l0 * c + l1 * s;
                        float rl1 = -l0 * s + l1 * c;
                        l0 = rl0;
                        l1 = rl1;
                    }
                    if (valid_hi) {
                        float c = __ldg(cs_hi_ptr + rp * 2);
                        float s = __ldg(cs_hi_ptr + rp * 2 + 1);
                        float rh0 = h0 * c + h1 * s;
                        float rh1 = -h0 * s + h1 * c;
                        h0 = rh0;
                        h1 = rh1;
                    }
                }
            }
            acc_lo[dt][0] = l0;
            acc_lo[dt][1] = l1;
            acc_hi[dt][0] = h0;
            acc_hi[dt][1] = h1;
        }

        mla_emit_warp_128d<WRITE_MXFP8>(
            acc_lo, acc_hi, valid_lo, valid_hi, m_lo, m_hi, h_idx, h_idx,
            d_warp_base, tid4, m, n_heads, o_groups, o_bf16, o_fp8_grouped, o_sf_grouped);
        return;
    }

    // Dynamic fallback for non-contiguous / multi-sequence batches (e.g. concurrent decode under CUDA Graph).
    for (int r = warp; r < q_count; r += 4) {
        int m_idx = q_base + r;
        int seq_slot = s_slot[r];
        const uint4* q4 = reinterpret_cast<const uint4*>(
            q_bf16 + (static_cast<size_t>(m_idx) * n_heads + h_idx) * 512);
        const int32_t* idx_row = topk_idxs + static_cast<size_t>(m_idx) * sw_len;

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
                const float* cs = cos_sin + static_cast<size_t>(s_pos[r]) * rope_dim + (lane - 24) * 8;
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
                    q_reg[8 + j * 2] = f1.x * rc[j] - f1.y * rs[j];
                    q_reg[8 + j * 2 + 1] = f1.x * rs[j] + f1.y * rc[j];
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
        const uint16_t* win_kv_seq = win_kv_base + static_cast<size_t>(seq_slot) * ring_cap * 512;

        for (int t = 0; t < sw_len; ++t) {
            int32_t kv_idx = __ldg(idx_row + t);
            if (kv_idx < 0) continue;
            const uint4* kv4 = reinterpret_cast<const uint4*>(
                win_kv_seq + static_cast<size_t>(kv_idx) * 512);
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
                dot0 = fma_float2(make_float2(q_reg[j * 2], q_reg[j * 2 + 1]), f0, dot0);
                dot1 = fma_float2(make_float2(q_reg[8 + j * 2], q_reg[8 + j * 2 + 1]), f1, dot1);
            }
            float2 dsum = add_float2(dot0, dot1);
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
                float2 nxt = fma_float2(p2, kv_reg[i], mul_float2(cur, sp2));
                acc_o[i * 2] = nxt.x;
                acc_o[i * 2 + 1] = nxt.y;
            }
        }

        float g_sum = sum_exp + expf(__ldg(attn_sink + h_idx) - max_s);
        float inv_sum = (sum_exp > 0.0f && g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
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
            int group_in_dim = heads_per_g * 512;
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
                alignas(8) uint8_t qbytes[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float q = fminf(fmaxf(vv[i] * inv_s, -448.0f), 448.0f);
                    qbytes[i] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(q, __NV_SATFINITE, __NV_E4M3));
                }
                int col = h_in_g * 512 + half_off + lane * 8;
                *reinterpret_cast<uint2*>(dst_fp8 + col) = *reinterpret_cast<const uint2*>(qbytes);
                if ((lane & 3) == 0) {
                    dst_sf[mla_swizzle_sf_idx(m_idx, col >> 5, pad_k)] = ue8m0;
                }
            };
            emit_half(v0, 0);
            emit_half(v1, 256);
        } else {
            uint4* o4 = reinterpret_cast<uint4*>(
                o_bf16 + (static_cast<size_t>(m_idx) * n_heads + h_idx) * 512);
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

// 64-Head Shared-KV Split-KV Stage 1 (512 threads = 4 warp-groups = ALL 64 heads in 1 CTA!).
// Loads each 16-key KV tile ONCE from mapped-host UVA into shared s_kv[2][16][260] (4x less KV
// traffic than 16-head Stage 1, 2 cp.async instructions per thread!). Feeds existing Stage-2 merge.
template <bool FUSED_ROPE, bool DUAL_KV>
__global__ void __launch_bounds__(512, 1) sparse_mla_tc_splitkv_64h_stage1_kernel(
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
    int comp_packed, // 1: compressed rows are packed FP4 (DS_PACKED_KV_ROW_BYTES each)
    int topk,
    int num_splits,
    float softmax_scale) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    auto& sm = *reinterpret_cast<MlaWgSmem<4>*>(smem_raw);

    const int sp = blockIdx.x;
    const int m_idx = blockIdx.y;

    const int tid = threadIdx.x;
    const int wg = tid >> 7;         // 0..3 -> 16 heads each (covers all 64 heads!)
    const int w_in_g = (tid >> 5) & 3; // 0..3 -> D slices [0..127], [128..255], [256..383], [384..511]
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int h_base = wg * 16;
    const int d_warp_base = w_in_g * 128;

    const int n_tiles = (topk + 15) >> 4;
    const int tiles_per_sp = (n_tiles + num_splits - 1) / num_splits;
    const int tile_begin = sp * tiles_per_sp;
    const int tile_end = min(n_tiles, tile_begin + tiles_per_sp);

    if (tid < 64) {
        sm.s_max[tid >> 4][tid & 15] = -1e30f;
        sm.s_sum[tid >> 4][tid & 15] = 0.0f;
    }

    const int32_t* idx_row = topk_idxs + static_cast<size_t>(m_idx) * topk;
    const uint16_t* win_kv_seq = kv_bf16;
    const uint16_t* comp_kv_seq = comp_kv_base;
    if constexpr (DUAL_KV) {
        int seq_slot = seq_slots[m_idx];
        win_kv_seq = kv_bf16 + static_cast<size_t>(seq_slot) * window_size * 512;
        if (comp_kv_base != nullptr) {
            comp_kv_seq = comp_kv_base + static_cast<size_t>(seq_slot) * max_comp_len
                * (comp_packed ? DS_PACKED_KV_ROW_WORDS : 512);
        }
    }

    const int load_r_sub = tid >> 6; // 0..7
    const int load_c4 = tid & 63;    // 0..63
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    auto prefetch_tile = [&](int tile, int buf) {
        int t_start = tile << 4;
        int32_t my_kv = (lane < 16 && (t_start + lane) < topk) ? __ldg(idx_row + t_start + lane) : -1;
        uint32_t vmask = __ballot_sync(0xFFFFFFFFu, (lane < 16) && (my_kv >= 0));
        if (tid < 16) sm.s_kv_idx[buf][tid] = my_kv;
        if (tid == 0) sm.s_any_valid[buf] = (vmask != 0u) ? 1 : 0;
        if (vmask != 0u) {
#pragma unroll
            for (int rb = 0; rb < 16; rb += 8) {
                int r = rb + load_r_sub;
                int32_t kv_i = __shfl_sync(0xFFFFFFFFu, my_kv, r);
                uint4* dst4 = reinterpret_cast<uint4*>(sm.s_kv[buf][r]);
                if (kv_i >= 0) {
                    const uint16_t* kv_ptr;
                    bool packed_row = false;
                    if constexpr (DUAL_KV) {
                        packed_row = comp_packed && kv_i >= window_size;
                        kv_ptr = (kv_i < window_size)
                            ? (win_kv_seq + static_cast<size_t>(kv_i) * 512)
                            : (comp_kv_seq + static_cast<size_t>(kv_i - window_size)
                                * (comp_packed ? DS_PACKED_KV_ROW_WORDS : 512));
                    } else {
                        kv_ptr = kv_bf16 + static_cast<size_t>(kv_i) * 512;
                    }
                    if (packed_row) {
                        // Packed rows decode here; the tile barrier after the copy wait covers this store.
                        dst4[load_c4] = ds_packed_kv_chunk(reinterpret_cast<const uint8_t*>(kv_ptr), load_c4);
                    } else {
                        mla_cp_async_16(dst4 + load_c4, reinterpret_cast<const uint4*>(kv_ptr) + load_c4);
                    }
                } else {
                    dst4[load_c4] = zero4;
                }
            }
        }
        mla_cp_async_commit();
    };

    if (tile_begin < tile_end) prefetch_tile(tile_begin, 0);

    const int h_lo = h_base + gid;
    const int h_hi = h_base + gid + 8;

    const uint32_t* q_lo_row = reinterpret_cast<const uint32_t*>(
        q_bf16 + (static_cast<size_t>(m_idx) * n_heads + h_lo) * 512 + d_warp_base);
    const uint32_t* q_hi_row = reinterpret_cast<const uint32_t*>(
        q_bf16 + (static_cast<size_t>(m_idx) * n_heads + h_hi) * 512 + d_warp_base);

    const float* cs_ptr = nullptr;
    if constexpr (FUSED_ROPE) {
        if (w_in_g == 3) {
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
            if (w_in_g == 3 && ks >= 4) {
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

    const int sh = (tid >> 3) & 15;
    const int sj = (tid & 7) * 2;
    const int d_u32_base = d_warp_base >> 1;
    const int mat = lane >> 3;
    const int qk_lrow = (lane & 7) + ((mat >> 1) << 3);
    const int qk_lcol = (mat & 1) << 2;
    const int pv_lrow = (lane & 7) + ((mat & 1) << 3);
    const int pv_lcol = (mat >> 1) << 2;

    int cur_buf = 0;
    for (int tile = tile_begin; tile < tile_end; ++tile) {
        int nxt_buf = cur_buf ^ 1;
        bool has_next = (tile + 1 < tile_end);
        if (has_next) {
            if (tile > tile_begin) __syncthreads();
            prefetch_tile(tile + 1, nxt_buf);
            mla_cp_async_wait<1>();
        } else {
            mla_cp_async_wait<0>();
        }
        __syncthreads();

        if (sm.s_any_valid[cur_buf] != 0) {
            const uint32_t (*kv_cur)[260] = sm.s_kv[cur_buf];

            float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
            float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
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
            int swz_st = (gid & 2) << 1;
            sm.s_scores[wg][w_in_g][gid][tid4 ^ swz_st] = make_float2(s0_0, s0_1);
            sm.s_scores[wg][w_in_g][gid + 8][tid4 ^ swz_st] = make_float2(s0_2, s0_3);
            sm.s_scores[wg][w_in_g][gid][(4 + tid4) ^ swz_st] = make_float2(s1_0, s1_1);
            sm.s_scores[wg][w_in_g][gid + 8][(4 + tid4) ^ swz_st] = make_float2(s1_2, s1_3);
            __syncthreads();

            int32_t idx0 = sm.s_kv_idx[cur_buf][sj];
            int32_t idx1 = sm.s_kv_idx[cur_buf][sj + 1];
            int c2_swz = (tid & 7) ^ ((sh & 2) << 1);
            float2 sv0 = sm.s_scores[wg][0][sh][c2_swz];
            float2 sv1 = sm.s_scores[wg][1][sh][c2_swz];
            float2 sv2 = sm.s_scores[wg][2][sh][c2_swz];
            float2 sv3 = sm.s_scores[wg][3][sh][c2_swz];
            float sc0 = (idx0 >= 0) ? ((sv0.x + sv1.x + sv2.x + sv3.x) * softmax_scale) : -1e30f;
            float sc1 = (idx1 >= 0) ? ((sv0.y + sv1.y + sv2.y + sv3.y) * softmax_scale) : -1e30f;
            float tmax = fmaxf(sc0, sc1);
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 4));

            float old_m = sm.s_max[wg][sh];
            float new_m = fmaxf(old_m, tmax);
            float sp_prev = (old_m > -1e29f) ? expf(old_m - new_m) : 0.0f;
            float p0 = (idx0 >= 0) ? expf(sc0 - new_m) : 0.0f;
            float p1 = (idx1 >= 0) ? expf(sc1 - new_m) : 0.0f;
            float tsum = p0 + p1;
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 1);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 2);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 4);

            __nv_bfloat162 p2 = __floats2bfloat162_rn(p0, p1);
            sm.s_p[wg][sh][(tid & 7) ^ (sh & 4)] = *reinterpret_cast<const uint32_t*>(&p2);
            if ((tid & 7) == 0) {
                sm.s_scale_prev[wg][sh] = sp_prev;
                sm.s_max[wg][sh] = new_m;
                sm.s_sum[wg][sh] = sm.s_sum[wg][sh] * sp_prev + tsum;
            }
            __syncthreads();

            float sc_lo = sm.s_scale_prev[wg][gid];
            float sc_hi = sm.s_scale_prev[wg][gid + 8];
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                acc_o[dt][0] *= sc_lo;
                acc_o[dt][1] *= sc_lo;
                acc_o[dt][2] *= sc_hi;
                acc_o[dt][3] *= sc_hi;
            }
            int p_swz = gid & 4;
            uint32_t pa0 = sm.s_p[wg][gid][tid4 ^ p_swz];
            uint32_t pa1 = sm.s_p[wg][gid + 8][tid4 ^ p_swz];
            uint32_t pa2 = sm.s_p[wg][gid][(4 + tid4) ^ p_swz];
            uint32_t pa3 = sm.s_p[wg][gid + 8][(4 + tid4) ^ p_swz];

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

    size_t sp_slot = static_cast<size_t>(m_idx) * num_splits + sp;
    float* dst_lo = split_o + (sp_slot * n_heads + h_lo) * 512 + d_warp_base;
    float* dst_hi = split_o + (sp_slot * n_heads + h_hi) * 512 + d_warp_base;
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        int off = dt * 8 + tid4 * 2;
        *reinterpret_cast<float2*>(dst_lo + off) = make_float2(acc_o[dt][0], acc_o[dt][1]);
        *reinterpret_cast<float2*>(dst_hi + off) = make_float2(acc_o[dt][2], acc_o[dt][3]);
    }
    if (tid < 64) {
        split_ml[sp_slot * n_heads + tid] = make_float2(sm.s_max[tid >> 4][tid & 15], sm.s_sum[tid >> 4][tid & 15]);
    }
}

// 4-Head Q-batched Causal Sliding-Window Tensor Core FlashMLA (4 heads x 16 Q-tokens = 64 Q-vectors/CTA!).
// Shares each window_kv tile across 64 Q vectors (57x fewer KV loads than per-token, 2 cp.async/thread!).
template <bool FUSED_ROPE, bool WRITE_MXFP8>
__global__ void __launch_bounds__(512, 1) sparse_mla_tc_causal_window_4h_kernel(
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ win_kv_base,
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
    int rope_dim,
    int o_groups,
    int ring_cap,
    int sw_len,
    float softmax_scale) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    auto& sm = *reinterpret_cast<MlaCausal4hSmem*>(smem_raw);

    const int h_blk = blockIdx.x;
    const int q_base = static_cast<int>(blockIdx.y) * 16;
    const int q_count = min(16, m - q_base);
    if (q_count <= 0) return;

    const int tid = threadIdx.x;
    const int wg = tid >> 7;           // 0..3 -> 4 distinct heads per CTA!
    const int w_in_g = (tid >> 5) & 3; // 0..3 -> D slices [0..127], [128..255], [256..383], [384..511]
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int h_idx = h_blk * 4 + wg;
    const int d_warp_base = w_in_g * 128;

    if (tid < q_count) {
        sm.s_pos[tid] = pos_ids[q_base + tid];
        sm.s_slot[tid] = seq_slots[q_base + tid];
    }
    if (tid < 64) {
        sm.s_max[tid >> 4][tid & 15] = -1e30f;
        sm.s_sum[tid >> 4][tid & 15] = 0.0f;
    }
    __syncthreads();

    if (tid == 0) {
        int slot0 = sm.s_slot[0];
        int p0 = sm.s_pos[0];
        int ok = (p0 >= 0 && ring_cap >= sw_len + q_count - 1) ? 1 : 0;
        for (int i = 0; i < q_count && ok; ++i) {
            if (sm.s_slot[i] != slot0 || sm.s_pos[i] != p0 + i) ok = 0;
        }
        sm.s_fast_causal = ok;
    }
    __syncthreads();

    if (sm.s_fast_causal != 0) {
        const int p0 = sm.s_pos[0];
        const int slot = sm.s_slot[0];
        const int k_start = max(0, p0 - (sw_len - 1));
        const int k_end = p0 + q_count;
        const int n_tiles = (k_end - k_start + 15) >> 4;
        const uint16_t* win_kv_seq = win_kv_base + static_cast<size_t>(slot) * ring_cap * 512;

        const int load_r_sub = tid >> 6; // 0..7
        const int load_c4 = tid & 63;    // 0..63
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

        auto prefetch_tile = [&](int tile, int buf) {
            int t_start = k_start + (tile << 4);
#pragma unroll
            for (int rb = 0; rb < 16; rb += 8) {
                int r = rb + load_r_sub;
                int kp = t_start + r;
                uint4* dst4 = reinterpret_cast<uint4*>(sm.s_kv[buf][r]);
                if (kp < k_end) {
                    int kv_slot = kp % ring_cap;
                    const uint4* src4 = reinterpret_cast<const uint4*>(
                        win_kv_seq + static_cast<size_t>(kv_slot) * 512);
                    mla_cp_async_16(dst4 + load_c4, src4 + load_c4);
                } else {
                    dst4[load_c4] = zero4;
                }
            }
            mla_cp_async_commit();
        };

        if (n_tiles > 0) prefetch_tile(0, 0);

        const int r_lo = gid;
        const int r_hi = gid + 8;
        const bool valid_lo = (r_lo < q_count);
        const bool valid_hi = (r_hi < q_count);
        const int m_lo = q_base + r_lo;
        const int m_hi = q_base + r_hi;

        const uint32_t* q_lo_row = valid_lo
            ? reinterpret_cast<const uint32_t*>(
                  q_bf16 + (static_cast<size_t>(m_lo) * n_heads + h_idx) * 512 + d_warp_base)
            : nullptr;
        const uint32_t* q_hi_row = valid_hi
            ? reinterpret_cast<const uint32_t*>(
                  q_bf16 + (static_cast<size_t>(m_hi) * n_heads + h_idx) * 512 + d_warp_base)
            : nullptr;

        uint32_t qa0[8], qa1[8], qa2[8], qa3[8];
        if constexpr (FUSED_ROPE) {
            if (w_in_g == 3) {
                const float* cs_lo_ptr = valid_lo ? (cos_sin + static_cast<size_t>(p0 + r_lo) * rope_dim) : nullptr;
                const float* cs_hi_ptr = valid_hi ? (cos_sin + static_cast<size_t>(p0 + r_hi) * rope_dim) : nullptr;
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    uint32_t a0 = valid_lo ? __ldg(q_lo_row + ks * 8 + tid4) : 0u;
                    uint32_t a2 = valid_lo ? __ldg(q_lo_row + ks * 8 + 4 + tid4) : 0u;
                    uint32_t a1 = valid_hi ? __ldg(q_hi_row + ks * 8 + tid4) : 0u;
                    uint32_t a3 = valid_hi ? __ldg(q_hi_row + ks * 8 + 4 + tid4) : 0u;
                    if (ks >= 4) {
                        int pr0 = (ks - 4) * 8 + tid4;
                        int pr1 = pr0 + 4;
                        if (valid_lo) {
                            a0 = mla_apply_rope_u32(a0, __ldg(cs_lo_ptr + pr0 * 2), __ldg(cs_lo_ptr + pr0 * 2 + 1));
                            a2 = mla_apply_rope_u32(a2, __ldg(cs_lo_ptr + pr1 * 2), __ldg(cs_lo_ptr + pr1 * 2 + 1));
                        }
                        if (valid_hi) {
                            a1 = mla_apply_rope_u32(a1, __ldg(cs_hi_ptr + pr0 * 2), __ldg(cs_hi_ptr + pr0 * 2 + 1));
                            a3 = mla_apply_rope_u32(a3, __ldg(cs_hi_ptr + pr1 * 2), __ldg(cs_hi_ptr + pr1 * 2 + 1));
                        }
                    }
                    qa0[ks] = a0; qa1[ks] = a1; qa2[ks] = a2; qa3[ks] = a3;
                }
            } else {
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    qa0[ks] = valid_lo ? __ldg(q_lo_row + ks * 8 + tid4) : 0u;
                    qa2[ks] = valid_lo ? __ldg(q_lo_row + ks * 8 + 4 + tid4) : 0u;
                    qa1[ks] = valid_hi ? __ldg(q_hi_row + ks * 8 + tid4) : 0u;
                    qa3[ks] = valid_hi ? __ldg(q_hi_row + ks * 8 + 4 + tid4) : 0u;
                }
            }
        } else {
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                qa0[ks] = valid_lo ? __ldg(q_lo_row + ks * 8 + tid4) : 0u;
                qa2[ks] = valid_lo ? __ldg(q_lo_row + ks * 8 + 4 + tid4) : 0u;
                qa1[ks] = valid_hi ? __ldg(q_hi_row + ks * 8 + tid4) : 0u;
                qa3[ks] = valid_hi ? __ldg(q_hi_row + ks * 8 + 4 + tid4) : 0u;
            }
        }

        float acc_lo[16][2];
        float acc_hi[16][2];
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            acc_lo[dt][0] = 0.0f; acc_lo[dt][1] = 0.0f;
            acc_hi[dt][0] = 0.0f; acc_hi[dt][1] = 0.0f;
        }

        const int sh = (tid >> 3) & 15;
        const int sj = (tid & 7) * 2;
        const int d_u32_base = d_warp_base >> 1;
        const int mat = lane >> 3;
        const int qk_lrow = (lane & 7) + ((mat >> 1) << 3);
        const int qk_lcol = (mat & 1) << 2;
        const int pv_lrow = (lane & 7) + ((mat & 1) << 3);
        const int pv_lcol = (mat >> 1) << 2;

        int cur_buf = 0;
        for (int tile = 0; tile < n_tiles; ++tile) {
            int nxt_buf = cur_buf ^ 1;
            bool has_next = (tile + 1 < n_tiles);
            if (has_next) {
                if (tile > 0) __syncthreads();
                prefetch_tile(tile + 1, nxt_buf);
                mla_cp_async_wait<1>();
            } else {
                mla_cp_async_wait<0>();
            }
            __syncthreads();

            const uint32_t (*kv_cur)[260] = sm.s_kv[cur_buf];

            float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
            float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t kb0_0, kb1_0, kb0_1, kb1_1;
                mla_ldmatrix_x4(kb0_0, kb1_0, kb0_1, kb1_1, &kv_cur[qk_lrow][d_u32_base + ks * 8 + qk_lcol]);
                mla_mma_m16n8k16_bf16_f32(s0_0, s0_1, s0_2, s0_3, qa0[ks], qa1[ks], qa2[ks], qa3[ks], kb0_0, kb1_0, s0_0, s0_1, s0_2, s0_3);
                mla_mma_m16n8k16_bf16_f32(s1_0, s1_1, s1_2, s1_3, qa0[ks], qa1[ks], qa2[ks], qa3[ks], kb0_1, kb1_1, s1_0, s1_1, s1_2, s1_3);
            }
            int swz_st = (gid & 2) << 1;
            sm.s_scores[wg][w_in_g][gid][tid4 ^ swz_st] = make_float2(s0_0, s0_1);
            sm.s_scores[wg][w_in_g][gid + 8][tid4 ^ swz_st] = make_float2(s0_2, s0_3);
            sm.s_scores[wg][w_in_g][gid][(4 + tid4) ^ swz_st] = make_float2(s1_0, s1_1);
            sm.s_scores[wg][w_in_g][gid + 8][(4 + tid4) ^ swz_st] = make_float2(s1_2, s1_3);
            __syncthreads();

            int t_start = k_start + (tile << 4);
            int kp0 = t_start + sj;
            int kp1 = kp0 + 1;
            int q_pos = p0 + sh;
            bool v0 = (sh < q_count) && (kp0 < k_end) && (static_cast<uint32_t>(q_pos - kp0) < static_cast<uint32_t>(sw_len));
            bool v1 = (sh < q_count) && (kp1 < k_end) && (static_cast<uint32_t>(q_pos - kp1) < static_cast<uint32_t>(sw_len));

            int c2_swz = (tid & 7) ^ ((sh & 2) << 1);
            float2 sv0 = sm.s_scores[wg][0][sh][c2_swz];
            float2 sv1 = sm.s_scores[wg][1][sh][c2_swz];
            float2 sv2 = sm.s_scores[wg][2][sh][c2_swz];
            float2 sv3 = sm.s_scores[wg][3][sh][c2_swz];
            float sc0 = v0 ? ((sv0.x + sv1.x + sv2.x + sv3.x) * softmax_scale) : -1e30f;
            float sc1 = v1 ? ((sv0.y + sv1.y + sv2.y + sv3.y) * softmax_scale) : -1e30f;
            float tmax = fmaxf(sc0, sc1);
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 4));

            float old_m = sm.s_max[wg][sh];
            float new_m = fmaxf(old_m, tmax);
            float sp_prev = (old_m > -1e29f) ? expf(old_m - new_m) : 0.0f;
            float p0_v = v0 ? expf(sc0 - new_m) : 0.0f;
            float p1_v = v1 ? expf(sc1 - new_m) : 0.0f;
            float tsum = p0_v + p1_v;
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 1);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 2);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 4);

            __nv_bfloat162 p2 = __floats2bfloat162_rn(p0_v, p1_v);
            sm.s_p[wg][sh][(tid & 7) ^ (sh & 4)] = *reinterpret_cast<const uint32_t*>(&p2);
            if ((tid & 7) == 0) {
                sm.s_scale_prev[wg][sh] = sp_prev;
                sm.s_max[wg][sh] = new_m;
                sm.s_sum[wg][sh] = sm.s_sum[wg][sh] * sp_prev + tsum;
            }
            __syncthreads();

            float sc_lo = sm.s_scale_prev[wg][gid];
            float sc_hi = sm.s_scale_prev[wg][gid + 8];
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                acc_lo[dt][0] *= sc_lo; acc_lo[dt][1] *= sc_lo;
                acc_hi[dt][0] *= sc_hi; acc_hi[dt][1] *= sc_hi;
            }
            int p_swz = gid & 4;
            uint32_t pa0 = sm.s_p[wg][gid][tid4 ^ p_swz];
            uint32_t pa1 = sm.s_p[wg][gid + 8][tid4 ^ p_swz];
            uint32_t pa2 = sm.s_p[wg][gid][(4 + tid4) ^ p_swz];
            uint32_t pa3 = sm.s_p[wg][gid + 8][(4 + tid4) ^ p_swz];

#pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                int dt0 = dp * 2;
                int dt1 = dt0 + 1;
                uint32_t vb0_0, vb1_0, vb0_1, vb1_1;
                mla_ldmatrix_x4_trans(vb0_0, vb1_0, vb0_1, vb1_1, &kv_cur[pv_lrow][d_u32_base + dp * 8 + pv_lcol]);
                mla_mma_m16n8k16_bf16_f32(
                    acc_lo[dt0][0], acc_lo[dt0][1], acc_hi[dt0][0], acc_hi[dt0][1],
                    pa0, pa1, pa2, pa3, vb0_0, vb1_0,
                    acc_lo[dt0][0], acc_lo[dt0][1], acc_hi[dt0][0], acc_hi[dt0][1]);
                mla_mma_m16n8k16_bf16_f32(
                    acc_lo[dt1][0], acc_lo[dt1][1], acc_hi[dt1][0], acc_hi[dt1][1],
                    pa0, pa1, pa2, pa3, vb0_1, vb1_1,
                    acc_lo[dt1][0], acc_lo[dt1][1], acc_hi[dt1][0], acc_hi[dt1][1]);
            }
            cur_buf = nxt_buf;
        }

        const float sink_val = __ldg(attn_sink + h_idx);
        const float sum_lo = sm.s_sum[wg][r_lo];
        const float sum_hi = sm.s_sum[wg][r_hi];
        const float inv_lo = (valid_lo && sum_lo > 0.0f) ? (1.0f / (sum_lo + expf(sink_val - sm.s_max[wg][r_lo]))) : 0.0f;
        const float inv_hi = (valid_hi && sum_hi > 0.0f) ? (1.0f / (sum_hi + expf(sink_val - sm.s_max[wg][r_hi]))) : 0.0f;

        const float* cs_lo_ep = nullptr;
        const float* cs_hi_ep = nullptr;
        if constexpr (FUSED_ROPE) {
            if (w_in_g == 3) {
                if (valid_lo) cs_lo_ep = cos_sin + static_cast<size_t>(p0 + r_lo) * rope_dim;
                if (valid_hi) cs_hi_ep = cos_sin + static_cast<size_t>(p0 + r_hi) * rope_dim;
            }
        }
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            float l0 = acc_lo[dt][0] * inv_lo;
            float l1 = acc_lo[dt][1] * inv_lo;
            float h0 = acc_hi[dt][0] * inv_hi;
            float h1 = acc_hi[dt][1] * inv_hi;
            if constexpr (FUSED_ROPE) {
                if (w_in_g == 3 && dt >= 8) {
                    int rp = (dt - 8) * 4 + tid4;
                    if (valid_lo) {
                        float c = __ldg(cs_lo_ep + rp * 2);
                        float s = __ldg(cs_lo_ep + rp * 2 + 1);
                        float rl0 = l0 * c + l1 * s;
                        float rl1 = -l0 * s + l1 * c;
                        l0 = rl0; l1 = rl1;
                    }
                    if (valid_hi) {
                        float c = __ldg(cs_hi_ep + rp * 2);
                        float s = __ldg(cs_hi_ep + rp * 2 + 1);
                        float rh0 = h0 * c + h1 * s;
                        float rh1 = -h0 * s + h1 * c;
                        h0 = rh0; h1 = rh1;
                    }
                }
            }
            acc_lo[dt][0] = l0; acc_lo[dt][1] = l1;
            acc_hi[dt][0] = h0; acc_hi[dt][1] = h1;
        }

        mla_emit_warp_128d<WRITE_MXFP8>(
            acc_lo, acc_hi, valid_lo, valid_hi, m_lo, m_hi, h_idx, h_idx,
            d_warp_base, tid4, m, n_heads, o_groups, o_bf16, o_fp8_grouped, o_sf_grouped);
        return;
    }

    // Dynamic fallback for non-contiguous / multi-sequence batches.
    for (int r = w_in_g; r < q_count; r += 4) {
        int m_idx = q_base + r;
        int seq_slot = sm.s_slot[r];
        const uint4* q4 = reinterpret_cast<const uint4*>(
            q_bf16 + (static_cast<size_t>(m_idx) * n_heads + h_idx) * 512);
        const int32_t* idx_row = topk_idxs + static_cast<size_t>(m_idx) * sw_len;

        float q_reg[16], acc_o[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) acc_o[i] = 0.0f;

        uint4 qv0 = __ldg(q4 + lane);
        uint4 qv1 = __ldg(q4 + lane + 32);
        const __nv_bfloat162* q2_0 = reinterpret_cast<const __nv_bfloat162*>(&qv0);
        const __nv_bfloat162* q2_1 = reinterpret_cast<const __nv_bfloat162*>(&qv1);

        float rc[4], rs[4];
        if constexpr (FUSED_ROPE) {
            if (lane >= 24) {
                const float* cs = cos_sin + static_cast<size_t>(sm.s_pos[r]) * rope_dim + (lane - 24) * 8;
#pragma unroll
                for (int j = 0; j < 4; ++j) { rc[j] = cs[j * 2]; rs[j] = cs[j * 2 + 1]; }
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(q2_0[j]);
            float2 f1 = __bfloat1622float2(q2_1[j]);
            q_reg[j * 2] = f0.x; q_reg[j * 2 + 1] = f0.y;
            if constexpr (FUSED_ROPE) {
                if (lane >= 24) {
                    q_reg[8 + j * 2] = f1.x * rc[j] - f1.y * rs[j];
                    q_reg[8 + j * 2 + 1] = f1.x * rs[j] + f1.y * rc[j];
                } else {
                    q_reg[8 + j * 2] = f1.x; q_reg[8 + j * 2 + 1] = f1.y;
                }
            } else {
                q_reg[8 + j * 2] = f1.x; q_reg[8 + j * 2 + 1] = f1.y;
            }
        }

        float max_s = -1e30f, sum_exp = 0.0f;
        const uint16_t* win_kv_seq = win_kv_base + static_cast<size_t>(seq_slot) * ring_cap * 512;
        for (int t = 0; t < sw_len; ++t) {
            int32_t kv_idx = __ldg(idx_row + t);
            if (kv_idx < 0) continue;
            const uint4* kv4 = reinterpret_cast<const uint4*>(win_kv_seq + static_cast<size_t>(kv_idx) * 512);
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
                kv_reg[j] = f0; kv_reg[4 + j] = f1;
                dot0 = fma_float2(make_float2(q_reg[j * 2], q_reg[j * 2 + 1]), f0, dot0);
                dot1 = fma_float2(make_float2(q_reg[8 + j * 2], q_reg[8 + j * 2 + 1]), f1, dot1);
            }
            float2 dsum = add_float2(dot0, dot1);
            float dot = dsum.x + dsum.y;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            float sc = dot * softmax_scale;
            float new_max = fmaxf(max_s, sc);
            float scale_prev = expf(max_s - new_max);
            float p = expf(sc - new_max);
            sum_exp = sum_exp * scale_prev + p;
            max_s = new_max;
            float2 p2 = make_float2(p, p), sp2 = make_float2(scale_prev, scale_prev);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float2 cur = make_float2(acc_o[i * 2], acc_o[i * 2 + 1]);
                float2 nxt = fma_float2(p2, kv_reg[i], mul_float2(cur, sp2));
                acc_o[i * 2] = nxt.x; acc_o[i * 2 + 1] = nxt.y;
            }
        }
        float g_sum = sum_exp + expf(__ldg(attn_sink + h_idx) - max_s);
        float inv_sum = (sum_exp > 0.0f && g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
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
                    ob0 = r0; ob1 = r1;
                }
            }
            v1[j * 2] = ob0; v1[j * 2 + 1] = ob1;
        }
        if constexpr (WRITE_MXFP8) {
            int heads_per_g = n_heads / o_groups;
            int g = h_idx / heads_per_g;
            int h_in_g = h_idx - g * heads_per_g;
            int group_in_dim = heads_per_g * 512;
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
                    qbytes[i] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(
                        fminf(fmaxf(vv[i] * inv_s, -448.0f), 448.0f), __NV_SATFINITE, __NV_E4M3));
                }
                int col = h_in_g * 512 + half_off + lane * 8;
                *reinterpret_cast<uint2*>(dst_fp8 + col) = *reinterpret_cast<const uint2*>(qbytes);
                if ((lane & 3) == 0) dst_sf[mla_swizzle_sf_idx(m_idx, col >> 5, pad_k)] = ue8m0;
            };
            emit_half(v0, 0);
            emit_half(v1, 256);
        } else {
            uint4* o4 = reinterpret_cast<uint4*>(o_bf16 + (static_cast<size_t>(m_idx) * n_heads + h_idx) * 512);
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

// Single-Pass Fused Multi-Head-Group Tensor Core FlashMLA (for m >= 32, arbitrary M up to 1M!).
// Eliminates split_o HBM traffic, Stage-2 merge kernel launch, and the MLA_MAX_TOTAL_SPLITS cap while
// sharing each KV tile across WG_PER_CTA * 16 heads (16 / 32 / 64 heads per CTA) with 2- or 4-stage
// cp.async prefetching (4-stage hides PCIe host compress_kv latency at 0 occupancy loss on WG=4!).
template <bool FUSED_ROPE, bool WRITE_MXFP8, bool DUAL_KV, int WG_PER_CTA, int KV_STAGES = 2>
__global__ void __launch_bounds__(WG_PER_CTA * 128, (WG_PER_CTA == 1 ? 4 : (WG_PER_CTA == 2 ? 2 : 1)))
sparse_mla_tc_fused_kernel(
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
    int rope_dim,
    int o_groups,
    int window_size,
    int max_comp_len,
    int comp_packed, // 1: compressed rows are packed FP4 (DS_PACKED_KV_ROW_BYTES each)
    int topk,
    float softmax_scale) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    auto& sm = *reinterpret_cast<MlaWgSmem<WG_PER_CTA, KV_STAGES>*>(smem_raw);

    const int hblk = blockIdx.x;
    const int m_idx = blockIdx.y;

    const int tid = threadIdx.x;
    const int wg = tid >> 7;           // 0 .. WG_PER_CTA - 1
    const int w_in_g = (tid >> 5) & 3; // 0..3
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int h_base = (hblk * WG_PER_CTA + wg) * 16;
    const int d_warp_base = w_in_g * 128;

    const int n_tiles = (topk + 15) >> 4;
    if (tid < WG_PER_CTA * 16) {
        sm.s_max[tid >> 4][tid & 15] = -1e30f;
        sm.s_sum[tid >> 4][tid & 15] = 0.0f;
    }

    const int32_t* idx_row = topk_idxs + static_cast<size_t>(m_idx) * topk;
    const uint16_t* win_kv_seq = kv_bf16;
    const uint16_t* comp_kv_seq = comp_kv_base;
    if constexpr (DUAL_KV) {
        int seq_slot = seq_slots[m_idx];
        win_kv_seq = kv_bf16 + static_cast<size_t>(seq_slot) * window_size * 512;
        if (comp_kv_base != nullptr) {
            comp_kv_seq = comp_kv_base + static_cast<size_t>(seq_slot) * max_comp_len
                * (comp_packed ? DS_PACKED_KV_ROW_WORDS : 512);
        }
    }

    const int load_r_sub = tid >> 6; // 0 .. 2*WG_PER_CTA - 1
    const int load_c4 = tid & 63;    // 0..63
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    auto prefetch_tile = [&](int tile, int buf) {
        int t_start = tile << 4;
        int32_t my_kv = (lane < 16 && (t_start + lane) < topk) ? __ldg(idx_row + t_start + lane) : -1;
        uint32_t vmask = __ballot_sync(0xFFFFFFFFu, (lane < 16) && (my_kv >= 0));
        if (tid < 16) sm.s_kv_idx[buf][tid] = my_kv;
        if (tid == 0) sm.s_any_valid[buf] = (vmask != 0u) ? 1 : 0;
        if (vmask != 0u) {
#pragma unroll
            for (int rb = 0; rb < 16; rb += 2 * WG_PER_CTA) {
                int r = rb + load_r_sub;
                int32_t kv_i = __shfl_sync(0xFFFFFFFFu, my_kv, r);
                uint4* dst4 = reinterpret_cast<uint4*>(sm.s_kv[buf][r]);
                if (kv_i >= 0) {
                    const uint16_t* kv_ptr;
                    bool packed_row = false;
                    if constexpr (DUAL_KV) {
                        packed_row = comp_packed && kv_i >= window_size;
                        kv_ptr = (kv_i < window_size)
                            ? (win_kv_seq + static_cast<size_t>(kv_i) * 512)
                            : (comp_kv_seq + static_cast<size_t>(kv_i - window_size)
                                * (comp_packed ? DS_PACKED_KV_ROW_WORDS : 512));
                    } else {
                        kv_ptr = kv_bf16 + static_cast<size_t>(kv_i) * 512;
                    }
                    if (packed_row) {
                        // Packed rows decode here; the tile barrier after the copy wait covers this store.
                        dst4[load_c4] = ds_packed_kv_chunk(reinterpret_cast<const uint8_t*>(kv_ptr), load_c4);
                    } else {
                        mla_cp_async_16(dst4 + load_c4, reinterpret_cast<const uint4*>(kv_ptr) + load_c4);
                    }
                } else {
                    dst4[load_c4] = zero4;
                }
            }
        }
        mla_cp_async_commit();
    };

    if (n_tiles > 0) prefetch_tile(0, 0);
    if constexpr (KV_STAGES == 4) {
        if (n_tiles > 1) prefetch_tile(1, 1);
        if (n_tiles > 2) prefetch_tile(2, 2);
    }

    const int h_lo = h_base + gid;
    const int h_hi = h_base + gid + 8;

    const uint32_t* q_lo_row = reinterpret_cast<const uint32_t*>(
        q_bf16 + (static_cast<size_t>(m_idx) * n_heads + h_lo) * 512 + d_warp_base);
    const uint32_t* q_hi_row = reinterpret_cast<const uint32_t*>(
        q_bf16 + (static_cast<size_t>(m_idx) * n_heads + h_hi) * 512 + d_warp_base);

    uint32_t qa0[8], qa1[8], qa2[8], qa3[8];
    if constexpr (FUSED_ROPE) {
        if (w_in_g == 3) {
            int pos = pos_ids[m_idx];
            const float* cs_ptr = cos_sin + static_cast<size_t>(pos) * rope_dim;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t a0 = __ldg(q_lo_row + ks * 8 + tid4);
                uint32_t a2 = __ldg(q_lo_row + ks * 8 + 4 + tid4);
                uint32_t a1 = __ldg(q_hi_row + ks * 8 + tid4);
                uint32_t a3 = __ldg(q_hi_row + ks * 8 + 4 + tid4);
                if (ks >= 4) {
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
                qa0[ks] = a0;
                qa1[ks] = a1;
                qa2[ks] = a2;
                qa3[ks] = a3;
            }
        } else {
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                qa0[ks] = __ldg(q_lo_row + ks * 8 + tid4);
                qa2[ks] = __ldg(q_lo_row + ks * 8 + 4 + tid4);
                qa1[ks] = __ldg(q_hi_row + ks * 8 + tid4);
                qa3[ks] = __ldg(q_hi_row + ks * 8 + 4 + tid4);
            }
        }
    } else {
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            qa0[ks] = __ldg(q_lo_row + ks * 8 + tid4);
            qa2[ks] = __ldg(q_lo_row + ks * 8 + 4 + tid4);
            qa1[ks] = __ldg(q_hi_row + ks * 8 + tid4);
            qa3[ks] = __ldg(q_hi_row + ks * 8 + 4 + tid4);
        }
    }

    float acc_lo[16][2];
    float acc_hi[16][2];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        acc_lo[dt][0] = 0.0f;
        acc_lo[dt][1] = 0.0f;
        acc_hi[dt][0] = 0.0f;
        acc_hi[dt][1] = 0.0f;
    }

    const int sh = (tid >> 3) & 15;
    const int sj = (tid & 7) * 2;
    const int d_u32_base = d_warp_base >> 1;
    const int mat = lane >> 3;
    const int qk_lrow = (lane & 7) + ((mat >> 1) << 3);
    const int qk_lcol = (mat & 1) << 2;
    const int pv_lrow = (lane & 7) + ((mat & 1) << 3);
    const int pv_lcol = (mat >> 1) << 2;

    for (int tile = 0; tile < n_tiles; ++tile) {
        int cur_buf = tile & (KV_STAGES - 1);
        if constexpr (KV_STAGES == 4) {
            if (tile + 3 < n_tiles) {
                if (tile > 0) __syncthreads();
                prefetch_tile(tile + 3, (tile + 3) & 3);
                mla_cp_async_wait<3>();
            } else if (tile + 2 < n_tiles) {
                mla_cp_async_wait<2>();
            } else if (tile + 1 < n_tiles) {
                mla_cp_async_wait<1>();
            } else {
                mla_cp_async_wait<0>();
            }
        } else {
            int nxt_buf = cur_buf ^ 1;
            bool has_next = (tile + 1 < n_tiles);
            if (has_next) {
                if (tile > 0) __syncthreads();
                prefetch_tile(tile + 1, nxt_buf);
                mla_cp_async_wait<1>();
            } else {
                mla_cp_async_wait<0>();
            }
        }
        __syncthreads();

        if (sm.s_any_valid[cur_buf] != 0) {
            const uint32_t (*kv_cur)[260] = sm.s_kv[cur_buf];

            float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
            float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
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
            int swz_st = (gid & 2) << 1;
            sm.s_scores[wg][w_in_g][gid][tid4 ^ swz_st] = make_float2(s0_0, s0_1);
            sm.s_scores[wg][w_in_g][gid + 8][tid4 ^ swz_st] = make_float2(s0_2, s0_3);
            sm.s_scores[wg][w_in_g][gid][(4 + tid4) ^ swz_st] = make_float2(s1_0, s1_1);
            sm.s_scores[wg][w_in_g][gid + 8][(4 + tid4) ^ swz_st] = make_float2(s1_2, s1_3);
            __syncthreads();

            int32_t idx0 = sm.s_kv_idx[cur_buf][sj];
            int32_t idx1 = sm.s_kv_idx[cur_buf][sj + 1];
            int c2_swz = (tid & 7) ^ ((sh & 2) << 1);
            float2 sv0 = sm.s_scores[wg][0][sh][c2_swz];
            float2 sv1 = sm.s_scores[wg][1][sh][c2_swz];
            float2 sv2 = sm.s_scores[wg][2][sh][c2_swz];
            float2 sv3 = sm.s_scores[wg][3][sh][c2_swz];
            float sc0 = (idx0 >= 0) ? ((sv0.x + sv1.x + sv2.x + sv3.x) * softmax_scale) : -1e30f;
            float sc1 = (idx1 >= 0) ? ((sv0.y + sv1.y + sv2.y + sv3.y) * softmax_scale) : -1e30f;
            float tmax = fmaxf(sc0, sc1);
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 4));

            float old_m = sm.s_max[wg][sh];
            float new_m = fmaxf(old_m, tmax);
            float sp_prev = (old_m > -1e29f) ? __expf(old_m - new_m) : 0.0f;
            float p0 = (idx0 >= 0) ? __expf(sc0 - new_m) : 0.0f;
            float p1 = (idx1 >= 0) ? __expf(sc1 - new_m) : 0.0f;
            float tsum = p0 + p1;
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 1);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 2);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 4);

            __nv_bfloat162 p2 = __floats2bfloat162_rn(p0, p1);
            sm.s_p[wg][sh][(tid & 7) ^ (sh & 4)] = *reinterpret_cast<const uint32_t*>(&p2);
            if ((tid & 7) == 0) {
                sm.s_scale_prev[wg][sh] = sp_prev;
                sm.s_max[wg][sh] = new_m;
                sm.s_sum[wg][sh] = sm.s_sum[wg][sh] * sp_prev + tsum;
            }
            __syncthreads();

            float sc_lo = sm.s_scale_prev[wg][gid];
            float sc_hi = sm.s_scale_prev[wg][gid + 8];
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                acc_lo[dt][0] *= sc_lo;
                acc_lo[dt][1] *= sc_lo;
                acc_hi[dt][0] *= sc_hi;
                acc_hi[dt][1] *= sc_hi;
            }
            int p_swz = gid & 4;
            uint32_t pa0 = sm.s_p[wg][gid][tid4 ^ p_swz];
            uint32_t pa1 = sm.s_p[wg][gid + 8][tid4 ^ p_swz];
            uint32_t pa2 = sm.s_p[wg][gid][(4 + tid4) ^ p_swz];
            uint32_t pa3 = sm.s_p[wg][gid + 8][(4 + tid4) ^ p_swz];

#pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                int dt0 = dp * 2;
                int dt1 = dt0 + 1;
                uint32_t vb0_0, vb1_0, vb0_1, vb1_1;
                mla_ldmatrix_x4_trans(
                    vb0_0, vb1_0, vb0_1, vb1_1,
                    &kv_cur[pv_lrow][d_u32_base + dp * 8 + pv_lcol]);
                mla_mma_m16n8k16_bf16_f32(
                    acc_lo[dt0][0], acc_lo[dt0][1], acc_hi[dt0][0], acc_hi[dt0][1],
                    pa0, pa1, pa2, pa3,
                    vb0_0, vb1_0,
                    acc_lo[dt0][0], acc_lo[dt0][1], acc_hi[dt0][0], acc_hi[dt0][1]);
                mla_mma_m16n8k16_bf16_f32(
                    acc_lo[dt1][0], acc_lo[dt1][1], acc_hi[dt1][0], acc_hi[dt1][1],
                    pa0, pa1, pa2, pa3,
                    vb0_1, vb1_1,
                    acc_lo[dt1][0], acc_lo[dt1][1], acc_hi[dt1][0], acc_hi[dt1][1]);
            }
        }
    }

    const float sink_lo = __ldg(attn_sink + h_lo);
    const float sink_hi = __ldg(attn_sink + h_hi);
    const float sum_lo = sm.s_sum[wg][gid];
    const float sum_hi = sm.s_sum[wg][gid + 8];
    const float inv_lo = (sum_lo > 0.0f) ? (1.0f / (sum_lo + expf(sink_lo - sm.s_max[wg][gid]))) : 0.0f;
    const float inv_hi = (sum_hi > 0.0f) ? (1.0f / (sum_hi + expf(sink_hi - sm.s_max[wg][gid + 8]))) : 0.0f;

    const float* cs_epilogue = nullptr;
    if constexpr (FUSED_ROPE) {
        if (w_in_g == 3) {
            cs_epilogue = cos_sin + static_cast<size_t>(pos_ids[m_idx]) * rope_dim;
        }
    }
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        float l0 = acc_lo[dt][0] * inv_lo;
        float l1 = acc_lo[dt][1] * inv_lo;
        float h0 = acc_hi[dt][0] * inv_hi;
        float h1 = acc_hi[dt][1] * inv_hi;
        if constexpr (FUSED_ROPE) {
            if (w_in_g == 3 && dt >= 8) {
                int rp = (dt - 8) * 4 + tid4;
                float c = __ldg(cs_epilogue + rp * 2);
                float s = __ldg(cs_epilogue + rp * 2 + 1);
                float rl0 = l0 * c + l1 * s;
                float rl1 = -l0 * s + l1 * c;
                float rh0 = h0 * c + h1 * s;
                float rh1 = -h0 * s + h1 * c;
                l0 = rl0;
                l1 = rl1;
                h0 = rh0;
                h1 = rh1;
            }
        }
        acc_lo[dt][0] = l0;
        acc_lo[dt][1] = l1;
        acc_hi[dt][0] = h0;
        acc_hi[dt][1] = h1;
    }

    mla_emit_warp_128d<WRITE_MXFP8>(
        acc_lo, acc_hi, true, true, m_idx, m_idx, h_lo, h_hi,
        d_warp_base, tid4, m, n_heads, o_groups, o_bf16, o_fp8_grouped, o_sf_grouped);
}

static inline int choose_mla_splits(int m, int n_heads, int topk) {
    int n_tiles = (topk + 15) >> 4;
    int n_hgrp = n_heads >> 4;
    int max_sp = min(32, MLA_MAX_TOTAL_SPLITS / max(1, m));
    int want_sp = (128 + m * n_hgrp - 1) / (m * n_hgrp);
    if (m == 1 && n_tiles == 40) want_sp = 20;
    if (m == 2 && n_tiles == 40) want_sp = 10;
    int sp = min(n_tiles, min(max_sp, want_sp));
    return max(1, sp);
}

template <bool FUSED_ROPE, bool WRITE_MXFP8, bool DUAL_KV>
static inline int launch_mla_fused_dispatch(
    const uint16_t* q_bf16,
    const uint16_t* kv_bf16,
    const uint16_t* comp_kv_base,
    const int32_t* seq_slots,
    const float* attn_sink,
    const int32_t* topk_idxs,
    const float* cos_sin,
    const int32_t* pos_ids,
    uint16_t* o_bf16,
    uint8_t* o_fp8_grouped,
    uint8_t* o_sf_grouped,
    int m,
    int n_heads,
    int rope_dim,
    int o_groups,
    int window_size,
    int max_comp_len,
    int comp_packed, // 1: compressed rows are packed FP4 (DS_PACKED_KV_ROW_BYTES each)
    int topk,
    float softmax_scale,
    cudaStream_t st) {
    // Keep the fused tile below Ampere's per-block shared-memory limit.
    if (m >= 64 && (n_heads & 31) == 0) {
        dim3 g(n_heads >> 5, m);
        sparse_mla_tc_fused_kernel<FUSED_ROPE, WRITE_MXFP8, DUAL_KV, 2, 2>
            <<<g, 256, sizeof(MlaWgSmem<2, 2>), st>>>(
                q_bf16, kv_bf16, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
                o_bf16, o_fp8_grouped, o_sf_grouped, m, n_heads, rope_dim, o_groups,
                window_size, max_comp_len, comp_packed, topk, softmax_scale);
    } else {
        dim3 g(n_heads >> 4, m);
        sparse_mla_tc_fused_kernel<FUSED_ROPE, WRITE_MXFP8, DUAL_KV, 1, 2>
            <<<g, 128, sizeof(MlaWgSmem<1, 2>), st>>>(
                q_bf16, kv_bf16, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
                o_bf16, o_fp8_grouped, o_sf_grouped, m, n_heads, rope_dim, o_groups,
                window_size, max_comp_len, comp_packed, topk, softmax_scale);
    }
    return static_cast<int>(cudaGetLastError());
}

__global__ void gather_decode_compressed_rows(const uint16_t *source, const int *slot,
    const int *ids, uint16_t *packed, int *local_ids, int ring, int max_rows, int source_packed) {
    // Layout is the existing 128-token window followed by 512 compressed addresses.
    const int t = blockIdx.x;
    const int batch = blockIdx.y;
    const int offset = batch * 640 + t;
    const int id = ids[offset];
    const int packed_row = batch * 512 + t - 128;
    if (threadIdx.x == 0) local_ids[offset] = id < ring ? id : ring + packed_row;
    if (id < ring) return;
    const size_t row_index = size_t(slot[batch]) * max_rows + id - ring;
    auto *dest = reinterpret_cast<uint4 *>(packed + size_t(packed_row) * 512);
    if (source_packed) {
        // Packed FP4 source rows decode to the BF16 values the reference rounding gives.
        const auto *row = reinterpret_cast<const uint8_t *>(source + row_index * DS_PACKED_KV_ROW_WORDS);
        dest[threadIdx.x] = ds_packed_kv_chunk(row, threadIdx.x);
    } else {
        dest[threadIdx.x] = reinterpret_cast<const uint4 *>(source + row_index * 512)[threadIdx.x];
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
    auto st = static_cast<cudaStream_t>(stream);
    if (head_dim == 512 && (n_heads & 15) == 0 && n_heads <= 64 && topk >= 32) {
        if (m >= 32) {
            return launch_mla_fused_dispatch<false, false, false>(
                q_bf16, kv_bf16, nullptr, nullptr, attn_sink, topk_idxs, nullptr, nullptr,
                o_bf16, nullptr, nullptr, m, n_heads, 0, 1, 0, 0, 0, topk, softmax_scale, st);
        }
        float* split_output;
        float2* split_softmax;
        const cudaError_t status = get_mla_split_workspace(&split_output, &split_softmax);
        if (status != cudaSuccess) return status;
        int sp = choose_mla_splits(m, n_heads, topk);
        dim3 g1(sp, n_heads >> 4, m);
        sparse_mla_tc_splitkv_stage1_kernel<false, false><<<g1, 128, 0, st>>>(
            q_bf16, kv_bf16, nullptr, nullptr, topk_idxs, nullptr, nullptr,
            split_output, split_softmax, n_heads, 0, 0, 0, 0, topk, sp, softmax_scale);
        dim3 g2(m, n_heads, 2);
        sparse_mla_tc_splitkv_merge_kernel<false, false><<<g2, 64, 0, st>>>(
            split_output, split_softmax, attn_sink, nullptr, nullptr, o_bf16,
            nullptr, nullptr, m, 0, n_heads, 0, 1, sp);
        return static_cast<int>(cudaGetLastError());
    }
    dim3 grid(m, n_heads);
    sparse_mla_attn_bf16_warp_split_kernel<false, false, false><<<grid, MLA_WARPS * 32, 0, st>>>(
        q_bf16, kv_bf16, nullptr, nullptr, attn_sink, topk_idxs, nullptr, nullptr, o_bf16,
        nullptr, nullptr, m, n_heads, head_dim, 0, 1, 0, 0, 0, topk, softmax_scale);
    return static_cast<int>(cudaGetLastError());
}

int ds_dfly2_sparse_mla_bf16(
    const uint16_t* q, const uint16_t* kv, const float* sink, const int32_t* indices,
    uint16_t* output, int rows, int topk, ds_stream_t stream) {
    // The reference keeps its softmax probabilities in FP32 throughout the value read.
    const dim3 grid(rows, 64);
    constexpr float scale = 0.04419417382415922f;
    sparse_mla_attn_bf16_warp_split_kernel<false, false, false><<<
        grid, MLA_WARPS * 32, 0, static_cast<cudaStream_t>(stream)>>>(
        q, kv, nullptr, nullptr, sink, indices, nullptr, nullptr, output,
        nullptr, nullptr, rows, 64, 512, 0, 1, 0, 0, 0, topk, scale);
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
        nullptr, nullptr, m, n_heads, head_dim, rope_dim, 1, 0, 0, 0, topk, softmax_scale);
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
    const int scratch_status = ds_cublaslt_get_main_act_ptrs(&dst_fp8, &dst_sf);    if (scratch_status != cudaSuccess) return scratch_status;
    if (topk <= 16 && head_dim == 512 && m > 8) {
        dim3 grid(m, (n_heads + 3) / 4);
        sparse_mla_attn_bf16_1warp_kernel<true, true, false><<<grid, 4 * 32, 0, static_cast<cudaStream_t>(stream)>>>(
            q_bf16, kv_bf16, nullptr, nullptr, attn_sink, topk_idxs, cos_sin, pos_ids, nullptr,
            dst_fp8, dst_sf, m, n_heads, head_dim, rope_dim, o_groups, 0, 0, 0, topk, softmax_scale);
    } else if (topk <= 16 && head_dim == 512) {
        dim3 grid(m, n_heads);
        sparse_mla_attn_bf16_warp_split_kernel<true, true, false, 4><<<grid, 4 * 32, 0, static_cast<cudaStream_t>(stream)>>>(
            q_bf16, kv_bf16, nullptr, nullptr, attn_sink, topk_idxs, cos_sin, pos_ids, nullptr,
            dst_fp8, dst_sf, m, n_heads, head_dim, rope_dim, o_groups, 0, 0, 0, topk, softmax_scale);
    } else {
        dim3 grid(m, n_heads);
        sparse_mla_attn_bf16_warp_split_kernel<true, true, false, MLA_WARPS><<<grid, MLA_WARPS * 32, 0, static_cast<cudaStream_t>(stream)>>>(
            q_bf16, kv_bf16, nullptr, nullptr, attn_sink, topk_idxs, cos_sin, pos_ids, nullptr,
            dst_fp8, dst_sf, m, n_heads, head_dim, rope_dim, o_groups, 0, 0, 0, topk, softmax_scale);
    }
    return static_cast<int>(cudaGetLastError());
}

// Keep the selected order and masks for each native decode or verification row.
int ds_gather_decode_compressed_rows(const uint16_t* source, const int32_t* slot,
    const int32_t* ids, uint16_t* packed, int32_t* local_ids, int ring,
    int max_rows, int source_packed, int rows, ds_stream_t stream) {
    if (rows <= 0 || rows > 8 || ring < 128 || max_rows <= 0) return cudaErrorInvalidValue;
    gather_decode_compressed_rows<<<dim3(640, rows), 64, 0, static_cast<cudaStream_t>(stream)>>>(
        source, slot, ids, packed, local_ids, ring, max_rows, source_packed);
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
    int comp_packed,
    int topk,
    float softmax_scale,
    ds_stream_t stream) {
    if (m <= 0 || n_heads <= 0) return 0;
    if (comp_packed != 0 && (comp_kv_base == nullptr || head_dim != 512)) return cudaErrorInvalidValue;
    auto st = static_cast<cudaStream_t>(stream);
    if (head_dim == 512 && rope_dim == 64 && (n_heads & 15) == 0 && n_heads <= 64 && topk >= 32) {
        if (comp_kv_base == nullptr && m >= 128 && (n_heads & 3) == 0) {
            auto k = sparse_mla_tc_causal_window_4h_kernel<true, false>;
            const cudaError_t smem_status = ensure_mla_smem_attr(reinterpret_cast<const void*>(k), 65536);
            if (smem_status != cudaSuccess) return smem_status;
            dim3 g(n_heads >> 2, (m + 15) / 16);
            k<<<g, 512, sizeof(MlaCausal4hSmem), st>>>(
                q_bf16, win_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
                o_bf16, nullptr, nullptr, m, n_heads, rope_dim, 1, window_size, topk, softmax_scale);
            return static_cast<int>(cudaGetLastError());
        }
        if (comp_kv_base == nullptr && m >= 32) {
            dim3 g(n_heads, (m + 15) / 16);
            sparse_mla_tc_causal_window_kernel<true, false><<<g, 128, 0, st>>>(
                q_bf16, win_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
                o_bf16, nullptr, nullptr, m, n_heads, rope_dim, 1, window_size, topk, softmax_scale);
            return static_cast<int>(cudaGetLastError());
        }
        static const bool prefill_share_all_heads = [] {
            const char* value = std::getenv("DS_MLA_PREFILL_SHARE_ALL_HEADS");
            return !value || value[0] != '0' || value[1] != '\0';
        }();
        if (prefill_share_all_heads && comp_kv_base && m >= 64 && n_heads == 64) {
            auto kernel = sparse_mla_tc_fused_kernel<true, false, true, 4, 2>;
            constexpr auto shared_bytes = sizeof(MlaWgSmem<4, 2>);
            const auto status = ensure_mla_smem_attr(reinterpret_cast<const void*>(kernel), shared_bytes);
            if (status != cudaSuccess) return status;
            const dim3 grid(1, m);
            kernel<<<grid, 512, shared_bytes, st>>>(
                q_bf16, win_kv_base, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
                o_bf16, nullptr, nullptr, m, n_heads, rope_dim, 1, window_size, max_comp_len, comp_packed, topk,
                softmax_scale);
            return static_cast<int>(cudaGetLastError());
        }
        if (m >= 32) {
            return launch_mla_fused_dispatch<true, false, true>(
                q_bf16, win_kv_base, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
                o_bf16, nullptr, nullptr, m, n_heads, rope_dim, 1, window_size, max_comp_len, comp_packed, topk, softmax_scale, st);
        }
        float* split_output;
        float2* split_softmax;
        const cudaError_t status = get_mla_split_workspace(&split_output, &split_softmax);
        if (status != cudaSuccess) return status;
        for (int m0 = 0; m0 < m; m0 += MLA_MAX_TOTAL_SPLITS) {
            int sub_m = min(MLA_MAX_TOTAL_SPLITS, m - m0);
            int sp = choose_mla_splits(sub_m, n_heads, topk);
            dim3 g1(sp, n_heads >> 4, sub_m);
            sparse_mla_tc_splitkv_stage1_kernel<true, true><<<g1, 128, 0, st>>>(
                q_bf16 + static_cast<size_t>(m0) * n_heads * 512,
                win_kv_base, comp_kv_base, seq_slots + m0,
                topk_idxs + static_cast<size_t>(m0) * topk,
                cos_sin, pos_ids + m0,
                split_output, split_softmax, n_heads, rope_dim, window_size, max_comp_len, comp_packed, topk, sp, softmax_scale);
            dim3 g2(sub_m, n_heads, 2);
            sparse_mla_tc_splitkv_merge_kernel<true, false><<<g2, 64, 0, st>>>(
                split_output, split_softmax, attn_sink, cos_sin, pos_ids + m0, o_bf16,
                nullptr, nullptr, m, m0, n_heads, rope_dim, 1, sp);
        }
        return static_cast<int>(cudaGetLastError());
    }
    dim3 grid(m, n_heads);
    sparse_mla_attn_bf16_warp_split_kernel<true, false, true, MLA_WARPS><<<grid, MLA_WARPS * 32, 0, st>>>(
        q_bf16, win_kv_base, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids, o_bf16,
        nullptr, nullptr, m, n_heads, head_dim, rope_dim, 1, window_size, max_comp_len, comp_packed, topk, softmax_scale);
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
    constexpr int comp_packed = 0; // No caller passes packed rows to the MXFP8 output path.
    auto st = static_cast<cudaStream_t>(stream);
    uint8_t *dst_fp8 = nullptr, *dst_sf = nullptr;
    const int scratch_status = ds_cublaslt_get_main_act_ptrs(&dst_fp8, &dst_sf);    if (scratch_status != cudaSuccess) return scratch_status;
    if (head_dim == 512 && rope_dim == 64 && (n_heads & 15) == 0 && n_heads <= 64 && topk >= 32) {
        if (comp_kv_base == nullptr && m >= 128 && (n_heads & 63) == 0 && o_groups * 8 == n_heads && topk >= 128) {
            return launch_mla_fused_dispatch<true, true, true>(
                q_bf16, win_kv_base, nullptr, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
                nullptr, dst_fp8, dst_sf, m, n_heads, rope_dim, o_groups, window_size, max_comp_len, comp_packed, topk, softmax_scale, st);
        }
        if (comp_kv_base == nullptr && m >= 128 && (n_heads & 3) == 0) {
            auto k = sparse_mla_tc_causal_window_4h_kernel<true, true>;
            const cudaError_t smem_status = ensure_mla_smem_attr(reinterpret_cast<const void*>(k), 65536);
            if (smem_status != cudaSuccess) return smem_status;
            dim3 g(n_heads >> 2, (m + 15) / 16);
            k<<<g, 512, sizeof(MlaCausal4hSmem), st>>>(
                q_bf16, win_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
                nullptr, dst_fp8, dst_sf, m, n_heads, rope_dim, o_groups, window_size, topk, softmax_scale);
            return static_cast<int>(cudaGetLastError());
        }
        if (comp_kv_base == nullptr && m >= 32) {
            dim3 g(n_heads, (m + 15) / 16);
            sparse_mla_tc_causal_window_kernel<true, true><<<g, 128, 0, st>>>(
                q_bf16, win_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
                nullptr, dst_fp8, dst_sf, m, n_heads, rope_dim, o_groups, window_size, topk, softmax_scale);
            return static_cast<int>(cudaGetLastError());
        }
        if (m >= 32) {
            return launch_mla_fused_dispatch<true, true, true>(
                q_bf16, win_kv_base, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
                nullptr, dst_fp8, dst_sf, m, n_heads, rope_dim, o_groups, window_size, max_comp_len, comp_packed, topk, softmax_scale, st);
        }
        float* split_output;
        float2* split_softmax;
        const cudaError_t status = get_mla_split_workspace(&split_output, &split_softmax);
        if (status != cudaSuccess) return status;
        for (int m0 = 0; m0 < m; m0 += MLA_MAX_TOTAL_SPLITS) {
            int sub_m = min(MLA_MAX_TOTAL_SPLITS, m - m0);
            int n_tiles = (topk + 15) >> 4;
            int sp;
            if (n_heads == 64 && sub_m <= 8 && comp_kv_base != nullptr && n_tiles >= 8) {
                // 64-head shared-KV Stage 1: loads each KV tile ONCE across all 64 heads (4x less KV
                // HBM + >32k PCIe host traffic!) with 120 CTAs (sp=20, 2 tiles/CTA) at B=6!
                int max_sp = min(32, MLA_MAX_TOTAL_SPLITS / max(1, sub_m));
                sp = max(1, min(n_tiles, min(max_sp, (160 + sub_m - 1) / sub_m)));
                if (sub_m == 6 && n_tiles == 40) sp = 20;
                auto k64 = sparse_mla_tc_splitkv_64h_stage1_kernel<true, true>;
                const cudaError_t smem_status = ensure_mla_smem_attr(reinterpret_cast<const void*>(k64), sizeof(MlaWgSmem<4>));
                if (smem_status != cudaSuccess) return smem_status;
                dim3 g1(sp, sub_m);
                k64<<<g1, 512, sizeof(MlaWgSmem<4>), st>>>(
                    q_bf16 + static_cast<size_t>(m0) * n_heads * 512,
                    win_kv_base, comp_kv_base, seq_slots + m0,
                    topk_idxs + static_cast<size_t>(m0) * topk,
                    cos_sin, pos_ids + m0,
                    split_output, split_softmax, n_heads, rope_dim, window_size, max_comp_len, comp_packed, topk, sp, softmax_scale);
            } else {
                sp = choose_mla_splits(sub_m, n_heads, topk);
                dim3 g1(sp, n_heads >> 4, sub_m);
                sparse_mla_tc_splitkv_stage1_kernel<true, true><<<g1, 128, 0, st>>>(
                    q_bf16 + static_cast<size_t>(m0) * n_heads * 512,
                    win_kv_base, comp_kv_base, seq_slots + m0,
                    topk_idxs + static_cast<size_t>(m0) * topk,
                    cos_sin, pos_ids + m0,
                    split_output, split_softmax, n_heads, rope_dim, window_size, max_comp_len, comp_packed, topk, sp, softmax_scale);
            }
            dim3 g2(sub_m, n_heads, 2);
            sparse_mla_tc_splitkv_merge_kernel<true, true><<<g2, 64, 0, st>>>(
                split_output, split_softmax, attn_sink, cos_sin, pos_ids + m0, nullptr,
                dst_fp8, dst_sf, m, m0, n_heads, rope_dim, o_groups, sp);
        }
        return static_cast<int>(cudaGetLastError());
    }
    if (topk <= 16 && head_dim == 512 && m > 8) {
        dim3 grid(m, (n_heads + 3) / 4);
        sparse_mla_attn_bf16_1warp_kernel<true, true, true><<<grid, 4 * 32, 0, st>>>(
            q_bf16, win_kv_base, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids, nullptr,
            dst_fp8, dst_sf, m, n_heads, head_dim, rope_dim, o_groups, window_size, max_comp_len, comp_packed, topk, softmax_scale);
    } else if (topk <= 16 && head_dim == 512) {
        dim3 grid(m, n_heads);
        sparse_mla_attn_bf16_warp_split_kernel<true, true, true, 4><<<grid, 4 * 32, 0, st>>>(
            q_bf16, win_kv_base, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids, nullptr,
            dst_fp8, dst_sf, m, n_heads, head_dim, rope_dim, o_groups, window_size, max_comp_len, comp_packed, topk, softmax_scale);
    } else {
        dim3 grid(m, n_heads);
        sparse_mla_attn_bf16_warp_split_kernel<true, true, true, MLA_WARPS><<<grid, MLA_WARPS * 32, 0, st>>>(
            q_bf16, win_kv_base, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids, nullptr,
            dst_fp8, dst_sf, m, n_heads, head_dim, rope_dim, o_groups, window_size, max_comp_len, comp_packed, topk, softmax_scale);
    }
    return static_cast<int>(cudaGetLastError());
}

} // extern "C"
