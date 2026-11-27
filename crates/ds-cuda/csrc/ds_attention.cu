#include "ds_common.cuh"
#include "ds_kernels.h"

// DeepSeek-V4.1 Sparse MLA Attention (shared latent KV, H=64, D=512, learned attn_sink)
// Grid: (m, n_heads), Block: 256 threads (each thread holds 2 elements of D=512 in registers).
__global__ void sparse_mla_attn_bf16_kernel(
    const uint16_t* __restrict__ q_bf16,   // [M, n_heads, head_dim]
    const uint16_t* __restrict__ kv_bf16,  // [kv_len, head_dim]
    const float* __restrict__ attn_sink,   // [n_heads]
    const int32_t* __restrict__ topk_idxs, // [M, topk]
    uint16_t* __restrict__ o_bf16,         // [M, n_heads, head_dim]
    int n_heads,
    int head_dim,
    int topk,
    float softmax_scale) {
    int m_idx = blockIdx.x;
    int h_idx = blockIdx.y;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    const uint16_t* q_ptr = q_bf16 + (static_cast<size_t>(m_idx) * n_heads + h_idx) * head_dim;
    const int32_t* idx_row = topk_idxs + static_cast<size_t>(m_idx) * topk;

    // Support head_dim up to 1024 (for D=512, stride=256 => 2 elems/thread)
    float q_reg[4];
    float acc_o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int elems = 0;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        q_reg[elems++] = bf16_to_f32(q_ptr[d]);
    }

    __shared__ float s_warp[8];
    __shared__ float s_score;

    // Finite lower bound matching DeepSeek-V4.1 reference kernel.py (-1e30)
    float max_s = -1e30f;
    float sum_exp = 0.0f;

    for (int t = 0; t < topk; ++t) {
        int32_t kv_idx = idx_row[t];
        if (kv_idx < 0) continue;

        const uint16_t* kv_ptr = kv_bf16 + static_cast<size_t>(kv_idx) * head_dim;
        float kv_reg[4];
        float dot = 0.0f;
        int e = 0;
        for (int d = tid; d < head_dim; d += blockDim.x) {
            float kv_v = bf16_to_f32(kv_ptr[d]);
            kv_reg[e] = kv_v;
            dot = fmaf(q_reg[e], kv_v, dot);
            ++e;
        }

        dot = warp_reduce_sum(dot);
        if (lane == 0) s_warp[warp] = dot;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? s_warp[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0) {
                s_score = tot * softmax_scale;
            }
        }
        __syncthreads();

        float sc = s_score;
        float new_max = fmaxf(max_s, sc);
        float scale_prev = expf(max_s - new_max);
        float p = expf(sc - new_max);
        sum_exp = sum_exp * scale_prev + p;
        max_s = new_max;

        for (int i = 0; i < elems; ++i) {
            acc_o[i] = fmaf(p, kv_reg[i], acc_o[i] * scale_prev);
        }
    }

    // Add learned attention sink contribution to denominator
    sum_exp += expf(attn_sink[h_idx] - max_s);
    float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;

    uint16_t* o_ptr = o_bf16 + (static_cast<size_t>(m_idx) * n_heads + h_idx) * head_dim;
    int e = 0;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        o_ptr[d] = f32_to_bf16(acc_o[e++] * inv_sum);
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
    sparse_mla_attn_bf16_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        q_bf16, kv_bf16, attn_sink, topk_idxs, o_bf16, n_heads, head_dim, topk, softmax_scale);
    return static_cast<int>(cudaGetLastError());
}

} // extern "C"
