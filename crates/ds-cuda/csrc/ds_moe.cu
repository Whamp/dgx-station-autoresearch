#include "ds_common.cuh"
#include "ds_kernels.h"

__device__ __forceinline__ float sqrt_softplus(float x) {
    // Numerically stable softplus(x) = log(1 + exp(x))
    float sp = (x > 20.0f) ? x : log1pf(expf(x));
    return sqrtf(fmaxf(sp, 0.0f));
}

// One block per token (384 or 128 experts -> fits easily in shared mem).
__global__ void moe_gate_topk_kernel(
    const float* __restrict__ logits_f32,
    const float* __restrict__ bias_f32,
    float* __restrict__ out_weights,
    int32_t* __restrict__ out_indices,
    int n_experts,
    int topk,
    float route_scale) {
    int tok = blockIdx.x;
    const float* row = logits_f32 + static_cast<size_t>(tok) * n_experts;

    __shared__ float s_scores[512];
    __shared__ float s_biased[512];

    for (int e = threadIdx.x; e < n_experts; e += blockDim.x) {
        float sc = sqrt_softplus(row[e]);
        s_scores[e] = sc;
        s_biased[e] = sc + bias_f32[e];
    }
    __syncthreads();

    // Thread 0 selects top-k (k=6 or k=3 over 384 or 128 experts -> ~2000 comparisons in SMEM, <2 us)
    if (threadIdx.x == 0) {
        int32_t chosen_idx[8];
        float chosen_w[8];
        float sum_w = 0.0f;

        for (int k = 0; k < topk; ++k) {
            int best_e = 0;
            float best_val = -1e30f;
            for (int e = 0; e < n_experts; ++e) {
                float v = s_biased[e];
                if (v > best_val) {
                    best_val = v;
                    best_e = e;
                }
            }
            s_biased[best_e] = -1e30f; // mask out
            chosen_idx[k] = best_e;
            chosen_w[k] = s_scores[best_e];
            sum_w += chosen_w[k];
        }

        float inv = (topk > 1) ? (route_scale / (sum_w + 1e-20f)) : route_scale;
        int32_t* dst_idx = out_indices + static_cast<size_t>(tok) * topk;
        float* dst_w = out_weights + static_cast<size_t>(tok) * topk;
        for (int k = 0; k < topk; ++k) {
            dst_idx[k] = chosen_idx[k];
            dst_w[k] = chosen_w[k] * inv;
        }
    }
}

__global__ void swiglu_clamped_bf16_kernel(
    const uint16_t* __restrict__ gate_bf16,
    const uint16_t* __restrict__ up_bf16,
    const float* __restrict__ row_weight,
    uint16_t* __restrict__ out_bf16,
    int m,
    int inter_dim,
    float swiglu_limit) {
    int total = m * inter_dim;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int row = idx / inter_dim;
    float g = bf16_to_f32(gate_bf16[idx]);
    float u = bf16_to_f32(up_bf16[idx]);
    if (swiglu_limit > 0.0f) {
        g = fminf(g, swiglu_limit);
        u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
    }
    float silu_g = g / (1.0f + expf(-g));
    float val = silu_g * u;
    if (row_weight != nullptr) {
        val *= row_weight[row];
    }
    out_bf16[idx] = f32_to_bf16(val);
}

__global__ void bf16_add_inplace_kernel(
    uint16_t* __restrict__ dst,
    const uint16_t* __restrict__ src,
    int n_elems) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elems) return;
    dst[idx] = f32_to_bf16(bf16_to_f32(dst[idx]) + bf16_to_f32(src[idx]));
}

__global__ void argmax_f32_kernel(
    const float* __restrict__ logits,
    uint32_t* __restrict__ out_ids,
    int vocab) {
    int row = blockIdx.x;
    const float* r = logits + static_cast<size_t>(row) * vocab;

    float best_v = -1e30f;
    uint32_t best_i = 0;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        float v = r[i];
        if (v > best_v) {
            best_v = v;
            best_i = static_cast<uint32_t>(i);
        }
    }

    __shared__ float s_val[256];
    __shared__ uint32_t s_idx[256];
    s_val[threadIdx.x] = best_v;
    s_idx[threadIdx.x] = best_i;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            if (s_val[threadIdx.x + stride] > s_val[threadIdx.x]) {
                s_val[threadIdx.x] = s_val[threadIdx.x + stride];
                s_idx[threadIdx.x] = s_idx[threadIdx.x + stride];
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        out_ids[row] = s_idx[0];
    }
}

extern "C" {

int ds_moe_gate_topk(
    const float* logits_f32,
    const float* bias_f32,
    float* out_weights,
    int32_t* out_indices,
    int m,
    int n_experts,
    int topk,
    float route_scale,
    ds_stream_t stream) {
    if (m <= 0) return 0;
    moe_gate_topk_kernel<<<m, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        logits_f32, bias_f32, out_weights, out_indices, n_experts, topk, route_scale);
    return static_cast<int>(cudaGetLastError());
}

int ds_swiglu_clamped_bf16(
    const uint16_t* gate_bf16,
    const uint16_t* up_bf16,
    const float* row_weight,
    uint16_t* out_bf16,
    int m,
    int inter_dim,
    float swiglu_limit,
    ds_stream_t stream) {
    int total = m * inter_dim;
    if (total <= 0) return 0;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    swiglu_clamped_bf16_kernel<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        gate_bf16, up_bf16, row_weight, out_bf16, m, inter_dim, swiglu_limit);
    return static_cast<int>(cudaGetLastError());
}

int ds_bf16_add_inplace(
    uint16_t* dst,
    const uint16_t* src,
    int n_elems,
    ds_stream_t stream) {
    if (n_elems <= 0) return 0;
    int threads = 256;
    int blocks = (n_elems + threads - 1) / threads;
    bf16_add_inplace_kernel<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        dst, src, n_elems);
    return static_cast<int>(cudaGetLastError());
}

int ds_argmax_f32(
    const float* logits,
    uint32_t* out_ids,
    int m,
    int vocab,
    ds_stream_t stream) {
    if (m <= 0) return 0;
    argmax_f32_kernel<<<m, 256, 0, static_cast<cudaStream_t>(stream)>>>(logits, out_ids, vocab);
    return static_cast<int>(cudaGetLastError());
}

} // extern "C"
