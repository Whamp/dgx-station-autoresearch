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
    const uint16_t* __restrict__ weight,
    uint16_t* __restrict__ y,
    int dim,
    float eps) {
    int row = blockIdx.x;
    const uint16_t* xr = x + static_cast<size_t>(row) * dim;
    uint16_t* yr = y + static_cast<size_t>(row) * dim;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = bf16_to_f32(xr[i]);
        sum_sq += v * v;
    }

    // Block reduction across warps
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
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = bf16_to_f32(xr[i]) * inv_rms * bf16_to_f32(weight[i]);
        yr[i] = f32_to_bf16(v);
    }
}

// Fused Hyper-Connections projection + 20-iter Sinkhorn-Knopp for hc_mult == 4 (mix_hc == 24).
// One block per token; 256 threads compute mean(x^2) and the 24 dot products in parallel,
// then warp 0 executes the 4x4 Sinkhorn iterations in registers.
__global__ void hc_mixes_sinkhorn_kernel(
    const uint16_t* __restrict__ x_hc, // [N, hc_dim] where hc_dim = hc_mult * dim (20480)
    const float* __restrict__ hc_fn,   // [24, 20480]
    const float* __restrict__ hc_scale,// [3]
    const float* __restrict__ hc_base, // [24]
    float* __restrict__ out_pre,       // [N, 4]
    float* __restrict__ out_post,      // [N, 4]
    float* __restrict__ out_comb,      // [N, 4, 4]
    int hc_dim,
    int hc_mult,
    int sinkhorn_iters,
    float norm_eps,
    float hc_eps) {
    int tok = blockIdx.x;
    int mix_hc = (2 + hc_mult) * hc_mult; // 24
    const uint16_t* xt = x_hc + static_cast<size_t>(tok) * hc_dim;

    __shared__ float s_warp[32];
    __shared__ float s_rsqrt;
    __shared__ float s_mixes[32];

    // Step 1: rsqrt(mean(x^2) + norm_eps)
    float sq = 0.0f;
    for (int i = threadIdx.x; i < hc_dim; i += blockDim.x) {
        float v = bf16_to_f32(xt[i]);
        sq += v * v;
    }
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    sq = warp_reduce_sum(sq);
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();
    int n_warps = blockDim.x >> 5;
    if (warp == 0) {
        float tot = (lane < n_warps) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) {
            s_rsqrt = rsqrtf(tot / static_cast<float>(hc_dim) + norm_eps);
        }
    }
    __syncthreads();

    // Step 2: 24 dot products: each warp computes rows strided by n_warps
    float rsqrt_val = s_rsqrt;
    for (int row = warp; row < mix_hc; row += n_warps) {
        const float* fn_row = hc_fn + static_cast<size_t>(row) * hc_dim;
        float acc = 0.0f;
        for (int i = lane; i < hc_dim; i += 32) {
            acc += bf16_to_f32(xt[i]) * fn_row[i];
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            s_mixes[row] = acc * rsqrt_val;
        }
    }
    __syncthreads();

    // Step 3: Sinkhorn-Knopp in thread 0 (tiny 4x4 matrix -> 16 floats in registers!)
    if (threadIdx.x == 0) {
        float sc0 = hc_scale[0];
        float sc1 = hc_scale[1];
        float sc2 = hc_scale[2];

        float* pre_dst = out_pre + static_cast<size_t>(tok) * hc_mult;
        float* post_dst = out_post + static_cast<size_t>(tok) * hc_mult;
        float* comb_dst = out_comb + static_cast<size_t>(tok) * hc_mult * hc_mult;

        for (int j = 0; j < hc_mult; ++j) {
            float p = s_mixes[j] * sc0 + hc_base[j];
            pre_dst[j] = 1.0f / (1.0f + expf(-p)) + hc_eps;
            float q = s_mixes[j + hc_mult] * sc1 + hc_base[j + hc_mult];
            post_dst[j] = 2.0f / (1.0f + expf(-q));
        }

        float comb[4][4];
        for (int j = 0; j < hc_mult; ++j) {
            float rmax = -1e30f;
            for (int k = 0; k < hc_mult; ++k) {
                int idx = 2 * hc_mult + j * hc_mult + k;
                float v = s_mixes[idx] * sc2 + hc_base[idx];
                comb[j][k] = v;
                rmax = fmaxf(rmax, v);
            }
            float rsum = 0.0f;
            for (int k = 0; k < hc_mult; ++k) {
                comb[j][k] = expf(comb[j][k] - rmax);
                rsum += comb[j][k];
            }
            for (int k = 0; k < hc_mult; ++k) {
                comb[j][k] = comb[j][k] / rsum + hc_eps;
            }
        }

        // First column normalization
        for (int k = 0; k < hc_mult; ++k) {
            float csum = 0.0f;
            for (int j = 0; j < hc_mult; ++j) csum += comb[j][k];
            float inv = 1.0f / (csum + hc_eps);
            for (int j = 0; j < hc_mult; ++j) comb[j][k] *= inv;
        }

        // Remaining (sinkhorn_iters - 1) row + col normalizations
        for (int it = 1; it < sinkhorn_iters; ++it) {
            for (int j = 0; j < hc_mult; ++j) {
                float rsum = 0.0f;
                for (int k = 0; k < hc_mult; ++k) rsum += comb[j][k];
                float inv = 1.0f / (rsum + hc_eps);
                for (int k = 0; k < hc_mult; ++k) comb[j][k] *= inv;
            }
            for (int k = 0; k < hc_mult; ++k) {
                float csum = 0.0f;
                for (int j = 0; j < hc_mult; ++j) csum += comb[j][k];
                float inv = 1.0f / (csum + hc_eps);
                for (int j = 0; j < hc_mult; ++j) comb[j][k] *= inv;
            }
        }

        for (int j = 0; j < hc_mult; ++j) {
            for (int k = 0; k < hc_mult; ++k) {
                comb_dst[j * hc_mult + k] = comb[j][k];
            }
        }
    }
}

__global__ void hc_pre_kernel(
    const uint16_t* __restrict__ x_hc,
    const float* __restrict__ pre_mix,
    uint16_t* __restrict__ out,
    int dim,
    int hc_mult) {
    int tok = blockIdx.x;
    const uint16_t* xt = x_hc + static_cast<size_t>(tok) * hc_mult * dim;
    const float* pm = pre_mix + static_cast<size_t>(tok) * hc_mult;
    uint16_t* dst = out + static_cast<size_t>(tok) * dim;

    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int c = 0; c < hc_mult; ++c) {
            acc += pm[c] * bf16_to_f32(xt[c * dim + d]);
        }
        dst[d] = f32_to_bf16(acc);
    }
}

__global__ void hc_post_kernel(
    const uint16_t* __restrict__ sub_out,
    const uint16_t* __restrict__ residual,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    uint16_t* __restrict__ out_hc,
    int dim,
    int hc_mult) {
    int tok = blockIdx.x;
    const uint16_t* st = sub_out + static_cast<size_t>(tok) * dim;
    const uint16_t* rt = residual + static_cast<size_t>(tok) * hc_mult * dim;
    const float* post = post_mix + static_cast<size_t>(tok) * hc_mult;
    const float* comb = comb_mix + static_cast<size_t>(tok) * hc_mult * hc_mult;
    uint16_t* dst = out_hc + static_cast<size_t>(tok) * hc_mult * dim;

    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float sv = bf16_to_f32(st[d]);
        float rv[4];
        for (int c = 0; c < hc_mult; ++c) {
            rv[c] = bf16_to_f32(rt[c * dim + d]);
        }
        for (int k = 0; k < hc_mult; ++k) {
            float acc = post[k] * sv;
            for (int c = 0; c < hc_mult; ++c) {
                // comb[c, k] * residual[c, d] summed over c (dim=2 in model.py)
                acc += comb[c * hc_mult + k] * rv[c];
            }
            dst[k * dim + d] = f32_to_bf16(acc);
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

int ds_rmsnorm_bf16(
    const uint16_t* x,
    const uint16_t* weight,
    uint16_t* y,
    int n_rows,
    int dim,
    float eps,
    ds_stream_t stream) {
    if (n_rows <= 0) return 0;
    int threads = (dim >= 1024) ? 256 : 128;
    rmsnorm_bf16_kernel<<<n_rows, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        x, weight, y, dim, eps);
    return static_cast<int>(cudaGetLastError());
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
    hc_mixes_sinkhorn_kernel<<<n_tokens, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x_hc, hc_fn, hc_scale, hc_base, out_pre, out_post, out_comb,
        dim * hc_mult, hc_mult, sinkhorn_iters, norm_eps, hc_eps);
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
    hc_pre_kernel<<<n_tokens, 256, 0, static_cast<cudaStream_t>(stream)>>>(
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
    hc_post_kernel<<<n_tokens, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        sub_out, residual, post_mix, comb_mix, out_hc, dim, hc_mult);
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

} // extern "C"
