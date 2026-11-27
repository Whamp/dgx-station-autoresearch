#include "ds_common.cuh"
#include "ds_kernels.h"

// -----------------------------------------------------------------------------
// SM103 Warp-Vectorized FP8 (32x32 UE8M0) GEMV/GEMM
// Each block computes WARPS_PER_BLOCK output rows for one batch row `m`.
// -----------------------------------------------------------------------------
static constexpr int WARPS_PER_BLOCK = 4;

__global__ void fp8_block32_gemm_bf16_kernel(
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
    int row_m = blockIdx.y;
    if (row_n >= n || row_m >= m) return;

    int k_blocks = k >> 5; // K / 32
    const uint16_t* a_row = a_bf16 + static_cast<size_t>(row_m) * k;
    const uint8_t* b_row = b_fp8 + static_cast<size_t>(row_n) * k;
    const uint8_t* s_row = b_scale + static_cast<size_t>(row_n >> 5) * k_blocks;

    float acc = 0.0f;
    // Each lane processes full 32-element K blocks strided by 32 lanes
    for (int blk = lane; blk < k_blocks; blk += 32) {
        int k_base = blk << 5;
        float scale = ue8m0_to_f32(s_row[blk]);

        // Load 32 FP8 bytes as two uint4 (16B each)
        uint4 w0 = *reinterpret_cast<const uint4*>(b_row + k_base);
        uint4 w1 = *reinterpret_cast<const uint4*>(b_row + k_base + 16);
        const uint8_t* wb0 = reinterpret_cast<const uint8_t*>(&w0);
        const uint8_t* wb1 = reinterpret_cast<const uint8_t*>(&w1);

        // Load 32 BF16 activations
        const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(a_row + k_base);

        float blk_acc = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float2 av = __bfloat1622float2(a2[i]);
            blk_acc = fmaf(av.x, fp8_e4m3_to_f32(wb0[i * 2]), blk_acc);
            blk_acc = fmaf(av.y, fp8_e4m3_to_f32(wb0[i * 2 + 1]), blk_acc);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float2 av = __bfloat1622float2(a2[8 + i]);
            blk_acc = fmaf(av.x, fp8_e4m3_to_f32(wb1[i * 2]), blk_acc);
            blk_acc = fmaf(av.y, fp8_e4m3_to_f32(wb1[i * 2 + 1]), blk_acc);
        }
        acc = fmaf(blk_acc, scale, acc);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        c_bf16[static_cast<size_t>(row_m) * n + row_n] = f32_to_bf16(acc);
    }
}

// -----------------------------------------------------------------------------
// SM103 Warp-Vectorized MXFP4 (1x32 UE8M0) Expert GEMV/GEMM
//
// 1 uint4 load = 16 bytes = 32 packed FP4 E2M1 weights = 1 complete UE8M0 block!
// Works seamlessly on GB300 HBM3e AND Grace LPDDR5x NVLink-C2C UVA pointers.
// -----------------------------------------------------------------------------
__global__ void mxfp4_gemm_bf16_kernel(
    const uint16_t* __restrict__ a_bf16,
    const uint8_t* __restrict__ b_fp4,   // [N, K/2]
    const uint8_t* __restrict__ b_scale, // [N, K/32]
    uint16_t* __restrict__ c_bf16,
    int m,
    int n,
    int k) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_n = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    int row_m = blockIdx.y;
    if (row_n >= n || row_m >= m) return;

    int k_blocks = k >> 5; // K / 32
    int k_half = k >> 1;   // K / 2
    const uint16_t* a_row = a_bf16 + static_cast<size_t>(row_m) * k;
    const uint8_t* b_row = b_fp4 + static_cast<size_t>(row_n) * k_half;
    const uint8_t* s_row = b_scale + static_cast<size_t>(row_n) * k_blocks;

    float acc = 0.0f;
    for (int blk = lane; blk < k_blocks; blk += 32) {
        float scale = ue8m0_to_f32(s_row[blk]);
        // Single 128-bit load: 16 bytes = 32 FP4 weights
        uint4 packed = *reinterpret_cast<const uint4*>(b_row + (blk << 4));
        const uint8_t* pb = reinterpret_cast<const uint8_t*>(&packed);
        const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(a_row + (blk << 5));

        float blk_acc = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            uint8_t byte = pb[i];
            float2 av = __bfloat1622float2(a2[i]);
            float w_lo = fp4_e2m1_to_f32(byte & 0x0Fu);
            float w_hi = fp4_e2m1_to_f32(byte >> 4);
            blk_acc = fmaf(av.x, w_lo, blk_acc);
            blk_acc = fmaf(av.y, w_hi, blk_acc);
        }
        acc = fmaf(blk_acc, scale, acc);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        c_bf16[static_cast<size_t>(row_m) * n + row_n] = f32_to_bf16(acc);
    }
}

// -----------------------------------------------------------------------------
// BF16 x BF16 -> F32 GEMV/GEMM (lm_head, gate, compressor, indexer)
// -----------------------------------------------------------------------------
__global__ void bf16_gemm_f32_kernel(
    const uint16_t* __restrict__ a_bf16,
    const uint16_t* __restrict__ b_bf16,
    float* __restrict__ c_f32,
    int m,
    int n,
    int k) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_n = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    int row_m = blockIdx.y;
    if (row_n >= n || row_m >= m) return;

    const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(a_bf16 + static_cast<size_t>(row_m) * k);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(b_bf16 + static_cast<size_t>(row_n) * k);
    int k2 = k >> 1;

    float acc = 0.0f;
    for (int i = lane; i < k2; i += 32) {
        float2 av = __bfloat1622float2(a2[i]);
        float2 bv = __bfloat1622float2(b2[i]);
        acc = fmaf(av.x, bv.x, acc);
        acc = fmaf(av.y, bv.y, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        c_f32[static_cast<size_t>(row_m) * n + row_n] = acc;
    }
}

// -----------------------------------------------------------------------------
// DeepSeek-V4.1 Grouped Block-Diagonal wo_a FP8 Projection
// o_bf16:     [M, o_groups, group_in_dim] (M, 8, 4096)
// wo_a_fp8:   [o_groups * o_lora_rank, group_in_dim] (8192, 4096)
// wo_a_scale: [(o_groups * o_lora_rank)/32, group_in_dim/32]
// out_bf16:   [M, o_groups * o_lora_rank] (M, 8192)
// -----------------------------------------------------------------------------
__global__ void grouped_wo_a_fp8_bf16_kernel(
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
    int row_m = blockIdx.y;
    if (row_n >= total_n || row_m >= m) return;

    int g = row_n / o_lora_rank;
    int k_blocks = group_in_dim >> 5;
    const uint16_t* a_row = o_bf16 + (static_cast<size_t>(row_m) * o_groups + g) * group_in_dim;
    const uint8_t* b_row = wo_a_fp8 + static_cast<size_t>(row_n) * group_in_dim;
    const uint8_t* s_row = wo_a_scale + static_cast<size_t>(row_n >> 5) * k_blocks;

    float acc = 0.0f;
    for (int blk = lane; blk < k_blocks; blk += 32) {
        int k_base = blk << 5;
        float scale = ue8m0_to_f32(s_row[blk]);
        uint4 w0 = *reinterpret_cast<const uint4*>(b_row + k_base);
        uint4 w1 = *reinterpret_cast<const uint4*>(b_row + k_base + 16);
        const uint8_t* wb0 = reinterpret_cast<const uint8_t*>(&w0);
        const uint8_t* wb1 = reinterpret_cast<const uint8_t*>(&w1);
        const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(a_row + k_base);

        float blk_acc = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float2 av = __bfloat1622float2(a2[i]);
            blk_acc = fmaf(av.x, fp8_e4m3_to_f32(wb0[i * 2]), blk_acc);
            blk_acc = fmaf(av.y, fp8_e4m3_to_f32(wb0[i * 2 + 1]), blk_acc);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float2 av = __bfloat1622float2(a2[8 + i]);
            blk_acc = fmaf(av.x, fp8_e4m3_to_f32(wb1[i * 2]), blk_acc);
            blk_acc = fmaf(av.y, fp8_e4m3_to_f32(wb1[i * 2 + 1]), blk_acc);
        }
        acc = fmaf(blk_acc, scale, acc);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        out_bf16[static_cast<size_t>(row_m) * total_n + row_n] = f32_to_bf16(acc);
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
    dim3 grid((n + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK, m);
    fp8_block32_gemm_bf16_kernel<<<grid, WARPS_PER_BLOCK * 32, 0, static_cast<cudaStream_t>(stream)>>>(
        a_bf16, b_fp8, b_scale, c_bf16, m, n, k);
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
    dim3 grid((n + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK, m);
    mxfp4_gemm_bf16_kernel<<<grid, WARPS_PER_BLOCK * 32, 0, static_cast<cudaStream_t>(stream)>>>(
        a_bf16, b_fp4, b_scale, c_bf16, m, n, k);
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
    dim3 grid((n + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK, m);
    bf16_gemm_f32_kernel<<<grid, WARPS_PER_BLOCK * 32, 0, static_cast<cudaStream_t>(stream)>>>(
        a_bf16, b_bf16, c_f32, m, n, k);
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
    dim3 grid((total_n + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK, m);
    grouped_wo_a_fp8_bf16_kernel<<<grid, WARPS_PER_BLOCK * 32, 0, static_cast<cudaStream_t>(stream)>>>(
        o_bf16, wo_a_fp8, wo_a_scale, out_bf16, m, o_groups, o_lora_rank, group_in_dim);
    return static_cast<int>(cudaGetLastError());
}

} // extern "C"
