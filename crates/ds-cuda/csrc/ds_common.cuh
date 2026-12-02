#pragma once

#include "ds_kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <mutex>
#include <stdint.h>

// Legacy scratch buffers have a fixed size and are shared only on the owning GPU.
// Callers using the same scratch on one GPU must order their work on its streams.
template <typename T, bool ZeroInitialize = false>
class DsDeviceWorkspace {
    std::mutex mutex;
    T* buffers[DS_RIG_GPU_COUNT] = {};

public:
    cudaError_t get(size_t count, T** out) {
        int device;
        cudaError_t status = cudaGetDevice(&device);
        if (status != cudaSuccess) return status;
        if (device < 0 || device >= DS_RIG_GPU_COUNT) return cudaErrorInvalidDevice;
        std::lock_guard lock(mutex);
        if (!buffers[device]) {
            const size_t bytes = count * sizeof(T);
            T* buffer = nullptr;
            status = cudaMalloc(&buffer, bytes);
            if (status != cudaSuccess) return status;
            if constexpr (ZeroInitialize) {
                status = cudaMemset(buffer, 0, bytes);
                if (status == cudaSuccess) status = cudaStreamSynchronize(nullptr);
                if (status != cudaSuccess) {
                    cudaFree(buffer);
                    return status;
                }
            }
            buffers[device] = buffer;
        }
        *out = buffers[device];
        return cudaSuccess;
    }
};

// Fast UE8M0 (float8_e8m0fnu) -> float via single integer shift
__device__ __forceinline__ float ue8m0_to_f32(uint8_t b) {
    if (b == 0xFF) return 0.0f;
    if (b == 0) return __uint_as_float(1u << 22);
    return __uint_as_float(static_cast<uint32_t>(b) << 23);
}

// Upper bytes of IEEE half or BF16 for E2M1 magnitudes 0, .5, 1, 1.5, 2, 3, 4, 6.
// Byte permutation keeps the table in immediate operands. Apply each nibble's sign afterward.
template <bool BF16>
__device__ __forceinline__ uint32_t fp4x2_to_16bit_pair(uint8_t packed) {
    const uint32_t selectors = packed & 0x77u;
    const uint32_t magnitudes = BF16
        ? __byte_perm(0x3f3f3f00u, 0x40404040u, selectors)
        : __byte_perm(0x3e3c3800u, 0x46444240u, selectors);
    const uint32_t signs = ((packed & 0x08u) << 12) | ((packed & 0x80u) << 24);
    if constexpr (BF16) {
        const uint32_t fractions = __byte_perm(0xc0800000u, 0xc0804000u, selectors);
        return ((magnitudes & 0xffu) << 8) | ((magnitudes & 0xff00u) << 16)
            | (fractions & 0xffu) | ((fractions & 0xff00u) << 8) | signs;
    }
    return ((magnitudes & 0xffu) << 8) | ((magnitudes & 0xff00u) << 16) | signs;
}

// Low nibble -> .x (even k), high nibble -> .y (odd k), matching PyTorch float4_e2m1fn_x2.
__device__ __forceinline__ __half2 fp4x2_to_half2(uint8_t packed) {
    uint32_t bits = fp4x2_to_16bit_pair<false>(packed);
    return __half2(__half2_raw{static_cast<uint16_t>(bits), static_cast<uint16_t>(bits >> 16)});
}

__device__ __forceinline__ float2 fp4x2_e2m1_to_float2(uint8_t packed) {
    return __half22float2(fp4x2_to_half2(packed));
}

__device__ __forceinline__ uint16_t e4m3fn_to_half_bits(uint8_t bits) {
    const unsigned magnitude = bits & 0x7fu;
    const unsigned sign = (bits & 0x80u) << 8;
    const unsigned normal = 0x2000u + (magnitude << 7);
    // Upper bytes of half encodings for 0, 1, ..., 7 times 2^-9.
    const unsigned subnormal = (__byte_perm(0x1e1c1800u, 0x23222120u, magnitude & 7u) & 0xffu) << 8;
    return magnitude == 0x7f ? 0 : sign | (magnitude < 8 ? subnormal : normal);
}

__device__ __forceinline__ __half2 fp8x2_to_half2(uint16_t packed) {
    return __half2(__half2_raw{
        e4m3fn_to_half_bits(static_cast<uint8_t>(packed)),
        e4m3fn_to_half_bits(static_cast<uint8_t>(packed >> 8)),
    });
}

__device__ __forceinline__ float2 fp8x2_e4m3_to_float2(uint16_t packed) {
    return __half22float2(fp8x2_to_half2(packed));
}

__device__ __forceinline__ float2 fma_float2(float2 a, float2 b, float2 c) {
    return make_float2(__fmaf_rn(a.x, b.x, c.x), __fmaf_rn(a.y, b.y, c.y));
}

__device__ __forceinline__ float2 mul_float2(float2 a, float2 b) {
    return make_float2(__fmul_rn(a.x, b.x), __fmul_rn(a.y, b.y));
}

__device__ __forceinline__ float2 add_float2(float2 a, float2 b) {
    return make_float2(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y));
}

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    __nv_bfloat16 v = *reinterpret_cast<const __nv_bfloat16*>(&bits);
    return __bfloat162float(v);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    __nv_bfloat16 v = __float2bfloat16(f);
    return *reinterpret_cast<const uint16_t*>(&v);
}

__device__ __forceinline__ float round_to_bf16(float value) {
    return bf16_to_f32(f32_to_bf16(value));
}

// Preserve the activation boundary after SiLU in the AngelSpec BF16 reference.
__device__ __forceinline__ uint16_t dfly2_swiglu(float gate, float up, float limit) {
    gate = round_to_bf16(gate);
    up = round_to_bf16(up);
    if (limit > 0.0f) {
        gate = fminf(gate, limit);
        up = fminf(fmaxf(up, -limit), limit);
    }
    return f32_to_bf16(round_to_bf16(gate / (1.0f + expf(-gate))) * up);
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xFFFFFFFFu, val, offset));
    }
    return val;
}

static constexpr uint32_t DS_INVALID_TOKEN_ID = 0xFFFFFFFFu;

__device__ __forceinline__ bool ds_argmax_better(
    float cand_v, uint32_t cand_i, float cur_v, uint32_t cur_i) {
    if (cand_i == DS_INVALID_TOKEN_ID || !isfinite(cand_v)) return false;
    if (cur_i == DS_INVALID_TOKEN_ID) return true;
    return (cand_v > cur_v) || (cand_v == cur_v && cand_i < cur_i);
}
