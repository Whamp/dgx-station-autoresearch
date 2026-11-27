#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// Fast UE8M0 (float8_e8m0fnu) -> float via single integer shift
__device__ __forceinline__ float ue8m0_to_f32(uint8_t b) {
    if (b == 0xFF) return 0.0f;
    if (b == 0) return __uint_as_float(1u << 23) * 0.5f;
    return __uint_as_float(static_cast<uint32_t>(b) << 23);
}

// Fast FP8 E4M3FN -> float using CUDA 13.2 native intrinsic
__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
    __nv_fp8_e4m3 v;
    v.__x = b;
    return static_cast<float>(v);
}

// Fast FP4 E2M1FN nibble (0..15) -> float
// Encoding: bit3=sign, bits2..1=exp (bias 1), bit0=mantissa
// Magnitude table: 0, 0.5, 1, 1.5, 2, 3, 4, 6
__device__ __forceinline__ float fp4_e2m1_to_f32(uint8_t nibble) {
    static constexpr float LUT[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return LUT[nibble & 0xF];
}

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    __nv_bfloat16 v = *reinterpret_cast<const __nv_bfloat16*>(&bits);
    return __bfloat162float(v);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    __nv_bfloat16 v = __float2bfloat16(f);
    return *reinterpret_cast<const uint16_t*>(&v);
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
