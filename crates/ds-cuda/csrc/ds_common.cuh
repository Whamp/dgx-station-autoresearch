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

// DeepSeek-V4.1 reference rounding of attention state (inference/kernel.py in the
// Hugging Face release). model.py rounds three things before attention reads them:
//   compressed KV rows: fp4_act_quant(x, 16, scale_dtype=e4m3): E2M1 with an E4M3 scale per 16;
//   index keys and queries: fp4_act_quant(x, 32): E2M1 with a power-of-two (E8M0) scale per 32;
//   sliding-window KV: act_quant(x, 32, "ue8m0"): E4M3 with a power-of-two scale per 32.
// Each lane holds two consecutive values, and the lanes of one scale group are consecutive in
// the warp, so a butterfly over the group's lanes reduces its absolute maximum. Every lane of
// the warp must call these together. The archive builds with --use_fast_math, so divisions
// use __fdiv_rn to keep IEEE rounding; scales that are powers of two divide exactly anyway.

template <int GROUP_LANES>
__device__ __forceinline__ float ds_group_absmax(float2 v) {
    float m = fmaxf(fabsf(v.x), fabsf(v.y));
#pragma unroll
    for (int offset = 1; offset < GROUP_LANES; offset <<= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, offset));
    }
    return m;
}

// 2^ceil(log2(x)) for a positive normal x, computed from the bits as kernel.py's
// fast_round_scale does.
__device__ __forceinline__ float ds_pow2_ceil(float x) {
    const uint32_t bits = __float_as_uint(x);
    const uint32_t biased = ((bits >> 23) & 0xffu) + ((bits & 0x7fffffu) != 0u ? 1u : 0u);
    return __uint_as_float(biased << 23);
}

// E4M3 round-to-nearest-even with saturation, returned as a float.
__device__ __forceinline__ float ds_e4m3_round(float v) {
    const __nv_fp8_storage_t q = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(q, __NV_E4M3)));
}

// E2M1 code of v with round-to-nearest-even and saturation at +-6. Bit 3 is the sign; bits
// 0..2 index the magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6 (the PyTorch float4_e2m1fn encoding).
__device__ __forceinline__ uint32_t ds_e2m1_code(float v) {
    const float a = fminf(fabsf(v), 6.0f);
    uint32_t m;
    if (a < 2.0f) {
        m = static_cast<uint32_t>(rintf(a * 2.0f));        // steps of 0.5; rintf ties to even
    } else if (a < 4.0f) {
        m = static_cast<uint32_t>(rintf(a)) + 2u;          // 2, 3, 4
    } else {
        m = static_cast<uint32_t>(rintf(a * 0.5f)) + 4u;   // 4, 6
    }
    return m | (signbit(v) ? 8u : 0u);
}

__device__ __forceinline__ float ds_e2m1_value(uint32_t code) {
    const uint32_t m = code & 7u;
    // 0, 0.5, 1, 1.5 below code 4; then 2, 3, 4, 6.
    const float mag = m < 4u ? 0.5f * static_cast<float>(m)
                             : static_cast<float>(2u << ((m - 4u) >> 1)) * ((m & 1u) ? 1.5f : 1.0f);
    return (code & 8u) ? -mag : mag;
}

// Compressed KV: E2M1 with an E4M3 scale per 16 values (8 lanes). Training keeps even an
// all-zero group's scale nonzero, hence the 6 * 2^-9 floor.
__device__ __forceinline__ float ds_fp4_e4m3_scale_16(float2 v) {
    const float amax = fmaxf(ds_group_absmax<8>(v), 6.0f * 0x1p-9f);
    return ds_e4m3_round(__fdiv_rn(amax, 6.0f));
}

// Index keys and queries: E2M1 with a power-of-two scale per 32 values (16 lanes).
__device__ __forceinline__ float ds_fp4_e8m0_scale_32(float2 v) {
    const float amax = fmaxf(ds_group_absmax<16>(v), 6.0f * 0x1p-126f);
    return ds_pow2_ceil(__fmul_rn(amax, 1.0f / 6.0f));
}

// Sliding-window KV: E4M3 with a power-of-two scale per 32 values (16 lanes).
__device__ __forceinline__ float ds_fp8_e8m0_scale_32(float2 v) {
    const float amax = fmaxf(ds_group_absmax<16>(v), 1e-4f);
    return ds_pow2_ceil(__fmul_rn(amax, 1.0f / 448.0f));
}

__device__ __forceinline__ float2 ds_round_fp4_pair(float2 v, float scale) {
    return make_float2(
        __fmul_rn(ds_e2m1_value(ds_e2m1_code(__fdiv_rn(v.x, scale))), scale),
        __fmul_rn(ds_e2m1_value(ds_e2m1_code(__fdiv_rn(v.y, scale))), scale));
}

__device__ __forceinline__ float2 ds_round_fp8_pair(float2 v, float scale) {
    const float lo = fminf(fmaxf(__fdiv_rn(v.x, scale), -448.0f), 448.0f);
    const float hi = fminf(fmaxf(__fdiv_rn(v.y, scale), -448.0f), 448.0f);
    return make_float2(__fmul_rn(ds_e4m3_round(lo), scale), __fmul_rn(ds_e4m3_round(hi), scale));
}

// The rounded values below are exact in BF16, so the BF16 store after them adds no rounding.
__device__ __forceinline__ __nv_bfloat162 ds_reference_round_compressed_kv(__nv_bfloat162 v) {
    const float2 f = __bfloat1622float2(v);
    return __float22bfloat162_rn(ds_round_fp4_pair(f, ds_fp4_e4m3_scale_16(f)));
}

__device__ __forceinline__ __nv_bfloat162 ds_reference_round_index(__nv_bfloat162 v) {
    const float2 f = __bfloat1622float2(v);
    return __float22bfloat162_rn(ds_round_fp4_pair(f, ds_fp4_e8m0_scale_32(f)));
}

__device__ __forceinline__ __nv_bfloat162 ds_reference_round_window(__nv_bfloat162 v) {
    const float2 f = __bfloat1622float2(v);
    return __float22bfloat162_rn(ds_round_fp8_pair(f, ds_fp8_e8m0_scale_32(f)));
}

// Packed reference rows (DS_GGUF_KV_FORMAT=packed). A compressed KV row is 256 code bytes then
// 32 E4M3 scale bytes, one per 16 values (288 bytes, 16-byte aligned). An index key row is 64
// code bytes then 4 E8M0 scale bytes, one per 32 values (68 bytes, 4-byte aligned). Code byte j
// holds value 2j in its low nibble and value 2j + 1 in its high nibble. Decoding multiplies an
// E2M1 value by its scale, which is exact in BF16, so a packed row decodes to the same BF16 bits
// that the reference-bf16 format stores.
static constexpr int DS_PACKED_KV_ROW_BYTES = 288;
static constexpr int DS_PACKED_KV_ROW_WORDS = DS_PACKED_KV_ROW_BYTES / 2;
static constexpr int DS_PACKED_KV_SCALES = 256;
static constexpr int DS_PACKED_INDEX_ROW_BYTES = 68;
static constexpr int DS_PACKED_INDEX_ROW_WORDS = DS_PACKED_INDEX_ROW_BYTES / 2;
static constexpr int DS_PACKED_INDEX_SCALES = 64;

__device__ __forceinline__ float ds_e4m3_byte_to_f32(uint8_t bits) {
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(bits, __NV_E4M3)));
}

__device__ __forceinline__ uint8_t ds_e4m3_byte(float exact_value) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(exact_value, __NV_SATFINITE, __NV_E4M3));
}

// Two E2M1 codes (one byte) times a scale, as a BF16 pair (low half = low nibble).
__device__ __forceinline__ uint32_t ds_decode_fp4x2_bf16(uint32_t byte, float scale) {
    const uint32_t bits = fp4x2_to_16bit_pair<true>(static_cast<uint8_t>(byte));
    const float lo = __uint_as_float(bits << 16);
    const float hi = __uint_as_float(bits & 0xffff0000u);
    const __nv_bfloat162 v = __floats2bfloat162_rn(__fmul_rn(lo, scale), __fmul_rn(hi, scale));
    return *reinterpret_cast<const uint32_t*>(&v);
}

// Eight E2M1 codes (four code bytes) times one scale, as eight BF16 values.
__device__ __forceinline__ uint4 ds_decode_fp4x8_bf16(uint32_t codes, float scale) {
    return make_uint4(
        ds_decode_fp4x2_bf16(codes & 0xffu, scale),
        ds_decode_fp4x2_bf16((codes >> 8) & 0xffu, scale),
        ds_decode_fp4x2_bf16((codes >> 16) & 0xffu, scale),
        ds_decode_fp4x2_bf16(codes >> 24, scale));
}

// BF16 values 8 * chunk .. 8 * chunk + 7 of a packed compressed KV row (chunk 0..63).
__device__ __forceinline__ uint4 ds_packed_kv_chunk(const uint8_t* row, int chunk) {
    const uint32_t codes = __ldg(reinterpret_cast<const uint32_t*>(row) + chunk);
    return ds_decode_fp4x8_bf16(codes, ds_e4m3_byte_to_f32(__ldg(row + DS_PACKED_KV_SCALES + (chunk >> 1))));
}

// BF16 values 8 * chunk .. 8 * chunk + 7 of a packed index key row (chunk 0..15).
__device__ __forceinline__ uint4 ds_packed_index_chunk(const uint8_t* row, int chunk) {
    const uint32_t codes = __ldg(reinterpret_cast<const uint32_t*>(row) + chunk);
    return ds_decode_fp4x8_bf16(codes, ue8m0_to_f32(__ldg(row + DS_PACKED_INDEX_SCALES + (chunk >> 2))));
}

// BF16 values 2 * pair and 2 * pair + 1 of a packed index key row (pair 0..63).
__device__ __forceinline__ uint32_t ds_packed_index_pair(const uint8_t* row, int pair) {
    return ds_decode_fp4x2_bf16(__ldg(row + pair), ue8m0_to_f32(__ldg(row + DS_PACKED_INDEX_SCALES + (pair >> 4))));
}

static constexpr uint32_t DS_INVALID_TOKEN_ID = 0xFFFFFFFFu;

__device__ __forceinline__ bool ds_argmax_better(
    float cand_v, uint32_t cand_i, float cur_v, uint32_t cur_i) {
    if (cand_i == DS_INVALID_TOKEN_ID || !isfinite(cand_v)) return false;
    if (cur_i == DS_INVALID_TOKEN_ID) return true;
    return (cand_v > cur_v) || (cand_v == cur_v && cand_i < cur_i);
}
