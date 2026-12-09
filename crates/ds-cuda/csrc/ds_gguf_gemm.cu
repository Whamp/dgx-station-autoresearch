#include "ds_common.cuh"
#include "ds_gguf_tables.cuh"

#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <tuple>
#include <limits.h>
#include <mma.h>
#include <type_traits>

namespace {

constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = 4;
constexpr int kThreads = kWarpSize * kWarpsPerBlock;
constexpr int kMaxGridY = 65535;
constexpr int kBatch = 8;
constexpr int kMaxStagedK = 8192;
constexpr int kMaxGroupedExperts = 384;
constexpr int kMaxGroupedRows = 4096;
constexpr int kMaxGroupedRoutes = kMaxGroupedRows * 8;
constexpr int kRuntimeFormat = -1;
constexpr int kTensorRows = 16;
constexpr int kTensorK = 256;
constexpr int kTensorMinRoutes = 4;
constexpr int kBf16PrefillMinRows = 64;

template <typename KernelFn>
inline void ensure_max_l1_carveout(KernelFn kernel) {
    static std::atomic<uint32_t> configured_mask{0};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) return;
    const uint32_t bit = 1u << static_cast<unsigned>(dev);
    if ((configured_mask.load(std::memory_order_relaxed) & bit) != 0u) return;
    (void)cudaFuncSetAttribute(
        kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxL1);
    configured_mask.fetch_or(bit, std::memory_order_relaxed);
}

bool gguf_exact_reference() {
    static const bool enabled = [] {
        const char* value = std::getenv("DS_GGUF_EXACT_REF");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

bool gguf_reordered_verify_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("DS_GGUF_REORDERED_VERIFY");
        return value && std::strcmp(value, "1") == 0;
    }();
    return !gguf_exact_reference() && enabled;
}

bool gguf_reordered_moe_verify_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("DS_GGUF_REORDERED_MOE_VERIFY");
        return value && std::strcmp(value, "1") == 0;
    }();
    return !gguf_exact_reference() && enabled;
}

bool gguf_reordered_grouped_verify_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("DS_GGUF_REORDERED_GROUPED_VERIFY");
        return value && std::strcmp(value, "1") == 0;
    }();
    return !gguf_exact_reference() && enabled;
}

template <DsGgufType Format>
constexpr int block_values = Format == DS_GGUF_Q8_0 || Format == DS_GGUF_MXFP4 ? 32 : 256;

template <DsGgufType Format>
constexpr int block_bytes = [] {
    constexpr int sizes[] = {34, 210, 176, 144, 50, 56, 66, 82, 98, 110, 17};
    return sizes[Format];
}();

// GGUF blocks are byte-packed. Even the 32-bit IQ fields can be unaligned.
__device__ __forceinline__ unsigned load_le16(const uint8_t* p) {
    return static_cast<unsigned>(p[0]) | (static_cast<unsigned>(p[1]) << 8);
}

__device__ __forceinline__ unsigned load_le32(const uint8_t* p) {
    return load_le16(p) | (load_le16(p + 2) << 16);
}

__device__ __forceinline__ float half_bits_to_float(unsigned bits) {
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ float load_f16(const uint8_t* p) {
    return half_bits_to_float(load_le16(p));
}

struct KQuantScales {
    float delta;
    float minimum;
};

__device__ __forceinline__ KQuantScales k_quant_scales(const uint8_t* block, int subblock) {
    const uint8_t* packed = block + 4;
    int scale, minimum;
    if (subblock < 4) {
        scale = packed[subblock] & 63;
        minimum = packed[subblock + 4] & 63;
    } else {
        scale = (packed[subblock + 4] & 15) | ((packed[subblock - 4] >> 6) << 4);
        minimum = (packed[subblock + 4] >> 4) | ((packed[subblock] >> 6) << 4);
    }
    return {load_f16(block) * scale, load_f16(block + 2) * minimum};
}

__device__ __forceinline__ float mxfp4_scale(unsigned exponent) {
    const unsigned scale_bits = exponent < 2 ? (0x00200000u << exponent) : ((exponent - 1) << 23);
    return __uint_as_float(scale_bits);
}

__device__ __forceinline__ float decode_mxfp4_quant(unsigned code) {
    // Packed E2M1 x 2 magnitudes {0, 1, 2, 3, 4, 6, 8, 12} in 4-bit nibbles: 0xC8643210.
    // Avoids lane-divergent __constant__ memory serialization on sm_86.
    const int mag = static_cast<int>((0xC8643210u >> ((code & 7u) * 4u)) & 15u);
    return static_cast<float>((code & 8u) ? -mag : mag);
}

__device__ __forceinline__ float decode_mxfp4(const uint8_t* block, int lane) {
    // Low nibbles encode values 0..15, high nibbles encode values 16..31.
    const unsigned code = (block[1 + (lane & 15)] >> (4 * (lane >> 4))) & 15u;
    const float quant = decode_mxfp4_quant(code);
    const float scale = mxfp4_scale(block[0]);
    // Keep the two subnormal E8M0 scales even when NVCC uses flush-to-zero.
    float value;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(value) : "f"(quant), "f"(scale));
    return value;
}

struct IqGrid {
    uint64_t codes;
    unsigned signs;
    float scale;
};

__device__ __forceinline__ IqGrid iq1_s_grid(unsigned d, unsigned low, unsigned header, int lane) {
    const unsigned index = low | (((header >> (3 * (lane & 3))) & 7) << 8);
    return {index, header >> 15, half_bits_to_float(d) * (2 * ((header >> 12) & 7) + 1)};
}

__device__ __forceinline__ IqGrid iq1_s_grid_from_word(unsigned word, int lane) {
    const unsigned d = __shfl_sync(0xffffffffu, word, 0);
    const unsigned qs = __shfl_sync(0xffffffffu, word, 1 + (lane >> 1));
    const unsigned header = __shfl_sync(0xffffffffu, word, 17 + (lane >> 2));
    return iq1_s_grid(d, (qs >> (8 * (lane & 1))) & 255, header, lane);
}

__device__ __forceinline__ uint16_t iq_ld_u16_cs(const uint8_t* p) {
    uint16_t v;
    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t iq_ld_u32_cs(const uint8_t* p) {
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

template <DsGgufType Format, bool Aligned>
__device__ __forceinline__ IqGrid decode_iq_grid(const uint8_t* block, int lane) {
    const int chunk = lane >> 2;
    const int group = lane & 3;
    if constexpr (Format == DS_GGUF_IQ1_S) {
        if constexpr (Aligned) {
            const unsigned word = lane < 25 ? iq_ld_u16_cs(block + 2 * lane) : 0;
            return iq1_s_grid_from_word(word, lane);
        } else {
            return iq1_s_grid(load_le16(block), block[2 + lane], load_le16(block + 34 + 2 * chunk), lane);
        }
    } else if constexpr (Format == DS_GGUF_IQ1_M) {
        unsigned header, low, scale0, scale1, scale2, scale3;
        if constexpr (Aligned) {
            // IQ1_M has 14 aligned words, or 28 halfwords if only the
            // underlying checkpoint slice has two-byte alignment.
            const bool word_aligned = reinterpret_cast<uintptr_t>(block) % 4 == 0;
            if (word_aligned) {
                const unsigned word = lane < 14 ? iq_ld_u32_cs(block + 4 * lane) : 0;
                low = (__shfl_sync(0xffffffffu, word, lane >> 2) >> (8 * (lane & 3))) & 255;
                header = __shfl_sync(0xffffffffu, word, 8 + (lane >> 3)) >> (4 * (lane & 7));
                const unsigned lo = __shfl_sync(0xffffffffu, word, 12);
                const unsigned hi = __shfl_sync(0xffffffffu, word, 13);
                scale0 = lo & 65535;
                scale1 = lo >> 16;
                scale2 = hi & 65535;
                scale3 = hi >> 16;
            } else {
                const unsigned word = lane < 28 ? iq_ld_u16_cs(block + 2 * lane) : 0;
                low = (__shfl_sync(0xffffffffu, word, lane >> 1) >> (8 * (lane & 1))) & 255;
                header = __shfl_sync(0xffffffffu, word, 16 + (lane >> 2)) >> (4 * (lane & 3));
                scale0 = __shfl_sync(0xffffffffu, word, 24);
                scale1 = __shfl_sync(0xffffffffu, word, 25);
                scale2 = __shfl_sync(0xffffffffu, word, 26);
                scale3 = __shfl_sync(0xffffffffu, word, 27);
            }
        } else {
            low = block[lane];
            header = block[32 + (lane >> 1)] >> (4 * (lane & 1));
            scale0 = load_le16(block + 48);
            scale1 = load_le16(block + 50);
            scale2 = load_le16(block + 52);
            scale3 = load_le16(block + 54);
        }
        header &= 15;
        const unsigned index = low | ((header & 7) << 8);
        const unsigned base_scale = (scale0 >> 12) | ((scale1 >> 8) & 0xf0) |
                                    ((scale2 >> 4) & 0xf00) | (scale3 & 0xf000);
        const unsigned quartile = lane >> 3;
        const unsigned scales = quartile < 2 ? (quartile == 0 ? scale0 : scale1) :
                                              (quartile == 2 ? scale2 : scale3);
        const unsigned subscale = (scales >> (3 * ((lane >> 1) & 3))) & 7;
        return {index, header >> 3, half_bits_to_float(base_scale) * (2 * subscale + 1)};
    } else if constexpr (Format == DS_GGUF_IQ2_XXS) {
        unsigned index, aux, delta;
        if constexpr (Aligned) {
            const unsigned word = iq_ld_u16_cs(block + 2 * lane);
            const unsigned last = lane == 0 ? iq_ld_u16_cs(block + 64) : 0;
            const unsigned indices = __shfl_sync(0xffffffffu, word, 1 + 4 * chunk + (group >> 1));
            index = (indices >> (8 * (group & 1))) & 255;
            const unsigned aux_lo = __shfl_sync(0xffffffffu, word, 3 + 4 * chunk);
            const unsigned aux_hi = __shfl_sync(0xffffffffu, word, (4 + 4 * chunk) & 31);
            const unsigned last_word = __shfl_sync(0xffffffffu, last, 0);
            aux = aux_lo | ((chunk == 7 ? last_word : aux_hi) << 16);
            delta = __shfl_sync(0xffffffffu, word, 0);
        } else {
            const uint8_t* packed = block + 2 + 8 * chunk;
            index = packed[group];
            aux = load_le32(packed + 4);
            delta = load_le16(block);
        }
        return {iq2xxs_grid[index], ksigns_iq2xs[(aux >> (7 * group)) & 127],
                half_bits_to_float(delta) * (0.5f + (aux >> 28)) * 0.25f};
    } else if constexpr (Format == DS_GGUF_IQ2_S) {
        if constexpr (Aligned) {
            const unsigned w_lo = iq_ld_u16_cs(block + 2 * lane);
            const unsigned w_hi = (lane < 9) ? static_cast<unsigned>(iq_ld_u16_cs(block + 64 + 2 * lane)) : 0u;
            const unsigned d = __shfl_sync(0xffffffffu, w_lo, 0);
            const unsigned qs = (__shfl_sync(0xffffffffu, w_lo, 1 + (lane >> 1)) >> (8 * (lane & 1))) & 255u;
            const unsigned s_lo = __shfl_sync(0xffffffffu, w_lo, (lane < 30) ? (17 + (lane >> 1)) : 0);
            const unsigned s_hi = __shfl_sync(0xffffffffu, w_hi, 0);
            const unsigned signs = (((lane < 30) ? s_lo : s_hi) >> (8 * (lane & 1))) & 255u;
            const unsigned qh_b = (__shfl_sync(0xffffffffu, w_hi, 1 + (chunk >> 1)) >> (8 * (chunk & 1))) & 255u;
            const unsigned sc_b = (__shfl_sync(0xffffffffu, w_hi, 5 + (chunk >> 1)) >> (8 * (chunk & 1))) & 255u;
            const unsigned hi = (qh_b >> (2 * group)) & 3u;
            const unsigned subscale = (sc_b >> (4 * (group >> 1))) & 15u;
            return {iq2s_grid[qs | (hi << 8)], signs, half_bits_to_float(d) * (0.5f + subscale) * 0.25f};
        } else {
            const unsigned hi = (block[66 + chunk] >> (2 * group)) & 3;
            const unsigned index = block[2 + lane] | (hi << 8);
            const unsigned subscale = (block[74 + chunk] >> (4 * (group >> 1))) & 15;
            return {iq2s_grid[index], block[34 + lane], load_f16(block) * (0.5f + subscale) * 0.25f};
        }
    } else {
        unsigned index0, index1;
        uint32_t grid0, grid1;
        unsigned signs;
        float scale;
        if constexpr (Format == DS_GGUF_IQ3_XXS) {
            if constexpr (Aligned) {
                const unsigned qpair = iq_ld_u16_cs(block + 2 + 2 * lane);
                const unsigned meta = (lane < 17)
                    ? static_cast<unsigned>(iq_ld_u16_cs(block + (lane == 0 ? 0 : 64 + 2 * lane)))
                    : 0u;
                const unsigned d = __shfl_sync(0xffffffffu, meta, 0);
                const unsigned aux_lo = __shfl_sync(0xffffffffu, meta, 1 + 2 * chunk);
                const unsigned aux_hi = __shfl_sync(0xffffffffu, meta, 2 + 2 * chunk);
                const unsigned aux = aux_lo | (aux_hi << 16);
                index0 = qpair & 255u;
                index1 = qpair >> 8;
                grid0 = iq3xxs_grid[index0];
                grid1 = iq3xxs_grid[index1];
                signs = ksigns_iq2xs[(aux >> (7 * group)) & 127u];
                scale = half_bits_to_float(d) * (0.5f + (aux >> 28)) * 0.5f;
            } else {
                index0 = block[2 + 2 * lane];
                index1 = block[3 + 2 * lane];
                const unsigned aux = load_le32(block + 66 + 4 * chunk);
                grid0 = iq3xxs_grid[index0];
                grid1 = iq3xxs_grid[index1];
                signs = ksigns_iq2xs[(aux >> (7 * group)) & 127];
                scale = load_f16(block) * (0.5f + (aux >> 28)) * 0.5f;
            }
        } else {
            if constexpr (Aligned) {
                const unsigned qpair = iq_ld_u16_cs(block + 2 + 2 * lane);
                const unsigned meta = (lane < 23)
                    ? static_cast<unsigned>(iq_ld_u16_cs(block + (lane == 0 ? 0 : 64 + 2 * lane)))
                    : 0u;
                const unsigned d = __shfl_sync(0xffffffffu, meta, 0);
                const unsigned qh_b = (__shfl_sync(0xffffffffu, meta, 1 + (chunk >> 1)) >> (8 * (chunk & 1))) & 255u;
                const unsigned high = qh_b >> (2 * group);
                signs = (__shfl_sync(0xffffffffu, meta, 5 + (lane >> 1)) >> (8 * (lane & 1))) & 255u;
                const unsigned sc_b = (__shfl_sync(0xffffffffu, meta, 21 + (chunk >> 2)) >> (8 * ((chunk >> 1) & 1))) & 255u;
                const unsigned subscale = (sc_b >> (4 * (chunk & 1))) & 15u;
                index0 = qpair & 255u;
                index1 = qpair >> 8;
                grid0 = iq3s_grid[index0 | ((high & 1u) << 8)];
                grid1 = iq3s_grid[index1 | ((high & 2u) << 7)];
                scale = half_bits_to_float(d) * (2 * subscale + 1);
            } else {
                index0 = block[2 + 2 * lane];
                index1 = block[3 + 2 * lane];
                const unsigned high = block[66 + chunk] >> (2 * group);
                grid0 = iq3s_grid[index0 | ((high & 1) << 8)];
                grid1 = iq3s_grid[index1 | ((high & 2) << 7)];
                signs = block[74 + lane];
                const unsigned subscale = (block[106 + (chunk >> 1)] >> (4 * (chunk & 1))) & 15;
                scale = load_f16(block) * (2 * subscale + 1);
            }
        }
        return {static_cast<uint64_t>(grid0) | (static_cast<uint64_t>(grid1) << 32), signs, scale};
    }
}

// Q4_K and Q5_K put the two FP16 deltas and all eight scale pairs in
// the first 16 bytes of each aligned block.
__device__ __forceinline__ KQuantScales aligned_k_quant_scales(uint4 header, int subblock) {
    const int shift = 8 * (subblock & 3);
    const auto d = half_bits_to_float(header.x & 65535);
    const auto dmin = half_bits_to_float(header.x >> 16);
    if (subblock < 4) {
        return {d * ((header.y >> shift) & 63), dmin * ((header.z >> shift) & 63)};
    }
    const unsigned scale = ((header.w >> shift) & 15) | (((header.y >> (shift + 6)) & 3) << 4);
    const unsigned minimum = ((header.w >> (shift + 4)) & 15) | (((header.z >> (shift + 6)) & 3) << 4);
    return {d * scale, dmin * minimum};
}

__device__ __forceinline__ float unpack_iq_activation(uint4 values, int j) {
    const unsigned words[] = {values.x, values.y, values.z, values.w};
    const unsigned bits = words[j >> 1];
    return __uint_as_float((j & 1) ? bits & 0xffff0000u : bits << 16);
}

__device__ __forceinline__ uint4 load_iq1_dot_values(const IqGrid& grid) {
    const auto* packed = reinterpret_cast<const uint4*>(iq1_dot_lut.pairs[grid.signs][grid.codes]);
    return __ldg(packed);
}

// Share the native decoder between fused projections and standalone dequantization.
// IQ lanes each own a contiguous grid, while K-quant lanes follow the packed stripes.
template <DsGgufType Format, bool Aligned = false, typename Consume>
__device__ __forceinline__ void decode_lane(const uint8_t* block, int lane, Consume consume) {
    if constexpr (Format == DS_GGUF_Q8_0) {
        consume(lane, load_f16(block) * static_cast<int8_t>(block[2 + lane]));
    } else if constexpr (Format == DS_GGUF_MXFP4) {
        consume(lane, decode_mxfp4(block, lane));
    } else if constexpr (Format == DS_GGUF_Q6_K || Format == DS_GGUF_Q5_K || Format == DS_GGUF_Q4_K) {
        uint4 header;
        if constexpr (Aligned && Format != DS_GGUF_Q6_K) {
            header = __ldg(reinterpret_cast<const uint4*>(block));
        }
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            if constexpr (Format == DS_GGUF_Q6_K) {
                const unsigned low0 = block[64 * half + lane];
                const unsigned low1 = block[64 * half + 32 + lane];
                const unsigned high = block[128 + 32 * half + lane];
                const float delta = Aligned ?
                    half_bits_to_float(__ldg(reinterpret_cast<const uint16_t*>(block + 208))) :
                    load_f16(block + 208);
#pragma unroll
                for (int stripe = 0; stripe < 4; ++stripe) {
                    const int subblock = half * 4 + stripe;
                    const unsigned low = (stripe & 1) ? low1 : low0;
                    const int quant = ((low >> (4 * (stripe >> 1))) & 15) |
                                      (((high >> (2 * stripe)) & 3) << 4);
                    const int scale = static_cast<int8_t>(block[192 + 2 * subblock + (lane >> 4)]);
                    consume(32 * subblock + lane, __fmul_rn(__fmul_rn(delta, scale), quant - 32));
                }
            } else {
                constexpr int nibble_offset = Format == DS_GGUF_Q5_K ? 48 : 16;
                const unsigned high = Format == DS_GGUF_Q5_K ? block[16 + lane] : 0;
#pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    const unsigned low = block[nibble_offset + 32 * (2 * half + pair) + lane];
#pragma unroll
                    for (int nibble = 0; nibble < 2; ++nibble) {
                        const int subblock = 4 * half + 2 * pair + nibble;
                        const int quant = ((low >> (4 * nibble)) & 15) | (((high >> subblock) & 1) << 4);
                        const auto scales = Aligned ? aligned_k_quant_scales(header, subblock) :
                            k_quant_scales(block, subblock);
                        consume(32 * subblock + lane,
                                __fsub_rn(__fmul_rn(scales.delta, quant), scales.minimum));
                    }
                }
            }
        }
    } else {
        const IqGrid grid = decode_iq_grid<Format, Aligned>(block, lane);
        if constexpr (Format == DS_GGUF_IQ1_S || Format == DS_GGUF_IQ1_M) {
            const uint4 quants = load_iq1_dot_values(grid);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                consume(8 * lane + j, grid.scale * unpack_iq_activation(quants, j));
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int magnitude = (grid.codes >> (8 * j)) & 255;
                const float quant = (grid.signs >> j) & 1 ? -magnitude : magnitude;
                consume(8 * lane + j, grid.scale * quant);
            }
        }
    }
}

template <DsGgufType Format>
__device__ __forceinline__ const uint8_t* weight_row(const uint8_t* weights, int row, int k) {
    return weights + static_cast<size_t>(row) * (k / block_values<Format>) * block_bytes<Format>;
}

template <DsGgufType Format>
__device__ __forceinline__ int activation_index(int offset) {
    if constexpr (Format >= DS_GGUF_IQ1_S && Format <= DS_GGUF_IQ3_S) {
        // IQ lanes read eight consecutive values. Transpose each 256-value block
        // so reading the same grid element in all 32 lanes uses distinct banks.
        return (offset & ~255) | ((offset & 7) << 5) | ((offset & 255) >> 3);
    } else if constexpr (Format == DS_GGUF_Q4_K || Format == DS_GGUF_Q5_K) {
        return (offset & ~255) | ((offset & 3) << 6) | (offset & 32) |
               ((offset & 192) >> 3) | ((offset & 28) >> 2);
    } else if constexpr (Format == DS_GGUF_Q8_0) {
        return (offset & ~127) | ((offset & 3) << 5) | ((offset & 124) >> 2);
    } else if constexpr (Format == DS_GGUF_Q6_K) {
        return (offset & ~255) | ((offset & 3) << 6) | ((offset & 64) >> 1) |
               ((offset & 128) >> 3) | ((offset & 60) >> 2);
    } else {
        return offset;
    }
}

template <DsGgufType Format>
__device__ __forceinline__ void stage_activation(
    const uint16_t* input, float* staged, int k, float* subblock_sums = nullptr) {
    if constexpr (Format == DS_GGUF_Q4_K || Format == DS_GGUF_Q5_K) {
        if (subblock_sums) {
            // Four threads stage one 32-value sub-block and publish its sum.
            for (int first = threadIdx.x * 8; first < k; first += blockDim.x * 8) {
                float sum = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float value = bf16_to_f32(input[first + j]);
                    staged[activation_index<Format>(first + j)] = value;
                    sum += value;
                }
                sum += __shfl_xor_sync(__activemask(), sum, 1);
                sum += __shfl_xor_sync(__activemask(), sum, 2);
                if ((threadIdx.x & 3) == 0) subblock_sums[first / 32] = sum;
            }
            return;
        }
    }
    if (reinterpret_cast<uintptr_t>(input) % alignof(uint4) == 0) {
        for (int i = threadIdx.x; i < k / 8; i += blockDim.x) {
            const uint4 bits = reinterpret_cast<const uint4*>(input)[i];
            const unsigned pairs[] = {bits.x, bits.y, bits.z, bits.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                staged[activation_index<Format>(8 * i + 2 * j)] = __uint_as_float(pairs[j] << 16);
                staged[activation_index<Format>(8 * i + 2 * j + 1)] =
                    __uint_as_float(pairs[j] & 0xffff0000u);
            }
        }
    } else {
        for (int i = threadIdx.x; i < k; i += blockDim.x) {
            staged[activation_index<Format>(i)] = bf16_to_f32(input[i]);
        }
    }
}

template <DsGgufType Format, typename Activation>
__device__ __forceinline__ float read_activation(const Activation* input, int offset) {
    if constexpr (std::is_same_v<Activation, float>) {
        return input[activation_index<Format>(offset)];
    } else {
        return bf16_to_f32(input[offset]);
    }
}

template <DsGgufType Format>
__device__ __forceinline__ float gguf_fma(float x, float weight, float sum) {
    // Explicit RN FMA without FTZ preserves the low MXFP4 exponent encodings.
    if constexpr (Format == DS_GGUF_MXFP4) {
        asm("fma.rn.f32 %0, %1, %2, %0;" : "+f"(sum) : "f"(x), "f"(weight));
        return sum;
    } else {
        return __fmaf_rn(x, weight, sum);
    }
}

template <DsGgufType Format>
__device__ __forceinline__ float reduce_gguf_dot(float sum) {
    if constexpr (Format == DS_GGUF_MXFP4) {
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float peer = __shfl_down_sync(0xffffffffu, sum, offset);
            asm("add.rn.f32 %0, %0, %1;" : "+f"(sum) : "f"(peer));
        }
        return sum;
    } else {
        return warp_reduce_sum(sum);
    }
}

template <DsGgufType Format>
constexpr bool iq_format = Format >= DS_GGUF_IQ1_S && Format <= DS_GGUF_IQ3_S;

// Insert two unsigned bytes into FP16 mantissas. In this exponent range
// adjacent FP16 values are one apart, so the subtraction is exact.
template <unsigned Zero>
__device__ __forceinline__ float4 expand_quant_bytes(unsigned bytes) {
    constexpr unsigned mantissas = 0x00ff00ffu;
    constexpr unsigned exponent = 0x64006400u; // 1024 in each half
    constexpr unsigned bias = exponent + Zero * 0x00010001u;
    const auto as_half2 = [](unsigned bits) {
        return __halves2half2(__ushort_as_half(bits), __ushort_as_half(bits >> 16));
    };
    const __half2 zero = as_half2(bias);
    const float2 even = __half22float2(__hsub2(as_half2((bytes & mantissas) | exponent), zero));
    const float2 odd = __half22float2(__hsub2(as_half2(((bytes >> 8) & mantissas) | exponent), zero));
    return make_float4(even.x, odd.x, even.y, odd.y);
}

template <typename Read>
__device__ __forceinline__ float quant_dot4(float4 q, Read read, float sum = 0.0f) {
    sum = __fmaf_rn(read(0), q.x, sum);
    sum = __fmaf_rn(read(1), q.y, sum);
    sum = __fmaf_rn(read(2), q.z, sum);
    return __fmaf_rn(read(3), q.w, sum);
}

template <bool Reordered = false, typename Read>
__device__ __forceinline__ float accumulate_iq1_values(
    uint4 values, float scale, Read read, float sum) {
    float dot = 0.0f;
    if constexpr (Reordered) {
        float odd = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; j += 2) {
            dot = __fmaf_rn(read(j), unpack_iq_activation(values, j), dot);
            odd = __fmaf_rn(read(j + 1), unpack_iq_activation(values, j + 1), odd);
        }
        return __fmaf_rn(scale, dot + odd, sum);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        dot = __fmaf_rn(read(j), unpack_iq_activation(values, j), dot);
    }
    return __fmaf_rn(scale, dot, sum);
}

template <DsGgufType Format, bool Reordered = false, typename Read>
__device__ __forceinline__ float accumulate_iq_grid(const IqGrid& grid, Read read, float sum) {
    if constexpr (Format == DS_GGUF_IQ1_S || Format == DS_GGUF_IQ1_M) {
        return accumulate_iq1_values<Reordered>(load_iq1_dot_values(grid), grid.scale, read, sum);
    } else if constexpr (Format == DS_GGUF_IQ2_XXS) {
        float dot = 0.0f;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const float4 decoded = expand_quant_bytes<0>(grid.codes >> (32 * half));
            const float values[] = {decoded.x, decoded.y, decoded.z, decoded.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int index = 4 * half + j;
                const unsigned sign = ((grid.signs >> index) & 1u) << 31;
                const float quant = __uint_as_float(__float_as_uint(values[j]) ^ sign);
                dot = __fmaf_rn(read(index), quant, dot);
            }
        }
        return __fmaf_rn(grid.scale, dot, sum);
    } else {
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int magnitude = (grid.codes >> (8 * j)) & 255;
            const int quant = ((grid.signs >> j) & 1) ? -magnitude : magnitude;
            dot = __fmaf_rn(read(j), static_cast<float>(quant), dot);
        }
        return __fmaf_rn(grid.scale, dot, sum);
    }
}

template <bool Aligned>
__device__ __forceinline__ unsigned load_k_quant_word(const uint8_t* p) {
    if constexpr (Aligned) return __ldg(reinterpret_cast<const unsigned*>(p));
    return load_le32(p);
}

template <bool Aligned>
__device__ __forceinline__ unsigned load_packed_halfwords(const uint8_t* p) {
    if constexpr (Aligned) {
        // Q6_K has a 210-byte block stride, so alternate blocks may only
        // have halfword alignment even in a CUDA allocation.
        const auto* halfwords = reinterpret_cast<const uint16_t*>(p);
        return __ldg(halfwords) | (static_cast<unsigned>(__ldg(halfwords + 1)) << 16);
    }
    return load_le32(p);
}

struct GgufPackedActivation {
    const uint16_t* values;

    __device__ __forceinline__ float4 load4(int offset) const {
        const auto pair = __ldg(reinterpret_cast<const uint2*>(values + offset));
        return make_float4(__uint_as_float(pair.x << 16), __uint_as_float(pair.x & 0xffff0000u),
                           __uint_as_float(pair.y << 16), __uint_as_float(pair.y & 0xffff0000u));
    }
};

template <int Batch>
struct BatchedPackedActivation {
    const uint16_t* values;
    size_t stride;

    __device__ __forceinline__ float4 load4(int token, int offset) const {
        return GgufPackedActivation{values + token * stride}.load4(offset);
    }
};

struct ExactWarpSubblockSum {};

template <DsGgufType Format, int Batch, bool Aligned, bool Exact, typename Read, typename SubblockSum>
__device__ __forceinline__ void accumulate_gguf_block(
    const uint8_t* block, int lane, int batch, Read read, SubblockSum staged_sum, float (&sums)[Batch]) {
    if constexpr (iq_format<Format>) {
        const auto grid = decode_iq_grid<Format, Aligned>(block, lane);
#pragma unroll
        for (int token = 0; token < Batch; ++token) {
            if (Exact || token < batch) {
                sums[token] = accumulate_iq_grid<Format>(grid, [&](int j) {
                    return read(token, 8 * lane + j);
                }, sums[token]);
            }
        }
    } else if constexpr (Format == DS_GGUF_Q4_K || Format == DS_GGUF_Q5_K) {
        const int word = lane & 7;
        const int pair = lane >> 3;
        constexpr int nibble_offset = Format == DS_GGUF_Q5_K ? 48 : 16;
        const unsigned low = load_k_quant_word<Aligned>(block + nibble_offset + 32 * pair + 4 * word);
        const unsigned high = Format == DS_GGUF_Q5_K ? load_k_quant_word<Aligned>(block + 16 + 4 * word) : 0;
        uint4 header;
        if constexpr (Aligned) {
            const unsigned value = lane < 4 ? __ldg(reinterpret_cast<const unsigned*>(block) + lane) : 0;
            header = make_uint4(__shfl_sync(0xffffffffu, value, 0), __shfl_sync(0xffffffffu, value, 1),
                                __shfl_sync(0xffffffffu, value, 2), __shfl_sync(0xffffffffu, value, 3));
        }
#pragma unroll
        for (int nibble = 0; nibble < 2; ++nibble) {
            const int subblock = 2 * pair + nibble;
            const auto scales = Aligned ? aligned_k_quant_scales(header, subblock) : k_quant_scales(block, subblock);
            const unsigned quants = ((low >> (4 * nibble)) & 0x0f0f0f0fu) |
                                    (((high >> subblock) & 0x01010101u) << 4);
            const float4 q = expand_quant_bytes<0>(quants);
#pragma unroll
            for (int token = 0; token < Batch; ++token) {
                if (Exact || token < batch) {
                    const int col = 32 * subblock + 4 * word;
                    if constexpr (std::is_same_v<Read, GgufPackedActivation> ||
                                  std::is_same_v<Read, BatchedPackedActivation<Batch>>) {
                        float4 packed;
                        if constexpr (std::is_same_v<Read, GgufPackedActivation>) {
                            packed = read.load4(col);
                        } else {
                            packed = read.load4(token, col);
                        }
                        float dot = __fmaf_rn(packed.x, q.x, 0.0f);
                        dot = __fmaf_rn(packed.y, q.y, dot);
                        dot = __fmaf_rn(packed.z, q.z, dot);
                        dot = __fmaf_rn(packed.w, q.w, dot);
                        float x_sum;
                        if constexpr (std::is_same_v<SubblockSum, ExactWarpSubblockSum>) {
                            // Bit-identical IEEE-754 order to stage_compact_activation:
                            // sequential 8-element sum per pair of lanes, then xor-2 and xor-4.
                            float s = __fadd_rn(__fadd_rn(__fadd_rn(packed.x, packed.y), packed.z), packed.w);
                            const float p0 = __shfl_down_sync(0xffffffffu, packed.x, 1);
                            const float p1 = __shfl_down_sync(0xffffffffu, packed.y, 1);
                            const float p2 = __shfl_down_sync(0xffffffffu, packed.z, 1);
                            const float p3 = __shfl_down_sync(0xffffffffu, packed.w, 1);
                            s = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(s, p0), p1), p2), p3);
                            s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, 2));
                            s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, 4));
                            x_sum = (word == 0) ? s : 0.0f;
                        } else {
                            const float activation_sum = ((packed.x + packed.y) + packed.z) + packed.w;
                            x_sum = staged_sum(token, subblock, word, activation_sum);
                        }
                        sums[token] = __fmaf_rn(scales.delta, dot,
                                               __fmaf_rn(-scales.minimum, x_sum, sums[token]));
                    } else {
                        float activation_sum = 0.0f;
                        const auto x = [&](int j) { return read(token, col + j); };
                        const float dot = quant_dot4(q, x);
#pragma unroll
                        for (int j = 0; j < 4; ++j) activation_sum += x(j);
                        const float x_sum = staged_sum(token, subblock, word, activation_sum);
                        sums[token] = __fmaf_rn(scales.delta, dot,
                                               __fmaf_rn(-scales.minimum, x_sum, sums[token]));
                    }
                }
            }
        }
    } else if constexpr (Format == DS_GGUF_Q6_K) {
        const int half = lane >> 4;
        const int parity = (lane >> 3) & 1;
        const int word = lane & 7;
        const unsigned low = load_packed_halfwords<Aligned>(block + 64 * half + 32 * parity + 4 * word);
        const unsigned high = load_packed_halfwords<Aligned>(block + 128 + 32 * half + 4 * word);
        const unsigned tail_hw = lane < 9 ? (Aligned ? __ldg(reinterpret_cast<const uint16_t*>(block + 192) + lane) :
                                                       load_le16(block + 192 + 2 * lane)) : 0;
        const float delta = half_bits_to_float(__shfl_sync(0xffffffffu, tail_hw, 8));
#pragma unroll
        for (int nibble = 0; nibble < 2; ++nibble) {
            const int subblock = 4 * half + parity + 2 * nibble;
            const int scale_index = 2 * subblock + (word >> 2);
            const unsigned scale_pair = __shfl_sync(0xffffffffu, tail_hw, scale_index >> 1);
            const int8_t raw_scale = static_cast<int8_t>((scale_pair >> ((scale_index & 1) * 8)) & 0xffu);
            const float scale = delta * raw_scale;
            const unsigned quants = ((low >> (4 * nibble)) & 0x0f0f0f0fu) |
                                    (((high >> (2 * parity + 4 * nibble)) & 0x03030303u) << 4);
            const float4 q = expand_quant_bytes<32>(quants);
            const int offset = 32 * subblock + 4 * word;
#pragma unroll
            for (int token = 0; token < Batch; ++token) {
                if (Exact || token < batch) {
                    float dot;
                    if constexpr (std::is_same_v<Read, BatchedPackedActivation<Batch>>) {
                        const float4 values = read.load4(token, offset);
                        dot = __fmaf_rn(values.x, q.x, 0.0f);
                        dot = __fmaf_rn(values.y, q.y, dot);
                        dot = __fmaf_rn(values.z, q.z, dot);
                        dot = __fmaf_rn(values.w, q.w, dot);
                    } else {
                        dot = quant_dot4(q, [&](int j) {
                            return read(token, offset + j);
                        });
                    }
                    sums[token] = __fmaf_rn(scale, dot, sums[token]);
                }
            }
        }
    } else {
        decode_lane<Format, Aligned>(block, lane, [&](int offset, float weight) {
#pragma unroll
            for (int token = 0; token < Batch; ++token) {
                if (Exact || token < batch) {
                    sums[token] = gguf_fma<Format>(read(token, offset), weight, sums[token]);
                }
            }
        });
    }
}

struct StagedCompactActivation {
    const uint16_t* values;
    int stride;

    __device__ __forceinline__ float4 load4(int token, int col) const {
        const uint2 pair = *reinterpret_cast<const uint2*>(values + token * stride + col);
        return make_float4(__uint_as_float(pair.x << 16), __uint_as_float(pair.x & 0xffff0000u),
                           __uint_as_float(pair.y << 16), __uint_as_float(pair.y & 0xffff0000u));
    }
};

// Four adjacent Q8_0 blocks share a warp. Each eight-lane group reads
// the packed quants in four-byte chunks and keeps its dot in FP32.
template <int Batch, bool Aligned, bool Exact, typename Read>
__device__ __forceinline__ void accumulate_q8_blocks(
    const uint8_t* packed, int lane, int batch, Read read, float (&sums)[Batch]) {
    constexpr int size = block_bytes<DS_GGUF_Q8_0>;
    const int group = lane >> 3;
    const int first = (lane & 7) * 4;
    const uint8_t* block = packed + size * group;
    const unsigned quant = load_packed_halfwords<Aligned>(block + 2 + first);
    unsigned scale_bits = 0;
    if ((lane & 7) == 0) {
        if constexpr (Aligned) scale_bits = __ldg(reinterpret_cast<const uint16_t*>(block));
        else scale_bits = load_le16(block);
    }
    const float scale = half_bits_to_float(__shfl_sync(0xffffffffu, scale_bits, 0, 8));
    // Signed int8 [-128..127] XOR 0x80 -> unsigned [0..255] with bias 128; hoisted across Batch.
    const float4 q = expand_quant_bytes<128>(quant ^ 0x80808080u);
#pragma unroll
    for (int token = 0; token < Batch; ++token) {
        if (Exact || token < batch) {
            float dot;
            if constexpr (std::is_same_v<Read, StagedCompactActivation>) {
                const float4 x = read.load4(token, 32 * group + first);
                dot = __fmaf_rn(x.x, q.x, 0.0f);
                dot = __fmaf_rn(x.y, q.y, dot);
                dot = __fmaf_rn(x.z, q.z, dot);
                dot = __fmaf_rn(x.w, q.w, dot);
            } else {
                dot = __fmaf_rn(read(token, 32 * group + first + 0), q.x, 0.0f);
                dot = __fmaf_rn(read(token, 32 * group + first + 1), q.y, dot);
                dot = __fmaf_rn(read(token, 32 * group + first + 2), q.z, dot);
                dot = __fmaf_rn(read(token, 32 * group + first + 3), q.w, dot);
            }
            sums[token] = __fmaf_rn(scale, dot, sums[token]);
        }
    }
}

struct LaneActivationSum {
    __device__ __forceinline__ float operator()(int, int, int, float sum) const { return sum; }
};

template <DsGgufType Format, int Batch, bool Aligned = false, typename Activation, bool Packed = false>
__device__ __forceinline__ void dot_row(
    const Activation* input, const uint8_t* weights, int row, int k, int batch, int lane,
    float (&sums)[Batch]) {
    const uint8_t* block = weight_row<Format>(weights, row, k);
    int first = 0;
    if constexpr (Format == DS_GGUF_Q8_0) {
        for (; first + 128 <= k; first += 128, block += 4 * block_bytes<Format>) {
            accumulate_q8_blocks<Batch, Aligned, Batch == 1>(block, lane, batch, [&](int token, int col) {
                return read_activation<Format>(input + static_cast<size_t>(token) * k, first + col);
            }, sums);
        }
    }
    for (; first < k; first += block_values<Format>, block += block_bytes<Format>) {
        if constexpr (Packed) {
            static_assert(Format == DS_GGUF_Q4_K || Format == DS_GGUF_Q5_K);
            accumulate_gguf_block<Format, Batch, Aligned, true>(
                block, lane, batch, GgufPackedActivation{input + first}, LaneActivationSum{}, sums);
        } else if constexpr (Aligned && Batch == 1 && std::is_same_v<Activation, uint16_t> && iq_format<Format>) {
            const auto values = __ldg(reinterpret_cast<const uint4*>(input + first) + lane);
            sums[0] = accumulate_iq_grid<Format>(decode_iq_grid<Format, true>(block, lane), [&](int j) {
                return unpack_iq_activation(values, j);
            }, sums[0]);
        } else {
            accumulate_gguf_block<Format, Batch, Aligned, Batch == 1>(block, lane, batch,
                [&](int token, int offset) {
                    return read_activation<Format>(input + static_cast<size_t>(token) * k, first + offset);
                }, LaneActivationSum{}, sums);
        }
    }
#pragma unroll
    for (int token = 0; token < Batch; ++token) {
        sums[token] = reduce_gguf_dot<Format>(sums[token]);
    }
}

__device__ __forceinline__ float u8_to_f32_fast(unsigned u) {
    return __fsub_rn(__uint_as_float(0x4B000000u | u), 8388608.0f);
}

// Pack 4 small unsigned quants (each in [0..127]) into FP32 values (128.0f + q)
// using one PRMT per weight (zero F2F/I2F/FADD); fold -128*delta into -min*xsum.
__device__ __forceinline__ float4 expand_quant_bytes_bias128(unsigned bytes) {
    constexpr unsigned magic = 0x43000000u;
    return make_float4(
        __uint_as_float(__byte_perm(bytes, magic, 0x7044)),
        __uint_as_float(__byte_perm(bytes, magic, 0x7144)),
        __uint_as_float(__byte_perm(bytes, magic, 0x7244)),
        __uint_as_float(__byte_perm(bytes, magic, 0x7344)));
}

template <DsGgufType Format>
__device__ __forceinline__ void accumulate_kquant_block_b128(
    const uint16_t* __restrict__ input,
    const uint8_t* __restrict__ block,
    int first, int pair, int word, int lane,
    float& sum) {
    static_assert(Format == DS_GGUF_Q4_K || Format == DS_GGUF_Q5_K);
    constexpr bool is_q5 = Format == DS_GGUF_Q5_K;
    constexpr int nib_off = is_q5 ? 48 : 16;

    const unsigned low = __ldg(reinterpret_cast<const unsigned*>(block + nib_off + 32 * pair + 4 * word));
    const unsigned high = is_q5 ? __ldg(reinterpret_cast<const unsigned*>(block + 16 + 4 * word)) : 0u;
    const unsigned hval = lane < 4 ? __ldg(reinterpret_cast<const unsigned*>(block) + lane) : 0u;
    const uint2 p0 = __ldg(reinterpret_cast<const uint2*>(input + first + 64 * pair + 4 * word));
    const uint2 p1 = __ldg(reinterpret_cast<const uint2*>(input + first + 64 * pair + 32 + 4 * word));

    const unsigned hx = __shfl_sync(0xffffffffu, hval, 0);
    const unsigned hy = __shfl_sync(0xffffffffu, hval, 1);
    const unsigned hz = __shfl_sync(0xffffffffu, hval, 2);
    const unsigned hw = __shfl_sync(0xffffffffu, hval, 3);
    const float2 dd = __half22float2(
        __halves2half2(__ushort_as_half(hx & 0xffffu), __ushort_as_half(hx >> 16)));

    const int sh0 = 16 * (pair & 1);
    const int sh1 = sh0 + 8;
    const unsigned sc0_lo = (hy >> sh0) & 63u;
    const unsigned mn0_lo = (hz >> sh0) & 63u;
    const unsigned sc1_lo = (hy >> sh1) & 63u;
    const unsigned mn1_lo = (hz >> sh1) & 63u;
    const unsigned sc0_hi = ((hw >> sh0) & 15u) | (((hy >> (sh0 + 6)) & 3u) << 4);
    const unsigned mn0_hi = ((hw >> (sh0 + 4)) & 15u) | (((hz >> (sh0 + 6)) & 3u) << 4);
    const unsigned sc1_hi = ((hw >> sh1) & 15u) | (((hy >> (sh1 + 6)) & 3u) << 4);
    const unsigned mn1_hi = ((hw >> (sh1 + 4)) & 15u) | (((hz >> (sh1 + 6)) & 3u) << 4);
    const bool hi_pair = (pair >= 2);
    const float delta0 = dd.x * u8_to_f32_fast(hi_pair ? sc0_hi : sc0_lo);
    const float eff_min0 = __fmaf_rn(128.0f, delta0, dd.y * u8_to_f32_fast(hi_pair ? mn0_hi : mn0_lo));
    const float delta1 = dd.x * u8_to_f32_fast(hi_pair ? sc1_hi : sc1_lo);
    const float eff_min1 = __fmaf_rn(128.0f, delta1, dd.y * u8_to_f32_fast(hi_pair ? mn1_hi : mn1_lo));

    const float x00 = __uint_as_float(p0.x << 16);
    const float x01 = __uint_as_float(p0.x & 0xffff0000u);
    const float x02 = __uint_as_float(p0.y << 16);
    const float x03 = __uint_as_float(p0.y & 0xffff0000u);
    const float x10 = __uint_as_float(p1.x << 16);
    const float x11 = __uint_as_float(p1.x & 0xffff0000u);
    const float x12 = __uint_as_float(p1.y << 16);
    const float x13 = __uint_as_float(p1.y & 0xffff0000u);
    const float xsum0 = (x00 + x01) + (x02 + x03);
    const float xsum1 = (x10 + x11) + (x12 + x13);

    const float4 q0 = expand_quant_bytes_bias128(
        (low & 0x0f0f0f0fu) | (is_q5 ? (((high >> (2 * pair)) & 0x01010101u) << 4) : 0u));
    const float4 q1 = expand_quant_bytes_bias128(
        ((low >> 4) & 0x0f0f0f0fu) | (is_q5 ? (((high >> (2 * pair + 1)) & 0x01010101u) << 4) : 0u));
    const float dot0 = __fmaf_rn(x00, q0.x, __fmaf_rn(x01, q0.y, __fmaf_rn(x02, q0.z, __fmul_rn(x03, q0.w))));
    const float dot1 = __fmaf_rn(x10, q1.x, __fmaf_rn(x11, q1.y, __fmaf_rn(x12, q1.z, __fmul_rn(x13, q1.w))));
    sum = __fmaf_rn(delta0, dot0, __fmaf_rn(-eff_min0, xsum0, sum));
    sum = __fmaf_rn(delta1, dot1, __fmaf_rn(-eff_min1, xsum1, sum));
}

template <DsGgufType Format, int Warps, int RowsPerWarp, typename Output, typename Slices>
__global__ void gguf_kquant_bias128_m1_kernel(
    const uint16_t* __restrict__ input,
    const __grid_constant__ Slices slices,
    Output* __restrict__ output,
    int n, int k) {
    static_assert(Format == DS_GGUF_Q4_K || Format == DS_GGUF_Q5_K);
    constexpr bool is_q5 = Format == DS_GGUF_Q5_K;
    constexpr int nib_off = is_q5 ? 48 : 16;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int base_row = (blockIdx.x * Warps + warp) * RowsPerWarp;
    if (base_row >= n) return;
    const int group = blockIdx.y;
    const int word = lane & 7;
    const int pair = lane >> 3;
    const uint16_t* x = input + static_cast<size_t>(group) * k;
    const uint8_t* weights;
    if constexpr (std::is_same_v<Slices, DsGgufSlicePtrs>) weights = slices.slices[group];
    else weights = slices;
    const size_t row_stride = static_cast<size_t>(k / block_values<Format>) * block_bytes<Format>;

    float sums[RowsPerWarp] = {};
    if constexpr (RowsPerWarp == 1) {
        const uint8_t* block = weights + static_cast<size_t>(base_row) * row_stride;
        int first = 0;
        for (; first + 512 <= k; first += 512, block += 2 * block_bytes<Format>) {
            accumulate_kquant_block_b128<Format>(x, block, first, pair, word, lane, sums[0]);
            accumulate_kquant_block_b128<Format>(x, block + block_bytes<Format>, first + 256, pair, word, lane, sums[0]);
        }
        for (; first < k; first += 256, block += block_bytes<Format>) {
            accumulate_kquant_block_b128<Format>(x, block, first, pair, word, lane, sums[0]);
        }
    } else {
        const uint8_t* ptrs[RowsPerWarp];
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            ptrs[r] = weights + static_cast<size_t>(min(base_row + r, n - 1)) * row_stride;
        }
        for (int first = 0; first < k; first += 256) {
            const uint2 p0 = __ldg(reinterpret_cast<const uint2*>(x + first + 64 * pair + 4 * word));
            const uint2 p1 = __ldg(reinterpret_cast<const uint2*>(x + first + 64 * pair + 32 + 4 * word));
            const float x00 = __uint_as_float(p0.x << 16);
            const float x01 = __uint_as_float(p0.x & 0xffff0000u);
            const float x02 = __uint_as_float(p0.y << 16);
            const float x03 = __uint_as_float(p0.y & 0xffff0000u);
            const float x10 = __uint_as_float(p1.x << 16);
            const float x11 = __uint_as_float(p1.x & 0xffff0000u);
            const float x12 = __uint_as_float(p1.y << 16);
            const float x13 = __uint_as_float(p1.y & 0xffff0000u);
            const float xsum0 = (x00 + x01) + (x02 + x03);
            const float xsum1 = (x10 + x11) + (x12 + x13);
            const int sh0 = 16 * (pair & 1);
            const int sh1 = sh0 + 8;
            const bool hi_pair = (pair >= 2);
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) {
                const uint8_t* block = ptrs[r];
                ptrs[r] += block_bytes<Format>;
                const unsigned low = __ldg(reinterpret_cast<const unsigned*>(block + nib_off + 32 * pair + 4 * word));
                const unsigned high = is_q5 ? __ldg(reinterpret_cast<const unsigned*>(block + 16 + 4 * word)) : 0u;
                const unsigned hval = lane < 4 ? __ldg(reinterpret_cast<const unsigned*>(block) + lane) : 0u;
                const unsigned hx = __shfl_sync(0xffffffffu, hval, 0);
                const unsigned hy = __shfl_sync(0xffffffffu, hval, 1);
                const unsigned hz = __shfl_sync(0xffffffffu, hval, 2);
                const unsigned hw = __shfl_sync(0xffffffffu, hval, 3);
                const float2 dd = __half22float2(
                    __halves2half2(__ushort_as_half(hx & 0xffffu), __ushort_as_half(hx >> 16)));
                const unsigned sc0 = hi_pair
                    ? (((hw >> sh0) & 15u) | (((hy >> (sh0 + 6)) & 3u) << 4))
                    : ((hy >> sh0) & 63u);
                const unsigned mn0 = hi_pair
                    ? (((hw >> (sh0 + 4)) & 15u) | (((hz >> (sh0 + 6)) & 3u) << 4))
                    : ((hz >> sh0) & 63u);
                const unsigned sc1 = hi_pair
                    ? (((hw >> sh1) & 15u) | (((hy >> (sh1 + 6)) & 3u) << 4))
                    : ((hy >> sh1) & 63u);
                const unsigned mn1 = hi_pair
                    ? (((hw >> (sh1 + 4)) & 15u) | (((hz >> (sh1 + 6)) & 3u) << 4))
                    : ((hz >> sh1) & 63u);
                const float delta0 = dd.x * u8_to_f32_fast(sc0);
                const float eff_min0 = __fmaf_rn(128.0f, delta0, dd.y * u8_to_f32_fast(mn0));
                const float delta1 = dd.x * u8_to_f32_fast(sc1);
                const float eff_min1 = __fmaf_rn(128.0f, delta1, dd.y * u8_to_f32_fast(mn1));
                const float4 q0 = expand_quant_bytes_bias128(
                    (low & 0x0f0f0f0fu) | (is_q5 ? (((high >> (2 * pair)) & 0x01010101u) << 4) : 0u));
                const float4 q1 = expand_quant_bytes_bias128(
                    ((low >> 4) & 0x0f0f0f0fu) | (is_q5 ? (((high >> (2 * pair + 1)) & 0x01010101u) << 4) : 0u));
                const float dot0 = __fmaf_rn(x00, q0.x, __fmaf_rn(x01, q0.y, __fmaf_rn(x02, q0.z, __fmul_rn(x03, q0.w))));
                const float dot1 = __fmaf_rn(x10, q1.x, __fmaf_rn(x11, q1.y, __fmaf_rn(x12, q1.z, __fmul_rn(x13, q1.w))));
                sums[r] = __fmaf_rn(delta0, dot0, __fmaf_rn(-eff_min0, xsum0, sums[r]));
                sums[r] = __fmaf_rn(delta1, dot1, __fmaf_rn(-eff_min1, xsum1, sums[r]));
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
        const float value = warp_reduce_sum(sums[r]);
        const int row = base_row + r;
        if (lane == 0 && row < n) {
            const size_t dest = static_cast<size_t>(group) * n + row;
            if constexpr (std::is_same_v<Output, float>) output[dest] = value;
            else output[dest] = f32_to_bf16(value);
        }
    }
}

template <DsGgufType Format, int Warps, typename Output, typename Slices>
__global__ void gguf_kquant_bias128_m2_kernel(
    const uint16_t* __restrict__ input,
    const __grid_constant__ Slices slices,
    Output* __restrict__ output,
    int n, int k, int groups) {
    static_assert(Format == DS_GGUF_Q4_K || Format == DS_GGUF_Q5_K);
    constexpr bool is_q5 = Format == DS_GGUF_Q5_K;
    constexpr int nib_off = is_q5 ? 48 : 16;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * Warps + warp;
    if (row >= n) return;
    const int group = blockIdx.y;
    const int word = lane & 7;
    const int pair = lane >> 3;
    const uint16_t* x0_base = input + static_cast<size_t>(group) * k;
    const uint16_t* x1_base = x0_base + static_cast<size_t>(groups) * k;
    const uint8_t* weights;
    if constexpr (std::is_same_v<Slices, DsGgufSlicePtrs>) weights = slices.slices[group];
    else weights = slices;
    const size_t row_stride = static_cast<size_t>(k / block_values<Format>) * block_bytes<Format>;
    const uint8_t* block = weights + static_cast<size_t>(row) * row_stride;

    const int sh0 = 16 * (pair & 1);
    const int sh1 = sh0 + 8;
    const bool hi_pair = (pair >= 2);

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    for (int first = 0; first < k; first += 256, block += block_bytes<Format>) {
        const unsigned low = __ldg(reinterpret_cast<const unsigned*>(block + nib_off + 32 * pair + 4 * word));
        const unsigned high = is_q5 ? __ldg(reinterpret_cast<const unsigned*>(block + 16 + 4 * word)) : 0u;
        const unsigned hval = lane < 4 ? __ldg(reinterpret_cast<const unsigned*>(block) + lane) : 0u;
        const unsigned hx = __shfl_sync(0xffffffffu, hval, 0);
        const unsigned hy = __shfl_sync(0xffffffffu, hval, 1);
        const unsigned hz = __shfl_sync(0xffffffffu, hval, 2);
        const unsigned hw = __shfl_sync(0xffffffffu, hval, 3);
        const float2 dd = __half22float2(
            __halves2half2(__ushort_as_half(hx & 0xffffu), __ushort_as_half(hx >> 16)));
        const unsigned sc0 = hi_pair
            ? (((hw >> sh0) & 15u) | (((hy >> (sh0 + 6)) & 3u) << 4))
            : ((hy >> sh0) & 63u);
        const unsigned mn0 = hi_pair
            ? (((hw >> (sh0 + 4)) & 15u) | (((hz >> (sh0 + 6)) & 3u) << 4))
            : ((hz >> sh0) & 63u);
        const unsigned sc1 = hi_pair
            ? (((hw >> sh1) & 15u) | (((hy >> (sh1 + 6)) & 3u) << 4))
            : ((hy >> sh1) & 63u);
        const unsigned mn1 = hi_pair
            ? (((hw >> (sh1 + 4)) & 15u) | (((hz >> (sh1 + 6)) & 3u) << 4))
            : ((hz >> sh1) & 63u);
        const float delta0 = dd.x * u8_to_f32_fast(sc0);
        const float eff_min0 = __fmaf_rn(128.0f, delta0, dd.y * u8_to_f32_fast(mn0));
        const float delta1 = dd.x * u8_to_f32_fast(sc1);
        const float eff_min1 = __fmaf_rn(128.0f, delta1, dd.y * u8_to_f32_fast(mn1));
        const float4 q0 = expand_quant_bytes_bias128(
            (low & 0x0f0f0f0fu) | (is_q5 ? (((high >> (2 * pair)) & 0x01010101u) << 4) : 0u));
        const float4 q1 = expand_quant_bytes_bias128(
            ((low >> 4) & 0x0f0f0f0fu) | (is_q5 ? (((high >> (2 * pair + 1)) & 0x01010101u) << 4) : 0u));

        const int off = first + 64 * pair + 4 * word;
        const uint2 a0 = __ldg(reinterpret_cast<const uint2*>(x0_base + off));
        const uint2 a1 = __ldg(reinterpret_cast<const uint2*>(x0_base + off + 32));
        const float a00 = __uint_as_float(a0.x << 16);
        const float a01 = __uint_as_float(a0.x & 0xffff0000u);
        const float a02 = __uint_as_float(a0.y << 16);
        const float a03 = __uint_as_float(a0.y & 0xffff0000u);
        const float a10 = __uint_as_float(a1.x << 16);
        const float a11 = __uint_as_float(a1.x & 0xffff0000u);
        const float a12 = __uint_as_float(a1.y << 16);
        const float a13 = __uint_as_float(a1.y & 0xffff0000u);
        const float asum0 = (a00 + a01) + (a02 + a03);
        const float asum1 = (a10 + a11) + (a12 + a13);
        const float adot0 = __fmaf_rn(a00, q0.x, __fmaf_rn(a01, q0.y, __fmaf_rn(a02, q0.z, __fmul_rn(a03, q0.w))));
        const float adot1 = __fmaf_rn(a10, q1.x, __fmaf_rn(a11, q1.y, __fmaf_rn(a12, q1.z, __fmul_rn(a13, q1.w))));
        sum0 = __fmaf_rn(delta0, adot0, __fmaf_rn(-eff_min0, asum0, sum0));
        sum0 = __fmaf_rn(delta1, adot1, __fmaf_rn(-eff_min1, asum1, sum0));

        const uint2 b0 = __ldg(reinterpret_cast<const uint2*>(x1_base + off));
        const uint2 b1 = __ldg(reinterpret_cast<const uint2*>(x1_base + off + 32));
        const float b00 = __uint_as_float(b0.x << 16);
        const float b01 = __uint_as_float(b0.x & 0xffff0000u);
        const float b02 = __uint_as_float(b0.y << 16);
        const float b03 = __uint_as_float(b0.y & 0xffff0000u);
        const float b10 = __uint_as_float(b1.x << 16);
        const float b11 = __uint_as_float(b1.x & 0xffff0000u);
        const float b12 = __uint_as_float(b1.y << 16);
        const float b13 = __uint_as_float(b1.y & 0xffff0000u);
        const float bsum0 = (b00 + b01) + (b02 + b03);
        const float bsum1 = (b10 + b11) + (b12 + b13);
        const float bdot0 = __fmaf_rn(b00, q0.x, __fmaf_rn(b01, q0.y, __fmaf_rn(b02, q0.z, __fmul_rn(b03, q0.w))));
        const float bdot1 = __fmaf_rn(b10, q1.x, __fmaf_rn(b11, q1.y, __fmaf_rn(b12, q1.z, __fmul_rn(b13, q1.w))));
        sum1 = __fmaf_rn(delta0, bdot0, __fmaf_rn(-eff_min0, bsum0, sum1));
        sum1 = __fmaf_rn(delta1, bdot1, __fmaf_rn(-eff_min1, bsum1, sum1));
    }
    const float v0 = warp_reduce_sum(sum0);
    const float v1 = warp_reduce_sum(sum1);
    if (lane == 0) {
        const size_t dest0 = static_cast<size_t>(group) * n + row;
        const size_t dest1 = static_cast<size_t>(groups + group) * n + row;
        if constexpr (std::is_same_v<Output, float>) {
            output[dest0] = v0;
            output[dest1] = v1;
        } else {
            output[dest0] = f32_to_bf16(v0);
            output[dest1] = f32_to_bf16(v1);
        }
    }
}

__device__ __forceinline__ void bytes4_to_bf16_bias128(uint32_t bytes, uint32_t& out0, uint32_t& out1) {
    // 0x4300 is 128.0 in BF16; placing each 4- or 5-bit quant (0..31) in the low byte
    // yields exact BF16(128.0 + q) for native FP32-accumulated BF16 Tensor Core MMA.
    const uint32_t bias = 0x43004300u;
    asm("prmt.b32 %0, %1, %2, 0x5150;" : "=r"(out0) : "r"(bytes), "r"(bias));
    asm("prmt.b32 %0, %1, %2, 0x5352;" : "=r"(out1) : "r"(bytes), "r"(bias));
}

// 4-row x 4-K-chunk diagonal BF16 Tensor Core GEMV for Q4_K / Q5_K at M in {1, 2}.
// Each warp loads 32B-coalesced weight sectors from 4 consecutive rows and evaluates all
// 64 weights (2 subblocks) x 4 rows x 2 tokens in one mma.m16n8k16.f32.bf16.bf16.f32.
template <DsGgufType Format, int Warps, bool SplitK, typename Output, typename Slices>
__global__ void __launch_bounds__(Warps * 32, 8) gguf_kquant_diag4_mma_kernel(
    const uint16_t* __restrict__ input,
    const __grid_constant__ Slices slices,
    Output* __restrict__ output,
    int m, int n, int k, int groups) {
    static_assert(Format == DS_GGUF_Q4_K || Format == DS_GGUF_Q5_K);
    constexpr bool is_q5 = (Format == DS_GGUF_Q5_K);
    constexpr int bbytes = block_bytes<Format>;
    constexpr int nib_off = is_q5 ? 48 : 16;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int group = lane >> 2;
    const int tid4 = lane & 3;
    const int row_local = group & 3;
    const int half16 = group >> 2;
    const int g = blockIdx.y;

    const int first_row = SplitK ? (blockIdx.x * 4) : ((blockIdx.x * Warps + warp) * 4);
    if (first_row >= n) return;
    const int row = min(first_row + row_local, n - 1);

    const uint8_t* weights;
    if constexpr (std::is_same_v<Slices, DsGgufSlicePtrs>) weights = slices.slices[g];
    else weights = slices;

    const int n_blocks = k / 256;
    const size_t row_stride = static_cast<size_t>(n_blocks) * bbytes;
    const uint8_t* w_row = weights + static_cast<size_t>(row) * row_stride;

    const int blk_start = SplitK ? (n_blocks * warp / Warps) : 0;
    const int blk_end   = SplitK ? (n_blocks * (warp + 1) / Warps) : n_blocks;

    const int b_kc = group >> 1;
    const int b_tok = group & 1;
    const int b_sub_off = (b_kc >> 1) * 32 + (b_kc & 1) * 16 + 4 * tid4;
    const uint16_t* x_base = (b_tok < m)
        ? (input + (static_cast<size_t>(b_tok) * groups + g) * k + b_sub_off)
        : nullptr;

    float acc0 = 0.0f, acc1 = 0.0f;
    const bool is_lo = (tid4 == half16);
    const bool is_hi = (tid4 == half16 + 2);

    for (int blk = blk_start; blk < blk_end; ++blk) {
        const uint8_t* bp = w_row + static_cast<size_t>(blk) * bbytes;
        const uint32_t hw = __ldg(reinterpret_cast<const uint32_t*>(bp) + tid4);
        const int base_l = group * 4;
        const uint32_t hx = __shfl_sync(0xffffffffu, hw, base_l + 0);
        const uint32_t hy = __shfl_sync(0xffffffffu, hw, base_l + 1);
        const uint32_t hz = __shfl_sync(0xffffffffu, hw, base_l + 2);
        const uint32_t hww = __shfl_sync(0xffffffffu, hw, base_l + 3);
        const float2 dd = __half22float2(
            __halves2half2(__ushort_as_half(hx & 0xffffu), __ushort_as_half(hx >> 16)));

        uint32_t high = 0u;
        if constexpr (is_q5) {
            high = __ldg(reinterpret_cast<const uint32_t*>(bp + 16 + 16 * half16) + tid4);
        }

        const int k_base = blk * 256;
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int sb_lo = 2 * pair;
            const int sb_hi = 2 * pair + 1;

            const uint32_t low = __ldg(reinterpret_cast<const uint32_t*>(bp + nib_off + 32 * pair + 16 * half16) + tid4);
            const uint2 xv = x_base
                ? __ldg(reinterpret_cast<const uint2*>(x_base + k_base + 64 * pair))
                : make_uint2(0u, 0u);

            float xsum = (__uint_as_float(xv.x << 16) + __uint_as_float(xv.x & 0xffff0000u))
                       + (__uint_as_float(xv.y << 16) + __uint_as_float(xv.y & 0xffff0000u));
            xsum += __shfl_xor_sync(0xffffffffu, xsum, 1);
            xsum += __shfl_xor_sync(0xffffffffu, xsum, 2);
            const float xsum_t0 = __shfl_sync(0xffffffffu, xsum, (2 * tid4 + 0) * 4);
            const float xsum_t1 = __shfl_sync(0xffffffffu, xsum, (2 * tid4 + 1) * 4);

            uint32_t a0, a1, a2, a3;
            const uint32_t q_lo = (low & 0x0f0f0f0fu) | (is_q5 ? (((high >> sb_lo) & 0x01010101u) << 4) : 0u);
            const uint32_t q_hi = ((low >> 4) & 0x0f0f0f0fu) | (is_q5 ? (((high >> sb_hi) & 0x01010101u) << 4) : 0u);
            bytes4_to_bf16_bias128(q_lo, a0, a2);
            bytes4_to_bf16_bias128(q_hi, a1, a3);

            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                : "=f"(c0), "=f"(c1), "=f"(c2), "=f"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                  "r"(xv.x), "r"(xv.y),
                  "f"(c0), "f"(c1), "f"(c2), "f"(c3));

            if (is_lo || is_hi) {
                const int sb = is_lo ? sb_lo : sb_hi;
                unsigned sc, mn;
                if (sb < 4) {
                    const int sh = 8 * sb;
                    sc = (hy >> sh) & 63u;
                    mn = (hz >> sh) & 63u;
                } else {
                    const int sh = 8 * (sb - 4);
                    sc = ((hww >> sh) & 15u) | (((hy >> (sh + 6)) & 3u) << 4);
                    mn = ((hww >> (sh + 4)) & 15u) | (((hz >> (sh + 6)) & 3u) << 4);
                }
                const float d = dd.x * u8_to_f32_fast(sc);
                const float em = __fmaf_rn(128.0f, d, dd.y * u8_to_f32_fast(mn));
                const float d0 = is_lo ? c0 : c2;
                const float d1 = is_lo ? c1 : c3;
                acc0 = __fmaf_rn(d, d0, __fmaf_rn(-em, xsum_t0, acc0));
                acc1 = __fmaf_rn(d, d1, __fmaf_rn(-em, xsum_t1, acc1));
            }
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 17);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 17);

    if constexpr (SplitK) {
        __shared__ float smem[Warps][4][2];
        if (half16 == 0 && tid4 == 0) {
            smem[warp][row_local][0] = acc0;
            smem[warp][row_local][1] = acc1;
        }
        __syncthreads();
        if (warp == 0 && half16 == 0 && tid4 == 0 && first_row + row_local < n) {
            float s0 = smem[0][row_local][0], s1 = smem[0][row_local][1];
#pragma unroll
            for (int w = 1; w < Warps; ++w) {
                s0 += smem[w][row_local][0];
                s1 += smem[w][row_local][1];
            }
            const size_t base0 = static_cast<size_t>(g) * n + first_row + row_local;
            if constexpr (std::is_same_v<Output, float>) output[base0] = s0;
            else output[base0] = f32_to_bf16(s0);
            if (m > 1) {
                const size_t base1 = static_cast<size_t>(groups + g) * n + first_row + row_local;
                if constexpr (std::is_same_v<Output, float>) output[base1] = s1;
                else output[base1] = f32_to_bf16(s1);
            }
        }
    } else if (half16 == 0 && tid4 == 0 && first_row + row_local < n) {
        const size_t base0 = static_cast<size_t>(g) * n + first_row + row_local;
        if constexpr (std::is_same_v<Output, float>) output[base0] = acc0;
        else output[base0] = f32_to_bf16(acc0);
        if (m > 1) {
            const size_t base1 = static_cast<size_t>(groups + g) * n + first_row + row_local;
            if constexpr (std::is_same_v<Output, float>) output[base1] = acc1;
            else output[base1] = f32_to_bf16(acc1);
        }
    }
}

__device__ __forceinline__ uint32_t q6k_ld_u32_unaligned_cs(const uint8_t* p) {
    return static_cast<uint32_t>(iq_ld_u16_cs(p)) |
           (static_cast<uint32_t>(iq_ld_u16_cs(p + 2)) << 16);
}

struct Q6kBlockRegs {
    uint32_t low;
    uint32_t high;
    uint32_t tail;
};

template <bool Aligned4>
__device__ __forceinline__ Q6kBlockRegs load_q6k_block_cs(
    const uint8_t* block, int lane, int low_off, int high_off) {
    Q6kBlockRegs r;
    if constexpr (Aligned4) {
        r.low = iq_ld_u32_cs(block + low_off);
        r.high = iq_ld_u32_cs(block + high_off);
    } else {
        r.low = q6k_ld_u32_unaligned_cs(block + low_off);
        r.high = q6k_ld_u32_unaligned_cs(block + high_off);
    }
    r.tail = (lane < 9) ? static_cast<uint32_t>(iq_ld_u16_cs(block + 192 + 2 * lane)) : 0u;
    return r;
}

// Barrier-free software-pipelined 2-row-per-warp Q6_K GEMV (requires k % 512 == 0, weights % 4 == 0).
// Streams weights via ld.global.cs so activations stay hot in L1 (MaxL1 carveout) while reusing
// unpacked BF16 activations across two output rows with 0-ULP parity against gguf_q6k_staged_gemv.
template <typename Output, int kBatch, int Warps>
__global__ void __launch_bounds__(Warps * kWarpSize) gguf_q6k_fast_gemv(
    const uint16_t* __restrict__ input,
    const uint8_t* __restrict__ weights,
    Output* __restrict__ output,
    int n, int k) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * Warps + warp) * 2;
    if (row0 >= n) return;

    const int half = lane >> 4;
    const int parity = (lane >> 3) & 1;
    const int word = lane & 7;
    const int low_off = 64 * half + 32 * parity + 4 * word;
    const int high_off = 128 + 32 * half + 4 * word;
    const int sub0 = 4 * half + parity;
    const int sub1 = sub0 + 2;
    const int si0 = 2 * sub0 + (word >> 2);
    const int si1 = 2 * sub1 + (word >> 2);
    const int x_off0 = 32 * sub0 + 4 * word;
    const int x_off1 = 32 * sub1 + 4 * word;

    const int num_blocks = k / 256;
    const size_t row_bytes = static_cast<size_t>(num_blocks) * block_bytes<DS_GGUF_Q6_K>;
    const uint8_t* wb0 = weights + static_cast<size_t>(row0) * row_bytes;
    const uint8_t* wb1 = wb0 + row_bytes;
    const bool has_row1 = (row0 + 1) < n;

    float sums0[kBatch] = {};
    float sums1[kBatch] = {};

    Q6kBlockRegs cur0 = load_q6k_block_cs<true>(wb0, lane, low_off, high_off);
    Q6kBlockRegs cur1 = has_row1 ? load_q6k_block_cs<true>(wb1, lane, low_off, high_off) : Q6kBlockRegs{};

    auto eval_pair = [&](const Q6kBlockRegs& b0, const Q6kBlockRegs& b1, int blk_first) {
        const float d0 = half_bits_to_float(__shfl_sync(0xffffffffu, b0.tail, 8));
        const float d1 = has_row1 ? half_bits_to_float(__shfl_sync(0xffffffffu, b1.tail, 8)) : 0.0f;
        auto do_nib = [&](int nib, int si, int xoff) {
            const float sc0 = d0 * static_cast<int8_t>(
                (__shfl_sync(0xffffffffu, b0.tail, si >> 1) >> ((si & 1) * 8)) & 0xffu);
            const float sc1 = has_row1 ? (d1 * static_cast<int8_t>(
                (__shfl_sync(0xffffffffu, b1.tail, si >> 1) >> ((si & 1) * 8)) & 0xffu)) : 0.0f;
            const unsigned qb0 = ((b0.low >> (4 * nib)) & 0x0f0f0f0fu) |
                                 (((b0.high >> (2 * parity + 4 * nib)) & 0x03030303u) << 4);
            const unsigned qb1 = ((b1.low >> (4 * nib)) & 0x0f0f0f0fu) |
                                 (((b1.high >> (2 * parity + 4 * nib)) & 0x03030303u) << 4);
            const float4 q0 = expand_quant_bytes<32>(qb0);
            const float4 q1 = expand_quant_bytes<32>(qb1);
#pragma unroll
            for (int t = 0; t < kBatch; ++t) {
                const uint2 p = __ldg(reinterpret_cast<const uint2*>(
                    input + static_cast<size_t>(t) * k + blk_first + xoff));
                const float x0 = __uint_as_float(p.x << 16);
                const float x1 = __uint_as_float(p.x & 0xffff0000u);
                const float x2 = __uint_as_float(p.y << 16);
                const float x3 = __uint_as_float(p.y & 0xffff0000u);
                float dot0 = __fmaf_rn(x0, q0.x, 0.0f);
                dot0 = __fmaf_rn(x1, q0.y, dot0);
                dot0 = __fmaf_rn(x2, q0.z, dot0);
                dot0 = __fmaf_rn(x3, q0.w, dot0);
                sums0[t] = __fmaf_rn(sc0, dot0, sums0[t]);
                if (has_row1) {
                    float dot1 = __fmaf_rn(x0, q1.x, 0.0f);
                    dot1 = __fmaf_rn(x1, q1.y, dot1);
                    dot1 = __fmaf_rn(x2, q1.z, dot1);
                    dot1 = __fmaf_rn(x3, q1.w, dot1);
                    sums1[t] = __fmaf_rn(sc1, dot1, sums1[t]);
                }
            }
        };
        do_nib(0, si0, x_off0);
        do_nib(1, si1, x_off1);
    };

#pragma unroll 1
    for (int b = 0; b < num_blocks; b += 2) {
        const size_t odd_off = static_cast<size_t>(b + 1) * block_bytes<DS_GGUF_Q6_K>;
        Q6kBlockRegs nxt0 = load_q6k_block_cs<false>(wb0 + odd_off, lane, low_off, high_off);
        Q6kBlockRegs nxt1 = has_row1 ? load_q6k_block_cs<false>(wb1 + odd_off, lane, low_off, high_off) : Q6kBlockRegs{};
        eval_pair(cur0, cur1, b * 256);

        if (b + 2 < num_blocks) {
            const size_t even_off = static_cast<size_t>(b + 2) * block_bytes<DS_GGUF_Q6_K>;
            cur0 = load_q6k_block_cs<true>(wb0 + even_off, lane, low_off, high_off);
            if (has_row1) cur1 = load_q6k_block_cs<true>(wb1 + even_off, lane, low_off, high_off);
        }
        eval_pair(nxt0, nxt1, (b + 1) * 256);
    }

#pragma unroll
    for (int t = 0; t < kBatch; ++t) {
        const float v0 = reduce_gguf_dot<DS_GGUF_Q6_K>(sums0[t]);
        if (lane == 0) {
            const size_t dest0 = static_cast<size_t>(t) * n + row0;
            if constexpr (std::is_same_v<Output, float>) output[dest0] = v0;
            else output[dest0] = f32_to_bf16(v0);
        }
        if (has_row1) {
            const float v1 = reduce_gguf_dot<DS_GGUF_Q6_K>(sums1[t]);
            if (lane == 0) {
                const size_t dest1 = static_cast<size_t>(t) * n + row0 + 1;
                if constexpr (std::is_same_v<Output, float>) output[dest1] = v1;
                else output[dest1] = f32_to_bf16(v1);
            }
        }
    }
}

template <typename Output, int kBatch>
__global__ void gguf_q6k_staged_gemv(
    const uint16_t* __restrict__ input,
    const uint8_t* __restrict__ weights,
    Output* __restrict__ output,
    int n, int k) {
    constexpr int kWarps = 8;
    constexpr int kTile = 256;
    alignas(16) __shared__ uint16_t act[2][kBatch][kTile];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * kWarps + warp;
    const int half = lane >> 4;
    const int parity = (lane >> 3) & 1;
    const int word = lane & 7;
    const int num_blocks = k / kTile;
    const uint8_t* w_base = row < n ? weight_row<DS_GGUF_Q6_K>(weights, row, k) : nullptr;

    auto stage_block = [&](int buf, int blk_idx) {
        const int first = blk_idx * kTile;
        // 5 tokens * 32 uint4 = 160 vectors across 256 threads (1 LDG.E.128 on active threads).
        if (threadIdx.x < kBatch * (kTile / 8)) {
            const int tok = threadIdx.x >> 5;
            const int vec = threadIdx.x & 31;
            reinterpret_cast<uint4*>(act[buf][tok])[vec] =
                __ldg(reinterpret_cast<const uint4*>(input + static_cast<size_t>(tok) * k + first) + vec);
        }
    };

    stage_block(0, 0);
    __syncthreads();

    float sums[kBatch] = {};
    for (int b = 0; b < num_blocks; ++b) {
        const int cur = b & 1;
        const int nxt = cur ^ 1;
        if (b + 1 < num_blocks) {
            stage_block(nxt, b + 1);
        }
        if (row < n) {
            const uint8_t* block = w_base + static_cast<size_t>(b) * block_bytes<DS_GGUF_Q6_K>;
            const unsigned low = load_packed_halfwords<true>(block + 64 * half + 32 * parity + 4 * word);
            const unsigned high = load_packed_halfwords<true>(block + 128 + 32 * half + 4 * word);
            const unsigned tail_hw = lane < 9
                ? __ldg(reinterpret_cast<const uint16_t*>(block + 192) + lane)
                : 0u;
            const float delta = half_bits_to_float(__shfl_sync(0xffffffffu, tail_hw, 8));
#pragma unroll
            for (int nibble = 0; nibble < 2; ++nibble) {
                const int subblock = 4 * half + parity + 2 * nibble;
                const int scale_index = 2 * subblock + (word >> 2);
                const unsigned scale_pair = __shfl_sync(0xffffffffu, tail_hw, scale_index >> 1);
                const int8_t raw_scale = static_cast<int8_t>((scale_pair >> ((scale_index & 1) * 8)) & 0xffu);
                const float scale = delta * raw_scale;
                const unsigned quants = ((low >> (4 * nibble)) & 0x0f0f0f0fu) |
                                        (((high >> (2 * parity + 4 * nibble)) & 0x03030303u) << 4);
                const float4 q = expand_quant_bytes<32>(quants);
                const int offset = 32 * subblock + 4 * word;
#pragma unroll
                for (int token = 0; token < kBatch; ++token) {
                    const uint2 pair = *reinterpret_cast<const uint2*>(&act[cur][token][offset]);
                    float dot = __fmaf_rn(__uint_as_float(pair.x << 16), q.x, 0.0f);
                    dot = __fmaf_rn(__uint_as_float(pair.x & 0xffff0000u), q.y, dot);
                    dot = __fmaf_rn(__uint_as_float(pair.y << 16), q.z, dot);
                    dot = __fmaf_rn(__uint_as_float(pair.y & 0xffff0000u), q.w, dot);
                    sums[token] = __fmaf_rn(scale, dot, sums[token]);
                }
            }
        }
        __syncthreads();
    }
    if (row >= n) return;
#pragma unroll
    for (int token = 0; token < kBatch; ++token) {
        const float value = reduce_gguf_dot<DS_GGUF_Q6_K>(sums[token]);
        if (lane == 0) {
            const size_t dest = static_cast<size_t>(token) * n + row;
            if constexpr (std::is_same_v<Output, float>) output[dest] = value;
            else output[dest] = f32_to_bf16(value);
        }
    }
}

__device__ __forceinline__ uint2 q8_bytes_to_bf16x4(unsigned bytes) {
    // Signed int8 [-128..127] values have <= 8 bits of precision, so BF16 conversion is exact.
    const float4 f = expand_quant_bytes<128>(bytes ^ 0x80808080u);
    const __nv_bfloat162 b01 = __floats2bfloat162_rn(f.x, f.y);
    const __nv_bfloat162 b23 = __floats2bfloat162_rn(f.z, f.w);
    return make_uint2(*reinterpret_cast<const uint32_t*>(&b01),
                      *reinterpret_cast<const uint32_t*>(&b23));
}

// 0-ULP bit-exact Q8_0 M=1 GEMV (supports arbitrary k % 128 == 0, including wo_b k=16384 and grouped wo_a).
template <typename Output, typename Slices>
__global__ void __launch_bounds__(kThreads) gguf_q8_0_m1_kernel(
    const uint16_t* __restrict__ input,
    const __grid_constant__ Slices slices,
    Output* __restrict__ output,
    int n, int k) {
    constexpr int q8_bytes = block_bytes<DS_GGUF_Q8_0>;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    if (row >= n) return;
    const int g = blockIdx.y;
    const uint8_t* weights;
    if constexpr (std::is_same_v<Slices, DsGgufSlicePtrs>) weights = slices.slices[g];
    else weights = slices;

    const int q_group = lane >> 3;
    const int first = (lane & 7) * 4;
    const size_t row_stride = static_cast<size_t>(k / 32) * q8_bytes;
    const uint8_t* packed = weights + static_cast<size_t>(row) * row_stride;
    const uint16_t* x_row = input + static_cast<size_t>(g) * k + 32 * q_group + first;

    float sum = 0.0f;
    for (int col = 0; col < k; col += 128, packed += 4 * q8_bytes) {
        const uint8_t* block = packed + q8_bytes * q_group;
        const auto* hw = reinterpret_cast<const uint16_t*>(block + 2 + first);
        const unsigned quant = __ldg(hw) | (static_cast<unsigned>(__ldg(hw + 1)) << 16);
        const unsigned scale_bits = ((lane & 7) == 0)
            ? static_cast<unsigned>(__ldg(reinterpret_cast<const uint16_t*>(block))) : 0u;
        const float scale = half_bits_to_float(__shfl_sync(0xffffffffu, scale_bits, 0, 8));
        const float4 q = expand_quant_bytes<128>(quant ^ 0x80808080u);
        const uint2 p = __ldg(reinterpret_cast<const uint2*>(x_row + col));
        float dot = __fmaf_rn(__uint_as_float(p.x << 16), q.x, 0.0f);
        dot = __fmaf_rn(__uint_as_float(p.x & 0xffff0000u), q.y, dot);
        dot = __fmaf_rn(__uint_as_float(p.y << 16), q.z, dot);
        dot = __fmaf_rn(__uint_as_float(p.y & 0xffff0000u), q.w, dot);
        sum = __fmaf_rn(scale, dot, sum);
    }
    const float value = warp_reduce_sum(sum);
    if (lane == 0) {
        const size_t dest = static_cast<size_t>(g) * n + row;
        if constexpr (std::is_same_v<Output, float>) output[dest] = value;
        else output[dest] = f32_to_bf16(value);
    }
}

// Coalesced Q8_0 BF16 Tensor Core GEMV for M in [2, 8] (k % 256 == 0).
// 8 warps load 16 rows x 256 K (8 Q8_0 blocks) coalesced into SMEM as exact BF16(int8),
// then each warp executes 2x mma.m16n8k16.f32.bf16.bf16.f32 on its 32-element block and
// applies the FP32 block scale outside MMA. Reaches ~90% GDDR6X peak on lm_head at M=2..8.
template <typename Output, typename Slices>
__global__ void __launch_bounds__(8 * kWarpSize, 4) gguf_q8_0_tc_gemv_kernel(
    const uint16_t* __restrict__ input,
    const __grid_constant__ Slices slices,
    Output* __restrict__ output,
    int m, int n, int k, int groups) {
    constexpr int kWarps = 8;
    constexpr int kRows = 16;
    constexpr int kTileK = kWarps * 32;  // 256
    constexpr int kSmemStride = kTileK + 8;
    constexpr int q8_bytes = block_bytes<DS_GGUF_Q8_0>;

    alignas(16) __shared__ uint16_t smem_a[kRows][kSmemStride];
    __shared__ float smem_sc[kRows][kWarps];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int base_row = blockIdx.x * kRows;
    if (base_row >= n) return;
    const int grp = blockIdx.y;

    const uint8_t* weights;
    if constexpr (std::is_same_v<Slices, DsGgufSlicePtrs>) weights = slices.slices[grp];
    else weights = slices;

    const int qg = lane >> 3;           // 0..3 within 128-K half-tile
    const int sub = lane & 7;
    const int first = sub * 4;
    const int n_steps = k / kTileK;
    const size_t row_stride = static_cast<size_t>(k / 32) * q8_bytes;

    const int load_chunk = warp & 1;
    const int load_row0 = 4 * (warp >> 1);
    const int col_in_tile = load_chunk * 128 + 32 * qg + first;
    const int blk_in_tile = load_chunk * 4 + qg;

    const uint8_t* w_ptrs[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        w_ptrs[r] = weights + static_cast<size_t>(min(base_row + load_row0 + r, n - 1)) * row_stride
                  + static_cast<size_t>(blk_in_tile) * q8_bytes;
    }

    const int ldm_row = lane & 15;
    const int ldm_col0 = 32 * warp + ((lane >> 4) ? 8 : 0);
    const int tok = lane >> 2;
    const int tid4 = lane & 3;
    const bool valid_tok = (tok < m);
    const uint16_t* x_tok_base = valid_tok
        ? (input + (static_cast<size_t>(tok) * groups + grp) * k + 32 * warp + 2 * tid4)
        : nullptr;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

#pragma unroll 1
    for (int s = 0; s < n_steps; ++s) {
        const size_t step_off = static_cast<size_t>(s) * (kWarps * q8_bytes);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint8_t* block = w_ptrs[r] + step_off;
            const auto* hw = reinterpret_cast<const uint16_t*>(block + 2 + first);
            const unsigned quant = __ldg(hw) | (static_cast<unsigned>(__ldg(hw + 1)) << 16);
            *reinterpret_cast<uint2*>(&smem_a[load_row0 + r][col_in_tile]) = q8_bytes_to_bf16x4(quant);
            if (sub == 0) {
                smem_sc[load_row0 + r][blk_in_tile] =
                    half_bits_to_float(__ldg(reinterpret_cast<const uint16_t*>(block)));
            }
        }
        __syncthreads();

        uint32_t b00 = 0u, b01 = 0u, b10 = 0u, b11 = 0u;
        if (valid_tok) {
            const uint16_t* xp = x_tok_base + s * kTileK;
            b00 = __ldg(reinterpret_cast<const uint32_t*>(xp));
            b01 = __ldg(reinterpret_cast<const uint32_t*>(xp + 8));
            b10 = __ldg(reinterpret_cast<const uint32_t*>(xp + 16));
            b11 = __ldg(reinterpret_cast<const uint32_t*>(xp + 24));
        }

        uint32_t a0, a1, a2, a3;
        const uint32_t p0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_a[ldm_row][ldm_col0]));
        asm volatile(
            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
            : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(p0));
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
            : "=f"(c0), "=f"(c1), "=f"(c2), "=f"(c3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b01),
              "f"(c0), "f"(c1), "f"(c2), "f"(c3));

        const uint32_t p1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_a[ldm_row][ldm_col0 + 16]));
        asm volatile(
            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
            : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(p1));
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
            : "=f"(c0), "=f"(c1), "=f"(c2), "=f"(c3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b10), "r"(b11),
              "f"(c0), "f"(c1), "f"(c2), "f"(c3));

        const float sc_lo = smem_sc[tok][warp];
        const float sc_hi = smem_sc[tok + 8][warp];
        acc0 = __fmaf_rn(sc_lo, c0, acc0);
        acc1 = __fmaf_rn(sc_lo, c1, acc1);
        acc2 = __fmaf_rn(sc_hi, c2, acc2);
        acc3 = __fmaf_rn(sc_hi, c3, acc3);
        __syncthreads();
    }

    float* red = reinterpret_cast<float*>(&smem_a[0][0]);
    red[(warp * 16 + tok) * 8 + 2 * tid4] = acc0;
    red[(warp * 16 + tok) * 8 + 2 * tid4 + 1] = acc1;
    red[(warp * 16 + tok + 8) * 8 + 2 * tid4] = acc2;
    red[(warp * 16 + tok + 8) * 8 + 2 * tid4 + 1] = acc3;
    __syncthreads();

    if (threadIdx.x < 128) {
        const int out_r = threadIdx.x >> 3;
        const int out_t = threadIdx.x & 7;
        if (out_t < m && base_row + out_r < n) {
            float sum = red[(0 * 16 + out_r) * 8 + out_t];
#pragma unroll
            for (int w = 1; w < kWarps; ++w) sum += red[(w * 16 + out_r) * 8 + out_t];
            const size_t dest = (static_cast<size_t>(out_t) * groups + grp) * n + base_row + out_r;
            if constexpr (std::is_same_v<Output, float>) output[dest] = sum;
            else output[dest] = f32_to_bf16(sum);
        }
    }
}

template <DsGgufType Format, int Batch, typename Output, typename Slices, bool ExactSum = false>
__global__ void gguf_reordered_k_gemv(
    const uint16_t* input, const __grid_constant__ Slices slices, Output* output, int n, int k, int groups) {
    const int row = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    if (row >= n) return;
    const int group = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const uint8_t* weights;
    if constexpr (std::is_same_v<Slices, DsGgufSlicePtrs>) weights = slices.slices[group];
    else weights = slices;
    const uint8_t* block = weight_row<Format>(weights, row, k);
    float sums[Batch] = {};
    for (int first = 0; first < k; first += block_values<Format>, block += block_bytes<Format>) {
        const BatchedPackedActivation<Batch> read{
            input + static_cast<size_t>(group) * k + first, static_cast<size_t>(groups) * k};
        if constexpr (ExactSum) {
            accumulate_gguf_block<Format, Batch, true, true>(
                block, lane, Batch, read, ExactWarpSubblockSum{}, sums);
        } else {
            accumulate_gguf_block<Format, Batch, true, true>(
                block, lane, Batch, read, LaneActivationSum{}, sums);
        }
    }
#pragma unroll
    for (int token = 0; token < Batch; ++token) {
        const float value = reduce_gguf_dot<Format>(sums[token]);
        if (lane == 0) {
            const size_t dest = (static_cast<size_t>(token) * groups + group) * n + row;
            if constexpr (std::is_same_v<Output, float>) output[dest] = value;
            else output[dest] = f32_to_bf16(value);
        }
    }
}

template <DsGgufType Format, int Warps, typename Output, bool Stage, bool Compact = false>
__global__ void gguf_staged_gemv_kernel(
    const uint16_t* __restrict__ input, const uint8_t* __restrict__ weights,
    Output* __restrict__ output, int n, int k) {
    extern __shared__ float activation[];
    if constexpr (Stage) {
        // One token favors the native stripe order and a single staging pass.
        stage_activation<DS_GGUF_MXFP4>(input, activation, k);
        __syncthreads();
    }

    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * Warps + (threadIdx.x >> 5);
    if (row >= n) return;
    float sum[1] = {};
    if constexpr (Stage) {
        const uint8_t* block = weight_row<Format>(weights, row, k);
        for (int first = 0; first < k; first += block_values<Format>, block += block_bytes<Format>) {
            decode_lane<Format, true>(block, lane, [&](int offset, float weight) {
                sum[0] = __fmaf_rn(activation[first + offset], weight, sum[0]);
            });
        }
        sum[0] = warp_reduce_sum(sum[0]);
    } else {
        dot_row<Format, 1, true, uint16_t, Compact>(input, weights, row, k, 1, lane, sum);
    }
    if (lane == 0) {
        if constexpr (std::is_same_v<Output, float>) {
            output[row] = sum[0];
        } else {
            output[row] = f32_to_bf16(sum[0]);
        }
    }
}

// Four output rows per CTA. A warp reuses each decoded weight across up to eight tokens.
template <DsGgufType Format, int Batch, typename Output, bool Strided = false>
__global__ void gguf_gemv_kernel(
    const uint16_t* __restrict__ input, const uint8_t* __restrict__ weights,
    Output* __restrict__ output, int m, int n, int k,
    int output_stride, const uint16_t* rounded_rows) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    if (row >= n) return;
    if constexpr (Strided) {
        if (rounded_rows && !rounded_rows[row]) return;
    }

    const int first = blockIdx.y * Batch;
    const int batch = min(Batch, m - first);
    float sums[Batch] = {};
    dot_row<Format>(input + static_cast<size_t>(first) * k, weights, row, k, batch, lane, sums);
    if (lane == 0) {
#pragma unroll
        for (int token = 0; token < Batch; ++token) {
            if (token < batch) {
                const size_t index = static_cast<size_t>(first + token) * (Strided ? output_stride : n) + row;
                if constexpr (std::is_same_v<Output, float>) {
                    output[index] = sums[token];
                } else {
                    output[index] = f32_to_bf16(sums[token]);
                }
            }
        }
    }
}

template <DsGgufType Format>
__device__ __forceinline__ void stage_compact_activation(
    const uint16_t* input, uint16_t* staged, int length, float* sums) {
    constexpr bool k_min = Format == DS_GGUF_Q4_K || Format == DS_GGUF_Q5_K;
    const bool aligned = reinterpret_cast<uintptr_t>(input) % alignof(uint4) == 0;
    if constexpr (Format == DS_GGUF_Q8_0) {
        // Keep Q8_0 compact BF16 activations contiguous so accumulate_q8_blocks
        // can issue a single 64-bit LDS.64 (uint2) per token without bank conflicts.
        for (int first = threadIdx.x * 8; first < length; first += blockDim.x * 8) {
            if (aligned) {
                reinterpret_cast<uint4*>(staged + first)[0] =
                    __ldg(reinterpret_cast<const uint4*>(input + first));
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    staged[first + j] = input[first + j];
                }
            }
        }
        return;
    }
    for (int first = threadIdx.x * 8; first < length; first += blockDim.x * 8) {
        uint4 packed{};
        if (aligned) packed = reinterpret_cast<const uint4*>(input + first)[0];
        const unsigned words[] = {packed.x, packed.y, packed.z, packed.w};
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint16_t value = aligned ? words[j / 2] >> (16 * (j % 2)) : input[first + j];
            staged[activation_index<Format>(first + j)] = value;
            if constexpr (k_min) sum += bf16_to_f32(value);
        }
        if constexpr (k_min) {
            sum += __shfl_xor_sync(__activemask(), sum, 1);
            sum += __shfl_xor_sync(__activemask(), sum, 2);
            if ((threadIdx.x & 3) == 0) sums[first / 32] = sum;
        }
    }
}

// Dense projections use one slice. Grouped attention uses one slice per head
// group with token strides that skip the other groups' inputs and outputs.
template <DsGgufType Format, int Batch, int TileK, int Warps, bool Exact, typename Output, typename Slices,
          bool Compact = Batch == 5 || Batch == 6>
__global__ void gguf_tiled_gemv_kernel(
    const uint16_t* input, const __grid_constant__ Slices slices, Output* output,
    int m, int n, int k, int groups) {
    extern __shared__ float activation[];
    const int row = blockIdx.x * Warps + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int group = blockIdx.y;
    const int first_token = blockIdx.z * Batch;
    const int batch = Exact ? Batch : min(Batch, m - first_token);
    const uint8_t* weights;
    if constexpr (std::is_same_v<Slices, const uint8_t*>) {
        weights = slices;
    } else if constexpr (std::is_same_v<Slices, DsGgufSlicePtrs>) {
        weights = slices.slices[group];
    } else {
        weights = slices[group];
    }
    constexpr bool k_min = Format == DS_GGUF_Q4_K || Format == DS_GGUF_Q5_K;
    constexpr int alignment = k_min ? 16 : 2;
    constexpr int stride = TileK + (k_min ? TileK / 32 : 0);
    constexpr bool compact = Compact;
    auto* staged_bf16 = reinterpret_cast<uint16_t*>(activation);
    auto* compact_sums = activation + Batch * TileK / 2;
    const auto read = [&](int token, int col) {
        if constexpr (compact && Format == DS_GGUF_Q8_0) {
            return bf16_to_f32(staged_bf16[token * TileK + col]);
        } else {
            const int index = activation_index<Format>(col);
            if constexpr (compact) return bf16_to_f32(staged_bf16[token * TileK + index]);
            else return activation[token * stride + index];
        }
    };
    const bool aligned = reinterpret_cast<uintptr_t>(weights) % alignment == 0;
    float sums[Batch] = {};
    for (int tile = 0; tile < k; tile += TileK) {
        const int length = min(TileK, k - tile);
        for (int token = 0; token < batch; ++token) {
            const size_t job = static_cast<size_t>(first_token + token) * groups + group;
            const auto* source = input + job * k + tile;
            if constexpr (compact) {
                stage_compact_activation<Format>(source, staged_bf16 + token * TileK, length,
                    k_min ? compact_sums + token * (TileK / 32) : nullptr);
            } else {
                auto* staged = activation + token * stride;
                stage_activation<Format>(source, staged, length, k_min ? staged + TileK : nullptr);
            }
        }
        __syncthreads();
        if (row < n) {
            const uint8_t* block = weight_row<Format>(weights, row, k) +
                static_cast<size_t>(tile / block_values<Format>) * block_bytes<Format>;
            const auto accumulate_tile = [&]<bool Aligned>() {
                int offset = 0;
                if constexpr (Format == DS_GGUF_Q8_0) {
                    for (; offset + 128 <= length; offset += 128, block += 4 * block_bytes<Format>) {
                        if constexpr (compact) {
                            accumulate_q8_blocks<Batch, Aligned, Exact>(
                                block, lane, batch, StagedCompactActivation{staged_bf16 + offset, TileK}, sums);
                        } else {
                            accumulate_q8_blocks<Batch, Aligned, Exact>(block, lane, batch, [&](int token, int col) {
                                return read(token, offset + col);
                            }, sums);
                        }
                    }
                }
                for (; offset < length; offset += block_values<Format>, block += block_bytes<Format>) {
                    accumulate_gguf_block<Format, Batch, Aligned, Exact>(block, lane, batch,
                        [&](int token, int col) {
                            return read(token, offset + col);
                        }, [&](int token, int subblock, int word, float) {
                            if (word != 0) return 0.0f;
                            const int sub = offset / 32 + subblock;
                            if constexpr (compact) return compact_sums[token * (TileK / 32) + sub];
                            else return activation[token * stride + TileK + sub];
                        }, sums);
                }
            };
            if (aligned) accumulate_tile.template operator()<true>();
            else accumulate_tile.template operator()<false>();
        }
        __syncthreads();
    }
    if (row >= n) return;
#pragma unroll
    for (int token = 0; token < Batch; ++token) {
        if (Exact || token < batch) {
            const float sum = reduce_gguf_dot<Format>(sums[token]);
            const size_t job = static_cast<size_t>(first_token + token) * groups + group;
            if (lane == 0) {
                if constexpr (std::is_same_v<Output, float>) {
                    output[job * n + row] = sum;
                } else {
                    output[job * n + row] = f32_to_bf16(sum);
                }
            }
        }
    }
}

template <DsGgufType Format, typename Output, typename Slices>
int launch_tiled_gemv(
    const uint16_t* input, Slices slices, Output* output, int m, int n, int k, int groups, cudaStream_t stream) {
    if (groups > kMaxGridY) return cudaErrorInvalidValue;
    for (int first = 0; first < m;) {
        const int count = min(m - first, kMaxGridY * kBatch);
        const auto* batch_input = input + static_cast<size_t>(first) * groups * k;
        auto* batch_output = output + static_cast<size_t>(first) * groups * n;
        const auto launch = [&]<int Batch, int Warps, bool Exact>() {
            constexpr bool compact = Batch == 5 || Batch == 6;
            constexpr int tile_k = Batch >= 5 && !compact ? 512 : 1024;
            const dim3 grid((static_cast<unsigned>(n) + Warps - 1) / Warps, groups,
                            (count + Batch - 1) / Batch);
            constexpr bool k_min = Format == DS_GGUF_Q4_K || Format == DS_GGUF_Q5_K;
            constexpr size_t shared = Batch * (tile_k * (compact ? sizeof(uint16_t) : sizeof(float))
                + (k_min ? tile_k / 32 * sizeof(float) : 0));
            gguf_tiled_gemv_kernel<Format, Batch, tile_k, Warps, Exact>
                <<<grid, Warps * kWarpSize, shared, stream>>>(
                    batch_input, slices, batch_output, count, n, k, groups);
        };
        const auto launch_batch = [&]<int Warps>() {
            if (count == 1) launch.template operator()<1, Warps, true>();
            else if (count == 2) launch.template operator()<2, Warps, true>();
            else if (count == 4) launch.template operator()<4, Warps, true>();
            else if (count == 5) launch.template operator()<5, Warps, true>();
            else if (count == 6) launch.template operator()<6, Warps, true>();
            else if (count % 8 == 0) launch.template operator()<8, Warps, true>();
            else if (count == 3) launch.template operator()<4, Warps, false>();
            else launch.template operator()<8, Warps, false>();
        };
        if (n >= 2048) launch_batch.template operator()<8>();
        else launch_batch.template operator()<4>();
        const auto status = cudaGetLastError();
        if (status != cudaSuccess) return status;
        first += count;
    }
    return cudaSuccess;
}

template <DsGgufType Format>
constexpr bool small_batch_mma_format = Format == DS_GGUF_Q8_0 || Format == DS_GGUF_Q6_K ||
    Format == DS_GGUF_Q5_K || Format == DS_GGUF_Q4_K || Format == DS_GGUF_IQ1_S ||
    Format == DS_GGUF_IQ1_M || Format == DS_GGUF_IQ2_XXS;

template <DsGgufType Format>
constexpr bool mma_iq1_format = Format == DS_GGUF_IQ1_S || Format == DS_GGUF_IQ1_M;

template <DsGgufType Format>
constexpr bool mma_iq_tile_format = Format >= DS_GGUF_IQ1_S && Format <= DS_GGUF_IQ3_S;

template <DsGgufType Format>
constexpr bool small_batch_stage_weights = mma_iq1_format<Format> || Format == DS_GGUF_IQ2_XXS;

template <DsGgufType Format>
constexpr bool mma_has_minimum = Format == DS_GGUF_Q4_K || Format == DS_GGUF_Q5_K;

template <DsGgufType Format>
constexpr int mma_min_rows = small_batch_stage_weights<Format> || Format == DS_GGUF_Q4_K ? 4 : 8;

template <DsGgufType Format>
constexpr int mma_scale_span =
    Format == DS_GGUF_Q6_K || Format == DS_GGUF_IQ1_M || Format == DS_GGUF_IQ2_S ? 16 : 32;

constexpr int kMmaChannels = 16;

template <DsGgufType Format, bool StageWeights>
struct GgufMmaWeights {
    // The odd word stride distributes rows across shared banks.
    static constexpr int stride = ((block_bytes<Format> + 3) / 4) | 1;
    uint32_t packed[StageWeights ? kMmaChannels : 1][StageWeights ? stride : 1];

    __device__ const uint8_t* row(int index) const {
        return reinterpret_cast<const uint8_t*>(packed[index]);
    }
};

template <DsGgufType Format>
__device__ __forceinline__ void stage_mma_weights(
    GgufMmaWeights<Format, true>& tile, const uint8_t* weights, int first_row, int n, int k, int base, int lane) {
    constexpr int bytes = block_bytes<Format>;
    constexpr int lanes_per_row = 8;
    const int row_lane = lane % lanes_per_row;
    __syncwarp();
    for (int row = lane / lanes_per_row; row < kMmaChannels; row += kWarpSize / lanes_per_row) {
        const auto* src = weight_row<Format>(weights, min(first_row + row, n - 1), k) +
            base / block_values<Format> * block_bytes<Format>;
        const bool halfword_aligned = reinterpret_cast<uintptr_t>(src) % alignof(uint16_t) == 0;
        const bool word_aligned = reinterpret_cast<uintptr_t>(src) % alignof(uint32_t) == 0;
#pragma unroll
        for (int offset = 0; offset < bytes; offset += lanes_per_row * 4) {
            const int byte = offset + 4 * row_lane;
            if (byte >= bytes) continue;
            uint32_t bits;
            if constexpr (bytes % 4 == 0) {
                if (word_aligned) {
                    tile.packed[row][byte / 4] = __ldg(reinterpret_cast<const uint32_t*>(src + byte));
                    continue;
                }
            }
            if (halfword_aligned) {
                const auto* halves = reinterpret_cast<const uint16_t*>(src + byte);
                bits = __ldg(halves);
                if (byte + 2 < bytes) bits |= static_cast<uint32_t>(__ldg(halves + 1)) << 16;
            } else {
                bits = load_le16(src + byte);
                if (byte + 2 < bytes) bits |= load_le16(src + byte + 2) << 16;
            }
            tile.packed[row][byte / 4] = bits;
        }
    }
    __syncwarp();
}

template <bool Staged>
__device__ __forceinline__ unsigned load_mma_halfword(const uint8_t* p) {
    if constexpr (Staged) return *reinterpret_cast<const uint16_t*>(p);
    else return load_le16(p);
}

__device__ __forceinline__ unsigned pack_bf16_pair(float x, float y) {
    unsigned packed;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(packed) : "f"(y), "f"(x));
    return packed;
}

template <DsGgufType Format, bool Staged>
__device__ __forceinline__ KQuantScales mma_quant_scales(const uint8_t* block, int col) {
    if constexpr (Format == DS_GGUF_Q4_K || Format == DS_GGUF_Q5_K) {
        return k_quant_scales(block, col / 32);
    } else if constexpr (Format == DS_GGUF_Q6_K) {
        const float delta = half_bits_to_float(load_mma_halfword<Staged>(block + 208));
        return {delta * static_cast<int8_t>(block[192 + col / 16]), 0.0f};
    } else if constexpr (Format == DS_GGUF_Q8_0) {
        return {half_bits_to_float(load_mma_halfword<Staged>(block)), 0.0f};
    } else if constexpr (Format == DS_GGUF_IQ2_XXS) {
        const int chunk = col >> 5;
        const unsigned aux = load_le32(block + 2 + 8 * chunk + 4);
        return {half_bits_to_float(load_mma_halfword<Staged>(block)) * (0.5f + (aux >> 28)) * 0.25f, 0.0f};
    } else if constexpr (Format == DS_GGUF_IQ2_S) {
        const int g = col >> 3;
        const int chunk = g >> 2;
        const int group = g & 3;
        const unsigned subscale = (block[74 + chunk] >> (4 * (group >> 1))) & 15u;
        return {half_bits_to_float(load_mma_halfword<Staged>(block)) * (0.5f + subscale) * 0.25f, 0.0f};
    } else if constexpr (Format == DS_GGUF_IQ3_XXS) {
        const int chunk = col >> 5;
        const unsigned aux = load_le32(block + 66 + 4 * chunk);
        return {half_bits_to_float(load_mma_halfword<Staged>(block)) * (0.5f + (aux >> 28)) * 0.5f, 0.0f};
    } else if constexpr (Format == DS_GGUF_IQ3_S) {
        const int chunk = col >> 5;
        const unsigned subscale = (block[106 + (chunk >> 1)] >> (4 * (chunk & 1))) & 15u;
        return {half_bits_to_float(load_mma_halfword<Staged>(block)) * (2 * subscale + 1), 0.0f};
    } else {
        const auto grid = decode_iq_grid<Format, false>(block, col / 8);
        constexpr float scale = !Staged && mma_iq1_format<Format> ? 0.125f : 1.0f;
        return {grid.scale * scale, 0.0f};
    }
}

template <DsGgufType Format, bool Staged>
__device__ __forceinline__ unsigned mma_quant_pair(const uint8_t* block, int col) {
    int q0, q1;
    if constexpr (Format == DS_GGUF_Q4_K || Format == DS_GGUF_Q5_K) {
        constexpr int offset = Format == DS_GGUF_Q5_K ? 48 : 16;
        const int stripe = col / 32;
        const int low = load_mma_halfword<Staged>(block + offset + 32 * (stripe / 2) + (col & 31));
        const int high = Format == DS_GGUF_Q5_K ? load_mma_halfword<Staged>(block + 16 + (col & 31)) : 0;
        const int pair = ((low >> (4 * (stripe & 1))) & 0x0f0f) |
                         (((high >> stripe) & 0x0101) << 4);
        q0 = pair & 255;
        q1 = pair >> 8;
    } else if constexpr (Format == DS_GGUF_Q6_K) {
        const int stripe = col / 32;
        const int low = load_mma_halfword<Staged>(block + 64 * (stripe / 4) + 32 * (stripe & 1) + (col & 31));
        const int high = load_mma_halfword<Staged>(block + 128 + 32 * (stripe / 4) + (col & 31));
        const int pair = ((low >> (4 * ((stripe >> 1) & 1))) & 0x0f0f) |
                         (((high >> (2 * (stripe & 3))) & 0x0303) << 4);
        q0 = (pair & 255) - 32;
        q1 = (pair >> 8) - 32;
    } else if constexpr (Format == DS_GGUF_Q8_0) {
        const int pair = load_mma_halfword<Staged>(block + 2 + col);
        q0 = static_cast<int8_t>(pair);
        q1 = static_cast<int8_t>(pair >> 8);
    } else {
        const auto grid = decode_iq_grid<Format, false>(block, col / 8);
        const int index = col & 7;
        if constexpr (mma_iq1_format<Format>) {
            // The direct-load path keeps the original integer fragment.
            const unsigned codes = iq1_ternary_lut.codes[grid.codes];
            const int bias = grid.signs ? -9 : -7;
            q0 = 8 * static_cast<int>((codes >> (2 * index)) & 3) + bias;
            q1 = 8 * static_cast<int>((codes >> (2 * (index + 1))) & 3) + bias;
        } else {
            q0 = (grid.codes >> (8 * index)) & 255;
            q1 = (grid.codes >> (8 * (index + 1))) & 255;
            if ((grid.signs >> index) & 1) q0 = -q0;
            if ((grid.signs >> (index + 1)) & 1) q1 = -q1;
        }
    }
    return pack_bf16_pair(static_cast<float>(q0), static_cast<float>(q1));
}

struct MmaWeightFragment {
    unsigned a0, a1, a2, a3;
};

struct MmaActivationFragment {
    unsigned b0, b1;
};

struct alignas(16) MmaIq1Tile {
    uint4 rows[kMmaChannels][2];
};

template <DsGgufType Format>
__device__ __forceinline__ uint4 load_iq_bf16_dot_values(const uint8_t* block, int g) {
    if constexpr (mma_iq1_format<Format>) {
        return load_iq1_dot_values(decode_iq_grid<Format, false>(block, g));
    } else {
        const int chunk = g >> 2;
        const int group = g & 3;
        uint4 q;
        uint32_t s;
        if constexpr (Format == DS_GGUF_IQ2_XXS) {
            const uint8_t* packed = block + 2 + 8 * chunk;
            const unsigned index = packed[group];
            const unsigned aux = load_le32(packed + 4);
            q = __ldg(reinterpret_cast<const uint4*>(iq2xxs_bf16_lut.pairs[index]));
            s = __ldg(ksigns_iq2xs + ((aux >> (7 * group)) & 127u));
        } else if constexpr (Format == DS_GGUF_IQ2_S) {
            const unsigned hi = (block[66 + chunk] >> (2 * group)) & 3u;
            const unsigned index = block[2 + g] | (hi << 8);
            q = __ldg(reinterpret_cast<const uint4*>(iq2s_bf16_lut.pairs[index]));
            s = block[34 + g];
        } else if constexpr (Format == DS_GGUF_IQ3_XXS) {
            const unsigned idx0 = block[2 + 2 * g];
            const unsigned idx1 = block[3 + 2 * g];
            const unsigned aux = load_le32(block + 66 + 4 * chunk);
            const uint2 g0 = __ldg(reinterpret_cast<const uint2*>(iq3xxs_bf16_lut.pairs[idx0]));
            const uint2 g1 = __ldg(reinterpret_cast<const uint2*>(iq3xxs_bf16_lut.pairs[idx1]));
            q = make_uint4(g0.x, g0.y, g1.x, g1.y);
            s = __ldg(ksigns_iq2xs + ((aux >> (7 * group)) & 127u));
        } else {
            // DS_GGUF_IQ3_S
            const unsigned high = block[66 + chunk] >> (2 * group);
            const unsigned idx0 = block[2 + 2 * g] | ((high & 1u) << 8);
            const unsigned idx1 = block[3 + 2 * g] | ((high & 2u) << 7);
            const uint2 g0 = __ldg(reinterpret_cast<const uint2*>(iq3s_bf16_lut.pairs[idx0]));
            const uint2 g1 = __ldg(reinterpret_cast<const uint2*>(iq3s_bf16_lut.pairs[idx1]));
            q = make_uint4(g0.x, g0.y, g1.x, g1.y);
            s = block[74 + g];
        }
        q.x ^= (s * 0x40008000u) & 0x80008000u;
        q.y ^= (s * 0x10002000u) & 0x80008000u;
        q.z ^= (s * 0x04000800u) & 0x80008000u;
        q.w ^= (s * 0x01000200u) & 0x80008000u;
        return q;
    }
}

template <DsGgufType Format, bool Staged>
__device__ __forceinline__ MmaWeightFragment load_mma_weight_fragment(
    MmaIq1Tile& unpacked, const GgufMmaWeights<Format, Staged>& packed,
    const uint8_t* p0, const uint8_t* p1, int offset, int lane) {
    if constexpr (Staged && mma_iq_tile_format<Format>) {
        // One lane expands one eight-element GGUF grid. The XOR places
        // the eight row addresses of each ldmatrix in distinct bank groups.
        const int row = lane & 15;
        const int half = lane >> 4;
        const int column = half ^ ((row & 4) >> 2);
        const uint4 values = load_iq_bf16_dot_values<Format>(packed.row(row), offset / 8 + half);
        __syncwarp();
        unpacked.rows[row][column] = values;
        __syncwarp();
        const auto address = static_cast<unsigned>(
            __cvta_generic_to_shared(&unpacked.rows[row][column]));
        MmaWeightFragment fragment;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(fragment.a0), "=r"(fragment.a1), "=r"(fragment.a2), "=r"(fragment.a3)
            : "r"(address) : "memory");
        return fragment;
    } else {
        const int col = offset + 2 * (lane & 3);
        return {
            mma_quant_pair<Format, Staged>(p0, col),
            mma_quant_pair<Format, Staged>(p1, col),
            mma_quant_pair<Format, Staged>(p0, col + 8),
            mma_quant_pair<Format, Staged>(p1, col + 8),
        };
    }
}

__device__ __forceinline__ MmaActivationFragment load_mma_activation_fragment(const uint16_t* p) {
    const auto address = static_cast<unsigned>(__cvta_generic_to_shared(p));
    MmaActivationFragment fragment;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
        : "=r"(fragment.b0), "=r"(fragment.b1) : "r"(address) : "memory");
    return fragment;
}

__device__ __forceinline__ void accumulate_gguf_mma(
    float4& dot, MmaWeightFragment a, MmaActivationFragment b) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(dot.x), "+f"(dot.y), "+f"(dot.z), "+f"(dot.w)
        : "r"(a.a0), "r"(a.a1), "r"(a.a2), "r"(a.a3), "r"(b.b0), "r"(b.b1));
}

// The integer quants fit in BF16. Apply the checkpoint scales to each
// subblock's FP32 dot so tensor-core inputs never round a scaled weight.
template <DsGgufType Format, bool staged>
__device__ __forceinline__ float4 gguf_small_batch_mma_dot(
    GgufMmaWeights<Format, staged>& packed,
    MmaIq1Tile& unpacked, const uint16_t* token_input, const uint8_t* weights,
    int first_row, int n, int k, int begin, int end, int lane) {
    constexpr int span = mma_scale_span<Format>;
    constexpr bool k_min = mma_has_minimum<Format>;
    const int token = 2 * (lane & 3);
    const int row = lane >> 2;
    const auto* w0 = weight_row<Format>(weights, min(first_row + row, n - 1), k);
    const auto* w1 = weight_row<Format>(weights, min(first_row + row + 8, n - 1), k);
    float4 result{};
    for (int base = begin; base < end; base += span) {
        const int offset = base % block_values<Format>;
        const uint8_t* p0;
        const uint8_t* p1;
        if constexpr (staged) {
            if (offset == 0) stage_mma_weights(packed, weights, first_row, n, k, base, lane);
            p0 = packed.row(row);
            p1 = packed.row(row + 8);
        } else {
            const int packed_offset = base / block_values<Format> * block_bytes<Format>;
            p0 = w0 + packed_offset;
            p1 = w1 + packed_offset;
        }
        const auto s0 = mma_quant_scales<Format, staged>(p0, offset);
        const auto s1 = mma_quant_scales<Format, staged>(p1, offset);
        float4 dot{};
        float x_sum = 0.0f;
#pragma unroll
        for (int j = 0; j < span; j += 16) {
            unsigned b0 = 0, b1 = 0;
            if (token_input) {
                const auto* x = reinterpret_cast<const unsigned*>(token_input + base + j + token);
                b0 = __ldg(x);
                b1 = __ldg(x + 4);
            }
            const auto a = load_mma_weight_fragment(unpacked, packed, p0, p1, offset + j, lane);
            accumulate_gguf_mma(dot, a, {b0, b1});
            if constexpr (k_min) {
                x_sum += __uint_as_float(b0 << 16) + __uint_as_float(b0 & 0xffff0000u) +
                         __uint_as_float(b1 << 16) + __uint_as_float(b1 & 0xffff0000u);
            }
        }
        if constexpr (k_min) {
            x_sum += __shfl_xor_sync(0xffffffffu, x_sum, 1);
            x_sum += __shfl_xor_sync(0xffffffffu, x_sum, 2);
            const float x0 = __shfl_sync(0xffffffffu, x_sum, 4 * token);
            const float x1 = __shfl_sync(0xffffffffu, x_sum, 4 * (token + 1));
            result.x = __fmaf_rn(-s0.minimum, x0, result.x);
            result.y = __fmaf_rn(-s0.minimum, x1, result.y);
            result.z = __fmaf_rn(-s1.minimum, x0, result.z);
            result.w = __fmaf_rn(-s1.minimum, x1, result.w);
        }
        result.x = __fmaf_rn(s0.delta, dot.x, result.x);
        result.y = __fmaf_rn(s0.delta, dot.y, result.y);
        result.z = __fmaf_rn(s1.delta, dot.z, result.z);
        result.w = __fmaf_rn(s1.delta, dot.w, result.w);
    }
    return result;
}

// Each warp owns a 16-channel weight tile and reuses it across token tiles.
constexpr int kMmaPanelK = 128;
constexpr int kMmaPanelStride = kMmaPanelK + 8;

template <bool MatrixLoad>
__device__ __forceinline__ int mma_activation_index(int token, int col) {
    if constexpr (MatrixLoad) return token * kMmaPanelK + (col ^ ((token & 7) * 8));
    else return token * kMmaPanelStride + col;
}

template <DsGgufType Format, int Tiles, int Warps, bool Staged>
struct GgufMmaPanel {
    static constexpr bool matrix_load = Staged && mma_iq_tile_format<Format>;
    static constexpr int stride = matrix_load ? kMmaPanelK : kMmaPanelStride;
    alignas(16) uint16_t activation[Tiles * 8 * stride];
    GgufMmaWeights<Format, Staged> weights[Staged ? Warps : 1];
    MmaIq1Tile unpacked[mma_iq_tile_format<Format> ? Warps : 1];
};

template <DsGgufType Format, int Tiles, int Warps, bool Staged, typename Read, typename Finish>
__device__ __forceinline__ void gguf_prefill_mma_dot(
    GgufMmaPanel<Format, Tiles, Warps, Staged>& panel,
    const uint8_t* weights, int first_row, int n, int k, int count, Read read, Finish finish) {
    constexpr int span = mma_scale_span<Format>;
    constexpr bool k_min = mma_has_minimum<Format>;
    constexpr bool matrix_load = Staged && mma_iq_tile_format<Format>;
    const int lane = threadIdx.x & 31;
    const int row = first_row + (lane >> 2);
    const int token = 2 * (lane & 3);
    const auto* w0 = weight_row<Format>(weights, min(row, n - 1), k);
    const auto* w1 = weight_row<Format>(weights, min(row + 8, n - 1), k);
    const int warp = threadIdx.x / kWarpSize;
    auto& packed = panel.weights[Staged ? warp : 0];
    auto& unpacked = panel.unpacked[mma_iq_tile_format<Format> ? warp : 0];
    float4 result[Tiles]{};

    for (int panel_k = 0; panel_k < k; panel_k += kMmaPanelK) {
        for (int i = threadIdx.x; i < Tiles * 8 * (kMmaPanelK / 8); i += Warps * kWarpSize) {
            const int t = i / (kMmaPanelK / 8);
            const int col = (i % (kMmaPanelK / 8)) * 8;
            const uint4 value = t < count ?
                *reinterpret_cast<const uint4*>(read(t) + panel_k + col) : uint4{};
            *reinterpret_cast<uint4*>(panel.activation + mma_activation_index<matrix_load>(t, col)) = value;
        }
        __syncthreads();
        if constexpr (Staged) {
            if (panel_k % block_values<Format> == 0) {
                stage_mma_weights(packed, weights, first_row, n, k, panel_k, lane);
            }
        }
        for (int base = 0; base < kMmaPanelK; base += span) {
            const int offset = (panel_k + base) % block_values<Format>;
            const int packed_offset = (panel_k + base) / block_values<Format> * block_bytes<Format>;
            const auto* p0 = Staged ? packed.row(lane >> 2) : w0 + packed_offset;
            const auto* p1 = Staged ? packed.row((lane >> 2) + 8) : w1 + packed_offset;
            const auto s0 = mma_quant_scales<Format, Staged>(p0, offset);
            const auto s1 = mma_quant_scales<Format, Staged>(p1, offset);
            float4 dot[Tiles]{};
            float x_sum[Tiles]{};
#pragma unroll
            for (int j = 0; j < span; j += 16) {
                const auto a = load_mma_weight_fragment(unpacked, packed, p0, p1, offset + j, lane);
#pragma unroll
                for (int t = 0; t < Tiles; ++t) {
                    if constexpr (Tiles > 2) {
                        if (8 * t >= count) continue;
                    }
                    MmaActivationFragment b;
                    if constexpr (matrix_load) {
                        // Activations are rows of K values, which form the columns of MMA B.
                        const int activation = mma_activation_index<true>(
                            8 * t + (lane & 7), base + j + (lane & 8));
                        b = load_mma_activation_fragment(panel.activation + activation);
                    } else {
                        const int activation = mma_activation_index<false>(
                            8 * t + (lane >> 2), base + j + token);
                        const auto* x = reinterpret_cast<const unsigned*>(panel.activation + activation);
                        b = {x[0], x[4]};
                    }
                    accumulate_gguf_mma(dot[t], a, b);
                    const auto [b0, b1] = b;
                    if constexpr (k_min) {
                        x_sum[t] += __uint_as_float(b0 << 16) + __uint_as_float(b0 & 0xffff0000u) +
                                    __uint_as_float(b1 << 16) + __uint_as_float(b1 & 0xffff0000u);
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < Tiles; ++t) {
                auto& sum = result[t];
                if constexpr (k_min) {
                    float x = x_sum[t];
                    x += __shfl_xor_sync(0xffffffffu, x, 1);
                    x += __shfl_xor_sync(0xffffffffu, x, 2);
                    const float x0 = __shfl_sync(0xffffffffu, x, 4 * token);
                    const float x1 = __shfl_sync(0xffffffffu, x, 4 * (token + 1));
                    sum.x = __fmaf_rn(-s0.minimum, x0, sum.x);
                    sum.y = __fmaf_rn(-s0.minimum, x1, sum.y);
                    sum.z = __fmaf_rn(-s1.minimum, x0, sum.z);
                    sum.w = __fmaf_rn(-s1.minimum, x1, sum.w);
                }
                sum.x = __fmaf_rn(s0.delta, dot[t].x, sum.x);
                sum.y = __fmaf_rn(s0.delta, dot[t].y, sum.y);
                sum.z = __fmaf_rn(s1.delta, dot[t].z, sum.z);
                sum.w = __fmaf_rn(s1.delta, dot[t].w, sum.w);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int t = 0; t < Tiles; ++t) {
        finish(8 * t + token, row, result[t].x);
        finish(8 * t + token + 1, row, result[t].y);
        finish(8 * t + token, row + 8, result[t].z);
        finish(8 * t + token + 1, row + 8, result[t].w);
    }
}

template <DsGgufType Format, int Tiles, int Warps, bool Staged, typename Output, typename Slices>
__global__ void gguf_prefill_mma_kernel(
    const uint16_t* input, const __grid_constant__ Slices slices,
    Output* output, int m, int n, int k, int groups) {
    __shared__ GgufMmaPanel<Format, Tiles, Warps, Staged> panel;
    const int group = blockIdx.z;
    const int first_token = blockIdx.y * 8 * Tiles;
    const int count = min(m - first_token, 8 * Tiles);
    const int row = (blockIdx.x * Warps + (threadIdx.x >> 5)) * kMmaChannels;
    const uint8_t* weights;
    if constexpr (std::is_same_v<Slices, const uint8_t*>) weights = slices;
    else weights = slices.slices[group];
    gguf_prefill_mma_dot<Format>(panel, weights, row, n, k, count,
        [&](int token) { return input + (static_cast<size_t>(first_token + token) * groups + group) * k; },
        [&](int token, int channel, float value) {
            if (token >= count || channel >= n) return;
            const size_t i = (static_cast<size_t>(first_token + token) * groups + group) * n + channel;
            if constexpr (std::is_same_v<Output, float>) output[i] = value;
            else output[i] = f32_to_bf16(value);
        });
}

bool prefill_mma_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("DS_GGUF_PREFILL_MMA");
        return !value || std::strcmp(value, "0") != 0;
    }();
    return enabled;
}

template <DsGgufType Format, typename Output, typename Slices>
int launch_prefill_mma(const uint16_t* input, Slices slices, Output* output,
                       int m, int n, int k, int groups, ds_stream_t stream) {
    const auto launch = [&]<int Tiles, int Warps, bool Staged>() {
        constexpr unsigned channels = Warps * kMmaChannels;
        constexpr int tokens = Tiles * 8;
        const dim3 grid((static_cast<unsigned>(n) + channels - 1) / channels, (m + tokens - 1) / tokens, groups);
        gguf_prefill_mma_kernel<Format, Tiles, Warps, Staged>
            <<<grid, Warps * kWarpSize, 0, static_cast<cudaStream_t>(stream)>>>(
                input, slices, output, m, n, k, groups);
        return cudaGetLastError();
    };
    if constexpr (Format == DS_GGUF_Q4_K || Format == DS_GGUF_Q5_K) {
        // Giant Q4_K query and output projections benefit from the wider
        // CTA. The general Q4_K fixture favors four warps.
        const bool wide_shape = Format != DS_GGUF_Q4_K ||
            (n == 32768 && k == 1280) || (n == 5120 && k == 8192);
        if (wide_shape && m >= 256 && n >= 512) {
            return launch.template operator()<4, 8, true>();
        }
    }
    if constexpr (mma_iq1_format<Format>) {
        if (m >= 256) return launch.template operator()<4, 8, true>();
    }
    if constexpr (std::is_same_v<Slices, DsGgufSlicePtrs>) {
        if constexpr (Format == DS_GGUF_Q5_K) {
            if (m <= 32) return launch.template operator()<2, 4, true>();
        }
    } else if constexpr (mma_has_minimum<Format>) {
        if (m < 128) return launch.template operator()<4, 4, false>();
    }
    return launch.template operator()<4, 4, Format != DS_GGUF_Q8_0>();
}

template <DsGgufType Format, bool Grouped = false>
bool prefill_mma_shape(const uint16_t* input, int m, int k) {
    constexpr bool use_larger_tile = !Grouped && (Format == DS_GGUF_Q5_K || Format == DS_GGUF_Q6_K);
    constexpr int min_rows = use_larger_tile ? 32 : 16;
    return m >= min_rows && m <= kMaxGridY * 32 && k % kMmaPanelK == 0 &&
           reinterpret_cast<uintptr_t>(input) % alignof(uint4) == 0;
}

template <DsGgufType Format, bool staged = small_batch_stage_weights<Format>, typename Output, typename Slices>
__global__ void gguf_small_batch_mma_kernel(
    const uint16_t* input, const __grid_constant__ Slices slices,
    Output* output, int m, int n, int k, int groups) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int first_row = blockIdx.x * kMmaChannels;
    const int row = first_row + (lane >> 2);
    const int group = blockIdx.y;
    const int input_token = lane >> 2;
    const uint8_t* weights;
    if constexpr (std::is_same_v<Slices, const uint8_t*>) {
        weights = slices;
    } else if constexpr (std::is_same_v<Slices, DsGgufSlicePtrs>) {
        weights = slices.slices[group];
    } else {
        weights = slices[group];
    }
    const auto* source = input_token < m ?
        input + (static_cast<size_t>(input_token) * groups + group) * k : nullptr;
    // Share complete GGUF blocks among the warp's sixteen output channels.
    constexpr int span = staged ? block_values<Format> : mma_scale_span<Format>;
    const int blocks = k / span;
    __shared__ GgufMmaWeights<Format, staged> packed[staged ? kWarpsPerBlock : 1];
    __shared__ MmaIq1Tile unpacked[mma_iq_tile_format<Format> ? kWarpsPerBlock : 1];
    const float4 result = gguf_small_batch_mma_dot<Format>(
        packed[staged ? warp : 0], unpacked[mma_iq_tile_format<Format> ? warp : 0],
        source, weights, first_row, n, k,
        (blocks * warp / kWarpsPerBlock) * span,
        (blocks * (warp + 1) / kWarpsPerBlock) * span, lane);
    __shared__ float4 partials[kWarpsPerBlock][kWarpSize];
    partials[warp][lane] = result;
    __syncthreads();
    if (warp != 0) return;
    float4 sums = result;
#pragma unroll
    for (int i = 1; i < kWarpsPerBlock; ++i) {
        const auto p = partials[i][lane];
        sums.x += p.x;
        sums.y += p.y;
        sums.z += p.z;
        sums.w += p.w;
    }
    const int token = 2 * (lane & 3);
    const auto store = [&](int t, int r, float value) {
        if (t >= m || r >= n) return;
        const size_t index = (static_cast<size_t>(t) * groups + group) * n + r;
        if constexpr (std::is_same_v<Output, float>) output[index] = value;
        else output[index] = f32_to_bf16(value);
    };
    store(token, row, sums.x);
    store(token + 1, row, sums.y);
    store(token, row + 8, sums.z);
    store(token + 1, row + 8, sums.w);
}

template <DsGgufType Format>
bool small_batch_mma_enabled(int rows) {
    return rows >= mma_min_rows<Format>;
}

template <DsGgufType Format, typename Output, typename Slices>
int launch_staged_k_mma(const uint16_t* input, Slices weights, Output* output,
                        int m, int n, int k, int groups, cudaStream_t stream) {
    const dim3 grid((static_cast<unsigned>(n) + 15) / 16, groups);
    gguf_small_batch_mma_kernel<Format, true><<<grid, kThreads, 0, stream>>>(
        input, weights, output, m, n, k, groups);
    return cudaGetLastError();
}

bool staged_k_mma_shape(int m, int n, int k, const uint16_t* input) {
    return m >= 4 && m <= 8 && n >= 128 && k >= 512 && k % 256 == 0 &&
           reinterpret_cast<uintptr_t>(input) % sizeof(unsigned) == 0 &&
           !gguf_exact_reference() && small_batch_mma_enabled<DS_GGUF_Q4_K>(m);
}

template <DsGgufType Format, typename Output>
int launch_gemv(
    const uint16_t* input, const uint8_t* weights, Output* output,
    int m, int n, int k, ds_stream_t stream) {
    if (m <= 0 || n <= 0 || k <= 0 || k % block_values<Format> || !input || !weights || !output) {
        return cudaErrorInvalidValue;
    }
    const unsigned rows = (static_cast<unsigned>(n) + kWarpsPerBlock - 1) / kWarpsPerBlock;
    const auto st = static_cast<cudaStream_t>(stream);
    constexpr size_t align = Format == DS_GGUF_Q4_K || Format == DS_GGUF_Q5_K ? 16 : 2;
    if constexpr (Format == DS_GGUF_Q4_K || Format == DS_GGUF_Q5_K) {
        if ((m == 4 || m == 5 || m == 6) &&
            reinterpret_cast<uintptr_t>(weights) % align == 0 &&
            reinterpret_cast<uintptr_t>(input) % alignof(uint4) == 0) {
            if ((m == 5 || m == 6) && gguf_reordered_verify_enabled()) {
                if (m == 5) {
                    gguf_reordered_k_gemv<Format, 5, Output, const uint8_t*, false><<<rows, kThreads, 0, st>>>(
                        input, weights, output, n, k, 1);
                } else {
                    gguf_reordered_k_gemv<Format, 6, Output, const uint8_t*, false><<<rows, kThreads, 0, st>>>(
                        input, weights, output, n, k, 1);
                }
                return cudaGetLastError();
            }
            if constexpr (Format == DS_GGUF_Q5_K) {
                if (!staged_k_mma_shape(m, n, k, input) && !gguf_exact_reference()) {
                    if (m == 4) {
                        gguf_reordered_k_gemv<Format, 4, Output, const uint8_t*, true><<<rows, kThreads, 0, st>>>(
                            input, weights, output, n, k, 1);
                    } else if (m == 5) {
                        gguf_reordered_k_gemv<Format, 5, Output, const uint8_t*, true><<<rows, kThreads, 0, st>>>(
                            input, weights, output, n, k, 1);
                    } else {
                        gguf_reordered_k_gemv<Format, 6, Output, const uint8_t*, true><<<rows, kThreads, 0, st>>>(
                            input, weights, output, n, k, 1);
                    }
                    return cudaGetLastError();
                }
            }
        }
    }
    if constexpr (Format == DS_GGUF_Q6_K) {
        if ((m == 1 || m == 2 || m == 4 || m == 5 || m == 6) && !gguf_exact_reference() &&
            reinterpret_cast<uintptr_t>(weights) % align == 0 &&
            reinterpret_cast<uintptr_t>(input) % alignof(uint4) == 0) {
            const bool fast_q6k = (k % 512 == 0) && (reinterpret_cast<uintptr_t>(weights) % 4 == 0);
            if (m == 1) {
                if (fast_q6k) {
                    ensure_max_l1_carveout(gguf_q6k_fast_gemv<Output, 1, 8>);
                    const unsigned grid_n = (static_cast<unsigned>(n) + 15u) / 16u;
                    gguf_q6k_fast_gemv<Output, 1, 8><<<grid_n, 8 * kWarpSize, 0, st>>>(
                        input, weights, output, n, k);
                } else {
                    gguf_reordered_k_gemv<Format, 1, Output, const uint8_t*, true><<<rows, kThreads, 0, st>>>(
                        input, weights, output, n, k, 1);
                }
            } else if (m == 2) {
                if (fast_q6k) {
                    ensure_max_l1_carveout(gguf_q6k_fast_gemv<Output, 2, 8>);
                    const unsigned grid_n = (static_cast<unsigned>(n) + 15u) / 16u;
                    gguf_q6k_fast_gemv<Output, 2, 8><<<grid_n, 8 * kWarpSize, 0, st>>>(
                        input, weights, output, n, k);
                } else if (k % 256 == 0) {
                    const unsigned rows8 = (static_cast<unsigned>(n) + 7u) / 8u;
                    gguf_q6k_staged_gemv<Output, 2><<<rows8, 8 * kWarpSize, 0, st>>>(
                        input, weights, output, n, k);
                } else {
                    gguf_reordered_k_gemv<Format, 2, Output, const uint8_t*, true><<<rows, kThreads, 0, st>>>(
                        input, weights, output, n, k, 1);
                }
            } else if (m == 4) {
                gguf_reordered_k_gemv<Format, 4, Output, const uint8_t*, true><<<rows, kThreads, 0, st>>>(
                    input, weights, output, n, k, 1);
            } else if (m == 5) {
                if (fast_q6k) {
                    ensure_max_l1_carveout(gguf_q6k_fast_gemv<Output, 5, 4>);
                    const unsigned grid_n = (static_cast<unsigned>(n) + 7u) / 8u;
                    gguf_q6k_fast_gemv<Output, 5, 4><<<grid_n, 4 * kWarpSize, 0, st>>>(
                        input, weights, output, n, k);
                } else if (k % 256 == 0) {
                    const unsigned rows8 = (static_cast<unsigned>(n) + 7u) / 8u;
                    gguf_q6k_staged_gemv<Output, 5><<<rows8, 8 * kWarpSize, 0, st>>>(
                        input, weights, output, n, k);
                } else {
                    gguf_reordered_k_gemv<Format, 5, Output, const uint8_t*, true><<<rows, kThreads, 0, st>>>(
                        input, weights, output, n, k, 1);
                }
            } else {
                if (fast_q6k) {
                    ensure_max_l1_carveout(gguf_q6k_fast_gemv<Output, 6, 4>);
                    const unsigned grid_n = (static_cast<unsigned>(n) + 7u) / 8u;
                    gguf_q6k_fast_gemv<Output, 6, 4><<<grid_n, 4 * kWarpSize, 0, st>>>(
                        input, weights, output, n, k);
                } else {
                    gguf_reordered_k_gemv<Format, 6, Output, const uint8_t*, true><<<rows, kThreads, 0, st>>>(
                        input, weights, output, n, k, 1);
                }
            }
            return cudaGetLastError();
        }
    }
    if constexpr (Format == DS_GGUF_Q8_0) {
        if (!gguf_exact_reference() && reinterpret_cast<uintptr_t>(weights) % 2 == 0) {
            if (m == 1 && k % 128 == 0 && reinterpret_cast<uintptr_t>(input) % alignof(uint2) == 0) {
                gguf_q8_0_m1_kernel<Output, const uint8_t*><<<rows, kThreads, 0, st>>>(
                    input, weights, output, n, k);
                return cudaGetLastError();
            }
            if (m >= 2 && m <= 8 && k % 256 == 0 && reinterpret_cast<uintptr_t>(input) % 4 == 0) {
                const unsigned grid_n = (static_cast<unsigned>(n) + 15u) / 16u;
                gguf_q8_0_tc_gemv_kernel<Output, const uint8_t*><<<grid_n, 8 * kWarpSize, 0, st>>>(
                    input, weights, output, m, n, k, 1);
                return cudaGetLastError();
            }
        }
    }
    if constexpr (Format == DS_GGUF_Q4_K || Format == DS_GGUF_Q5_K) {
        if ((m == 1 || m == 2) && k % 256 == 0 && !gguf_exact_reference() &&
            reinterpret_cast<uintptr_t>(weights) % align == 0 &&
            reinterpret_cast<uintptr_t>(input) % alignof(uint4) == 0) {
            if (n <= 2048 && k >= 1024) {
                const unsigned grid_n = (static_cast<unsigned>(n) + 3u) / 4u;
                gguf_kquant_diag4_mma_kernel<Format, 4, true, Output, const uint8_t*>
                    <<<grid_n, kThreads, 0, st>>>(input, weights, output, m, n, k, 1);
            } else {
                const unsigned grid_n = (static_cast<unsigned>(n) + 15u) / 16u;
                gguf_kquant_diag4_mma_kernel<Format, 4, false, Output, const uint8_t*>
                    <<<grid_n, kThreads, 0, st>>>(input, weights, output, m, n, k, 1);
            }
            return cudaGetLastError();
        }
    }
    if (m == 1 && k <= kMaxStagedK && reinterpret_cast<uintptr_t>(weights) % align == 0 &&
        reinterpret_cast<uintptr_t>(input) % alignof(uint4) == 0) {
        if constexpr (Format == DS_GGUF_Q4_K || Format == DS_GGUF_Q5_K) {
            if (!gguf_exact_reference() && k % 256 == 0) {
                if constexpr (Format == DS_GGUF_Q4_K) {
                    if (n >= 16384 && k <= 2048) {
                        const unsigned grid2 = (static_cast<unsigned>(n) + 7u) / 8u;
                        gguf_kquant_bias128_m1_kernel<Format, 4, 2, Output, const uint8_t*>
                            <<<grid2, kThreads, 0, st>>>(input, weights, output, n, k);
                        return cudaGetLastError();
                    }
                }
                gguf_kquant_bias128_m1_kernel<Format, 4, 1, Output, const uint8_t*>
                    <<<rows, kThreads, 0, st>>>(input, weights, output, n, k);
                return cudaGetLastError();
            }
            // Exact-reference fallback preserves the legacy scalar/staged order.
            if (k < 4096) {
                const size_t shared_bytes = k * sizeof(float);
                if (n > 1280) {
                    gguf_staged_gemv_kernel<Format, 8, Output, true><<<(n + 7u) / 8, 256, shared_bytes, st>>>(
                        input, weights, output, n, k);
                } else {
                    gguf_staged_gemv_kernel<Format, 4, Output, true><<<rows, kThreads, shared_bytes, st>>>(
                        input, weights, output, n, k);
                }
                return cudaGetLastError();
            }
        }
        constexpr bool packed = Format == DS_GGUF_Q4_K || Format == DS_GGUF_Q5_K;
        gguf_staged_gemv_kernel<Format, 4, Output, false, packed><<<rows, kThreads, 0, st>>>(
            input, weights, output, n, k);
        return cudaGetLastError();
    }
    if constexpr (Format == DS_GGUF_Q4_K || Format == DS_GGUF_Q5_K) {
        if (m == 2 && k <= kMaxStagedK && k % 256 == 0 && !gguf_exact_reference() &&
            reinterpret_cast<uintptr_t>(weights) % align == 0 &&
            reinterpret_cast<uintptr_t>(input) % alignof(uint4) == 0) {
            gguf_kquant_bias128_m2_kernel<Format, 4, Output, const uint8_t*>
                <<<rows, kThreads, 0, st>>>(input, weights, output, n, k, 1);
            return cudaGetLastError();
        }
    }
    if constexpr (mma_has_minimum<Format>) {
        if (staged_k_mma_shape(m, n, k, input)) {
            return launch_staged_k_mma<Format>(input, weights, output, m, n, k, 1, st);
        }
    }
    if constexpr (small_batch_mma_format<Format>) {
        if (m >= 2 && m <= 8 && k >= 512 && n >= 128 &&
            reinterpret_cast<uintptr_t>(input) % sizeof(unsigned) == 0 && small_batch_mma_enabled<Format>(m)) {
            const dim3 grid((static_cast<unsigned>(n) + 15) / 16);
            gguf_small_batch_mma_kernel<Format><<<grid, kThreads, 0, st>>>(input, weights, output, m, n, k, 1);
            return cudaGetLastError();
        }
    }
    if (k >= 512) return launch_tiled_gemv<Format>(input, weights, output, m, n, k, 1, st);
    if (m == 1) {
        gguf_gemv_kernel<Format, 1><<<rows, kThreads, 0, st>>>(input, weights, output, m, n, k, n, nullptr);
        return cudaGetLastError();
    }
    for (int first = 0; first < m;) {
        const int count = min(m - first, kMaxGridY * kBatch);
        const dim3 grid(rows, (count + kBatch - 1) / kBatch);
        const auto* batch_input = input + static_cast<size_t>(first) * k;
        auto* batch_output = output + static_cast<size_t>(first) * n;
        gguf_gemv_kernel<Format, kBatch><<<grid, kThreads, 0, st>>>(
            batch_input, weights, batch_output, count, n, k, n, nullptr);
        const auto status = cudaGetLastError();
        if (status != cudaSuccess) return status;
        first += count;
    }
    return cudaSuccess;
}

template <DsGgufType Format, bool Half = false>
__global__ void gguf_dequant_kernel(const uint8_t* weights, uint16_t* output, size_t blocks) {
    const int lane = threadIdx.x & 31;
    for (size_t i = static_cast<size_t>(blockIdx.x) * kWarpsPerBlock + (threadIdx.x >> 5);
         i < blocks; i += static_cast<size_t>(gridDim.x) * kWarpsPerBlock) {
        decode_lane<Format>(weights + i * block_bytes<Format>, lane, [&](int offset, float value) {
            output[i * block_values<Format> + offset] =
                Half ? __half_as_ushort(__float2half_rn(value)) : f32_to_bf16(value);
        });
    }
}

template <DsGgufType Format, bool Aligned>
__global__ void gguf_dequant_iq_bf16_kernel(
    const uint8_t* weights, uint4* output, size_t blocks) {
    const int lane = threadIdx.x & 31;
    for (size_t i = static_cast<size_t>(blockIdx.x) * kWarpsPerBlock + (threadIdx.x >> 5);
         i < blocks; i += static_cast<size_t>(gridDim.x) * kWarpsPerBlock) {
        unsigned pairs[4];
        float lo = 0.0f;
        decode_lane<Format, Aligned>(weights + i * block_bytes<Format>, lane, [&](int offset, float value) {
            const int j = offset & 7;
            if ((j & 1) == 0) lo = value;
            else pairs[j >> 1] = pack_bf16_pair(lo, value);
        });
        output[i * kWarpSize + lane] = make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
    }
}

template <DsGgufType Format>
__global__ void gguf_dequant_k_bf16_kernel(
    const uint8_t* weights, uint4* output, size_t blocks) {
    const int lane = threadIdx.x & 31;
    const int subblock = lane / 4;
    const int first_value = 8 * (lane % 4);
    constexpr int nibble_offset = Format == DS_GGUF_Q5_K ? 48 : 16;
    for (size_t i = static_cast<size_t>(blockIdx.x) * kWarpsPerBlock + (threadIdx.x >> 5);
         i < blocks; i += static_cast<size_t>(gridDim.x) * kWarpsPerBlock) {
        const auto* block = weights + i * block_bytes<Format>;
        const auto scales = aligned_k_quant_scales(__ldg(reinterpret_cast<const uint4*>(block)), subblock);
        const uint2 low = __ldg(reinterpret_cast<const uint2*>(
            block + nibble_offset + 32 * (subblock / 2) + first_value));
        uint2 high{};
        if constexpr (Format == DS_GGUF_Q5_K) {
            high = __ldg(reinterpret_cast<const uint2*>(block + 16 + first_value));
        }
        const unsigned low_words[] = {low.x, low.y};
        const unsigned high_words[] = {high.x, high.y};
        const int nibble = 4 * (subblock % 2);
        const auto value = [&](int j) {
            const int byte = 8 * (j % 4);
            const int quant = ((low_words[j / 4] >> (byte + nibble)) & 15) |
                              (((high_words[j / 4] >> (byte + subblock)) & 1) << 4);
            return __fsub_rn(__fmul_rn(scales.delta, quant), scales.minimum);
        };
        output[i * kWarpSize + lane] = make_uint4(
            pack_bf16_pair(value(0), value(1)), pack_bf16_pair(value(2), value(3)),
            pack_bf16_pair(value(4), value(5)), pack_bf16_pair(value(6), value(7)));
    }
}

// Mark each row whose weights require native FP32 correction.
template <DsGgufType Format>
__global__ void gguf_stage_prefill_weights(
    const uint8_t* weights, uint16_t* output, uint16_t* rounded_rows, int k) {
    const unsigned row = blockIdx.x;
    const int blocks = k / block_values<Format>;
    const uint8_t* packed = weights + static_cast<size_t>(row) * blocks * block_bytes<Format>;
    uint16_t* staged = output + static_cast<size_t>(row) * k;
    bool rounded = false;
    for (int block = threadIdx.x >> 5; block < blocks; block += kWarpsPerBlock) {
        decode_lane<Format>(packed + static_cast<size_t>(block) * block_bytes<Format>,
                            threadIdx.x & 31, [&](int offset, float value) {
            const int index = block * block_values<Format> + offset;
            const uint16_t bits = f32_to_bf16(value);
            staged[index] = bits;
            rounded |= (__float_as_uint(value) != static_cast<unsigned>(bits) << 16);
        });
    }
    const bool row_rounded = __syncthreads_or(rounded);
    if (threadIdx.x == 0) rounded_rows[row] = row_rounded;
}

template <DsGgufType Format>
__global__ void gguf_tensor_prefill_correction(
    const uint16_t* input, const uint8_t* weights, uint16_t* output,
    const uint16_t* rounded_weights,
    int m, int n, int k, int output_stride);

template <DsGgufType Format>
int launch_bf16_prefill_tiles(
    const uint16_t* input, const uint8_t* weights, uint16_t* output,
    uint16_t* scratch, int m, int n, int k, int tile, ds_stream_t stream) {
    const size_t row_bytes = static_cast<size_t>(k / block_values<Format>) * block_bytes<Format>;
    for (int first = 0; first < n; first += tile) {
        const int rows = min(n - first, tile);
        int status = ds_gguf_dequant_to_bf16(
            Format, weights + static_cast<size_t>(first) * row_bytes, scratch, rows, k, stream);
        if (status != cudaSuccess) return status;
        status = ds_cublaslt_bf16_gemm_bf16_strided(input, scratch, output + first, m, rows, k, n, stream);
        if (status != cudaSuccess) return status;
    }
    return cudaSuccess;
}

template <DsGgufType Format>
int launch_prefill(
    const uint16_t* input, const uint8_t* weights, uint16_t* output,
    uint16_t* scratch, size_t scratch_elems, int m, int n, int k, ds_stream_t stream) {
    if (k % block_values<Format>) return cudaErrorInvalidValue;
    // Tensor Core algorithms expect sufficient alignment on both the tile
    // columns and the row strides into the full output.
    const auto addresses = reinterpret_cast<uintptr_t>(input) |
        reinterpret_cast<uintptr_t>(output) | reinterpret_cast<uintptr_t>(scratch);
    const int tile_rows = static_cast<int>(min(static_cast<size_t>(n), scratch_elems / (k + size_t{1})));
    if (m == 1 || tile_rows < 8 || n % 8 != 0 || addresses % 16 != 0) {
        return launch_gemv<Format>(input, weights, output, m, n, k, stream);
    }

    if constexpr (Format != DS_GGUF_MXFP4) {
        if (prefill_mma_enabled() && prefill_mma_shape<Format>(input, m, k)) {
            return launch_prefill_mma<Format>(input, weights, output, m, n, k, 1, stream);
        }
    }
    const int tile = tile_rows - tile_rows % 8;
    const size_t weight_row_bytes = static_cast<size_t>(k / block_values<Format>) * block_bytes<Format>;
    const auto st = static_cast<cudaStream_t>(stream);
    for (int first_row = 0; first_row < n;) {
        const int rows = min(n - first_row, tile);
        const uint8_t* packed = weights + static_cast<size_t>(first_row) * weight_row_bytes;
        uint16_t* rounded = scratch + static_cast<size_t>(rows) * k;
        gguf_stage_prefill_weights<Format><<<rows, kThreads, 0, st>>>(packed, scratch, rounded, k);
        auto status = cudaGetLastError();
        if (status != cudaSuccess) return status;
        const int gemm_status = ds_cublaslt_bf16_gemm_bf16_strided(
            input, scratch, output + first_row, m, rows, k, n, stream);
        if (gemm_status != cudaSuccess && gemm_status != cudaErrorNotSupported) return gemm_status;

        // Recompute rows with weights that do not fit BF16 using the native
        // decoder and FP32 accumulation. Also cover shapes without an LT plan.
        const uint16_t* correction = gemm_status == cudaSuccess ? rounded : nullptr;
        if constexpr (Format != DS_GGUF_MXFP4) {
            if (m >= kTensorRows && m <= kMaxGridY * kTensorRows && k % kTensorK == 0) {
                const dim3 grid((rows + kTensorRows - 1) / kTensorRows,
                                (m + kTensorRows - 1) / kTensorRows);
                gguf_tensor_prefill_correction<Format><<<grid, kThreads, 0, st>>>(
                    input, packed, output + first_row, correction, m, rows, k, n);
                status = cudaGetLastError();
                if (status != cudaSuccess) return status;
                first_row += rows;
                continue;
            }
        }
        for (int first_token = 0; first_token < m;) {
            const int count = min(m - first_token, kMaxGridY * kBatch);
            const dim3 grid((static_cast<unsigned>(rows) + kWarpsPerBlock - 1) / kWarpsPerBlock, (count + kBatch - 1) / kBatch);
            gguf_gemv_kernel<Format, kBatch, uint16_t, true><<<grid, kThreads, 0, st>>>(
                input + static_cast<size_t>(first_token) * k, packed,
                output + static_cast<size_t>(first_token) * n + first_row, count, rows, k, n, correction);
            status = cudaGetLastError();
            if (status != cudaSuccess) return status;
            first_token += count;
        }
        first_row += rows;
    }
    return cudaSuccess;
}

template <DsGgufType Format>
__global__ void gguf_embed_kernel(
    const uint32_t* token_ids, const uint8_t* embed, uint16_t* output,
    int dim, int hc_mult, uint64_t vocab_size) {
    const uint32_t id = token_ids[blockIdx.x];
    const int blocks = dim / block_values<Format>;
    uint16_t* token = output + static_cast<size_t>(blockIdx.x) * dim * hc_mult;
    if (id >= vocab_size) {
        for (size_t i = threadIdx.x; i < static_cast<size_t>(dim) * hc_mult; i += blockDim.x) {
            token[i] = 0;
        }
        return;
    }

    const uint8_t* row = embed + static_cast<size_t>(id) * blocks * block_bytes<Format>;
    for (int block = threadIdx.x >> 5; block < blocks; block += blockDim.x >> 5) {
        decode_lane<Format>(row + static_cast<size_t>(block) * block_bytes<Format>, threadIdx.x & 31, [&](int offset, float value) {
            const uint16_t bits = f32_to_bf16(value);
            const int column = block * block_values<Format> + offset;
            for (int hc = 0; hc < hc_mult; ++hc) token[static_cast<size_t>(hc) * dim + column] = bits;
        });
    }
}

// Mixed expert dtypes are uniform within a warp but can differ between routed slots.
#define DS_GGUF_FORMAT_CASES(CASE) \
    CASE(Q8_0) CASE(Q6_K) CASE(Q5_K) CASE(Q4_K) CASE(IQ1_S) CASE(IQ1_M) \
    CASE(IQ2_XXS) CASE(IQ2_S) CASE(IQ3_XXS) CASE(IQ3_S) CASE(MXFP4)

template <typename Launch>
int dispatch_gguf(int type, Launch launch) {
    switch (type) {
#define DS_CASE(FORMAT) case DS_GGUF_##FORMAT: return launch.template operator()<DS_GGUF_##FORMAT>();
        DS_GGUF_FORMAT_CASES(DS_CASE)
#undef DS_CASE
        default: return cudaErrorInvalidValue;
    }
}

__device__ __forceinline__ float expert_dot(
    int type, const uint16_t* input, const uint8_t* weights, int row, int k, int lane) {
    float sum[1] = {};
    switch (type) {
#define DS_CASE(FORMAT) \
    case DS_GGUF_##FORMAT: \
        if (k % block_values<DS_GGUF_##FORMAT> == 0) \
            dot_row<DS_GGUF_##FORMAT>(input, weights, row, k, 1, lane, sum); \
        break;
        DS_GGUF_FORMAT_CASES(DS_CASE)
#undef DS_CASE
    }
    return sum[0];
}

#undef DS_GGUF_FORMAT_CASES

__device__ __forceinline__ float gguf_swiglu(float gate, float up, float limit) {
    // DeepSeek bounds gate only above, and up on both sides.
    if (limit > 0.0f) {
        gate = fminf(gate, limit);
        up = fminf(fmaxf(up, -limit), limit);
    }
    return (gate * __frcp_rn(1.0f + __expf(-gate))) * up;
}

template <DsGgufType Format>
__device__ __forceinline__ float typed_expert_dot(
    const uint16_t* input, const uint8_t* weights, int row, int k, int lane) {
    float sum[1] = {};
    constexpr size_t weight_alignment = Format == DS_GGUF_Q4_K || Format == DS_GGUF_Q5_K ? 16 : 2;
    if (reinterpret_cast<uintptr_t>(weights) % weight_alignment == 0 &&
        reinterpret_cast<uintptr_t>(input) % alignof(uint4) == 0) {
        dot_row<Format, 1, true>(input, weights, row, k, 1, lane, sum);
    } else {
        dot_row<Format>(input, weights, row, k, 1, lane, sum);
    }
    return sum[0];
}

// Pack the same lane's halfwords from two consecutive native IQ1_S blocks.
// Three warp shuffles now distribute fields for both blocks.
struct Iq1PairFields {
    unsigned scale_bits;
    unsigned codes;
    unsigned headers;
};

__device__ __forceinline__ uint16_t iq1_s_word(const uint8_t* address) {
    uint16_t word;
    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(word) : "l"(address));
    return word;
}

__device__ __forceinline__ Iq1PairFields iq1_s_pair_fields(const uint8_t* address, int lane) {
    const unsigned first = iq1_s_word(address);
    const unsigned second = iq1_s_word(address + block_bytes<DS_GGUF_IQ1_S>);
    const unsigned pair = first | (second << 16);
    return {__shfl_sync(0xffffffffu, pair, 0),
            __shfl_sync(0xffffffffu, pair, 1 + (lane >> 1)),
            __shfl_sync(0xffffffffu, pair, 17 + (lane >> 2))};
}

__device__ __forceinline__ IqGrid iq1_s_pair_grid(Iq1PairFields fields, int lane, int half) {
    const int shift = half * 16;
    return iq1_s_grid((fields.scale_bits >> shift) & 0xffff,
                      (fields.codes >> (shift + 8 * (lane & 1))) & 255,
                      (fields.headers >> shift) & 0xffff, lane);
}

template <DsGgufType Format, bool Reordered = false, bool PairLoads = false>
__device__ __forceinline__ void iq_gate_up_dot(
    const uint16_t* input, const uint8_t* gate_weights, const uint8_t* up_weights,
    int row, int k, int lane, float& gate, float& up) {
    const auto* gate_block = weight_row<Format>(gate_weights, row, k);
    const auto* up_block = weight_row<Format>(up_weights, row, k);
    if constexpr (PairLoads) {
        static_assert(Format == DS_GGUF_IQ1_S && !Reordered);
        if (k == 5120) {
            constexpr int bytes = block_bytes<Format>;
            constexpr int values = block_values<Format>;
            static_assert(5120 % (2 * values) == 0);
            // Each block has 25 halfwords. Lanes 25..31 borrow a valid address;
            // the field shuffles select only original lanes 0..24.
            const int offset = 2 * min(lane, 24);
#pragma unroll 1
            for (int block = 0; block < 5120 / values; block += 2) {
                const auto g = iq1_s_pair_fields(gate_block + block * bytes + offset, lane);
                const auto u = iq1_s_pair_fields(up_block + block * bytes + offset, lane);
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const auto x = __ldg(reinterpret_cast<const uint4*>(input + (block + j) * values) + lane);
                    const auto read = [&](int i) { return unpack_iq_activation(x, i); };
                    gate = accumulate_iq_grid<Format>(iq1_s_pair_grid(g, lane, j), read, gate);
                    up = accumulate_iq_grid<Format>(iq1_s_pair_grid(u, lane, j), read, up);
                }
            }
            gate = reduce_gguf_dot<Format>(gate);
            up = reduce_gguf_dot<Format>(up);
            return;
        }
    }
    for (int first = 0; first < k; first += block_values<Format>,
             gate_block += block_bytes<Format>, up_block += block_bytes<Format>) {
        const auto values = __ldg(reinterpret_cast<const uint4*>(input + first) + lane);
        const auto read = [&](int j) { return unpack_iq_activation(values, j); };
        gate = accumulate_iq_grid<Format, Reordered>(decode_iq_grid<Format, true>(gate_block, lane), read, gate);
        up = accumulate_iq_grid<Format, Reordered>(decode_iq_grid<Format, true>(up_block, lane), read, up);
    }
    gate = reduce_gguf_dot<Format>(gate);
    up = reduce_gguf_dot<Format>(up);
}

template <int Format, bool Stage = false, bool PairLoads = false>
__global__ void gguf_moe_w13_kernel(
    const uint16_t* input, const int32_t* topk_ids, const DsGgufExpertPtrs* experts,
    uint16_t* scratch, size_t routes, int top_k, int hidden, int inter, int n_experts, float limit) {
    const int row = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    if (!Stage && row >= inter) return;
    const int lane = threadIdx.x & 31;
    extern __shared__ float activation[];

    unsigned first_route = blockIdx.y;
    if constexpr (Format == DS_GGUF_IQ1_S && !Stage) {
        // Issue channel tiles from different experts together so PCIe reads can
        // overlap resident computation in a six- or twelve-route decode.
        if ((routes == 6 && gridDim.y == 6) || (routes == 12 && gridDim.y == 12)) {
            first_route = (first_route + (blockIdx.x / 8) % gridDim.y) % gridDim.y;
        }
    }
    for (size_t route = first_route; route < routes; route += gridDim.y) {
        const int id = topk_ids[route];
        float gate[1] = {}, up[1] = {};
        if (id >= 0 && id < n_experts) {
            const auto& expert = experts[id];
            const uint16_t* token = input + (route / top_k) * hidden;
            if constexpr (Format == kRuntimeFormat) {
                gate[0] = expert_dot(expert.dtype_w1, token, expert.w1, row, hidden, lane);
                up[0] = expert_dot(expert.dtype_w3, token, expert.w3, row, hidden, lane);
            } else {
                constexpr auto type = static_cast<DsGgufType>(Format);
                if constexpr (Stage) {
                    stage_activation<type>(token, activation, hidden);
                    __syncthreads();
                    if (row < inter) {
                        dot_row<type>(activation, expert.w1, row, hidden, 1, lane, gate);
                        dot_row<type>(activation, expert.w3, row, hidden, 1, lane, up);
                    }
                    __syncthreads();
                } else if constexpr (type >= DS_GGUF_IQ1_S && type <= DS_GGUF_IQ3_S) {
                    const auto weight_addresses = reinterpret_cast<uintptr_t>(expert.w1) |
                                                  reinterpret_cast<uintptr_t>(expert.w3);
                    if (expert.is_vram && reinterpret_cast<uintptr_t>(token) % alignof(uint4) == 0 &&
                        weight_addresses % 2 == 0) {
                        iq_gate_up_dot<type, false, PairLoads>(
                            token, expert.w1, expert.w3, row, hidden, lane, gate[0], up[0]);
                    } else {
                        // Separate passes sustain more PCIe throughput for mapped weights.
                        gate[0] = typed_expert_dot<type>(token, expert.w1, row, hidden, lane);
                        up[0] = typed_expert_dot<type>(token, expert.w3, row, hidden, lane);
                    }
                } else {
                    gate[0] = typed_expert_dot<type>(token, expert.w1, row, hidden, lane);
                    up[0] = typed_expert_dot<type>(token, expert.w3, row, hidden, lane);
                }
            }
        }
        if (lane == 0 && row < inter) {
            scratch[route * inter + row] = f32_to_bf16(gguf_swiglu(gate[0], up[0], limit));
        }
    }
}

template <int Format>
__global__ void gguf_moe_w2_kernel(
    const int32_t* topk_ids, const float* topk_weights, const DsGgufExpertPtrs* experts,
    const uint16_t* scratch, float* output, int m, int top_k, int hidden, int inter,
    int n_experts, float routing_scale, bool zero_out) {
    const int row = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    if (row >= hidden) return;
    const int lane = threadIdx.x & 31;

    for (size_t token = blockIdx.y; token < static_cast<size_t>(m); token += gridDim.y) {
        float* dest = output + token * hidden + row;
        float sum = (lane == 0 && !zero_out) ? *dest : 0.0f;
        for (int slot = 0; slot < top_k; ++slot) {
            const size_t route = token * top_k + slot;
            const int id = topk_ids[route];
            if (id < 0 || id >= n_experts) continue;
            const auto& expert = experts[id];
            const auto* input = scratch + route * inter;
            float dot;
            if constexpr (Format == kRuntimeFormat) {
                dot = expert_dot(expert.dtype_w2, input, expert.w2, row, inter, lane);
            } else {
                dot = typed_expert_dot<static_cast<DsGgufType>(Format)>(input, expert.w2, row, inter, lane);
            }
            if (lane == 0) sum = __fmaf_rn(topk_weights[route] * routing_scale, dot, sum);
        }
        if (lane == 0) *dest = sum;
    }
}

constexpr int kMoeDecodeRoutes = 6;
constexpr int kMoeDecodeChannels = 2;
constexpr int kMoeDecodeThreads = kMoeDecodeRoutes * kMoeDecodeChannels * kWarpSize;

template <DsGgufType Format>
__global__ void __launch_bounds__(kMoeDecodeThreads) gguf_moe_w2_decode_kernel(
    const int32_t* topk_ids, const float* topk_weights, const DsGgufExpertPtrs* experts,
    const uint16_t* scratch, float* output, int hidden, int inter, int n_experts,
    float routing_scale, bool zero_out) {
    __shared__ float dots[kMoeDecodeChannels][kMoeDecodeRoutes];
    const int warp = threadIdx.x / kWarpSize;
    const int lane = threadIdx.x % kWarpSize;
    const int channel = warp / kMoeDecodeRoutes;
    const int slot = warp % kMoeDecodeRoutes;
    const int row = blockIdx.x * kMoeDecodeChannels + channel;
    const int token = blockIdx.y;
    const size_t route_base = static_cast<size_t>(token) * kMoeDecodeRoutes;
    const int expert_id = topk_ids[route_base + slot];
    if (row < hidden && expert_id >= 0 && expert_id < n_experts) {
        const auto* input = scratch + (route_base + slot) * inter;
        const float dot = typed_expert_dot<Format>(input, experts[expert_id].w2, row, inter, lane);
        if (lane == 0) dots[channel][slot] = dot;
    }
    __syncthreads();
    if (row >= hidden || slot != 0 || lane != 0) return;

    // Keep the baseline's FP32 FMA order while the routed dots run in parallel.
    float* dest = output + static_cast<size_t>(token) * hidden + row;
    float sum = zero_out ? 0.0f : *dest;
#pragma unroll
    for (int i = 0; i < kMoeDecodeRoutes; ++i) {
        const int id = topk_ids[route_base + i];
        if (id >= 0 && id < n_experts) {
            sum = __fmaf_rn(topk_weights[route_base + i] * routing_scale, dots[channel][i], sum);
        }
    }
    *dest = sum;
}

__device__ __forceinline__ float iq_bf_lo(unsigned w) {
    return __uint_as_float(w << 16);
}

__device__ __forceinline__ float iq_bf_hi(unsigned w) {
    return __uint_as_float(w & 0xffff0000u);
}

struct IqX8 {
    float v[8];
};

__device__ __forceinline__ IqX8 iq_unpack_x8(uint4 x) {
    IqX8 r;
    r.v[0] = iq_bf_lo(x.x);
    r.v[1] = iq_bf_hi(x.x);
    r.v[2] = iq_bf_lo(x.y);
    r.v[3] = iq_bf_hi(x.y);
    r.v[4] = iq_bf_lo(x.z);
    r.v[5] = iq_bf_hi(x.z);
    r.v[6] = iq_bf_lo(x.w);
    r.v[7] = iq_bf_hi(x.w);
    return r;
}

// 0-ULP bit-exact match to accumulate_iq1_values<false> using iq1_dot_lut.pairs[sign][idx].
__device__ __forceinline__ float iq1_acc_exact_x8(
    unsigned idx, unsigned sign, float scale, const IqX8& x, float acc) {
    const uint4 q = __ldg(reinterpret_cast<const uint4*>(iq1_dot_lut.pairs[sign][idx]));
    float dot = 0.0f;
    dot = __fmaf_rn(x.v[0], iq_bf_lo(q.x), dot);
    dot = __fmaf_rn(x.v[1], iq_bf_hi(q.x), dot);
    dot = __fmaf_rn(x.v[2], iq_bf_lo(q.y), dot);
    dot = __fmaf_rn(x.v[3], iq_bf_hi(q.y), dot);
    dot = __fmaf_rn(x.v[4], iq_bf_lo(q.z), dot);
    dot = __fmaf_rn(x.v[5], iq_bf_hi(q.z), dot);
    dot = __fmaf_rn(x.v[6], iq_bf_lo(q.w), dot);
    dot = __fmaf_rn(x.v[7], iq_bf_hi(q.w), dot);
    return __fmaf_rn(scale, dot, acc);
}

__device__ __forceinline__ float iq1m_eval_from_u32(
    uint32_t w, int base_lane, int lane, const IqX8& x, float acc) {
    const unsigned low = (__shfl_sync(0xffffffffu, w, base_lane + (lane >> 2)) >> (8 * (lane & 3))) & 255u;
    const unsigned hdr = (__shfl_sync(0xffffffffu, w, base_lane + 8 + (lane >> 3)) >> (4 * (lane & 7))) & 15u;
    const unsigned lo = __shfl_sync(0xffffffffu, w, base_lane + 12);
    const unsigned hi = __shfl_sync(0xffffffffu, w, base_lane + 13);
    const unsigned s0 = lo & 65535u;
    const unsigned s1 = lo >> 16;
    const unsigned s2 = hi & 65535u;
    const unsigned s3 = hi >> 16;
    const unsigned base_scale = (s0 >> 12) | ((s1 >> 8) & 0xf0u) | ((s2 >> 4) & 0xf00u) | (s3 & 0xf000u);
    const unsigned quartile = lane >> 3;
    const unsigned sc = quartile < 2 ? (quartile == 0 ? s0 : s1) : (quartile == 2 ? s2 : s3);
    const unsigned sub = (sc >> (3 * ((lane >> 1) & 3))) & 7u;
    return iq1_acc_exact_x8(
        low | ((hdr & 7u) << 8), hdr >> 3, half_bits_to_float(base_scale) * (2 * sub + 1), x, acc);
}

// 2-row-per-warp software-pipelined IQ1_S / IQ1_M / IQ2_XXS / IQ2_S w13 decode kernel (k=5120).
// Streaming ld.global.cs weight loads keep the IQ LUTs hot in L1 (with MaxL1 carveout)
// while reusing each unpacked activation vector across 4 projections (gate+up x 2 rows).
template <DsGgufType Format, int ColdMode = 0>
__global__ void __launch_bounds__(kThreads, 8) gguf_moe_w13_iq1_2row_kernel(
    const uint16_t* __restrict__ input, const int32_t* __restrict__ topk_ids,
    const DsGgufExpertPtrs* __restrict__ experts, uint16_t* __restrict__ scratch,
    size_t routes, int top_k, int hidden, int inter, int n_experts, float limit,
    const DsGgufExpertPtrs* __restrict__ source_experts = nullptr,
    const int32_t* __restrict__ num_cold = nullptr) {
    static_assert(Format == DS_GGUF_IQ1_S || Format == DS_GGUF_IQ1_M ||
                  Format == DS_GGUF_IQ2_XXS || Format == DS_GGUF_IQ2_S);
    if constexpr (ColdMode == 2) {
        if (*num_cold == 0) return;
    }
    const int row0 = (blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5)) * 2;
    if (row0 >= inter) return;
    const int lane = threadIdx.x & 31;

    size_t route = blockIdx.y;
    if ((routes == 6 && gridDim.y == 6) || (routes == 12 && gridDim.y == 12)) {
        route = (route + (blockIdx.x / 8) % gridDim.y) % gridDim.y;
    }
    if (route >= routes) return;

    const int id = topk_ids[route];
    if constexpr (ColdMode == 1) {
        if (id >= 0 && id < n_experts && !experts[id].is_vram) return;
    } else if constexpr (ColdMode == 2) {
        if (id < 0 || id >= n_experts || source_experts[id].is_vram) return;
    }
    float fg0 = 0.0f, fu0 = 0.0f, fg1 = 0.0f, fu1 = 0.0f;
    if (id >= 0 && id < n_experts) {
        const auto& expert = experts[id];
        const uint16_t* token = input + (route / top_k) * hidden;
        const auto weight_addresses = reinterpret_cast<uintptr_t>(expert.w1) |
                                      reinterpret_cast<uintptr_t>(expert.w3);
        constexpr size_t req_align = (Format == DS_GGUF_IQ1_M) ? 4 : 2;
        if (hidden == 5120 && row0 + 1 < inter &&
            reinterpret_cast<uintptr_t>(token) % alignof(uint4) == 0 &&
            weight_addresses % req_align == 0) {
            if constexpr (Format == DS_GGUF_IQ1_S) {
                constexpr size_t kRowBytes = 20 * 50;
                const uint8_t* gb0 = expert.w1 + static_cast<size_t>(row0) * kRowBytes;
                const uint8_t* ub0 = expert.w3 + static_cast<size_t>(row0) * kRowBytes;
                const int off = 2 * min(lane, 24);
                const int q_src = 1 + (lane >> 1);
                const int h_src = 17 + (lane >> 2);
                const int q_sh0 = 8 * (lane & 1);
                const int h_sh0 = 3 * (lane & 3);
                auto load_pair = [&](const uint8_t* base, int b) -> uint32_t {
                    return static_cast<unsigned>(iq_ld_u16_cs(base + b * 50 + off)) |
                           (static_cast<unsigned>(iq_ld_u16_cs(base + (b + 1) * 50 + off)) << 16);
                };
                uint32_t g0 = load_pair(gb0, 0);
                uint32_t u0 = load_pair(ub0, 0);
                uint32_t g1 = load_pair(gb0 + kRowBytes, 0);
                uint32_t u1 = load_pair(ub0 + kRowBytes, 0);
#pragma unroll 1
                for (int b = 0; b < 20; b += 2) {
                    uint32_t g0n = 0, u0n = 0, g1n = 0, u1n = 0;
                    if (b + 2 < 20) {
                        g0n = load_pair(gb0, b + 2);
                        u0n = load_pair(ub0, b + 2);
                        g1n = load_pair(gb0 + kRowBytes, b + 2);
                        u1n = load_pair(ub0 + kRowBytes, b + 2);
                    }
                    const unsigned gd0 = __shfl_sync(0xffffffffu, g0, 0);
                    const unsigned gq0 = __shfl_sync(0xffffffffu, g0, q_src);
                    const unsigned gh0 = __shfl_sync(0xffffffffu, g0, h_src);
                    const unsigned ud0 = __shfl_sync(0xffffffffu, u0, 0);
                    const unsigned uq0 = __shfl_sync(0xffffffffu, u0, q_src);
                    const unsigned uh0 = __shfl_sync(0xffffffffu, u0, h_src);
                    const unsigned gd1 = __shfl_sync(0xffffffffu, g1, 0);
                    const unsigned gq1 = __shfl_sync(0xffffffffu, g1, q_src);
                    const unsigned gh1 = __shfl_sync(0xffffffffu, g1, h_src);
                    const unsigned ud1 = __shfl_sync(0xffffffffu, u1, 0);
                    const unsigned uq1 = __shfl_sync(0xffffffffu, u1, q_src);
                    const unsigned uh1 = __shfl_sync(0xffffffffu, u1, h_src);
                    {
                        const IqX8 x = iq_unpack_x8(__ldg(reinterpret_cast<const uint4*>(token + b * 256) + lane));
                        auto eval0 = [&](unsigned d, unsigned q, unsigned h, float acc) {
                            const unsigned idx = ((q >> q_sh0) & 255u) | (((h >> h_sh0) & 7u) << 8);
                            return iq1_acc_exact_x8(
                                idx, (h >> 15) & 1u, half_bits_to_float(d & 0xffffu) * (2 * ((h >> 12) & 7u) + 1), x, acc);
                        };
                        fg0 = eval0(gd0, gq0, gh0, fg0);
                        fu0 = eval0(ud0, uq0, uh0, fu0);
                        fg1 = eval0(gd1, gq1, gh1, fg1);
                        fu1 = eval0(ud1, uq1, uh1, fu1);
                    }
                    {
                        const IqX8 x = iq_unpack_x8(__ldg(reinterpret_cast<const uint4*>(token + (b + 1) * 256) + lane));
                        auto eval1 = [&](unsigned d, unsigned q, unsigned h, float acc) {
                            const unsigned idx = ((q >> (16 + q_sh0)) & 255u) | (((h >> (16 + h_sh0)) & 7u) << 8);
                            return iq1_acc_exact_x8(
                                idx, h >> 31, half_bits_to_float(d >> 16) * (2 * ((h >> 28) & 7u) + 1), x, acc);
                        };
                        fg0 = eval1(gd0, gq0, gh0, fg0);
                        fu0 = eval1(ud0, uq0, uh0, fu0);
                        fg1 = eval1(gd1, gq1, gh1, fg1);
                        fu1 = eval1(ud1, uq1, uh1, fu1);
                    }
                    g0 = g0n;
                    u0 = u0n;
                    g1 = g1n;
                    u1 = u1n;
                }
            } else if constexpr (Format == DS_GGUF_IQ1_M) {
                // IQ1_M: 2 consecutive blocks = 112B = 28 u32 words in one coalesced ld.global.cs.u32.
                constexpr size_t kRowBytes = 20 * 56;
                const uint8_t* gb0 = expert.w1 + static_cast<size_t>(row0) * kRowBytes;
                const uint8_t* ub0 = expert.w3 + static_cast<size_t>(row0) * kRowBytes;
                const int off = 4 * min(lane, 27);
                uint32_t g0 = iq_ld_u32_cs(gb0 + off);
                uint32_t u0 = iq_ld_u32_cs(ub0 + off);
                uint32_t g1 = iq_ld_u32_cs(gb0 + kRowBytes + off);
                uint32_t u1 = iq_ld_u32_cs(ub0 + kRowBytes + off);
#pragma unroll 1
                for (int b = 0; b < 20; b += 2) {
                    uint32_t g0n = 0, u0n = 0, g1n = 0, u1n = 0;
                    if (b + 2 < 20) {
                        const int bo = (b + 2) * 56 + off;
                        g0n = iq_ld_u32_cs(gb0 + bo);
                        u0n = iq_ld_u32_cs(ub0 + bo);
                        g1n = iq_ld_u32_cs(gb0 + kRowBytes + bo);
                        u1n = iq_ld_u32_cs(ub0 + kRowBytes + bo);
                    }
                    {
                        const IqX8 x = iq_unpack_x8(__ldg(reinterpret_cast<const uint4*>(token + b * 256) + lane));
                        fg0 = iq1m_eval_from_u32(g0, 0, lane, x, fg0);
                        fu0 = iq1m_eval_from_u32(u0, 0, lane, x, fu0);
                        fg1 = iq1m_eval_from_u32(g1, 0, lane, x, fg1);
                        fu1 = iq1m_eval_from_u32(u1, 0, lane, x, fu1);
                    }
                    {
                        const IqX8 x = iq_unpack_x8(__ldg(reinterpret_cast<const uint4*>(token + (b + 1) * 256) + lane));
                        fg0 = iq1m_eval_from_u32(g0, 14, lane, x, fg0);
                        fu0 = iq1m_eval_from_u32(u0, 14, lane, x, fu0);
                        fg1 = iq1m_eval_from_u32(g1, 14, lane, x, fg1);
                        fu1 = iq1m_eval_from_u32(u1, 14, lane, x, fu1);
                    }
                    g0 = g0n;
                    u0 = u0n;
                    g1 = g1n;
                    u1 = u1n;
                }
            } else if constexpr (Format == DS_GGUF_IQ2_XXS) {
                // IQ2_XXS: 66B/block, 20 blocks/row, 4 KiB BF16 LUT + 128B ksigns_iq2xs, software-pipelined 1 block ahead.
                constexpr size_t kRowBytes = 20 * 66;
                const uint8_t* gb0 = expert.w1 + static_cast<size_t>(row0) * kRowBytes;
                const uint8_t* ub0 = expert.w3 + static_cast<size_t>(row0) * kRowBytes;
                const int chunk = lane >> 2;
                const int group = lane & 3;
                const int idx_src = 1 + 4 * chunk + (group >> 1);
                const int idx_sh = 8 * (group & 1);
                const int alo_src = 3 + 4 * chunk;
                const int ahi_src = (4 + 4 * chunk) & 31;
                const int sgn_sh = 7 * group;
                auto eval_w = [&](unsigned word, unsigned last, const IqX8& x, float acc) {
                    const unsigned indices = __shfl_sync(0xffffffffu, word, idx_src);
                    const unsigned index = (indices >> idx_sh) & 255u;
                    const unsigned aux_lo = __shfl_sync(0xffffffffu, word, alo_src);
                    const unsigned aux_hi = __shfl_sync(0xffffffffu, word, ahi_src);
                    const unsigned last_w = __shfl_sync(0xffffffffu, last, 0);
                    const unsigned aux = aux_lo | ((chunk == 7 ? last_w : aux_hi) << 16);
                    const unsigned delta = __shfl_sync(0xffffffffu, word, 0);
                    const float sc = half_bits_to_float(delta) * (0.5f + (aux >> 28)) * 0.25f;
                    uint4 q = __ldg(reinterpret_cast<const uint4*>(iq2xxs_bf16_lut.pairs[index]));
                    const uint32_t s = __ldg(ksigns_iq2xs + ((aux >> sgn_sh) & 127u));
                    q.x ^= (s * 0x40008000u) & 0x80008000u;
                    q.y ^= (s * 0x10002000u) & 0x80008000u;
                    q.z ^= (s * 0x04000800u) & 0x80008000u;
                    q.w ^= (s * 0x01000200u) & 0x80008000u;
                    float dot = 0.0f;
                    dot = __fmaf_rn(x.v[0], iq_bf_lo(q.x), dot);
                    dot = __fmaf_rn(x.v[1], iq_bf_hi(q.x), dot);
                    dot = __fmaf_rn(x.v[2], iq_bf_lo(q.y), dot);
                    dot = __fmaf_rn(x.v[3], iq_bf_hi(q.y), dot);
                    dot = __fmaf_rn(x.v[4], iq_bf_lo(q.z), dot);
                    dot = __fmaf_rn(x.v[5], iq_bf_hi(q.z), dot);
                    dot = __fmaf_rn(x.v[6], iq_bf_lo(q.w), dot);
                    dot = __fmaf_rn(x.v[7], iq_bf_hi(q.w), dot);
                    return __fmaf_rn(sc, dot, acc);
                };
                unsigned g0 = iq_ld_u16_cs(gb0 + 2 * lane);
                unsigned u0 = iq_ld_u16_cs(ub0 + 2 * lane);
                unsigned g1 = iq_ld_u16_cs(gb0 + kRowBytes + 2 * lane);
                unsigned u1 = iq_ld_u16_cs(ub0 + kRowBytes + 2 * lane);
                unsigned lg0 = (lane == 0) ? static_cast<unsigned>(iq_ld_u16_cs(gb0 + 64)) : 0u;
                unsigned lu0 = (lane == 0) ? static_cast<unsigned>(iq_ld_u16_cs(ub0 + 64)) : 0u;
                unsigned lg1 = (lane == 0) ? static_cast<unsigned>(iq_ld_u16_cs(gb0 + kRowBytes + 64)) : 0u;
                unsigned lu1 = (lane == 0) ? static_cast<unsigned>(iq_ld_u16_cs(ub0 + kRowBytes + 64)) : 0u;
#pragma unroll 1
                for (int b = 0; b < 20; ++b) {
                    unsigned g0n = 0, u0n = 0, g1n = 0, u1n = 0;
                    unsigned lg0n = 0, lu0n = 0, lg1n = 0, lu1n = 0;
                    if (b + 1 < 20) {
                        const size_t bo = static_cast<size_t>(b + 1) * 66;
                        g0n = iq_ld_u16_cs(gb0 + bo + 2 * lane);
                        u0n = iq_ld_u16_cs(ub0 + bo + 2 * lane);
                        g1n = iq_ld_u16_cs(gb0 + kRowBytes + bo + 2 * lane);
                        u1n = iq_ld_u16_cs(ub0 + kRowBytes + bo + 2 * lane);
                        if (lane == 0) {
                            lg0n = iq_ld_u16_cs(gb0 + bo + 64);
                            lu0n = iq_ld_u16_cs(ub0 + bo + 64);
                            lg1n = iq_ld_u16_cs(gb0 + kRowBytes + bo + 64);
                            lu1n = iq_ld_u16_cs(ub0 + kRowBytes + bo + 64);
                        }
                    }
                    const IqX8 x = iq_unpack_x8(__ldg(reinterpret_cast<const uint4*>(token + b * 256) + lane));
                    fg0 = eval_w(g0, lg0, x, fg0);
                    fu0 = eval_w(u0, lu0, x, fu0);
                    fg1 = eval_w(g1, lg1, x, fg1);
                    fu1 = eval_w(u1, lu1, x, fu1);
                    g0 = g0n; u0 = u0n; g1 = g1n; u1 = u1n;
                    lg0 = lg0n; lu0 = lu0n; lg1 = lg1n; lu1 = lu1n;
                }
            } else {
                // IQ2_S: 82B/block, 20 blocks/row, 16 KiB BF16 LUT, software-pipelined 1 block ahead.
                constexpr size_t kRowBytes = 20 * 82;
                const uint8_t* gb0 = expert.w1 + static_cast<size_t>(row0) * kRowBytes;
                const uint8_t* ub0 = expert.w3 + static_cast<size_t>(row0) * kRowBytes;
                const int chunk = lane >> 2;
                const int group = lane & 3;
                const int qs_src = 1 + (lane >> 1);
                const int sg_src = (lane < 30) ? (17 + (lane >> 1)) : 0;
                const int b_sh = 8 * (lane & 1);
                const int qh_src = 1 + (chunk >> 1);
                const int sc_src = 5 + (chunk >> 1);
                const int ch_sh = 8 * (chunk & 1);
                auto eval_w = [&](unsigned w_lo, unsigned w_hi, const IqX8& x, float acc) {
                    const unsigned d = __shfl_sync(0xffffffffu, w_lo, 0);
                    const unsigned qs = (__shfl_sync(0xffffffffu, w_lo, qs_src) >> b_sh) & 255u;
                    const unsigned s_lo = __shfl_sync(0xffffffffu, w_lo, sg_src);
                    const unsigned s_hi = __shfl_sync(0xffffffffu, w_hi, 0);
                    const uint32_t s = (((lane < 30) ? s_lo : s_hi) >> b_sh) & 255u;
                    const unsigned qh_b = (__shfl_sync(0xffffffffu, w_hi, qh_src) >> ch_sh) & 255u;
                    const unsigned sc_b = (__shfl_sync(0xffffffffu, w_hi, sc_src) >> ch_sh) & 255u;
                    const unsigned hi = (qh_b >> (2 * group)) & 3u;
                    const unsigned sub = (sc_b >> (4 * (group >> 1))) & 15u;
                    const float sc = half_bits_to_float(d) * (0.5f + sub) * 0.25f;
                    uint4 q = __ldg(reinterpret_cast<const uint4*>(iq2s_bf16_lut.pairs[qs | (hi << 8)]));
                    q.x ^= (s * 0x40008000u) & 0x80008000u;
                    q.y ^= (s * 0x10002000u) & 0x80008000u;
                    q.z ^= (s * 0x04000800u) & 0x80008000u;
                    q.w ^= (s * 0x01000200u) & 0x80008000u;
                    float dot = 0.0f;
                    dot = __fmaf_rn(x.v[0], iq_bf_lo(q.x), dot);
                    dot = __fmaf_rn(x.v[1], iq_bf_hi(q.x), dot);
                    dot = __fmaf_rn(x.v[2], iq_bf_lo(q.y), dot);
                    dot = __fmaf_rn(x.v[3], iq_bf_hi(q.y), dot);
                    dot = __fmaf_rn(x.v[4], iq_bf_lo(q.z), dot);
                    dot = __fmaf_rn(x.v[5], iq_bf_hi(q.z), dot);
                    dot = __fmaf_rn(x.v[6], iq_bf_lo(q.w), dot);
                    dot = __fmaf_rn(x.v[7], iq_bf_hi(q.w), dot);
                    return __fmaf_rn(sc, dot, acc);
                };
                unsigned g0 = iq_ld_u16_cs(gb0 + 2 * lane);
                unsigned u0 = iq_ld_u16_cs(ub0 + 2 * lane);
                unsigned g1 = iq_ld_u16_cs(gb0 + kRowBytes + 2 * lane);
                unsigned u1 = iq_ld_u16_cs(ub0 + kRowBytes + 2 * lane);
                unsigned hg0 = (lane < 9) ? static_cast<unsigned>(iq_ld_u16_cs(gb0 + 64 + 2 * lane)) : 0u;
                unsigned hu0 = (lane < 9) ? static_cast<unsigned>(iq_ld_u16_cs(ub0 + 64 + 2 * lane)) : 0u;
                unsigned hg1 = (lane < 9) ? static_cast<unsigned>(iq_ld_u16_cs(gb0 + kRowBytes + 64 + 2 * lane)) : 0u;
                unsigned hu1 = (lane < 9) ? static_cast<unsigned>(iq_ld_u16_cs(ub0 + kRowBytes + 64 + 2 * lane)) : 0u;
#pragma unroll 1
                for (int b = 0; b < 20; ++b) {
                    unsigned g0n = 0, u0n = 0, g1n = 0, u1n = 0;
                    unsigned hg0n = 0, hu0n = 0, hg1n = 0, hu1n = 0;
                    if (b + 1 < 20) {
                        const size_t bo = static_cast<size_t>(b + 1) * 82;
                        g0n = iq_ld_u16_cs(gb0 + bo + 2 * lane);
                        u0n = iq_ld_u16_cs(ub0 + bo + 2 * lane);
                        g1n = iq_ld_u16_cs(gb0 + kRowBytes + bo + 2 * lane);
                        u1n = iq_ld_u16_cs(ub0 + kRowBytes + bo + 2 * lane);
                        if (lane < 9) {
                            hg0n = iq_ld_u16_cs(gb0 + bo + 64 + 2 * lane);
                            hu0n = iq_ld_u16_cs(ub0 + bo + 64 + 2 * lane);
                            hg1n = iq_ld_u16_cs(gb0 + kRowBytes + bo + 64 + 2 * lane);
                            hu1n = iq_ld_u16_cs(ub0 + kRowBytes + bo + 64 + 2 * lane);
                        }
                    }
                    const IqX8 x = iq_unpack_x8(__ldg(reinterpret_cast<const uint4*>(token + b * 256) + lane));
                    fg0 = eval_w(g0, hg0, x, fg0);
                    fu0 = eval_w(u0, hu0, x, fu0);
                    fg1 = eval_w(g1, hg1, x, fg1);
                    fu1 = eval_w(u1, hu1, x, fu1);
                    g0 = g0n; u0 = u0n; g1 = g1n; u1 = u1n;
                    hg0 = hg0n; hu0 = hu0n; hg1 = hg1n; hu1 = hu1n;
                }
            }
            fg0 = reduce_gguf_dot<Format>(fg0);
            fu0 = reduce_gguf_dot<Format>(fu0);
            fg1 = reduce_gguf_dot<Format>(fg1);
            fu1 = reduce_gguf_dot<Format>(fu1);
        } else {
            // Unaligned or non-5120 fallback.
            float g_arr[2] = {0.0f, 0.0f};
            float u_arr[2] = {0.0f, 0.0f};
#pragma unroll 1
            for (int r = 0; r < 2; ++r) {
                if (row0 + r < inter) g_arr[r] = typed_expert_dot<Format>(token, expert.w1, row0 + r, hidden, lane);
            }
#pragma unroll 1
            for (int r = 0; r < 2; ++r) {
                if (row0 + r < inter) u_arr[r] = typed_expert_dot<Format>(token, expert.w3, row0 + r, hidden, lane);
            }
            fg0 = g_arr[0];
            fg1 = g_arr[1];
            fu0 = u_arr[0];
            fu1 = u_arr[1];
        }
    }
    if (lane == 0) {
        scratch[route * inter + row0] = f32_to_bf16(gguf_swiglu(fg0, fu0, limit));
        if (row0 + 1 < inter) {
            scratch[route * inter + row0 + 1] = f32_to_bf16(gguf_swiglu(fg1, fu1, limit));
        }
    }
}

// 192-thread (6-warp) 2-row-per-warp full-row-prefetched w2 decode kernel (inter=2304).
// Issues all 9 blocks of two consecutive output rows upfront via ld.global.cs,
// hides DRAM/PCIe latency, and reuses each unpacked activation vector across both rows.
template <DsGgufType Format, int ColdMode = 0>
__global__ void __launch_bounds__(kMoeDecodeRoutes * kWarpSize, 6) gguf_moe_w2_decode_iq_2row_kernel(
    const int32_t* __restrict__ topk_ids, const float* __restrict__ topk_weights,
    const DsGgufExpertPtrs* __restrict__ experts, const uint16_t* __restrict__ scratch,
    float* __restrict__ output, int hidden, int inter, int n_experts,
    float routing_scale, bool zero_out,
    const DsGgufExpertPtrs* __restrict__ source_experts = nullptr,
    const int32_t* __restrict__ num_cold = nullptr) {
    static_assert(Format == DS_GGUF_IQ1_S || Format == DS_GGUF_IQ1_M || Format == DS_GGUF_IQ2_XXS ||
                  Format == DS_GGUF_IQ3_XXS || Format == DS_GGUF_IQ3_S);
    if constexpr (ColdMode == 2) {
        if (*num_cold == 0) return;
    }
    __shared__ float dots[2][kMoeDecodeRoutes];
    const int slot = threadIdx.x / kWarpSize;
    const int lane = threadIdx.x % kWarpSize;
    const int row0 = blockIdx.x * 2;
    const int token = blockIdx.y;
    const size_t route_base = static_cast<size_t>(token) * kMoeDecodeRoutes;
    const int expert_id = topk_ids[route_base + slot];

    bool active = (row0 < hidden && expert_id >= 0 && expert_id < n_experts);
    if constexpr (ColdMode == 1) {
        if (active && !experts[expert_id].is_vram) active = false;
    } else if constexpr (ColdMode == 2) {
        if (active && source_experts[expert_id].is_vram) active = false;
    }
    if (active) {
        const uint8_t* w2 = experts[expert_id].w2;
        const uint16_t* in = scratch + (route_base + slot) * inter;
        constexpr size_t req_align = (Format == DS_GGUF_IQ1_M) ? 4 : 2;
        float a0 = 0.0f, a1 = 0.0f;
        if (inter == 2304 && row0 + 1 < hidden &&
            reinterpret_cast<uintptr_t>(w2) % req_align == 0 &&
            reinterpret_cast<uintptr_t>(in) % alignof(uint4) == 0) {
            if constexpr (Format == DS_GGUF_IQ1_S) {
                constexpr size_t kRowBytes = 9 * 50;
                const uint8_t* blk0 = w2 + static_cast<size_t>(row0) * kRowBytes;
                const uint8_t* blk1 = blk0 + kRowBytes;
                const int off = 2 * min(lane, 24);
                const int q_src = 1 + (lane >> 1);
                const int h_src = 17 + (lane >> 2);
                const int q_sh0 = 8 * (lane & 1);
                const int h_sh0 = 3 * (lane & 3);
                auto lp = [&](const uint8_t* bp, int b) -> uint32_t {
                    return static_cast<unsigned>(iq_ld_u16_cs(bp + b * 50 + off)) |
                           (static_cast<unsigned>(iq_ld_u16_cs(bp + (b + 1) * 50 + off)) << 16);
                };
                uint32_t p0[4] = {lp(blk0, 0), lp(blk0, 2), lp(blk0, 4), lp(blk0, 6)};
                uint32_t p0_last = iq_ld_u16_cs(blk0 + 400 + off);
                uint32_t p1[4] = {lp(blk1, 0), lp(blk1, 2), lp(blk1, 4), lp(blk1, 6)};
                uint32_t p1_last = iq_ld_u16_cs(blk1 + 400 + off);
#pragma unroll
                for (int pi = 0; pi < 4; ++pi) {
                    const unsigned d0 = __shfl_sync(0xffffffffu, p0[pi], 0);
                    const unsigned q0 = __shfl_sync(0xffffffffu, p0[pi], q_src);
                    const unsigned h0 = __shfl_sync(0xffffffffu, p0[pi], h_src);
                    const unsigned d1 = __shfl_sync(0xffffffffu, p1[pi], 0);
                    const unsigned q1 = __shfl_sync(0xffffffffu, p1[pi], q_src);
                    const unsigned h1 = __shfl_sync(0xffffffffu, p1[pi], h_src);
                    {
                        const IqX8 x = iq_unpack_x8(__ldg(reinterpret_cast<const uint4*>(in + (pi * 2) * 256) + lane));
                        a0 = iq1_acc_exact_x8(((q0 >> q_sh0) & 255u) | (((h0 >> h_sh0) & 7u) << 8), (h0 >> 15) & 1u,
                                              half_bits_to_float(d0 & 0xffffu) * (2 * ((h0 >> 12) & 7u) + 1), x, a0);
                        a1 = iq1_acc_exact_x8(((q1 >> q_sh0) & 255u) | (((h1 >> h_sh0) & 7u) << 8), (h1 >> 15) & 1u,
                                              half_bits_to_float(d1 & 0xffffu) * (2 * ((h1 >> 12) & 7u) + 1), x, a1);
                    }
                    {
                        const IqX8 x = iq_unpack_x8(__ldg(reinterpret_cast<const uint4*>(in + (pi * 2 + 1) * 256) + lane));
                        a0 = iq1_acc_exact_x8(((q0 >> (16 + q_sh0)) & 255u) | (((h0 >> (16 + h_sh0)) & 7u) << 8), h0 >> 31,
                                              half_bits_to_float(d0 >> 16) * (2 * ((h0 >> 28) & 7u) + 1), x, a0);
                        a1 = iq1_acc_exact_x8(((q1 >> (16 + q_sh0)) & 255u) | (((h1 >> (16 + h_sh0)) & 7u) << 8), h1 >> 31,
                                              half_bits_to_float(d1 >> 16) * (2 * ((h1 >> 28) & 7u) + 1), x, a1);
                    }
                }
                {
                    const IqX8 x = iq_unpack_x8(__ldg(reinterpret_cast<const uint4*>(in + 8 * 256) + lane));
                    const unsigned d0 = __shfl_sync(0xffffffffu, p0_last, 0);
                    const unsigned q0 = __shfl_sync(0xffffffffu, p0_last, q_src);
                    const unsigned h0 = __shfl_sync(0xffffffffu, p0_last, h_src);
                    const unsigned d1 = __shfl_sync(0xffffffffu, p1_last, 0);
                    const unsigned q1 = __shfl_sync(0xffffffffu, p1_last, q_src);
                    const unsigned h1 = __shfl_sync(0xffffffffu, p1_last, h_src);
                    a0 = iq1_acc_exact_x8(((q0 >> q_sh0) & 255u) | (((h0 >> h_sh0) & 7u) << 8), h0 >> 15,
                                          half_bits_to_float(d0) * (2 * ((h0 >> 12) & 7u) + 1), x, a0);
                    a1 = iq1_acc_exact_x8(((q1 >> q_sh0) & 255u) | (((h1 >> h_sh0) & 7u) << 8), h1 >> 15,
                                          half_bits_to_float(d1) * (2 * ((h1 >> 12) & 7u) + 1), x, a1);
                }
            } else if constexpr (Format == DS_GGUF_IQ1_M) {
                constexpr size_t kRowBytes = 9 * 56;
                const uint8_t* blk0 = w2 + static_cast<size_t>(row0) * kRowBytes;
                const uint8_t* blk1 = blk0 + kRowBytes;
                const int off = 4 * min(lane, 27);
                const int off1 = 4 * min(lane, 13);
                uint32_t p0[4] = {iq_ld_u32_cs(blk0 + off), iq_ld_u32_cs(blk0 + 112 + off),
                                  iq_ld_u32_cs(blk0 + 224 + off), iq_ld_u32_cs(blk0 + 336 + off)};
                uint32_t p0_last = iq_ld_u32_cs(blk0 + 448 + off1);
                uint32_t p1[4] = {iq_ld_u32_cs(blk1 + off), iq_ld_u32_cs(blk1 + 112 + off),
                                  iq_ld_u32_cs(blk1 + 224 + off), iq_ld_u32_cs(blk1 + 336 + off)};
                uint32_t p1_last = iq_ld_u32_cs(blk1 + 448 + off1);
#pragma unroll
                for (int pi = 0; pi < 4; ++pi) {
                    {
                        const IqX8 x = iq_unpack_x8(__ldg(reinterpret_cast<const uint4*>(in + (pi * 2) * 256) + lane));
                        a0 = iq1m_eval_from_u32(p0[pi], 0, lane, x, a0);
                        a1 = iq1m_eval_from_u32(p1[pi], 0, lane, x, a1);
                    }
                    {
                        const IqX8 x = iq_unpack_x8(__ldg(reinterpret_cast<const uint4*>(in + (pi * 2 + 1) * 256) + lane));
                        a0 = iq1m_eval_from_u32(p0[pi], 14, lane, x, a0);
                        a1 = iq1m_eval_from_u32(p1[pi], 14, lane, x, a1);
                    }
                }
                {
                    const IqX8 x = iq_unpack_x8(__ldg(reinterpret_cast<const uint4*>(in + 8 * 256) + lane));
                    a0 = iq1m_eval_from_u32(p0_last, 0, lane, x, a0);
                    a1 = iq1m_eval_from_u32(p1_last, 0, lane, x, a1);
                }
            } else if constexpr (Format == DS_GGUF_IQ2_XXS) {
                // IQ2_XXS: 66B/block, 4 KiB BF16 magnitude LUT + 128B ksigns_iq2xs with IMAD/LOP3 sign spread.
                constexpr size_t kRowBytes = 9 * 66;
                const uint8_t* blk0 = w2 + static_cast<size_t>(row0) * kRowBytes;
                const uint8_t* blk1 = blk0 + kRowBytes;
                const int chunk = lane >> 2;
                const int group = lane & 3;
                const int idx_src = 1 + 4 * chunk + (group >> 1);
                const int idx_sh = 8 * (group & 1);
                const int alo_src = 3 + 4 * chunk;
                const int ahi_src = (4 + 4 * chunk) & 31;
                const int sgn_sh = 7 * group;
                auto lp = [&](const uint8_t* bp, int b) -> uint32_t {
                    return static_cast<unsigned>(iq_ld_u16_cs(bp + b * 66 + 2 * lane)) |
                           (static_cast<unsigned>(iq_ld_u16_cs(bp + (b + 1) * 66 + 2 * lane)) << 16);
                };
                auto ll = [&](const uint8_t* bp, int b) -> uint32_t {
                    if (lane != 0) return 0u;
                    return static_cast<unsigned>(iq_ld_u16_cs(bp + b * 66 + 64)) |
                           (static_cast<unsigned>(iq_ld_u16_cs(bp + (b + 1) * 66 + 64)) << 16);
                };
                uint32_t w0_arr[4] = {lp(blk0, 0), lp(blk0, 2), lp(blk0, 4), lp(blk0, 6)};
                uint32_t l0_arr[4] = {ll(blk0, 0), ll(blk0, 2), ll(blk0, 4), ll(blk0, 6)};
                uint32_t w0_8 = iq_ld_u16_cs(blk0 + 8 * 66 + 2 * lane);
                uint32_t l0_8 = (lane == 0) ? static_cast<unsigned>(iq_ld_u16_cs(blk0 + 8 * 66 + 64)) : 0u;
                uint32_t w1_arr[4] = {lp(blk1, 0), lp(blk1, 2), lp(blk1, 4), lp(blk1, 6)};
                uint32_t l1_arr[4] = {ll(blk1, 0), ll(blk1, 2), ll(blk1, 4), ll(blk1, 6)};
                uint32_t w1_8 = iq_ld_u16_cs(blk1 + 8 * 66 + 2 * lane);
                uint32_t l1_8 = (lane == 0) ? static_cast<unsigned>(iq_ld_u16_cs(blk1 + 8 * 66 + 64)) : 0u;
                auto eval_w = [&](unsigned word, unsigned last, const IqX8& x, float acc) {
                    const unsigned indices = __shfl_sync(0xffffffffu, word, idx_src);
                    const unsigned index = (indices >> idx_sh) & 255u;
                    const unsigned aux_lo = __shfl_sync(0xffffffffu, word, alo_src);
                    const unsigned aux_hi = __shfl_sync(0xffffffffu, word, ahi_src);
                    const unsigned last_w = __shfl_sync(0xffffffffu, last, 0);
                    const unsigned aux = aux_lo | ((chunk == 7 ? last_w : aux_hi) << 16);
                    const unsigned delta = __shfl_sync(0xffffffffu, word, 0);
                    const float sc = half_bits_to_float(delta) * (0.5f + (aux >> 28)) * 0.25f;
                    uint4 q = __ldg(reinterpret_cast<const uint4*>(iq2xxs_bf16_lut.pairs[index]));
                    const uint32_t s = __ldg(ksigns_iq2xs + ((aux >> sgn_sh) & 127u));
                    q.x ^= (s * 0x40008000u) & 0x80008000u;
                    q.y ^= (s * 0x10002000u) & 0x80008000u;
                    q.z ^= (s * 0x04000800u) & 0x80008000u;
                    q.w ^= (s * 0x01000200u) & 0x80008000u;
                    float dot = 0.0f;
                    dot = __fmaf_rn(x.v[0], iq_bf_lo(q.x), dot);
                    dot = __fmaf_rn(x.v[1], iq_bf_hi(q.x), dot);
                    dot = __fmaf_rn(x.v[2], iq_bf_lo(q.y), dot);
                    dot = __fmaf_rn(x.v[3], iq_bf_hi(q.y), dot);
                    dot = __fmaf_rn(x.v[4], iq_bf_lo(q.z), dot);
                    dot = __fmaf_rn(x.v[5], iq_bf_hi(q.z), dot);
                    dot = __fmaf_rn(x.v[6], iq_bf_lo(q.w), dot);
                    dot = __fmaf_rn(x.v[7], iq_bf_hi(q.w), dot);
                    return __fmaf_rn(sc, dot, acc);
                };
#pragma unroll
                for (int pi = 0; pi < 4; ++pi) {
                    {
                        const IqX8 x = iq_unpack_x8(__ldg(reinterpret_cast<const uint4*>(in + (pi * 2) * 256) + lane));
                        a0 = eval_w(w0_arr[pi] & 0xffffu, l0_arr[pi] & 0xffffu, x, a0);
                        a1 = eval_w(w1_arr[pi] & 0xffffu, l1_arr[pi] & 0xffffu, x, a1);
                    }
                    {
                        const IqX8 x = iq_unpack_x8(__ldg(reinterpret_cast<const uint4*>(in + (pi * 2 + 1) * 256) + lane));
                        a0 = eval_w(w0_arr[pi] >> 16, l0_arr[pi] >> 16, x, a0);
                        a1 = eval_w(w1_arr[pi] >> 16, l1_arr[pi] >> 16, x, a1);
                    }
                }
                {
                    const IqX8 x = iq_unpack_x8(__ldg(reinterpret_cast<const uint4*>(in + 8 * 256) + lane));
                    a0 = eval_w(w0_8, l0_8, x, a0);
                    a1 = eval_w(w1_8, l1_8, x, a1);
                }
            } else if constexpr (Format == DS_GGUF_IQ3_XXS) {
                // IQ3_XXS: 98B/block, 9 blocks/row, 2 KiB BF16 LUT + 128B ksigns_iq2xs, pipelined 1 block ahead.
                constexpr size_t kRowBytes = 9 * 98;
                const uint8_t* blk0 = w2 + static_cast<size_t>(row0) * kRowBytes;
                const uint8_t* blk1 = blk0 + kRowBytes;
                const int chunk = lane >> 2;
                const int group = lane & 3;
                const int meta_off = (lane == 0) ? 0 : (64 + 2 * lane);
                const int alo_src = 1 + 2 * chunk;
                const int ahi_src = 2 + 2 * chunk;
                const int sgn_sh = 7 * group;
                auto eval_w = [&](unsigned qpair, unsigned meta, const IqX8& x, float acc) {
                    const unsigned d = __shfl_sync(0xffffffffu, meta, 0);
                    const unsigned aux_lo = __shfl_sync(0xffffffffu, meta, alo_src);
                    const unsigned aux_hi = __shfl_sync(0xffffffffu, meta, ahi_src);
                    const unsigned aux = aux_lo | (aux_hi << 16);
                    const float sc = half_bits_to_float(d) * (0.5f + (aux >> 28)) * 0.5f;
                    const uint32_t s = __ldg(ksigns_iq2xs + ((aux >> sgn_sh) & 127u));
                    uint2 g0 = __ldg(reinterpret_cast<const uint2*>(iq3xxs_bf16_lut.pairs[qpair & 255u]));
                    uint2 g1 = __ldg(reinterpret_cast<const uint2*>(iq3xxs_bf16_lut.pairs[qpair >> 8]));
                    g0.x ^= (s * 0x40008000u) & 0x80008000u;
                    g0.y ^= (s * 0x10002000u) & 0x80008000u;
                    g1.x ^= (s * 0x04000800u) & 0x80008000u;
                    g1.y ^= (s * 0x01000200u) & 0x80008000u;
                    float dot = 0.0f;
                    dot = __fmaf_rn(x.v[0], iq_bf_lo(g0.x), dot);
                    dot = __fmaf_rn(x.v[1], iq_bf_hi(g0.x), dot);
                    dot = __fmaf_rn(x.v[2], iq_bf_lo(g0.y), dot);
                    dot = __fmaf_rn(x.v[3], iq_bf_hi(g0.y), dot);
                    dot = __fmaf_rn(x.v[4], iq_bf_lo(g1.x), dot);
                    dot = __fmaf_rn(x.v[5], iq_bf_hi(g1.x), dot);
                    dot = __fmaf_rn(x.v[6], iq_bf_lo(g1.y), dot);
                    dot = __fmaf_rn(x.v[7], iq_bf_hi(g1.y), dot);
                    return __fmaf_rn(sc, dot, acc);
                };
                unsigned q0 = iq_ld_u16_cs(blk0 + 2 + 2 * lane);
                unsigned q1 = iq_ld_u16_cs(blk1 + 2 + 2 * lane);
                unsigned m0 = (lane < 17) ? static_cast<unsigned>(iq_ld_u16_cs(blk0 + meta_off)) : 0u;
                unsigned m1 = (lane < 17) ? static_cast<unsigned>(iq_ld_u16_cs(blk1 + meta_off)) : 0u;
#pragma unroll 1
                for (int b = 0; b < 9; ++b) {
                    unsigned q0n = 0, q1n = 0, m0n = 0, m1n = 0;
                    if (b + 1 < 9) {
                        const size_t bo = static_cast<size_t>(b + 1) * 98;
                        q0n = iq_ld_u16_cs(blk0 + bo + 2 + 2 * lane);
                        q1n = iq_ld_u16_cs(blk1 + bo + 2 + 2 * lane);
                        if (lane < 17) {
                            m0n = iq_ld_u16_cs(blk0 + bo + meta_off);
                            m1n = iq_ld_u16_cs(blk1 + bo + meta_off);
                        }
                    }
                    const IqX8 x = iq_unpack_x8(__ldg(reinterpret_cast<const uint4*>(in + b * 256) + lane));
                    a0 = eval_w(q0, m0, x, a0);
                    a1 = eval_w(q1, m1, x, a1);
                    q0 = q0n; q1 = q1n; m0 = m0n; m1 = m1n;
                }
            } else {
                // IQ3_S: 110B/block, 9 blocks/row, 4 KiB BF16 LUT, pipelined 1 block ahead.
                constexpr size_t kRowBytes = 9 * 110;
                const uint8_t* blk0 = w2 + static_cast<size_t>(row0) * kRowBytes;
                const uint8_t* blk1 = blk0 + kRowBytes;
                const int chunk = lane >> 2;
                const int group = lane & 3;
                const int meta_off = (lane == 0) ? 0 : (64 + 2 * lane);
                const int qh_src = 1 + (chunk >> 1);
                const int sgn_src = 5 + (lane >> 1);
                const int sc_src = 21 + (chunk >> 2);
                const int ch_sh = 8 * (chunk & 1);
                const int ln_sh = 8 * (lane & 1);
                const int sc_b_sh = 8 * ((chunk >> 1) & 1);
                const int sc_n_sh = 4 * (chunk & 1);
                auto eval_w = [&](unsigned qpair, unsigned meta, const IqX8& x, float acc) {
                    const unsigned d = __shfl_sync(0xffffffffu, meta, 0);
                    const unsigned qh_b = (__shfl_sync(0xffffffffu, meta, qh_src) >> ch_sh) & 255u;
                    const unsigned high = qh_b >> (2 * group);
                    const uint32_t s = (__shfl_sync(0xffffffffu, meta, sgn_src) >> ln_sh) & 255u;
                    const unsigned sc_b = (__shfl_sync(0xffffffffu, meta, sc_src) >> sc_b_sh) & 255u;
                    const unsigned sub = (sc_b >> sc_n_sh) & 15u;
                    const float sc = half_bits_to_float(d) * (2 * sub + 1);
                    const unsigned idx0 = (qpair & 255u) | ((high & 1u) << 8);
                    const unsigned idx1 = (qpair >> 8) | ((high & 2u) << 7);
                    uint2 g0 = __ldg(reinterpret_cast<const uint2*>(iq3s_bf16_lut.pairs[idx0]));
                    uint2 g1 = __ldg(reinterpret_cast<const uint2*>(iq3s_bf16_lut.pairs[idx1]));
                    g0.x ^= (s * 0x40008000u) & 0x80008000u;
                    g0.y ^= (s * 0x10002000u) & 0x80008000u;
                    g1.x ^= (s * 0x04000800u) & 0x80008000u;
                    g1.y ^= (s * 0x01000200u) & 0x80008000u;
                    float dot = 0.0f;
                    dot = __fmaf_rn(x.v[0], iq_bf_lo(g0.x), dot);
                    dot = __fmaf_rn(x.v[1], iq_bf_hi(g0.x), dot);
                    dot = __fmaf_rn(x.v[2], iq_bf_lo(g0.y), dot);
                    dot = __fmaf_rn(x.v[3], iq_bf_hi(g0.y), dot);
                    dot = __fmaf_rn(x.v[4], iq_bf_lo(g1.x), dot);
                    dot = __fmaf_rn(x.v[5], iq_bf_hi(g1.x), dot);
                    dot = __fmaf_rn(x.v[6], iq_bf_lo(g1.y), dot);
                    dot = __fmaf_rn(x.v[7], iq_bf_hi(g1.y), dot);
                    return __fmaf_rn(sc, dot, acc);
                };
                unsigned q0 = iq_ld_u16_cs(blk0 + 2 + 2 * lane);
                unsigned q1 = iq_ld_u16_cs(blk1 + 2 + 2 * lane);
                unsigned m0 = (lane < 23) ? static_cast<unsigned>(iq_ld_u16_cs(blk0 + meta_off)) : 0u;
                unsigned m1 = (lane < 23) ? static_cast<unsigned>(iq_ld_u16_cs(blk1 + meta_off)) : 0u;
#pragma unroll 1
                for (int b = 0; b < 9; ++b) {
                    unsigned q0n = 0, q1n = 0, m0n = 0, m1n = 0;
                    if (b + 1 < 9) {
                        const size_t bo = static_cast<size_t>(b + 1) * 110;
                        q0n = iq_ld_u16_cs(blk0 + bo + 2 + 2 * lane);
                        q1n = iq_ld_u16_cs(blk1 + bo + 2 + 2 * lane);
                        if (lane < 23) {
                            m0n = iq_ld_u16_cs(blk0 + bo + meta_off);
                            m1n = iq_ld_u16_cs(blk1 + bo + meta_off);
                        }
                    }
                    const IqX8 x = iq_unpack_x8(__ldg(reinterpret_cast<const uint4*>(in + b * 256) + lane));
                    a0 = eval_w(q0, m0, x, a0);
                    a1 = eval_w(q1, m1, x, a1);
                    q0 = q0n; q1 = q1n; m0 = m0n; m1 = m1n;
                }
            }
            a0 = reduce_gguf_dot<Format>(a0);
            a1 = reduce_gguf_dot<Format>(a1);
        } else {
            float a_arr[2] = {0.0f, 0.0f};
#pragma unroll 1
            for (int r = 0; r < 2; ++r) {
                if (row0 + r < hidden) a_arr[r] = typed_expert_dot<Format>(in, w2, row0 + r, inter, lane);
            }
            a0 = a_arr[0];
            a1 = a_arr[1];
        }
        if (lane == 0) {
            dots[0][slot] = a0;
            dots[1][slot] = a1;
        }
    }
    __syncthreads();
    if (row0 >= hidden || slot != 0 || lane != 0) return;

    // Keep the baseline's FP32 FMA order for both rows.
    float* dest0 = output + static_cast<size_t>(token) * hidden + row0;
    float sum0 = zero_out ? 0.0f : dest0[0];
    float sum1 = (row0 + 1 < hidden) ? (zero_out ? 0.0f : dest0[1]) : 0.0f;
#pragma unroll
    for (int i = 0; i < kMoeDecodeRoutes; ++i) {
        const int id = topk_ids[route_base + i];
        if (id >= 0 && id < n_experts) {
            if constexpr (ColdMode == 1) {
                if (!experts[id].is_vram) continue;
            } else if constexpr (ColdMode == 2) {
                if (source_experts[id].is_vram) continue;
            }
            const float wt = topk_weights[route_base + i] * routing_scale;
            sum0 = __fmaf_rn(wt, dots[0][i], sum0);
            sum1 = __fmaf_rn(wt, dots[1][i], sum1);
        }
    }
    dest0[0] = sum0;
    if (row0 + 1 < hidden) dest0[1] = sum1;
}

// Stage up to `capacity` unique host-resident Maya-S experts across `n_routes` (1..=64)
// into the reused prefill buffer using 82 cooperative CTAs (1 per SM on RTX 3090).
// Fast-exits in ~3 us when all routed experts are already in VRAM; prioritizes
// highest-multiplicity cold experts when M > 1 exceeds staging capacity.
__global__ void stage_iq3_decode_experts_fast(
    const int32_t* __restrict__ ids, int n_routes,
    const DsGgufExpertPtrs* __restrict__ source, DsGgufExpertPtrs* __restrict__ selected,
    uint4* __restrict__ buffer, int count, int capacity, int gate_words, int down_words,
    int32_t* __restrict__ num_cold_out = nullptr) {
    __shared__ int32_t s_ids[64];
    __shared__ int32_t s_cold_ids[8];
    __shared__ int32_t s_uniq_cold[64];
    __shared__ int8_t s_uniq_hits[64];
    __shared__ int8_t s_route_slot[64];
    __shared__ int s_num_staged;

    const int tx = threadIdx.x;
    int id = -1;
    int is_vram = 1;
    if (tx < n_routes) {
        id = ids[tx];
        s_ids[tx] = id;
        if (id >= 0 && id < count) {
            is_vram = source[id].is_vram;
        }
    }
    if (__syncthreads_and(is_vram != 0)) {
        if (blockIdx.x == 0 && tx == 0 && num_cold_out) *num_cold_out = 0;
        if (blockIdx.x == 0 && tx < n_routes && id >= 0 && id < count) {
            bool first = true;
            for (int j = 0; j < tx; ++j) {
                if (s_ids[j] == id) { first = false; break; }
            }
            if (first) selected[id] = source[id];
        }
        return;
    }

    if (tx == 0) {
        int n_cold = 0;
        for (int i = 0; i < n_routes; ++i) {
            s_route_slot[i] = -1;
            const int eid = s_ids[i];
            if (eid < 0 || eid >= count) continue;
            if (source[eid].is_vram) continue;
            int found = -1;
            for (int c = 0; c < n_cold; ++c) {
                if (s_uniq_cold[c] == eid) { found = c; break; }
            }
            if (found >= 0) {
                s_uniq_hits[found]++;
            } else {
                s_uniq_cold[n_cold] = eid;
                s_uniq_hits[n_cold] = 1;
                ++n_cold;
            }
        }
        const int cap = min(capacity, 8);
        const int k = min(n_cold, cap);
        for (int ord = 0; ord < k; ++ord) {
            int best = ord;
            for (int c = ord + 1; c < n_cold; ++c) {
                if (s_uniq_hits[c] > s_uniq_hits[best]) best = c;
            }
            if (best != ord) {
                const int32_t tid = s_uniq_cold[ord]; s_uniq_cold[ord] = s_uniq_cold[best]; s_uniq_cold[best] = tid;
                const int8_t th = s_uniq_hits[ord]; s_uniq_hits[ord] = s_uniq_hits[best]; s_uniq_hits[best] = th;
            }
            s_cold_ids[ord] = s_uniq_cold[ord];
        }
        for (int i = 0; i < n_routes; ++i) {
            const int eid = s_ids[i];
            for (int ord = 0; ord < k; ++ord) {
                if (s_cold_ids[ord] == eid) { s_route_slot[i] = static_cast<int8_t>(ord); break; }
            }
        }
        s_num_staged = k;
        if (blockIdx.x == 0 && num_cold_out) *num_cold_out = n_cold;
    }
    __syncthreads();

    const size_t exp_words = static_cast<size_t>(2 * gate_words + down_words);
    if (blockIdx.x == 0 && tx < n_routes && id >= 0 && id < count) {
        bool first = true;
        for (int j = 0; j < tx; ++j) {
            if (s_ids[j] == id) { first = false; break; }
        }
        if (first) {
            auto expert = source[id];
            const int ord = s_route_slot[tx];
            if (ord >= 0) {
                uint4* base = buffer + static_cast<size_t>(ord) * exp_words;
                expert.w1 = reinterpret_cast<const uint8_t*>(base);
                expert.w2 = reinterpret_cast<const uint8_t*>(base + gate_words);
                expert.w3 = reinterpret_cast<const uint8_t*>(base + gate_words + down_words);
                expert.is_vram = 1;
            }
            selected[id] = expert;
        }
    }

    const int k = s_num_staged;
    const int tid = blockIdx.x * blockDim.x + tx;
    const int stride = gridDim.x * blockDim.x;
    for (int ord = 0; ord < k; ++ord) {
        const auto expert = source[s_cold_ids[ord]];
        uint4* dst_w1 = buffer + static_cast<size_t>(ord) * exp_words;
        uint4* dst_w2 = dst_w1 + gate_words;
        uint4* dst_w3 = dst_w2 + down_words;
        const auto* src_w1 = reinterpret_cast<const uint4*>(expert.w1);
        const auto* src_w2 = reinterpret_cast<const uint4*>(expert.w2);
        const auto* src_w3 = reinterpret_cast<const uint4*>(expert.w3);
        for (int i = tid; i < gate_words; i += stride) {
            uint4 v;
            asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                         : "l"(src_w1 + i));
            dst_w1[i] = v;
        }
        for (int i = tid; i < down_words; i += stride) {
            uint4 v;
            asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                         : "l"(src_w2 + i));
            dst_w2[i] = v;
        }
        for (int i = tid; i < gate_words; i += stride) {
            uint4 v;
            asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                         : "l"(src_w3 + i));
            dst_w3[i] = v;
        }
    }
}

// Decode ring layout: a small metadata header, then slots sized for the
// largest Maya-S expert (IQ2_S w1/w3 + IQ3_S w2 at 5120 x 2304).
constexpr int kDecodeRingMaxSlots = 8;
constexpr size_t kDecodeRingHeaderBytes = 256;
constexpr int kDecodePlanMaxCopies = 16;
constexpr size_t kDecodePlanBytes = 256;
constexpr size_t kDecodeRingSlotBytes = static_cast<size_t>(5120 * 2304 / 256) * (2 * 82 + 110);

// Per-layer ring of recently staged Maya-S decode experts. Consecutive decode
// steps often route to the same cold expert at a layer; a ring hit reuses the
// already-copied weights instead of another PCIe transfer. Bytes are copied
// unchanged, so results are bit-identical. Each ring belongs to one backbone
// layer on one GPU and is only touched in that GPU's stream order.
struct DsGgufDecodeRingMeta {
    int32_t owner[kDecodeRingMaxSlots];
    uint32_t stamp[kDecodeRingMaxSlots];
    uint32_t clock;
};
static_assert(sizeof(DsGgufDecodeRingMeta) <= kDecodeRingHeaderBytes);

struct Iq3DecodePlan {
    int32_t num_cold;
    int32_t n_copy;
    int32_t copy_ids[kDecodePlanMaxCopies];
    uint4* copy_dst[kDecodePlanMaxCopies];
};
static_assert(sizeof(Iq3DecodePlan) <= kDecodePlanBytes);

__global__ void init_decode_rings(uint8_t* base, int layers, size_t layer_bytes) {
    const int layer = blockIdx.x;
    if (layer >= layers || threadIdx.x != 0) return;
    auto* meta = reinterpret_cast<DsGgufDecodeRingMeta*>(base + static_cast<size_t>(layer) * layer_bytes);
    for (int s = 0; s < kDecodeRingMaxSlots; ++s) {
        meta->owner[s] = -1;
        meta->stamp[s] = 0;
    }
    meta->clock = 0;
}

// One block plans the step: ring hits need no copy; misses fill the least
// recently used ring slot not needed by this step, then the shared buffer.
// Highest-multiplicity cold experts are placed first.
__global__ void __launch_bounds__(64) stage_iq3_decode_plan(
    const int32_t* __restrict__ ids, int n_routes,
    const DsGgufExpertPtrs* __restrict__ source, DsGgufExpertPtrs* __restrict__ selected,
    uint4* __restrict__ buffer, int capacity, uint8_t* __restrict__ ring, int ring_slots,
    int count, int gate_words, int down_words, Iq3DecodePlan* __restrict__ plan) {
    __shared__ int32_t s_ids[64];
    __shared__ int32_t s_uniq[64];
    __shared__ int8_t s_hits[64];
    __shared__ uint4* s_dst[64];
    __shared__ int s_n_cold;

    const int tx = threadIdx.x;
    if (tx < n_routes) s_ids[tx] = ids[tx];
    __syncthreads();
    if (tx == 0) {
        int n_cold = 0;
        for (int i = 0; i < n_routes; ++i) {
            const int eid = s_ids[i];
            if (eid < 0 || eid >= count || source[eid].is_vram) continue;
            int found = -1;
            for (int c = 0; c < n_cold; ++c) {
                if (s_uniq[c] == eid) { found = c; break; }
            }
            if (found >= 0) {
                s_hits[found]++;
            } else {
                s_uniq[n_cold] = eid;
                s_hits[n_cold] = 1;
                ++n_cold;
            }
        }
        for (int ord = 0; ord < n_cold; ++ord) {
            int best = ord;
            for (int c = ord + 1; c < n_cold; ++c) {
                if (s_hits[c] > s_hits[best]) best = c;
            }
            if (best != ord) {
                const int32_t t_id = s_uniq[ord]; s_uniq[ord] = s_uniq[best]; s_uniq[best] = t_id;
                const int8_t t_h = s_hits[ord]; s_hits[ord] = s_hits[best]; s_hits[best] = t_h;
            }
            s_dst[ord] = nullptr;
        }
        const size_t exp_words = static_cast<size_t>(2 * gate_words + down_words);
        auto* meta = reinterpret_cast<DsGgufDecodeRingMeta*>(ring);
        auto* slots = reinterpret_cast<uint4*>(ring + kDecodeRingHeaderBytes);
        const uint32_t now = meta->clock + 1;
        meta->clock = now;
        unsigned used = 0;
        for (int c = 0; c < n_cold; ++c) {
            for (int s = 0; s < ring_slots; ++s) {
                if (meta->owner[s] == s_uniq[c]) {
                    s_dst[c] = slots + static_cast<size_t>(s) * exp_words;
                    meta->stamp[s] = now;
                    used |= 1u << s;
                    break;
                }
            }
        }
        int n_copy = 0;
        int next_buffer = 0;
        for (int c = 0; c < n_cold && n_copy < kDecodePlanMaxCopies; ++c) {
            if (s_dst[c]) continue;
            int victim = -1;
            for (int s = 0; s < ring_slots; ++s) {
                if ((used >> s) & 1u) continue;
                if (victim < 0 || meta->stamp[s] < meta->stamp[victim]) victim = s;
            }
            if (victim >= 0) {
                meta->owner[victim] = s_uniq[c];
                meta->stamp[victim] = now;
                used |= 1u << victim;
                s_dst[c] = slots + static_cast<size_t>(victim) * exp_words;
            } else if (next_buffer < capacity) {
                s_dst[c] = buffer + static_cast<size_t>(next_buffer++) * exp_words;
            } else {
                continue;
            }
            plan->copy_ids[n_copy] = s_uniq[c];
            plan->copy_dst[n_copy] = s_dst[c];
            ++n_copy;
        }
        plan->num_cold = n_cold;
        plan->n_copy = n_copy;
        s_n_cold = n_cold;
    }
    __syncthreads();
    if (tx < n_routes) {
        const int id = s_ids[tx];
        if (id < 0 || id >= count) return;
        for (int j = 0; j < tx; ++j) {
            if (s_ids[j] == id) return;
        }
        auto expert = source[id];
        if (!expert.is_vram) {
            for (int c = 0; c < s_n_cold; ++c) {
                if (s_uniq[c] != id) continue;
                if (uint4* base = s_dst[c]) {
                    expert.w1 = reinterpret_cast<const uint8_t*>(base);
                    expert.w2 = reinterpret_cast<const uint8_t*>(base + gate_words);
                    expert.w3 = reinterpret_cast<const uint8_t*>(base + gate_words + down_words);
                    expert.is_vram = 1;
                }
                break;
            }
        }
        selected[id] = expert;
    }
}

// Copy the planned experts over PCIe (16 CTAs saturate PCIe 4.0 x16 on RTX 3090).
__global__ void stage_iq3_decode_copy(
    const DsGgufExpertPtrs* __restrict__ source, const Iq3DecodePlan* __restrict__ plan,
    int gate_words, int down_words) {
    const int n = plan->n_copy;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int k = 0; k < n; ++k) {
        const auto expert = source[plan->copy_ids[k]];
        uint4* dst_w1 = plan->copy_dst[k];
        uint4* dst_w2 = dst_w1 + gate_words;
        uint4* dst_w3 = dst_w2 + down_words;
        const auto* src_w1 = reinterpret_cast<const uint4*>(expert.w1);
        const auto* src_w2 = reinterpret_cast<const uint4*>(expert.w2);
        const auto* src_w3 = reinterpret_cast<const uint4*>(expert.w3);
        for (int i = tid; i < gate_words; i += stride) {
            uint4 v;
            asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                         : "l"(src_w1 + i));
            dst_w1[i] = v;
        }
        for (int i = tid; i < down_words; i += stride) {
            uint4 v;
            asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                         : "l"(src_w2 + i));
            dst_w2[i] = v;
        }
        for (int i = tid; i < gate_words; i += stride) {
            uint4 v;
            asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                         : "l"(src_w3 + i));
            dst_w3[i] = v;
        }
    }
}

struct ExpertGroup {
    int expert;
    int start;
    int count;
};

struct ColdExpertStage {
    DsGgufExpertPtrs* table;
    int32_t* slots;
    uint8_t* packed;
    size_t gate_bytes;
    size_t down_bytes;
    size_t gate_stride;
    size_t expert_stride;
    int capacity;
};

// Workspace is [group count, route indices, group descriptors]. There can be at
// most one group per route. Group order does not affect output accumulation.
__device__ __forceinline__ ExpertGroup* expert_groups(int32_t* plan, int routes) {
    return reinterpret_cast<ExpertGroup*>(plan + 1 + routes);
}

template <bool PreserveSmallMmaTail = false, bool StageCold = false, bool SelectBusy = false>
__global__ void gguf_bucket_expert_routes(
    const int32_t* topk_ids, int32_t* plan, int routes, int n_experts, int group_size,
    const DsGgufExpertPtrs* experts = nullptr, ColdExpertStage stage = {},
    uint32_t* busy_groups = nullptr, int busy_min_routes = 0, int busy_max_routes = 0) {
    __shared__ int counts[kMaxGroupedExperts];
    __shared__ int offsets[kMaxGroupedExperts];
    __shared__ int starts[kMaxGroupedExperts];
    __shared__ int next_route, next_group;
    const int thread = threadIdx.x;
    const int ordered_rows = PreserveSmallMmaTail ? group_size / 2 : group_size;
    if (thread < n_experts) {
        counts[thread] = 0;
        if constexpr (SelectBusy) busy_groups[thread] = 0;
    }
    if (thread == 0) {
        next_route = 0;
        next_group = 0;
    }
    __syncthreads();

    for (int route = thread; route < routes; route += blockDim.x) {
        const int expert = topk_ids[route];
        if (expert >= 0 && expert < n_experts) atomicAdd(&counts[expert], 1);
    }
    __syncthreads();

    if (thread < n_experts && counts[thread] > 0) {
        const int count = counts[thread];
        const int start = atomicAdd(&next_route, count);
        starts[thread] = start;
        offsets[thread] = 0;
        const bool busy = SelectBusy && count >= busy_min_routes && count <= busy_max_routes;
        if (busy) busy_groups[thread] = (static_cast<uint32_t>(start) << 16) | count;
        if (!busy) {
            const int groups = (count + group_size - 1) / group_size;
            const int tail = count % group_size;
            // Match the 16-route partition's GEMV tail. Merging those rows
            // into a 32-route MMA tile would change their accumulation order.
            const bool split_tail = PreserveSmallMmaTail &&
                tail > ordered_rows && tail < ordered_rows + kTensorMinRoutes;
            const int first = atomicAdd(&next_group, groups + split_tail);
            auto* descriptors = expert_groups(plan, routes);
            for (int i = 0; i < groups; ++i) {
                const int first_route = group_size * i;
                const int rows = split_tail && i == groups - 1
                    ? ordered_rows : min(group_size, count - first_route);
                descriptors[first + i] = {thread, start + first_route, rows};
            }
            if (split_tail) {
                const int tail_rows = tail - ordered_rows;
                descriptors[first + groups] = {thread, start + count - tail_rows, tail_rows};
            }
        }
    }
    __syncthreads();

    for (int route = thread; route < routes; route += blockDim.x) {
        const int expert = topk_ids[route];
        if (expert >= 0 && expert < n_experts && counts[expert] <= ordered_rows) {
            const int position = atomicAdd(&offsets[expert], 1);
            plan[1 + starts[expert] + position] = route;
        }
    }

    // Assign split groups in token order. A short final group can use a
    // different dot kernel, so atomic ordering could change a token's math.
    if (thread < n_experts && counts[thread] > ordered_rows) {
        int dst = 1 + starts[thread];
        for (int route = 0; route < routes; ++route) {
            if (topk_ids[route] == thread) plan[dst++] = route;
        }
    }
    if (thread == 0) plan[0] = next_group;

    if constexpr (StageCold) {
        // Reuse offsets after the route indices are finished. Stage the mapped
        // experts with the most routes, breaking ties in expert ID order.
        __syncthreads();
        if (thread < stage.capacity) stage.slots[thread] = -1;
        if (thread < n_experts) {
            const auto expert = experts[thread];
            stage.table[thread] = expert;
            const auto addresses = reinterpret_cast<uintptr_t>(expert.w1) |
                reinterpret_cast<uintptr_t>(expert.w2) | reinterpret_cast<uintptr_t>(expert.w3);
            offsets[thread] = (expert.is_vram || addresses % alignof(uint4)) ? 0 : counts[thread];
        }
        __syncthreads();
        if (thread < n_experts && offsets[thread] >= kTensorMinRoutes) {
            const int count = offsets[thread];
            int slot = 0;
            for (int expert = 0; expert < n_experts && slot < stage.capacity; ++expert) {
                slot += offsets[expert] > count || (offsets[expert] == count && expert < thread);
            }
            if (slot < stage.capacity) stage.slots[slot] = thread;
        }
    }
}

__global__ void gguf_stage_cold_experts(const DsGgufExpertPtrs* experts, ColdExpertStage stage) {
    const int slot = blockIdx.y / 3;
    const int projection = blockIdx.y % 3;
    const int id = stage.slots[slot];
    if (id < 0) return;
    const auto expert = experts[id];
    const auto* src = projection == 0 ? expert.w1 : projection == 1 ? expert.w3 : expert.w2;
    const size_t bytes = projection == 2 ? stage.down_bytes : stage.gate_bytes;
    auto* dst = stage.packed + slot * stage.expert_stride + projection * stage.gate_stride;
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t vectors = bytes / sizeof(uint4);
    for (size_t item = i; item < vectors; item += blockDim.x * gridDim.x) {
        reinterpret_cast<uint4*>(dst)[item] = reinterpret_cast<const uint4*>(src)[item];
    }
    if (i < bytes % sizeof(uint4)) dst[vectors * sizeof(uint4) + i] = src[vectors * sizeof(uint4) + i];
    if (i == 0) {
        if (projection == 0) {
            stage.table[id].w1 = dst;
            stage.table[id].is_vram = 1;
        }
        else if (projection == 1) stage.table[id].w3 = dst;
        else stage.table[id].w2 = dst;
    }
}

// Each group has at most sixteen routes. Four warps split the K dimension,
// then combine their FP32 accumulators before the existing output conversion.
namespace wmma = nvcuda::wmma;
using TensorAccumulator = wmma::fragment<wmma::accumulator, 16, 16, 16, float>;

struct TensorGgufTile {
    union {
        struct {
            __nv_bfloat16 input[kTensorRows * kTensorK];
            __nv_bfloat16 weight[3][kTensorRows * kTensorK];
        };
        float partial[kWarpsPerBlock][kTensorRows * kTensorRows];
    };
};

template <DsGgufType Format>
__device__ __forceinline__ void stage_tensor_weights(
    TensorGgufTile& tile, const uint8_t* weights, int first_row, int n, int k, int first_k) {
    const int lane = threadIdx.x & 31;
    for (int r = threadIdx.x >> 5; r < kTensorRows; r += kWarpsPerBlock) {
        const int row = first_row + r;
        for (int offset = 0; offset < kTensorK; offset += block_values<Format>) {
            const auto* block = row < n ? weight_row<Format>(weights, row, k) +
                (first_k + offset) / block_values<Format> * block_bytes<Format> : nullptr;
            const auto store = [&](int col, float value) {
                const int index = r * kTensorK + offset + col;
                // Truncation retains the sign and leading eight significant
                // bits. Two residuals retain the remaining FP32 mantissa bits.
                const unsigned hi = __float_as_uint(value) & 0xffff0000u;
                const float remainder = __fsub_rn(value, __uint_as_float(hi));
                const unsigned mid = __float_as_uint(remainder) & 0xffff0000u;
                const float low = __fsub_rn(remainder, __uint_as_float(mid));
                tile.weight[0][index] = __ushort_as_bfloat16(hi >> 16);
                tile.weight[1][index] = __ushort_as_bfloat16(mid >> 16);
                tile.weight[2][index] = __float2bfloat16_rn(low);
            };
            if (block) {
                decode_lane<Format>(block, lane, store);
            } else if constexpr (block_values<Format> == 256) {
#pragma unroll
                for (int j = 0; j < 8; ++j) store(lane + 32 * j, 0.0f);
            } else {
                store(lane, 0.0f);
            }
        }
    }
}

__device__ __forceinline__ void tensor_tile_dot(const TensorGgufTile& tile, TensorAccumulator& sum) {
    const int warp = threadIdx.x >> 5;
    for (int k = warp * (kTensorK / kWarpsPerBlock);
         k < (warp + 1) * (kTensorK / kWarpsPerBlock); k += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a;
        wmma::load_matrix_sync(a, tile.input + k, kTensorK);
#pragma unroll
        for (int part = 0; part < 3; ++part) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b;
            wmma::load_matrix_sync(b, tile.weight[part] + k, kTensorK);
            wmma::mma_sync(sum, a, b, sum);
        }
    }
}

template <DsGgufType Format>
__device__ __forceinline__ void gguf_tensor_weight_tile(
    TensorGgufTile& tile, const uint8_t* weights, int first_row, int n, int k, int first_k,
    TensorAccumulator& sum) {
    stage_tensor_weights<Format>(tile, weights, first_row, n, k, first_k);
    __syncthreads();
    tensor_tile_dot(tile, sum);
    __syncthreads();
}

template <DsGgufType Format, bool GateUp, typename InputRow, typename Write>
__device__ __forceinline__ void gguf_tensor_dot(
    TensorGgufTile& tile, const uint8_t* weights, const uint8_t* up_weights,
    int first_row, int n, int k, int count, InputRow input_row, Write write, float limit) {
    TensorAccumulator dot, up;
    wmma::fill_fragment(dot, 0.0f);
    if constexpr (GateUp) wmma::fill_fragment(up, 0.0f);
    for (int first_k = 0; first_k < k; first_k += kTensorK) {
        auto* packed = reinterpret_cast<uint4*>(tile.input);
        for (int item = threadIdx.x; item < kTensorRows * (kTensorK / 8); item += blockDim.x) {
            const int token = item / (kTensorK / 8);
            const int offset = (item % (kTensorK / 8)) * 8;
            packed[item] = token < count ?
                reinterpret_cast<const uint4*>(input_row(token) + first_k + offset)[0] : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
        gguf_tensor_weight_tile<Format>(tile, weights, first_row, n, k, first_k, dot);
        if constexpr (GateUp) {
            gguf_tensor_weight_tile<Format>(tile, up_weights, first_row, n, k, first_k, up);
        }
    }

    const int warp = threadIdx.x >> 5;
    wmma::store_matrix_sync(tile.partial[warp], dot, kTensorRows, wmma::mem_row_major);
    __syncthreads();
    constexpr int outputs_per_thread = kTensorRows * kTensorRows / kThreads;
    float reduced[outputs_per_thread];
#pragma unroll
    for (int output = 0; output < outputs_per_thread; ++output) {
        const int i = threadIdx.x + output * kThreads;
        reduced[output] = tile.partial[0][i] + tile.partial[1][i] +
                          tile.partial[2][i] + tile.partial[3][i];
    }
    if constexpr (GateUp) {
        __syncthreads();
        wmma::store_matrix_sync(tile.partial[warp], up, kTensorRows, wmma::mem_row_major);
        __syncthreads();
    }
#pragma unroll
    for (int output = 0; output < outputs_per_thread; ++output) {
        const int i = threadIdx.x + output * kThreads;
        const int token = i / kTensorRows;
        const int row = first_row + i % kTensorRows;
        if (token >= count || row >= n) continue;
        float value = reduced[output];
        if constexpr (GateUp) {
            const float upward = tile.partial[0][i] + tile.partial[1][i] + tile.partial[2][i] + tile.partial[3][i];
            value = gguf_swiglu(value, upward, limit);
        }
        write(token, row, value);
    }
    __syncthreads();
}

template <DsGgufType Format>
__global__ void gguf_tensor_prefill_correction(
    const uint16_t* input, const uint8_t* weights, uint16_t* output,
    const uint16_t* rounded_weights, int m, int n, int k, int output_stride) {
    __shared__ __align__(32) TensorGgufTile tile;
    const int first_row = blockIdx.x * kTensorRows;
    const int first_token = blockIdx.y * kTensorRows;
    const int row = first_row + threadIdx.x;
    const bool inexact = threadIdx.x < kTensorRows && row < n && rounded_weights && rounded_weights[row];
    if (rounded_weights && !__syncthreads_or(inexact)) return;
    gguf_tensor_dot<Format, false>(
        tile, weights, nullptr, first_row, n, k, min(kTensorRows, m - first_token),
        [&](int token) { return input + static_cast<size_t>(first_token + token) * k; },
        [&](int token, int col, float value) {
            if (!rounded_weights || rounded_weights[col]) {
                output[static_cast<size_t>(first_token + token) * output_stride + col] = f32_to_bf16(value);
            }
        }, 0.0f);
}

template <DsGgufType Format, bool Down>
__global__ void gguf_tensor_expert_kernel(
    const uint16_t* input, const DsGgufExpertPtrs* experts, int32_t* plan, void* output,
    int routes, int top_k, int n, int k, float limit) {
    __shared__ __align__(32) TensorGgufTile tile;
    __shared__ int route[kTensorRows];
    const auto* descriptors = expert_groups(plan, routes);
    for (int job = blockIdx.y; job < plan[0]; job += gridDim.y) {
        const auto group = descriptors[job];
        if (group.count < kTensorMinRoutes) continue;
        if (threadIdx.x < group.count) route[threadIdx.x] = plan[1 + group.start + threadIdx.x];
        __syncthreads();
        const auto& expert = experts[group.expert];
        gguf_tensor_dot<Format, !Down>(tile, Down ? expert.w2 : expert.w1, expert.w3,
            blockIdx.x * kTensorRows, n, k, group.count,
            [&](int token) { return input + static_cast<size_t>(Down ? route[token] : route[token] / top_k) * k; },
            [&](int token, int row, float value) {
                const size_t index = static_cast<size_t>(route[token]) * n + row;
                if constexpr (Down) static_cast<float*>(output)[index] = value;
                else static_cast<uint16_t*>(output)[index] = f32_to_bf16(value);
            }, limit);
    }
}

constexpr int kMoeMmaTiles = 2;
constexpr int kMoeMmaRows = 8 * kMoeMmaTiles;

template <DsGgufType Format, bool Down, bool StagedWeights = Format != DS_GGUF_Q8_0,
          int Tiles = kMoeMmaTiles>
__global__ void gguf_moe_mma_kernel(
    const uint16_t* input, const DsGgufExpertPtrs* experts, int32_t* plan, void* output,
    int routes, int top_k, int n, int k, float limit,
    bool resident_only, DsGgufExpertPtrs staged, ExpertGroup staged_group) {
    constexpr int channels = kMmaChannels * (Down ? kWarpsPerBlock : kWarpsPerBlock / 2);
    constexpr int rows = 8 * Tiles;
    __shared__ GgufMmaPanel<Format, Tiles, kWarpsPerBlock, StagedWeights> panel;
    __shared__ int route[rows];
    __shared__ float gate_up[Down ? 1 : 2][Down ? 1 : rows * channels];
    const int thread = threadIdx.x;
    const int warp = thread >> 5;
    const int first_channel = blockIdx.x * channels;
    const int row = first_channel + (Down ? warp : warp % (kWarpsPerBlock / 2)) * kMmaChannels;
    const auto* descriptors = expert_groups(plan, routes);
    const bool use_staged = staged_group.count > 0;
    const int jobs = use_staged ? (staged_group.count + rows - 1) / rows : plan[0];
    for (int job = blockIdx.y; job < jobs; job += gridDim.y) {
        const int first = job * rows;
        const auto group = use_staged
            ? ExpertGroup{staged_group.expert, staged_group.start + first,
                          min(rows, staged_group.count - first)}
            : descriptors[job];
        const auto& expert = use_staged ? staged : experts[group.expert];
        if ((!use_staged && group.count < kTensorMinRoutes) || (resident_only && !expert.is_vram)) continue;
        if (thread < group.count) route[thread] = plan[1 + group.start + thread];
        __syncthreads();
        const int projection = warp / (kWarpsPerBlock / 2);
        const auto* weights = Down ? expert.w2 : projection == 0 ? expert.w1 : expert.w3;
        gguf_prefill_mma_dot<Format>(panel, weights, row, n, k, group.count,
            [&](int token) {
                return input + static_cast<size_t>(Down ? route[token] : route[token] / top_k) * k;
            },
            [&](int token, int channel, float value) {
                if (token >= group.count || channel >= n) return;
                if constexpr (Down) {
                    static_cast<float*>(output)[static_cast<size_t>(route[token]) * n + channel] = value;
                } else {
                    gate_up[projection][token * channels + channel - first_channel] = value;
                }
            });
        if constexpr (!Down) {
            __syncthreads();
            for (int i = thread; i < group.count * channels; i += kThreads) {
                const int channel = first_channel + i % channels;
                if (channel >= n) continue;
                const size_t dest = static_cast<size_t>(route[i / channels]) * n + channel;
                static_cast<uint16_t*>(output)[dest] =
                    f32_to_bf16(gguf_swiglu(gate_up[0][i], gate_up[1][i], limit));
            }
        }
        __syncthreads();
    }
}

bool moe_mma_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("DS_GGUF_MOE_MMA");
        return !value || std::strcmp(value, "0") != 0;
    }();
    return enabled;
}

template <DsGgufType Format>
__global__ void gguf_tensor_grouped_wo_a_kernel(
    const uint16_t* input, const __grid_constant__ DsGgufSlicePtrs slices,
    uint16_t* output, int m, int groups, int rank, int k) {
    __shared__ __align__(32) TensorGgufTile tile;
    const int group = blockIdx.y;
    const int first_token = blockIdx.z * kTensorRows;
    gguf_tensor_dot<Format, false>(tile, slices.slices[group], nullptr,
        blockIdx.x * kTensorRows, rank, k, min(kTensorRows, m - first_token),
        [&](int token) {
            return input + (static_cast<size_t>(first_token + token) * groups + group) * k;
        }, [&](int token, int row, float value) {
            output[(static_cast<size_t>(first_token + token) * groups + group) * rank + row] = f32_to_bf16(value);
        }, 0.0f);
}

template <DsGgufType Format, int GroupRows, bool Reordered, bool Down>
__device__ __forceinline__ void gguf_iq_group_dot(
    const uint16_t* input, const uint8_t* block, const int (&routes)[GroupRows],
    int count, int top_k, int k, int lane, float (&sums)[GroupRows]) {
    for (int first = 0; first < k; first += block_values<Format>, block += block_bytes<Format>) {
        const auto grid = decode_iq_grid<Format, true>(block, lane);
        if constexpr (Format == DS_GGUF_IQ1_S || Format == DS_GGUF_IQ1_M) {
            // Hoist the 64 KiB LUT load once per block outside the token loop (bit-identical).
            const uint4 quants = load_iq1_dot_values(grid);
#pragma unroll
            for (int i = 0; i < GroupRows; ++i) {
                if (i < count) {
                    const int input_row = Down ? routes[i] : routes[i] / top_k;
                    const auto* packed = reinterpret_cast<const uint4*>(
                        input + static_cast<size_t>(input_row) * k + first) + lane;
                    const uint4 values = __ldg(packed);
                    sums[i] = accumulate_iq1_values<Reordered>(quants, grid.scale, [&](int j) {
                        return unpack_iq_activation(values, j);
                    }, sums[i]);
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < GroupRows; ++i) {
                if (i < count) {
                    const int input_row = Down ? routes[i] : routes[i] / top_k;
                    const auto* packed = reinterpret_cast<const uint4*>(
                        input + static_cast<size_t>(input_row) * k + first) + lane;
                    const uint4 values = __ldg(packed);
                    sums[i] = accumulate_iq_grid<Format, Reordered>(grid, [&](int j) {
                        return unpack_iq_activation(values, j);
                    }, sums[i]);
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < GroupRows; ++i) {
        if (i < count) sums[i] = reduce_gguf_dot<Format>(sums[i]);
    }
}

template <DsGgufType Format, bool Down, bool Reordered = false, int GroupRows>
__device__ __forceinline__ void gguf_group_dot(
    const uint16_t* input, const uint8_t* weights, const int (&routes)[GroupRows],
    int count, int top_k, int row, int k, int lane, float (&sums)[GroupRows]) {
    if (count == 1 && !Reordered) {
        const int input_row = Down ? routes[0] : routes[0] / top_k;
        sums[0] = typed_expert_dot<Format>(
            input + static_cast<size_t>(input_row) * k, weights, row, k, lane);
        return;
    }
    const uint8_t* block = weight_row<Format>(weights, row, k);
    if constexpr (Format >= DS_GGUF_IQ1_S && Format <= DS_GGUF_IQ3_S) {
        if (reinterpret_cast<uintptr_t>(input) % alignof(uint4) == 0 &&
            reinterpret_cast<uintptr_t>(weights) % 2 == 0) {
            gguf_iq_group_dot<Format, GroupRows, Reordered, Down>(
                input, block, routes, count, top_k, k, lane, sums);
            return;
        }
    }
    const uint16_t* activations[GroupRows];
#pragma unroll
    for (int i = 0; i < GroupRows; ++i) {
        const int input_row = Down ? routes[i] : routes[i] / top_k;
        activations[i] = input + static_cast<size_t>(input_row) * k;
    }
    for (int first = 0; first < k; first += block_values<Format>, block += block_bytes<Format>) {
        accumulate_gguf_block<Format, GroupRows, false, false>(block, lane, count,
            [&](int token, int offset) { return bf16_to_f32(activations[token][first + offset]); },
            LaneActivationSum{}, sums);
    }
#pragma unroll
    for (int i = 0; i < GroupRows; ++i) {
        if (i < count) sums[i] = reduce_gguf_dot<Format>(sums[i]);
    }
}

constexpr int kMoeVerifyRows = 6;
constexpr int kDsparkDraftRows = 5;

template <DsGgufType Format, bool Reordered, int GroupRows>
__device__ __forceinline__ void gguf_iq_verify_gate_up_dot(
    const uint16_t* input, const uint8_t* gate_block, const uint8_t* up_block,
    const int (&routes)[GroupRows], int count, int top_k, int k, int lane,
    float (&gate)[GroupRows], float (&up)[GroupRows]) {
    // Pack up to 6 token indices (0..5) into one 32-bit register instead of six
    // 64-bit pointers (12 regs -> 1 reg), lifting sm_86 warp occupancy.
    unsigned packed_tokens = 0;
#pragma unroll
    for (int i = 0; i < kMoeVerifyRows; ++i) {
        if (i < count) {
            packed_tokens |= (static_cast<unsigned>(routes[i] / top_k) & 15u) << (4 * i);
        }
    }
    for (int first = 0; first < k; first += block_values<Format>,
             gate_block += block_bytes<Format>, up_block += block_bytes<Format>) {
        const auto gate_grid = decode_iq_grid<Format, true>(gate_block, lane);
        const auto up_grid = decode_iq_grid<Format, true>(up_block, lane);
        if constexpr (Format == DS_GGUF_IQ1_S || Format == DS_GGUF_IQ1_M) {
            // Hoist both LUT loads outside the 6-token loop (100% bit-identical).
            const uint4 gate_q = load_iq1_dot_values(gate_grid);
            const uint4 up_q = load_iq1_dot_values(up_grid);
#pragma unroll
            for (int i = 0; i < kMoeVerifyRows; ++i) {
                if (i < count) {
                    const int tok = static_cast<int>((packed_tokens >> (4 * i)) & 15u);
                    const auto values = __ldg(
                        reinterpret_cast<const uint4*>(input + static_cast<size_t>(tok) * k + first) + lane);
                    const auto read = [&](int j) { return unpack_iq_activation(values, j); };
                    gate[i] = accumulate_iq1_values<Reordered>(gate_q, gate_grid.scale, read, gate[i]);
                    up[i] = accumulate_iq1_values<Reordered>(up_q, up_grid.scale, read, up[i]);
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < kMoeVerifyRows; ++i) {
                if (i < count) {
                    const int tok = static_cast<int>((packed_tokens >> (4 * i)) & 15u);
                    const auto values = __ldg(
                        reinterpret_cast<const uint4*>(input + static_cast<size_t>(tok) * k + first) + lane);
                    const auto read = [&](int j) { return unpack_iq_activation(values, j); };
                    gate[i] = accumulate_iq_grid<Format, Reordered>(gate_grid, read, gate[i]);
                    up[i] = accumulate_iq_grid<Format, Reordered>(up_grid, read, up[i]);
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < kMoeVerifyRows; ++i) {
        if (i < count) {
            gate[i] = reduce_gguf_dot<Format>(gate[i]);
            up[i] = reduce_gguf_dot<Format>(up[i]);
        }
    }
}

template <int GroupRows>
__device__ __forceinline__ void gguf_mxfp4_gate_up_dot(
    const uint16_t* input, const uint8_t* gate_block, const uint8_t* up_block,
    const int (&routes)[GroupRows], int count, int top_k, int k, int lane,
    float (&gate)[GroupRows], float (&up)[GroupRows]) {
    constexpr auto format = DS_GGUF_MXFP4;
    const uint16_t* activation[GroupRows];
#pragma unroll
    for (int i = 0; i < GroupRows; ++i) {
        activation[i] = input + static_cast<size_t>(routes[i] / top_k) * k;
    }
    // Share the activation load. Each projection keeps its own FP32 FMA and
    // warp reduction order, including the subnormal MXFP4 scales.
    for (int first = lane; first < k; first += block_values<format>,
         gate_block += block_bytes<format>, up_block += block_bytes<format>) {
        const float gate_weight = decode_mxfp4(gate_block, lane);
        const float up_weight = decode_mxfp4(up_block, lane);
#pragma unroll
        for (int i = 0; i < GroupRows; ++i) {
            if (i < count) {
                const float value = bf16_to_f32(activation[i][first]);
                gate[i] = gguf_fma<format>(value, gate_weight, gate[i]);
                up[i] = gguf_fma<format>(value, up_weight, up[i]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < GroupRows; ++i) {
        if (i < count) {
            gate[i] = reduce_gguf_dot<format>(gate[i]);
            up[i] = reduce_gguf_dot<format>(up[i]);
        }
    }
}

template <bool Down, int GroupRows>
__global__ void gguf_mxfp4_dspark_expert_kernel(
    const uint16_t* __restrict__ input,
    const DsGgufExpertPtrs* __restrict__ experts,
    int32_t* __restrict__ plan,
    void* __restrict__ output,
    int routes, int top_k, int n, int k, float limit) {
    constexpr int kTileK = 256;
    constexpr int kTileBytes = 8 * block_bytes<DS_GGUF_MXFP4>; // 136 bytes = 17 uint64_t
    constexpr int kW1Words = Down ? 1 : 17;

    alignas(16) __shared__ uint16_t act_smem[2][GroupRows][kTileK];
    alignas(8) __shared__ uint64_t w0_smem[2][kWarpsPerBlock][17];
    alignas(8) __shared__ uint64_t w1_smem[2][kWarpsPerBlock][kW1Words];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * kWarpsPerBlock + warp;
    const int blk = lane >> 2;
    const int qtr = lane & 3;
    const int num_tiles = k / kTileK;
    const auto* descriptors = expert_groups(plan, routes);

    for (int job = blockIdx.y; job < plan[0]; job += gridDim.y) {
        const auto group = descriptors[job];
        const int count = group.count;
        int route[GroupRows] = {};
        const uint16_t* act_ptrs[GroupRows] = {};
#pragma unroll
        for (int i = 0; i < GroupRows; ++i) {
            if (i < count) {
                route[i] = plan[1 + group.start + i];
                const int input_row = Down ? route[i] : (route[i] / top_k);
                act_ptrs[i] = input + static_cast<size_t>(input_row) * k;
            }
        }

        const auto& expert = experts[group.expert];
        const uint8_t* w0_row = row < n
            ? weight_row<DS_GGUF_MXFP4>(Down ? expert.w2 : expert.w1, row, k)
            : nullptr;
        const uint8_t* w1_row = (!Down && row < n)
            ? weight_row<DS_GGUF_MXFP4>(expert.w3, row, k)
            : nullptr;
        const bool w_aligned = row < n
            && (reinterpret_cast<uintptr_t>(w0_row) & 7u) == 0u
            && (Down || (reinterpret_cast<uintptr_t>(w1_row) & 7u) == 0u);

        const auto stage_tile = [&](int buf, int tile_idx) {
            const int tile_k = tile_idx * kTileK;
            const size_t tile_bytes = static_cast<size_t>(tile_idx) * kTileBytes;
            const int total_vec = count * (kTileK / 8);
            for (int idx = threadIdx.x; idx < total_vec; idx += kThreads) {
                const int r = idx >> 5;
                const int c = idx & 31;
                reinterpret_cast<uint4*>(act_smem[buf][r])[c] =
                    __ldg(reinterpret_cast<const uint4*>(act_ptrs[r] + tile_k) + c);
            }
            if (row < n) {
                if (w_aligned) {
                    if (lane < 17) {
                        w0_smem[buf][warp][lane] =
                            __ldg(reinterpret_cast<const uint64_t*>(w0_row + tile_bytes) + lane);
                        if constexpr (!Down) {
                            w1_smem[buf][warp][lane] =
                                __ldg(reinterpret_cast<const uint64_t*>(w1_row + tile_bytes) + lane);
                        }
                    }
                } else {
                    auto* dst0 = reinterpret_cast<uint8_t*>(w0_smem[buf][warp]);
                    for (int off = lane; off < kTileBytes; off += 32) {
                        dst0[off] = w0_row[tile_bytes + off];
                    }
                    if constexpr (!Down) {
                        auto* dst1 = reinterpret_cast<uint8_t*>(w1_smem[buf][warp]);
                        for (int off = lane; off < kTileBytes; off += 32) {
                            dst1[off] = w1_row[tile_bytes + off];
                        }
                    }
                }
            }
        };

        float dots[GroupRows] = {};
        float up[Down ? 1 : GroupRows] = {};

        stage_tile(0, 0);
        __syncthreads();

        for (int t = 0; t < num_tiles; ++t) {
            const int cur = t & 1;
            const int nxt = cur ^ 1;
            if (t + 1 < num_tiles) {
                stage_tile(nxt, t + 1);
            }
            if (row < n) {
                const uint8_t* gb = reinterpret_cast<const uint8_t*>(w0_smem[cur][warp]) + blk * 17;
                const float scale_g = mxfp4_scale(gb[0]);
                const unsigned g0 = gb[1 + 4 * qtr + 0];
                const unsigned g1 = gb[1 + 4 * qtr + 1];
                const unsigned g2 = gb[1 + 4 * qtr + 2];
                const unsigned g3 = gb[1 + 4 * qtr + 3];
                const float gl0 = decode_mxfp4_quant(g0 & 15u);
                const float gl1 = decode_mxfp4_quant(g1 & 15u);
                const float gl2 = decode_mxfp4_quant(g2 & 15u);
                const float gl3 = decode_mxfp4_quant(g3 & 15u);
                const float gh0 = decode_mxfp4_quant(g0 >> 4);
                const float gh1 = decode_mxfp4_quant(g1 >> 4);
                const float gh2 = decode_mxfp4_quant(g2 >> 4);
                const float gh3 = decode_mxfp4_quant(g3 >> 4);

                float scale_u = 0.0f;
                float ul0 = 0.0f, ul1 = 0.0f, ul2 = 0.0f, ul3 = 0.0f;
                float uh0 = 0.0f, uh1 = 0.0f, uh2 = 0.0f, uh3 = 0.0f;
                if constexpr (!Down) {
                    const uint8_t* ub = reinterpret_cast<const uint8_t*>(w1_smem[cur][warp]) + blk * 17;
                    scale_u = mxfp4_scale(ub[0]);
                    const unsigned u0 = ub[1 + 4 * qtr + 0];
                    const unsigned u1 = ub[1 + 4 * qtr + 1];
                    const unsigned u2 = ub[1 + 4 * qtr + 2];
                    const unsigned u3 = ub[1 + 4 * qtr + 3];
                    ul0 = decode_mxfp4_quant(u0 & 15u);
                    ul1 = decode_mxfp4_quant(u1 & 15u);
                    ul2 = decode_mxfp4_quant(u2 & 15u);
                    ul3 = decode_mxfp4_quant(u3 & 15u);
                    uh0 = decode_mxfp4_quant(u0 >> 4);
                    uh1 = decode_mxfp4_quant(u1 >> 4);
                    uh2 = decode_mxfp4_quant(u2 >> 4);
                    uh3 = decode_mxfp4_quant(u3 >> 4);
                }

#pragma unroll
                for (int i = 0; i < GroupRows; ++i) {
                    if (i < count) {
                        const uint2 xl = *reinterpret_cast<const uint2*>(
                            &act_smem[cur][i][blk * 32 + 4 * qtr]);
                        const uint2 xh = *reinterpret_cast<const uint2*>(
                            &act_smem[cur][i][blk * 32 + 16 + 4 * qtr]);
                        const float x0 = __uint_as_float(xl.x << 16);
                        const float x1 = __uint_as_float(xl.x & 0xffff0000u);
                        const float x2 = __uint_as_float(xl.y << 16);
                        const float x3 = __uint_as_float(xl.y & 0xffff0000u);
                        const float x4 = __uint_as_float(xh.x << 16);
                        const float x5 = __uint_as_float(xh.x & 0xffff0000u);
                        const float x6 = __uint_as_float(xh.y << 16);
                        const float x7 = __uint_as_float(xh.y & 0xffff0000u);

                        float dg = __fmaf_rn(x0, gl0,
                            __fmaf_rn(x1, gl1, __fmaf_rn(x2, gl2, __fmul_rn(x3, gl3))));
                        dg = __fmaf_rn(x4, gh0,
                            __fmaf_rn(x5, gh1, __fmaf_rn(x6, gh2, __fmaf_rn(x7, gh3, dg))));
                        dots[i] = gguf_fma<DS_GGUF_MXFP4>(dg, scale_g, dots[i]);

                        if constexpr (!Down) {
                            float du = __fmaf_rn(x0, ul0,
                                __fmaf_rn(x1, ul1, __fmaf_rn(x2, ul2, __fmul_rn(x3, ul3))));
                            du = __fmaf_rn(x4, uh0,
                                __fmaf_rn(x5, uh1, __fmaf_rn(x6, uh2, __fmaf_rn(x7, uh3, du))));
                            up[i] = gguf_fma<DS_GGUF_MXFP4>(du, scale_u, up[i]);
                        }
                    }
                }
            }
            __syncthreads();
        }

        if (row < n) {
#pragma unroll
            for (int i = 0; i < GroupRows; ++i) {
                if (i < count) {
                    const float d_sum = reduce_gguf_dot<DS_GGUF_MXFP4>(dots[i]);
                    if constexpr (Down) {
                        if (lane == 0) {
                            static_cast<float*>(output)[static_cast<size_t>(route[i]) * n + row] = d_sum;
                        }
                    } else {
                        const float u_sum = reduce_gguf_dot<DS_GGUF_MXFP4>(up[i]);
                        if (lane == 0) {
                            static_cast<uint16_t*>(output)[static_cast<size_t>(route[i]) * n + row] =
                                f32_to_bf16(gguf_swiglu(d_sum, u_sum, limit));
                        }
                    }
                }
            }
        }
    }
}

template <DsGgufType Format, bool Down, bool Dfly2 = false, bool VerifyGateUp = false,
          int GroupRows = kBatch, bool Reordered = false, bool ColdOnly = false>
__global__ void gguf_grouped_expert_kernel(
    const uint16_t* input, const DsGgufExpertPtrs* experts, int32_t* plan, void* output,
    int routes, int top_k, int n, int k, float limit, bool tensor, bool skip_cold = false,
    const DsGgufExpertPtrs* source_experts = nullptr, const int32_t* num_cold = nullptr) {
    if constexpr (ColdOnly) {
        if (*num_cold == 0) return;
    }
    const int row = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    if (row >= n) return;
    const int lane = threadIdx.x & 31;
    const auto* descriptors = expert_groups(plan, routes);
    for (int job = blockIdx.y; job < plan[0]; job += gridDim.y) {
        const auto group = descriptors[job];
        if (tensor && group.count >= kTensorMinRoutes) continue;
        const auto& expert = experts[group.expert];
        if constexpr (ColdOnly) {
            if (source_experts[group.expert].is_vram) continue;
        } else {
            if (skip_cold && !expert.is_vram) continue;
        }
        int route[GroupRows] = {};
#pragma unroll
        for (int i = 0; i < GroupRows; ++i) {
            if (i < group.count) route[i] = plan[1 + group.start + i];
        }

        float dots[GroupRows] = {};
        if constexpr (Down) {
            gguf_group_dot<Format, Down, Reordered>(input, expert.w2, route, group.count, top_k, row, k, lane, dots);
            if (lane == 0) {
#pragma unroll
                for (int i = 0; i < GroupRows; ++i) {
                    if (i < group.count) static_cast<float*>(output)[static_cast<size_t>(route[i]) * n + row] = dots[i];
                }
            }
        } else {
            float up[GroupRows] = {};
            bool fused = false;
            if constexpr (Format == DS_GGUF_MXFP4 && VerifyGateUp) {
                gguf_mxfp4_gate_up_dot(
                    input, weight_row<Format>(expert.w1, row, k),
                    weight_row<Format>(expert.w3, row, k), route,
                    group.count, top_k, k, lane, dots, up);
                fused = true;
            } else if constexpr (iq_format<Format>) {
                const auto* token = input + static_cast<size_t>(route[0] / top_k) * k;
                const auto weight_addresses = reinterpret_cast<uintptr_t>(expert.w1) |
                                              reinterpret_cast<uintptr_t>(expert.w3);
                if constexpr (VerifyGateUp) {
                    if (group.count > 1 && group.count <= kMoeVerifyRows &&
                        expert.is_vram && weight_addresses % 2 == 0 &&
                        reinterpret_cast<uintptr_t>(token) % alignof(uint4) == 0) {
                        // Both projections use the same input fragments and keep
                        // their independent accumulation and reduction order.
                        gguf_iq_verify_gate_up_dot<Format, Reordered>(
                            input, weight_row<Format>(expert.w1, row, k),
                            weight_row<Format>(expert.w3, row, k), route,
                            group.count, top_k, k, lane, dots, up);
                        fused = true;
                    }
                }
                if (group.count == 1 && expert.is_vram && weight_addresses % 2 == 0 &&
                    reinterpret_cast<uintptr_t>(token) % alignof(uint4) == 0) {
                    iq_gate_up_dot<Format, Reordered>(token, expert.w1, expert.w3, row, k, lane, dots[0], up[0]);
                    if (lane == 0) {
                        static_cast<uint16_t*>(output)[static_cast<size_t>(route[0]) * n + row] =
                            f32_to_bf16(gguf_swiglu(dots[0], up[0], limit));
                    }
                    continue;
                }
            }
            if (!fused) {
                gguf_group_dot<Format, Down, Reordered>(input, expert.w1, route, group.count, top_k, row, k, lane, dots);
                gguf_group_dot<Format, Down, Reordered>(input, expert.w3, route, group.count, top_k, row, k, lane, up);
            }
            if (lane == 0) {
#pragma unroll
                for (int i = 0; i < GroupRows; ++i) {
                    if (i < group.count) {
                        const auto value = Dfly2 ? dfly2_swiglu(dots[i], up[i], limit) :
                            f32_to_bf16(gguf_swiglu(dots[i], up[i], limit));
                        static_cast<uint16_t*>(output)[static_cast<size_t>(route[i]) * n + row] =
                            value;
                    }
                }
            }
        }
    }
}

__device__ __forceinline__ float iq_bf16_dot8(const uint4& q, float sc, const IqX8& x, float acc) {
    float dot = 0.0f;
    dot = __fmaf_rn(x.v[0], iq_bf_lo(q.x), dot);
    dot = __fmaf_rn(x.v[1], iq_bf_hi(q.x), dot);
    dot = __fmaf_rn(x.v[2], iq_bf_lo(q.y), dot);
    dot = __fmaf_rn(x.v[3], iq_bf_hi(q.y), dot);
    dot = __fmaf_rn(x.v[4], iq_bf_lo(q.z), dot);
    dot = __fmaf_rn(x.v[5], iq_bf_hi(q.z), dot);
    dot = __fmaf_rn(x.v[6], iq_bf_lo(q.w), dot);
    dot = __fmaf_rn(x.v[7], iq_bf_hi(q.w), dot);
    return __fmaf_rn(sc, dot, acc);
}

template <DsGgufType Format>
__device__ __forceinline__ void iq_load_block_raw(
    const uint8_t* __restrict__ blk, int lane, unsigned& w0, unsigned& w1) {
    if constexpr (Format == DS_GGUF_IQ2_XXS) {
        w0 = iq_ld_u16_cs(blk + 2 * lane);
        w1 = (lane == 0) ? static_cast<unsigned>(iq_ld_u16_cs(blk + 64)) : 0u;
    } else if constexpr (Format == DS_GGUF_IQ2_S) {
        w0 = iq_ld_u16_cs(blk + 2 * lane);
        w1 = (lane < 9) ? static_cast<unsigned>(iq_ld_u16_cs(blk + 64 + 2 * lane)) : 0u;
    } else if constexpr (Format == DS_GGUF_IQ3_XXS) {
        w0 = iq_ld_u16_cs(blk + 2 + 2 * lane);
        w1 = (lane < 17) ? static_cast<unsigned>(iq_ld_u16_cs(blk + (lane == 0 ? 0 : 64 + 2 * lane))) : 0u;
    } else {
        static_assert(Format == DS_GGUF_IQ3_S);
        w0 = iq_ld_u16_cs(blk + 2 + 2 * lane);
        w1 = (lane < 23) ? static_cast<unsigned>(iq_ld_u16_cs(blk + (lane == 0 ? 0 : 64 + 2 * lane))) : 0u;
    }
}

template <DsGgufType Format>
__device__ __forceinline__ void iq_decode_block_bf16(
    unsigned w0, unsigned w1, int lane, uint4& q, float& sc) {
    const int chunk = lane >> 2;
    const int group = lane & 3;
    uint32_t s = 0;
    if constexpr (Format == DS_GGUF_IQ2_XXS) {
        const unsigned indices = __shfl_sync(0xffffffffu, w0, 1 + 4 * chunk + (group >> 1));
        const unsigned index = (indices >> (8 * (group & 1))) & 255u;
        const unsigned aux_lo = __shfl_sync(0xffffffffu, w0, 3 + 4 * chunk);
        const unsigned aux_hi = __shfl_sync(0xffffffffu, w0, (4 + 4 * chunk) & 31);
        const unsigned last_w = __shfl_sync(0xffffffffu, w1, 0);
        const unsigned aux = aux_lo | ((chunk == 7 ? last_w : aux_hi) << 16);
        const unsigned delta = __shfl_sync(0xffffffffu, w0, 0);
        sc = half_bits_to_float(delta) * (0.5f + (aux >> 28)) * 0.25f;
        q = __ldg(reinterpret_cast<const uint4*>(iq2xxs_bf16_lut.pairs[index]));
        s = __ldg(ksigns_iq2xs + ((aux >> (7 * group)) & 127u));
    } else if constexpr (Format == DS_GGUF_IQ2_S) {
        const unsigned d = __shfl_sync(0xffffffffu, w0, 0);
        const int b_sh = 8 * (lane & 1);
        const unsigned qs = (__shfl_sync(0xffffffffu, w0, 1 + (lane >> 1)) >> b_sh) & 255u;
        const unsigned s_lo = __shfl_sync(0xffffffffu, w0, (lane < 30) ? (17 + (lane >> 1)) : 0);
        const unsigned s_hi = __shfl_sync(0xffffffffu, w1, 0);
        s = (((lane < 30) ? s_lo : s_hi) >> b_sh) & 255u;
        const int ch_sh = 8 * (chunk & 1);
        const unsigned qh_b = (__shfl_sync(0xffffffffu, w1, 1 + (chunk >> 1)) >> ch_sh) & 255u;
        const unsigned sc_b = (__shfl_sync(0xffffffffu, w1, 5 + (chunk >> 1)) >> ch_sh) & 255u;
        const unsigned hi = (qh_b >> (2 * group)) & 3u;
        const unsigned sub = (sc_b >> (4 * (group >> 1))) & 15u;
        sc = half_bits_to_float(d) * (0.5f + sub) * 0.25f;
        q = __ldg(reinterpret_cast<const uint4*>(iq2s_bf16_lut.pairs[qs | (hi << 8)]));
    } else if constexpr (Format == DS_GGUF_IQ3_XXS) {
        const unsigned d = __shfl_sync(0xffffffffu, w1, 0);
        const unsigned aux_lo = __shfl_sync(0xffffffffu, w1, 1 + 2 * chunk);
        const unsigned aux_hi = __shfl_sync(0xffffffffu, w1, 2 + 2 * chunk);
        const unsigned aux = aux_lo | (aux_hi << 16);
        sc = half_bits_to_float(d) * (0.5f + (aux >> 28)) * 0.5f;
        s = __ldg(ksigns_iq2xs + ((aux >> (7 * group)) & 127u));
        const uint2 g0 = __ldg(reinterpret_cast<const uint2*>(iq3xxs_bf16_lut.pairs[w0 & 255u]));
        const uint2 g1 = __ldg(reinterpret_cast<const uint2*>(iq3xxs_bf16_lut.pairs[w0 >> 8]));
        q = make_uint4(g0.x, g0.y, g1.x, g1.y);
    } else {
        static_assert(Format == DS_GGUF_IQ3_S);
        const unsigned d = __shfl_sync(0xffffffffu, w1, 0);
        const unsigned qh_b = (__shfl_sync(0xffffffffu, w1, 1 + (chunk >> 1)) >> (8 * (chunk & 1))) & 255u;
        const unsigned high = qh_b >> (2 * group);
        s = (__shfl_sync(0xffffffffu, w1, 5 + (lane >> 1)) >> (8 * (lane & 1))) & 255u;
        const unsigned sc_b = (__shfl_sync(0xffffffffu, w1, 21 + (chunk >> 2)) >> (8 * ((chunk >> 1) & 1))) & 255u;
        const unsigned sub = (sc_b >> (4 * (chunk & 1))) & 15u;
        sc = half_bits_to_float(d) * (2 * sub + 1);
        const uint2 g0 = __ldg(reinterpret_cast<const uint2*>(iq3s_bf16_lut.pairs[(w0 & 255u) | ((high & 1u) << 8)]));
        const uint2 g1 = __ldg(reinterpret_cast<const uint2*>(iq3s_bf16_lut.pairs[(w0 >> 8) | ((high & 2u) << 7)]));
        q = make_uint4(g0.x, g0.y, g1.x, g1.y);
    }
    q.x ^= (s * 0x40008000u) & 0x80008000u;
    q.y ^= (s * 0x10002000u) & 0x80008000u;
    q.z ^= (s * 0x04000800u) & 0x80008000u;
    q.w ^= (s * 0x01000200u) & 0x80008000u;
}

// Fast 2-row software-pipelined, BF16-LUT-hoisted grouped MoE decode kernel for Maya-S
// (IQ2_XXS/IQ2_S gate+up, IQ3_XXS/IQ3_S down, hidden=5120, inter=2304, GroupRows=6).
template <DsGgufType Format, bool Down, bool ColdOnly>
__global__ void __launch_bounds__(kThreads, 4) gguf_grouped_iq_fast_kernel(
    const uint16_t* __restrict__ input, const DsGgufExpertPtrs* __restrict__ experts,
    int32_t* __restrict__ plan, void* __restrict__ output,
    int routes, int top_k, int n, int k, float limit, bool skip_cold,
    const DsGgufExpertPtrs* __restrict__ source_experts = nullptr,
    const int32_t* __restrict__ num_cold = nullptr) {
    static_assert((!Down && (Format == DS_GGUF_IQ2_XXS || Format == DS_GGUF_IQ2_S)) ||
                  (Down && (Format == DS_GGUF_IQ3_XXS || Format == DS_GGUF_IQ3_S)));
    if constexpr (ColdOnly) {
        if (*num_cold == 0) return;
    }
    const int row0 = (blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5)) * 2;
    if (row0 >= n) return;
    const int lane = threadIdx.x & 31;
    const auto* descriptors = expert_groups(plan, routes);
    constexpr int kBlocks = Down ? 9 : 20;
    constexpr size_t kBlkBytes = block_bytes<Format>;
    constexpr size_t kRowBytes = static_cast<size_t>(kBlocks) * kBlkBytes;

    for (int job = blockIdx.y; job < plan[0]; job += gridDim.y) {
        const auto group = descriptors[job];
        const auto& expert = experts[group.expert];
        if constexpr (ColdOnly) {
            if (source_experts[group.expert].is_vram) continue;
        } else {
            if (skip_cold && !expert.is_vram) continue;
        }
        const int cnt = group.count;
        uint64_t packed_routes = 0;
#pragma unroll
        for (int i = 0; i < kMoeVerifyRows; ++i) {
            if (i < cnt) {
                packed_routes |= (static_cast<uint64_t>(plan[1 + group.start + i]) & 255ull) << (8 * i);
            }
        }

        if constexpr (Down) {
            const uint8_t* blk0 = expert.w2 + static_cast<size_t>(row0) * kRowBytes;
            const uint8_t* blk1 = blk0 + kRowBytes;
            float d0[kMoeVerifyRows] = {};
            float d1[kMoeVerifyRows] = {};
            unsigned w0, m0, w1, m1;
            iq_load_block_raw<Format>(blk0, lane, w0, m0);
            iq_load_block_raw<Format>(blk1, lane, w1, m1);
#pragma unroll 1
            for (int b = 0; b < kBlocks; ++b) {
                unsigned w0n = 0, m0n = 0, w1n = 0, m1n = 0;
                if (b + 1 < kBlocks) {
                    const size_t bo = static_cast<size_t>(b + 1) * kBlkBytes;
                    iq_load_block_raw<Format>(blk0 + bo, lane, w0n, m0n);
                    iq_load_block_raw<Format>(blk1 + bo, lane, w1n, m1n);
                }
                uint4 q0, q1;
                float sc0, sc1;
                iq_decode_block_bf16<Format>(w0, m0, lane, q0, sc0);
                iq_decode_block_bf16<Format>(w1, m1, lane, q1, sc1);
#pragma unroll
                for (int i = 0; i < kMoeVerifyRows; ++i) {
                    if (i < cnt) {
                        const size_t r = static_cast<size_t>((packed_routes >> (8 * i)) & 255ull);
                        const IqX8 x = iq_unpack_x8(__ldg(
                            reinterpret_cast<const uint4*>(input + r * 2304 + b * 256) + lane));
                        d0[i] = iq_bf16_dot8(q0, sc0, x, d0[i]);
                        d1[i] = iq_bf16_dot8(q1, sc1, x, d1[i]);
                    }
                }
                w0 = w0n; m0 = m0n; w1 = w1n; m1 = m1n;
            }
            auto* out_f32 = static_cast<float*>(output);
#pragma unroll
            for (int i = 0; i < kMoeVerifyRows; ++i) {
                if (i < cnt) {
                    const float v0 = reduce_gguf_dot<Format>(d0[i]);
                    const float v1 = reduce_gguf_dot<Format>(d1[i]);
                    if (lane == 0) {
                        const size_t r = static_cast<size_t>((packed_routes >> (8 * i)) & 255ull);
                        out_f32[r * 5120 + row0] = v0;
                        out_f32[r * 5120 + row0 + 1] = v1;
                    }
                }
            }
        } else {
            auto* out_bf16 = static_cast<uint16_t*>(output);
            if (cnt == 1) {
                const size_t r0 = static_cast<size_t>(packed_routes & 255ull);
                const uint16_t* token = input + (r0 / static_cast<size_t>(top_k)) * 5120;
                const uint8_t* gb0 = expert.w1 + static_cast<size_t>(row0) * kRowBytes;
                const uint8_t* ub0 = expert.w3 + static_cast<size_t>(row0) * kRowBytes;
                float fg0 = 0.0f, fu0 = 0.0f, fg1 = 0.0f, fu1 = 0.0f;
                unsigned g0, lg0, u0, lu0, g1, lg1, u1, lu1;
                iq_load_block_raw<Format>(gb0, lane, g0, lg0);
                iq_load_block_raw<Format>(ub0, lane, u0, lu0);
                iq_load_block_raw<Format>(gb0 + kRowBytes, lane, g1, lg1);
                iq_load_block_raw<Format>(ub0 + kRowBytes, lane, u1, lu1);
#pragma unroll 1
                for (int b = 0; b < kBlocks; ++b) {
                    unsigned g0n = 0, lg0n = 0, u0n = 0, lu0n = 0, g1n = 0, lg1n = 0, u1n = 0, lu1n = 0;
                    if (b + 1 < kBlocks) {
                        const size_t bo = static_cast<size_t>(b + 1) * kBlkBytes;
                        iq_load_block_raw<Format>(gb0 + bo, lane, g0n, lg0n);
                        iq_load_block_raw<Format>(ub0 + bo, lane, u0n, lu0n);
                        iq_load_block_raw<Format>(gb0 + kRowBytes + bo, lane, g1n, lg1n);
                        iq_load_block_raw<Format>(ub0 + kRowBytes + bo, lane, u1n, lu1n);
                    }
                    const IqX8 x = iq_unpack_x8(__ldg(reinterpret_cast<const uint4*>(token + b * 256) + lane));
                    uint4 q;
                    float sc;
                    iq_decode_block_bf16<Format>(g0, lg0, lane, q, sc);
                    fg0 = iq_bf16_dot8(q, sc, x, fg0);
                    iq_decode_block_bf16<Format>(u0, lu0, lane, q, sc);
                    fu0 = iq_bf16_dot8(q, sc, x, fu0);
                    iq_decode_block_bf16<Format>(g1, lg1, lane, q, sc);
                    fg1 = iq_bf16_dot8(q, sc, x, fg1);
                    iq_decode_block_bf16<Format>(u1, lu1, lane, q, sc);
                    fu1 = iq_bf16_dot8(q, sc, x, fu1);
                    g0 = g0n; lg0 = lg0n; u0 = u0n; lu0 = lu0n;
                    g1 = g1n; lg1 = lg1n; u1 = u1n; lu1 = lu1n;
                }
                fg0 = reduce_gguf_dot<Format>(fg0);
                fu0 = reduce_gguf_dot<Format>(fu0);
                fg1 = reduce_gguf_dot<Format>(fg1);
                fu1 = reduce_gguf_dot<Format>(fu1);
                if (lane == 0) {
                    out_bf16[r0 * 2304 + row0] = f32_to_bf16(gguf_swiglu(fg0, fu0, limit));
                    out_bf16[r0 * 2304 + row0 + 1] = f32_to_bf16(gguf_swiglu(fg1, fu1, limit));
                }
            } else {
                // Grouped count 2..=6: decode each weight block ONCE and reuse across all tokens
                // in the group, keeping w1 and w3 sequential for zero register spills.
                uint32_t packed_toks = 0;
#pragma unroll
                for (int i = 0; i < kMoeVerifyRows; ++i) {
                    if (i < cnt) {
                        const unsigned r = static_cast<unsigned>((packed_routes >> (8 * i)) & 255ull);
                        packed_toks |= ((r / static_cast<unsigned>(top_k)) & 15u) << (4 * i);
                    }
                }
#pragma unroll 1
                for (int r_off = 0; r_off < 2; ++r_off) {
                    const int row = row0 + r_off;
                    const uint8_t* gb = expert.w1 + static_cast<size_t>(row) * kRowBytes;
                    const uint8_t* ub = expert.w3 + static_cast<size_t>(row) * kRowBytes;
                    float gd[kMoeVerifyRows] = {};
                    float ud[kMoeVerifyRows] = {};
                    {
                        unsigned w0, m0;
                        iq_load_block_raw<Format>(gb, lane, w0, m0);
#pragma unroll 1
                        for (int b = 0; b < kBlocks; ++b) {
                            unsigned w0n = 0, m0n = 0;
                            if (b + 1 < kBlocks) {
                                iq_load_block_raw<Format>(gb + static_cast<size_t>(b + 1) * kBlkBytes, lane, w0n, m0n);
                            }
                            uint4 q;
                            float sc;
                            iq_decode_block_bf16<Format>(w0, m0, lane, q, sc);
#pragma unroll
                            for (int i = 0; i < kMoeVerifyRows; ++i) {
                                if (i < cnt) {
                                    const size_t tok = static_cast<size_t>((packed_toks >> (4 * i)) & 15u);
                                    const IqX8 x = iq_unpack_x8(__ldg(
                                        reinterpret_cast<const uint4*>(input + tok * 5120 + b * 256) + lane));
                                    gd[i] = iq_bf16_dot8(q, sc, x, gd[i]);
                                }
                            }
                            w0 = w0n; m0 = m0n;
                        }
                    }
                    {
                        unsigned w0, m0;
                        iq_load_block_raw<Format>(ub, lane, w0, m0);
#pragma unroll 1
                        for (int b = 0; b < kBlocks; ++b) {
                            unsigned w0n = 0, m0n = 0;
                            if (b + 1 < kBlocks) {
                                iq_load_block_raw<Format>(ub + static_cast<size_t>(b + 1) * kBlkBytes, lane, w0n, m0n);
                            }
                            uint4 q;
                            float sc;
                            iq_decode_block_bf16<Format>(w0, m0, lane, q, sc);
#pragma unroll
                            for (int i = 0; i < kMoeVerifyRows; ++i) {
                                if (i < cnt) {
                                    const size_t tok = static_cast<size_t>((packed_toks >> (4 * i)) & 15u);
                                    const IqX8 x = iq_unpack_x8(__ldg(
                                        reinterpret_cast<const uint4*>(input + tok * 5120 + b * 256) + lane));
                                    ud[i] = iq_bf16_dot8(q, sc, x, ud[i]);
                                }
                            }
                            w0 = w0n; m0 = m0n;
                        }
                    }
#pragma unroll
                    for (int i = 0; i < kMoeVerifyRows; ++i) {
                        if (i < cnt) {
                            const float gv = reduce_gguf_dot<Format>(gd[i]);
                            const float uv = reduce_gguf_dot<Format>(ud[i]);
                            if (lane == 0) {
                                const size_t r = static_cast<size_t>((packed_routes >> (8 * i)) & 255ull);
                                out_bf16[r * 2304 + row] = f32_to_bf16(gguf_swiglu(gv, uv, limit));
                            }
                        }
                    }
                }
            }
        }
    }
}

__global__ void dfly2_add_expert_routes(
    const int32_t* topk_ids, const float* topk_weights, const float* partials,
    uint16_t* shared, int hidden) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= hidden) return;
    constexpr int topk = 3;
    const int first = blockIdx.y * topk;
    int a = 0, b = 1, c = 2;
    // AngelSpec accumulates its BF16 contributions in expert-ID order.
    const auto order = [&](int& earlier, int& later) {
        if (topk_ids[first + later] < topk_ids[first + earlier]) {
            const int saved = earlier;
            earlier = later;
            later = saved;
        }
    };
    order(a, b);
    order(b, c);
    order(a, b);
    const auto weighted = [&](int slot) {
        const int route = first + slot;
        const float projected = round_to_bf16(partials[static_cast<size_t>(route) * hidden + row]);
        return round_to_bf16(projected * round_to_bf16(topk_weights[route]));
    };
    const float routed = round_to_bf16(round_to_bf16(weighted(a) + weighted(b)) + weighted(c));
    const size_t index = static_cast<size_t>(blockIdx.y) * hidden + row;
    shared[index] = f32_to_bf16(bf16_to_f32(shared[index]) + routed);
}

__global__ void gguf_reduce_expert_routes(
    const int32_t* topk_ids, const float* topk_weights, const float* partials,
    uint16_t* scratch, float* output, int top_k, int hidden, int inter, int n_experts,
    float routing_scale, bool zero_out) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t token = blockIdx.y;
    const size_t out_index = token * hidden + row;
    float sum = (row < hidden && !zero_out) ? output[out_index] : 0.0f;
    for (int slot = 0; slot < top_k; ++slot) {
        const size_t route = token * top_k + slot;
        if (topk_ids[route] >= 0 && topk_ids[route] < n_experts) {
            if (row < hidden) {
                sum = __fmaf_rn(topk_weights[route] * routing_scale, partials[route * hidden + row], sum);
            }
        } else if (row < inter) {
            scratch[route * inter + row] = 0;
        }
    }
    if (row < hidden) output[out_index] = sum;
}

__global__ void gguf_expert_save_partials(
    const float* dots, const int32_t* routes, float* partials, int hidden) {
    const size_t row = blockIdx.x;
    const auto* source = dots + row * hidden;
    auto* dest = partials + static_cast<size_t>(routes[row]) * hidden;
    for (int col = threadIdx.x; col < hidden; col += blockDim.x) dest[col] = source[col];
}

__global__ void gguf_expert_gather_bf16(
    const uint16_t* input, const int32_t* routes, uint16_t* staged,
    int count, int top_k, int width) {
    const size_t row = blockIdx.x;
    const auto* source = row < count ? input + static_cast<size_t>(routes[row] / top_k) * width : nullptr;
    auto* dest = staged + row * width;
    for (int col = threadIdx.x; col < width; col += blockDim.x) dest[col] = source ? source[col] : 0;
}

__global__ void gguf_expert_compact_swiglu(
    const float* gate_up, uint16_t* intermediate, int inter, float limit) {
    const size_t row = blockIdx.x;
    const auto* gate = gate_up + row * 2 * inter;
    auto* dest = intermediate + row * inter;
    for (int col = threadIdx.x; col < inter; col += blockDim.x) {
        dest[col] = f32_to_bf16(gguf_swiglu(gate[col], gate[inter + col], limit));
    }
}

struct ExpertBf16Scratch {
    uint32_t* busy_groups = nullptr;
    uint16_t* weights = nullptr;
    uint16_t* input = nullptr;
    float* dots = nullptr;
    int rows = 0;

    static ExpertBf16Scratch partition(uint16_t* scratch, size_t elems, int experts, int hidden, int inter) {
        const size_t header = (2 * static_cast<size_t>(experts) + 63) & ~size_t{63};
        const size_t reserved = header + 2 * static_cast<size_t>(hidden) * inter;
        const size_t per_row = max(hidden, inter) + 2 * static_cast<size_t>(max(2 * inter, hidden));
        const int rows = elems > reserved
            ? static_cast<int>(min((elems - reserved) / per_row, size_t{512})) & ~7 : 0;
        if (!rows) return {};
        auto* input = scratch + reserved;
        return {reinterpret_cast<uint32_t*>(scratch), scratch + header, input,
                reinterpret_cast<float*>(input + static_cast<size_t>(rows) * max(hidden, inter)), rows};
    }
};

int launch_bf16_busy_expert(
    const DsGgufExpertPtrs& expert, ExpertBf16Scratch scratch, const int32_t* routes,
    const uint16_t* input, float* partials, int count, int top_k, int hidden, int inter,
    float limit, cudaStream_t stream) {
    // Keep the two 22.5 MiB dequantization views together for one gate/up GEMM.
    // The down projection can reuse either view after the gate/up consumer.
    const auto stage = [&](int type, const uint8_t* packed, uint16_t* weights, int n, int k) {
        return ds_gguf_dequant_to_bf16(type, packed, weights, n, k, stream);
    };
    int status = stage(expert.dtype_w1, expert.w1, scratch.weights, inter, hidden);
    if (status != cudaSuccess) return status;
    auto* up = scratch.weights + static_cast<size_t>(inter) * hidden;
    status = stage(expert.dtype_w3, expert.w3, up, inter, hidden);
    if (status != cudaSuccess) return status;
    const int padded = (count + 7) & ~7;
    gguf_expert_gather_bf16<<<padded, kThreads, 0, stream>>>(
        input, routes, scratch.input, count, top_k, hidden);
    if ((status = cudaGetLastError()) != cudaSuccess) return status;
    status = ds_cublaslt_bf16_gemm_f32(
        scratch.input, scratch.weights, scratch.dots, padded, 2 * inter, hidden, stream);
    if (status != cudaSuccess) return status;
    gguf_expert_compact_swiglu<<<padded, kThreads, 0, stream>>>(
        scratch.dots, scratch.input, inter, limit);
    if ((status = cudaGetLastError()) != cudaSuccess) return status;
    status = stage(expert.dtype_w2, expert.w2, scratch.weights, hidden, inter);
    if (status != cudaSuccess) return status;
    status = ds_cublaslt_bf16_gemm_f32(
        scratch.input, scratch.weights, scratch.dots, padded, hidden, inter, stream);
    if (status != cudaSuccess) return status;
    gguf_expert_save_partials<<<count, kThreads, 0, stream>>>(scratch.dots, routes, partials, hidden);
    return cudaGetLastError();
}

size_t gguf_expert_matrix_bytes(int dtype, int rows, int cols) {
    size_t bytes = 0;
    dispatch_gguf(dtype, [&]<DsGgufType Format>() {
        if (cols % block_values<Format> == 0) {
            bytes = static_cast<size_t>(rows) * (cols / block_values<Format>) * block_bytes<Format>;
        }
        return 0;
    });
    return bytes;
}

struct ExpertPrefillTiming {
    std::array<cudaEvent_t, 5> boundaries{};

    ~ExpertPrefillTiming() {
        for (auto event : boundaries) {
            if (event) cudaEventDestroy(event);
        }
    }

    cudaError_t mark(size_t index, cudaStream_t stream) {
        auto status = cudaEventCreate(&boundaries[index]);
        if (status != cudaSuccess) return status;
        return cudaEventRecord(boundaries[index], stream);
    }

    cudaError_t report(int resident, int cold) const {
        std::array<float, 4> ms{};
        for (size_t i = 0; i < ms.size(); ++i) {
            const auto status = cudaEventElapsedTime(&ms[i], boundaries[i], boundaries[i + 1]);
            if (status != cudaSuccess) return status;
        }
        int gpu = -1;
        const auto status = cudaGetDevice(&gpu);
        if (status != cudaSuccess) return status;
        std::fprintf(stderr,
            "DS_PROFILE_PREFILL_MOE gpu=%d route_plan_ms=%.3f sparse_ms=%.3f resident_ms=%.3f "
            "cold_ms=%.3f resident_jobs=%d cold_jobs=%d\n",
            gpu, ms[0], ms[1], ms[2], ms[3], resident, cold);
        return cudaSuccess;
    }
};

cudaError_t copy_cold_expert(
    const DsGgufExpertPtrs& expert, DsGgufExpertPtrs& staged, uint8_t* bank,
    size_t stride, size_t gate_bytes, size_t down_bytes, cudaStream_t stream) {
    staged = expert;
    staged.is_vram = 1;
    staged.w1 = bank;
    staged.w3 = bank + stride;
    staged.w2 = bank + 2 * stride;
    for (const auto [dest, source, bytes] : {
             std::tuple{staged.w1, expert.w1, gate_bytes},
             std::tuple{staged.w3, expert.w3, gate_bytes},
             std::tuple{staged.w2, expert.w2, down_bytes}}) {
        const auto status = cudaMemcpyAsync(
            const_cast<uint8_t*>(dest), source, bytes, cudaMemcpyHostToDevice, stream);
        if (status != cudaSuccess) return status;
    }
    return cudaSuccess;
}

ColdExpertStage cold_expert_stage(
    uint16_t* scratch, size_t elems, int n_experts, size_t gate_bytes, size_t down_bytes) {
    const auto align = [](size_t bytes) { return (bytes + 127) & ~size_t{127}; };
    const size_t table_bytes = align(n_experts * sizeof(DsGgufExpertPtrs));
    const size_t header_bytes = table_bytes + align(n_experts * sizeof(int32_t));
    const size_t bytes = elems * sizeof(uint16_t);
    if (bytes <= header_bytes || !gate_bytes || !down_bytes ||
        reinterpret_cast<uintptr_t>(scratch) % alignof(uint4)) return {};
    const size_t gate_stride = align(gate_bytes);
    const size_t expert_stride = 2 * gate_stride + align(down_bytes);
    auto* raw = reinterpret_cast<uint8_t*>(scratch);
    return {
        reinterpret_cast<DsGgufExpertPtrs*>(raw),
        reinterpret_cast<int32_t*>(raw + table_bytes),
        raw + header_bytes,
        gate_bytes, down_bytes, gate_stride, expert_stride,
        static_cast<int>(min(static_cast<size_t>(n_experts), (bytes - header_bytes) / expert_stride)),
    };
}

// Device staging publishes a scratch table on the compute stream. Legacy DMA
// uses the route plan on the host to queue one packed expert per bank.
int launch_moe_mma_prefill(
    const uint16_t* input, const int32_t* topk_ids, const float* topk_weights,
    const DsGgufExpertPtrs* experts, const DsGgufExpertPtrs* host_experts,
    uint16_t* intermediate, float* output, int m, int top_k, int hidden, int inter,
    float limit, int n_experts, int dtype_w13, int dtype_w2,
    int32_t* plan, float* partials, uint16_t* staging, size_t staging_elems, int busy_min,
    uint32_t* host_busy_groups,
    cudaStream_t stream, const DsGgufPrefillTransfer* transfer, bool profile) {
    const int routes = m * top_k;
    const size_t gate_bytes = gguf_expert_matrix_bytes(dtype_w13, inter, hidden);
    const size_t down_bytes = gguf_expert_matrix_bytes(dtype_w2, hidden, inter);
    const size_t stride = (max(gate_bytes, down_bytes) + 15) & ~size_t{15};
    const bool overlap = transfer && transfer->stream && staging_elems >= 3 * stride;
    const auto wide_format = [](int type) {
        return type >= DS_GGUF_IQ1_S && type <= DS_GGUF_IQ3_S;
    };
    // Staged experts use the same packed-weight tiles and route partition as
    // mapped experts. Only the weight pointers change.
    const bool wide = m >= 1024 &&
        wide_format(dtype_w13) && wide_format(dtype_w2);
    const int group_rows = wide ? 32 : kMoeMmaRows;
    static const bool device_stage_enabled = [] {
        const char* value = std::getenv("DS_GGUF_EXPERT_GPU_STAGE");
        return value && std::strcmp(value, "1") == 0;
    }();
    const auto busy = !overlap && m >= kBf16PrefillMinRows && busy_min > 0
        ? ExpertBf16Scratch::partition(staging, staging_elems, n_experts, hidden, inter)
        : ExpertBf16Scratch{};
    const auto device_stage = !busy.rows && device_stage_enabled && !overlap && !profile && wide
        ? cold_expert_stage(staging, staging_elems, n_experts, gate_bytes, down_bytes)
        : ColdExpertStage{};
    const auto aux = overlap ? static_cast<cudaStream_t>(transfer->stream) : nullptr;
    ExpertPrefillTiming timing;
    const auto mark = [&](int boundary) {
        return profile ? timing.mark(boundary, stream) : cudaSuccess;
    };
    int status = mark(0);
    if (status != cudaSuccess) return status;
    if (busy.rows) {
        if (wide) {
            gguf_bucket_expert_routes<true, false, true><<<1, 512, 0, stream>>>(
                topk_ids, plan, routes, n_experts, group_rows, nullptr, {}, busy.busy_groups, busy_min, busy.rows);
        } else {
            gguf_bucket_expert_routes<false, false, true><<<1, 512, 0, stream>>>(
                topk_ids, plan, routes, n_experts, group_rows, nullptr, {}, busy.busy_groups, busy_min, busy.rows);
        }
    } else if (device_stage.capacity != 0) {
        gguf_bucket_expert_routes<true, true><<<1, 512, 0, stream>>>(
            topk_ids, plan, routes, n_experts, group_rows, experts, device_stage);
    } else if (wide) {
        gguf_bucket_expert_routes<true><<<1, 512, 0, stream>>>(
            topk_ids, plan, routes, n_experts, group_rows);
    } else {
        gguf_bucket_expert_routes<><<<1, 512, 0, stream>>>(
            topk_ids, plan, routes, n_experts, group_rows);
    }
    if ((status = cudaGetLastError()) != cudaSuccess) return status;

    if (busy.rows) {
        status = cudaMemcpyAsync(host_busy_groups, busy.busy_groups, n_experts * sizeof(uint32_t),
                                 cudaMemcpyDeviceToHost, stream);
        if (status != cudaSuccess) return status;
        if ((status = cudaStreamSynchronize(stream)) != cudaSuccess) return status;
    }
    int resident = 0;
    std::array<ExpertGroup, kMaxGroupedExperts> cold;
    int cold_count = 0;
    if (overlap || profile) {
        constexpr int max_groups = kMaxGroupedExperts + kMaxGroupedRoutes / kMoeMmaRows;
        std::array<ExpertGroup, max_groups> groups;
        int count = 0;
        status = cudaMemcpyAsync(&count, plan, sizeof(count), cudaMemcpyDeviceToHost, stream);
        if (status != cudaSuccess) return status;
        status = cudaMemcpyAsync(groups.data(), plan + 1 + routes,
            min(routes, n_experts + routes / kMoeMmaRows) * sizeof(ExpertGroup),
            cudaMemcpyDeviceToHost, stream);
        const auto synced = cudaStreamSynchronize(stream);
        if (status != cudaSuccess) return status;
        if (synced != cudaSuccess) return synced;
        for (int job = 0; job < count; ++job) {
            const auto group = groups[job];
            if (host_experts[group.expert].is_vram) {
                if (group.count >= kTensorMinRoutes) ++resident;
            } else {
                // In overlap DMA mode, include sparse cold groups (1..3 routes and
                // split tails) so every cold expert transfers once via async DMA
                // instead of falling back to slow zero-copy PCIe reads in launch_sparse.
                if (!overlap && group.count < kTensorMinRoutes) continue;
                if (cold_count > 0 && cold[cold_count - 1].expert == group.expert) {
                    // The bucket kernel makes every expert's split groups contiguous.
                    cold[cold_count - 1].count += group.count;
                } else {
                    cold[cold_count++] = group;
                }
            }
        }
    }
    if ((status = mark(1)) != cudaSuccess) return status;

    std::array<DsGgufExpertPtrs, 2> staged;
    const auto stage_cold = [&](int job) {
        const int bank = job % 2;
        auto* packed = reinterpret_cast<uint8_t*>(staging) + 3 * bank * stride;
        auto copied = copy_cold_expert(
            host_experts[cold[job].expert], staged[bank], packed, stride, gate_bytes, down_bytes, aux);
        if (copied != cudaSuccess) return copied;
        return cudaEventRecord(static_cast<cudaEvent_t>(transfer->ready[bank]), aux);
    };
    const auto drain_on_error = [&](int error) -> int {
        if (overlap) {
            const auto synced = cudaStreamSynchronize(aux);
            if (synced != cudaSuccess) return synced;
        }
        return error;
    };
    if (overlap) {
        for (int job = 0; job < min(cold_count, 2); ++job) {
            status = stage_cold(job);
            if (status != cudaSuccess) return drain_on_error(status);
        }
    }
    const unsigned groups_y = min(routes, 128);
    const auto launch_sparse = [&]<bool Down>(int type, int n, int k) {
        return dispatch_gguf(type, [&]<DsGgufType Format>() {
            const dim3 grid((static_cast<unsigned>(n) + kWarpsPerBlock - 1) / kWarpsPerBlock, groups_y);
            gguf_grouped_expert_kernel<Format, Down><<<grid, kThreads, 0, stream>>>(
                Down ? intermediate : input, experts, plan,
                Down ? static_cast<void*>(partials) : static_cast<void*>(intermediate),
                routes, top_k, n, k, limit, true, overlap);
            return cudaGetLastError();
        });
    };
    status = launch_sparse.template operator()<false>(dtype_w13, inter, hidden);
    if (status == cudaSuccess) status = launch_sparse.template operator()<true>(dtype_w2, hidden, inter);
    if (status != cudaSuccess) return drain_on_error(status);
    const DsGgufExpertPtrs* mma_experts = experts;
    if (device_stage.capacity != 0) {
        // The same stream owns the scratch from route bucketing through both
        // MMA consumers. Sparse routes keep their original accumulation path.
        gguf_stage_cold_experts<<<dim3(64, 3 * device_stage.capacity), kThreads, 0, stream>>>(
            experts, device_stage);
        if ((status = cudaGetLastError()) != cudaSuccess) return status;
        mma_experts = device_stage.table;
    }
    if ((status = mark(2)) != cudaSuccess) return drain_on_error(status);

    const auto launch = [&]<bool Down>(int type, int n, int k, DsGgufExpertPtrs expert, ExpertGroup group) {
        return dispatch_gguf(type, [&]<DsGgufType Format>() -> cudaError_t {
            if constexpr (Format == DS_GGUF_MXFP4) return cudaErrorNotSupported;
            else {
                constexpr unsigned channels = kMmaChannels * (Down ? kWarpsPerBlock : kWarpsPerBlock / 2);
                const unsigned jobs = group.count == 0 ? groups_y :
                    (group.count + group_rows - 1) / group_rows;
                const dim3 grid((static_cast<unsigned>(n) + channels - 1) / channels, jobs);
                const auto project = [&]<bool StagedWeights, int Tiles = kMoeMmaTiles>() {
                    gguf_moe_mma_kernel<Format, Down, StagedWeights, Tiles><<<grid, kThreads, 0, stream>>>(
                        Down ? intermediate : input, mma_experts, plan,
                        Down ? static_cast<void*>(partials) : static_cast<void*>(intermediate),
                        routes, top_k, n, k, limit, overlap && group.count == 0, expert, group);
                };
                if constexpr (mma_iq_tile_format<Format>) {
                    if (wide) {
                        project.template operator()<true, 4>();
                        return cudaGetLastError();
                    }
                }
                // The exact serial/pipeline parity gate qualifies the direct
                // kernels when the cold-expert transfer banks are in use.
                if (overlap) project.template operator()<false>();
                else project.template operator()<Format != DS_GGUF_Q8_0>();
                return cudaGetLastError();
            }
        });
    };
    const auto launch_gate_down = [&](DsGgufExpertPtrs expert, ExpertGroup group) {
        const int gate = launch.template operator()<false>(dtype_w13, inter, hidden, expert, group);
        if (gate != cudaSuccess) return gate;
        return launch.template operator()<true>(dtype_w2, hidden, inter, expert, group);
    };
    const int launched = launch_gate_down({}, {});
    if (launched != cudaSuccess) return drain_on_error(launched);
    if ((status = mark(3)) != cudaSuccess) return drain_on_error(status);

    if (busy.rows) {
        for (int expert = 0; expert < n_experts; ++expert) {
            const uint32_t group = host_busy_groups[expert];
            if (!group) continue;
            const auto* ordered_routes = plan + 1 + (group >> 16);
            status = launch_bf16_busy_expert(host_experts[expert], busy, ordered_routes,
                input, partials, group & 0xffffu, top_k, hidden, inter, limit, stream);
            if (status != cudaSuccess) return status;
        }
    }
    if (overlap) {
        for (int job = 0; job < cold_count; ++job) {
            const int bank = job % 2;
            status = cudaStreamWaitEvent(stream, static_cast<cudaEvent_t>(transfer->ready[bank]));
            if (status != cudaSuccess) return drain_on_error(status);
            const int computed = launch_gate_down(staged[bank], cold[job]);
            if (computed != cudaSuccess) return drain_on_error(computed);
            if (job + 2 < cold_count) {
                const auto consumed = static_cast<cudaEvent_t>(transfer->consumed[bank]);
                status = cudaEventRecord(consumed, stream);
                if (status == cudaSuccess) status = cudaStreamWaitEvent(aux, consumed);
                if (status == cudaSuccess) status = stage_cold(job + 2);
                if (status != cudaSuccess) return drain_on_error(status);
            }
        }
    }
    if ((status = mark(4)) != cudaSuccess) return drain_on_error(status);
    if (profile) {
        status = cudaStreamSynchronize(stream);
        if (status != cudaSuccess) return drain_on_error(status);
        status = timing.report(resident, cold_count);
        if (status != cudaSuccess) return status;
    }
    const dim3 grid((max(hidden, inter) + kThreads - 1) / kThreads, m);
    gguf_reduce_expert_routes<<<grid, kThreads, 0, stream>>>(
        topk_ids, topk_weights, partials, intermediate, output, top_k, hidden, inter, n_experts, 1.0f, true);
    return cudaGetLastError();
}

bool valid_moe(
    const uint16_t* input, const int32_t* topk_ids, const float* topk_weights,
    const DsGgufExpertPtrs* experts, const uint16_t* scratch, const float* output,
    int m, int top_k, int hidden, int inter, int n_experts) {
    return input && topk_ids && topk_weights && experts && scratch && output &&
        m > 0 && top_k > 0 && hidden > 0 && inter > 0 && n_experts > 0 &&
        hidden % 32 == 0 && inter % 32 == 0;
}

// Dynamic activation blocks have a signed byte vector, its scale, and the
// scaled sum used by GGUF formats with an additive weight offset.
struct Q8Activation {
    uint32_t qs[8];
    float d;
    float s;
};

__global__ void gguf_quantize_q8_1(const uint16_t* input, Q8Activation* output, int blocks) {
    const int index = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (index >= blocks) return;
    const float value = __uint_as_float(static_cast<unsigned>(input[32 * index + lane]) << 16);
    float peak = fabsf(value);
    for (int offset = 16; offset != 0; offset >>= 1) {
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, offset));
    }
    const float d = peak * (1.0f / 127.0f);
    const int q = peak > 0.0f ? __float2int_rn(value * (127.0f / peak)) : 0;
    const unsigned byte = static_cast<unsigned>(q) & 255;
    const unsigned b1 = __shfl_xor_sync(0xffffffffu, byte, 1);
    const unsigned b2 = __shfl_xor_sync(0xffffffffu, byte, 2);
    const unsigned b3 = __shfl_xor_sync(0xffffffffu, byte, 3);
    if (lane % 4 == 0) output[index].qs[lane / 4] = byte | b1 << 8 | b2 << 16 | b3 << 24;
    const int sum = __reduce_add_sync(0xffffffffu, q);
    if (lane == 0) {
        output[index].d = d;
        output[index].s = d * sum;
    }
}

cudaError_t quantize_q8_1(const uint16_t* input, Q8Activation* output, int blocks, cudaStream_t stream) {
    gguf_quantize_q8_1<<<(blocks + kWarpsPerBlock - 1) / kWarpsPerBlock, kThreads, 0, stream>>>(
        input, output, blocks);
    return cudaGetLastError();
}

template <DsGgufType Format>
constexpr bool q8_weight_has_offset = Format == DS_GGUF_IQ1_S || mma_has_minimum<Format>;

struct Q8WeightScale {
    float d;
    float offset;
};

template <DsGgufType Format>
__device__ __forceinline__ Q8WeightScale q8_weight_scale(const uint8_t* block, int col) {
    if constexpr (Format == DS_GGUF_Q8_0) {
        return {load_f16(block), 0.0f};
    } else if constexpr (Format == DS_GGUF_Q6_K) {
        return {load_f16(block + 208) * static_cast<int8_t>(block[192 + col / 16]), 0.0f};
    } else if constexpr (mma_has_minimum<Format>) {
        const auto scales = k_quant_scales(block, col / 32);
        return {scales.delta, -scales.minimum};
    } else {
        const auto grid = decode_iq_grid<Format, false>(block, col / 8);
        if constexpr (Format == DS_GGUF_IQ1_S) {
            return {grid.scale, (grid.signs ? -0.125f : 0.125f) * grid.scale};
        } else if constexpr (Format == DS_GGUF_IQ1_M) {
            // The offset can differ between the two grids sharing a scale.
            // Keep it exactly in the integer operand as 8 * grid + sign.
            return {grid.scale * 0.125f, 0.0f};
        } else {
            return {grid.scale, 0.0f};
        }
    }
}

template <DsGgufType Format>
__device__ __forceinline__ uint32_t q8_iq_word(const IqGrid& grid, int half) {
    if constexpr (Format == DS_GGUF_IQ1_S || Format == DS_GGUF_IQ1_M) {
        const unsigned codes = __ldg(iq1_ternary_lut.codes + grid.codes) >> (8 * half);
        const unsigned q = (codes & 3) | ((codes & 12) << 6)
            | ((codes & 48) << 12) | ((codes & 192) << 18);
        if constexpr (Format == DS_GGUF_IQ1_M) {
            return __vsub4(q << 3, grid.signs ? 0x09090909u : 0x07070707u);
        }
        return __vsub4(q, 0x01010101u);
    } else {
        const unsigned q = half ? grid.codes >> 32 : grid.codes;
        const unsigned signs = grid.signs >> (4 * half);
        const unsigned expanded = (signs & 1) * 0xffu | ((signs >> 1) & 1) * 0xff00u
            | ((signs >> 2) & 1) * 0xff0000u | ((signs >> 3) & 1) * 0xff000000u;
        return __vsub4(q ^ expanded, expanded);
    }
}

template <DsGgufType Format>
__device__ __forceinline__ uint32_t q8_weight_word(const uint8_t* block, int col) {
    if constexpr (Format == DS_GGUF_Q8_0) {
        return load_le32(block + 2 + col);
    } else if constexpr (Format == DS_GGUF_Q6_K) {
        const int stripe = (col / 32) % 4;
        const int half = col / 128;
        const int lane = col % 32;
        const unsigned low = load_le32(block + 64 * half + 32 * (stripe & 1) + lane);
        const unsigned high = load_le32(block + 128 + 32 * half + lane);
        const unsigned q = ((low >> (4 * (stripe >> 1))) & 0x0f0f0f0f)
            | (((high >> (2 * stripe)) & 0x03030303) << 4);
        return __vsub4(q, 0x20202020);
    } else if constexpr (mma_has_minimum<Format>) {
        const int stripe = col / 32;
        constexpr int offset = Format == DS_GGUF_Q5_K ? 48 : 16;
        const unsigned low = load_le32(block + offset + 32 * (stripe / 2) + col % 32);
        unsigned q = (low >> (4 * (stripe & 1))) & 0x0f0f0f0f;
        if constexpr (Format == DS_GGUF_Q5_K) {
            const unsigned high = load_le32(block + 16 + col % 32);
            q |= ((high >> stripe) & 0x01010101) << 4;
        }
        return q;
    } else {
        const auto grid = decode_iq_grid<Format, false>(block, col / 8);
        return q8_iq_word<Format>(grid, (col & 4) / 4);
    }
}

template <DsGgufType Format>
__device__ __forceinline__ float gguf_q8_dp4a(
    const uint8_t* weights, const Q8Activation* input, int k, int lane) {
    constexpr int words_per_block = block_values<Format> / 4;
    constexpr int warp_words = 32;
    float result = 0.0f;
    if constexpr (iq_format<Format>) {
        // One lane owns an entire eight-value grid. Its two packed dots
        // share the checkpoint header, scale, and q8_1 activation block.
        const bool aligned = reinterpret_cast<uintptr_t>(weights) % alignof(uint16_t) == 0;
        for (int base = 0; base < k; base += block_values<Format>) {
            const auto* block = weights + base / block_values<Format> * block_bytes<Format>;
            const auto grid = aligned ? decode_iq_grid<Format, true>(block, lane)
                                      : decode_iq_grid<Format, false>(block, lane);
            const auto& x = input[base / 32 + lane / 4];
            const int word = 2 * (lane % 4);
            const int first = __dp4a(static_cast<int>(q8_iq_word<Format>(grid, 0)),
                                     static_cast<int>(x.qs[word]), 0);
            const int dot = __dp4a(static_cast<int>(q8_iq_word<Format>(grid, 1)),
                                   static_cast<int>(x.qs[word + 1]), first);
            constexpr float scale = Format == DS_GGUF_IQ1_M ? 0.125f : 1.0f;
            result = __fmaf_rn(scale * grid.scale * x.d, static_cast<float>(dot), result);
            if constexpr (Format == DS_GGUF_IQ1_S) {
                if (lane % 4 == 0) {
                    const auto offset = (grid.signs ? -0.125f : 0.125f) * grid.scale;
                    result = __fmaf_rn(offset, x.s, result);
                }
            }
        }
    } else {
        for (int word = lane; word < k / 4; word += warp_words) {
            const int col = (word % words_per_block) * 4;
            const auto* block = weights + (word / words_per_block) * block_bytes<Format>;
            const auto& x = input[word / 8];
            const auto scale = q8_weight_scale<Format>(block, col);
            const int dot = __dp4a(static_cast<int>(q8_weight_word<Format>(block, col)),
                                   static_cast<int>(x.qs[word & 7]), 0);
            result = __fmaf_rn(scale.d * x.d, static_cast<float>(dot), result);
            if constexpr (q8_weight_has_offset<Format>) {
                if (word % 8 == 0) result = __fmaf_rn(scale.offset, x.s, result);
            }
        }
    }
    for (int offset = 16; offset != 0; offset >>= 1) {
        result += __shfl_down_sync(0xffffffffu, result, offset);
    }
    return result;
}

__device__ __forceinline__ int4 gguf_q8_mma(MmaWeightFragment a, unsigned b0, unsigned b1) {
    int4 dot;
    const int zero = 0;
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=r"(dot.x), "=r"(dot.y), "=r"(dot.z), "=r"(dot.w)
        : "r"(a.a0), "r"(a.a1), "r"(a.a2), "r"(a.a3), "r"(b0), "r"(b1), "r"(zero));
    return dot;
}

constexpr int kQ8Tiles = 4;
constexpr int kQ8Rows = 8 * kQ8Tiles;

template <DsGgufType Format, typename Read, typename Finish>
__device__ __forceinline__ void gguf_q8_mma_dot(
    GgufMmaWeights<Format, true>& packed, const uint8_t* weights,
    int first_row, int n, int k, int count, Read read, Finish finish) {
    constexpr int span = mma_scale_span<Format>;
    const int lane = threadIdx.x & 31;
    const int row = lane / 4;
    const int col = 4 * (lane & 3);
    const int token = 2 * (lane & 3);
    float4 result[kQ8Tiles] = {};
    for (int base = 0; base < k; base += block_values<Format>) {
        stage_mma_weights(packed, weights, first_row, n, k, base, lane);
        const auto* p0 = packed.row(row);
        const auto* p1 = packed.row(row + 8);
#pragma unroll 1
        for (int part = 0; part < block_values<Format>; part += 32) {
            const auto a0 = q8_weight_word<Format>(p0, part + col);
            const auto a1 = q8_weight_word<Format>(p1, part + col);
            const auto a2 = q8_weight_word<Format>(p0, part + col + 16);
            const auto a3 = q8_weight_word<Format>(p1, part + col + 16);
            const auto s0 = q8_weight_scale<Format>(p0, part);
            const auto s1 = q8_weight_scale<Format>(p1, part);
#pragma unroll
            for (int tile = 0; tile < kQ8Tiles; ++tile) {
                if (8 * tile >= count) break;
                const int x_block = (base + part) / 32;
                const auto& x = read(min(8 * tile + row, count - 1))[x_block];
                const auto& x0 = read(min(8 * tile + token, count - 1))[x_block];
                const auto& x1 = read(min(8 * tile + token + 1, count - 1))[x_block];
                const auto b0 = x.qs[lane & 3];
                const auto b1 = x.qs[(lane & 3) + 4];
                int4 dot;
                if constexpr (span == 16) {
                    dot = gguf_q8_mma({a0, a1, 0, 0}, b0, b1);
                } else {
                    dot = gguf_q8_mma({a0, a1, a2, a3}, b0, b1);
                }
                auto& r = result[tile];
                const auto add = [&](int4 v, float d0, float d1) {
                    r.x = __fmaf_rn(d0 * x0.d, static_cast<float>(v.x), r.x);
                    r.y = __fmaf_rn(d0 * x1.d, static_cast<float>(v.y), r.y);
                    r.z = __fmaf_rn(d1 * x0.d, static_cast<float>(v.z), r.z);
                    r.w = __fmaf_rn(d1 * x1.d, static_cast<float>(v.w), r.w);
                };
                add(dot, s0.d, s1.d);
                if constexpr (span == 16) {
                    const auto hi = gguf_q8_mma({0, 0, a2, a3}, b0, b1);
                    add(hi, q8_weight_scale<Format>(p0, part + 16).d,
                            q8_weight_scale<Format>(p1, part + 16).d);
                }
                if constexpr (q8_weight_has_offset<Format>) {
                    r.x = __fmaf_rn(s0.offset, x0.s, r.x);
                    r.y = __fmaf_rn(s0.offset, x1.s, r.y);
                    r.z = __fmaf_rn(s1.offset, x0.s, r.z);
                    r.w = __fmaf_rn(s1.offset, x1.s, r.w);
                }
            }
        }
    }
#pragma unroll
    for (int tile = 0; tile < kQ8Tiles; ++tile) {
        finish(8 * tile + token, first_row + row, result[tile].x);
        finish(8 * tile + token + 1, first_row + row, result[tile].y);
        finish(8 * tile + token, first_row + row + 8, result[tile].z);
        finish(8 * tile + token + 1, first_row + row + 8, result[tile].w);
    }
}

template <typename Output>
__device__ __forceinline__ void q8_write(Output* output, size_t index, float value) {
    if constexpr (std::is_same_v<Output, float>) output[index] = value;
    else output[index] = f32_to_bf16(value);
}

template <DsGgufType Format, typename Output, bool Tensor>
__global__ void gguf_q8_matmul_kernel(
    const Q8Activation* input, const __grid_constant__ DsGgufSlicePtrs slices,
    Output* output, int m, int n, int k, int groups) {
    const int group = blockIdx.z;
    const int warp = threadIdx.x / 32;
    const int row = (blockIdx.x * kWarpsPerBlock + warp) * (Tensor ? 16 : 1);
    const int first = blockIdx.y * (Tensor ? kQ8Rows : 1);
    const int count = min(m - first, Tensor ? kQ8Rows : 1);
    const auto* weights = slices.slices[group];
    const auto read = [&](int token) {
        return input + (static_cast<size_t>(first + token) * groups + group) * (k / 32);
    };
    const auto finish = [&](int token, int channel, float value) {
        if (token < count && channel < n) {
            q8_write(output, (static_cast<size_t>(first + token) * groups + group) * n + channel, value);
        }
    };
    if (row >= n) return;
    if constexpr (Tensor) {
        __shared__ GgufMmaWeights<Format, true> packed[kWarpsPerBlock];
        gguf_q8_mma_dot(packed[warp], weights, row, n, k, count, read, finish);
    } else {
        const int lane = threadIdx.x & 31;
        const float dot = gguf_q8_dp4a<Format>(weight_row<Format>(weights, row, k), read(0), k, lane);
        if (lane == 0) finish(0, row, dot);
    }
}

template <typename Output>
int launch_q8_matmul(
    int type, const uint16_t* input, DsGgufSlicePtrs slices, Output* output,
    uint16_t* scratch, size_t scratch_elems, int m, int n, int k, int groups,
    bool tensor, cudaStream_t stream) {
    if (!input || !output || !scratch || m <= 0 || n <= 0 || k <= 0 || k % 32 ||
        groups <= 0 || groups > 8) return cudaErrorInvalidValue;
    const size_t blocks = static_cast<size_t>(m) * groups * (k / 32);
    if (blocks > INT_MAX || blocks > scratch_elems * sizeof(uint16_t) / sizeof(Q8Activation)) {
        return cudaErrorInvalidValue;
    }
    return dispatch_gguf(type, [&]<DsGgufType Format>() -> int {
        if constexpr (Format == DS_GGUF_MXFP4) {
            return cudaErrorNotSupported;
        } else {
            if (k % block_values<Format>) return cudaErrorInvalidValue;
            auto* q8 = reinterpret_cast<Q8Activation*>(scratch);
            const auto status = quantize_q8_1(input, q8, blocks, stream);
            if (status != cudaSuccess) return status;
            if (tensor) {
                constexpr int channels = kWarpsPerBlock * 16;
                const dim3 grid((n + channels - 1) / channels, (m + kQ8Rows - 1) / kQ8Rows, groups);
                gguf_q8_matmul_kernel<Format, Output, true><<<grid, kThreads, 0, stream>>>(
                    q8, slices, output, m, n, k, groups);
            } else {
                const dim3 grid((n + kWarpsPerBlock - 1) / kWarpsPerBlock, m, groups);
                gguf_q8_matmul_kernel<Format, Output, false><<<grid, kThreads, 0, stream>>>(
                    q8, slices, output, m, n, k, groups);
            }
            return cudaGetLastError();
        }
    });
}

template <DsGgufType Format, bool Down, bool Tensor>
__global__ void gguf_q8_expert_kernel(
    const Q8Activation* input, const DsGgufExpertPtrs* experts, int32_t* plan, void* output,
    int routes, int top_k, int n, int k, float limit, bool split) {
    constexpr int channels = Tensor ? 16 * (Down ? kWarpsPerBlock : kWarpsPerBlock / 2)
                                    : kWarpsPerBlock;
    const int first_channel = blockIdx.x * channels;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x / 32;
    const auto* descriptors = expert_groups(plan, routes);
    for (int job = blockIdx.y; job < plan[0]; job += gridDim.y) {
        const auto group = descriptors[job];
        if (split && ((group.count >= kTensorMinRoutes) != Tensor)) continue;
        const auto& expert = experts[group.expert];
        const auto route = [&](int token) { return plan[1 + group.start + token]; };
        const auto read = [&](int token) {
            const int row = Down ? route(token) : route(token) / top_k;
            return input + static_cast<size_t>(row) * (k / 32);
        };
        if constexpr (Tensor) {
            __shared__ GgufMmaWeights<Format, true> packed[kWarpsPerBlock];
            __shared__ float gate_up[Down ? 1 : 2][Down ? 1 : kQ8Rows * channels];
            const int projection = warp / (kWarpsPerBlock / 2);
            const int row = first_channel + 16 * (Down ? warp : warp % (kWarpsPerBlock / 2));
            if (row < n) {
                const auto* weights = Down ? expert.w2 : projection == 0 ? expert.w1 : expert.w3;
                gguf_q8_mma_dot(packed[warp], weights, row, n, k, group.count, read,
                    [&](int token, int channel, float value) {
                        if (token >= group.count || channel >= n) return;
                        if constexpr (Down) {
                            static_cast<float*>(output)[static_cast<size_t>(route(token)) * n + channel] = value;
                        } else {
                            gate_up[projection][token * channels + channel - first_channel] = value;
                        }
                    });
            }
            if constexpr (!Down) {
                __syncthreads();
                for (int i = threadIdx.x; i < group.count * channels; i += kThreads) {
                    const int channel = first_channel + i % channels;
                    if (channel >= n) continue;
                    const size_t dest = static_cast<size_t>(route(i / channels)) * n + channel;
                    static_cast<uint16_t*>(output)[dest] =
                        f32_to_bf16(gguf_swiglu(gate_up[0][i], gate_up[1][i], limit));
                }
                __syncthreads();
            }
        } else {
            const int row = first_channel + warp;
            if (row >= n) return;
            const auto* w = weight_row<Format>(Down ? expert.w2 : expert.w1, row, k);
            for (int token = 0; token < group.count; ++token) {
                const auto* x = read(token);
                const float dot = gguf_q8_dp4a<Format>(w, x, k, lane);
                const size_t dest = static_cast<size_t>(route(token)) * n + row;
                if constexpr (Down) {
                    if (lane == 0) static_cast<float*>(output)[dest] = dot;
                } else {
                    const auto* up = weight_row<Format>(expert.w3, row, k);
                    const float up_dot = gguf_q8_dp4a<Format>(up, x, k, lane);
                    if (lane == 0) static_cast<uint16_t*>(output)[dest] =
                        f32_to_bf16(gguf_swiglu(dot, up_dot, limit));
                }
            }
        }
    }
}

template <bool Down>
int launch_q8_experts(
    int type, const Q8Activation* input, const DsGgufExpertPtrs* experts, int32_t* plan,
    void* output, int routes, int top_k, int n, int k, float limit, bool tensor, int jobs,
    cudaStream_t stream) {
    return dispatch_gguf(type, [&]<DsGgufType Format>() -> int {
        if constexpr (Format == DS_GGUF_MXFP4) {
            return cudaErrorNotSupported;
        } else {
            const dim3 sparse((n + kWarpsPerBlock - 1) / kWarpsPerBlock, jobs);
            gguf_q8_expert_kernel<Format, Down, false><<<sparse, kThreads, 0, stream>>>(
                input, experts, plan, output, routes, top_k, n, k, limit, tensor);
            const auto status = cudaGetLastError();
            if (status != cudaSuccess || !tensor) return status;
            constexpr int channels = 16 * (Down ? kWarpsPerBlock : kWarpsPerBlock / 2);
            const dim3 grid((n + channels - 1) / channels, jobs);
            gguf_q8_expert_kernel<Format, Down, true><<<grid, kThreads, 0, stream>>>(
                input, experts, plan, output, routes, top_k, n, k, limit, true);
            return cudaGetLastError();
        }
    });
}

template <typename Slices>
int launch_grouped(
    int type, const uint16_t* input, Slices slices, uint16_t* output,
    int m, int groups, int k, int rank, ds_stream_t stream) {
    if (!input || !output || m <= 0 || groups <= 0 || k <= 0 || rank <= 0) return cudaErrorInvalidValue;
    if constexpr (std::is_same_v<Slices, DsGgufSlicePtrs>) {
        // One stage preserves the original eight-element FP32 subblock
        // sum and dot order, with fewer activation loads and barriers.
        constexpr int width = 4096;
        constexpr int warps = 8;
        const bool reordered_verify = (m == 5 || m == 6) && gguf_reordered_grouped_verify_enabled();
        const bool exact_warp_grouped = (m == 1 || m == 2 || m == 4 || m == 5 || m == 6) &&
            !gguf_exact_reference() && !staged_k_mma_shape(m, rank, k, input);
        if (type == DS_GGUF_Q5_K && k == width && groups <= 8 &&
            (reordered_verify || exact_warp_grouped) &&
            reinterpret_cast<uintptr_t>(input) % 16 == 0) {
            bool aligned = true;
            for (int group = 0; group < groups; ++group) {
                aligned &= reinterpret_cast<uintptr_t>(slices.slices[group]) % 16 == 0;
            }
            if (aligned) {
                const dim3 grid((static_cast<unsigned>(rank) + kWarpsPerBlock - 1) / kWarpsPerBlock, groups);
                const auto st = static_cast<cudaStream_t>(stream);
                if (reordered_verify) {
                    if (m == 5) {
                        gguf_reordered_k_gemv<DS_GGUF_Q5_K, 5, uint16_t, Slices, false><<<grid, kThreads, 0, st>>>(
                            input, slices, output, rank, k, groups);
                    } else {
                        gguf_reordered_k_gemv<DS_GGUF_Q5_K, 6, uint16_t, Slices, false><<<grid, kThreads, 0, st>>>(
                            input, slices, output, rank, k, groups);
                    }
                } else {
                    if (m == 1 || m == 2) {
                        const dim3 diag_grid((static_cast<unsigned>(rank) + 15u) / 16u, groups);
                        gguf_kquant_diag4_mma_kernel<DS_GGUF_Q5_K, 4, false, uint16_t, Slices>
                            <<<diag_grid, kThreads, 0, st>>>(input, slices, output, m, rank, k, groups);
                    } else if (m == 4) {
                        gguf_reordered_k_gemv<DS_GGUF_Q5_K, 4, uint16_t, Slices, true><<<grid, kThreads, 0, st>>>(
                            input, slices, output, rank, k, groups);
                    } else if (m == 5) {
                        gguf_reordered_k_gemv<DS_GGUF_Q5_K, 5, uint16_t, Slices, true><<<grid, kThreads, 0, st>>>(
                            input, slices, output, rank, k, groups);
                    } else {
                        gguf_reordered_k_gemv<DS_GGUF_Q5_K, 6, uint16_t, Slices, true><<<grid, kThreads, 0, st>>>(
                            input, slices, output, rank, k, groups);
                    }
                }
                return cudaGetLastError();
            }
        }
        if (type == DS_GGUF_Q8_0 && !gguf_exact_reference() && groups <= 8) {
            bool aligned2 = true;
            for (int group = 0; group < groups; ++group) {
                aligned2 &= (reinterpret_cast<uintptr_t>(slices.slices[group]) % 2 == 0);
            }
            const auto st = static_cast<cudaStream_t>(stream);
            if (aligned2 && m == 1 && k % 128 == 0 && reinterpret_cast<uintptr_t>(input) % alignof(uint2) == 0) {
                const dim3 grid((static_cast<unsigned>(rank) + kWarpsPerBlock - 1) / kWarpsPerBlock, groups);
                gguf_q8_0_m1_kernel<uint16_t, Slices><<<grid, kThreads, 0, st>>>(
                    input, slices, output, rank, k);
                return cudaGetLastError();
            }
            if (aligned2 && m >= 2 && m <= 8 && k % 256 == 0 && reinterpret_cast<uintptr_t>(input) % 4 == 0) {
                const dim3 grid((static_cast<unsigned>(rank) + 15u) / 16u, groups);
                gguf_q8_0_tc_gemv_kernel<uint16_t, Slices><<<grid, 8 * kWarpSize, 0, st>>>(
                    input, slices, output, m, rank, k, groups);
                return cudaGetLastError();
            }
        }
        if (type == DS_GGUF_Q5_K && m == 1 && k == width && groups <= 8) {
            constexpr size_t shared_bytes = width * sizeof(uint16_t) + (width / 32) * sizeof(float);
            const dim3 grid((static_cast<unsigned>(rank) + warps - 1) / warps, groups);
            gguf_tiled_gemv_kernel<DS_GGUF_Q5_K, 1, width, warps, true, uint16_t, Slices, true>
                <<<grid, warps * kWarpSize, shared_bytes, static_cast<cudaStream_t>(stream)>>>(
                    input, slices, output, m, rank, k, groups);
            return cudaGetLastError();
        }
    }
    return dispatch_gguf(type, [&]<DsGgufType Format>() -> int {
        if (k % block_values<Format>) return cudaErrorInvalidValue;
        if constexpr (std::is_same_v<Slices, DsGgufSlicePtrs> &&
                      (Format == DS_GGUF_Q4_K || Format == DS_GGUF_Q5_K)) {
            if (prefill_mma_enabled() && prefill_mma_shape<Format, true>(input, m, k)) {
                return launch_prefill_mma<Format>(input, slices, output, m, rank, k, groups, stream);
            }
        }
        if constexpr (std::is_same_v<Slices, DsGgufSlicePtrs> && Format == DS_GGUF_Q5_K) {
            if (m >= 16 && m <= kMaxGridY * kTensorRows && k % kTensorK == 0 &&
                reinterpret_cast<uintptr_t>(input) % 16 == 0) {
                const dim3 grid((static_cast<unsigned>(rank) + kTensorRows - 1) / kTensorRows,
                                groups, (m + kTensorRows - 1) / kTensorRows);
                gguf_tensor_grouped_wo_a_kernel<Format><<<grid, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
                    input, slices, output, m, groups, rank, k);
                return cudaGetLastError();
            }
        }
        if constexpr (mma_has_minimum<Format>) {
            if (staged_k_mma_shape(m, rank, k, input)) {
                return launch_staged_k_mma<Format>(
                    input, slices, output, m, rank, k, groups, static_cast<cudaStream_t>(stream));
            }
        }
        if constexpr (small_batch_mma_format<Format>) {
            if (m >= 2 && m <= 8 && k >= 512 && rank >= 128 &&
                reinterpret_cast<uintptr_t>(input) % sizeof(unsigned) == 0 && small_batch_mma_enabled<Format>(m)) {
                const dim3 grid((static_cast<unsigned>(rank) + 15) / 16, groups);
                gguf_small_batch_mma_kernel<Format><<<grid, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
                    input, slices, output, m, rank, k, groups);
                return cudaGetLastError();
            }
        }
        return launch_tiled_gemv<Format>(input, slices, output, m, rank, k, groups,
                                         static_cast<cudaStream_t>(stream));
    });
}

} // namespace

extern "C" {

int ds_gguf_q8_matmul(
    int type, const uint16_t* input, DsGgufSlicePtrs slices, uint16_t* output,
    uint16_t* scratch, size_t scratch_elems, int m, int n, int k, int groups,
    int tensor, ds_stream_t stream) {
    return launch_q8_matmul(type, input, slices, output, scratch, scratch_elems, m, n, k, groups,
                           tensor != 0, static_cast<cudaStream_t>(stream));
}

int ds_gguf_q8_matmul_f32(
    int type, const uint16_t* input, DsGgufSlicePtrs slices, float* output,
    uint16_t* scratch, size_t scratch_elems, int m, int n, int k, int groups,
    int tensor, ds_stream_t stream) {
    return launch_q8_matmul(type, input, slices, output, scratch, scratch_elems, m, n, k, groups,
                           tensor != 0, static_cast<cudaStream_t>(stream));
}

int ds_gguf_q8_moe(
    const uint16_t* input, const int32_t* ids, const float* weights,
    const DsGgufExpertPtrs* experts, uint16_t* intermediate, float* output,
    int m, int top_k, int hidden, int inter, float limit, int n_experts,
    int gate_type, int down_type, int32_t* plan, float* partials,
    uint16_t* scratch, size_t scratch_elems, int tensor, ds_stream_t stream) {
    if (!valid_moe(input, ids, weights, experts, intermediate, output, m, top_k, hidden, inter, n_experts) ||
        !plan || !partials || !scratch || !ds_gguf_moe_route_plan_elems(m, top_k, n_experts)) {
        return cudaErrorInvalidValue;
    }
    const auto valid_format = [](int type, int k) {
        return type < DS_GGUF_MXFP4 && dispatch_gguf(type, [&]<DsGgufType Format>() {
            return k % block_values<Format>;
        }) == 0;
    };
    if (!valid_format(gate_type, hidden) || !valid_format(down_type, inter)) return cudaErrorInvalidValue;
    const int routes = m * top_k;
    const int gate_blocks = m * (hidden / 32);
    const int down_blocks = routes * (inter / 32);
    if (static_cast<size_t>(max(gate_blocks, down_blocks)) > scratch_elems * sizeof(uint16_t) / sizeof(Q8Activation)) {
        return cudaErrorInvalidValue;
    }
    const int groups = min(routes, m > 8 ? 128 : 16);
    const auto st = static_cast<cudaStream_t>(stream);
    auto* q8 = reinterpret_cast<Q8Activation*>(scratch);
    gguf_bucket_expert_routes<><<<1, 512, 0, st>>>(ids, plan, routes, n_experts, tensor ? kQ8Rows : kBatch);
    int status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    status = quantize_q8_1(input, q8, gate_blocks, st);
    if (status != cudaSuccess) return status;
    status = launch_q8_experts<false>(gate_type, q8, experts, plan, intermediate,
        routes, top_k, inter, hidden, limit, tensor, groups, st);
    if (status != cudaSuccess) return status;
    status = quantize_q8_1(intermediate, q8, down_blocks, st);
    if (status != cudaSuccess) return status;
    status = launch_q8_experts<true>(down_type, q8, experts, plan, partials,
        routes, top_k, hidden, inter, 0.0f, tensor, groups, st);
    if (status != cudaSuccess) return status;
    const dim3 grid((max(hidden, inter) + kThreads - 1) / kThreads, m);
    gguf_reduce_expert_routes<<<grid, kThreads, 0, st>>>(ids, weights, partials, intermediate,
        output, top_k, hidden, inter, n_experts, 1.0f, true);
    return cudaGetLastError();
}

#define DS_DEFINE_GEMV(NAME, FORMAT) \
    int ds_gguf_##NAME##_gemv_bf16( \
        const uint16_t* input, const uint8_t* weights, uint16_t* output, \
        int m, int n, int k, ds_stream_t stream) { \
        return launch_gemv<DS_GGUF_##FORMAT>(input, weights, output, m, n, k, stream); \
    }

DS_DEFINE_GEMV(q8_0, Q8_0)
DS_DEFINE_GEMV(q6_k, Q6_K)
DS_DEFINE_GEMV(q5_k, Q5_K)
DS_DEFINE_GEMV(q4_k, Q4_K)
DS_DEFINE_GEMV(iq1_s, IQ1_S)
DS_DEFINE_GEMV(iq1_m, IQ1_M)
DS_DEFINE_GEMV(iq2_xxs, IQ2_XXS)
DS_DEFINE_GEMV(iq2_s, IQ2_S)
DS_DEFINE_GEMV(iq3_xxs, IQ3_XXS)
DS_DEFINE_GEMV(iq3_s, IQ3_S)
DS_DEFINE_GEMV(mxfp4, MXFP4)

#undef DS_DEFINE_GEMV

int ds_gguf_gemv_bf16(
    int type, const uint16_t* input, const uint8_t* weights, uint16_t* output,
    int m, int n, int k, ds_stream_t stream) {
    return dispatch_gguf(type, [&]<DsGgufType Format>() {
        return launch_gemv<Format>(input, weights, output, m, n, k, stream);
    });
}

int ds_gguf_gemv_f32(
    int type, const uint16_t* input, const uint8_t* weights, float* output,
    int m, int n, int k, ds_stream_t stream) {
    return dispatch_gguf(type, [&]<DsGgufType Format>() {
        if constexpr (Format != DS_GGUF_MXFP4) {
            if (input && weights && output && n > 0 && k > 0 && k % block_values<Format> == 0 &&
                prefill_mma_enabled() && prefill_mma_shape<Format>(input, m, k)) {
                return launch_prefill_mma<Format>(input, weights, output, m, n, k, 1, stream);
            }
        }
        return launch_gemv<Format>(input, weights, output, m, n, k, stream);
    });
}

int ds_gguf_dequant_to_f16(
    int type, const uint8_t* weights, uint16_t* output, int n, int k, ds_stream_t stream) {
    if (!weights || !output || n <= 0 || k <= 0) return cudaErrorInvalidValue;
    return dispatch_gguf(type, [&]<DsGgufType Format>() -> int {
        if (k % block_values<Format>) return cudaErrorInvalidValue;
        const size_t blocks = static_cast<size_t>(n) * (k / block_values<Format>);
        const size_t grid = min((blocks + kWarpsPerBlock - 1) / kWarpsPerBlock, size_t{65535});
        gguf_dequant_kernel<Format, true><<<grid, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
            weights, output, blocks);
        return cudaGetLastError();
    });
}

int ds_gguf_dequant_to_bf16(
    int type, const uint8_t* weights, uint16_t* output, int n, int k, ds_stream_t stream) {
    if (!weights || !output || n <= 0 || k <= 0) return cudaErrorInvalidValue;
    return dispatch_gguf(type, [&]<DsGgufType Format>() -> int {
        if (k % block_values<Format>) return cudaErrorInvalidValue;
        const size_t blocks = static_cast<size_t>(n) * (k / block_values<Format>);
        const size_t grid = min((blocks + kWarpsPerBlock - 1) / kWarpsPerBlock, size_t{65535});
        const auto st = static_cast<cudaStream_t>(stream);
        if (reinterpret_cast<uintptr_t>(output) % alignof(uint4) == 0) {
            auto* output4 = reinterpret_cast<uint4*>(output);
            if constexpr (Format >= DS_GGUF_IQ1_S && Format <= DS_GGUF_IQ3_S) {
                constexpr bool coalesced = Format <= DS_GGUF_IQ2_XXS;
                if (coalesced && reinterpret_cast<uintptr_t>(weights) % alignof(uint16_t) == 0) {
                    gguf_dequant_iq_bf16_kernel<Format, coalesced><<<grid, kThreads, 0, st>>>(
                        weights, output4, blocks);
                } else {
                    gguf_dequant_iq_bf16_kernel<Format, false><<<grid, kThreads, 0, st>>>(
                        weights, output4, blocks);
                }
                return cudaGetLastError();
            } else if constexpr (Format == DS_GGUF_Q4_K || Format == DS_GGUF_Q5_K) {
                if (reinterpret_cast<uintptr_t>(weights) % alignof(uint4) == 0) {
                    gguf_dequant_k_bf16_kernel<Format><<<grid, kThreads, 0, st>>>(weights, output4, blocks);
                    return cudaGetLastError();
                }
            }
        }
        gguf_dequant_kernel<Format><<<grid, kThreads, 0, st>>>(weights, output, blocks);
        return cudaGetLastError();
    });
}

int ds_gguf_gemm_bf16_prefill(
    int type, const uint16_t* input, const uint8_t* weights, uint16_t* output,
    uint16_t* dequant_scratch, size_t scratch_elems, int m, int n, int k, ds_stream_t stream) {
    if (!input || !weights || !output || !dequant_scratch ||
        m <= 0 || n <= 0 || k <= 0 || scratch_elems < static_cast<size_t>(k) + 1) {
        return cudaErrorInvalidValue;
    }
    return dispatch_gguf(type, [&]<DsGgufType Format>() {
        return launch_prefill<Format>(input, weights, output, dequant_scratch, scratch_elems, m, n, k, stream);
    });
}

int ds_gguf_bf16_weight_prefill(
    int type, const uint16_t* input, const uint8_t* weights, uint16_t* output,
    uint16_t* scratch, size_t scratch_elems, int m, int n, int k, int groups, ds_stream_t stream) {
    if (!input || !weights || !output || !scratch || n <= 0 || k <= 0 ||
        groups <= 0 || groups > 8 || n > INT_MAX / groups) return cudaErrorInvalidValue;
    const auto addresses = reinterpret_cast<uintptr_t>(input) |
        reinterpret_cast<uintptr_t>(output) | reinterpret_cast<uintptr_t>(scratch);
    if (m < kBf16PrefillMinRows || type == DS_GGUF_MXFP4 || gguf_exact_reference() ||
        n % 8 || addresses % 16) return cudaErrorNotSupported;
    if (groups == 1) {
        const int tile = static_cast<int>(min(static_cast<size_t>(n), scratch_elems / k)) & ~7;
        if (!tile) return cudaErrorNotSupported;
        return dispatch_gguf(type, [&]<DsGgufType Format>() {
            if (k % block_values<Format>) return static_cast<int>(cudaErrorInvalidValue);
            return launch_bf16_prefill_tiles<Format>(input, weights, output, scratch, m, n, k, tile, stream);
        });
    }
    if (static_cast<size_t>(n) * k * groups > scratch_elems) return cudaErrorNotSupported;
    const int status = ds_gguf_dequant_to_bf16(type, weights, scratch, n * groups, k, stream);
    if (status != cudaSuccess) return status;
    return ds_cublaslt_bf16_gemm_grouped(input, scratch, output, m, n, k, groups, stream);
}

int ds_gguf_embed_expand_hc_bf16_checked(
    int type, const uint32_t* token_ids, const uint8_t* embed, uint16_t* output,
    int n_tokens, int dim, int hc_mult, uint64_t vocab_size, ds_stream_t stream) {
    if (n_tokens == 0) return cudaSuccess;
    if ((type != DS_GGUF_Q4_K && type != DS_GGUF_Q8_0) ||
        !token_ids || !embed || !output || n_tokens < 0 || dim <= 0 || hc_mult <= 0) {
        return cudaErrorInvalidValue;
    }
    return dispatch_gguf(type, [&]<DsGgufType Format>() -> int {
        if constexpr (Format == DS_GGUF_Q4_K || Format == DS_GGUF_Q8_0) {
            if (dim % block_values<Format>) return cudaErrorInvalidValue;
            gguf_embed_kernel<Format><<<n_tokens, 256, 0, static_cast<cudaStream_t>(stream)>>>(
                token_ids, embed, output, dim, hc_mult, vocab_size);
            return cudaGetLastError();
        }
        return cudaErrorInvalidValue;
    });
}

int ds_gguf_embed_expand_hc_bf16(
    int type, const uint32_t* token_ids, const uint8_t* embed, uint16_t* output,
    int n_tokens, int dim, int hc_mult, ds_stream_t stream) {
    return ds_gguf_embed_expand_hc_bf16_checked(
        type, token_ids, embed, output, n_tokens, dim, hc_mult, uint64_t{UINT32_MAX} + 1, stream);
}

int ds_gguf_q4_k_embed_expand_hc_bf16(
    const uint32_t* token_ids, const uint8_t* embed, uint16_t* output,
    int n_tokens, int dim, int hc_mult, ds_stream_t stream) {
    return ds_gguf_embed_expand_hc_bf16(
        DS_GGUF_Q4_K, token_ids, embed, output, n_tokens, dim, hc_mult, stream);
}

int ds_gguf_grouped_wo_a_bf16(
    int type, const uint16_t* input, const uint8_t* const* slices, uint16_t* output,
    int m, int groups, int k, int rank, ds_stream_t stream) {
    if (!slices) return cudaErrorInvalidValue;
    return launch_grouped(type, input, slices, output, m, groups, k, rank, stream);
}

int ds_gguf_grouped_wo_a_bf16_by_value(
    int type, const uint16_t* input, DsGgufSlicePtrs slices, uint16_t* output,
    int m, int groups, int k, int rank, ds_stream_t stream) {
    if (groups > 8) return cudaErrorInvalidValue;
    for (int group = 0; group < groups; ++group) {
        if (!slices.slices[group]) return cudaErrorInvalidValue;
    }
    return launch_grouped(type, input, slices, output, m, groups, k, rank, stream);
}

int ds_gguf_moe_routed_forward_checked(
    const uint16_t* input, const int32_t* topk_ids, const float* topk_weights,
    const DsGgufExpertPtrs* experts, uint16_t* scratch, float* output,
    int m, int top_k, int hidden, int inter, float swiglu_limit, float routed_scaling_factor,
    int zero_out, int n_experts, ds_stream_t stream) {
    if (!valid_moe(input, topk_ids, topk_weights, experts, scratch, output, m, top_k, hidden, inter, n_experts)) {
        return cudaErrorInvalidValue;
    }
    const auto st = static_cast<cudaStream_t>(stream);
    const size_t routes = static_cast<size_t>(m) * top_k;
    const dim3 grid_w13((static_cast<unsigned>(inter) + kWarpsPerBlock - 1) / kWarpsPerBlock,
                       min(routes, static_cast<size_t>(kMaxGridY)));
    gguf_moe_w13_kernel<kRuntimeFormat><<<grid_w13, kThreads, 0, st>>>(
        input, topk_ids, experts, scratch, routes, top_k, hidden, inter, n_experts, swiglu_limit);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    const dim3 grid_w2((static_cast<unsigned>(hidden) + kWarpsPerBlock - 1) / kWarpsPerBlock,
                      min(m, kMaxGridY));
    gguf_moe_w2_kernel<kRuntimeFormat><<<grid_w2, kThreads, 0, st>>>(
        topk_ids, topk_weights, experts, scratch, output, m, top_k, hidden, inter,
        n_experts, routed_scaling_factor, zero_out != 0);
    return cudaGetLastError();
}

size_t ds_gguf_moe_route_plan_elems(int m, int top_k, int n_experts) {
    const size_t routes = static_cast<size_t>(m) * top_k;
    if (m < 1 || m > kMaxGroupedRows || top_k <= 0 || routes > kMaxGroupedRoutes ||
        n_experts <= 0 || n_experts > kMaxGroupedExperts) return 0;
    static_assert(sizeof(ExpertGroup) == 3 * sizeof(int32_t));
    return 1 + 4 * routes;
}

int ds_gguf_dfly2_moe(
    const uint16_t* input, const int32_t* ids, const float* weights,
    const DsGgufExpertPtrs* experts, uint16_t* intermediate, float* partials, int32_t* plan,
    uint16_t* shared, int rows, int hidden, int inter, ds_stream_t stream) {
    const auto st = static_cast<cudaStream_t>(stream);
    constexpr int topk = 3;
    constexpr int experts_count = 128;
    const int routes = rows * topk;
    const unsigned jobs = min(routes, 16);
    gguf_bucket_expert_routes<><<<1, 512, 0, st>>>(ids, plan, routes, experts_count, kBatch);
    auto status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    const dim3 gate((inter + kWarpsPerBlock - 1) / kWarpsPerBlock, jobs);
    gguf_grouped_expert_kernel<DS_GGUF_MXFP4, false, true><<<gate, kThreads, 0, st>>>(
        input, experts, plan, intermediate, routes, topk, inter, hidden, 10.0f, false);
    status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    const dim3 down((hidden + kWarpsPerBlock - 1) / kWarpsPerBlock, jobs);
    gguf_grouped_expert_kernel<DS_GGUF_MXFP4, true><<<down, kThreads, 0, st>>>(
        intermediate, experts, plan, partials, routes, topk, hidden, inter, 0.0f, false);
    status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    const dim3 reduce((hidden + kThreads - 1) / kThreads, rows);
    dfly2_add_expert_routes<<<reduce, kThreads, 0, st>>>(ids, weights, partials, shared, hidden);
    return static_cast<int>(cudaGetLastError());
}

int ds_gguf_iq3_decode_table_rows(
    const int32_t* ids, int n_routes, const DsGgufExpertPtrs* source, void* scratch, size_t bytes,
    int count, int gate_type, int down_type, const DsGgufExpertPtrs** result, ds_stream_t stream) {
    if (!result || !source) return cudaErrorInvalidValue;
    *result = source;
    if (gguf_exact_reference()) return cudaSuccess;
    if (!ids || !scratch || n_routes < 1 || n_routes > 64 || count < 1 || count > kMaxGroupedExperts ||
        reinterpret_cast<uintptr_t>(scratch) % alignof(uint4)) return cudaErrorInvalidValue;
    if ((gate_type != DS_GGUF_IQ2_XXS && gate_type != DS_GGUF_IQ2_S) ||
        (down_type != DS_GGUF_IQ3_XXS && down_type != DS_GGUF_IQ3_S)) return cudaSuccess;
    constexpr size_t blocks = 5120 * 2304 / 256;
    const int gate = blocks * (gate_type == DS_GGUF_IQ2_S ? block_bytes<DS_GGUF_IQ2_S> : block_bytes<DS_GGUF_IQ2_XXS>) / sizeof(uint4);
    const int down = blocks * (down_type == DS_GGUF_IQ3_S ? block_bytes<DS_GGUF_IQ3_S> : block_bytes<DS_GGUF_IQ3_XXS>) / sizeof(uint4);
    const size_t header = (count * sizeof(DsGgufExpertPtrs) + 15) & ~size_t(15);
    if (bytes <= header) return cudaSuccess;
    const int capacity = min(size_t(8), (bytes - header) / ((2 * gate + down) * sizeof(uint4)));
    if (capacity == 0) return cudaSuccess;
    auto* table = static_cast<DsGgufExpertPtrs*>(scratch);
    auto* buffer = reinterpret_cast<uint4*>(static_cast<uint8_t*>(scratch) + header);
    stage_iq3_decode_experts_fast<<<82, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        ids, n_routes, source, table, buffer, count, capacity, gate, down);
    *result = table;
    return cudaGetLastError();
}

int ds_gguf_iq3_decode_table(
    const int32_t* ids, const DsGgufExpertPtrs* source, void* scratch, size_t bytes,
    int count, int gate_type, int down_type, const DsGgufExpertPtrs** result, ds_stream_t stream) {
    return ds_gguf_iq3_decode_table_rows(
        ids, kMoeDecodeRoutes, source, scratch, bytes, count, gate_type, down_type, result, stream);
}

int ds_gguf_moe_routed_forward_typed(
    const uint16_t* input, const int32_t* topk_ids, const float* topk_weights,
    const DsGgufExpertPtrs* experts, uint16_t* scratch, float* output,
    int m, int top_k, int hidden, int inter, float swiglu_limit, float routed_scaling_factor,
    int zero_out, int n_experts, int dtype_w13, int dtype_w2,
    int32_t* route_plan, float* partials, ds_stream_t stream) {
    if (!valid_moe(input, topk_ids, topk_weights, experts, scratch, output, m, top_k, hidden, inter, n_experts) ||
        dispatch_gguf(dtype_w13, [&]<DsGgufType Format>() {
            return hidden % block_values<Format>;
        }) != 0 ||
        dispatch_gguf(dtype_w2, [&]<DsGgufType Format>() {
            return inter % block_values<Format>;
        }) != 0) {
        return cudaErrorInvalidValue;
    }
    const auto st = static_cast<cudaStream_t>(stream);
    const size_t routes = static_cast<size_t>(m) * top_k;
    const unsigned gate_tiles = (static_cast<unsigned>(inter) + kWarpsPerBlock - 1) / kWarpsPerBlock;
    const unsigned down_tiles = (static_cast<unsigned>(hidden) + kWarpsPerBlock - 1) / kWarpsPerBlock;
    const bool m2_direct_decode = m == 2 && top_k == kMoeDecodeRoutes && !gguf_exact_reference() &&
        (dtype_w13 == DS_GGUF_IQ1_S || dtype_w13 == DS_GGUF_IQ1_M ||
         dtype_w13 == DS_GGUF_IQ2_XXS || dtype_w13 == DS_GGUF_IQ2_S) &&
        (dtype_w2 == DS_GGUF_IQ1_S || dtype_w2 == DS_GGUF_IQ1_M || dtype_w2 == DS_GGUF_IQ2_XXS ||
         dtype_w2 == DS_GGUF_IQ3_XXS || dtype_w2 == DS_GGUF_IQ3_S);
    const bool grouped = !m2_direct_decode && route_plan && partials &&
        ds_gguf_moe_route_plan_elems(m, top_k, n_experts) != 0;
    const auto tensor_format = [](int format) {
        return format >= DS_GGUF_Q8_0 && format < DS_GGUF_MXFP4;
    };
    const bool tensor = grouped && m >= 16 && hidden % kTensorK == 0 && inter % kTensorK == 0 &&
        (reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(scratch)) % 16 == 0 &&
        tensor_format(dtype_w13) && tensor_format(dtype_w2);
    const bool mma = tensor && moe_mma_enabled();
    const bool verify = m == kMoeVerifyRows - 1 || m == kMoeVerifyRows;
    const bool six_row_verify = verify &&
        (dtype_w13 == DS_GGUF_IQ1_S || dtype_w13 == DS_GGUF_IQ1_M) &&
        (dtype_w2 == DS_GGUF_IQ1_S || dtype_w2 == DS_GGUF_IQ1_M || dtype_w2 == DS_GGUF_IQ2_XXS);
    const bool reordered_verify = six_row_verify && (m == 5 || m == 6) && gguf_reordered_moe_verify_enabled();
    const bool dspark_fused_gate_up = dtype_w13 == DS_GGUF_MXFP4 && dtype_w2 == DS_GGUF_MXFP4 &&
        m == kDsparkDraftRows && top_k == 3 && !gguf_exact_reference();
    if (grouped) {
        const int group_rows = dspark_fused_gate_up ? kDsparkDraftRows :
            six_row_verify ? kMoeVerifyRows : tensor ? kTensorRows : kBatch;
        gguf_bucket_expert_routes<><<<1, 512, 0, st>>>(
            topk_ids, route_plan, routes, n_experts, group_rows);
        const auto status = cudaGetLastError();
        if (status != cudaSuccess) return status;
    }
    const unsigned groups = min(routes, static_cast<size_t>(m > 8 ? 128 : 36));
    const int gate_status = dispatch_gguf(dtype_w13, [&]<DsGgufType Format>() {
        if (grouped) {
            if constexpr (mma_iq1_format<Format>) {
                if (reordered_verify) {
                    gguf_grouped_expert_kernel<Format, false, false, true, kMoeVerifyRows, true>
                        <<<dim3(gate_tiles, groups), kThreads, 0, st>>>(
                            input, experts, route_plan, scratch, routes, top_k, inter, hidden,
                            swiglu_limit, false);
                    return cudaGetLastError();
                }
                if (six_row_verify) {
                    ensure_max_l1_carveout(gguf_grouped_expert_kernel<Format, false, false, true, kMoeVerifyRows>);
                    gguf_grouped_expert_kernel<Format, false, false, true, kMoeVerifyRows>
                        <<<dim3(gate_tiles, groups), kThreads, 0, st>>>(
                            input, experts, route_plan, scratch, routes, top_k, inter, hidden,
                            swiglu_limit, false);
                    return cudaGetLastError();
                }
                if (verify) {
                    gguf_grouped_expert_kernel<Format, false, false, true>
                        <<<dim3(gate_tiles, groups), kThreads, 0, st>>>(
                            input, experts, route_plan, scratch, routes, top_k, inter, hidden,
                            swiglu_limit, false);
                    return cudaGetLastError();
                }
            }
            if constexpr (Format == DS_GGUF_MXFP4) {
                if (dspark_fused_gate_up) {
                    if (hidden % 256 == 0 && reinterpret_cast<uintptr_t>(input) % alignof(uint4) == 0) {
                        gguf_mxfp4_dspark_expert_kernel<false, kDsparkDraftRows>
                            <<<dim3(gate_tiles, groups), kThreads, 0, st>>>(
                                input, experts, route_plan, scratch, routes, top_k, inter, hidden,
                                swiglu_limit);
                        return cudaGetLastError();
                    }
                    gguf_grouped_expert_kernel<Format, false, false, true, kDsparkDraftRows>
                        <<<dim3(gate_tiles, groups), kThreads, 0, st>>>(
                            input, experts, route_plan, scratch, routes, top_k, inter, hidden,
                            swiglu_limit, false);
                    return cudaGetLastError();
                }
            }
            gguf_grouped_expert_kernel<Format, false><<<dim3(gate_tiles, groups), kThreads, 0, st>>>(
                input, experts, route_plan, scratch, routes, top_k, inter, hidden, swiglu_limit, tensor);
            if (tensor) {
                const auto status = cudaGetLastError();
                if (status != cudaSuccess) return status;
                if constexpr (Format != DS_GGUF_MXFP4) {
                    if (mma) {
                        constexpr unsigned channels = kMmaChannels * (kWarpsPerBlock / 2);
                        const dim3 mma_grid((static_cast<unsigned>(inter) + channels - 1) / channels, groups);
                        gguf_moe_mma_kernel<Format, false><<<mma_grid, kThreads, 0, st>>>(
                            input, experts, route_plan, scratch, routes, top_k, inter, hidden, swiglu_limit, false, {}, {});
                        return cudaGetLastError();
                    }
                }
                const dim3 grid((static_cast<unsigned>(inter) + kTensorRows - 1) / kTensorRows, groups);
                gguf_tensor_expert_kernel<Format, false><<<grid, kThreads, 0, st>>>(
                    input, experts, route_plan, scratch, routes, top_k, inter, hidden, swiglu_limit);
            }
        } else {
            const dim3 grid(gate_tiles, min(routes, static_cast<size_t>(kMaxGridY)));
            // IQ lanes can fetch their entire BF16 activation vector in a single
            // instruction, which outperformed CTA-wide FP32 staging on this rig.
            constexpr bool iq = Format >= DS_GGUF_IQ1_S && Format <= DS_GGUF_IQ3_S;
            if constexpr (Format == DS_GGUF_IQ1_S || Format == DS_GGUF_IQ1_M ||
                          Format == DS_GGUF_IQ2_XXS || Format == DS_GGUF_IQ2_S) {
                if ((m == 1 || m == 2) && top_k == kMoeDecodeRoutes && hidden == 5120 && inter == 2304 && !gguf_exact_reference()) {
                    ensure_max_l1_carveout(gguf_moe_w13_iq1_2row_kernel<Format>);
                    const unsigned gate_tiles_2row =
                        (static_cast<unsigned>(inter) + 2 * kWarpsPerBlock - 1) / (2 * kWarpsPerBlock);
                    const dim3 grid_2row(gate_tiles_2row, min(routes, static_cast<size_t>(kMaxGridY)));
                    gguf_moe_w13_iq1_2row_kernel<Format><<<grid_2row, kThreads, 0, st>>>(
                        input, topk_ids, experts, scratch, routes, top_k, hidden, inter, n_experts, swiglu_limit);
                    return cudaGetLastError();
                }
            }
            if (!iq && hidden <= kMaxStagedK) {
                gguf_moe_w13_kernel<Format, true><<<grid, kThreads, hidden * sizeof(float), st>>>(
                    input, topk_ids, experts, scratch, routes, top_k, hidden, inter, n_experts, swiglu_limit);
            } else {
                gguf_moe_w13_kernel<Format><<<grid, kThreads, 0, st>>>(
                    input, topk_ids, experts, scratch, routes, top_k, hidden, inter, n_experts, swiglu_limit);
            }
        }
        return cudaGetLastError();
    });
    if (gate_status != cudaSuccess) return gate_status;
    const int down_status = dispatch_gguf(dtype_w2, [&]<DsGgufType Format>() {
        if (grouped) {
            if constexpr (mma_iq1_format<Format>) {
                if (reordered_verify) {
                    gguf_grouped_expert_kernel<Format, true, false, false, kMoeVerifyRows, true>
                        <<<dim3(down_tiles, groups), kThreads, 0, st>>>(
                            scratch, experts, route_plan, partials, routes, top_k, hidden, inter,
                            0.0f, false);
                    return cudaGetLastError();
                }
            }
            if constexpr (mma_iq1_format<Format> || Format == DS_GGUF_IQ2_XXS) {
                if (six_row_verify) {
                    ensure_max_l1_carveout(gguf_grouped_expert_kernel<Format, true, false, false, kMoeVerifyRows>);
                    gguf_grouped_expert_kernel<Format, true, false, false, kMoeVerifyRows>
                        <<<dim3(down_tiles, groups), kThreads, 0, st>>>(
                            scratch, experts, route_plan, partials, routes, top_k, hidden, inter,
                            0.0f, false);
                    return cudaGetLastError();
                }
            }
            if constexpr (Format == DS_GGUF_MXFP4) {
                if (dspark_fused_gate_up && inter % 256 == 0 &&
                    reinterpret_cast<uintptr_t>(scratch) % alignof(uint4) == 0) {
                    gguf_mxfp4_dspark_expert_kernel<true, kDsparkDraftRows>
                        <<<dim3(down_tiles, groups), kThreads, 0, st>>>(
                            scratch, experts, route_plan, partials, routes, top_k, hidden, inter,
                            0.0f);
                    return cudaGetLastError();
                }
            }
            gguf_grouped_expert_kernel<Format, true><<<dim3(down_tiles, groups), kThreads, 0, st>>>(
                scratch, experts, route_plan, partials, routes, top_k, hidden, inter, 0.0f, tensor);
            if (tensor) {
                const auto status = cudaGetLastError();
                if (status != cudaSuccess) return status;
                if constexpr (Format != DS_GGUF_MXFP4) {
                    if (mma) {
                        constexpr unsigned channels = kMmaChannels * kWarpsPerBlock;
                        const dim3 mma_grid((static_cast<unsigned>(hidden) + channels - 1) / channels, groups);
                        gguf_moe_mma_kernel<Format, true><<<mma_grid, kThreads, 0, st>>>(
                            scratch, experts, route_plan, partials, routes, top_k, hidden, inter, 0.0f, false, {}, {});
                        return cudaGetLastError();
                    }
                }
                const dim3 grid((static_cast<unsigned>(hidden) + kTensorRows - 1) / kTensorRows, groups);
                gguf_tensor_expert_kernel<Format, true><<<grid, kThreads, 0, st>>>(
                    scratch, experts, route_plan, partials, routes, top_k, hidden, inter, 0.0f);
            }
        } else {
            constexpr bool iq3 = Format == DS_GGUF_IQ3_XXS || Format == DS_GGUF_IQ3_S;
            if constexpr (Format == DS_GGUF_IQ1_S || Format == DS_GGUF_IQ1_M || Format == DS_GGUF_IQ2_XXS || iq3) {
                if ((m == 1 || m == 2) && top_k == kMoeDecodeRoutes && inter == 2304 &&
                    (hidden % 2 == 0) && !gguf_exact_reference()) {
                    ensure_max_l1_carveout(gguf_moe_w2_decode_iq_2row_kernel<Format>);
                    const dim3 grid(static_cast<unsigned>(hidden / 2), static_cast<unsigned>(m));
                    gguf_moe_w2_decode_iq_2row_kernel<Format><<<grid, kMoeDecodeRoutes * kWarpSize, 0, st>>>(
                        topk_ids, topk_weights, experts, scratch, output, hidden, inter,
                        n_experts, routed_scaling_factor, zero_out != 0);
                    return cudaGetLastError();
                }
            }
            if constexpr (Format == DS_GGUF_IQ1_S || Format == DS_GGUF_IQ1_M || Format == DS_GGUF_IQ2_XXS || iq3) {
                if ((m == 1 || m == 2) && top_k == kMoeDecodeRoutes && (!iq3 || !gguf_exact_reference())) {
                    const dim3 grid(
                        (static_cast<unsigned>(hidden) + kMoeDecodeChannels - 1) / kMoeDecodeChannels,
                        static_cast<unsigned>(m));
                    gguf_moe_w2_decode_kernel<Format><<<grid, kMoeDecodeThreads, 0, st>>>(
                        topk_ids, topk_weights, experts, scratch, output, hidden, inter,
                        n_experts, routed_scaling_factor, zero_out != 0);
                    return cudaGetLastError();
                }
            }
            const dim3 grid(down_tiles, min(m, kMaxGridY));
            gguf_moe_w2_kernel<Format><<<grid, kThreads, 0, st>>>(
                topk_ids, topk_weights, experts, scratch, output, m, top_k, hidden, inter,
                n_experts, routed_scaling_factor, zero_out != 0);
        }
        return cudaGetLastError();
    });
    if (down_status != cudaSuccess || !grouped) return down_status;
    const dim3 reduce_grid((static_cast<unsigned>(max(hidden, inter)) + kThreads - 1) / kThreads, m);
    gguf_reduce_expert_routes<<<reduce_grid, kThreads, 0, st>>>(
        topk_ids, topk_weights, partials, scratch, output, top_k, hidden, inter,
        n_experts, routed_scaling_factor, zero_out != 0);
    return cudaGetLastError();
}

int ds_gguf_moe_routed_prefill(
    const uint16_t* input, const int32_t* topk_ids, const float* topk_weights,
    const DsGgufExpertPtrs* experts, const DsGgufExpertPtrs* host_experts,
    uint16_t* scratch, float* output, int m, int top_k, int hidden, int inter,
    float swiglu_limit, int n_experts, int dtype_w13, int dtype_w2,
    int32_t* route_plan, float* partials, uint16_t* staging, size_t staging_elems, int bf16_expert_min_routes,
    uint32_t* host_busy_groups,
    ds_stream_t stream, const DsGgufPrefillTransfer* transfer, int profile) {
    if (!valid_moe(input, topk_ids, topk_weights, experts, scratch, output, m, top_k, hidden, inter, n_experts) ||
        !host_experts || !route_plan || !partials || !staging ||
        (bf16_expert_min_routes != 0 && (!host_busy_groups ||
         bf16_expert_min_routes < kTensorMinRoutes || bf16_expert_min_routes > 512))) {
        return cudaErrorInvalidValue;
    }
    if (moe_mma_enabled() && m >= 16 &&
        ds_gguf_moe_route_plan_elems(m, top_k, n_experts) != 0 &&
        (reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(scratch)) % 16 == 0 &&
        hidden % kTensorK == 0 && inter % kTensorK == 0 &&
        dtype_w13 >= DS_GGUF_Q8_0 && dtype_w13 < DS_GGUF_MXFP4 &&
        dtype_w2 >= DS_GGUF_Q8_0 && dtype_w2 < DS_GGUF_MXFP4) {
        return launch_moe_mma_prefill(
            input, topk_ids, topk_weights, experts, host_experts, scratch, output, m, top_k, hidden, inter,
            swiglu_limit, n_experts, dtype_w13, dtype_w2, route_plan, partials, staging, staging_elems,
            gguf_exact_reference() ? 0 : bf16_expert_min_routes, host_busy_groups,
            static_cast<cudaStream_t>(stream), transfer, profile != 0);
    }
    return ds_gguf_moe_routed_forward_typed(
        input, topk_ids, topk_weights, experts, scratch, output, m, top_k, hidden, inter,
        swiglu_limit, 1.0f, 1, n_experts, dtype_w13, dtype_w2, route_plan, partials, stream);
}

int ds_gguf_moe_routed_decode_overlapped(
    const uint16_t* input, const int32_t* topk_ids, const float* topk_weights,
    const DsGgufExpertPtrs* source_experts, uint16_t* scratch, float* output,
    int m, int top_k, int hidden, int inter, float swiglu_limit, float routed_scaling_factor,
    int zero_out, int n_experts, int dtype_w13, int dtype_w2,
    int32_t* route_plan, float* partials, void* staging_scratch, size_t staging_bytes,
    void* ring, int ring_slots,
    ds_stream_t stream, ds_stream_t stage_stream, void* ev_start, void* ev_done) {
    if (!valid_moe(input, topk_ids, topk_weights, source_experts, scratch, output, m, top_k, hidden, inter, n_experts)) {
        return cudaErrorInvalidValue;
    }
    if (ring && (ring_slots < 1 || ring_slots > kDecodeRingMaxSlots ||
                 reinterpret_cast<uintptr_t>(ring) % alignof(uint4) != 0)) {
        return cudaErrorInvalidValue;
    }
    const bool eligible = !gguf_exact_reference() &&
        m >= 1 && m <= 8 && top_k == kMoeDecodeRoutes && hidden == 5120 && inter == 2304 &&
        n_experts >= 1 && n_experts <= kMaxGroupedExperts &&
        (dtype_w13 == DS_GGUF_IQ2_XXS || dtype_w13 == DS_GGUF_IQ2_S) &&
        (dtype_w2 == DS_GGUF_IQ3_XXS || dtype_w2 == DS_GGUF_IQ3_S) &&
        staging_scratch && reinterpret_cast<uintptr_t>(staging_scratch) % alignof(uint4) == 0 &&
        stage_stream && ev_start && ev_done &&
        (m <= 2 || (route_plan && partials && ds_gguf_moe_route_plan_elems(m, top_k, n_experts) != 0));
    if (!eligible) {
        const DsGgufExpertPtrs* selected = source_experts;
        if (m >= 1 && m <= 8 && top_k == kMoeDecodeRoutes &&
            (dtype_w2 == DS_GGUF_IQ3_XXS || dtype_w2 == DS_GGUF_IQ3_S) && staging_scratch) {
            const int st = ds_gguf_iq3_decode_table_rows(
                topk_ids, m * top_k, source_experts, staging_scratch, staging_bytes,
                n_experts, dtype_w13, dtype_w2, &selected, stream);
            if (st != cudaSuccess) return st;
        }
        return ds_gguf_moe_routed_forward_typed(
            input, topk_ids, topk_weights, selected, scratch, output, m, top_k, hidden, inter,
            swiglu_limit, routed_scaling_factor, zero_out, n_experts, dtype_w13, dtype_w2,
            route_plan, partials, stream);
    }

    constexpr size_t blocks = 5120 * 2304 / 256;
    const int gate = blocks * (dtype_w13 == DS_GGUF_IQ2_S ? block_bytes<DS_GGUF_IQ2_S> : block_bytes<DS_GGUF_IQ2_XXS>) / sizeof(uint4);
    const int down = blocks * (dtype_w2 == DS_GGUF_IQ3_S ? block_bytes<DS_GGUF_IQ3_S> : block_bytes<DS_GGUF_IQ3_XXS>) / sizeof(uint4);
    static_assert(kDecodeRingSlotBytes == blocks * (2 * block_bytes<DS_GGUF_IQ2_S> + block_bytes<DS_GGUF_IQ3_S>));
    const size_t header = (static_cast<size_t>(n_experts) * sizeof(DsGgufExpertPtrs) + 15) & ~size_t(15);
    // The ring path keeps its step plan (with the cold count first) between the table and buffer.
    const size_t plan_bytes = ring ? kDecodePlanBytes : 16;
    if (staging_bytes <= header + plan_bytes) {
        return ds_gguf_moe_routed_forward_typed(
            input, topk_ids, topk_weights, source_experts, scratch, output, m, top_k, hidden, inter,
            swiglu_limit, routed_scaling_factor, zero_out, n_experts, dtype_w13, dtype_w2,
            route_plan, partials, stream);
    }
    const int capacity = min(size_t(8), (staging_bytes - header - plan_bytes) / ((2 * gate + down) * sizeof(uint4)));
    if (capacity == 0 && !ring) {
        return ds_gguf_moe_routed_forward_typed(
            input, topk_ids, topk_weights, source_experts, scratch, output, m, top_k, hidden, inter,
            swiglu_limit, routed_scaling_factor, zero_out, n_experts, dtype_w13, dtype_w2,
            route_plan, partials, stream);
    }

    const auto st = static_cast<cudaStream_t>(stream);
    const auto stage_st = static_cast<cudaStream_t>(stage_stream);
    const auto start_ev = static_cast<cudaEvent_t>(ev_start);
    const auto done_ev = static_cast<cudaEvent_t>(ev_done);
    auto* base = static_cast<uint8_t*>(staging_scratch);
    auto* selected = reinterpret_cast<DsGgufExpertPtrs*>(base);
    auto* d_num_cold = reinterpret_cast<int32_t*>(base + header);
    auto* buffer = reinterpret_cast<uint4*>(base + header + plan_bytes);
    const size_t routes = static_cast<size_t>(m) * top_k;

    // Fork PCIe staging of cold experts onto stage_stream (16 CTAs saturate PCIe Gen4 x16
    // at ~25.8 GB/s while leaving 66 SMs free on RTX 3090 for VRAM-resident compute).
    cudaError_t err = cudaEventRecord(start_ev, st);
    if (err != cudaSuccess) return err;
    err = cudaStreamWaitEvent(stage_st, start_ev, 0);
    if (err != cudaSuccess) return err;
    if (ring) {
        auto* step_plan = reinterpret_cast<Iq3DecodePlan*>(base + header);
        stage_iq3_decode_plan<<<1, 64, 0, stage_st>>>(
            topk_ids, static_cast<int>(routes), source_experts, selected, buffer, capacity,
            static_cast<uint8_t*>(ring), ring_slots, n_experts, gate, down, step_plan);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        stage_iq3_decode_copy<<<16, 256, 0, stage_st>>>(source_experts, step_plan, gate, down);
    } else {
        stage_iq3_decode_experts_fast<<<16, 256, 0, stage_st>>>(
            topk_ids, static_cast<int>(routes), source_experts, selected, buffer,
            n_experts, capacity, gate, down, d_num_cold);
    }
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    err = cudaEventRecord(done_ev, stage_st);
    if (err != cudaSuccess) return err;

    auto dispatch_iq2 = [&](auto fn) -> int {
        if (dtype_w13 == DS_GGUF_IQ2_S) return fn.template operator()<DS_GGUF_IQ2_S>();
        return fn.template operator()<DS_GGUF_IQ2_XXS>();
    };
    auto dispatch_iq3 = [&](auto fn) -> int {
        if (dtype_w2 == DS_GGUF_IQ3_S) return fn.template operator()<DS_GGUF_IQ3_S>();
        return fn.template operator()<DS_GGUF_IQ3_XXS>();
    };

    if (m == 1 || m == 2) {
        const unsigned gate_tiles_2row = (static_cast<unsigned>(inter) + 2 * kWarpsPerBlock - 1) / (2 * kWarpsPerBlock);
        const dim3 grid_w13(gate_tiles_2row, static_cast<unsigned>(routes));
        const dim3 grid_w2(static_cast<unsigned>(hidden / 2), static_cast<unsigned>(m));
        // Pass 1: VRAM-resident routes on main stream, concurrent with cold PCIe DMA.
        int s1 = dispatch_iq2([&]<DsGgufType F>() {
            ensure_max_l1_carveout(gguf_moe_w13_iq1_2row_kernel<F, 1>);
            gguf_moe_w13_iq1_2row_kernel<F, 1><<<grid_w13, kThreads, 0, st>>>(
                input, topk_ids, source_experts, scratch, routes, top_k, hidden, inter, n_experts, swiglu_limit);
            return cudaGetLastError();
        });
        if (s1 != cudaSuccess) return s1;
        s1 = dispatch_iq3([&]<DsGgufType F>() {
            ensure_max_l1_carveout(gguf_moe_w2_decode_iq_2row_kernel<F, 1>);
            gguf_moe_w2_decode_iq_2row_kernel<F, 1><<<grid_w2, kMoeDecodeRoutes * kWarpSize, 0, st>>>(
                topk_ids, topk_weights, source_experts, scratch, output, hidden, inter,
                n_experts, routed_scaling_factor, zero_out != 0);
            return cudaGetLastError();
        });
        if (s1 != cudaSuccess) return s1;
        // Join staged cold experts, then compute only cold routes from VRAM.
        err = cudaStreamWaitEvent(st, done_ev, 0);
        if (err != cudaSuccess) return err;
        int s2 = dispatch_iq2([&]<DsGgufType F>() {
            ensure_max_l1_carveout(gguf_moe_w13_iq1_2row_kernel<F, 2>);
            gguf_moe_w13_iq1_2row_kernel<F, 2><<<grid_w13, kThreads, 0, st>>>(
                input, topk_ids, selected, scratch, routes, top_k, hidden, inter, n_experts, swiglu_limit,
                source_experts, d_num_cold);
            return cudaGetLastError();
        });
        if (s2 != cudaSuccess) return s2;
        return dispatch_iq3([&]<DsGgufType F>() {
            ensure_max_l1_carveout(gguf_moe_w2_decode_iq_2row_kernel<F, 2>);
            gguf_moe_w2_decode_iq_2row_kernel<F, 2><<<grid_w2, kMoeDecodeRoutes * kWarpSize, 0, st>>>(
                topk_ids, topk_weights, selected, scratch, output, hidden, inter,
                n_experts, routed_scaling_factor, false, source_experts, d_num_cold);
            return cudaGetLastError();
        });
    }

    // M = 3..=8 grouped decode: 2-row software-pipelined, BF16-LUT-hoisted IQ2/IQ3 kernel
    // with GroupRows=6, bit-for-bit exact to the Wave 1 2-row kernels!
    const unsigned gate_tiles_2row = (static_cast<unsigned>(inter) + 2 * kWarpsPerBlock - 1) / (2 * kWarpsPerBlock);
    const unsigned down_tiles_2row = (static_cast<unsigned>(hidden) + 2 * kWarpsPerBlock - 1) / (2 * kWarpsPerBlock);
    const unsigned groups = min(routes, static_cast<size_t>(36));
    gguf_bucket_expert_routes<><<<1, 512, 0, st>>>(topk_ids, route_plan, routes, n_experts, kMoeVerifyRows);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    // Pass 1: VRAM-resident groups on main stream, concurrent with cold PCIe DMA.
    int s1 = dispatch_iq2([&]<DsGgufType F>() {
        ensure_max_l1_carveout(gguf_grouped_iq_fast_kernel<F, false, false>);
        gguf_grouped_iq_fast_kernel<F, false, false><<<dim3(gate_tiles_2row, groups), kThreads, 0, st>>>(
            input, source_experts, route_plan, scratch, routes, top_k, inter, hidden, swiglu_limit, true);
        return cudaGetLastError();
    });
    if (s1 != cudaSuccess) return s1;
    s1 = dispatch_iq3([&]<DsGgufType F>() {
        ensure_max_l1_carveout(gguf_grouped_iq_fast_kernel<F, true, false>);
        gguf_grouped_iq_fast_kernel<F, true, false><<<dim3(down_tiles_2row, groups), kThreads, 0, st>>>(
            scratch, source_experts, route_plan, partials, routes, top_k, hidden, inter, 0.0f, true);
        return cudaGetLastError();
    });
    if (s1 != cudaSuccess) return s1;

    // Join staged cold experts, then compute only cold groups from VRAM (fast-exits if *d_num_cold == 0).
    err = cudaStreamWaitEvent(st, done_ev, 0);
    if (err != cudaSuccess) return err;
    const unsigned groups_cold = min(routes, static_cast<size_t>(8));
    int s2 = dispatch_iq2([&]<DsGgufType F>() {
        ensure_max_l1_carveout(gguf_grouped_iq_fast_kernel<F, false, true>);
        gguf_grouped_iq_fast_kernel<F, false, true><<<dim3(gate_tiles_2row, groups_cold), kThreads, 0, st>>>(
            input, selected, route_plan, scratch, routes, top_k, inter, hidden, swiglu_limit,
            false, source_experts, d_num_cold);
        return cudaGetLastError();
    });
    if (s2 != cudaSuccess) return s2;
    s2 = dispatch_iq3([&]<DsGgufType F>() {
        ensure_max_l1_carveout(gguf_grouped_iq_fast_kernel<F, true, true>);
        gguf_grouped_iq_fast_kernel<F, true, true><<<dim3(down_tiles_2row, groups_cold), kThreads, 0, st>>>(
            scratch, selected, route_plan, partials, routes, top_k, hidden, inter, 0.0f,
            false, source_experts, d_num_cold);
        return cudaGetLastError();
    });
    if (s2 != cudaSuccess) return s2;

    const dim3 reduce_grid((static_cast<unsigned>(max(hidden, inter)) + kThreads - 1) / kThreads, m);
    gguf_reduce_expert_routes<<<reduce_grid, kThreads, 0, st>>>(
        topk_ids, topk_weights, partials, scratch, output, top_k, hidden, inter,
        n_experts, routed_scaling_factor, zero_out != 0);
    return cudaGetLastError();
}

int ds_gguf_moe_routed_forward(
    const uint16_t* input, const int32_t* topk_ids, const float* topk_weights,
    const DsGgufExpertPtrs* experts, uint16_t* scratch, float* output,
    int m, int top_k, int hidden, int inter, float swiglu_limit, float routed_scaling_factor,
    int zero_out, ds_stream_t stream) {
    return ds_gguf_moe_routed_forward_checked(
        input, topk_ids, topk_weights, experts, scratch, output, m, top_k, hidden, inter,
        swiglu_limit, routed_scaling_factor, zero_out, INT_MAX, stream);
}

size_t ds_gguf_decode_ring_layer_bytes(int slots) {
    if (slots < 1 || slots > kDecodeRingMaxSlots) return 0;
    return kDecodeRingHeaderBytes + static_cast<size_t>(slots) * kDecodeRingSlotBytes;
}

int ds_gguf_decode_ring_init(void* base, int layers, int slots, ds_stream_t stream) {
    const size_t layer_bytes = ds_gguf_decode_ring_layer_bytes(slots);
    if (!base || layers < 1 || layer_bytes == 0) return cudaErrorInvalidValue;
    init_decode_rings<<<layers, 32, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<uint8_t*>(base), layers, layer_bytes);
    return cudaGetLastError();
}

} // extern "C"
