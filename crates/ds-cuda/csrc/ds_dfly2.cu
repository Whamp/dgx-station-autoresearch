#include "ds_common.cuh"

namespace {

constexpr int BLOCK_SIZE = 6;
constexpr int HEAD_DIM = 512;
constexpr int NUM_HEADS = 64;
constexpr int MAX_RELATIVE_SLOTS = 16;
constexpr int CAPTURE_ROWS = 8;

__global__ void rmsnorm_f32_weight(
    const uint16_t* input, int input_stride, const float* weight,
    uint16_t* output, int output_stride, int dim, float eps, bool round_before_weight) {
    const auto* x = input + static_cast<size_t>(blockIdx.x) * input_stride;
    auto* y = output + static_cast<size_t>(blockIdx.x) * output_stride;
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    __shared__ float partials[8];

    float sum = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float value = bf16_to_f32(x[i]);
        sum = fmaf(value, value, sum);
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) partials[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        const float total = warp_reduce_sum(lane < 8 ? partials[lane] : 0.0f);
        if (lane == 0) partials[0] = rsqrtf(total / dim + eps);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float norm = bf16_to_f32(x[i]) * partials[0];
        y[i] = f32_to_bf16((round_before_weight ? round_to_bf16(norm) : norm) * weight[i]);
    }
}

__global__ void fuse_expand(
    const uint16_t* embed, const uint16_t* fusion, const float* gate, uint16_t* collapsed,
    uint16_t* residual, int dim, int copies) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= BLOCK_SIZE * dim) return;
    const int row = index / dim;
    const int col = index % dim;
    uint16_t value = embed[index];
    if (row == 0) {
        const auto delta = f32_to_bf16(bf16_to_f32(fusion[col]) * round_to_bf16(gate[col]));
        value = f32_to_bf16(bf16_to_f32(value) + bf16_to_f32(delta));
    }
    collapsed[index] = value;
    for (int copy = 0; copy < copies; ++copy) {
        residual[(row * copies + copy) * dim + col] = value;
    }
}

__global__ void stacked_swiglu(
    const uint16_t* input, uint16_t* output, int rows, int width, float limit) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= rows * width) return;
    const int row = index / width;
    const int gate = row * width + index;
    output[index] = dfly2_swiglu(bf16_to_f32(input[gate]),
                                bf16_to_f32(input[gate + width]), limit);
}

__global__ void prepare_context(
    const int32_t* source_indices, const uint16_t* local, const uint16_t* compressed,
    uint16_t* kv, int32_t* indices, int window_capacity, int context_width) {
    const int entry = blockIdx.x;
    const int source = entry < context_width ? source_indices[entry] : -1;
    const int width = context_width + BLOCK_SIZE;
    if (threadIdx.x < BLOCK_SIZE) {
        indices[threadIdx.x * width + entry] = source >= 0 || entry >= context_width ? entry : -1;
    }
    if (source < 0) return;
    const uint16_t* from = source < window_capacity
        ? local + static_cast<size_t>(source) * HEAD_DIM
        : compressed + static_cast<size_t>(source - window_capacity) * HEAD_DIM;
    auto* destination = reinterpret_cast<uint4*>(kv + entry * HEAD_DIM);
    destination[threadIdx.x] = reinterpret_cast<const uint4*>(from)[threadIdx.x];
}

template <typename T>
__global__ void capture_target(
    const T* input, const int32_t* positions, const int32_t* slots, T* output, int width,
    int first) {
    const int row = first + blockIdx.x;
    const size_t destination = static_cast<size_t>(slots[row]) * CAPTURE_ROWS
        + positions[row] % CAPTURE_ROWS;
    for (int col = threadIdx.x; col < width; col += blockDim.x) {
        output[destination * width + col] = input[static_cast<size_t>(row) * width + col];
    }
}

__global__ void add_block_attention(
    const uint16_t* query, const uint16_t* block_kv, const uint16_t* gate, const float* gate_bias,
    const float* relative_bias, const float* sink, uint16_t* attention, int slot) {
    const int head = blockIdx.x;
    const int lane = threadIdx.x;
    const auto* q = query + head * HEAD_DIM;
    auto* out = attention + head * HEAD_DIM;
    const float* rel = relative_bias + head * MAX_RELATIVE_SLOTS;
    const float amplitude = tanhf(bf16_to_f32(gate[head]) +
                                  gate_bias[head * MAX_RELATIVE_SLOTS + slot]);
    constexpr float scale = 0.04419417382415922f; // 1 / sqrt(512)

    float values[16];
    float acc[16] = {};
    #pragma unroll
    for (int i = 0; i < 16; ++i) values[i] = bf16_to_f32(q[i * 32 + lane]);
    float max_score = sink[head];
    float denominator = 1.0f;
    for (int key = 0; key <= slot; ++key) {
        const auto* k = block_kv + key * HEAD_DIM;
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            dot = fmaf(values[i], bf16_to_f32(k[i * 32 + lane]), dot);
        }
        const float score = __shfl_sync(0xffffffff, warp_reduce_sum(dot), 0) * scale + rel[slot - key];
        const float next_max = fmaxf(max_score, score);
        const float prior = expf(max_score - next_max);
        const float current = expf(score - next_max);
        denominator = fmaf(denominator, prior, current);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            acc[i] = fmaf(current, bf16_to_f32(k[i * 32 + lane]), acc[i] * prior);
        }
        max_score = next_max;
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int offset = i * 32 + lane;
        out[offset] = f32_to_bf16(bf16_to_f32(out[offset]) + acc[i] / denominator * amplitude);
    }
}

} // namespace

int ds_dfly2_rmsnorm_bf16(
    const uint16_t* input, int input_stride, const float* weight,
    uint16_t* output, int output_stride, int rows, int dim, float eps, int round_before_weight,
    ds_stream_t stream) {
    rmsnorm_f32_weight<<<rows, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        input, input_stride, weight, output, output_stride, dim, eps, round_before_weight != 0);
    return static_cast<int>(cudaGetLastError());
}

int ds_dfly2_swiglu_bf16(
    const uint16_t* input, uint16_t* output, int rows, int width, float limit,
    ds_stream_t stream) {
    stacked_swiglu<<<(rows * width + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        input, output, rows, width, limit);
    return static_cast<int>(cudaGetLastError());
}

int ds_dfly2_fuse_expand(
    const uint16_t* embed, const uint16_t* fusion, const float* gate, uint16_t* collapsed,
    uint16_t* residual, int dim, int copies, ds_stream_t stream) {
    fuse_expand<<<(BLOCK_SIZE * dim + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        embed, fusion, gate, collapsed, residual, dim, copies);
    return static_cast<int>(cudaGetLastError());
}

int ds_dfly2_prepare_context(
    const int32_t* source_indices, const uint16_t* local, const uint16_t* compressed,
    uint16_t* kv, int32_t* indices, int window_capacity, int context_width, ds_stream_t stream) {
    prepare_context<<<context_width + BLOCK_SIZE, HEAD_DIM / 8, 0, static_cast<cudaStream_t>(stream)>>>(
        source_indices, local, compressed, kv, indices, window_capacity, context_width);
    return static_cast<int>(cudaGetLastError());
}

int ds_dfly2_capture_indices(
    const int32_t* input, const int32_t* positions, const int32_t* slots, int32_t* output,
    int rows, int width, ds_stream_t stream) {
    const int first = rows > CAPTURE_ROWS ? rows - 1 : 0;
    capture_target<<<rows - first, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        input, positions, slots, output, width, first);
    return static_cast<int>(cudaGetLastError());
}

int ds_dfly2_capture_hidden(
    const uint16_t* input, const int32_t* positions, const int32_t* slots, uint16_t* output,
    int rows, int width, ds_stream_t stream) {
    const int first = rows > CAPTURE_ROWS ? rows - 1 : 0;
    capture_target<<<rows - first, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        input, positions, slots, output, width, first);
    return static_cast<int>(cudaGetLastError());
}

int ds_dfly2_add_block_attention(
    const uint16_t* query, const uint16_t* block_kv, const uint16_t* gate, const float* gate_bias,
    const float* relative_bias, const float* sink, uint16_t* attention, int slot, ds_stream_t stream) {
    add_block_attention<<<NUM_HEADS, 32, 0, static_cast<cudaStream_t>(stream)>>>(
        query, block_kv, gate, gate_bias, relative_bias, sink, attention, slot);
    return static_cast<int>(cudaGetLastError());
}
