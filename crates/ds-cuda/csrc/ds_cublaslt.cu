#include "ds_common.cuh"
#include "ds_kernels.h"

#include <cublasLt.h>
#include <map>
#include <mutex>
#include <tuple>

namespace {

struct MatmulPlan {
    cublasLtMatmulDesc_t operation = nullptr;
    cublasLtMatrixLayout_t weights = nullptr;
    cublasLtMatrixLayout_t input = nullptr;
    cublasLtMatrixLayout_t output = nullptr;
    cublasLtMatmulAlgo_t algorithm;

    ~MatmulPlan() {
        if (output) cublasLtMatrixLayoutDestroy(output);
        if (input) cublasLtMatrixLayoutDestroy(input);
        if (weights) cublasLtMatrixLayoutDestroy(weights);
        if (operation) cublasLtMatmulDescDestroy(operation);
    }

    cublasStatus_t init(cublasLtHandle_t handle, int m, int n, int k, int output_stride,
                        cudaDataType_t input_type, cudaDataType_t output_type, int groups) {
        // Column-major view of C^T = W * A^T. The supplied rows stay contiguous.
        cublasStatus_t status = cublasLtMatmulDescCreate(&operation, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        if (status != CUBLAS_STATUS_SUCCESS) return status;
        const cublasOperation_t transpose = CUBLAS_OP_T;
        status = cublasLtMatmulDescSetAttribute(
            operation, CUBLASLT_MATMUL_DESC_TRANSA, &transpose, sizeof(transpose));
        if (status != CUBLAS_STATUS_SUCCESS) return status;
        status = cublasLtMatrixLayoutCreate(&weights, input_type, k, n, k);
        if (status != CUBLAS_STATUS_SUCCESS) return status;
        status = cublasLtMatrixLayoutCreate(&input, input_type, k, m, int64_t{k} * groups);
        if (status != CUBLAS_STATUS_SUCCESS) return status;
        status = cublasLtMatrixLayoutCreate(&output, output_type, n, m, output_stride);
        if (status != CUBLAS_STATUS_SUCCESS) return status;
        if (groups > 1) {
            for (const auto& [layout, stride] : {
                     std::pair{weights, int64_t{n} * k},
                     std::pair{input, int64_t{k}}, std::pair{output, int64_t{n}}}) {
                status = cublasLtMatrixLayoutSetAttribute(
                    layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &groups, sizeof(groups));
                if (status != CUBLAS_STATUS_SUCCESS) return status;
                status = cublasLtMatrixLayoutSetAttribute(
                    layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride));
                if (status != CUBLAS_STATUS_SUCCESS) return status;
            }
        }

        cublasLtMatmulPreference_t preference;
        status = cublasLtMatmulPreferenceCreate(&preference);
        if (status != CUBLAS_STATUS_SUCCESS) return status;
        // Use a workspace-free algorithm so concurrent streams can share the plan.
        const size_t workspace_bytes = 0;
        status = cublasLtMatmulPreferenceSetAttribute(
            preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_bytes, sizeof(workspace_bytes));
        cublasLtMatmulHeuristicResult_t heuristic;
        int found = 0;
        if (status == CUBLAS_STATUS_SUCCESS) {
            status = cublasLtMatmulAlgoGetHeuristic(
                handle, operation, weights, input, output, output, preference, 1, &heuristic, &found);
        }
        cublasLtMatmulPreferenceDestroy(preference);
        if (status != CUBLAS_STATUS_SUCCESS) return status;
        if (found == 0) return CUBLAS_STATUS_NOT_SUPPORTED;
        if (heuristic.state != CUBLAS_STATUS_SUCCESS) return heuristic.state;
        algorithm = heuristic.algo;
        return CUBLAS_STATUS_SUCCESS;
    }
};

struct LegacyActivation {
    uint8_t* values = nullptr;
    uint8_t* scales = nullptr;
};

struct CublasLtContext {
    std::mutex mutex;
    cublasLtHandle_t handle = nullptr;
    std::map<std::tuple<int, int, int, int, cudaDataType_t, cudaDataType_t, int>, MatmulPlan> plans;
    LegacyActivation main_activation;
    LegacyActivation aux_activation;
};

CublasLtContext contexts[DS_RIG_GPU_COUNT];

int cublas_error(cublasStatus_t status) {
    switch (status) {
    case CUBLAS_STATUS_SUCCESS: return cudaSuccess;
    case CUBLAS_STATUS_ALLOC_FAILED: return cudaErrorMemoryAllocation;
    case CUBLAS_STATUS_INVALID_VALUE: return cudaErrorInvalidValue;
    case CUBLAS_STATUS_ARCH_MISMATCH:
    case CUBLAS_STATUS_NOT_SUPPORTED: return cudaErrorNotSupported;
    case CUBLAS_STATUS_NOT_INITIALIZED: return cudaErrorInitializationError;
    case CUBLAS_STATUS_EXECUTION_FAILED: return cudaErrorLaunchFailure;
    default: return cudaErrorUnknown;
    }
}

cudaError_t current_context(CublasLtContext*& context) {
    int ordinal;
    cudaError_t status = cudaGetDevice(&ordinal);
    if (status != cudaSuccess) return status;
    if (ordinal < 0 || ordinal >= DS_RIG_GPU_COUNT) return cudaErrorInvalidDevice;
    context = &contexts[ordinal];
    return cudaSuccess;
}

int tensor_gemm(
    const uint16_t* input, const uint16_t* weights, void* output,
    int m, int n, int k, int output_stride,
    cudaDataType_t input_type, cudaDataType_t output_type, ds_stream_t stream, int groups = 1) {
    if (m == 0 || n == 0) return cudaSuccess;
    if (m < 0 || n < 0 || k <= 0 || output_stride < n) return cudaErrorInvalidValue;
    CublasLtContext* context;
    cudaError_t error = current_context(context);
    if (error != cudaSuccess) return error;
    std::lock_guard lock(context->mutex);
    if (!context->handle) {
        const auto status = cublasLtCreate(&context->handle);
        if (status != CUBLAS_STATUS_SUCCESS) return cublas_error(status);
    }

    auto [entry, added] = context->plans.try_emplace(std::tuple{m, n, k, output_stride, input_type, output_type, groups});
    auto& plan = entry->second;
    if (added) {
        const auto status = plan.init(context->handle, m, n, k, output_stride, input_type, output_type, groups);
        if (status != CUBLAS_STATUS_SUCCESS) {
            context->plans.erase(entry);
            return cublas_error(status);
        }
    }
    const float alpha = 1.0f, beta = 0.0f;
    return cublas_error(cublasLtMatmul(
        context->handle, plan.operation, &alpha, weights, plan.weights, input, plan.input,
        &beta, output, plan.output, output, plan.output, &plan.algorithm, nullptr, 0,
        static_cast<cudaStream_t>(stream)));
}

int legacy_act_ptrs(bool auxiliary, uint8_t** out_fp8, uint8_t** out_sf) {
    CublasLtContext* context;
    cudaError_t status = current_context(context);
    if (status != cudaSuccess) return status;
    std::lock_guard lock(context->mutex);
    auto& activation = auxiliary ? context->aux_activation : context->main_activation;
    if (!activation.values) {
        status = cudaMalloc(&activation.values, 8192ULL * (auxiliary ? 8192 : 32768));
        if (status != cudaSuccess) return status;
    }
    if (!activation.scales) {
        status = cudaMalloc(&activation.scales, 16ULL * 1024 * 1024);
        if (status != cudaSuccess) return status;
    }
    *out_fp8 = activation.values;
    *out_sf = activation.scales;
    return cudaSuccess;
}

__global__ void swiglu_stacked_w13_bf16_kernel(
    const uint16_t* __restrict__ w13_out, // [M, 2 * inter_dim] where [0..inter) is gate, [inter..2*inter) is up
    const float* __restrict__ row_weight, // optional [M]
    uint16_t* __restrict__ out_bf16,      // [M, inter_dim]
    int m,
    int inter_dim,
    float swiglu_limit) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = m * inter_dim;
    if (idx >= total) return;
    int row = idx / inter_dim;
    int col = idx - row * inter_dim;
    size_t row_off = static_cast<size_t>(row) * (inter_dim * 2);
    float g = bf16_to_f32(w13_out[row_off + col]);
    float u = bf16_to_f32(w13_out[row_off + inter_dim + col]);
    if (swiglu_limit > 0.0f) {
        g = fminf(g, swiglu_limit);
        u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
    }
    float val = (g / (1.0f + expf(-g))) * u;
    if (row_weight) val *= row_weight[row];
    out_bf16[idx] = f32_to_bf16(val);
}

} // namespace

extern "C" {

int ds_cublaslt_init(void) {
    CublasLtContext* context;
    cudaError_t error = current_context(context);
    if (error != cudaSuccess) return error;
    std::lock_guard lock(context->mutex);
    if (context->handle) return cudaSuccess;
    return cublas_error(cublasLtCreate(&context->handle));
}

int ds_cublaslt_bf16_gemm_bf16(
    const uint16_t* input, const uint16_t* weights, uint16_t* output,
    int m, int n, int k, ds_stream_t stream) {
    return ds_cublaslt_bf16_gemm_bf16_strided(input, weights, output, m, n, k, n, stream);
}

int ds_cublaslt_bf16_gemm_bf16_strided(
    const uint16_t* input, const uint16_t* weights, uint16_t* output,
    int m, int n, int k, int output_stride, ds_stream_t stream) {
    return tensor_gemm(input, weights, output, m, n, k, output_stride, CUDA_R_16BF, CUDA_R_16BF, stream);
}

int ds_cublaslt_bf16_gemm_grouped(
    const uint16_t* input, const uint16_t* weights, uint16_t* output,
    int m, int n, int k, int groups, ds_stream_t stream) {
    if (groups <= 0 || groups > 8 || n > INT32_MAX / groups) return cudaErrorInvalidValue;
    return tensor_gemm(input, weights, output, m, n, k, n * groups,
                       CUDA_R_16BF, CUDA_R_16BF, stream, groups);
}

int ds_cublaslt_f16_gemm_f32(
    const uint16_t* input, const uint16_t* weights, float* output,
    int m, int n, int k, ds_stream_t stream) {
    return tensor_gemm(input, weights, output, m, n, k, n, CUDA_R_16F, CUDA_R_32F, stream);
}

int ds_cublaslt_bf16_gemm_f32(
    const uint16_t* input, const uint16_t* weights, float* output,
    int m, int n, int k, ds_stream_t stream) {
    const int status = tensor_gemm(input, weights, output, m, n, k, n, CUDA_R_16BF, CUDA_R_32F, stream);
    if (status == cudaErrorNotSupported) {
        return ds_bf16_gemm_f32(input, weights, output, m, n, k, stream);
    }
    return status;
}

int ds_cublaslt_get_main_act_ptrs(uint8_t** out_fp8, uint8_t** out_sf) {
    return legacy_act_ptrs(false, out_fp8, out_sf);
}

int ds_cublaslt_get_aux_act_ptrs(uint8_t** out_fp8, uint8_t** out_sf) {
    return legacy_act_ptrs(true, out_fp8, out_sf);
}

int ds_swiglu_stacked_bf16(
    const uint16_t* w13_out,
    uint16_t* out_bf16,
    int m,
    int inter_dim,
    float swiglu_limit,
    ds_stream_t stream) {
    int total = m * inter_dim;
    if (total <= 0) return 0;
    swiglu_stacked_w13_bf16_kernel<<<(total + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        w13_out, nullptr, out_bf16, m, inter_dim, swiglu_limit);
    return static_cast<int>(cudaGetLastError());
}

} // extern "C"
