#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void* ds_stream_t;

// Device & memory management (GB300 SM103 ATS)
int ds_cuda_init_gb300(int* out_device_id, size_t* out_free_bytes, size_t* out_total_bytes);
int ds_cuda_mem_info(size_t* out_free_bytes, size_t* out_total_bytes);
int ds_cuda_malloc(void** ptr, size_t bytes);
int ds_cuda_free(void* ptr);
int ds_cuda_malloc_uva_pinned(void** ptr, size_t bytes);
int ds_cuda_free_uva_pinned(void* ptr);
int ds_cuda_memcpy_h2d(void* dst, const void* src, size_t bytes, ds_stream_t stream);
int ds_cuda_memcpy_d2h(void* dst, const void* src, size_t bytes, ds_stream_t stream);
int ds_cuda_memcpy_d2d(void* dst, const void* src, size_t bytes, ds_stream_t stream);
int ds_cuda_memset_async(void* dst, int val, size_t bytes, ds_stream_t stream);
int ds_cuda_stream_create(ds_stream_t* out_stream);
int ds_cuda_stream_destroy(ds_stream_t stream);
int ds_cuda_stream_sync(ds_stream_t stream);
int ds_cuda_device_sync(void);
const char* ds_cuda_last_error_str(void);

// Norm / Hyper-Connections / RoPE / Engram / Embed
int ds_embed_expand_hc_bf16(
    const uint32_t* token_ids,    // [N]
    const uint16_t* embed_weight, // [vocab, D] BF16
    uint16_t* out_hc,             // [N, hc_mult, D] BF16
    int n_tokens,
    int dim,
    int hc_mult,
    ds_stream_t stream);

int ds_rmsnorm_bf16(
    const uint16_t* x,      // [N, D]
    const uint16_t* weight, // [D]
    uint16_t* y,            // [N, D]
    int n_rows,
    int dim,
    float eps,
    ds_stream_t stream);

int ds_hc_mixes_sinkhorn_bf16(
    const uint16_t* x_hc,     // [N, hc_mult * D] BF16
    const float* hc_fn,       // [mix_hc, hc_mult * D] F32
    const float* hc_scale,    // [3] F32
    const float* hc_base,     // [mix_hc] F32
    float* out_pre,           // [N, hc_mult] F32
    float* out_post,          // [N, hc_mult] F32
    float* out_comb,          // [N, hc_mult, hc_mult] F32
    int n_tokens,
    int dim,
    int hc_mult,
    int sinkhorn_iters,
    float norm_eps,
    float hc_eps,
    ds_stream_t stream);

int ds_hc_pre_bf16(
    const uint16_t* x_hc,  // [N, hc_mult, D]
    const float* pre_mix,  // [N, hc_mult]
    uint16_t* out,         // [N, D]
    int n_tokens,
    int dim,
    int hc_mult,
    ds_stream_t stream);

int ds_hc_post_bf16(
    const uint16_t* sub_out,  // [N, D]
    const uint16_t* residual, // [N, hc_mult, D]
    const float* post_mix,    // [N, hc_mult]
    const float* comb_mix,    // [N, hc_mult, hc_mult]
    uint16_t* out_hc,         // [N, hc_mult, D]
    int n_tokens,
    int dim,
    int hc_mult,
    ds_stream_t stream);

int ds_engram_gate_bf16(
    uint16_t* x_hc,           // [N, hc_mult, D] in/out
    const uint16_t* kv_proj,  // [N, (hc_mult + 1) * D] BF16
    const uint16_t* q_weight, // [hc_mult, D] BF16
    const uint16_t* k_weight, // [hc_mult, D] BF16
    int n_tokens,
    int dim,
    int hc_mult,
    float eps,
    ds_stream_t stream);

int ds_rope_bf16(
    uint16_t* x,           // [N, n_heads, head_dim] (rotates last rope_dim)
    const float* cos_sin,  // [max_pos, rope_dim] interleaved (cos, sin)
    const int32_t* pos_ids,// [N]
    int n_tokens,
    int n_heads,
    int head_dim,
    int rope_dim,
    int inverse,
    ds_stream_t stream);

// Quantized GEMV / GEMM (SM103 FP8 32x32 UE8M0 & MXFP4 1x32 UE8M0 & BF16)
int ds_fp8_block32_gemm_bf16(
    const uint16_t* a_bf16,    // [M, K] BF16
    const uint8_t* b_fp8,      // [N, K] F8_E4M3
    const uint8_t* b_scale,    // [N/32, K/32] F8_E8M0
    uint16_t* c_bf16,          // [M, N] BF16
    int m,
    int n,
    int k,
    ds_stream_t stream);

int ds_mxfp4_gemm_bf16(
    const uint16_t* a_bf16,    // [M, K] BF16
    const uint8_t* b_fp4,      // [N, K/2] packed 2x FP4 E2M1 along K (HBM or Grace C2C UVA!)
    const uint8_t* b_scale,    // [N, K/32] F8_E8M0 (HBM or Grace C2C UVA!)
    uint16_t* c_bf16,          // [M, N] BF16
    int m,
    int n,
    int k,
    ds_stream_t stream);

int ds_bf16_gemm_f32(
    const uint16_t* a_bf16, // [M, K] BF16
    const uint16_t* b_bf16, // [N, K] BF16
    float* c_f32,           // [M, N] F32
    int m,
    int n,
    int k,
    ds_stream_t stream);

int ds_grouped_wo_a_fp8_bf16(
    const uint16_t* o_bf16,    // [M, o_groups, group_in_dim] (M, 8, 4096)
    const uint8_t* wo_a_fp8,   // [o_groups * o_lora_rank, group_in_dim] (8192, 4096)
    const uint8_t* wo_a_scale, // [8192/32, 4096/32] F8_E8M0
    uint16_t* out_bf16,        // [M, o_groups * o_lora_rank] (M, 8192)
    int m,
    int o_groups,
    int o_lora_rank,
    int group_in_dim,
    ds_stream_t stream);

// Sparse MLA Attention (sliding window + compressed KV + attn_sink)
int ds_sparse_mla_attn_bf16(
    const uint16_t* q_bf16,     // [M, n_heads, head_dim]
    const uint16_t* kv_bf16,    // [kv_len, head_dim] (shared KV across heads!)
    const float* attn_sink,     // [n_heads] F32
    const int32_t* topk_idxs,   // [M, topk] (-1 for masked)
    uint16_t* o_bf16,           // [M, n_heads, head_dim]
    int m,
    int n_heads,
    int head_dim,
    int topk,
    float softmax_scale,
    ds_stream_t stream);

// MoE routing + clamped SwiGLU + weighted accumulate + argmax
int ds_moe_gate_topk(
    const float* logits_f32,  // [M, n_experts]
    const float* bias_f32,    // [n_experts]
    float* out_weights,       // [M, topk]
    int32_t* out_indices,     // [M, topk]
    int m,
    int n_experts,
    int topk,
    float route_scale,
    ds_stream_t stream);

int ds_swiglu_clamped_bf16(
    const uint16_t* gate_bf16, // [M, inter_dim]
    const uint16_t* up_bf16,   // [M, inter_dim]
    const float* row_weight,   // optional [M] F32 (NULL if unweighted)
    uint16_t* out_bf16,        // [M, inter_dim]
    int m,
    int inter_dim,
    float swiglu_limit,
    ds_stream_t stream);

int ds_bf16_add_inplace(
    uint16_t* dst,
    const uint16_t* src,
    int n_elems,
    ds_stream_t stream);

int ds_argmax_f32(
    const float* logits, // [M, vocab]
    uint32_t* out_ids,   // [M]
    int m,
    int vocab,
    ds_stream_t stream);

#ifdef __cplusplus
}
#endif
