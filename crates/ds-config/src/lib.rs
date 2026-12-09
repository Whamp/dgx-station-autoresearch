//! Exact model configuration and `server60` (4× RTX 3090 + 128 GB RAM) hardware constants for
//! `deepseek-ai/DeepSeek-V4.1-Flash-1017` running Project Maya GGUF checkpoints.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};

/// Fixed checkpoint symlink, relative to the repository root. Run commands there.
pub const DEFAULT_MODEL_DIR: &str = "models/deepseek-4.1-flash-1017";

const DFLY2_MODEL_DIR: &str = "models/deepseek-4.1-flash-dfly2";
const DFLY2_GGUF: &str = "DeepSeek-V4.1-Flash-DFly2-MXFP4-Q8_0.gguf";

/// Recovery instructions only: inference never runs a downloader or scans caches.
const MODEL_DOWNLOAD_HELP: &str = "\
Link an existing Project Maya DeepSeek-V4.1-Flash-1017 GGUF directory at ./models/deepseek-4.1-flash-1017:\n  \
ln -s /mnt/models-2tb/Maya-data/models/DeepSeek-V4.1-Flash-1017-abliterated-GGUF/Mix-128G models/deepseek-4.1-flash-1017\n\
(or point to DeepSeek-V4.1-Flash-1017-GGUF/Maya-S). Preserve valid existing links.";

/// Verified UUIDs of `server60`'s four NVIDIA `GeForce` RTX 3090 GPUs (Ampere SM 8.6, 24 GiB GDDR6X each).
pub const RTX3090_UUIDS: [&str; 4] = [
    "GPU-b7d91730-fe96-db79-403e-14436f8d5a4e", // NVML 0, PCIe 0000:01:00.0, Gen4 x16 (~26.2 GB/s)
    "GPU-6cf42ade-786c-ff00-0b29-9a57c8bea017", // NVML 1, PCIe 0000:2B:00.0, Gen4 x16
    "GPU-ba35e12d-1d29-2ad5-6c00-c08697b8639d", // NVML 2, PCIe 0000:41:00.0, Gen4 x16 (~26.2 GB/s)
    "GPU-4ac7d064-93e5-eca1-73b7-1062935863e8", // NVML 3, PCIe 0000:61:00.0, Gen4 x16 (~26.2 GB/s)
];

/// Canonical `CUDA_VISIBLE_DEVICES` string pinning all four RTX 3090 GPUs in deterministic order.
pub const CUDA_VISIBLE_DEVICES_4X3090: &str = "GPU-b7d91730-fe96-db79-403e-14436f8d5a4e,GPU-6cf42ade-786c-ff00-0b29-9a57c8bea017,GPU-ba35e12d-1d29-2ad5-6c00-c08697b8639d,GPU-4ac7d064-93e5-eca1-73b7-1062935863e8";

/// Hardware constants for this exact `server60` personal rig (4× RTX 3090 + 128 GB RAM).
pub mod hw {
    /// Ampere compute capability major version (`sm_86`).
    pub const SM_MAJOR: i32 = 8;
    /// Ampere compute capability minor version (`sm_86`).
    pub const SM_MINOR: i32 = 6;
    /// Fixed number of RTX 3090 compute GPUs on `server60`.
    pub const NUM_GPUS: usize = 4;
    /// Per-card GDDR6X VRAM capacity in MiB (24 GiB).
    pub const VRAM_PER_GPU_MIB: usize = 24_576;
    /// Per-card GDDR6X VRAM capacity in bytes.
    pub const VRAM_PER_GPU_BYTES: usize = VRAM_PER_GPU_MIB * 1024 * 1024;
    /// Aggregate GDDR6X VRAM capacity across all 4× RTX 3090s in MiB (96 GiB).
    pub const TOTAL_VRAM_MIB: usize = VRAM_PER_GPU_MIB * NUM_GPUS;
    /// Aggregate GDDR6X VRAM capacity across all 4× RTX 3090s in bytes.
    pub const TOTAL_VRAM_BYTES: usize = TOTAL_VRAM_MIB * 1024 * 1024;
    /// Per-GPU safety headroom reserved for CUDA context, cuBLASLt, and activation scratch (MiB).
    pub const VRAM_SAFETY_RESERVE_MIB: usize = 768;
    /// Per-GPU `PCIe` Gen4 link width.
    pub const PCIE_LANES: [u8; 4] = [16, 16, 16, 16];
    /// Measured per-GPU host↔device `PCIe` Gen4 bandwidth in GB/s.
    pub const PCIE_BW_GBS: [f32; 4] = [26.2, 26.3, 26.3, 26.3];
    /// AMD Ryzen Threadripper PRO 3945WX physical cores (Zen 2, 1 NUMA node, slow microcode `pdep`).
    pub const CPU_CORES: usize = 12;
    /// AMD Ryzen Threadripper PRO 3945WX hardware threads.
    pub const CPU_THREADS: usize = 24;
    /// Usable Linux DDR4 system RAM on `server60` (~123 GiB out of 128 GB physical, 0 swap).
    pub const HOST_RAM_GIB: usize = 123;
    /// Default target per-request context matching Project Maya's live 512K `DeepSeek` config.
    pub const DEFAULT_CONTEXT_TOKENS: usize = 524_288;
    /// Full native per-request context capacity (1,048,576 tokens, matching Project Maya 1M configs).
    pub const MAX_CONTEXT_TOKENS: usize = 1_048_576;
    /// Four full-context slots reserve 12.5 GiB of native BF16 KV payload.
    pub const DEFAULT_CONCURRENT_SLOTS: usize = 4;
    /// Maximum active slots when explicitly requested.
    pub const MAX_CONCURRENT_SLOTS: usize = 8;
    /// Conservative hot-expert count for the static Mix-128G weight estimate.
    /// Live residency uses each device's remaining budget after reserving scratch.
    pub const DEFAULT_HOT_EXPERTS_PER_LAYER: usize = 240;
    /// Backbone layer ranges, ten layers per device.
    pub const PIPELINE_LAYER_RANGES: [(usize, usize); NUM_GPUS] =
        [(0, 10), (10, 20), (20, 30), (30, 40)];

    /// Device ordinals for the three `DSpark` draft stages in execution order.
    pub const DSPARK_STAGE_GPUS: [usize; super::ds41::NUM_MTP_LAYERS] = [0, 1, 2];

    /// Device ordinals for the three `DFly2` draft stages in execution order.
    pub const DFLY2_STAGE_GPUS: [usize; 3] = [0, 1, 2];

    /// Return the owning RTX 3090 ordinal (`0..4`) for backbone layer `layer_id`.
    #[inline]
    pub const fn layer_gpu_index(layer_id: usize) -> usize {
        if layer_id < PIPELINE_LAYER_RANGES[0].1 {
            0
        } else if layer_id < PIPELINE_LAYER_RANGES[1].1 {
            1
        } else if layer_id < PIPELINE_LAYER_RANGES[2].1 {
            2
        } else {
            3
        }
    }
}

/// Compile-time exact architecture constants for DeepSeek-V4.1-Flash-1017.
pub mod ds41 {
    /// Token vocabulary size of the embedding table and LM head.
    pub const VOCAB_SIZE: usize = 129_280;
    /// Residual stream (model) width.
    pub const HIDDEN_SIZE: usize = 5_120;
    /// Intermediate width of each routed or shared expert FFN.
    pub const MOE_INTERMEDIATE_SIZE: usize = 2_304;
    /// Number of backbone transformer layers.
    pub const NUM_HIDDEN_LAYERS: usize = 40;
    /// Number of `DSpark` multi-token-prediction draft layers.
    pub const NUM_MTP_LAYERS: usize = 3;
    /// Attention heads per layer.
    pub const NUM_ATTENTION_HEADS: usize = 64;
    /// Width of one attention head.
    pub const HEAD_DIM: usize = 512;
    /// Part of each query/key head that carries rotary position encoding.
    pub const QK_ROPE_HEAD_DIM: usize = 64;
    /// Rank of the low-rank query projection.
    pub const Q_LORA_RANK: usize = 1_280;
    /// Rank of each group of the low-rank output projection.
    pub const O_LORA_RANK: usize = 1_024;
    /// Number of head groups in the low-rank output projection.
    pub const O_GROUPS: usize = 8;
    /// Sliding attention window in tokens.
    pub const SLIDING_WINDOW: usize = 128;
    /// Clamp limit applied inside the `SwiGLU` expert activation.
    pub const SWIGLU_LIMIT: f32 = 10.0;
    /// Epsilon of the backbone RMS norms.
    pub const RMS_NORM_EPS: f32 = 1e-20;
    /// Routed experts per `MoE` layer.
    pub const N_ROUTED_EXPERTS: usize = 384;
    /// Always-active shared experts per `MoE` layer.
    pub const N_SHARED_EXPERTS: usize = 1;
    /// Routed experts selected per token.
    pub const NUM_EXPERTS_PER_TOK: usize = 6;
    /// Scale applied to the combined routed-expert output.
    pub const ROUTED_SCALING_FACTOR: f32 = 1.5;
    /// Hyper-connection multiplier: residual streams carried per token.
    pub const HC_MULT: usize = 4;
    /// Sinkhorn iterations used to normalize the hyper-connection mixing matrix.
    pub const HC_SINKHORN_ITERS: usize = 20;
    /// Epsilon used by the hyper-connection normalization.
    pub const HC_EPS: f32 = 1e-6;
    /// Hyper-connection mixing coefficients per token: `(2 + HC_MULT) * HC_MULT`.
    pub const MIX_HC: usize = (2 + HC_MULT) * HC_MULT; // 24

    /// Elements per scale block of FP8 weights.
    pub const FP8_BLOCK_SIZE: usize = 32;
    /// Elements per scale block of FP4 (MXFP4) weights.
    pub const FP4_BLOCK_SIZE: usize = 32;
    /// Elements per scale block of FP4 compressed-KV data.
    pub const COMPRESSED_KV_FP4_BLOCK_SIZE: usize = 16;

    /// Layers that own the four compressed MLA KV caches.
    pub const KV_SOURCE_LAYER_IDS: [usize; 4] = [2, 8, 14, 20];
    /// Layers that own the eight Lightning Indexer key projections.
    pub const INDEX_SOURCE_LAYER_IDS: [usize; 8] = [2, 8, 14, 20, 24, 28, 32, 36];
    /// Lightning Indexer heads.
    pub const INDEX_N_HEADS: usize = 32;
    /// Width of one Lightning Indexer head.
    pub const INDEX_HEAD_DIM: usize = 128;
    /// Positions kept by the Lightning Indexer top-k selection.
    pub const INDEX_TOPK: usize = 512;
    /// Layer that produces the candidate block list used by later layers.
    pub const CANDIDATE_SOURCE_LAYER_ID: usize = 20;
    /// Candidate blocks kept per row by the candidate selection.
    pub const CANDIDATE_TOPK_BLOCKS: usize = 2_048;
    /// Compressed positions per candidate block.
    pub const CANDIDATE_BLOCK_SIZE: usize = 8;

    /// Layers that have an Engram lookup table.
    pub const ENGRAM_LAYER_IDS: [usize; 2] = [1, 14];
    /// Rows in each Engram table, in `ENGRAM_LAYER_IDS` order.
    pub const ENGRAM_NUM_EMBEDDINGS: [usize; 2] = [384_006_168, 384_016_682];
    /// Largest n-gram hashed by Engram.
    pub const ENGRAM_MAX_NGRAM_SIZE: usize = 4;
    /// Base Engram hash vocabulary size from the checkpoint.
    pub const ENGRAM_VOCAB_SIZE: usize = 16_000_000;
    /// Engram hash heads per n-gram size.
    pub const ENGRAM_N_HEADS: usize = 8;
    /// Width of one Engram embedding row.
    pub const ENGRAM_HEAD_DIM: usize = 256;
    /// Token id used to pad Engram n-gram windows.
    pub const ENGRAM_PAD_TOKEN_ID: u32 = 2;
    /// Size of the normalized (compressed) token vocabulary Engram hashes.
    pub const ENGRAM_COMPRESSED_VOCAB_SIZE: usize = 99_092;
    /// Engram hash columns per token: one per head for each n-gram size from 2 up.
    pub const ENGRAM_HASH_COLS: usize = (ENGRAM_MAX_NGRAM_SIZE - 1) * ENGRAM_N_HEADS; // 24

    /// Tokens drafted per `DSpark` block.
    pub const DSPARK_BLOCK_SIZE: usize = 5;
    /// `DSpark` noise token id from the checkpoint metadata.
    pub const DSPARK_NOISE_TOKEN_ID: u32 = 128_799;
    /// Backbone layers whose hidden states feed the `DSpark` drafter.
    pub const DSPARK_TARGET_LAYER_IDS: [usize; 3] = [37, 38, 39];
    /// Rank of the `DSpark` Markov bigram head.
    pub const DSPARK_MARKOV_RANK: usize = 256;
    /// Routed experts per `DSpark` draft layer.
    pub const DSPARK_N_ROUTED_EXPERTS: usize = 128;
    /// Routed experts selected per token in `DSpark` draft layers.
    pub const DSPARK_NUM_EXPERTS_PER_TOK: usize = 3;

    // Native DeepSeek-V4.1 ViT + 3x3 Aligner vision encoder
    /// Vision encoder transformer layers.
    pub const VISION_NUM_LAYERS: usize = 32;
    /// Vision encoder hidden width.
    pub const VISION_HIDDEN_SIZE: usize = 1024;
    /// Vision encoder attention heads.
    pub const VISION_NUM_HEADS: usize = 16;
    /// Width of one vision encoder attention head.
    pub const VISION_HEAD_DIM: usize = 64;
    /// Vision encoder MLP intermediate width.
    pub const VISION_INTERMEDIATE_SIZE: usize = 2816;
    /// Vision patch edge length in pixels.
    pub const VISION_PATCH_SIZE: usize = 14;
    /// Values per flattened RGB patch.
    pub const VISION_PATCH_DIM: usize = 3 * VISION_PATCH_SIZE * VISION_PATCH_SIZE; // 588
    /// Rotary embedding base of the vision encoder.
    pub const VISION_ROPE_THETA: f32 = 10_000.0;
    /// Patch-grid downsampling factor (per side) of the vision aligner.
    pub const VISION_DOWNSAMPLE_RATIO: usize = 3;
    /// Input width of the vision aligner after downsampling.
    pub const VISION_ALIGNER_IN_DIM: usize =
        VISION_HIDDEN_SIZE * VISION_DOWNSAMPLE_RATIO * VISION_DOWNSAMPLE_RATIO; // 9216
    /// Maximum image tokens produced for one image.
    pub const VISION_MAX_IMAGE_TOKENS: usize = 1024;
    /// Minimum pixel count an image is resized to (544 x 544).
    pub const VISION_MIN_PIXELS: usize = 295_936; // 544 * 544
    /// Epsilon of the vision encoder RMS norms.
    pub const VISION_RMS_NORM_EPS: f32 = 1e-6;

    /// Beginning-of-sequence token id.
    pub const BOS_TOKEN_ID: u32 = 0;
    /// End-of-sequence token id.
    pub const EOS_TOKEN_ID: u32 = 1;
    /// Padding token id.
    pub const PAD_TOKEN_ID: u32 = 2;
    /// System role marker token id.
    pub const SYSTEM_TOKEN_ID: u32 = 128_799;
    /// User role marker token id.
    pub const USER_TOKEN_ID: u32 = 128_803;
    /// Assistant role marker token id.
    pub const ASSISTANT_TOKEN_ID: u32 = 128_804;
    /// `<think>` token id.
    pub const THINK_START_TOKEN_ID: u32 = 128_821;
    /// `</think>` token id.
    pub const THINK_END_TOKEN_ID: u32 = 128_822;
    /// DSML tool-call marker token id.
    pub const DSML_TOKEN_ID: u32 = 128_825;
    /// Image placeholder token id.
    pub const IMAGE_TOKEN_ID: u32 = 129_264;
}

/// Top-level model configuration loaded from Project Maya's `maya-ds4/ds4.txt` or `config.json`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ModelConfig {
    /// Checkpoint `model_type` string.
    pub model_type: String,
    /// Beginning-of-sequence token id.
    pub bos_token_id: u32,
    /// End-of-sequence token id.
    pub eos_token_id: u32,
    /// Padding token id.
    pub pad_token_id: u32,
    #[serde(default)]
    /// Image placeholder token id, if the checkpoint has one.
    pub image_token_id: Option<u32>,
    /// Checkpoint quantization metadata.
    pub quantization_config: QuantizationConfig,
    /// Text backbone configuration.
    pub text_config: TextConfig,
}

/// Quantization metadata for the checkpoint.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct QuantizationConfig {
    /// Quantization method name (for example `gguf`).
    pub quant_method: String,
    /// Activation precision scheme.
    pub activation_scheme: String,
    /// Weight quantization block shape.
    pub weight_block_size: [usize; 2],
    /// Quantization scale format name.
    pub scale_fmt: String,
    /// Routed-expert weight data type, if different from the dense weights.
    pub expert_dtype: Option<String>,
}

/// `YaRN` `RoPE` scaling parameters for 1M context.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct RopeScalingConfig {
    /// Scaling type (for example `yarn`).
    pub rope_type: String,
    /// Context extension factor.
    pub factor: f32,
    /// `YaRN` fast-rotation boundary.
    pub beta_fast: f32,
    /// `YaRN` slow-rotation boundary.
    pub beta_slow: f32,
    /// Context length the base model was trained with.
    pub original_max_position_embeddings: usize,
}

/// DeepSeek-V4.1 text backbone configuration.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TextConfig {
    /// Token vocabulary size of the embedding table and LM head. See [`ds41::VOCAB_SIZE`].
    pub vocab_size: usize,
    /// Residual stream (model) width. See [`ds41::HIDDEN_SIZE`].
    pub hidden_size: usize,
    /// Intermediate width of each routed or shared expert FFN. See [`ds41::MOE_INTERMEDIATE_SIZE`].
    pub moe_intermediate_size: usize,
    /// Number of backbone transformer layers. See [`ds41::NUM_HIDDEN_LAYERS`].
    pub num_hidden_layers: usize,
    /// Attention heads per layer. See [`ds41::NUM_ATTENTION_HEADS`].
    pub num_attention_heads: usize,
    /// Key/value heads per layer (equal to the attention heads for this model).
    pub num_key_value_heads: usize,
    /// Width of one attention head. See [`ds41::HEAD_DIM`].
    pub head_dim: usize,
    /// Part of each query/key head that carries rotary position encoding. See [`ds41::QK_ROPE_HEAD_DIM`].
    pub qk_rope_head_dim: usize,
    /// Rank of the low-rank query projection. See [`ds41::Q_LORA_RANK`].
    pub q_lora_rank: usize,
    /// Rank of each group of the low-rank output projection. See [`ds41::O_LORA_RANK`].
    pub o_lora_rank: usize,
    /// Number of head groups in the low-rank output projection. See [`ds41::O_GROUPS`].
    pub o_groups: usize,
    /// Clamp limit applied inside the `SwiGLU` expert activation. See [`ds41::SWIGLU_LIMIT`].
    pub swiglu_limit: f32,
    /// Epsilon of the backbone RMS norms. See [`ds41::RMS_NORM_EPS`].
    pub rms_norm_eps: f32,
    /// Maximum supported position (context length).
    pub max_position_embeddings: usize,
    /// Rotary embedding base of the sliding-window attention.
    pub rope_theta: f32,
    /// `YaRN` rotary scaling parameters.
    pub rope_scaling: RopeScalingConfig,
    /// Routed experts per `MoE` layer. See [`ds41::N_ROUTED_EXPERTS`].
    pub n_routed_experts: usize,
    /// Always-active shared experts per `MoE` layer. See [`ds41::N_SHARED_EXPERTS`].
    pub n_shared_experts: usize,
    /// Routed experts selected per token. See [`ds41::NUM_EXPERTS_PER_TOK`].
    pub num_experts_per_tok: usize,
    /// Router scoring function name (for example `sigmoid`).
    pub scoring_func: String,
    /// Whether the selected routing weights are renormalized to sum to one.
    pub norm_topk_prob: bool,
    /// Scale applied to the combined routed-expert output. See [`ds41::ROUTED_SCALING_FACTOR`].
    pub routed_scaling_factor: f32,
    /// Sliding attention window in tokens. See [`ds41::SLIDING_WINDOW`].
    pub sliding_window: usize,
    /// Per-layer KV compression ratio (`0`, `1` or `2`), indexed by layer id.
    pub compress_ratios: Vec<usize>,
    /// Rotary embedding base of the compressed KV attention.
    pub compress_rope_theta: f32,
    /// Layers that own the four compressed MLA KV caches. See [`ds41::KV_SOURCE_LAYER_IDS`].
    pub kv_source_layer_ids: Vec<usize>,
    /// Layers that own the eight Lightning Indexer key projections. See [`ds41::INDEX_SOURCE_LAYER_IDS`].
    pub index_source_layer_ids: Vec<usize>,
    /// Lightning Indexer heads. See [`ds41::INDEX_N_HEADS`].
    pub index_n_heads: usize,
    /// Width of one Lightning Indexer head. See [`ds41::INDEX_HEAD_DIM`].
    pub index_head_dim: usize,
    /// Positions kept by the Lightning Indexer top-k selection. See [`ds41::INDEX_TOPK`].
    pub index_topk: usize,
    /// Layer that produces the candidate block list used by later layers. See [`ds41::CANDIDATE_SOURCE_LAYER_ID`].
    pub candidate_source_layer_id: usize,
    /// Candidate blocks kept per row by the candidate selection. See [`ds41::CANDIDATE_TOPK_BLOCKS`].
    pub candidate_topk_blocks: usize,
    /// Compressed positions per candidate block. See [`ds41::CANDIDATE_BLOCK_SIZE`].
    pub candidate_block_size: usize,
    /// Hyper-connection multiplier: residual streams carried per token. See [`ds41::HC_MULT`].
    pub hc_mult: usize,
    /// Sinkhorn iterations used to normalize the hyper-connection mixing matrix. See [`ds41::HC_SINKHORN_ITERS`].
    pub hc_sinkhorn_iters: usize,
    /// Epsilon used by the hyper-connection normalization. See [`ds41::HC_EPS`].
    pub hc_eps: f32,
    /// Layers that have an Engram lookup table. See [`ds41::ENGRAM_LAYER_IDS`].
    pub engram_layer_ids: Vec<usize>,
    /// Rows in each Engram table, in `ENGRAM_LAYER_IDS` order. See [`ds41::ENGRAM_NUM_EMBEDDINGS`].
    pub engram_num_embeddings: Vec<usize>,
    /// Largest n-gram hashed by Engram. See [`ds41::ENGRAM_MAX_NGRAM_SIZE`].
    pub engram_max_ngram_size: usize,
    /// Base Engram hash vocabulary size from the checkpoint. See [`ds41::ENGRAM_VOCAB_SIZE`].
    pub engram_vocab_size: usize,
    /// Engram hash heads per n-gram size. See [`ds41::ENGRAM_N_HEADS`].
    pub engram_n_heads: usize,
    /// Width of one Engram embedding row. See [`ds41::ENGRAM_HEAD_DIM`].
    pub engram_head_dim: usize,
    /// Token id used to pad Engram n-gram windows. See [`ds41::ENGRAM_PAD_TOKEN_ID`].
    pub engram_pad_token_id: u32,
    /// Size of the normalized (compressed) token vocabulary Engram hashes. See [`ds41::ENGRAM_COMPRESSED_VOCAB_SIZE`].
    pub engram_compressed_vocab_size: usize,
    /// Number of `DSpark` multi-token-prediction draft layers. See [`ds41::NUM_MTP_LAYERS`].
    pub num_nextn_predict_layers: usize,
    /// Tokens drafted per `DSpark` block. See [`ds41::DSPARK_BLOCK_SIZE`].
    pub dspark_block_size: usize,
    /// `DSpark` noise token id from the checkpoint metadata. See [`ds41::DSPARK_NOISE_TOKEN_ID`].
    pub dspark_noise_token_id: u32,
    /// Backbone layers whose hidden states feed the `DSpark` drafter. See [`ds41::DSPARK_TARGET_LAYER_IDS`].
    pub dspark_target_layer_ids: Vec<usize>,
    /// Rank of the `DSpark` Markov bigram head. See [`ds41::DSPARK_MARKOV_RANK`].
    pub dspark_markov_rank: usize,
    /// Routed experts per `DSpark` draft layer. See [`ds41::DSPARK_N_ROUTED_EXPERTS`].
    pub dspark_n_routed_experts: usize,
    /// Routed experts selected per token in `DSpark` draft layers. See [`ds41::DSPARK_NUM_EXPERTS_PER_TOK`].
    pub dspark_num_experts_per_tok: usize,
}

impl ModelConfig {
    /// Exact default configuration for `deepseek-ai/DeepSeek-V4.1-Flash-1017` GGUF checkpoints.
    pub fn deepseek_v41_gguf_default() -> Self {
        let mut compress_ratios = vec![0, 0];
        compress_ratios.extend(std::iter::repeat_n(2, 18));
        compress_ratios.extend(std::iter::repeat_n(1, 20));
        Self {
            model_type: "deepseek_v41".to_string(),
            bos_token_id: ds41::BOS_TOKEN_ID,
            eos_token_id: ds41::EOS_TOKEN_ID,
            pad_token_id: ds41::PAD_TOKEN_ID,
            image_token_id: Some(ds41::IMAGE_TOKEN_ID),
            quantization_config: QuantizationConfig {
                quant_method: "gguf".to_string(),
                activation_scheme: "bf16".to_string(),
                weight_block_size: [1, 256],
                scale_fmt: "gguf_mixed".to_string(),
                expert_dtype: Some("gguf_iq".to_string()),
            },
            text_config: TextConfig {
                vocab_size: ds41::VOCAB_SIZE,
                hidden_size: ds41::HIDDEN_SIZE,
                moe_intermediate_size: ds41::MOE_INTERMEDIATE_SIZE,
                num_hidden_layers: ds41::NUM_HIDDEN_LAYERS,
                num_attention_heads: ds41::NUM_ATTENTION_HEADS,
                num_key_value_heads: ds41::NUM_ATTENTION_HEADS,
                head_dim: ds41::HEAD_DIM,
                qk_rope_head_dim: ds41::QK_ROPE_HEAD_DIM,
                q_lora_rank: ds41::Q_LORA_RANK,
                o_lora_rank: ds41::O_LORA_RANK,
                o_groups: ds41::O_GROUPS,
                swiglu_limit: ds41::SWIGLU_LIMIT,
                rms_norm_eps: ds41::RMS_NORM_EPS,
                max_position_embeddings: hw::MAX_CONTEXT_TOKENS,
                rope_theta: 10_000.0,
                rope_scaling: RopeScalingConfig {
                    rope_type: "yarn".to_string(),
                    factor: 16.0,
                    beta_fast: 32.0,
                    beta_slow: 1.0,
                    original_max_position_embeddings: 65_536,
                },
                n_routed_experts: ds41::N_ROUTED_EXPERTS,
                n_shared_experts: ds41::N_SHARED_EXPERTS,
                num_experts_per_tok: ds41::NUM_EXPERTS_PER_TOK,
                scoring_func: "sigmoid".to_string(),
                norm_topk_prob: true,
                routed_scaling_factor: ds41::ROUTED_SCALING_FACTOR,
                sliding_window: ds41::SLIDING_WINDOW,
                compress_ratios,
                compress_rope_theta: 160_000.0,
                kv_source_layer_ids: ds41::KV_SOURCE_LAYER_IDS.to_vec(),
                index_source_layer_ids: ds41::INDEX_SOURCE_LAYER_IDS.to_vec(),
                index_n_heads: ds41::INDEX_N_HEADS,
                index_head_dim: ds41::INDEX_HEAD_DIM,
                index_topk: ds41::INDEX_TOPK,
                candidate_source_layer_id: ds41::CANDIDATE_SOURCE_LAYER_ID,
                candidate_topk_blocks: ds41::CANDIDATE_TOPK_BLOCKS,
                candidate_block_size: ds41::CANDIDATE_BLOCK_SIZE,
                hc_mult: ds41::HC_MULT,
                hc_sinkhorn_iters: ds41::HC_SINKHORN_ITERS,
                hc_eps: ds41::HC_EPS,
                engram_layer_ids: ds41::ENGRAM_LAYER_IDS.to_vec(),
                engram_num_embeddings: ds41::ENGRAM_NUM_EMBEDDINGS.to_vec(),
                engram_max_ngram_size: ds41::ENGRAM_MAX_NGRAM_SIZE,
                engram_vocab_size: ds41::ENGRAM_VOCAB_SIZE,
                engram_n_heads: ds41::ENGRAM_N_HEADS,
                engram_head_dim: ds41::ENGRAM_HEAD_DIM,
                engram_pad_token_id: ds41::ENGRAM_PAD_TOKEN_ID,
                engram_compressed_vocab_size: ds41::ENGRAM_COMPRESSED_VOCAB_SIZE,
                num_nextn_predict_layers: ds41::NUM_MTP_LAYERS,
                dspark_block_size: ds41::DSPARK_BLOCK_SIZE,
                dspark_noise_token_id: ds41::DSPARK_NOISE_TOKEN_ID,
                dspark_target_layer_ids: ds41::DSPARK_TARGET_LAYER_IDS.to_vec(),
                dspark_markov_rank: ds41::DSPARK_MARKOV_RANK,
                dspark_n_routed_experts: ds41::DSPARK_N_ROUTED_EXPERTS,
                dspark_num_experts_per_tok: ds41::DSPARK_NUM_EXPERTS_PER_TOK,
            },
        }
    }

    /// Load model configuration from Project Maya's `maya-ds4/ds4.txt`, a `ds4.txt` directly in
    /// `model_dir`, or a standard `config.json`.
    ///
    /// # Errors
    /// Returns an error if no recognized metadata file is present or if parsing fails.
    pub fn load_from_dir(model_dir: impl AsRef<Path>) -> Result<Self> {
        let dir = model_dir.as_ref();
        let maya_ds4_txt = dir.join("maya-ds4").join("ds4.txt");
        if maya_ds4_txt.is_file() {
            return Self::load_from_maya_ds4_txt(&maya_ds4_txt);
        }
        let direct_ds4_txt = dir.join("ds4.txt");
        if direct_ds4_txt.is_file() {
            return Self::load_from_maya_ds4_txt(&direct_ds4_txt);
        }
        let config_json = dir.join("config.json");
        if config_json.is_file() {
            let raw = fs::read_to_string(&config_json)
                .with_context(|| format!("failed to read {}", config_json.display()))?;
            let cfg: Self = serde_json::from_str(&raw)
                .with_context(|| format!("failed to parse {}", config_json.display()))?;
            return Ok(cfg);
        }
        // Raw GGUF shard directory without companion ds4.txt: verify at least one .gguf exists.
        if has_gguf_files(dir)? {
            return Ok(Self::deepseek_v41_gguf_default());
        }
        bail!(
            "no recognized checkpoint metadata (maya-ds4/ds4.txt, config.json, or *.gguf) in {}",
            dir.display()
        )
    }

    /// Parse Project Maya's whitespace-delimited `ds4.txt` metadata file.
    ///
    /// # Errors
    /// Returns an error if the file cannot be read or contains malformed numeric values.
    pub fn load_from_maya_ds4_txt(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("failed to read {}", path.display()))?;
        let ds4 = Ds4Txt::parse(&raw, path);
        let mut cfg = Self::deepseek_v41_gguf_default();
        let tc = &mut cfg.text_config;

        ds4.usize("vocab_size", &mut tc.vocab_size)?;
        ds4.usize("hidden_size", &mut tc.hidden_size)?;
        ds4.usize("num_hidden_layers", &mut tc.num_hidden_layers)?;
        ds4.usize("num_attention_heads", &mut tc.num_attention_heads)?;
        tc.num_key_value_heads = tc.num_attention_heads;
        ds4.usize("head_dim", &mut tc.head_dim)?;
        ds4.usize("qk_rope_head_dim", &mut tc.qk_rope_head_dim)?;
        ds4.usize("q_lora_rank", &mut tc.q_lora_rank)?;
        ds4.usize("o_lora_rank", &mut tc.o_lora_rank)?;
        ds4.usize("o_groups", &mut tc.o_groups)?;
        ds4.usize("n_routed_experts", &mut tc.n_routed_experts)?;
        ds4.usize("num_experts_per_tok", &mut tc.num_experts_per_tok)?;
        ds4.usize("moe_intermediate_size", &mut tc.moe_intermediate_size)?;
        ds4.usize("sliding_window", &mut tc.sliding_window)?;
        ds4.usize("hc_mult", &mut tc.hc_mult)?;
        ds4.usize("hc_sinkhorn_iters", &mut tc.hc_sinkhorn_iters)?;
        ds4.float("hc_eps", &mut tc.hc_eps)?;
        ds4.usize("index_n_heads", &mut tc.index_n_heads)?;
        ds4.usize("index_head_dim", &mut tc.index_head_dim)?;
        ds4.usize("index_topk", &mut tc.index_topk)?;
        ds4.usize("candidate_source_layer_id", &mut tc.candidate_source_layer_id)?;
        ds4.usize("candidate_topk_blocks", &mut tc.candidate_topk_blocks)?;
        ds4.usize("candidate_block_size", &mut tc.candidate_block_size)?;
        let rope = &mut tc.rope_scaling;
        ds4.usize(
            "rope_scaling.original_max_position_embeddings",
            &mut rope.original_max_position_embeddings,
        )?;
        ds4.float("rope_scaling.factor", &mut rope.factor)?;
        ds4.float("rope_scaling.beta_fast", &mut rope.beta_fast)?;
        ds4.float("rope_scaling.beta_slow", &mut rope.beta_slow)?;
        ds4.u32("eos_token_id", &mut cfg.eos_token_id)?;
        ds4.float("rms_norm_eps", &mut tc.rms_norm_eps)?;
        ds4.float("routed_scaling_factor", &mut tc.routed_scaling_factor)?;
        ds4.float("swiglu_limit", &mut tc.swiglu_limit)?;
        ds4.float("rope_theta", &mut tc.rope_theta)?;
        ds4.float("compress_rope_theta", &mut tc.compress_rope_theta)?;
        ds4.csv_usize("compress_ratios", &mut tc.compress_ratios)?;
        ds4.csv_usize("kv_source_layer_ids", &mut tc.kv_source_layer_ids)?;
        ds4.csv_usize("index_source_layer_ids", &mut tc.index_source_layer_ids)?;
        ds4.csv_usize("engram_layer_ids", &mut tc.engram_layer_ids)?;
        ds4.usize("max_position_embeddings", &mut tc.max_position_embeddings)?;
        ds4.usize("dspark_block_size", &mut tc.dspark_block_size)?;
        ds4.u32("dspark_noise_token_id", &mut tc.dspark_noise_token_id)?;
        ds4.usize("dspark_markov_rank", &mut tc.dspark_markov_rank)?;
        ds4.usize("dspark_n_routed_experts", &mut tc.dspark_n_routed_experts)?;
        ds4.usize("dspark_num_experts_per_tok", &mut tc.dspark_num_experts_per_tok)?;
        ds4.csv_usize("dspark_target_layer_ids", &mut tc.dspark_target_layer_ids)?;
        if let Some(v) = ds4.kv.get("image_token_id") {
            cfg.image_token_id = Some(v.parse::<u32>().with_context(|| {
                format!("invalid u32 for image_token_id={v} in {}", path.display())
            })?);
        }
        Ok(cfg)
    }

    /// True if `layer_id` owns one of the four compressed MLA KV caches.
    pub fn is_kv_source(&self, layer_id: usize) -> bool {
        layer_id < self.text_config.num_hidden_layers
            && self.text_config.kv_source_layer_ids.contains(&layer_id)
    }

    /// True if `layer_id` owns one of the eight Lightning Indexer key projections.
    pub fn is_index_source(&self, layer_id: usize) -> bool {
        layer_id < self.text_config.num_hidden_layers
            && self.text_config.index_source_layer_ids.contains(&layer_id)
    }

    /// Returns the Engram index (`0` or `1`) if `layer_id` has an Engram table.
    pub fn is_engram_layer(&self, layer_id: usize) -> Option<usize> {
        self.text_config
            .engram_layer_ids
            .iter()
            .position(|&id| id == layer_id)
    }

    /// KV compression ratio (`0`, `1`, or `2`) for `layer_id`.
    pub fn compress_ratio(&self, layer_id: usize) -> usize {
        self.text_config
            .compress_ratios
            .get(layer_id)
            .copied()
            .unwrap_or(0)
    }
}

/// Parsed `key value` pairs of a `ds4.txt` file, with the file path for error messages.
struct Ds4Txt<'a> {
    kv: BTreeMap<&'a str, &'a str>,
    path: &'a Path,
}

impl<'a> Ds4Txt<'a> {
    /// Collect whitespace-separated `key value` lines, skipping blank lines and `#` comments.
    fn parse(raw: &'a str, path: &'a Path) -> Self {
        let mut kv: BTreeMap<&str, &str> = BTreeMap::new();
        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            if let Some((k, v)) = trimmed.split_once(char::is_whitespace) {
                kv.insert(k.trim(), v.trim());
            }
        }
        Self { kv, path }
    }

    /// Overwrite `dst` with the `usize` value of `key`, if present.
    fn usize(&self, key: &str, dst: &mut usize) -> Result<()> {
        if let Some(v) = self.kv.get(key) {
            *dst = v.parse::<usize>().with_context(|| {
                format!("invalid usize for {key}={v} in {}", self.path.display())
            })?;
        }
        Ok(())
    }

    /// Overwrite `dst` with the `u32` value of `key`, if present.
    fn u32(&self, key: &str, dst: &mut u32) -> Result<()> {
        if let Some(v) = self.kv.get(key) {
            *dst = v.parse::<u32>().with_context(|| {
                format!("invalid u32 for {key}={v} in {}", self.path.display())
            })?;
        }
        Ok(())
    }

    /// Overwrite `dst` with the `f32` value of `key`, if present.
    fn float(&self, key: &str, dst: &mut f32) -> Result<()> {
        if let Some(v) = self.kv.get(key) {
            *dst = v.parse::<f32>().with_context(|| {
                format!("invalid f32 for {key}={v} in {}", self.path.display())
            })?;
        }
        Ok(())
    }

    /// Overwrite `dst` with the comma-separated `usize` list of `key`, if present.
    fn csv_usize(&self, key: &str, dst: &mut Vec<usize>) -> Result<()> {
        if let Some(v) = self.kv.get(key) {
            let mut out = Vec::new();
            for part in v.split(',').filter(|s| !s.is_empty()) {
                out.push(part.trim().parse::<usize>().with_context(|| {
                    format!(
                        "invalid list item '{part}' for {key} in {}",
                        self.path.display()
                    )
                })?);
            }
            *dst = out;
        }
        Ok(())
    }
}

/// Optional Hugging Face safetensors index (retained only for legacy reference tooling).
#[derive(Debug, Clone, Deserialize)]
pub struct SafetensorsIndex {
    /// Map from tensor name to the safetensors shard file that holds it.
    pub weight_map: BTreeMap<String, String>,
}

impl SafetensorsIndex {
    /// Load `model.safetensors.index.json` if present.
    ///
    /// # Errors
    /// Returns an error if the index file cannot be read or parsed.
    pub fn load_from_dir(model_dir: impl AsRef<Path>) -> Result<Self> {
        let path = model_dir.as_ref().join("model.safetensors.index.json");
        let raw = fs::read_to_string(&path)
            .with_context(|| format!("failed to read {}", path.display()))?;
        let idx: Self = serde_json::from_str(&raw)
            .with_context(|| format!("failed to parse {}", path.display()))?;
        Ok(idx)
    }

    /// Deduplicated sorted shard file names.
    pub fn shard_files(&self) -> Vec<String> {
        let mut set: Vec<String> = self.weight_map.values().cloned().collect();
        set.sort();
        set.dedup();
        set
    }
}

fn has_gguf_files(dir: &Path) -> Result<bool> {
    let entries = fs::read_dir(dir)
        .with_context(|| format!("failed to read model directory {}", dir.display()))?;
    for entry in entries {
        let path = entry?.path();
        if path.extension().and_then(|e| e.to_str()) == Some("gguf") {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Resolve `tokenizer.json` inside a Project Maya GGUF directory (`maya-ds4/tokenizer/tokenizer.json`,
/// `tokenizer/tokenizer.json`, or `tokenizer.json`).
///
/// # Errors
/// Returns an error if no `tokenizer.json` is found inside `model_dir`.
pub fn resolve_tokenizer_path(model_dir: impl AsRef<Path>) -> Result<PathBuf> {
    let dir = model_dir.as_ref();
    let candidates = [
        dir.join("maya-ds4").join("tokenizer").join("tokenizer.json"),
        dir.join("tokenizer").join("tokenizer.json"),
        dir.join("tokenizer.json"),
    ];
    for path in &candidates {
        if path.is_file() {
            return Ok(path.clone());
        }
    }
    bail!(
        "missing tokenizer.json under {} (checked maya-ds4/tokenizer/tokenizer.json, tokenizer/tokenizer.json, tokenizer.json)",
        dir.display()
    )
}

/// No environment overrides, cache discovery, or automatic downloads.
pub fn default_model_dir() -> PathBuf {
    PathBuf::from(DEFAULT_MODEL_DIR)
}

/// Validate the fixed entry before any local tokenizer or GPU initialization.
/// Keep the symlink path so all model files are opened through the same entry.
///
/// # Errors
/// Returns an error if `./models/deepseek-4.1-flash-1017` is missing, not a symlink,
/// broken, or does not point to a directory.
pub fn require_model_dir() -> Result<PathBuf> {
    let path = default_model_dir();
    validate_model_symlink(&path, MODEL_DOWNLOAD_HELP)?;
    Ok(path)
}

/// Resolve the `DFly2` GGUF through the fixed drafter symlink.
///
/// # Errors
/// Returns an error if the directory symlink or the expected GGUF is missing or invalid.
pub fn require_dfly2_gguf() -> Result<PathBuf> {
    let dir = Path::new(DFLY2_MODEL_DIR);
    validate_model_symlink(
        dir,
        "Link the installed DeepSeek-V4.1-Flash-DFly2 GGUF directory at ./models/deepseek-4.1-flash-dfly2.",
    )?;
    let gguf = dir.join(DFLY2_GGUF);
    ensure!(gguf.is_file(), "missing DFly2 GGUF {}", gguf.display());
    Ok(gguf)
}

fn validate_model_symlink(path: &Path, help: &str) -> Result<()> {
    let entry = fs::symlink_metadata(path).with_context(|| {
        format!(
            "missing model symlink {}; run from the repository root and link it to the checkpoint directory\n{}",
            path.display(),
            help
        )
    })?;
    ensure!(
        entry.file_type().is_symlink(),
        "model entry {} must be a symlink to a checkpoint directory",
        path.display()
    );
    let target = fs::metadata(path).with_context(|| {
        format!(
            "broken or inaccessible model symlink {}\n{}",
            path.display(),
            help
        )
    })?;
    ensure!(
        target.is_dir(),
        "model symlink {} must point to a checkpoint directory",
        path.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_location_is_fixed_and_relative() {
        assert_eq!(
            default_model_dir(),
            PathBuf::from("models/deepseek-4.1-flash-1017")
        );
        assert_eq!(RTX3090_UUIDS.len(), hw::NUM_GPUS);
        assert_eq!(hw::SM_MAJOR, 8);
        assert_eq!(hw::SM_MINOR, 6);
        assert_eq!(hw::DEFAULT_CONCURRENT_SLOTS, 4);
        assert_eq!(hw::MAX_CONCURRENT_SLOTS, 8);
        assert_eq!(hw::PCIE_LANES, [16; 4]);
        assert_eq!(hw::DSPARK_STAGE_GPUS, [0, 1, 2]);
        assert_eq!(hw::DFLY2_STAGE_GPUS, [0, 1, 2]);
        assert_eq!(
            ds41::KV_SOURCE_LAYER_IDS.map(hw::layer_gpu_index),
            [0, 0, 1, 2]
        );
        assert_eq!(hw::layer_gpu_index(1), 0);
        assert_eq!(hw::layer_gpu_index(15), 1);
        for (gpu, (first, end)) in hw::PIPELINE_LAYER_RANGES.into_iter().enumerate() {
            assert_eq!((first, end), (gpu * 10, (gpu + 1) * 10));
            assert!((first..end).all(|layer| hw::layer_gpu_index(layer) == gpu));
        }
    }

    #[test]
    fn model_entry_must_be_a_live_directory_symlink() {
        struct Cleanup(PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let root = std::env::temp_dir().join(format!("ds-config-path-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let _cleanup = Cleanup(root.clone());
        let entry = root.join("model");
        assert!(
            validate_model_symlink(&entry, MODEL_DOWNLOAD_HELP)
                .unwrap_err()
                .to_string()
                .contains("missing model symlink"),
            "missing symlink should fail clearly"
        );
        assert!(
            validate_model_symlink(&entry, MODEL_DOWNLOAD_HELP)
                .unwrap_err()
                .to_string()
                .contains("Maya-data"),
            "missing symlink should explain Project Maya GGUF link setup"
        );
        fs::create_dir(&entry).unwrap();
        assert!(
            validate_model_symlink(&entry, MODEL_DOWNLOAD_HELP)
                .unwrap_err()
                .to_string()
                .contains("must be a symlink"),
            "directory instead of symlink must be rejected"
        );
        fs::remove_dir(&entry).unwrap();
        std::os::unix::fs::symlink("checkpoint", &entry).unwrap();
        assert!(
            validate_model_symlink(&entry, MODEL_DOWNLOAD_HELP)
                .unwrap_err()
                .to_string()
                .contains("broken"),
            "dangling symlink must be rejected"
        );
        fs::write(root.join("checkpoint"), b"not a directory").unwrap();
        assert!(
            validate_model_symlink(&entry, MODEL_DOWNLOAD_HELP)
                .unwrap_err()
                .to_string()
                .contains("must point to a checkpoint directory"),
            "symlink to non-directory must be rejected"
        );
        fs::remove_file(root.join("checkpoint")).unwrap();
        fs::create_dir(root.join("checkpoint")).unwrap();
        validate_model_symlink(&entry, MODEL_DOWNLOAD_HELP).unwrap();
    }

    #[test]
    fn loads_real_maya_deepseek_v41_config() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(DEFAULT_MODEL_DIR);
        if !dir.exists() {
            return;
        }
        let cfg = ModelConfig::load_from_dir(&dir).expect("parse Maya DeepSeek config");
        assert_eq!(cfg.model_type, "deepseek_v41");
        assert_eq!(cfg.text_config.hidden_size, ds41::HIDDEN_SIZE);
        assert_eq!(cfg.text_config.num_hidden_layers, ds41::NUM_HIDDEN_LAYERS);
        assert_eq!(cfg.text_config.n_routed_experts, ds41::N_ROUTED_EXPERTS);
        assert_eq!(
            cfg.text_config.num_experts_per_tok,
            ds41::NUM_EXPERTS_PER_TOK
        );
        assert_eq!(cfg.text_config.engram_layer_ids, ds41::ENGRAM_LAYER_IDS);
        assert_eq!(cfg.text_config.hc_mult, ds41::HC_MULT);
        assert_eq!(cfg.text_config.dspark_block_size, ds41::DSPARK_BLOCK_SIZE);
        let tok = resolve_tokenizer_path(&dir).expect("resolve Maya tokenizer.json");
        assert!(tok.is_file(), "tokenizer.json must exist at {}", tok.display());
    }
}
