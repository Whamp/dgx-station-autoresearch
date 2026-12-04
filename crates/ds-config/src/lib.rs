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

/// Verified UUIDs of `server60`'s four NVIDIA GeForce RTX 3090 GPUs (Ampere SM 8.6, 24 GiB GDDR6X each).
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
    /// Per-GPU PCIe Gen4 link width.
    pub const PCIE_LANES: [u8; 4] = [16, 16, 16, 16];
    /// Measured per-GPU host↔device PCIe Gen4 bandwidth in GB/s.
    pub const PCIE_BW_GBS: [f32; 4] = [26.2, 26.3, 26.3, 26.3];
    /// AMD Ryzen Threadripper PRO 3945WX physical cores (Zen 2, 1 NUMA node, slow microcode `pdep`).
    pub const CPU_CORES: usize = 12;
    /// AMD Ryzen Threadripper PRO 3945WX hardware threads.
    pub const CPU_THREADS: usize = 24;
    /// Usable Linux DDR4 system RAM on `server60` (~123 GiB out of 128 GB physical, 0 swap).
    pub const HOST_RAM_GIB: usize = 123;
    /// Default target per-request context matching Project Maya's live 512K DeepSeek config.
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

    /// Device ordinals for the three DSpark draft stages in execution order.
    pub const DSPARK_STAGE_GPUS: [usize; super::ds41::NUM_MTP_LAYERS] = [0, 1, 2];

    /// Device ordinals for the three DFly2 draft stages in execution order.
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
#[allow(missing_docs, reason = "self-documenting architecture constants")]
pub mod ds41 {
    pub const VOCAB_SIZE: usize = 129_280;
    pub const HIDDEN_SIZE: usize = 5_120;
    pub const MOE_INTERMEDIATE_SIZE: usize = 2_304;
    pub const NUM_HIDDEN_LAYERS: usize = 40;
    pub const NUM_MTP_LAYERS: usize = 3;
    pub const NUM_ATTENTION_HEADS: usize = 64;
    pub const HEAD_DIM: usize = 512;
    pub const QK_ROPE_HEAD_DIM: usize = 64;
    pub const Q_LORA_RANK: usize = 1_280;
    pub const O_LORA_RANK: usize = 1_024;
    pub const O_GROUPS: usize = 8;
    pub const SLIDING_WINDOW: usize = 128;
    pub const SWIGLU_LIMIT: f32 = 10.0;
    pub const RMS_NORM_EPS: f32 = 1e-20;
    pub const N_ROUTED_EXPERTS: usize = 384;
    pub const N_SHARED_EXPERTS: usize = 1;
    pub const NUM_EXPERTS_PER_TOK: usize = 6;
    pub const ROUTED_SCALING_FACTOR: f32 = 1.5;
    pub const HC_MULT: usize = 4;
    pub const HC_SINKHORN_ITERS: usize = 20;
    pub const HC_EPS: f32 = 1e-6;
    pub const MIX_HC: usize = (2 + HC_MULT) * HC_MULT; // 24

    pub const FP8_BLOCK_SIZE: usize = 32;
    pub const FP4_BLOCK_SIZE: usize = 32;
    pub const COMPRESSED_KV_FP4_BLOCK_SIZE: usize = 16;

    pub const KV_SOURCE_LAYER_IDS: [usize; 4] = [2, 8, 14, 20];
    pub const INDEX_SOURCE_LAYER_IDS: [usize; 8] = [2, 8, 14, 20, 24, 28, 32, 36];
    pub const INDEX_N_HEADS: usize = 32;
    pub const INDEX_HEAD_DIM: usize = 128;
    pub const INDEX_TOPK: usize = 512;
    pub const CANDIDATE_SOURCE_LAYER_ID: usize = 20;
    pub const CANDIDATE_TOPK_BLOCKS: usize = 2_048;
    pub const CANDIDATE_BLOCK_SIZE: usize = 8;

    pub const ENGRAM_LAYER_IDS: [usize; 2] = [1, 14];
    pub const ENGRAM_NUM_EMBEDDINGS: [usize; 2] = [384_006_168, 384_016_682];
    pub const ENGRAM_MAX_NGRAM_SIZE: usize = 4;
    pub const ENGRAM_VOCAB_SIZE: usize = 16_000_000;
    pub const ENGRAM_N_HEADS: usize = 8;
    pub const ENGRAM_HEAD_DIM: usize = 256;
    pub const ENGRAM_PAD_TOKEN_ID: u32 = 2;
    pub const ENGRAM_COMPRESSED_VOCAB_SIZE: usize = 99_092;
    pub const ENGRAM_HASH_COLS: usize = (ENGRAM_MAX_NGRAM_SIZE - 1) * ENGRAM_N_HEADS; // 24

    pub const DSPARK_BLOCK_SIZE: usize = 5;
    pub const DSPARK_NOISE_TOKEN_ID: u32 = 128_799;
    pub const DSPARK_TARGET_LAYER_IDS: [usize; 3] = [37, 38, 39];
    pub const DSPARK_MARKOV_RANK: usize = 256;
    pub const DSPARK_N_ROUTED_EXPERTS: usize = 128;
    pub const DSPARK_NUM_EXPERTS_PER_TOK: usize = 3;

    // Native DeepSeek-V4.1 ViT + 3x3 Aligner vision encoder
    pub const VISION_NUM_LAYERS: usize = 32;
    pub const VISION_HIDDEN_SIZE: usize = 1024;
    pub const VISION_NUM_HEADS: usize = 16;
    pub const VISION_HEAD_DIM: usize = 64;
    pub const VISION_INTERMEDIATE_SIZE: usize = 2816;
    pub const VISION_PATCH_SIZE: usize = 14;
    pub const VISION_PATCH_DIM: usize = 3 * VISION_PATCH_SIZE * VISION_PATCH_SIZE; // 588
    pub const VISION_ROPE_THETA: f32 = 10_000.0;
    pub const VISION_DOWNSAMPLE_RATIO: usize = 3;
    pub const VISION_ALIGNER_IN_DIM: usize =
        VISION_HIDDEN_SIZE * VISION_DOWNSAMPLE_RATIO * VISION_DOWNSAMPLE_RATIO; // 9216
    pub const VISION_MAX_IMAGE_TOKENS: usize = 1024;
    pub const VISION_MIN_PIXELS: usize = 295_936; // 544 * 544
    pub const VISION_RMS_NORM_EPS: f32 = 1e-6;

    pub const BOS_TOKEN_ID: u32 = 0;
    pub const EOS_TOKEN_ID: u32 = 1;
    pub const PAD_TOKEN_ID: u32 = 2;
    pub const SYSTEM_TOKEN_ID: u32 = 128_799;
    pub const USER_TOKEN_ID: u32 = 128_803;
    pub const ASSISTANT_TOKEN_ID: u32 = 128_804;
    pub const THINK_START_TOKEN_ID: u32 = 128_821;
    pub const THINK_END_TOKEN_ID: u32 = 128_822;
    pub const DSML_TOKEN_ID: u32 = 128_825;
    pub const IMAGE_TOKEN_ID: u32 = 129_264;
}

/// Top-level model configuration loaded from Project Maya's `maya-ds4/ds4.txt` or `config.json`.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[allow(missing_docs, reason = "mirrors checkpoint schema fields")]
pub struct ModelConfig {
    pub model_type: String,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
    #[serde(default)]
    pub image_token_id: Option<u32>,
    pub quantization_config: QuantizationConfig,
    pub text_config: TextConfig,
}

/// Quantization metadata for the checkpoint.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[allow(missing_docs, reason = "mirrors checkpoint schema fields")]
pub struct QuantizationConfig {
    pub quant_method: String,
    pub activation_scheme: String,
    pub weight_block_size: [usize; 2],
    pub scale_fmt: String,
    pub expert_dtype: Option<String>,
}

/// YaRN RoPE scaling parameters for 1M context.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[allow(missing_docs, reason = "mirrors checkpoint schema fields")]
pub struct RopeScalingConfig {
    pub rope_type: String,
    pub factor: f32,
    pub beta_fast: f32,
    pub beta_slow: f32,
    pub original_max_position_embeddings: usize,
}

/// DeepSeek-V4.1 text backbone configuration.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[allow(missing_docs, reason = "mirrors checkpoint schema fields")]
pub struct TextConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub q_lora_rank: usize,
    pub o_lora_rank: usize,
    pub o_groups: usize,
    pub swiglu_limit: f32,
    pub rms_norm_eps: f32,
    pub max_position_embeddings: usize,
    pub rope_theta: f32,
    pub rope_scaling: RopeScalingConfig,
    pub n_routed_experts: usize,
    pub n_shared_experts: usize,
    pub num_experts_per_tok: usize,
    pub scoring_func: String,
    pub norm_topk_prob: bool,
    pub routed_scaling_factor: f32,
    pub sliding_window: usize,
    pub compress_ratios: Vec<usize>,
    pub compress_rope_theta: f32,
    pub kv_source_layer_ids: Vec<usize>,
    pub index_source_layer_ids: Vec<usize>,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    pub candidate_source_layer_id: usize,
    pub candidate_topk_blocks: usize,
    pub candidate_block_size: usize,
    pub hc_mult: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f32,
    pub engram_layer_ids: Vec<usize>,
    pub engram_num_embeddings: Vec<usize>,
    pub engram_max_ngram_size: usize,
    pub engram_vocab_size: usize,
    pub engram_n_heads: usize,
    pub engram_head_dim: usize,
    pub engram_pad_token_id: u32,
    pub engram_compressed_vocab_size: usize,
    pub num_nextn_predict_layers: usize,
    pub dspark_block_size: usize,
    pub dspark_noise_token_id: u32,
    pub dspark_target_layer_ids: Vec<usize>,
    pub dspark_markov_rank: usize,
    pub dspark_n_routed_experts: usize,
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
        let mut cfg = Self::deepseek_v41_gguf_default();
        let parse_usize = |key: &str, dst: &mut usize| -> Result<()> {
            if let Some(v) = kv.get(key) {
                *dst = v
                    .parse::<usize>()
                    .with_context(|| format!("invalid usize for {key}={v} in {}", path.display()))?;
            }
            Ok(())
        };
        let parse_u32 = |key: &str, dst: &mut u32| -> Result<()> {
            if let Some(v) = kv.get(key) {
                *dst = v
                    .parse::<u32>()
                    .with_context(|| format!("invalid u32 for {key}={v} in {}", path.display()))?;
            }
            Ok(())
        };
        let parse_f32 = |key: &str, dst: &mut f32| -> Result<()> {
            if let Some(v) = kv.get(key) {
                *dst = v
                    .parse::<f32>()
                    .with_context(|| format!("invalid f32 for {key}={v} in {}", path.display()))?;
            }
            Ok(())
        };
        let parse_csv_usize = |key: &str, dst: &mut Vec<usize>| -> Result<()> {
            if let Some(v) = kv.get(key) {
                let mut out = Vec::new();
                for part in v.split(',').filter(|s| !s.is_empty()) {
                    out.push(part.trim().parse::<usize>().with_context(|| {
                        format!("invalid list item '{part}' for {key} in {}", path.display())
                    })?);
                }
                *dst = out;
            }
            Ok(())
        };

        parse_usize("vocab_size", &mut cfg.text_config.vocab_size)?;
        parse_usize("hidden_size", &mut cfg.text_config.hidden_size)?;
        parse_usize("num_hidden_layers", &mut cfg.text_config.num_hidden_layers)?;
        parse_usize(
            "num_attention_heads",
            &mut cfg.text_config.num_attention_heads,
        )?;
        cfg.text_config.num_key_value_heads = cfg.text_config.num_attention_heads;
        parse_usize("head_dim", &mut cfg.text_config.head_dim)?;
        parse_usize("qk_rope_head_dim", &mut cfg.text_config.qk_rope_head_dim)?;
        parse_usize("q_lora_rank", &mut cfg.text_config.q_lora_rank)?;
        parse_usize("o_lora_rank", &mut cfg.text_config.o_lora_rank)?;
        parse_usize("o_groups", &mut cfg.text_config.o_groups)?;
        parse_usize("n_routed_experts", &mut cfg.text_config.n_routed_experts)?;
        parse_usize(
            "num_experts_per_tok",
            &mut cfg.text_config.num_experts_per_tok,
        )?;
        parse_usize(
            "moe_intermediate_size",
            &mut cfg.text_config.moe_intermediate_size,
        )?;
        parse_usize("sliding_window", &mut cfg.text_config.sliding_window)?;
        parse_usize("hc_mult", &mut cfg.text_config.hc_mult)?;
        parse_usize("hc_sinkhorn_iters", &mut cfg.text_config.hc_sinkhorn_iters)?;
        parse_f32("hc_eps", &mut cfg.text_config.hc_eps)?;
        parse_usize("index_n_heads", &mut cfg.text_config.index_n_heads)?;
        parse_usize("index_head_dim", &mut cfg.text_config.index_head_dim)?;
        parse_usize("index_topk", &mut cfg.text_config.index_topk)?;
        parse_usize(
            "candidate_source_layer_id",
            &mut cfg.text_config.candidate_source_layer_id,
        )?;
        parse_usize(
            "candidate_topk_blocks",
            &mut cfg.text_config.candidate_topk_blocks,
        )?;
        parse_usize(
            "candidate_block_size",
            &mut cfg.text_config.candidate_block_size,
        )?;
        parse_usize(
            "rope_scaling.original_max_position_embeddings",
            &mut cfg.text_config.rope_scaling.original_max_position_embeddings,
        )?;
        parse_f32("rope_scaling.factor", &mut cfg.text_config.rope_scaling.factor)?;
        parse_f32(
            "rope_scaling.beta_fast",
            &mut cfg.text_config.rope_scaling.beta_fast,
        )?;
        parse_f32(
            "rope_scaling.beta_slow",
            &mut cfg.text_config.rope_scaling.beta_slow,
        )?;
        parse_u32("eos_token_id", &mut cfg.eos_token_id)?;
        parse_f32("rms_norm_eps", &mut cfg.text_config.rms_norm_eps)?;
        parse_f32(
            "routed_scaling_factor",
            &mut cfg.text_config.routed_scaling_factor,
        )?;
        parse_f32("swiglu_limit", &mut cfg.text_config.swiglu_limit)?;
        parse_f32("rope_theta", &mut cfg.text_config.rope_theta)?;
        parse_f32(
            "compress_rope_theta",
            &mut cfg.text_config.compress_rope_theta,
        )?;
        parse_csv_usize("compress_ratios", &mut cfg.text_config.compress_ratios)?;
        parse_csv_usize(
            "kv_source_layer_ids",
            &mut cfg.text_config.kv_source_layer_ids,
        )?;
        parse_csv_usize(
            "index_source_layer_ids",
            &mut cfg.text_config.index_source_layer_ids,
        )?;
        parse_csv_usize("engram_layer_ids", &mut cfg.text_config.engram_layer_ids)?;
        parse_usize(
            "max_position_embeddings",
            &mut cfg.text_config.max_position_embeddings,
        )?;
        parse_usize("dspark_block_size", &mut cfg.text_config.dspark_block_size)?;
        parse_u32(
            "dspark_noise_token_id",
            &mut cfg.text_config.dspark_noise_token_id,
        )?;
        parse_usize(
            "dspark_markov_rank",
            &mut cfg.text_config.dspark_markov_rank,
        )?;
        parse_usize(
            "dspark_n_routed_experts",
            &mut cfg.text_config.dspark_n_routed_experts,
        )?;
        parse_usize(
            "dspark_num_experts_per_tok",
            &mut cfg.text_config.dspark_num_experts_per_tok,
        )?;
        parse_csv_usize(
            "dspark_target_layer_ids",
            &mut cfg.text_config.dspark_target_layer_ids,
        )?;
        if let Some(v) = kv.get("image_token_id") {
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

/// Optional Hugging Face safetensors index (retained only for legacy reference tooling).
#[derive(Debug, Clone, Deserialize)]
#[allow(missing_docs, reason = "mirrors safetensors index schema")]
pub struct SafetensorsIndex {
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

/// Resolve the DFly2 GGUF through the fixed drafter symlink.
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
#[allow(clippy::unwrap_used, reason = "unit tests")]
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
        let root = std::env::temp_dir().join(format!("ds-config-path-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        struct Cleanup(PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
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
