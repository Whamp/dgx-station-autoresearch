//! Exact model configuration and DGX Station GB300 hardware constants for
//! `deepseek-ai/DeepSeek-V4.1-Flash-1017`.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

/// Fixed checkpoint symlink, relative to the repository root. Run commands there.
pub const DEFAULT_MODEL_DIR: &str = "models/deepseek-4.1-flash-1017";

/// Recovery instructions only: inference never runs a downloader or scans caches.
const MODEL_DOWNLOAD_HELP: &str = "\
Download the checkpoint manually:\n  hf download deepseek-ai/DeepSeek-V4.1-Flash-1017\n\
If hf is unavailable: uvx hf download deepseek-ai/DeepSeek-V4.1-Flash-1017\n\
Link the downloaded directory directly at ./models/deepseek-4.1-flash-1017.\n\
Preserve valid existing links.";

/// Verified UUID of this host's NVIDIA GB300 (Blackwell Ultra, SM 10.3, ATS-coherent).
pub const GB300_UUID: &str = "GPU-266a22fe-380a-3200-afa4-40faf996ff4a";

/// Verified UUID of this host's display GPU (RTX PRO 2000 Blackwell) — NEVER use for inference.
pub const RTX_DISPLAY_UUID: &str = "GPU-286193ac-34a5-bcf6-1b1d-516e184c0e00";

/// Hardware constants for this exact DGX Station GB300.
pub mod hw {
    pub const SM_MAJOR: i32 = 10;
    pub const SM_MINOR: i32 = 3;
    pub const GB300_HBM_MIB: usize = 256_703;
    pub const GB300_HBM_BYTES: usize = GB300_HBM_MIB * 1024 * 1024;
    pub const GRACE_CPU_CORES: usize = 72;
    pub const GRACE_RAM_GIB: usize = 488;
    /// Default hot routed experts pinned in `HBM3e` per backbone layer (out of 384).
    /// At `18,800,640 B` per expert this packs 330/384 (85.9%) routed experts into `HBM3e`
    /// (~231.1 GiB) beside ~8.2 GiB dense, up to ~7.2 GiB DSpark-5 MTP experts, and ~4 GiB
    /// scratch/cuBLASLt. MLA KV is **not** part of this budget: it lives in ATS-coherent Grace
    /// UVA (`ds-engine` `ScratchBuffers::alloc`) at 3.12 GiB per 1,048,576-token request, with
    /// only the first 8,192 tokens/slot GPU-first-touched into `HBM3e`. The split here is the
    /// load-time plan only; runtime residency is dynamic via `expert_ptr_table` patching.
    pub const DEFAULT_HOT_EXPERTS_PER_LAYER: usize = 330;
}

/// Compile-time exact architecture constants for DeepSeek-V4.1-Flash-1017.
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

#[derive(Debug, Clone, Deserialize, Serialize)]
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

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct QuantizationConfig {
    pub quant_method: String,
    pub activation_scheme: String,
    pub weight_block_size: [usize; 2],
    pub scale_fmt: String,
    pub expert_dtype: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct RopeScalingConfig {
    pub rope_type: String,
    pub factor: f32,
    pub beta_fast: f32,
    pub beta_slow: f32,
    pub original_max_position_embeddings: usize,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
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
    pub fn load_from_dir(model_dir: impl AsRef<Path>) -> Result<Self> {
        let path = model_dir.as_ref().join("config.json");
        let raw = fs::read_to_string(&path)
            .with_context(|| format!("failed to read {}", path.display()))?;
        let cfg: Self = serde_json::from_str(&raw)
            .with_context(|| format!("failed to parse {}", path.display()))?;
        Ok(cfg)
    }

    pub fn is_kv_source(&self, layer_id: usize) -> bool {
        layer_id < self.text_config.num_hidden_layers
            && self.text_config.kv_source_layer_ids.contains(&layer_id)
    }

    pub fn is_index_source(&self, layer_id: usize) -> bool {
        layer_id < self.text_config.num_hidden_layers
            && self.text_config.index_source_layer_ids.contains(&layer_id)
    }

    pub fn is_engram_layer(&self, layer_id: usize) -> Option<usize> {
        self.text_config
            .engram_layer_ids
            .iter()
            .position(|&id| id == layer_id)
    }

    pub fn compress_ratio(&self, layer_id: usize) -> usize {
        self.text_config
            .compress_ratios
            .get(layer_id)
            .copied()
            .unwrap_or(0)
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct SafetensorsIndex {
    pub weight_map: BTreeMap<String, String>,
}

impl SafetensorsIndex {
    pub fn load_from_dir(model_dir: impl AsRef<Path>) -> Result<Self> {
        let path = model_dir.as_ref().join("model.safetensors.index.json");
        let raw = fs::read_to_string(&path)
            .with_context(|| format!("failed to read {}", path.display()))?;
        let idx: Self = serde_json::from_str(&raw)
            .with_context(|| format!("failed to parse {}", path.display()))?;
        Ok(idx)
    }

    pub fn shard_files(&self) -> Vec<String> {
        let mut set: Vec<String> = self.weight_map.values().cloned().collect();
        set.sort();
        set.dedup();
        set
    }
}

/// No environment overrides, cache discovery, or automatic downloads.
pub fn default_model_dir() -> PathBuf {
    PathBuf::from(DEFAULT_MODEL_DIR)
}

/// Validate the fixed entry before any local tokenizer or GPU initialization.
/// Keep the symlink path so all model files are opened through the same entry.
pub fn require_model_dir() -> Result<PathBuf> {
    let path = default_model_dir();
    validate_model_symlink(&path)?;
    Ok(path)
}

fn validate_model_symlink(path: &Path) -> Result<()> {
    let entry = fs::symlink_metadata(path).with_context(|| {
        format!(
            "missing model symlink {}; run from the repository root and link it to the checkpoint directory\n{}",
            path.display(),
            MODEL_DOWNLOAD_HELP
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
            MODEL_DOWNLOAD_HELP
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
            validate_model_symlink(&entry)
                .unwrap_err()
                .to_string()
                .contains("missing model symlink")
        );
        assert!(
            validate_model_symlink(&entry)
                .unwrap_err()
                .to_string()
                .contains("hf download deepseek-ai/DeepSeek-V4.1-Flash-1017")
        );
        fs::create_dir(&entry).unwrap();
        assert!(
            validate_model_symlink(&entry)
                .unwrap_err()
                .to_string()
                .contains("must be a symlink")
        );
        fs::remove_dir(&entry).unwrap();
        std::os::unix::fs::symlink("checkpoint", &entry).unwrap();
        assert!(
            validate_model_symlink(&entry)
                .unwrap_err()
                .to_string()
                .contains("broken")
        );
        let error = validate_model_symlink(&entry).unwrap_err().to_string();
        assert!(error.contains("hf download deepseek-ai/DeepSeek-V4.1-Flash-1017"));
        assert!(error.contains("./models/deepseek-4.1-flash-1017"));
        fs::write(root.join("checkpoint"), b"not a directory").unwrap();
        assert!(
            validate_model_symlink(&entry)
                .unwrap_err()
                .to_string()
                .contains("must point to a checkpoint directory")
        );
        fs::remove_file(root.join("checkpoint")).unwrap();
        fs::create_dir(root.join("checkpoint")).unwrap();
        validate_model_symlink(&entry).unwrap();

        // A shared models directory may itself be a symlink; each model entry
        // must still be a live checkpoint-directory symlink.
        let models = root.join("models");
        std::os::unix::fs::symlink(".", &models).unwrap();
        validate_model_symlink(&models.join("model")).unwrap();
        fs::remove_dir(root.join("checkpoint")).unwrap();
        let error = validate_model_symlink(&models.join("model"))
            .unwrap_err()
            .to_string();
        assert!(error.contains("hf download deepseek-ai/DeepSeek-V4.1-Flash-1017"));
    }

    #[test]
    fn loads_real_deepseek_v41_config() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(DEFAULT_MODEL_DIR);
        if !dir.join("config.json").exists() {
            return;
        }
        let cfg = ModelConfig::load_from_dir(&dir).expect("parse config.json");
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
    }
}
