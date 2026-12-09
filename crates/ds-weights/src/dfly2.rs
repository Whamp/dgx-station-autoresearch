use std::collections::HashSet;

use anyhow::{Context, Result, ensure};
use ds_config::hw::{DFLY2_STAGE_GPUS as LAYER_GPUS, NUM_GPUS};

use crate::{DType, GgufReader, GgufWeightStore, MemoryTier, Shard, read_gguf_tensors};

const TARGET_LAYERS: [u32; 3] = [28, 32, 36];

enum Metadata {
    Text(&'static [u8]),
    Number(u32),
    Float(f32),
    Bool(bool),
    IntArray(&'static [u32]),
    FloatArray(&'static [f32]),
}

const METADATA: &[(&str, Metadata)] = &[
    ("general.architecture", Metadata::Text(b"dflash")),
    ("dflash.kind", Metadata::Text(b"dfly2")),
    ("dflash.block_count", Metadata::Number(3)),
    ("dflash.block_size", Metadata::Number(6)),
    (
        "dflash.target_kv_layers",
        Metadata::IntArray(&TARGET_LAYERS),
    ),
    (
        "dflash.target_index_layers",
        Metadata::IntArray(&TARGET_LAYERS),
    ),
    ("tokenizer.ggml.mask_token_id", Metadata::Number(128_799)),
    ("dflash.context_length", Metadata::Number(1_048_576)),
    ("dflash.embedding_length", Metadata::Number(5120)),
    ("dflash.feed_forward_length", Metadata::Number(2304)),
    ("dflash.attention.head_count", Metadata::Number(64)),
    ("dflash.attention.head_count_kv", Metadata::Number(1)),
    ("dflash.attention.key_length", Metadata::Number(512)),
    ("dflash.attention.value_length", Metadata::Number(512)),
    ("dflash.attention.q_lora_rank", Metadata::Number(1280)),
    ("dflash.attention.output_group_count", Metadata::Number(8)),
    ("dflash.attention.output_lora_rank", Metadata::Number(1024)),
    ("dflash.attention.sliding_window", Metadata::Number(128)),
    ("dflash.attention.indexer.top_k", Metadata::Number(512)),
    (
        "dflash.attention.layer_norm_rms_epsilon",
        Metadata::Float(1e-20),
    ),
    ("dflash.attention.causal", Metadata::Bool(false)),
    (
        "dflash.attention.compress_ratios",
        Metadata::IntArray(&[0; 3]),
    ),
    ("dflash.rope.dimension_count", Metadata::Number(64)),
    ("dflash.rope.freq_base", Metadata::Float(160_000.0)),
    ("dflash.rope.scaling.type", Metadata::Text(b"yarn")),
    ("dflash.rope.scaling.factor", Metadata::Float(16.0)),
    (
        "dflash.rope.scaling.original_context_length",
        Metadata::Number(65_536),
    ),
    ("dflash.rope.scaling.yarn_beta_fast", Metadata::Float(32.0)),
    ("dflash.rope.scaling.yarn_beta_slow", Metadata::Float(1.0)),
    ("dflash.expert_count", Metadata::Number(128)),
    ("dflash.expert_used_count", Metadata::Number(3)),
    ("dflash.expert_feed_forward_length", Metadata::Number(2304)),
    ("dflash.expert_shared_count", Metadata::Number(1)),
    ("dflash.expert_weights_scale", Metadata::Float(1.5)),
    ("dflash.expert_weights_norm", Metadata::Bool(true)),
    ("dflash.expert_gating_func", Metadata::Number(4)),
    ("dflash.swiglu_clamp_exp", Metadata::FloatArray(&[10.0; 3])),
    (
        "dflash.swiglu_clamp_shexp",
        Metadata::FloatArray(&[10.0; 3]),
    ),
    ("dflash.hyper_connection.count", Metadata::Number(4)),
    (
        "dflash.hyper_connection.sinkhorn_iterations",
        Metadata::Number(20),
    ),
    ("dflash.hyper_connection.epsilon", Metadata::Float(1e-6)),
    ("dflash.hyper_connection.single_pass", Metadata::Bool(true)),
    ("dflash.sample_from_anchor", Metadata::Bool(false)),
    ("dflash.has_confidence_head", Metadata::Bool(false)),
];

impl Metadata {
    fn matches(&self, kind: u32, reader: &mut GgufReader<'_>) -> Result<bool> {
        Ok(match (kind, self) {
            (8, Self::Text(expected)) => reader.string_bytes()? == *expected,
            (4, Self::Number(expected)) => reader.u32()? == *expected,
            (6, Self::Float(expected)) => reader.u32()? == expected.to_bits(),
            (7, Self::Bool(expected)) => reader.take(1)? == [u8::from(*expected)],
            (9, Self::IntArray(expected)) => {
                Self::array_matches(reader, 5, expected.iter().copied())?
            }
            (9, Self::FloatArray(expected)) => {
                Self::array_matches(reader, 6, expected.iter().map(|x| x.to_bits()))?
            }
            _ => false,
        })
    }

    fn array_matches(
        reader: &mut GgufReader<'_>,
        kind: u32,
        expected: impl ExactSizeIterator<Item = u32>,
    ) -> Result<bool> {
        if reader.u32()? != kind || reader.size()? != expected.len() {
            return Ok(false);
        }
        for value in expected {
            if reader.u32()? != value {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

use DType::{BF16, F32, MXFP4, Q8_0};

const LAYER_TENSORS: &[(&str, DType, &[usize])] = &[
    ("attn_sinks.weight", F32, &[64]),
    ("attn_kv_a_norm.weight", F32, &[512]),
    ("attn_q_a_norm.weight", F32, &[1280]),
    ("attn_kv.weight", Q8_0, &[512, 5120]),
    ("attn_output_a.weight", Q8_0, &[8192, 4096]),
    ("attn_output_b.weight", Q8_0, &[5120, 8192]),
    ("attn_q_a.weight", Q8_0, &[1280, 5120]),
    ("attn_q_b.weight", Q8_0, &[32768, 1280]),
    ("attn_norm.weight", F32, &[5120]),
    ("exp_probs_b.bias", F32, &[128]),
    ("ffn_gate_inp.weight", BF16, &[128, 5120]),
    ("ffn_gate_shexp.weight", Q8_0, &[2304, 5120]),
    ("ffn_down_shexp.weight", Q8_0, &[5120, 2304]),
    ("ffn_up_shexp.weight", Q8_0, &[2304, 5120]),
    ("ffn_norm.weight", F32, &[5120]),
    ("hc_attn_base.weight", F32, &[24]),
    ("hc_attn_fn.weight", F32, &[24, 20480]),
    ("hc_attn_scale.weight", F32, &[3]),
    ("hc_ffn_base.weight", F32, &[24]),
    ("hc_ffn_fn.weight", F32, &[24, 20480]),
    ("hc_ffn_scale.weight", F32, &[3]),
    ("ffn_gate_exps.weight", MXFP4, &[128, 2304, 5120]),
    ("ffn_down_exps.weight", MXFP4, &[128, 5120, 2304]),
    ("ffn_up_exps.weight", MXFP4, &[128, 2304, 5120]),
];

const HEAD_TENSORS: &[(&str, DType, &[usize])] = &[
    ("output_norm.weight", F32, &[5120]),
    ("corr.attn_sinks.weight", F32, &[64]),
    ("corr.block_gate.weight", BF16, &[64, 10240]),
    ("corr.block_gate_bias.weight", F32, &[64, 16]),
    ("corr.block_rel_bias.weight", F32, &[64, 16]),
    ("corr.block_sinks.weight", F32, &[64]),
    ("corr.attn_kv.weight", Q8_0, &[512, 10240]),
    ("corr.attn_kv_a_norm.weight", F32, &[512]),
    ("corr.attn_q_a.weight", Q8_0, &[1280, 10240]),
    ("corr.attn_q_a_norm.weight", F32, &[1280]),
    ("corr.attn_output_a.weight", Q8_0, &[8192, 4096]),
    ("corr.attn_output_b.weight", Q8_0, &[5120, 8192]),
    ("corr.attn_q_b.weight", Q8_0, &[32768, 1280]),
    ("corr.ffn_down.weight", Q8_0, &[5120, 5120]),
    ("corr.embed_norm.weight", F32, &[5120]),
    ("corr.ffn_gate.weight", Q8_0, &[5120, 10240]),
    ("corr.hidden_norm.weight", F32, &[5120]),
    ("corr.ffn_up.weight", Q8_0, &[5120, 10240]),
    ("fusion.eh_proj.weight", Q8_0, &[5120, 10240]),
    ("fusion.enorm.weight", F32, &[5120]),
    ("fusion.gate.weight", F32, &[5120]),
    ("fusion.hnorm.weight", F32, &[5120]),
];

impl GgufWeightStore {
    /// Map and validate the fixed DeepSeek-V4.1-Flash `DFly2` GGUF without allocating GPU memory.
    ///
    /// # Errors
    /// Returns an error if the symlink, metadata, tensor layout, or tensor ranges are invalid.
    pub fn open_dfly2() -> Result<Self> {
        let path = ds_config::require_dfly2_gguf()?;
        let shard = Shard::open(&path)?;
        ensure!(
            shard.mmap.get(4..8) == Some(&3u32.to_le_bytes()),
            "DFly2 requires little-endian GGUF v3"
        );
        let mut seen = HashSet::new();
        let metas = read_gguf_tensors(&shard.mmap, 0, |key, kind, reader| {
            let Some((name, expected)) = METADATA.iter().find(|(name, _)| name.as_bytes() == key)
            else {
                return Ok(false);
            };
            ensure!(seen.insert(*name), "duplicate DFly2 metadata {name}");
            ensure!(
                expected.matches(kind, reader)?,
                "incompatible DFly2 metadata {name}"
            );
            Ok(true)
        })
        .with_context(|| format!("read DFly2 header {}", path.display()))?;
        for (name, _) in METADATA {
            ensure!(seen.contains(name), "missing DFly2 metadata {name}");
        }

        let dir = path.parent().context("DFly2 GGUF has no parent")?;
        let [first, second, third] = LAYER_GPUS.map(u8::try_from);
        let layer_gpus = [first?, second?, third?];
        let correction_gpu = u8::try_from(NUM_GPUS - 1)?;
        let store = Self::from_shards(dir.to_path_buf(), vec![shard], metas, |meta| {
            let gpu = match crate::layer_tensor(&meta.name) {
                Some((layer, _)) => layer_gpus.get(layer).copied(),
                None if meta.name.starts_with("fusion.") => Some(layer_gpus[0]),
                None => Some(correction_gpu),
            };
            gpu.map_or(MemoryTier::Skip, MemoryTier::GpuVram)
        })?;
        let expected_count = LAYER_GPUS.len() * LAYER_TENSORS.len() + HEAD_TENSORS.len();
        ensure!(
            store.len() == expected_count,
            "expected {expected_count} DFly2 tensors, found {}",
            store.len()
        );
        for layer in 0..LAYER_GPUS.len() {
            for &(name, dtype, shape) in LAYER_TENSORS {
                store.validate_dfly2_tensor(&format!("blk.{layer}.{name}"), dtype, shape)?;
            }
        }
        for &(name, dtype, shape) in HEAD_TENSORS {
            store.validate_dfly2_tensor(name, dtype, shape)?;
        }
        Ok(store)
    }

    fn validate_dfly2_tensor(&self, name: &str, dtype: DType, shape: &[usize]) -> Result<()> {
        let meta = self
            .get_meta(name)
            .with_context(|| format!("missing DFly2 tensor {name}"))?;
        ensure!(
            meta.dtype == dtype && meta.shape == shape,
            "DFly2 tensor {name}: expected {dtype:?} {shape:?}, found {:?} {:?}",
            meta.dtype,
            meta.shape
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires the installed DFly2 GGUF and repository root as working directory"]
    fn installed_dfly2_checkpoint() {
        let store = GgufWeightStore::open_dfly2().expect("open the installed DFly2 GGUF");
        let summary = store.residency_summary();
        assert_eq!(summary.total_tensors, 94);
        assert_eq!(
            summary.dtype_counts,
            [(MXFP4, 9), (Q8_0, 33), (BF16, 4), (F32, 48)].into()
        );
        assert_eq!(summary.vram_bytes[1], 0);
        println!("encoded bytes by GPU: {:?}", summary.vram_bytes);
    }
}
