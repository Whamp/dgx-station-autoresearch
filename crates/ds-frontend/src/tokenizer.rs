//! Direct `HuggingFace` `tokenizer.json` wrapper with incremental UTF-8 streaming decoder.

use std::fs;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, ensure};
use serde::Deserialize;
use tokenizers::models::bpe::BPE;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::sequence::Sequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::{AddedToken, PreTokenizerWrapper, SplitDelimiterBehavior, Tokenizer};

#[derive(Clone)]
pub struct DeepSeekTokenizer {
    inner: Arc<Tokenizer>,
}

impl DeepSeekTokenizer {
    /// Load the tokenizer from a Project Maya pack or a checkpoint directory.
    ///
    /// # Errors
    /// Returns an error if no tokenizer is available or the file cannot be parsed.
    pub fn from_model_dir(model_dir: impl AsRef<Path>) -> Result<Self> {
        let path = ds_config::resolve_tokenizer_path(model_dir)?;
        let json = fs::read(&path).with_context(|| format!("read tokenizer {}", path.display()))?;
        let tok = match Tokenizer::from_bytes(&json) {
            Ok(tokenizer) => tokenizer,
            Err(err) => {
                let config: MayaTokenizerConfig = serde_json::from_slice(&json)
                    .map_err(|_| anyhow!("failed to load tokenizer {}: {err}", path.display()))?;
                ensure!(
                    config.pre == "deepseek3",
                    "unsupported Maya tokenizer pre-type {}",
                    config.pre
                );
                let dir = path
                    .parent()
                    .context("Maya tokenizer has no parent directory")?;
                load_maya_tokenizer(dir)
                    .with_context(|| format!("load Maya tokenizer {}", path.display()))?
            }
        };
        Ok(Self {
            inner: Arc::new(tok),
        })
    }

    pub fn from_json_str(json: &str) -> Result<Self> {
        let tok = Tokenizer::from_bytes(json.as_bytes())
            .map_err(|e| anyhow!("failed to parse tokenizer json: {e}"))?;
        Ok(Self {
            inner: Arc::new(tok),
        })
    }

    pub fn inner(&self) -> &Tokenizer {
        &self.inner
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self
            .inner
            .encode(text, false)
            .map_err(|e| anyhow!("tokenize failed: {e}"))?;
        Ok(enc.get_ids().to_vec())
    }

    pub fn decode_all(&self, ids: &[u32], skip_special: bool) -> Result<String> {
        self.inner
            .decode(ids, skip_special)
            .map_err(|e| anyhow!("decode failed: {e}"))
    }

    pub fn incremental_decoder(&self) -> IncrementalDecoder {
        IncrementalDecoder {
            tokenizer: self.clone(),
            tokens: Vec::with_capacity(256),
            emitted_bytes: 0,
        }
    }
}

#[derive(Deserialize)]
struct MayaTokenizerConfig {
    pre: String,
}

fn load_maya_tokenizer(dir: &Path) -> Result<Tokenizer> {
    let vocab = dir.join("vocab.json");
    let merges = dir.join("merges.txt");
    let model = BPE::from_file(
        vocab
            .to_str()
            .context("Maya tokenizer vocab path is not UTF-8")?,
        merges
            .to_str()
            .context("Maya tokenizer merges path is not UTF-8")?,
    )
    .build()
    .map_err(|err| anyhow!("invalid Maya BPE model: {err}"))?;
    let mut tokenizer = Tokenizer::new(model);

    // Maya's deepseek3 tokenizer isolates numbers, then CJK and kana, then words.
    // Run byte mapping after these splits, with the GPT-2 regex disabled.
    let patterns = [
        r"\p{N}{1,3}",
        "[一-龥぀-ゟ゠-ヿ]+",
        concat!(
            r###"[!"#$%&'()*+,\-./:;<=>?@\[\]\\^_\x60{|}~][A-Za-z]+"###,
            r"|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+",
            r"| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        ),
    ];
    let mut stages = Vec::<PreTokenizerWrapper>::new();
    for pattern in patterns {
        let split = Split::new(
            SplitPattern::Regex(pattern.to_owned()),
            SplitDelimiterBehavior::Isolated,
            false,
        )
        .map_err(|err| anyhow!("invalid Maya tokenizer split pattern: {err}"))?;
        stages.push(split.into());
    }
    let byte_level = ByteLevel::new(false, false, false);
    stages.push(byte_level.into());
    tokenizer.with_pre_tokenizer(Some(Sequence::new(stages)));
    tokenizer.with_decoder(Some(byte_level));

    let types: Vec<u8> = serde_json::from_slice(&fs::read(dir.join("token_type.json"))?)
        .context("read Maya tokenizer token types")?;
    ensure!(
        types.len() == tokenizer.get_vocab_size(false),
        "Maya token type count differs from vocabulary"
    );
    let mut control = Vec::new();
    let mut user_defined = Vec::new();
    for (id, kind) in types.into_iter().enumerate() {
        let target = match kind {
            3 => &mut control,
            4 => &mut user_defined,
            _ => continue,
        };
        let token = tokenizer
            .id_to_token(u32::try_from(id)?)
            .with_context(|| format!("Maya tokenizer is missing token {id}"))?;
        target.push(AddedToken::from(token, kind == 3).normalized(false));
    }
    tokenizer.add_special_tokens(&control);
    tokenizer.add_tokens(&user_defined);
    Ok(tokenizer)
}

/// UTF-8 safe incremental token-by-token decoder preserving `DeepSeek` special markers
/// (`<think>`, `</think>`, `｜DSML｜`) so the streaming parser sees exact boundaries.
pub struct IncrementalDecoder {
    tokenizer: DeepSeekTokenizer,
    tokens: Vec<u32>,
    emitted_bytes: usize,
}

impl IncrementalDecoder {
    pub fn push_token(&mut self, token_id: u32) -> String {
        self.tokens.push(token_id);
        let decoded = self
            .tokenizer
            .decode_all(&self.tokens, false)
            .unwrap_or_default();
        if decoded.len() <= self.emitted_bytes {
            return String::new();
        }
        let delta = &decoded[self.emitted_bytes..];
        // Hold back trailing replacement char while a multi-byte UTF-8 sequence is incomplete.
        if delta.ends_with('\u{FFFD}') {
            return String::new();
        }
        let out = delta.to_string();
        self.emitted_bytes = decoded.len();
        out
    }

    pub fn flush(&mut self) -> String {
        let decoded = self
            .tokenizer
            .decode_all(&self.tokens, false)
            .unwrap_or_default();
        if decoded.len() > self.emitted_bytes {
            let out = decoded[self.emitted_bytes..].to_string();
            self.emitted_bytes = decoded.len();
            out
        } else {
            String::new()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::DeepSeekTokenizer;
    use std::path::Path;

    #[test]
    fn maya_tokenizer_matches_reference_ids_and_round_trips() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(ds_config::DEFAULT_MODEL_DIR);
        if !dir.join("maya-ds4/tokenizer/token_type.json").is_file() {
            return;
        }
        let tokenizer = DeepSeekTokenizer::from_model_dir(&dir).expect("load Maya tokenizer");
        // IDs from Project Maya's tools/strata_tokenizer.py with parse_special=True.
        let corpus: [(&str, &[u32]); 5] = [
            (
                "def foo_1234():\r\n    return \"中文🙂\"\n",
                &[
                    3465, 52735, 65, 6895, 22, 24590, 204, 201, 361, 1354, 582, 21134, 80300, 227,
                    2701,
                ],
            ),
            (
                "<｜User｜>Solve 1234\n<think>雪</think>｜DSML｜",
                &[
                    128_803, 28218, 223, 6895, 22, 201, 128_821, 5537, 128_822, 128_825,
                ],
            ),
            (
                "e\u{0301}  日本語📦\t end\n",
                &[71, 17793, 262, 88768, 40267, 102, 200, 1522, 201],
            ),
            ("<｜begin▁of▁sentence｜>name", &[0, 2852]),
            (
                "sendmail@example.com\u{0001}  ١٢٣٤",
                &[
                    35397, 17647, 34, 30357, 2193, 192, 262, 63468, 76647, 127_056, 152, 100,
                ],
            ),
        ];
        for (text, expected) in corpus {
            let ids = tokenizer.encode(text).expect("encode sample");
            assert_eq!(ids, expected, "reference token IDs for {text:?}");
            assert_eq!(
                tokenizer.decode_all(&ids, false).expect("decode sample"),
                text
            );
            let mut decoder = tokenizer.incremental_decoder();
            let mut streamed = String::new();
            for id in ids {
                streamed.push_str(&decoder.push_token(id));
            }
            streamed.push_str(&decoder.flush());
            assert_eq!(streamed, text, "streamed decoding for {text:?}");
        }
    }
}
