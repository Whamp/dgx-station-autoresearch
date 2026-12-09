//! Direct `HuggingFace` `tokenizer.json` wrapper with incremental UTF-8 streaming decoder.

use std::collections::HashMap;
use std::fs;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, ensure};
use serde::Deserialize;
use tokenizers::models::bpe::BPE;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::sequence::Sequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::{AddedToken, PreTokenizerWrapper, SplitDelimiterBehavior, Tokenizer};

/// `DeepSeek`-V4.1 tokenizer: the full tokenizer, a copy without added tokens for request
/// data, and the added-token strings to match in rendered prompts. Cheap to clone.
#[derive(Clone)]
pub struct DeepSeekTokenizer {
    inner: Arc<Tokenizer>,
    /// The same model, normalizer, pre-tokenizer and decoder with no added tokens, so
    /// control-token strings in request data encode as ordinary text.
    plain: Arc<Tokenizer>,
    literals: Arc<AddedLiterals>,
}

impl DeepSeekTokenizer {
    /// Load the tokenizer from a Project Maya pack or a checkpoint directory.
    ///
    /// # Errors
    /// Returns an error if no tokenizer is available or the file cannot be parsed.
    pub fn from_model_dir(model_dir: impl AsRef<Path>) -> Result<Self> {
        let path = ds_config::resolve_tokenizer_path(model_dir)?;
        let json = fs::read(&path).with_context(|| format!("read tokenizer {}", path.display()))?;
        let (tok, plain) = match Tokenizer::from_bytes(&json) {
            Ok(tokenizer) => (tokenizer, plain_tokenizer_from_json(&json)?),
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
        Ok(Self::from_parts(tok, plain))
    }

    /// Build the tokenizer from `tokenizer.json` text.
    ///
    /// # Errors
    /// Returns an error if the JSON is not a valid `HuggingFace` tokenizer.
    pub fn from_json_str(json: &str) -> Result<Self> {
        let tok = Tokenizer::from_bytes(json.as_bytes())
            .map_err(|e| anyhow!("failed to parse tokenizer json: {e}"))?;
        Ok(Self::from_parts(
            tok,
            plain_tokenizer_from_json(json.as_bytes())?,
        ))
    }

    fn from_parts(tok: Tokenizer, plain: Tokenizer) -> Self {
        Self {
            literals: Arc::new(AddedLiterals::new(&tok)),
            inner: Arc::new(tok),
            plain: Arc::new(plain),
        }
    }

    /// The underlying `HuggingFace` tokenizer, added tokens included.
    pub fn inner(&self) -> &Tokenizer {
        &self.inner
    }

    /// Encode `text` without adding special tokens; added-token strings become control tokens.
    ///
    /// # Errors
    /// Returns an error if tokenization fails.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self
            .inner
            .encode(text, false)
            .map_err(|e| anyhow!("tokenize failed: {e}"))?;
        Ok(enc.get_ids().to_vec())
    }

    /// Encode a rendered prompt in which the `data` byte ranges hold request data.
    ///
    /// An added-token string (such as `<think>` or `<｜end▁of▁sentence｜>`) inside a data
    /// range encodes as ordinary text, merged with the text around it; only the template's own
    /// copies outside the data ranges become control tokens. Without such a string in the data,
    /// this equals [`Self::encode`].
    ///
    /// `data` must be sorted, non-overlapping ranges on character boundaries of `prompt` that
    /// do not cut through a template control token, as [`crate::RenderedPrompt::data`] is.
    ///
    /// # Errors
    /// Returns an error if tokenization fails.
    pub fn encode_prompt(&self, prompt: &str, data: &[Range<usize>]) -> Result<Vec<u32>> {
        let data_has_literal = data
            .iter()
            .any(|r| self.literals.find(prompt, r.start, r.end).is_some());
        if data_has_literal {
            self.encode_with_data(prompt, data)
        } else {
            self.encode(prompt)
        }
    }

    /// Match added tokens only outside `data`, and encode the text between matches,
    /// data included, with the plain tokenizer.
    fn encode_with_data(&self, prompt: &str, data: &[Range<usize>]) -> Result<Vec<u32>> {
        let mut ids = Vec::with_capacity(prompt.len() / 3);
        let mut text_start = 0;
        let region_starts = std::iter::once(0).chain(data.iter().map(|r| r.end));
        let region_ends = data
            .iter()
            .map(|r| r.start)
            .chain(std::iter::once(prompt.len()));
        for (mut pos, end) in region_starts.zip(region_ends) {
            while let Some((found, id)) = self.literals.find(prompt, pos, end) {
                self.encode_plain(&prompt[text_start..found.start], &mut ids)?;
                ids.push(id);
                text_start = found.end;
                pos = found.end;
            }
        }
        self.encode_plain(&prompt[text_start..], &mut ids)?;
        Ok(ids)
    }

    fn encode_plain(&self, text: &str, ids: &mut Vec<u32>) -> Result<()> {
        if !text.is_empty() {
            let enc = self
                .plain
                .encode(text, false)
                .map_err(|e| anyhow!("tokenize failed: {e}"))?;
            ids.extend_from_slice(enc.get_ids());
        }
        Ok(())
    }

    /// Decode `ids` to text, dropping special tokens when `skip_special` is set.
    ///
    /// # Errors
    /// Returns an error if decoding fails.
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "mirrors Tokenizer::decode; called with a bool from ds-engine"
    )]
    pub fn decode_all(&self, ids: &[u32], skip_special: bool) -> Result<String> {
        self.inner
            .decode(ids, skip_special)
            .map_err(|e| anyhow!("decode failed: {e}"))
    }

    /// Start a streaming decoder that shares this tokenizer.
    pub fn incremental_decoder(&self) -> IncrementalDecoder {
        IncrementalDecoder {
            tokenizer: self.clone(),
            tokens: Vec::with_capacity(256),
            emitted_bytes: 0,
        }
    }
}

impl std::fmt::Debug for DeepSeekTokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeepSeekTokenizer")
            .field("vocab_size", &self.inner.get_vocab_size(true))
            .finish_non_exhaustive()
    }
}

/// The added-token strings of a tokenizer, found leftmost-longest like the `HuggingFace`
/// added-vocabulary matcher.
struct AddedLiterals {
    ids: HashMap<Box<str>, u32>,
    /// Each first character of a literal, with the distinct literal byte lengths, longest first.
    lengths_by_first: Vec<(char, Vec<usize>)>,
}

impl AddedLiterals {
    fn new(tokenizer: &Tokenizer) -> Self {
        let mut ids = HashMap::new();
        let mut lengths_by_first: Vec<(char, Vec<usize>)> = Vec::new();
        for (id, token) in tokenizer.get_added_tokens_decoder() {
            let Some(first) = token.content.chars().next() else {
                continue;
            };
            let len = token.content.len();
            match lengths_by_first.iter_mut().find(|(c, _)| *c == first) {
                Some((_, lengths)) => lengths.push(len),
                None => lengths_by_first.push((first, vec![len])),
            }
            ids.insert(token.content.into_boxed_str(), id);
        }
        for (_, lengths) in &mut lengths_by_first {
            lengths.sort_unstable_by(|a, b| b.cmp(a));
            lengths.dedup();
        }
        Self {
            ids,
            lengths_by_first,
        }
    }

    /// The leftmost-longest literal inside `text[from..end]`, with its token id.
    fn find(&self, text: &str, from: usize, end: usize) -> Option<(Range<usize>, u32)> {
        let hay = &text[..end];
        for (offset, c) in hay[from..].char_indices() {
            let Some((_, lengths)) = self.lengths_by_first.iter().find(|(f, _)| *f == c) else {
                continue;
            };
            let start = from + offset;
            for &len in lengths {
                if let Some(s) = hay.get(start..start + len)
                    && let Some(&id) = self.ids.get(s)
                {
                    return Some((start..start + len, id));
                }
            }
        }
        None
    }
}

/// Build a `HuggingFace` `tokenizer.json` tokenizer with its added tokens removed.
fn plain_tokenizer_from_json(json: &[u8]) -> Result<Tokenizer> {
    let mut value: serde_json::Value =
        serde_json::from_slice(json).context("parse tokenizer json")?;
    value
        .as_object_mut()
        .context("tokenizer json is not an object")?
        .insert("added_tokens".into(), serde_json::Value::Array(Vec::new()));
    Tokenizer::from_bytes(serde_json::to_vec(&value)?)
        .map_err(|e| anyhow!("failed to build plain tokenizer: {e}"))
}

#[derive(Deserialize)]
struct MayaTokenizerConfig {
    pre: String,
}

/// Load a Maya tokenizer pack as `(tokenizer, plain)`: `plain` has no added tokens.
fn load_maya_tokenizer(dir: &Path) -> Result<(Tokenizer, Tokenizer)> {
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
    let plain = tokenizer.clone();
    tokenizer.add_special_tokens(&control);
    tokenizer.add_tokens(&user_defined);
    Ok((tokenizer, plain))
}

/// UTF-8 safe incremental token-by-token decoder preserving `DeepSeek` special markers
/// (`<think>`, `</think>`, `｜DSML｜`) so the streaming parser sees exact boundaries.
#[derive(Debug)]
pub struct IncrementalDecoder {
    tokenizer: DeepSeekTokenizer,
    tokens: Vec<u32>,
    emitted_bytes: usize,
}

impl IncrementalDecoder {
    /// Add one token and return the newly completed text, or an empty string while a
    /// multi-byte UTF-8 character is still incomplete.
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

    /// Return any text not yet emitted, including an incomplete trailing character.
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
    use std::slice;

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

    /// Whitespace-split word-level tokenizer with one added token, `<think>` (id 5).
    fn tiny_tokenizer() -> DeepSeekTokenizer {
        DeepSeekTokenizer::from_json_str(
            r#"{
                "version": "1.0", "truncation": null, "padding": null,
                "added_tokens": [{"id": 5, "content": "<think>", "single_word": false,
                    "lstrip": false, "rstrip": false, "normalized": false, "special": true}],
                "normalizer": null, "pre_tokenizer": {"type": "Whitespace"},
                "post_processor": null, "decoder": null,
                "model": {"type": "WordLevel", "unk_token": "<unk>", "vocab":
                    {"<unk>": 0, "hello": 1, "<": 2, "think": 3, ">": 4, "<think>": 5}}
            }"#,
        )
        .expect("build tiny tokenizer")
    }

    #[test]
    fn encode_prompt_keeps_added_token_text_in_data_as_text() {
        let tokenizer = tiny_tokenizer();
        // Template "hello<think>", then data "hello <think>".
        let prompt = "hello<think>hello <think>";
        assert_eq!(
            tokenizer.encode(prompt).unwrap(),
            [1, 5, 1, 5],
            "plain encode"
        );
        assert_eq!(
            tokenizer
                .encode_prompt(prompt, slice::from_ref(&(12..25)))
                .unwrap(),
            [1, 5, 1, 2, 3, 4],
            "only the template's <think> is the added token"
        );
    }

    #[test]
    fn encode_prompt_without_literals_in_data_equals_encode() {
        let tokenizer = tiny_tokenizer();
        let prompt = "hello<think>hello think > hello<think>";
        let expected = tokenizer.encode(prompt).unwrap();
        // Every data range that holds no literal and does not cut the template's <think>,
        // with the split path also forced on it.
        let inside_literal = |i: usize| {
            prompt
                .match_indices("<think>")
                .any(|(s, _)| s < i && i < s + 7)
        };
        let ends: Vec<usize> = (0..=prompt.len()).filter(|&i| !inside_literal(i)).collect();
        for &start in &ends {
            for &end in ends.iter().filter(|&&end| end > start) {
                if prompt[start..end].contains("<think>") {
                    continue;
                }
                let range = start..end;
                let data = slice::from_ref(&range);
                assert_eq!(
                    tokenizer.encode_prompt(prompt, data).unwrap(),
                    expected,
                    "{data:?}"
                );
                assert_eq!(
                    tokenizer.encode_with_data(prompt, data).unwrap(),
                    expected,
                    "{data:?}"
                );
            }
        }
    }

    #[test]
    fn maya_encode_prompt_treats_data_control_strings_as_text() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(ds_config::DEFAULT_MODEL_DIR);
        if !dir.join("maya-ds4/tokenizer/token_type.json").is_file() {
            return;
        }
        let tokenizer = DeepSeekTokenizer::from_model_dir(&dir).expect("load Maya tokenizer");

        // Literal-free data: the split path gives the same ids as the full-prompt encoder.
        let user = "Fix src/main.rs:\n\n    fn main() { println!(\"雪 1234\"); }\n";
        let prompt = format!("<｜begin▁of▁sentence｜><｜User｜>{user}<｜Assistant｜><think>");
        let start = prompt.find(user).unwrap();
        let range = start..start + user.len();
        let data = slice::from_ref(&range);
        let expected = tokenizer.encode(&prompt).unwrap();
        assert_eq!(
            tokenizer.encode_prompt(&prompt, data).unwrap(),
            expected,
            "fast path"
        );
        assert_eq!(
            tokenizer.encode_with_data(&prompt, data).unwrap(),
            expected,
            "split path"
        );

        // A data <think>, </think>, ｜DSML｜ or EOS string is text; the template's <think> is not.
        let user = "Show `<think>` and </think>, ｜DSML｜ and <｜end▁of▁sentence｜>.";
        let prompt = format!("<｜User｜>{user}<｜Assistant｜><think>");
        let start = prompt.find(user).unwrap();
        let range = start..start + user.len();
        let data = slice::from_ref(&range);
        let ids = tokenizer.encode_prompt(&prompt, data).unwrap();
        // <｜end▁of▁sentence｜>, <｜User｜>, <｜Assistant｜>, <think>, </think>, ｜DSML｜.
        let control_ids = [1, 128_803, 128_804, 128_821, 128_822, 128_825];
        let control: Vec<u32> = ids
            .iter()
            .copied()
            .filter(|id| control_ids.contains(id))
            .collect();
        assert_eq!(
            control,
            [128_803, 128_804, 128_821],
            "only template control tokens"
        );
        assert_eq!(
            tokenizer.decode_all(&ids, false).unwrap(),
            prompt,
            "round trip"
        );
    }
}
