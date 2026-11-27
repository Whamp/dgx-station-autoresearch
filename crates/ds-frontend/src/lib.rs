//! Direct DeepSeek-V4.1 frontend: Responses API types, arena-backed hardcoded template
//! formatter (no template parser), streaming `<think>` + DSML parser, and tokenizer.

pub mod parser;
pub mod template;
pub mod tokenizer;
pub mod types;

pub use parser::{DeepSeekV41OutputParser, ParsedEvent};
pub use template::format_deepseek_v41_prompt;
pub use tokenizer::{DeepSeekTokenizer, IncrementalDecoder};
pub use types::*;
