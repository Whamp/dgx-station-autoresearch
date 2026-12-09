//! Direct DeepSeek-V4.1 frontend: Responses API types, arena-backed hardcoded template
//! formatter (no template parser), streaming `<think>` + DSML parser, and tokenizer.

mod nums;
pub mod parser;
pub mod template;
pub mod tokenizer;
mod tool_recovery;
pub mod types;
pub mod vision;

pub use parser::{DeepSeekV41OutputParser, ParsedEvent};
pub use template::{RenderedPrompt, format_deepseek_v41_prompt, render_deepseek_v41_prompt};
pub use tokenizer::{DeepSeekTokenizer, IncrementalDecoder};
pub use tool_recovery::ToolCatalog;
pub use types::*;
pub use vision::{PreparedImage, decode_image_url, preprocess_image_bytes};
