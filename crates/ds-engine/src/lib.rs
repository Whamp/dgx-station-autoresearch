//! DeepSeek-V4.1-Flash-1017 inference engine: prefix-cached paged MLA KV allocator,
//! GB300 SM103 GPU model runner, and continuous-batching scheduler.

pub mod kv_cache;
pub mod model;
pub mod scheduler;

pub use kv_cache::{KV_BLOCK_TOKENS, PagedKvAllocator, PrefixHash};
pub use model::Gb300ModelRunner;
pub use scheduler::{EngineHandle, EngineMode, GenerationRequest, StreamEvent};
