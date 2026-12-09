//! DeepSeek-V4.1-Flash-1017 inference engine: prefix-cached paged MLA KV allocator,
//! server60 GPU model runner, and continuous-batching scheduler.

pub mod kv_block;
pub mod kv_cache;
pub mod lane;
pub mod metrics;
pub mod model;
mod nums;
pub mod prompt_lookup;
mod router_audit;
pub mod scheduler;
pub mod think_budget;
pub mod trace_dump;
pub mod vision;

pub use kv_block::{Effect, Event, FreeList, Phase, State, perform, step};
pub use kv_cache::{KV_BLOCK_TOKENS, PagedKvAllocator, PrefixHash};
pub use metrics::{EngineMetrics, LoadSnapshot, LoadWindowSnapshot};
pub use model::{
    MAX_RUNNER_TOKENS, RIG_ACTUAL_MAX_CONTEXT_TOKENS, RIG_SUPPORTED_CONTEXT_WINDOWS,
    RigModelRunner, validate_context_window,
};
pub use scheduler::{
    EngineHandle, EngineMode, GenerationRequest, RequestStats, StreamEvent,
    actual_max_context_tokens, available_output_tokens, validate_admission_bounds,
};
pub use think_budget::{THINK_GRACE, THINK_TINY_LIMIT, ThinkLimits};
pub use trace_dump::{
    StepTraceEvent, TraceToggleResult, active_trace_dir, is_trace_active, record_engine_step,
    record_http_request, toggle_trace_capture, trace_elapsed_ms,
};
pub use vision::{EncodedImage, VisionState};
