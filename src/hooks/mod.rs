pub mod discovery;
pub mod runner;
pub mod schema;

pub use discovery::{
    DiscoveredHooks, HookDefinition, HookDiscoveryConfig, HookSource, default_config_dir,
    discover_hooks,
};
pub use runner::{
    HookExecutionRecord, HookRunner, HookStatus, PostCompactCallback, PostCompactReport,
    PreCompactReport, PreEvictCallback, PreEvictReport,
};
pub use schema::{
    CompactionOutcome, CompactionTrigger, DEFAULT_HOOK_TIMEOUT_MS, EvictedItem, EvictionAction,
    EvictionCategory, HOOK_SCHEMA_VERSION_V1, HookDecision, HookEvent,
    MAX_EVICTED_ITEM_CONTENT_BYTES, PinSummary, PinnedContext, PostCompactInput, PostCompactOutput,
    PreCompactInput, PreCompactOutput, PreEvictInput, PreEvictOutput, ProviderKind, RehydrateBlock,
    SkillRef, extract_evicted_content_preview, truncate_utf8_bytes,
};
