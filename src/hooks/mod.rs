pub mod discovery;
pub mod runner;
pub mod schema;

pub use discovery::{
    DiscoveredHooks, HookDefinition, HookDiscoveryConfig, HookSource, default_config_dir,
    discover_hooks,
};
pub use runner::{
    HookExecutionRecord, HookRunner, HookStatus, PostCompactReport, PreCompactReport,
};
pub use schema::{
    CompactionOutcome, CompactionTrigger, DEFAULT_HOOK_TIMEOUT_MS, HOOK_SCHEMA_VERSION_V1,
    HookDecision, HookEvent, PinnedContext, PostCompactInput, PostCompactOutput, PreCompactInput,
    PreCompactOutput, ProviderKind, RehydrateBlock, SkillRef,
};
