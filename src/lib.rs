pub mod adapters;
pub mod cli;
pub mod config;
pub mod engine;
pub mod facade;
pub mod hooks;
pub mod mcp;
pub mod pinned_context;
pub mod pre_compact;
pub mod profiles;
pub mod proxy;
pub mod reload;
pub mod scoring;
pub mod skills;
pub mod state_blocks;
pub mod telemetry;

pub use config::BudgetTier;
pub use engine::{
    CompactionEngine, CompactionError, CompactionPlan, CompactionRequest, CompactionResult,
    CompactionStrategy, DeterministicOverflowFallback, GenericWireAdapter, OverflowFallback,
    StrategyOutput, TailKeepStrategy, WireAdapter,
};
pub use facade::{BuiltinProfile, CompactionRequestBuilder, Compactor, CompactorBuilder};
pub use hooks::{
    CompactionOutcome, CompactionTrigger, DiscoveredHooks, EvictedItem, EvictionAction,
    EvictionCategory, HOOK_SCHEMA_VERSION_V1, HookDecision, HookDefinition, HookDiscoveryConfig,
    HookEvent, HookExecutionRecord, HookRunner, HookSource, HookStatus, PinSummary, PinnedContext,
    PostCompactCallback, PostCompactInput, PostCompactOutput, PostCompactReport, PreCompactInput,
    PreCompactOutput, PreCompactReport, PreEvictCallback, PreEvictInput, PreEvictOutput,
    PreEvictReport, ProviderKind, RehydrateBlock, SkillRef,
};
pub use mcp::{DEFAULT_MCP_PROTOCOL_VERSION, McpServer, McpServerConfig};
pub use pinned_context::{
    MAX_PINNED_FILE_BYTES, MAX_PINNED_KEY_LEN, PINNED_CONTEXT_EVENT_SCHEMA_VERSION_V1,
    PINNED_CONTEXT_SCHEMA_VERSION_V1, PINNED_CONTEXT_UI_ACTIONS, PINNED_CONTEXT_UI_COMPONENT,
    PINNED_CONTEXT_UI_VERSION, PinnedContextActor, PinnedContextEntry, PinnedContextError,
    PinnedContextEvent, PinnedContextEventKind, PinnedContextInjectMode, PinnedContextKind,
    PinnedContextScope, PinnedContextSnapshot, PinnedContextStore, PinnedContextUiItem,
    PinnedContextUiPayload, PinnedContextUpsert, ResolvedPinnedEntry, SlashCommand,
    build_pinned_context_message, extract_message_pinned_keys, find_all_pinned_context_tags,
    inject_and_protect_pinned_context, is_pinned_context_message, parse_slash_command,
    read_pinned_file_bounded, render_snapshot_text, resolve_entry, resolve_entry_confined,
    validate_pinned_key,
};
pub use profiles::{CompactionLevel, CompactionProfile, ReasoningPolicy};
pub use scoring::{
    ChainedSalienceScorer, DEFAULT_SCORER_TIMEOUT_MS, DEFAULT_SYSTEMONE_SCORER_MODEL,
    ENV_AGENT_COMPACTION_SCORER_API_KEY, ENV_AGENT_COMPACTION_SCORER_API_KEY_FILE,
    ENV_AGENT_COMPACTION_SCORER_MODEL, FnScoreCache, GatewayScorer, GatewayScorerConfig,
    HeuristicScorer, HttpSalienceScorer, SalienceCompactionStrategy, SalienceConfig,
    SalienceScorer, ScaleCalibrator, ScoreCandidate, ScoreRequest, ScorerConfig, redact_json_value,
    redact_score_request, redact_secrets,
};
pub use state_blocks::{
    LiveStateEntry, StateKeyMatch, StateKeySource, SupersedeOutput, SupersededRecord,
    extract_live_state_entries, extract_state_key, normalize_state_key,
    supersede_keyed_state_blocks,
};
