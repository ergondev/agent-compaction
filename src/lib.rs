pub mod adapters;
pub mod cli;
pub mod config;
pub mod engine;
pub mod facade;
pub mod hooks;
pub mod mcp;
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
pub use profiles::{CompactionLevel, CompactionProfile, ReasoningPolicy};
pub use scoring::{
    ChainedSalienceScorer, DEFAULT_SCORER_TIMEOUT_MS, FnScoreCache, GatewayScorer,
    GatewayScorerConfig, HeuristicScorer, HttpSalienceScorer, SalienceCompactionStrategy,
    SalienceConfig, SalienceScorer, ScaleCalibrator, ScoreCandidate, ScoreRequest, ScorerConfig,
};
pub use state_blocks::{
    LiveStateEntry, StateKeyMatch, StateKeySource, SupersedeOutput, SupersededRecord,
    extract_state_key, normalize_state_key, supersede_keyed_state_blocks,
};
