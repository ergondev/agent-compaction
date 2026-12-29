use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::{Map, Value};

use crate::engine::{
    CompactionEngine, CompactionError, CompactionRequest, CompactionResult,
    DeterministicOverflowFallback, GenericWireAdapter, generate_compaction_id,
};
use crate::hooks::{
    CompactionOutcome, CompactionTrigger, HookDiscoveryConfig, HookRunner, PostCompactCallback,
    PreEvictCallback, ProviderKind, SkillRef,
};
use crate::pinned_context::{PinnedContextEntry, PinnedContextStore};
use crate::profiles::CompactionProfile;
use crate::scoring::{
    GatewayScorerConfig, HeuristicScorer, SalienceCompactionStrategy, SalienceConfig,
    SalienceScorer,
};
use crate::state_blocks::{SupersedeOutput, normalize_state_key, supersede_keyed_state_blocks};

/// Built-in role compaction profile preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BuiltinProfile {
    Inbox,
    Orchestrator,
    Worker,
}

impl BuiltinProfile {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Inbox => "inbox",
            Self::Orchestrator => "orchestrator",
            Self::Worker => "worker",
        }
    }

    pub fn into_profile(self) -> CompactionProfile {
        CompactionProfile::builtin(self.as_str())
            .expect("built-in compaction profile preset must exist")
    }
}

/// Fluent builder for [`Compactor`].
#[derive(Default)]
pub struct CompactorBuilder {
    profile: Option<CompactionProfile>,
    profile_dir: Option<PathBuf>,
    salience_config: Option<SalienceConfig>,
    scorer: Option<Arc<dyn SalienceScorer>>,
    hooks_dir: Option<PathBuf>,
    hook_runner: Option<HookRunner>,
    live_state_superseding: Option<bool>,
    default_provider: ProviderKind,
    in_process_pre_evict: Vec<Arc<dyn PreEvictCallback>>,
    in_process_post_compact: Vec<Arc<dyn PostCompactCallback>>,
    pinned_context_store: Option<PinnedContextStore>,
}

impl CompactorBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets an explicit compaction profile for requests that do not supply one.
    pub fn with_profile(mut self, profile: CompactionProfile) -> Self {
        self.profile = Some(profile);
        self
    }

    /// Selects a built-in role preset (`Inbox`, `Orchestrator`, or `Worker`).
    pub fn with_builtin_profile(mut self, preset: BuiltinProfile) -> Self {
        self.profile = Some(preset.into_profile());
        self
    }

    /// Configures a directory containing custom JSON profile files (`<name>.json`).
    pub fn with_profile_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.profile_dir = Some(dir.into());
        self
    }

    /// Overrides the [`SalienceConfig`] passed to [`SalienceCompactionStrategy`].
    ///
    /// When omitted, a profile-tuned config is derived from the selected profile (or defaults).
    pub fn with_salience_config(mut self, config: SalienceConfig) -> Self {
        self.salience_config = Some(config);
        self
    }

    /// Supplies a custom pluggable [`SalienceScorer`] (for example wrapping an `agent-gateway`
    /// SDK client or local model).
    pub fn with_scorer(mut self, scorer: Arc<dyn SalienceScorer>) -> Self {
        self.scorer = Some(scorer);
        self
    }

    /// Convenience helper configuring a [`crate::scoring::GatewayScorer`] targeting an
    /// OpenAI-compatible `/v1/chat/completions` endpoint with optional heuristic fallback.
    pub fn with_gateway_scorer(mut self, config: GatewayScorerConfig) -> Self {
        self.scorer = Some(Arc::new(config.build()));
        self
    }

    /// Discovers drop-in hooks under `<dir>/hooks.d/{pre-compact,pre-evict,post-compact}/`.
    pub fn with_hooks_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.hooks_dir = Some(dir.into());
        self
    }

    /// Supplies a pre-configured [`HookRunner`]. In-process callbacks registered on this builder
    /// are appended to it so drop-in and in-process hooks run seamlessly together.
    pub fn with_hook_runner(mut self, runner: HookRunner) -> Self {
        self.hook_runner = Some(runner);
        self
    }

    /// Sets the default [`ProviderKind`] for the underlying wire adapter.
    pub fn with_default_provider(mut self, provider: ProviderKind) -> Self {
        self.default_provider = provider;
        self
    }

    /// Explicitly enables or disables keyed live-state superseding for all compactions run
    /// through this [`Compactor`].
    pub fn with_live_state_superseding(mut self, enabled: bool) -> Self {
        self.live_state_superseding = Some(enabled);
        self
    }

    /// Registers an in-process [`PreEvictCallback`] invoked directly in Rust without spawning a
    /// subprocess.
    pub fn with_in_process_pre_evict(mut self, callback: Arc<dyn PreEvictCallback>) -> Self {
        self.in_process_pre_evict.push(callback);
        self
    }

    /// Registers an in-process [`PostCompactCallback`] invoked directly in Rust without spawning
    /// a subprocess.
    pub fn with_in_process_post_compact(mut self, callback: Arc<dyn PostCompactCallback>) -> Self {
        self.in_process_post_compact.push(callback);
        self
    }

    /// Configures a [`PinnedContextStore`] whose effective global + thread entries are merged
    /// into every compaction request executed through this [`Compactor`].
    pub fn with_pinned_context_store(mut self, store: PinnedContextStore) -> Self {
        self.pinned_context_store = Some(store);
        self
    }

    /// Validates configuration and constructs a ready-to-use [`Compactor`].
    pub fn build(self) -> Result<Compactor, CompactionError> {
        if let Some(profile) = &self.profile {
            profile
                .validate()
                .map_err(CompactionError::StrategyFailed)?;
        }

        let mut hook_runner = match (self.hook_runner, self.hooks_dir) {
            (Some(runner), _) => runner,
            (None, Some(dir)) => {
                HookRunner::from_config(&HookDiscoveryConfig::default().with_config_dir(dir))
            }
            (None, None) => HookRunner::default(),
        };

        for cb in self.in_process_pre_evict {
            hook_runner = hook_runner.with_in_process_pre_evict(cb);
        }
        for cb in self.in_process_post_compact {
            hook_runner = hook_runner.with_in_process_post_compact(cb);
        }

        let salience_config = self
            .salience_config
            .or_else(|| {
                self.profile
                    .as_ref()
                    .map(CompactionProfile::salience_config)
            })
            .unwrap_or_default();

        let scorer: Box<dyn SalienceScorer> = match self.scorer {
            Some(s) => Box::new(s),
            None => Box::new(HeuristicScorer),
        };

        let strategy = SalienceCompactionStrategy::new(scorer, salience_config);
        let mut engine = CompactionEngine::new(
            hook_runner,
            Box::new(GenericWireAdapter::new(self.default_provider)),
            Box::new(strategy),
            Some(Box::new(DeterministicOverflowFallback)),
        );
        if let Some(enabled) = self.live_state_superseding {
            engine = engine.with_live_state_superseding(enabled);
        }

        Ok(Compactor {
            engine,
            profile: self.profile,
            profile_dir: self.profile_dir,
            pinned_context_store: self.pinned_context_store,
        })
    }
}

/// High-level Rust library facade for embedding `agent-compaction` directly inside host services.
pub struct Compactor {
    engine: CompactionEngine,
    profile: Option<CompactionProfile>,
    profile_dir: Option<PathBuf>,
    pinned_context_store: Option<PinnedContextStore>,
}

impl Compactor {
    /// Creates a new [`CompactorBuilder`].
    pub fn builder() -> CompactorBuilder {
        CompactorBuilder::new()
    }

    pub fn profile(&self) -> Option<&CompactionProfile> {
        self.profile.as_ref()
    }

    pub fn profile_dir(&self) -> Option<&Path> {
        self.profile_dir.as_deref()
    }

    pub fn engine(&self) -> &CompactionEngine {
        &self.engine
    }

    pub fn hook_runner(&self) -> &HookRunner {
        self.engine.hook_runner()
    }

    /// Resolves a profile by name from the configured `profile_dir` (`<name>.json`),
    /// falling back to built-in presets or direct file paths.
    pub fn resolve_profile(&self, name: &str) -> Result<CompactionProfile, CompactionError> {
        if let Some(dir) = &self.profile_dir {
            let candidate = dir.join(format!("{}.json", name.trim()));
            if candidate.is_file() {
                return CompactionProfile::resolve(&candidate.display().to_string())
                    .map_err(CompactionError::StrategyFailed);
            }
        }
        CompactionProfile::resolve(name).map_err(CompactionError::StrategyFailed)
    }

    /// Runs a full compaction pass asynchronously.
    ///
    /// This method does not depend on a specific async runtime and can be `.await`ed on any
    /// executor. For synchronous callers, use [`Self::compact_sync`].
    pub async fn compact(
        &self,
        request: CompactionRequest,
    ) -> Result<CompactionResult, CompactionError> {
        self.compact_sync(request)
    }

    /// Runs a full compaction pass synchronously.
    pub fn compact_sync(
        &self,
        mut request: CompactionRequest,
    ) -> Result<CompactionResult, CompactionError> {
        if request.profile.is_none()
            && let Some(profile) = &self.profile
        {
            request.profile = Some(profile.clone());
        }
        if let Some(store) = &self.pinned_context_store {
            let tid = request
                .thread_id
                .as_deref()
                .or(Some(request.session_id.as_str()));
            if let Ok(resolved) = store.effective_entries(tid, None) {
                for r in resolved {
                    if !request
                        .pinned_context
                        .iter()
                        .any(|e| e.scope == r.entry.scope && e.key == r.entry.key)
                    {
                        request.pinned_context.push(r.entry);
                    }
                }
            }
        }
        let result = self.engine.compact(request);
        if result.outcome == CompactionOutcome::Error {
            return Err(CompactionError::StrategyFailed(
                result
                    .reason
                    .unwrap_or_else(|| "compaction failed".to_owned()),
            ));
        }
        Ok(result)
    }

    /// Lightweight state-only pass that supersedes duplicate keyed live-state blocks without
    /// invoking salience scoring or hooks.
    pub fn supersede_live_state_only(
        &self,
        messages: &[Value],
        protected_indices: &BTreeSet<usize>,
    ) -> SupersedeOutput {
        supersede_keyed_state_blocks(messages, protected_indices)
    }
}

/// Fluent builder for [`CompactionRequest`].
#[derive(Debug, Clone)]
pub struct CompactionRequestBuilder {
    compaction_id: Option<String>,
    session_id: String,
    thread_id: Option<String>,
    parent_thread_id: Option<String>,
    run_id: Option<String>,
    project: Option<String>,
    provider: ProviderKind,
    model: String,
    trigger: CompactionTrigger,
    tokens_before: Option<u64>,
    target_tokens: u64,
    cwd: Option<String>,
    transcript_path: Option<String>,
    issue_ids: Vec<String>,
    active_skills: Vec<SkillRef>,
    rehydrate_budget_tokens: Option<u64>,
    profile: Option<CompactionProfile>,
    pinned_context: Vec<PinnedContextEntry>,
    messages: Vec<Value>,
    state_key_override: Option<String>,
}

impl Default for CompactionRequestBuilder {
    fn default() -> Self {
        Self {
            compaction_id: None,
            session_id: "default".to_owned(),
            thread_id: None,
            parent_thread_id: None,
            run_id: None,
            project: None,
            provider: ProviderKind::Generic,
            model: "unknown".to_owned(),
            trigger: CompactionTrigger::Auto,
            tokens_before: None,
            target_tokens: 120_000,
            cwd: None,
            transcript_path: None,
            issue_ids: Vec::new(),
            active_skills: Vec::new(),
            rehydrate_budget_tokens: None,
            profile: None,
            pinned_context: Vec::new(),
            messages: Vec::new(),
            state_key_override: None,
        }
    }
}

impl CompactionRequest {
    /// Creates a new fluent [`CompactionRequestBuilder`].
    pub fn builder() -> CompactionRequestBuilder {
        CompactionRequestBuilder::new()
    }
}

impl CompactionRequestBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn messages(mut self, messages: Vec<Value>) -> Self {
        self.messages = messages;
        self
    }

    pub fn provider(mut self, provider: ProviderKind) -> Self {
        self.provider = provider;
        self
    }

    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }

    pub fn session_id(mut self, session_id: impl Into<String>) -> Self {
        self.session_id = session_id.into();
        self
    }

    pub fn thread_id(mut self, thread_id: impl Into<String>) -> Self {
        self.thread_id = Some(thread_id.into());
        self
    }

    pub fn parent_thread_id(mut self, parent_thread_id: impl Into<String>) -> Self {
        self.parent_thread_id = Some(parent_thread_id.into());
        self
    }

    pub fn run_id(mut self, run_id: impl Into<String>) -> Self {
        self.run_id = Some(run_id.into());
        self
    }

    pub fn project(mut self, project: impl Into<String>) -> Self {
        self.project = Some(project.into());
        self
    }

    pub fn trigger(mut self, trigger: CompactionTrigger) -> Self {
        self.trigger = trigger;
        self
    }

    pub fn token_budget(mut self, target_tokens: u64) -> Self {
        self.target_tokens = target_tokens;
        self
    }

    pub fn tokens_before(mut self, tokens_before: u64) -> Self {
        self.tokens_before = Some(tokens_before);
        self
    }

    pub fn compaction_id(mut self, compaction_id: impl Into<String>) -> Self {
        self.compaction_id = Some(compaction_id.into());
        self
    }

    pub fn cwd(mut self, cwd: impl Into<String>) -> Self {
        self.cwd = Some(cwd.into());
        self
    }

    pub fn transcript_path(mut self, transcript_path: impl Into<String>) -> Self {
        self.transcript_path = Some(transcript_path.into());
        self
    }

    pub fn issue_ids(mut self, issue_ids: Vec<String>) -> Self {
        self.issue_ids = issue_ids;
        self
    }

    pub fn active_skills(mut self, active_skills: Vec<SkillRef>) -> Self {
        self.active_skills = active_skills;
        self
    }

    pub fn rehydrate_budget_tokens(mut self, budget: u64) -> Self {
        self.rehydrate_budget_tokens = Some(budget);
        self
    }

    pub fn profile(mut self, profile: CompactionProfile) -> Self {
        self.profile = Some(profile);
        self
    }

    pub fn pinned_context(mut self, pinned_context: Vec<PinnedContextEntry>) -> Self {
        self.pinned_context = pinned_context;
        self
    }

    /// Stamps `metadata.state_key` onto the latest message when `messages` is non-empty and the
    /// key passes [`normalize_state_key`].
    pub fn state_key_override(mut self, state_key: impl Into<String>) -> Self {
        self.state_key_override = Some(state_key.into());
        self
    }

    pub fn build(mut self) -> CompactionRequest {
        if let Some(raw_key) = self.state_key_override.take()
            && let Some(key) = normalize_state_key(&raw_key)
            && let Some(Value::Object(last_obj)) = self.messages.last_mut()
        {
            let metadata = last_obj
                .entry("metadata")
                .or_insert_with(|| Value::Object(Map::new()));
            if let Value::Object(meta_map) = metadata {
                meta_map.insert("state_key".to_owned(), Value::String(key));
            }
        }

        CompactionRequest {
            compaction_id: self
                .compaction_id
                .or_else(|| Some(generate_compaction_id())),
            session_id: self.session_id,
            thread_id: self.thread_id,
            parent_thread_id: self.parent_thread_id,
            run_id: self.run_id,
            project: self.project,
            provider: self.provider,
            model: self.model,
            trigger: self.trigger,
            tokens_before: self.tokens_before,
            target_tokens: self.target_tokens,
            cwd: self.cwd,
            transcript_path: self.transcript_path,
            issue_ids: self.issue_ids,
            active_skills: self.active_skills,
            rehydrate_budget_tokens: self.rehydrate_budget_tokens,
            profile: self.profile,
            pinned_context: self.pinned_context,
            messages: self.messages,
        }
    }
}
