use std::collections::{BTreeSet, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

use crate::adapters::{DecodedPayload, WireFormat, estimate_value_tokens};
use crate::hooks::{
    CompactionOutcome, CompactionTrigger, HOOK_SCHEMA_VERSION_V1, HookEvent, HookRunner,
    PinnedContext, PostCompactInput, PostCompactReport, PreCompactInput, PreCompactReport,
    ProviderKind, RehydrateBlock, SkillRef,
};
use crate::profiles::CompactionProfile;
use crate::scoring::{
    SalienceCompactionStrategy, apply_profile_prescore_transform, compact_deterministic_overflow,
};
use crate::skills::detect_protected_skill_spans;
use crate::state_blocks::{LiveStateEntry, SupersededRecord, supersede_keyed_state_blocks};

static COMPACTION_SEQ: AtomicU64 = AtomicU64::new(1);

/// Errors returned by wire adapters, compaction strategies, or overflow fallbacks.
#[derive(Debug, Error)]
pub enum CompactionError {
    #[error("wire adapter error: {0}")]
    WireAdapter(String),
    #[error("compaction strategy failed: {0}")]
    StrategyFailed(String),
    #[error("overflow fallback failed: {0}")]
    FallbackFailed(String),
}

/// Translates provider-specific wire payloads to/from canonical JSON messages.
pub trait WireAdapter: Send + Sync {
    fn provider(&self) -> ProviderKind;

    fn format(&self) -> WireFormat {
        WireFormat::Generic
    }

    fn decode_messages(&self, raw: Value) -> Result<Vec<Value>, CompactionError>;

    fn encode_messages(&self, messages: Vec<Value>) -> Result<Value, CompactionError>;

    /// Decodes a full wire payload while preserving the outer envelope for lossless round-trip.
    fn decode_payload(&self, raw: Value) -> Result<DecodedPayload, CompactionError> {
        let envelope = match &raw {
            Value::Object(obj) => {
                let mut cloned = obj.clone();
                if cloned.contains_key("messages") {
                    cloned.insert("messages".to_owned(), Value::Array(Vec::new()));
                }
                Value::Object(cloned)
            }
            Value::Array(_) => Value::Array(Vec::new()),
            _ => Value::Array(Vec::new()),
        };
        let messages = self.decode_messages(raw)?;
        Ok(DecodedPayload {
            format: self.format(),
            messages,
            envelope,
            overhead_tokens: 0,
        })
    }

    /// Re-encodes compacted messages back into the original outer envelope losslessly.
    fn encode_payload(
        &self,
        mut envelope: Value,
        messages: Vec<Value>,
    ) -> Result<Value, CompactionError> {
        match &mut envelope {
            Value::Object(obj) => {
                obj.insert("messages".to_owned(), Value::Array(messages));
                Ok(envelope)
            }
            Value::Array(_) => Ok(Value::Array(messages)),
            _ => self.encode_messages(messages),
        }
    }

    fn estimate_tokens(&self, messages: &[Value]) -> u64 {
        messages
            .iter()
            .map(crate::adapters::estimate_value_tokens)
            .sum()
    }
}

/// Default provider-agnostic wire adapter operating on JSON message arrays.
#[derive(Debug, Clone, Copy, Default)]
pub struct GenericWireAdapter {
    provider: ProviderKind,
}

impl GenericWireAdapter {
    pub fn new(provider: ProviderKind) -> Self {
        Self { provider }
    }
}

impl WireAdapter for GenericWireAdapter {
    fn provider(&self) -> ProviderKind {
        self.provider
    }

    fn decode_messages(&self, raw: Value) -> Result<Vec<Value>, CompactionError> {
        match raw {
            Value::Array(items) => Ok(items),
            Value::Object(mut obj) => match obj.remove("messages") {
                Some(Value::Array(items)) => Ok(items),
                _ => Err(CompactionError::WireAdapter(
                    "expected a JSON array or object with a 'messages' array".to_owned(),
                )),
            },
            _ => Err(CompactionError::WireAdapter(
                "expected a JSON array or object with a 'messages' array".to_owned(),
            )),
        }
    }

    fn encode_messages(&self, messages: Vec<Value>) -> Result<Value, CompactionError> {
        Ok(Value::Array(messages))
    }
}

/// Inputs supplied to a `CompactionStrategy` or `OverflowFallback`.
#[derive(Debug, Clone)]
pub struct CompactionPlan<'a> {
    pub provider: ProviderKind,
    pub model: &'a str,
    pub trigger: CompactionTrigger,
    pub target_tokens: u64,
    pub messages: &'a [Value],
    pub protect_indices: &'a BTreeSet<usize>,
    pub protect_tool_use_ids: &'a HashSet<String>,
    pub pinned_context: &'a [PinnedContext],
}

/// Output produced by a `CompactionStrategy` or `OverflowFallback`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StrategyOutput {
    pub messages: Vec<Value>,
    pub tokens_after: u64,
    pub compacted_summary: Option<String>,
}

/// Pluggable primary compaction strategy (e.g. model-assisted summarization or pruning).
pub trait CompactionStrategy: Send + Sync {
    fn compact(&self, plan: &CompactionPlan<'_>) -> Result<StrategyOutput, CompactionError>;

    /// Compacts using an optional role-profile `preserve_recent` override.
    /// Strategies without a `preserve_recent` knob default to calling `compact`.
    fn compact_with_preserve_recent(
        &self,
        plan: &CompactionPlan<'_>,
        _preserve_recent: Option<usize>,
    ) -> Result<StrategyOutput, CompactionError> {
        self.compact(plan)
    }
}

/// Deterministic fallback invoked when the primary strategy fails.
pub trait OverflowFallback: Send + Sync {
    fn fallback(&self, plan: &CompactionPlan<'_>) -> Result<StrategyOutput, CompactionError>;

    /// Runs the fallback using an optional role-profile `preserve_recent` override.
    fn fallback_with_preserve_recent(
        &self,
        plan: &CompactionPlan<'_>,
        _preserve_recent: Option<usize>,
    ) -> Result<StrategyOutput, CompactionError> {
        self.fallback(plan)
    }
}

/// Built-in deterministic strategy that preserves protected messages and keeps the newest
/// messages fitting within `target_tokens`.
#[derive(Debug, Clone, Copy, Default)]
pub struct TailKeepStrategy;

impl CompactionStrategy for TailKeepStrategy {
    fn compact(&self, plan: &CompactionPlan<'_>) -> Result<StrategyOutput, CompactionError> {
        Ok(compact_tail_preserving_protected(plan))
    }
}

/// Built-in deterministic overflow fallback that preserves protected messages, active skills,
/// and atomic tool_use/tool_result pairs while fitting within `target_tokens`.
#[derive(Debug, Clone, Copy, Default)]
pub struct DeterministicOverflowFallback;

impl OverflowFallback for DeterministicOverflowFallback {
    fn fallback(&self, plan: &CompactionPlan<'_>) -> Result<StrategyOutput, CompactionError> {
        Ok(compact_deterministic_overflow(plan, 6, 300))
    }

    fn fallback_with_preserve_recent(
        &self,
        plan: &CompactionPlan<'_>,
        preserve_recent: Option<usize>,
    ) -> Result<StrategyOutput, CompactionError> {
        Ok(compact_deterministic_overflow(
            plan,
            preserve_recent.unwrap_or(6),
            300,
        ))
    }
}

fn compact_tail_preserving_protected(plan: &CompactionPlan<'_>) -> StrategyOutput {
    let mut keep_indices = BTreeSet::new();
    let pinned_messages: Vec<Value> = plan
        .pinned_context
        .iter()
        .map(|pin| {
            serde_json::json!({
                "role": "system",
                "id": pin.id,
                "content": pin.text,
                "pinned": true,
            })
        })
        .collect();

    // Account for pinned_context token cost before selecting non-protected tail messages.
    let mut used_tokens: u64 = pinned_messages.iter().map(estimate_value_tokens).sum();

    // Always preserve protected indices and messages carrying protected tool_use IDs.
    for (idx, msg) in plan.messages.iter().enumerate() {
        if plan.protect_indices.contains(&idx)
            || message_matches_protected_tool_id(msg, plan.protect_tool_use_ids)
        {
            keep_indices.insert(idx);
            used_tokens = used_tokens.saturating_add(estimate_value_tokens(msg));
        }
    }

    // Fill remaining token budget from newest to oldest.
    for (idx, msg) in plan.messages.iter().enumerate().rev() {
        if keep_indices.contains(&idx) {
            continue;
        }
        let cost = estimate_value_tokens(msg);
        if used_tokens.saturating_add(cost) <= plan.target_tokens {
            keep_indices.insert(idx);
            used_tokens = used_tokens.saturating_add(cost);
        }
    }

    let kept_count = keep_indices.len();
    let dropped_count = plan.messages.len().saturating_sub(kept_count);

    let mut messages = Vec::with_capacity(kept_count + pinned_messages.len());
    messages.extend(pinned_messages);
    for idx in keep_indices {
        messages.push(plan.messages[idx].clone());
    }

    let tokens_after: u64 = messages.iter().map(estimate_value_tokens).sum();

    let summary = if dropped_count > 0 {
        Some(format!(
            "Compacted {dropped_count} earlier message(s); retained {kept_count} message(s)."
        ))
    } else {
        None
    };

    StrategyOutput {
        messages,
        tokens_after,
        compacted_summary: summary,
    }
}

/// Checks whether `msg` references any ID in `protected_ids` using exact ID boundaries.
/// Never uses raw substring `.contains()` so `toolu_1` cannot match `toolu_123`.
pub fn message_matches_protected_tool_id(msg: &Value, protected_ids: &HashSet<String>) -> bool {
    if protected_ids.is_empty() {
        return false;
    }
    let mut found = false;
    visit_tool_id_fields(msg, &mut |id| {
        if protected_ids.contains(id) {
            found = true;
        }
    });
    found
}

/// Recursively visits exact string values stored under tool-call / tool-result ID keys.
pub(crate) fn visit_tool_id_fields<F>(value: &Value, visitor: &mut F)
where
    F: FnMut(&str),
{
    match value {
        Value::Object(map) => {
            for (key, val) in map {
                if matches!(
                    key.as_str(),
                    "id" | "tool_use_id" | "tool_call_id" | "call_id" | "toolUseId" | "toolCallId"
                ) && let Some(s) = val.as_str()
                {
                    visitor(s);
                }
                visit_tool_id_fields(val, visitor);
            }
        }
        Value::Array(items) => {
            for item in items {
                visit_tool_id_fields(item, visitor);
            }
        }
        _ => {}
    }
}

/// Request passed to `CompactionEngine::compact`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactionRequest {
    pub compaction_id: Option<String>,
    pub session_id: String,
    pub thread_id: Option<String>,
    pub parent_thread_id: Option<String>,
    pub run_id: Option<String>,
    pub project: Option<String>,
    pub provider: ProviderKind,
    pub model: String,
    pub trigger: CompactionTrigger,
    pub tokens_before: Option<u64>,
    pub target_tokens: u64,
    pub cwd: Option<String>,
    pub transcript_path: Option<String>,
    #[serde(default)]
    pub issue_ids: Vec<String>,
    #[serde(default)]
    pub active_skills: Vec<SkillRef>,
    #[serde(default)]
    pub rehydrate_budget_tokens: Option<u64>,
    #[serde(default)]
    pub profile: Option<CompactionProfile>,
    #[serde(default)]
    pub messages: Vec<Value>,
}

/// Full result returned by `CompactionEngine::compact`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompactionResult {
    pub compaction_id: String,
    pub outcome: CompactionOutcome,
    pub reason: Option<String>,
    pub tokens_before: u64,
    pub tokens_after: u64,
    pub duration_ms: u64,
    #[serde(default)]
    pub protected_count: usize,
    #[serde(default)]
    pub dropped_count: usize,
    pub compacted_summary: Option<String>,
    pub messages: Vec<Value>,
    pub rehydrate_blocks: Vec<RehydrateBlock>,
    pub reload_skills: Vec<SkillRef>,
    pub pre_compact_report: PreCompactReport,
    pub post_compact_report: PostCompactReport,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub superseded: Vec<SupersededRecord>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub live_state: Vec<LiveStateEntry>,
}

/// End-to-end compaction pipeline integrating `PreCompact`, strategy/fallback, and `PostCompact`.
pub struct CompactionEngine {
    hook_runner: HookRunner,
    adapter: Box<dyn WireAdapter>,
    strategy: Box<dyn CompactionStrategy>,
    fallback: Option<Box<dyn OverflowFallback>>,
}

impl CompactionEngine {
    pub fn new(
        hook_runner: HookRunner,
        adapter: Box<dyn WireAdapter>,
        strategy: Box<dyn CompactionStrategy>,
        fallback: Option<Box<dyn OverflowFallback>>,
    ) -> Self {
        Self {
            hook_runner,
            adapter,
            strategy,
            fallback,
        }
    }

    pub fn with_defaults(hook_runner: HookRunner, provider: ProviderKind) -> Self {
        Self::new(
            hook_runner,
            Box::new(GenericWireAdapter::new(provider)),
            Box::new(TailKeepStrategy),
            Some(Box::new(DeterministicOverflowFallback)),
        )
    }

    /// Creates an engine using the supplied wire adapter, salience compaction strategy,
    /// and deterministic overflow fallback.
    pub fn with_salience_defaults(hook_runner: HookRunner, adapter: Box<dyn WireAdapter>) -> Self {
        Self::new(
            hook_runner,
            adapter,
            Box::new(SalienceCompactionStrategy::default()),
            Some(Box::new(DeterministicOverflowFallback)),
        )
    }

    pub fn hook_runner(&self) -> &HookRunner {
        &self.hook_runner
    }

    pub fn compact(&self, request: CompactionRequest) -> CompactionResult {
        let start = Instant::now();
        let compaction_id = request
            .compaction_id
            .clone()
            .unwrap_or_else(generate_compaction_id);

        let tokens_before = request
            .tokens_before
            .unwrap_or_else(|| self.adapter.estimate_tokens(&request.messages));

        let effective_target_tokens = match &request.profile {
            Some(profile) => match profile.target_tokens_cap {
                Some(cap) => request.target_tokens.min(cap).max(1),
                None => request.target_tokens,
            },
            None => request.target_tokens,
        };

        let pre_input = PreCompactInput {
            schema_version: HOOK_SCHEMA_VERSION_V1,
            event: HookEvent::PreCompact,
            compaction_id: compaction_id.clone(),
            session_id: request.session_id.clone(),
            thread_id: request.thread_id.clone(),
            parent_thread_id: request.parent_thread_id.clone(),
            run_id: request.run_id.clone(),
            project: request.project.clone(),
            provider: request.provider,
            model: request.model.clone(),
            trigger: request.trigger,
            tokens_before,
            target_tokens: effective_target_tokens,
            cwd: request.cwd.clone(),
            transcript_path: request.transcript_path.clone(),
            issue_ids: request.issue_ids.clone(),
            active_skills: request.active_skills.clone(),
            messages: request.messages.clone(),
        };

        let pre_report = self.hook_runner.run_pre_compact(&pre_input);

        let messages_before = request.messages.len();

        let (
            outcome,
            reason,
            mut out_messages,
            tokens_after,
            compacted_summary,
            protected_count,
            dropped_count,
            superseded,
            live_state,
        ) = if pre_report.deferred && request.trigger != CompactionTrigger::Overflow {
            (
                CompactionOutcome::Deferred,
                pre_report
                    .defer_reason
                    .clone()
                    .or_else(|| Some("deferred by pre_compact hook".to_owned())),
                request.messages.clone(),
                tokens_before,
                None,
                0,
                0,
                Vec::new(),
                Vec::new(),
            )
        } else {
            let mut protect_indices: BTreeSet<usize> =
                pre_report.protect_indices.iter().copied().collect();
            let mut hook_protect_indices = protect_indices.clone();
            let mut protect_tool_use_ids: HashSet<String> =
                pre_report.protect_tool_use_ids.iter().cloned().collect();

            // Unified active-skill protection (0.9.3 parity) across all passes.
            let skill_protection =
                detect_protected_skill_spans(&request.messages, &request.active_skills);
            protect_indices.extend(skill_protection.protected_indices);
            protect_tool_use_ids.extend(skill_protection.protected_tool_ids);

            // Supersede duplicate keyed live-state blocks before prescore/salience passes.
            let supersede_enabled = request
                .profile
                .as_ref()
                .map(|p| p.supersede_keyed_state)
                .unwrap_or(true);
            let protect_latest_state = request
                .profile
                .as_ref()
                .map(|p| p.protect_latest_state_blocks)
                .unwrap_or(true);

            let superseded_messages: Vec<Value>;
            let mut superseded_records: Vec<SupersededRecord> = Vec::new();
            let mut live_state_entries: Vec<LiveStateEntry> = Vec::new();
            let after_supersede: &[Value] = if supersede_enabled {
                let sup = supersede_keyed_state_blocks(&request.messages, &protect_indices);
                let remapped_hook: BTreeSet<usize> = sup
                    .original_indices
                    .iter()
                    .enumerate()
                    .filter_map(|(new_idx, orig_idx)| {
                        hook_protect_indices.contains(orig_idx).then_some(new_idx)
                    })
                    .collect();
                let mut remapped_protect: BTreeSet<usize> = sup
                    .original_indices
                    .iter()
                    .enumerate()
                    .filter_map(|(new_idx, orig_idx)| {
                        protect_indices.contains(orig_idx).then_some(new_idx)
                    })
                    .collect();
                hook_protect_indices = remapped_hook;
                if protect_latest_state {
                    remapped_protect.extend(sup.latest_indices.iter().copied());
                    hook_protect_indices.extend(sup.latest_indices.iter().copied());
                }
                protect_indices = remapped_protect;
                superseded_records = sup.superseded;
                live_state_entries = sup.live_entries;
                superseded_messages = sup.messages;
                &superseded_messages
            } else {
                &request.messages
            };

            // Apply profile pre-scoring transform (thinking/tool-trace/chatter stripping)
            // while preserving protected indices, skill spans, tool errors, and final summaries.
            let transformed_messages: Vec<Value>;
            let working_messages: &[Value] = if let Some(profile) = &request.profile {
                let transformed = apply_profile_prescore_transform(
                    after_supersede,
                    profile.reasoning_policy,
                    profile.strip_chatter,
                    &protect_indices,
                    &protect_tool_use_ids,
                    profile.preserve_recent,
                );
                // Remap hook-supplied (and latest live-state) protect_indices onto the surviving
                // message slice and union with recomputed active-skill spans so protection is never lost.
                let mut remapped_protect: BTreeSet<usize> = transformed
                    .original_indices
                    .iter()
                    .enumerate()
                    .filter_map(|(new_idx, orig_idx)| {
                        hook_protect_indices.contains(orig_idx).then_some(new_idx)
                    })
                    .collect();
                transformed_messages = transformed.messages;
                let refreshed =
                    detect_protected_skill_spans(&transformed_messages, &request.active_skills);
                remapped_protect.extend(refreshed.protected_indices);
                protect_indices = remapped_protect;
                protect_tool_use_ids.extend(refreshed.protected_tool_ids);
                for (idx, msg) in transformed_messages.iter().enumerate() {
                    if crate::scoring::is_role_contract_message(msg) {
                        protect_indices.insert(idx);
                    }
                }
                &transformed_messages
            } else {
                after_supersede
            };

            // Inject profile role_contract into pinned_context unless already present
            // in messages or pinned_context (prevents duplicate injection across repeated compactions).
            let mut effective_pinned: Vec<PinnedContext> = pre_report.pinned_context.clone();
            if let Some(profile) = &request.profile
                && let Some(contract) = &profile.role_contract
            {
                let pin_id = profile.role_contract_pin_id();
                let already_pinned = effective_pinned
                    .iter()
                    .any(|p| p.id == pin_id || p.text == *contract);
                let already_in_messages = working_messages.iter().any(|m| {
                    m.get("id").and_then(Value::as_str) == Some(pin_id.as_str())
                        || m.get("content")
                            .and_then(Value::as_str)
                            .is_some_and(|c| c.contains(contract.as_str()))
                });
                if !already_pinned && !already_in_messages {
                    effective_pinned.push(PinnedContext {
                        id: pin_id,
                        text: contract.clone(),
                    });
                }
            }

            let protected_count = working_messages
                .iter()
                .enumerate()
                .filter(|(idx, msg)| {
                    protect_indices.contains(idx)
                        || message_matches_protected_tool_id(msg, &protect_tool_use_ids)
                })
                .count();

            let profile_preserve_recent = request.profile.as_ref().map(|p| p.preserve_recent);

            let plan = CompactionPlan {
                provider: request.provider,
                model: &request.model,
                trigger: request.trigger,
                target_tokens: effective_target_tokens,
                messages: working_messages,
                protect_indices: &protect_indices,
                protect_tool_use_ids: &protect_tool_use_ids,
                pinned_context: &effective_pinned,
            };

            match self
                .strategy
                .compact_with_preserve_recent(&plan, profile_preserve_recent)
            {
                Ok(output) => {
                    let dropped = messages_before.saturating_sub(output.messages.len());
                    (
                        CompactionOutcome::Applied,
                        None,
                        output.messages,
                        output.tokens_after,
                        output.compacted_summary,
                        protected_count,
                        dropped,
                        superseded_records,
                        live_state_entries,
                    )
                }
                Err(primary_err) => {
                    if let Some(fallback) = &self.fallback {
                        match fallback.fallback_with_preserve_recent(&plan, profile_preserve_recent)
                        {
                            Ok(fb_output) => {
                                let dropped =
                                    messages_before.saturating_sub(fb_output.messages.len());
                                (
                                    CompactionOutcome::Fallback,
                                    Some(primary_err.to_string()),
                                    fb_output.messages,
                                    fb_output.tokens_after,
                                    fb_output.compacted_summary,
                                    protected_count,
                                    dropped,
                                    superseded_records,
                                    live_state_entries,
                                )
                            }
                            Err(fb_err) => (
                                CompactionOutcome::Error,
                                Some(format!("{primary_err}; fallback: {fb_err}")),
                                request.messages.clone(),
                                tokens_before,
                                None,
                                protected_count,
                                0,
                                Vec::new(),
                                Vec::new(),
                            ),
                        }
                    } else {
                        (
                            CompactionOutcome::Error,
                            Some(primary_err.to_string()),
                            request.messages.clone(),
                            tokens_before,
                            None,
                            protected_count,
                            0,
                            Vec::new(),
                            Vec::new(),
                        )
                    }
                }
            }
        };

        let duration_ms = start.elapsed().as_millis() as u64;

        let post_input = PostCompactInput {
            schema_version: HOOK_SCHEMA_VERSION_V1,
            event: HookEvent::PostCompact,
            compaction_id: compaction_id.clone(),
            session_id: request.session_id,
            thread_id: request.thread_id,
            parent_thread_id: request.parent_thread_id,
            run_id: request.run_id,
            project: request.project,
            provider: request.provider,
            model: request.model,
            trigger: request.trigger,
            outcome,
            reason: reason.clone(),
            tokens_before,
            tokens_after,
            duration_ms,
            cwd: request.cwd,
            transcript_path: request.transcript_path,
            compacted_summary: compacted_summary.clone(),
            rehydrate_budget_tokens: request.rehydrate_budget_tokens,
            active_skills: request.active_skills,
            metadata: serde_json::Map::new(),
        };

        let post_report = self
            .hook_runner
            .run_post_compact(&post_input, &pre_report.metadata_by_hook);

        let (rehydrate_blocks, reload_skills) = if outcome.modified_context() {
            for block in &post_report.rehydrate_blocks {
                out_messages.push(serde_json::json!({
                    "role": block.role,
                    "id": block.id,
                    "content": block.text,
                    "rehydrated": true,
                }));
            }
            (
                post_report.rehydrate_blocks.clone(),
                post_report.reload_skills.clone(),
            )
        } else {
            (Vec::new(), Vec::new())
        };

        CompactionResult {
            compaction_id,
            outcome,
            reason,
            tokens_before,
            tokens_after,
            duration_ms,
            protected_count,
            dropped_count,
            compacted_summary,
            messages: out_messages,
            rehydrate_blocks,
            reload_skills,
            pre_compact_report: pre_report,
            post_compact_report: post_report,
            superseded,
            live_state,
        }
    }
}

pub fn generate_compaction_id() -> String {
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let seq = COMPACTION_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("cmp_01{millis:012x}{seq:04x}")
}
