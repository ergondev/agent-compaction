use std::collections::{BTreeSet, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

use crate::adapters::{
    DecodedPayload, WireFormat, estimate_value_tokens, extract_tool_result_ids_any,
    extract_tool_use_ids_any,
};
use crate::hooks::{
    CompactionOutcome, CompactionTrigger, EvictedItem, EvictionAction, HOOK_SCHEMA_VERSION_V1,
    HookEvent, HookRunner, MAX_EVICTED_ITEM_CONTENT_BYTES, PinnedContext, PostCompactInput,
    PostCompactReport, PreCompactInput, PreCompactReport, PreEvictInput, PreEvictReport,
    ProviderKind, RehydrateBlock, SkillRef, extract_evicted_content_preview,
};
use crate::pinned_context::{
    PinnedContextEntry, inject_and_protect_pinned_context, is_pinned_context_message, resolve_entry,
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
    #[serde(default)]
    pub thread_id: Option<String>,
    #[serde(default)]
    pub parent_thread_id: Option<String>,
    #[serde(default)]
    pub run_id: Option<String>,
    #[serde(default)]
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
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pinned_context: Vec<PinnedContextEntry>,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pre_evict_report: Option<PreEvictReport>,
    pub post_compact_report: PostCompactReport,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub evicted_items: Vec<EvictedItem>,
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
    live_state_superseding_override: Option<bool>,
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
            live_state_superseding_override: None,
        }
    }

    pub fn with_live_state_superseding(mut self, enabled: bool) -> Self {
        self.live_state_superseding_override = Some(enabled);
        self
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
            evicted_items,
            pre_evict_report,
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
                Vec::new(),
                None,
            )
        } else {
            let resolved_pins: Vec<_> = request
                .pinned_context
                .iter()
                .filter(|e| e.enabled)
                .map(resolve_entry)
                .collect();
            let (pinned_injected_messages, pinned_protect_indices) = if !resolved_pins.is_empty()
                || request.messages.iter().any(is_pinned_context_message)
            {
                inject_and_protect_pinned_context(&request.messages, &resolved_pins)
            } else {
                (request.messages.clone(), BTreeSet::new())
            };

            let mut protect_indices: BTreeSet<usize> =
                pre_report.protect_indices.iter().copied().collect();
            protect_indices.extend(pinned_protect_indices);
            let mut hook_protect_indices = protect_indices.clone();
            let mut protect_tool_use_ids: HashSet<String> =
                pre_report.protect_tool_use_ids.iter().cloned().collect();

            // Unified active-skill protection (0.9.3 parity) across all passes.
            let skill_protection =
                detect_protected_skill_spans(&pinned_injected_messages, &request.active_skills);
            protect_indices.extend(skill_protection.protected_indices);
            protect_tool_use_ids.extend(skill_protection.protected_tool_ids);

            // Supersede duplicate keyed live-state blocks before prescore/salience passes.
            let supersede_enabled = self.live_state_superseding_override.unwrap_or_else(|| {
                request
                    .profile
                    .as_ref()
                    .map(|p| p.supersede_keyed_state)
                    .unwrap_or(true)
            });
            let protect_latest_state = request
                .profile
                .as_ref()
                .map(|p| p.protect_latest_state_blocks)
                .unwrap_or(true);

            let superseded_messages: Vec<Value>;
            let mut superseded_records: Vec<SupersededRecord> = Vec::new();
            let mut live_state_entries: Vec<LiveStateEntry> = Vec::new();
            let after_supersede_orig_indices: Vec<usize>;
            let after_supersede: &[Value] = if supersede_enabled {
                let sup = supersede_keyed_state_blocks(&pinned_injected_messages, &protect_indices);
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
                after_supersede_orig_indices = sup.original_indices;
                superseded_messages = sup.messages;
                &superseded_messages
            } else {
                after_supersede_orig_indices = (0..pinned_injected_messages.len()).collect();
                &pinned_injected_messages
            };

            // Apply profile pre-scoring transform (thinking/tool-trace/chatter stripping)
            // while preserving protected indices, skill spans, tool errors, and final summaries.
            let transformed_messages: Vec<Value>;
            let working_orig_indices: Vec<usize>;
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
                working_orig_indices = transformed
                    .original_indices
                    .iter()
                    .map(|&i| after_supersede_orig_indices[i])
                    .collect();
                transformed_messages = transformed.messages;
                let refreshed =
                    detect_protected_skill_spans(&transformed_messages, &request.active_skills);
                remapped_protect.extend(refreshed.protected_indices);
                protect_indices = remapped_protect;
                protect_tool_use_ids.extend(refreshed.protected_tool_ids);
                for (idx, msg) in transformed_messages.iter().enumerate() {
                    if crate::scoring::is_role_contract_message(msg)
                        || is_pinned_context_message(msg)
                    {
                        protect_indices.insert(idx);
                    }
                }
                &transformed_messages
            } else {
                working_orig_indices = after_supersede_orig_indices;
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

            let run_result = match self
                .strategy
                .compact_with_preserve_recent(&plan, profile_preserve_recent)
            {
                Ok(output) => Ok((CompactionOutcome::Applied, None, output)),
                Err(primary_err) => {
                    if let Some(fallback) = &self.fallback {
                        match fallback.fallback_with_preserve_recent(&plan, profile_preserve_recent)
                        {
                            Ok(fb_output) => Ok((
                                CompactionOutcome::Fallback,
                                Some(primary_err.to_string()),
                                fb_output,
                            )),
                            Err(fb_err) => Err(format!("{primary_err}; fallback: {fb_err}")),
                        }
                    } else {
                        Err(primary_err.to_string())
                    }
                }
            };

            match run_result {
                Ok((run_outcome, run_reason, output)) => {
                    let drop_reason = if run_outcome == CompactionOutcome::Fallback {
                        "overflow_fallback"
                    } else {
                        "low_salience"
                    };
                    let mut candidate_evicted = collect_candidate_evicted_items(
                        &pinned_injected_messages,
                        &superseded_records,
                        &working_orig_indices,
                        &output.messages,
                        drop_reason,
                    );

                    let mut final_messages = output.messages;
                    let mut final_tokens_after = output.tokens_after;
                    let mut pre_evict_report = None;

                    if !candidate_evicted.is_empty() && self.hook_runner.has_pre_evict_hooks() {
                        let pre_evict_input = PreEvictInput {
                            schema_version: HOOK_SCHEMA_VERSION_V1,
                            event: HookEvent::PreEvict,
                            compaction_id: compaction_id.clone(),
                            session_id: request.session_id.clone(),
                            thread_id: request.thread_id.clone(),
                            run_id: request.run_id.clone(),
                            project: request.project.clone(),
                            evicted_items: candidate_evicted.clone(),
                            context_tokens_before: tokens_before,
                            target_tokens: effective_target_tokens,
                        };
                        let ev_report = self.hook_runner.run_pre_evict(&pre_evict_input);

                        // Collect vetoed indices that were actually eviction candidates, plus
                        // any paired tool_use/tool_result messages so pairs stay intact.
                        let candidate_idx_set: BTreeSet<usize> =
                            candidate_evicted.iter().map(|e| e.index).collect();
                        let vetoed_orig: BTreeSet<usize> = expand_veto_indices_with_tool_pairs(
                            &request.messages,
                            &ev_report.veto_indices,
                            &candidate_idx_set,
                        );

                        if !vetoed_orig.is_empty() {
                            final_messages = reinsert_vetoed_messages(
                                &request.messages,
                                &final_messages,
                                &vetoed_orig,
                            );
                            candidate_evicted.retain(|item| !vetoed_orig.contains(&item.index));
                            superseded_records
                                .retain(|rec| !vetoed_orig.contains(&rec.original_index));
                        }

                        if !ev_report.pin_summaries.is_empty() {
                            inject_pin_summaries(&mut final_messages, &ev_report.pin_summaries);
                        }

                        if !vetoed_orig.is_empty() || !ev_report.pin_summaries.is_empty() {
                            final_tokens_after =
                                final_messages.iter().map(estimate_value_tokens).sum();
                        }

                        pre_evict_report = Some(ev_report);
                    }

                    let dropped = messages_before.saturating_sub(final_messages.len());
                    (
                        run_outcome,
                        run_reason,
                        final_messages,
                        final_tokens_after,
                        output.compacted_summary,
                        protected_count,
                        dropped,
                        superseded_records,
                        live_state_entries,
                        candidate_evicted,
                        pre_evict_report,
                    )
                }
                Err(err_msg) => (
                    CompactionOutcome::Error,
                    Some(err_msg),
                    request.messages.clone(),
                    tokens_before,
                    None,
                    protected_count,
                    0,
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    None,
                ),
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
            evicted_items: evicted_items.clone(),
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
            pre_evict_report,
            post_compact_report: post_report,
            evicted_items,
            superseded,
            live_state,
        }
    }
}

fn message_role(msg: &Value) -> String {
    msg.get("role")
        .and_then(Value::as_str)
        .unwrap_or("unknown")
        .to_owned()
}

fn collect_candidate_evicted_items(
    original_messages: &[Value],
    superseded_records: &[SupersededRecord],
    working_orig_indices: &[usize],
    output_messages: &[Value],
    drop_reason: &str,
) -> Vec<EvictedItem> {
    let mut items = Vec::new();
    let mut seen_indices = BTreeSet::new();

    // 1. Superseded keyed live-state messages.
    for rec in superseded_records {
        if let Some(msg) = original_messages.get(rec.original_index)
            && seen_indices.insert(rec.original_index)
        {
            items.push(EvictedItem {
                index: rec.original_index,
                action: EvictionAction::Supersede,
                reason: format!("superseded_by:{}", rec.superseded_by_index),
                score: None,
                role: rec.role.clone(),
                content: extract_evicted_content_preview(msg, MAX_EVICTED_ITEM_CONTENT_BYTES),
                state_key: Some(rec.state_key.clone()),
            });
        }
    }

    // 2. Track exact surviving message occurrences (multiset count) so duplicate message
    //    objects are handled accurately.
    let mut surviving_counts: std::collections::HashMap<String, usize> =
        std::collections::HashMap::new();
    for msg in output_messages {
        let key = msg.to_string();
        *surviving_counts.entry(key).or_insert(0) += 1;
    }

    let working_orig_set: BTreeSet<usize> = working_orig_indices.iter().copied().collect();
    for (orig_idx, msg) in original_messages.iter().enumerate() {
        if seen_indices.contains(&orig_idx) {
            continue;
        }
        let key = msg.to_string();
        if let Some(count) = surviving_counts.get_mut(&key)
            && *count > 0
        {
            *count -= 1;
            continue;
        }
        // Messages dropped during prescore transform vs strategy/fallback.
        let reason = if !working_orig_set.contains(&orig_idx) {
            "prescore_drop".to_owned()
        } else {
            drop_reason.to_owned()
        };
        seen_indices.insert(orig_idx);
        items.push(EvictedItem {
            index: orig_idx,
            action: EvictionAction::Drop,
            reason,
            score: None,
            role: message_role(msg),
            content: extract_evicted_content_preview(msg, MAX_EVICTED_ITEM_CONTENT_BYTES),
            state_key: None,
        });
    }

    items.sort_by_key(|item| item.index);
    items
}

fn expand_veto_indices_with_tool_pairs(
    original_messages: &[Value],
    requested_vetos: &[usize],
    candidate_indices: &BTreeSet<usize>,
) -> BTreeSet<usize> {
    let mut vetoed = BTreeSet::new();
    let mut related_tool_ids = HashSet::new();

    for &idx in requested_vetos {
        if idx < original_messages.len() && candidate_indices.contains(&idx) {
            vetoed.insert(idx);
            let msg = &original_messages[idx];
            related_tool_ids.extend(extract_tool_use_ids_any(msg));
            related_tool_ids.extend(extract_tool_result_ids_any(msg));
        }
    }

    let mut changed = !related_tool_ids.is_empty();
    while changed {
        changed = false;
        for &cand_idx in candidate_indices {
            if vetoed.contains(&cand_idx) {
                continue;
            }
            let msg = &original_messages[cand_idx];
            let use_ids = extract_tool_use_ids_any(msg);
            let result_ids = extract_tool_result_ids_any(msg);
            let shares_pair = use_ids
                .iter()
                .chain(result_ids.iter())
                .any(|id| related_tool_ids.contains(id));
            if shares_pair {
                vetoed.insert(cand_idx);
                related_tool_ids.extend(use_ids);
                related_tool_ids.extend(result_ids);
                changed = true;
            }
        }
    }

    vetoed
}

fn reinsert_vetoed_messages(
    original_messages: &[Value],
    current_messages: &[Value],
    vetoed_orig_indices: &BTreeSet<usize>,
) -> Vec<Value> {
    let mut orig_pos_by_json: std::collections::HashMap<String, Vec<usize>> =
        std::collections::HashMap::new();
    for (idx, msg) in original_messages.iter().enumerate() {
        orig_pos_by_json
            .entry(msg.to_string())
            .or_default()
            .push(idx);
    }

    let mut pinned_prefix = Vec::new();
    let mut keyed: Vec<(usize, Value)> = Vec::new();
    let mut used_orig: BTreeSet<usize> = vetoed_orig_indices.clone();

    for msg in current_messages {
        let is_pinned = msg.get("pinned").and_then(Value::as_bool).unwrap_or(false);
        if is_pinned {
            pinned_prefix.push(msg.clone());
            continue;
        }
        let key = msg.to_string();
        if let Some(positions) = orig_pos_by_json.get(&key)
            && let Some(&pos) = positions.iter().find(|p| !used_orig.contains(p))
        {
            used_orig.insert(pos);
            keyed.push((pos, msg.clone()));
        } else {
            keyed.push((usize::MAX, msg.clone()));
        }
    }

    for &idx in vetoed_orig_indices {
        if let Some(msg) = original_messages.get(idx) {
            keyed.push((idx, msg.clone()));
        }
    }

    keyed.sort_by_key(|(pos, _)| *pos);

    let mut result = Vec::with_capacity(pinned_prefix.len() + keyed.len());
    result.extend(pinned_prefix);
    result.extend(keyed.into_iter().map(|(_, m)| m));
    result
}

fn inject_pin_summaries(messages: &mut Vec<Value>, pin_summaries: &[crate::hooks::PinSummary]) {
    let mut insert_at = messages
        .iter()
        .take_while(|m| m.get("pinned").and_then(Value::as_bool).unwrap_or(false))
        .count();

    for pin in pin_summaries {
        let pin_id = format!("pre-evict-pin:{}", pin.index);
        let already_present = messages.iter().any(|m| {
            m.get("id").and_then(Value::as_str) == Some(pin_id.as_str())
                || (m.get("pinned").and_then(Value::as_bool).unwrap_or(false)
                    && m.get("content")
                        .and_then(Value::as_str)
                        .is_some_and(|c| c == pin.summary))
        });
        if !already_present {
            messages.insert(
                insert_at,
                serde_json::json!({
                    "role": "system",
                    "id": pin_id,
                    "content": pin.summary,
                    "pinned": true,
                }),
            );
            insert_at += 1;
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
