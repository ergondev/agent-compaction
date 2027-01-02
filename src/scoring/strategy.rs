use std::collections::{BTreeSet, HashMap};
use std::sync::Mutex;

use serde_json::Value;

use crate::adapters::{TranscriptAdapter, estimate_value_tokens};
use crate::engine::{CompactionError, CompactionPlan, CompactionStrategy, StrategyOutput};

use super::compress::{abridge_message, degrade_mutating_group_results, fold_short_narration};
use super::groups::{AtomicGroup, build_atomic_groups};
use super::{
    FnScoreCache, HeuristicScorer, SalienceScorer, ScoreCandidate, ScoreRequest, fnv1a_64,
    redact_json_value,
};

/// Configuration parameters for `SalienceCompactionStrategy`.
#[derive(Debug, Clone)]
pub struct SalienceConfig {
    pub keep_threshold: f64,
    pub abridge_threshold: f64,
    pub preserve_recent: usize,
    pub abridge_chars: usize,
    pub narration_max_chars: usize,
    pub enable_narration_folding: bool,
}

impl Default for SalienceConfig {
    fn default() -> Self {
        Self {
            keep_threshold: 0.5,
            abridge_threshold: 0.2,
            preserve_recent: 6,
            abridge_chars: 300,
            narration_max_chars: 400,
            enable_narration_folding: true,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GroupAction {
    Keep,
    Abridge,
    DropResultOnly,
    Drop,
}

/// Salience-driven compaction strategy with FNV-1a score caching, atomic tool pairing,
/// mutating-tool protection, budget-aware relative ranking, and short narration folding.
pub struct SalienceCompactionStrategy {
    scorer: Box<dyn SalienceScorer>,
    config: SalienceConfig,
    cache: Mutex<FnScoreCache>,
}

impl Default for SalienceCompactionStrategy {
    fn default() -> Self {
        Self::new(Box::new(HeuristicScorer), SalienceConfig::default())
    }
}

impl SalienceCompactionStrategy {
    pub fn new(scorer: Box<dyn SalienceScorer>, config: SalienceConfig) -> Self {
        Self {
            scorer,
            config,
            cache: Mutex::new(FnScoreCache::default()),
        }
    }

    pub fn with_heuristic(config: SalienceConfig) -> Self {
        Self::new(Box::new(HeuristicScorer), config)
    }

    pub fn config(&self) -> &SalienceConfig {
        &self.config
    }
}

impl CompactionStrategy for SalienceCompactionStrategy {
    fn compact(&self, plan: &CompactionPlan<'_>) -> Result<StrategyOutput, CompactionError> {
        self.compact_inner(plan, self.config.preserve_recent)
    }

    fn compact_with_preserve_recent(
        &self,
        plan: &CompactionPlan<'_>,
        preserve_recent: Option<usize>,
    ) -> Result<StrategyOutput, CompactionError> {
        self.compact_inner(plan, preserve_recent.unwrap_or(self.config.preserve_recent))
    }
}

impl SalienceCompactionStrategy {
    fn compact_inner(
        &self,
        plan: &CompactionPlan<'_>,
        preserve_recent: usize,
    ) -> Result<StrategyOutput, CompactionError> {
        let pinned_messages = build_pinned_messages(plan);
        let pinned_tokens: u64 = pinned_messages.iter().map(estimate_value_tokens).sum();

        let groups = build_atomic_groups(
            plan.messages,
            plan.protect_indices,
            plan.protect_tool_use_ids,
            preserve_recent,
        );

        let goal = extract_goal_preview(plan.messages);
        let group_count = groups.len().max(1);

        // Identify candidate groups that need scoring (non-protected, outside recent tail).
        let mut scores: HashMap<usize, f64> = HashMap::new();
        let mut to_score: Vec<(usize, ScoreCandidate)> = Vec::new();

        {
            let cache_guard = self
                .cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            for (g_idx, group) in groups.iter().enumerate() {
                if group.protected || group.in_recent_tail {
                    scores.insert(g_idx, 1.0);
                    continue;
                }
                let preview = build_group_preview(plan.messages, group);
                let content_key = fnv1a_64(&preview);
                if let Some(cached) = cache_guard.get_reusable(
                    content_key,
                    self.config.keep_threshold,
                    self.config.abridge_threshold,
                ) {
                    scores.insert(g_idx, cached);
                } else {
                    let role = plan.messages[group.indices[0]]
                        .get("role")
                        .and_then(Value::as_str)
                        .unwrap_or("unknown")
                        .to_owned();
                    to_score.push((
                        g_idx,
                        ScoreCandidate {
                            id: format!("g{g_idx}"),
                            content_key,
                            preview,
                            tokens: group.tokens,
                            role,
                            is_mutating: group.has_mutating_tool,
                            has_error: group.has_error,
                            position_ratio: g_idx as f64 / group_count as f64,
                        },
                    ));
                }
            }
        }

        if !to_score.is_empty() {
            let req = ScoreRequest {
                goal,
                candidates: to_score.iter().map(|(_, c)| c.clone()).collect(),
            };
            let fresh_scores = self.scorer.score(&req)?;
            let mut cache_guard = self
                .cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            for (g_idx, cand) in to_score {
                let score = fresh_scores
                    .get(&cand.id)
                    .copied()
                    .unwrap_or(0.5)
                    .clamp(0.0, 1.0);
                cache_guard.insert(cand.content_key, score);
                scores.insert(g_idx, score);
            }
        }

        let last_group_idx = groups.len().checked_sub(1);

        // Apply absolute thresholds first.
        let mut actions: Vec<GroupAction> = groups
            .iter()
            .enumerate()
            .map(|(g_idx, group)| {
                if group.protected || group.in_recent_tail {
                    return GroupAction::Keep;
                }
                let s = scores.get(&g_idx).copied().unwrap_or(0.5);
                if s >= self.config.keep_threshold {
                    GroupAction::Keep
                } else if s >= self.config.abridge_threshold {
                    GroupAction::Abridge
                } else if group.has_mutating_tool {
                    // Mutating-tool protection: degrade drop to drop_result only.
                    GroupAction::DropResultOnly
                } else if group.is_user_text_only || Some(g_idx) == last_group_idx {
                    // Never stub/drop user text or the final group on threshold alone; abridge instead.
                    GroupAction::Abridge
                } else {
                    GroupAction::Drop
                }
            })
            .collect();

        // Budget-aware relative ranking if total tokens still exceed target_tokens.
        // Maintain per-group token costs incrementally so passes remain O(N) and render once.
        let mut group_tokens: Vec<u64> = groups.iter().map(|g| g.tokens).collect();
        let mut abridge_tokens_cache: Vec<Option<u64>> = vec![None; groups.len()];
        let mut drop_result_tokens_cache: Vec<Option<u64>> = vec![None; groups.len()];
        let mut current_tokens = pinned_tokens;

        let abridge_group_tokens = |idx: usize, cache: &mut [Option<u64>]| -> u64 {
            if let Some(tokens) = cache[idx] {
                return tokens;
            }
            let tokens: u64 = groups[idx]
                .indices
                .iter()
                .map(|&msg_idx| {
                    let abridged =
                        abridge_message(&plan.messages[msg_idx], self.config.abridge_chars);
                    estimate_value_tokens(&abridged)
                })
                .sum();
            cache[idx] = Some(tokens);
            tokens
        };

        let drop_result_group_tokens = |idx: usize, cache: &mut [Option<u64>]| -> u64 {
            if let Some(tokens) = cache[idx] {
                return tokens;
            }
            let degraded = degrade_mutating_group_results(plan.messages, &groups[idx].indices);
            let tokens: u64 = degraded.iter().map(estimate_value_tokens).sum();
            cache[idx] = Some(tokens);
            tokens
        };

        for (g_idx, action) in actions.iter().enumerate() {
            let cost = match action {
                GroupAction::Keep => group_tokens[g_idx],
                GroupAction::Abridge => abridge_group_tokens(g_idx, &mut abridge_tokens_cache),
                GroupAction::DropResultOnly => {
                    drop_result_group_tokens(g_idx, &mut drop_result_tokens_cache)
                }
                GroupAction::Drop => 0,
            };
            group_tokens[g_idx] = cost;
            current_tokens = current_tokens.saturating_add(cost);
        }

        if current_tokens > plan.target_tokens {
            let mut ranked: Vec<usize> = (0..groups.len())
                .filter(|&i| !groups[i].protected)
                .collect();
            // Sort by (in_recent_tail, score ascending, index ascending) so oldest/lowest-scored
            // non-tail groups are compressed first, and non-protected tail groups only if needed.
            ranked.sort_by(|&a, &b| {
                groups[a]
                    .in_recent_tail
                    .cmp(&groups[b].in_recent_tail)
                    .then_with(|| {
                        let sa = scores.get(&a).copied().unwrap_or(0.5);
                        let sb = scores.get(&b).copied().unwrap_or(0.5);
                        sa.total_cmp(&sb)
                    })
                    .then_with(|| a.cmp(&b))
            });

            // Pass 1: Abridge kept groups in ascending score order.
            for &g_idx in &ranked {
                if current_tokens <= plan.target_tokens {
                    break;
                }
                if actions[g_idx] == GroupAction::Keep {
                    let new_cost = abridge_group_tokens(g_idx, &mut abridge_tokens_cache);
                    current_tokens = current_tokens
                        .saturating_sub(group_tokens[g_idx])
                        .saturating_add(new_cost);
                    group_tokens[g_idx] = new_cost;
                    actions[g_idx] = GroupAction::Abridge;
                }
            }

            // Pass 2: Degrade mutating groups to DropResultOnly, and drop non-mutating groups.
            // Always preserve the final group so non-empty input never produces empty output.
            for &g_idx in &ranked {
                if current_tokens <= plan.target_tokens {
                    break;
                }
                if Some(g_idx) == last_group_idx || actions[g_idx] == GroupAction::Drop {
                    continue;
                }
                if groups[g_idx].has_mutating_tool {
                    if actions[g_idx] != GroupAction::DropResultOnly {
                        let new_cost =
                            drop_result_group_tokens(g_idx, &mut drop_result_tokens_cache);
                        current_tokens = current_tokens
                            .saturating_sub(group_tokens[g_idx])
                            .saturating_add(new_cost);
                        group_tokens[g_idx] = new_cost;
                        actions[g_idx] = GroupAction::DropResultOnly;
                    }
                } else {
                    current_tokens = current_tokens.saturating_sub(group_tokens[g_idx]);
                    group_tokens[g_idx] = 0;
                    actions[g_idx] = GroupAction::Drop;
                }
            }
        }

        let mut rendered =
            render_groups(plan.messages, &groups, &actions, self.config.abridge_chars);

        // Optional short assistant narration folding (never folds protected/skill spans).
        if self.config.enable_narration_folding {
            let protected_rendered = collect_protected_rendered_indices(
                plan.messages,
                &groups,
                &actions,
                self.config.abridge_chars,
            );
            rendered = fold_short_narration(
                rendered,
                &protected_rendered,
                self.config.preserve_recent,
                self.config.narration_max_chars,
            );
        }

        // Repair transcript parentUuid chains when applicable.
        if plan
            .messages
            .iter()
            .any(|m| m.get("uuid").is_some() || m.get("parentUuid").is_some())
        {
            TranscriptAdapter::repair_parent_uuid_chain(plan.messages, &mut rendered);
        }

        let dropped_groups = actions.iter().filter(|a| **a == GroupAction::Drop).count();
        let abridged_groups = actions
            .iter()
            .filter(|a| matches!(a, GroupAction::Abridge | GroupAction::DropResultOnly))
            .count();

        let mut messages = Vec::with_capacity(pinned_messages.len() + rendered.len());
        messages.extend(pinned_messages);
        messages.extend(rendered);

        let tokens_after: u64 = messages.iter().map(estimate_value_tokens).sum();
        let compacted_summary = if dropped_groups > 0 || abridged_groups > 0 {
            Some(format!(
                "Salience compaction dropped {dropped_groups} group(s) and abridged {abridged_groups} group(s); retained {} message(s).",
                messages.len()
            ))
        } else {
            None
        };

        Ok(StrategyOutput {
            messages,
            tokens_after,
            compacted_summary,
        })
    }
}

/// Deterministic overflow fallback that compacts toward `target_tokens` while preserving
/// `pinned_context`, protected skill spans, atomic `tool_use`/`tool_result` pairs, and at least
/// the latest atomic group so non-empty input never produces empty output.
pub fn compact_deterministic_overflow(
    plan: &CompactionPlan<'_>,
    preserve_recent: usize,
    abridge_chars: usize,
) -> StrategyOutput {
    let pinned_messages = build_pinned_messages(plan);
    let pinned_tokens: u64 = pinned_messages.iter().map(estimate_value_tokens).sum();

    let groups = build_atomic_groups(
        plan.messages,
        plan.protect_indices,
        plan.protect_tool_use_ids,
        preserve_recent,
    );

    let mut actions = vec![GroupAction::Keep; groups.len()];
    let mut group_tokens: Vec<u64> = groups.iter().map(|g| g.tokens).collect();
    let mut abridge_tokens_cache: Vec<Option<u64>> = vec![None; groups.len()];
    let mut total_tokens = pinned_tokens.saturating_add(group_tokens.iter().copied().sum::<u64>());
    let last_group_idx = groups.len().checked_sub(1);

    let abridge_group_tokens = |idx: usize, cache: &mut [Option<u64>]| -> u64 {
        if let Some(tokens) = cache[idx] {
            return tokens;
        }
        let tokens: u64 = groups[idx]
            .indices
            .iter()
            .map(|&msg_idx| {
                let abridged = abridge_message(&plan.messages[msg_idx], abridge_chars);
                estimate_value_tokens(&abridged)
            })
            .sum();
        cache[idx] = Some(tokens);
        tokens
    };

    // Phase 1: Abridge older non-protected groups outside recent tail.
    if total_tokens > plan.target_tokens {
        for (idx, group) in groups.iter().enumerate() {
            if total_tokens <= plan.target_tokens {
                break;
            }
            if !group.protected && !group.in_recent_tail && actions[idx] == GroupAction::Keep {
                let new_cost = abridge_group_tokens(idx, &mut abridge_tokens_cache);
                total_tokens = total_tokens
                    .saturating_sub(group_tokens[idx])
                    .saturating_add(new_cost);
                group_tokens[idx] = new_cost;
                actions[idx] = GroupAction::Abridge;
            }
        }
    }

    // Phase 2: Drop oldest non-protected groups outside recent tail.
    // Always preserve the final group (even when preserve_recent == 0).
    if total_tokens > plan.target_tokens {
        for (idx, group) in groups.iter().enumerate() {
            if total_tokens <= plan.target_tokens {
                break;
            }
            if Some(idx) == last_group_idx {
                continue;
            }
            if !group.protected && !group.in_recent_tail && actions[idx] != GroupAction::Drop {
                total_tokens = total_tokens.saturating_sub(group_tokens[idx]);
                group_tokens[idx] = 0;
                actions[idx] = GroupAction::Drop;
            }
        }
    }

    // Phase 3: If still over target_tokens on hard overflow, abridge then drop oldest
    // non-protected groups even from the recent tail so output fits target_tokens,
    // always preserving the final group so non-empty input never produces empty output.
    if total_tokens > plan.target_tokens {
        for (idx, group) in groups.iter().enumerate() {
            if total_tokens <= plan.target_tokens {
                break;
            }
            if !group.protected && actions[idx] == GroupAction::Keep {
                let new_cost = abridge_group_tokens(idx, &mut abridge_tokens_cache);
                total_tokens = total_tokens
                    .saturating_sub(group_tokens[idx])
                    .saturating_add(new_cost);
                group_tokens[idx] = new_cost;
                actions[idx] = GroupAction::Abridge;
            }
        }
    }
    if total_tokens > plan.target_tokens {
        for (idx, group) in groups.iter().enumerate() {
            if total_tokens <= plan.target_tokens {
                break;
            }
            if Some(idx) == last_group_idx {
                continue;
            }
            if !group.protected && actions[idx] != GroupAction::Drop {
                total_tokens = total_tokens.saturating_sub(group_tokens[idx]);
                group_tokens[idx] = 0;
                actions[idx] = GroupAction::Drop;
            }
        }
    }

    let mut rendered = render_groups(plan.messages, &groups, &actions, abridge_chars);

    if plan
        .messages
        .iter()
        .any(|m| m.get("uuid").is_some() || m.get("parentUuid").is_some())
    {
        TranscriptAdapter::repair_parent_uuid_chain(plan.messages, &mut rendered);
    }

    let dropped_groups = actions.iter().filter(|a| **a == GroupAction::Drop).count();
    let mut messages = Vec::with_capacity(pinned_messages.len() + rendered.len());
    messages.extend(pinned_messages);
    messages.extend(rendered);

    let tokens_after: u64 = messages.iter().map(estimate_value_tokens).sum();
    let compacted_summary = if dropped_groups > 0 {
        Some(format!(
            "Deterministic overflow fallback dropped {dropped_groups} atomic group(s); retained {} message(s).",
            messages.len()
        ))
    } else {
        None
    };

    StrategyOutput {
        messages,
        tokens_after,
        compacted_summary,
    }
}

fn build_pinned_messages(plan: &CompactionPlan<'_>) -> Vec<Value> {
    plan.pinned_context
        .iter()
        .map(|pin| {
            serde_json::json!({
                "role": "system",
                "id": pin.id,
                "content": pin.text,
                "pinned": true,
            })
        })
        .collect()
}

fn render_groups(
    messages: &[Value],
    groups: &[AtomicGroup],
    actions: &[GroupAction],
    abridge_chars: usize,
) -> Vec<Value> {
    let mut out: Vec<(usize, Value)> = Vec::new();
    for (group, action) in groups.iter().zip(actions.iter()) {
        match action {
            GroupAction::Keep => {
                for &idx in &group.indices {
                    out.push((idx, messages[idx].clone()));
                }
            }
            GroupAction::Abridge => {
                for &idx in &group.indices {
                    out.push((idx, abridge_message(&messages[idx], abridge_chars)));
                }
            }
            GroupAction::DropResultOnly => {
                let degraded = degrade_mutating_group_results(messages, &group.indices);
                for (&idx, msg) in group.indices.iter().zip(degraded) {
                    out.push((idx, msg));
                }
            }
            GroupAction::Drop => {}
        }
    }
    out.sort_by_key(|(idx, _)| *idx);
    out.into_iter().map(|(_, msg)| msg).collect()
}

fn collect_protected_rendered_indices(
    messages: &[Value],
    groups: &[AtomicGroup],
    actions: &[GroupAction],
    abridge_chars: usize,
) -> BTreeSet<usize> {
    let _ = (messages, abridge_chars);
    let mut entries: Vec<(usize, bool)> = Vec::new();
    for (group, action) in groups.iter().zip(actions.iter()) {
        if *action == GroupAction::Drop {
            continue;
        }
        let is_protected = group.protected || group.in_recent_tail;
        for &idx in &group.indices {
            entries.push((idx, is_protected));
        }
    }
    entries.sort_by_key(|(idx, _)| *idx);
    entries
        .into_iter()
        .enumerate()
        .filter_map(|(rendered_idx, (_, is_protected))| is_protected.then_some(rendered_idx))
        .collect()
}

fn build_group_preview(messages: &[Value], group: &AtomicGroup) -> String {
    const MAX_PREVIEW_BYTES: usize = 2_400;
    let mut combined = String::new();
    for &idx in &group.indices {
        if !combined.is_empty() {
            combined.push('\n');
        }
        let redacted = redact_json_value(&messages[idx]);
        combined.push_str(&redacted.to_string());
        if combined.len() >= MAX_PREVIEW_BYTES {
            break;
        }
    }
    if combined.len() > MAX_PREVIEW_BYTES {
        let mut end = MAX_PREVIEW_BYTES;
        while end > 0 && !combined.is_char_boundary(end) {
            end -= 1;
        }
        combined.truncate(end);
    }
    combined
}

fn extract_goal_preview(messages: &[Value]) -> String {
    for msg in messages.iter().rev() {
        if msg.get("role").and_then(Value::as_str) == Some("user") {
            let s = redact_json_value(msg).to_string();
            let mut end = s.len().min(600);
            while end > 0 && !s.is_char_boundary(end) {
                end -= 1;
            }
            return s[..end].to_owned();
        }
    }
    messages
        .last()
        .map(|m| {
            let s = redact_json_value(m).to_string();
            let mut end = s.len().min(600);
            while end > 0 && !s.is_char_boundary(end) {
                end -= 1;
            }
            s[..end].to_owned()
        })
        .unwrap_or_default()
}
