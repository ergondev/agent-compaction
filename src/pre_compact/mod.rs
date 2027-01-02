use std::collections::HashSet;
use std::env;
use std::fs;
use std::io::{self, IsTerminal, Read};
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::config::BudgetTier;
use crate::hooks::{
    CompactionTrigger, HOOK_SCHEMA_VERSION_V1, HookDiscoveryConfig, HookEvent, HookRunner,
    PreCompactInput, ProviderKind, SkillRef,
};
use crate::reload::{
    StateStore, TranscriptWatermark, extract_session_id_from_json, truncate_utf8_prefix,
};
use crate::scoring::groups::message_has_mutating_tool;
use crate::scoring::{
    HeuristicScorer, SalienceScorer, ScoreCandidate, ScoreRequest, ScorerConfig, fnv1a_64,
    redact_secrets,
};
use crate::skills::estimate_tokens_str;
use crate::telemetry::{TelemetrySink, current_utc_rfc3339};

/// Environment variable configuring the minimum transcript byte size before `agy` pre-compact fires.
pub const ENV_AGENT_COMPACTION_AGY_MIN_BYTES: &str = "AGENT_COMPACTION_AGY_MIN_BYTES";

/// Environment variable configuring the byte growth step between subsequent `agy` pre-compact runs.
pub const ENV_AGENT_COMPACTION_AGY_STEP_BYTES: &str = "AGENT_COMPACTION_AGY_STEP_BYTES";

/// Default minimum transcript size in bytes for `agy` byte-step gating (~300K-400K tokens).
pub const DEFAULT_AGY_MIN_BYTES: u64 = 1_600_000;

/// Default byte growth step for `agy` byte-step gating.
pub const DEFAULT_AGY_STEP_BYTES: u64 = 600_000;

/// Default maximum number of high-salience turns to keep.
pub const DEFAULT_TOP_TURNS: usize = 12;

/// Default minimum salience score threshold `[0.0, 1.0]`.
pub const DEFAULT_SALIENCE_THRESHOLD: f64 = 0.55;

/// Maximum number of recent turns extracted from a transcript for scoring.
pub const MAX_RECENT_TURNS: usize = 60;

/// Maximum byte length for each turn's preview string (truncated at UTF-8 char boundaries).
pub const MAX_TURN_PREVIEW_BYTES: usize = 320;

/// Output format for `agent-compaction pre-compact` / `salience`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, ValueEnum)]
pub enum PreCompactOutputFormat {
    /// Plain text highlight block (or empty string when nothing to emit).
    #[default]
    Default,
    /// Plain text highlight block (alias for `default`).
    Text,
    /// Plain text highlight block for Claude Code `PreCompact` hooks.
    Claude,
    /// Plain text highlight block for Codex hooks.
    Codex,
    /// Gemini CLI `PreCompress` hook JSON envelope (`{}` when empty).
    Gemini,
    /// Antigravity (`agy`) `injectSteps` hook JSON envelope (`{}` when empty).
    Agy,
    /// Structured pretty JSON (`kept`, `pinned_skills`, `extra_instructions`, `meta`).
    Json,
}

impl PreCompactOutputFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Text => "text",
            Self::Claude => "claude",
            Self::Codex => "codex",
            Self::Gemini => "gemini",
            Self::Agy => "agy",
            Self::Json => "json",
        }
    }

    pub fn inferred_provider(self) -> ProviderKind {
        match self {
            Self::Claude => ProviderKind::Claude,
            Self::Codex => ProviderKind::Codex,
            Self::Gemini | Self::Agy => ProviderKind::Gemini,
            Self::Default | Self::Text | Self::Json => ProviderKind::Generic,
        }
    }
}

/// Configuration for a `pre-compact` / `salience` execution.
#[derive(Debug, Clone)]
pub struct PreCompactOptions {
    pub format: PreCompactOutputFormat,
    pub transcript: Option<PathBuf>,
    pub session_id: Option<String>,
    pub top: usize,
    pub threshold: f64,
    pub state_dir: Option<PathBuf>,
    pub min_bytes: Option<u64>,
    pub step_bytes: Option<u64>,
    pub scorer_url: Option<String>,
    pub scorer_fallback_url: Option<String>,
    pub scorer_timeout_ms: Option<u64>,
    pub scorer_api_key_file: Option<PathBuf>,
    pub ca_cert: Option<PathBuf>,
    pub log_file: Option<PathBuf>,
    pub log_schema: Option<String>,
    pub profile: Option<String>,
    pub budget_tier: Option<BudgetTier>,
}

impl Default for PreCompactOptions {
    fn default() -> Self {
        Self {
            format: PreCompactOutputFormat::Default,
            transcript: None,
            session_id: None,
            top: DEFAULT_TOP_TURNS,
            threshold: DEFAULT_SALIENCE_THRESHOLD,
            state_dir: None,
            min_bytes: None,
            step_bytes: None,
            scorer_url: None,
            scorer_fallback_url: None,
            scorer_timeout_ms: None,
            scorer_api_key_file: None,
            ca_cert: None,
            log_file: None,
            log_schema: None,
            profile: None,
            budget_tier: None,
        }
    }
}

/// A high-salience turn retained for the pre-compaction highlight block.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KeptTurn {
    pub index: usize,
    pub role: String,
    pub score: f64,
    pub preview: String,
}

/// Metadata accompanying structured `json` output for `pre-compact`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PreCompactMeta {
    pub session_id: String,
    pub format: String,
    pub total_turns: usize,
    pub kept_count: usize,
    pub threshold: f64,
    pub top: usize,
    pub gated: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub budget_tier: Option<BudgetTier>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub transcript_bytes: Option<u64>,
    pub duration_ms: u64,
}

/// Structured JSON output returned when `--format json` is selected.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PreCompactJsonOutput {
    pub kept: Vec<KeptTurn>,
    pub pinned_skills: Vec<SkillRef>,
    pub extra_instructions: Vec<String>,
    pub meta: PreCompactMeta,
}

/// Telemetry record emitted for `pre-compact` / `compaction_salience` runs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PreCompactTelemetryEvent {
    pub schema: String,
    pub event: String,
    pub kind: String,
    pub timestamp: String,
    pub session_id: String,
    pub provider: ProviderKind,
    pub format: String,
    pub total_turns: usize,
    pub kept_turns: usize,
    pub pinned_skills_count: usize,
    pub extra_instructions_count: usize,
    pub gated: bool,
    pub duration_ms: u64,
}

#[derive(Debug, Clone)]
struct ExtractedTurn {
    index: usize,
    role: String,
    text: String,
    preview: String,
    is_mutating: bool,
    has_error: bool,
    raw: Value,
}

/// Executes `agent-compaction pre-compact` / `salience` with full fail-open guarantees.
///
/// When `stdin_override` is `Some`, uses that string instead of reading process stdin.
pub fn run_pre_compact(
    options: PreCompactOptions,
    discovery_cfg: &HookDiscoveryConfig,
    stdin_override: Option<&str>,
) -> Result<String, String> {
    let start = Instant::now();
    let format = options.format;

    // 1. Read optional stdin JSON when `--transcript` is omitted (or when stdin_override is given).
    let stdin_raw: Option<String> = if let Some(override_text) = stdin_override {
        Some(override_text.to_owned())
    } else if options.transcript.is_none() && !io::stdin().is_terminal() {
        let mut buf = String::new();
        match io::stdin().read_to_string(&mut buf) {
            Ok(_) => Some(buf),
            Err(_) => {
                return Ok(empty_output_for_format(
                    format, "default", &options, false, start,
                ));
            }
        }
    } else {
        None
    };

    let stdin_json: Option<Value> = match stdin_raw.as_deref().map(str::trim) {
        Some("") | None => None,
        Some(raw) => match serde_json::from_str::<Value>(raw) {
            Ok(val) => Some(val),
            Err(_) => {
                // Fail open cleanly on malformed hook stdin.
                let fallback_sid = options
                    .session_id
                    .clone()
                    .unwrap_or_else(|| "default".to_owned());
                return Ok(empty_output_for_format(
                    format,
                    &fallback_sid,
                    &options,
                    false,
                    start,
                ));
            }
        },
    };

    // 2. Resolve transcript path and session_id.
    let transcript_path: Option<PathBuf> = options.transcript.clone().or_else(|| {
        stdin_json
            .as_ref()
            .and_then(extract_transcript_path_from_json)
            .map(PathBuf::from)
    });

    let session_id = resolve_session_id(
        options.session_id.as_deref(),
        stdin_json.as_ref(),
        transcript_path.as_deref(),
    );

    let cwd = stdin_json
        .as_ref()
        .and_then(|v| v.get("cwd").and_then(Value::as_str))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| env::current_dir().ok().map(|p| p.display().to_string()));

    let state_store = StateStore::resolve(
        options.state_dir.clone(),
        discovery_cfg.config_dir.as_deref(),
    );
    let telemetry =
        TelemetrySink::from_options(options.log_file.clone(), options.log_schema.clone());

    // 3. `agy` byte-step gating when `--format agy` and a transcript path is provided.
    let mut transcript_bytes: Option<u64> = None;
    if let Some(ref path) = transcript_path {
        match fs::metadata(path) {
            Ok(meta) => {
                let bytes = meta.len();
                transcript_bytes = Some(bytes);
                if format == PreCompactOutputFormat::Agy {
                    let min_bytes = resolve_agy_bytes(
                        options.min_bytes,
                        ENV_AGENT_COMPACTION_AGY_MIN_BYTES,
                        DEFAULT_AGY_MIN_BYTES,
                    );
                    let step_bytes = resolve_agy_bytes(
                        options.step_bytes,
                        ENV_AGENT_COMPACTION_AGY_STEP_BYTES,
                        DEFAULT_AGY_STEP_BYTES,
                    );

                    if !should_fire_agy_gate(
                        state_store.as_ref(),
                        &session_id,
                        path,
                        bytes,
                        min_bytes,
                        step_bytes,
                    ) {
                        record_telemetry(
                            telemetry.as_ref(),
                            &session_id,
                            format,
                            0,
                            0,
                            0,
                            0,
                            true,
                            start,
                        );
                        return Ok(empty_output_for_format(
                            format,
                            &session_id,
                            &options,
                            true,
                            start,
                        ));
                    }
                }
            }
            Err(_) => {
                // Missing or unreadable transcript file: fail open cleanly.
                return Ok(empty_output_for_format(
                    format,
                    &session_id,
                    &options,
                    false,
                    start,
                ));
            }
        }
    }

    // 4. Load raw messages from transcript file or inline stdin `messages`/`contents`.
    let raw_messages: Vec<Value> = if let Some(ref path) = transcript_path {
        let Ok(raw_text) = fs::read_to_string(path) else {
            return Ok(empty_output_for_format(
                format,
                &session_id,
                &options,
                false,
                start,
            ));
        };
        parse_transcript_messages(&raw_text)
    } else if let Some(ref stdin_val) = stdin_json {
        extract_inline_messages(stdin_val)
    } else {
        Vec::new()
    };

    // 5. Extract recent turns (up to MAX_RECENT_TURNS) and score them.
    let recent_turns = extract_recent_turns(&raw_messages, MAX_RECENT_TURNS);
    let total_turns = recent_turns.len();
    let kept = if recent_turns.is_empty() || options.top == 0 {
        Vec::new()
    } else {
        score_and_select_turns(&recent_turns, &options)
    };

    // 5b. Extract and persist keyed live-state snapshots when a StateStore is available.
    if let Some(ref store) = state_store
        && !raw_messages.is_empty()
    {
        let superseded =
            crate::state_blocks::supersede_keyed_state_blocks(&raw_messages, &Default::default());
        if !superseded.live_entries.is_empty() {
            let _ = store.upsert_live_state(&session_id, &superseded.live_entries);
        }
    }

    // 6. Load session-pinned skills from StateStore.
    let mut pinned_skills: Vec<SkillRef> = Vec::new();
    let mut seen_skills: HashSet<(String, String)> = HashSet::new();
    if let Some(ref store) = state_store
        && let Ok(session) = store.load_session(&session_id)
    {
        for skill in session.pinned_skills {
            if seen_skills.insert((skill.name.clone(), skill.path.clone())) {
                pinned_skills.push(skill);
            }
        }
    }

    // 7. Invoke configured `hooks.d/pre-compact/` drop-ins (passing v1 PreCompactInput)
    // and merge returned `extra_instructions`, `pinned_context`, and `pinned_skills`.
    let mut extra_instructions: Vec<String> = Vec::new();
    let resolved_budget_tier = BudgetTier::resolve_optional(options.budget_tier)?;
    let resolved_profile =
        crate::profiles::CompactionProfile::resolve_optional(options.profile.as_deref())?;
    if let Some(ref profile) = resolved_profile
        && let Some(ref contract) = profile.role_contract
    {
        push_unique_non_empty(&mut extra_instructions, contract);
    }
    let runner = HookRunner::from_config(discovery_cfg);
    if !runner.discovered().pre_compact.is_empty() {
        let tokens_before: u64 = recent_turns
            .iter()
            .map(|t| estimate_tokens_str(&t.text))
            .sum();
        let hook_messages: Vec<Value> = recent_turns.iter().map(|t| t.raw.clone()).collect();
        let hook_input = PreCompactInput {
            schema_version: HOOK_SCHEMA_VERSION_V1,
            event: HookEvent::PreCompact,
            compaction_id: generate_hook_compaction_id(),
            session_id: session_id.clone(),
            thread_id: Some(session_id.clone()),
            parent_thread_id: None,
            run_id: None,
            project: None,
            provider: format.inferred_provider(),
            model: "native-hook".to_owned(),
            trigger: CompactionTrigger::Auto,
            tokens_before,
            target_tokens: resolved_budget_tier.map_or(0, BudgetTier::target_tokens),
            cwd,
            transcript_path: transcript_path.as_ref().map(|p| p.display().to_string()),
            issue_ids: Vec::new(),
            active_skills: pinned_skills.clone(),
            messages: hook_messages,
        };
        let report = runner.run_pre_compact(&hook_input);

        for instr in report.extra_instructions {
            push_unique_non_empty(&mut extra_instructions, &instr);
        }
        for pinned in report.pinned_context {
            push_unique_non_empty(&mut extra_instructions, &pinned.text);
        }
        for skill in report.pinned_skills {
            if !skill.name.trim().is_empty()
                && seen_skills.insert((skill.name.clone(), skill.path.clone()))
            {
                pinned_skills.push(skill);
            }
        }
        for meta in report.metadata_by_hook.values() {
            if let Some(val) = meta.get("extra_instructions") {
                match val {
                    Value::String(s) => push_unique_non_empty(&mut extra_instructions, s),
                    Value::Array(items) => {
                        for item in items {
                            if let Some(s) = item.as_str() {
                                push_unique_non_empty(&mut extra_instructions, s);
                            }
                        }
                    }
                    _ => {}
                }
            }
            if let Some(Value::Array(items)) = meta.get("pinned_skills") {
                for item in items {
                    if let Ok(skill) = serde_json::from_value::<SkillRef>(item.clone())
                        && !skill.name.trim().is_empty()
                        && seen_skills.insert((skill.name.clone(), skill.path.clone()))
                    {
                        pinned_skills.push(skill);
                    }
                }
            }
        }
    }

    // 8. Persist `agy` byte watermark after a non-gated pass.
    if format == PreCompactOutputFormat::Agy
        && let (Some(store), Some(path), Some(bytes)) = (
            state_store.as_ref(),
            transcript_path.as_ref(),
            transcript_bytes,
        )
    {
        let watermark = TranscriptWatermark {
            session_id: session_id.clone(),
            transcript_path: path.display().to_string(),
            last_bytes: bytes,
            updated_at: current_utc_rfc3339(),
        };
        let _ = store.save_watermark(&watermark);
    }

    // 9. Record telemetry event if configured.
    record_telemetry(
        telemetry.as_ref(),
        &session_id,
        format,
        total_turns,
        kept.len(),
        pinned_skills.len(),
        extra_instructions.len(),
        false,
        start,
    );

    // 10. Render output in the requested format.
    let duration_ms = start.elapsed().as_millis() as u64;
    let meta = PreCompactMeta {
        session_id,
        format: format.as_str().to_owned(),
        total_turns,
        kept_count: kept.len(),
        threshold: options.threshold,
        top: options.top,
        gated: false,
        budget_tier: resolved_budget_tier,
        transcript_bytes,
        duration_ms,
    };

    render_pre_compact_output(format, kept, pinned_skills, extra_instructions, meta)
}

fn render_pre_compact_output(
    format: PreCompactOutputFormat,
    kept: Vec<KeptTurn>,
    pinned_skills: Vec<SkillRef>,
    extra_instructions: Vec<String>,
    meta: PreCompactMeta,
) -> Result<String, String> {
    if format == PreCompactOutputFormat::Json {
        let out = PreCompactJsonOutput {
            kept,
            pinned_skills,
            extra_instructions,
            meta,
        };
        return serde_json::to_string_pretty(&out).map_err(|e| e.to_string());
    }

    let text = format_highlight_text(&kept, &pinned_skills, &extra_instructions);
    match format {
        PreCompactOutputFormat::Default
        | PreCompactOutputFormat::Text
        | PreCompactOutputFormat::Claude
        | PreCompactOutputFormat::Codex => Ok(text),
        PreCompactOutputFormat::Gemini => {
            if text.is_empty() {
                return Ok("{}".to_owned());
            }
            let envelope = serde_json::json!({
                "systemMessage": text,
                "hookSpecificOutput": {
                    "hookEventName": "PreCompress",
                    "additionalContext": text,
                }
            });
            serde_json::to_string(&envelope).map_err(|e| e.to_string())
        }
        PreCompactOutputFormat::Agy => {
            if text.is_empty() {
                return Ok("{}".to_owned());
            }
            let envelope = serde_json::json!({
                "injectSteps": [
                    {
                        "systemMessage": {
                            "systemMessage": text,
                        }
                    }
                ]
            });
            serde_json::to_string(&envelope).map_err(|e| e.to_string())
        }
        PreCompactOutputFormat::Json => unreachable!(),
    }
}

/// Formats the plain-text pre-compaction salience highlight block.
pub fn format_highlight_text(
    kept: &[KeptTurn],
    pinned_skills: &[SkillRef],
    extra_instructions: &[String],
) -> String {
    if kept.is_empty() && pinned_skills.is_empty() && extra_instructions.is_empty() {
        return String::new();
    }

    let mut sections: Vec<String> = Vec::new();

    if !kept.is_empty() {
        let mut lines = vec![
            "Pre-compaction salience highlights (include these in the checkpoint):".to_owned(),
        ];
        for turn in kept {
            lines.push(format!(
                "- [{}, {:.2}] {}",
                turn.role, turn.score, turn.preview
            ));
        }
        sections.push(lines.join("\n"));
    }

    if !pinned_skills.is_empty() {
        let mut lines = vec!["Active pinned skills to preserve:".to_owned()];
        for skill in pinned_skills {
            if skill.path.trim().is_empty() {
                lines.push(format!("- {}", skill.name));
            } else {
                lines.push(format!("- {} ({})", skill.name, skill.path));
            }
        }
        sections.push(lines.join("\n"));
    }

    if !extra_instructions.is_empty() {
        let mut lines = vec!["Additional compaction instructions:".to_owned()];
        for instr in extra_instructions {
            lines.push(format!("- {instr}"));
        }
        sections.push(lines.join("\n"));
    }

    sections.join("\n\n")
}

fn empty_output_for_format(
    format: PreCompactOutputFormat,
    session_id: &str,
    options: &PreCompactOptions,
    gated: bool,
    start: Instant,
) -> String {
    match format {
        PreCompactOutputFormat::Default
        | PreCompactOutputFormat::Text
        | PreCompactOutputFormat::Claude
        | PreCompactOutputFormat::Codex => String::new(),
        PreCompactOutputFormat::Gemini | PreCompactOutputFormat::Agy => "{}".to_owned(),
        PreCompactOutputFormat::Json => {
            let out = PreCompactJsonOutput {
                kept: Vec::new(),
                pinned_skills: Vec::new(),
                extra_instructions: Vec::new(),
                meta: PreCompactMeta {
                    session_id: session_id.to_owned(),
                    format: format.as_str().to_owned(),
                    total_turns: 0,
                    kept_count: 0,
                    threshold: options.threshold,
                    top: options.top,
                    gated,
                    budget_tier: options.budget_tier,
                    transcript_bytes: None,
                    duration_ms: start.elapsed().as_millis() as u64,
                },
            };
            serde_json::to_string_pretty(&out).unwrap_or_else(|_| "{}".to_owned())
        }
    }
}

fn resolve_agy_bytes(explicit: Option<u64>, env_var: &str, default_val: u64) -> u64 {
    if let Some(val) = explicit {
        return val;
    }
    env::var(env_var)
        .ok()
        .and_then(|raw| raw.trim().parse::<u64>().ok())
        .unwrap_or(default_val)
}

fn should_fire_agy_gate(
    state_store: Option<&StateStore>,
    session_id: &str,
    transcript_path: &Path,
    current_bytes: u64,
    min_bytes: u64,
    step_bytes: u64,
) -> bool {
    if current_bytes < min_bytes {
        if let Some(store) = state_store
            && let Ok(Some(mut watermark)) = store.load_watermark(session_id)
            && watermark.transcript_path == transcript_path.display().to_string()
            && watermark.last_bytes > current_bytes
        {
            watermark.last_bytes = 0;
            watermark.updated_at = current_utc_rfc3339();
            let _ = store.save_watermark(&watermark);
        }
        return false;
    }
    let Some(store) = state_store else {
        return true;
    };
    let Ok(Some(watermark)) = store.load_watermark(session_id) else {
        return true;
    };
    if watermark.transcript_path != transcript_path.display().to_string() {
        return true;
    }
    if current_bytes < watermark.last_bytes {
        // Transcript shrank/rotated while still >= min_bytes: allow firing.
        return true;
    }
    current_bytes.saturating_sub(watermark.last_bytes) >= step_bytes
}

fn extract_transcript_path_from_json(value: &Value) -> Option<String> {
    let obj = value.as_object()?;
    for key in ["transcript_path", "transcriptPath"] {
        if let Some(raw) = obj.get(key).and_then(Value::as_str) {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_owned());
            }
        }
    }
    None
}

fn resolve_session_id(
    explicit: Option<&str>,
    stdin_json: Option<&Value>,
    transcript_path: Option<&Path>,
) -> String {
    if let Some(raw) = explicit {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return trimmed.to_owned();
        }
    }
    if let Some(val) = stdin_json
        && let Some(id) = extract_session_id_from_json(val)
    {
        return id;
    }
    if let Some(path) = transcript_path
        && let Some(stem) = path.file_stem().and_then(|s| s.to_str())
    {
        let trimmed = stem.trim();
        if !trimmed.is_empty() {
            return trimmed.to_owned();
        }
    }
    "default".to_owned()
}

/// Parses a transcript file (JSON array, JSON object with `messages`/`contents`, or JSONL).
pub fn parse_transcript_messages(raw_text: &str) -> Vec<Value> {
    let trimmed = raw_text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }

    if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
        let extracted = extract_inline_messages(&val);
        if !extracted.is_empty() {
            return extracted;
        }
        if val.is_object() {
            return vec![val];
        }
    }

    // Parse as JSONL, tolerating blank or malformed lines so partial writes fail open.
    let mut items = Vec::new();
    for line in trimmed.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if let Ok(val) = serde_json::from_str::<Value>(line) {
            items.push(val);
        }
    }
    items
}

fn extract_inline_messages(value: &Value) -> Vec<Value> {
    match value {
        Value::Array(items) => items.clone(),
        Value::Object(obj) => {
            for key in ["messages", "contents", "turns", "steps", "events"] {
                if let Some(Value::Array(items)) = obj.get(key) {
                    return items.clone();
                }
            }
            if let Some(Value::Array(items)) = obj.get("request").and_then(|r| r.get("contents")) {
                return items.clone();
            }
            Vec::new()
        }
        _ => Vec::new(),
    }
}

fn extract_recent_turns(raw_messages: &[Value], max_turns: usize) -> Vec<ExtractedTurn> {
    let mut all_turns = Vec::new();
    for (idx, msg) in raw_messages.iter().enumerate() {
        if let Some(turn) = extract_single_turn(idx, msg) {
            all_turns.push(turn);
        }
    }
    if all_turns.len() > max_turns {
        all_turns.split_off(all_turns.len() - max_turns)
    } else {
        all_turns
    }
}

fn extract_single_turn(index: usize, msg: &Value) -> Option<ExtractedTurn> {
    let obj = msg.as_object()?;

    // Unwrap nested `message` (Claude JSONL) or `payload` (Codex JSONL) containers.
    let inner = obj
        .get("message")
        .filter(|v| v.is_object())
        .or_else(|| obj.get("payload").filter(|v| v.is_object()))
        .unwrap_or(msg);

    let role = infer_role(obj, inner);
    if role == "system" {
        return None;
    }

    let mut text_parts = Vec::new();
    collect_text_from_turn(inner, &mut text_parts);
    if text_parts.is_empty() && !std::ptr::eq(inner, msg) {
        collect_text_from_turn(msg, &mut text_parts);
    }

    let raw_text = text_parts
        .into_iter()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("\n");

    if raw_text.is_empty() {
        return None;
    }

    let text = strip_injected_and_salience_blocks(&raw_text);
    if text.is_empty() || is_tool_status_noise(&text) {
        return None;
    }

    let collapsed = collapse_whitespace(&text);
    let preview = if collapsed.len() > MAX_TURN_PREVIEW_BYTES {
        format!(
            "{}...",
            truncate_utf8_prefix(&collapsed, MAX_TURN_PREVIEW_BYTES)
        )
    } else {
        collapsed
    };

    let is_mutating = message_has_mutating_tool(msg) || message_has_mutating_tool(inner);
    let has_error = has_structured_error_flag(msg)
        || has_structured_error_flag(inner)
        || text_has_error_signal(&text);

    Some(ExtractedTurn {
        index,
        role,
        text,
        preview,
        is_mutating,
        has_error,
        raw: msg.clone(),
    })
}

fn has_structured_error_flag(msg: &Value) -> bool {
    if msg.get("is_error").and_then(Value::as_bool) == Some(true) {
        return true;
    }
    if let Some(blocks) = msg.get("content").and_then(Value::as_array) {
        return blocks
            .iter()
            .any(|b| b.get("is_error").and_then(Value::as_bool) == Some(true));
    }
    false
}

fn text_has_error_signal(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    lower.contains("error:")
        || lower.contains("failed")
        || lower.contains("panic")
        || lower.contains("exception")
        || lower.contains("traceback")
        || lower.contains("exit code")
}

/// Returns the byte slice starting at `offset` lowercased for ASCII case-insensitive matching.
/// Preserves exact byte offsets for ASCII tags (safe with arbitrary UTF-8 content because
/// ASCII bytes `0x00..=0x7F` never appear inside multi-byte UTF-8 sequences).
fn find_ascii_ci(haystack: &str, needle_lower_ascii: &[u8], from: usize) -> Option<usize> {
    let bytes = haystack.as_bytes();
    let n = needle_lower_ascii.len();
    if n == 0 || from + n > bytes.len() {
        return None;
    }
    for i in from..=(bytes.len() - n) {
        if bytes[i..i + n]
            .iter()
            .zip(needle_lower_ascii.iter())
            .all(|(a, b)| a.to_ascii_lowercase() == *b)
        {
            return Some(i);
        }
    }
    None
}

/// Strips `<SYSTEM_MESSAGE>...</SYSTEM_MESSAGE>` blocks (case-insensitive, multiline,
/// tracking nesting depth across nested blocks, handling multiple sibling blocks,
/// orphan closing tags, and unclosed outer or inner `<SYSTEM_MESSAGE>` safely without
/// panicking on UTF-8 char boundaries).
fn strip_system_message_blocks(input: &str) -> String {
    const OPEN_TAG: &[u8] = b"<system_message>";
    const CLOSE_TAG: &[u8] = b"</system_message>";

    let mut out = String::with_capacity(input.len());
    let mut cursor = 0;

    while let Some(open_pos) = find_ascii_ci(input, OPEN_TAG, cursor) {
        if input.is_char_boundary(cursor) && input.is_char_boundary(open_pos) {
            out.push_str(&input[cursor..open_pos]);
        }

        let mut depth: usize = 1;
        let mut scan = open_pos + OPEN_TAG.len();
        let mut closed = false;

        while depth > 0 {
            let next_open = find_ascii_ci(input, OPEN_TAG, scan);
            let next_close = find_ascii_ci(input, CLOSE_TAG, scan);

            match (next_open, next_close) {
                (Some(o), Some(c)) if o < c => {
                    depth += 1;
                    scan = o + OPEN_TAG.len();
                }
                (_, Some(c)) => {
                    depth -= 1;
                    scan = c + CLOSE_TAG.len();
                    if depth == 0 {
                        closed = true;
                    }
                }
                (Some(_), None) | (None, None) => {
                    // Unclosed outer or inner <SYSTEM_MESSAGE>: drop the remainder safely.
                    cursor = input.len();
                    break;
                }
            }
        }

        if closed {
            cursor = scan;
            let next_is_ws = input[cursor..]
                .chars()
                .next()
                .is_some_and(char::is_whitespace);
            let prev_is_ws = out.chars().next_back().is_some_and(char::is_whitespace);
            if !out.is_empty() && !prev_is_ws && !next_is_ws {
                out.push(' ');
            }
        } else {
            break;
        }
    }

    if cursor < input.len() && input.is_char_boundary(cursor) {
        out.push_str(&input[cursor..]);
    }
    out
}

const SALIENCE_BLOCK_HEADERS: &[&str] = &[
    "Pre-compaction salience highlights (include these in the checkpoint):",
    "Active pinned skills to preserve:",
    "Additional compaction instructions:",
];

/// Strips standalone prior `agent-compaction` salience highlight blocks (header line plus
/// following bullet/blank continuation lines).
fn strip_salience_blocks(input: &str) -> String {
    let mut kept_lines = Vec::new();
    let mut in_salience_block = false;

    for line in input.lines() {
        let trimmed = line.trim();
        if SALIENCE_BLOCK_HEADERS
            .iter()
            .any(|header| trimmed.eq_ignore_ascii_case(header) || trimmed.starts_with(header))
        {
            in_salience_block = true;
            continue;
        }

        if in_salience_block {
            if trimmed.is_empty() {
                // Blank line may separate multiple salience sections; stay ready to strip the next header.
                in_salience_block = false;
                continue;
            }
            if trimmed.starts_with("- ") || trimmed.starts_with("* ") {
                continue;
            }
            in_salience_block = false;
        }

        kept_lines.push(line);
    }

    kept_lines.join("\n").trim().to_owned()
}

fn strip_injected_and_salience_blocks(input: &str) -> String {
    let without_system = strip_system_message_blocks(input);
    // Strip inline salience headers that might appear on the same line after flattening
    // (e.g., joined content blocks with spaces rather than newlines).
    let without_inline = strip_inline_salience_headers(&without_system);
    strip_salience_blocks(&without_inline)
}

fn strip_inline_salience_headers(input: &str) -> String {
    let mut result = input.to_owned();
    for header in SALIENCE_BLOCK_HEADERS {
        let header_lower = header.to_ascii_lowercase();
        let mut cursor = 0;
        while let Some(pos) = find_ascii_ci(&result, header_lower.as_bytes(), cursor) {
            if !result.is_char_boundary(pos) {
                break;
            }
            // If the header is already at the start of a line, let `strip_salience_blocks`
            // handle it cleanly so bullet lines are removed together.
            let prev = result[..pos].chars().next_back();
            if prev.is_none() || prev == Some('\n') {
                cursor = pos + header.len();
                continue;
            }
            result.insert(pos, '\n');
            cursor = pos + 1 + header.len();
        }
    }
    result
}

/// Returns true if the remaining text is purely tool-status / command-exit / boilerplate noise.
fn is_tool_status_noise(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return true;
    }

    let mut has_substantive = false;
    for raw_line in trimmed.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if is_noise_token_sequence(line) {
            continue;
        }
        has_substantive = true;
        break;
    }
    !has_substantive
}

fn is_noise_token_sequence(line: &str) -> bool {
    let lower = line.to_ascii_lowercase();

    // Exact/prefix boilerplate lines.
    if lower == "command output:"
        || lower == "ok"
        || lower == "done"
        || lower == "success"
        || lower == "completed"
    {
        return true;
    }
    if let Some(rest) = lower.strip_prefix("command exited with code ")
        && is_exit_code_suffix(rest)
    {
        return true;
    }
    if let Some(rest) = lower.strip_prefix("exit code:")
        && is_exit_code_suffix(rest.trim())
    {
        return true;
    }
    if let Some(rest) = lower.strip_prefix("status=")
        && is_status_value(rest)
    {
        return true;
    }

    // One or more bare `[tool_use:...]` / `[functionCall:...]` markers (optionally separated by spaces).
    let mut rest = line.trim();
    let mut matched_marker = false;
    while !rest.is_empty() {
        let lower_rest = rest.to_ascii_lowercase();
        if lower_rest.starts_with("[tool_use:") || lower_rest.starts_with("[functioncall:") {
            let Some(end) = rest.find(']') else {
                return false;
            };
            matched_marker = true;
            rest = rest[end + 1..].trim_start();
        } else {
            return false;
        }
    }
    matched_marker
}

fn is_exit_code_suffix(s: &str) -> bool {
    let s = s.trim_end_matches('.');
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit() || b == b'-')
}

fn is_status_value(s: &str) -> bool {
    let val = s.trim_end_matches(['.', ',', ';']);
    matches!(
        val,
        "completed" | "complete" | "ok" | "done" | "success" | "succeeded" | "running" | "pending"
    )
}

fn normalized_fingerprint(text: &str) -> u64 {
    let normalized = collapse_whitespace(text).to_ascii_lowercase();
    fnv1a_64(&normalized)
}

fn infer_role(outer: &serde_json::Map<String, Value>, inner: &Value) -> String {
    if let Some(role) = inner.get("role").and_then(Value::as_str) {
        let trimmed = role.trim();
        if !trimmed.is_empty() {
            return normalize_role(trimmed);
        }
    }
    if let Some(role) = outer.get("role").and_then(Value::as_str) {
        let trimmed = role.trim();
        if !trimmed.is_empty() {
            return normalize_role(trimmed);
        }
    }
    if let Some(ty) = outer.get("type").and_then(Value::as_str) {
        match ty.trim().to_ascii_lowercase().as_str() {
            "user" | "human" => return "user".to_owned(),
            "assistant" | "model" | "ai" => return "assistant".to_owned(),
            "tool" | "tool_result" | "function_call_output" => return "tool".to_owned(),
            "system" => return "system".to_owned(),
            _ => {}
        }
    }
    "turn".to_owned()
}

fn normalize_role(role: &str) -> String {
    match role.to_ascii_lowercase().as_str() {
        "model" | "ai" => "assistant".to_owned(),
        "human" => "user".to_owned(),
        other => other.to_owned(),
    }
}

fn collect_text_from_turn(value: &Value, out: &mut Vec<String>) {
    let Some(obj) = value.as_object() else {
        if let Some(s) = value.as_str() {
            out.push(s.to_owned());
        }
        return;
    };

    if let Some(content) = obj.get("content") {
        collect_content_value(content, out);
    }
    if let Some(parts) = obj.get("parts") {
        collect_content_value(parts, out);
    }
    if let Some(text) = obj.get("text").and_then(Value::as_str) {
        out.push(text.to_owned());
    }
    if let Some(output) = obj.get("output").and_then(Value::as_str) {
        out.push(output.to_owned());
    }
}

fn collect_content_value(value: &Value, out: &mut Vec<String>) {
    match value {
        Value::String(s) => out.push(s.clone()),
        Value::Array(items) => {
            for item in items {
                match item {
                    Value::String(s) => out.push(s.clone()),
                    Value::Object(map) => {
                        if let Some(text) = map.get("text").and_then(Value::as_str) {
                            out.push(text.to_owned());
                        } else if let Some(input_text) =
                            map.get("input_text").and_then(Value::as_str)
                        {
                            out.push(input_text.to_owned());
                        } else if let Some(output_text) =
                            map.get("output_text").and_then(Value::as_str)
                        {
                            out.push(output_text.to_owned());
                        } else if map.get("type").and_then(Value::as_str) == Some("tool_use")
                            && let Some(name) = map.get("name").and_then(Value::as_str)
                        {
                            out.push(format!("[tool_use:{name}]"));
                        } else if let Some(fc) =
                            map.get("functionCall").or_else(|| map.get("function_call"))
                            && let Some(name) = fc.get("name").and_then(Value::as_str)
                        {
                            out.push(format!("[functionCall:{name}]"));
                        } else if let Some(content) = map.get("content") {
                            collect_content_value(content, out);
                        }
                    }
                    _ => {}
                }
            }
        }
        Value::Object(map) => {
            if let Some(text) = map.get("text").and_then(Value::as_str) {
                out.push(text.to_owned());
            }
        }
        _ => {}
    }
}

fn collapse_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn score_and_select_turns(turns: &[ExtractedTurn], options: &PreCompactOptions) -> Vec<KeptTurn> {
    let goal = turns
        .iter()
        .rev()
        .find(|t| t.role == "user")
        .or_else(|| turns.last())
        .map(|t| {
            let redacted = redact_secrets(&t.text);
            truncate_utf8_prefix(&redacted, 500).to_owned()
        })
        .unwrap_or_default();

    let n = turns.len();
    let candidates: Vec<ScoreCandidate> = turns
        .iter()
        .enumerate()
        .map(|(pos, turn)| {
            let redacted_text = redact_secrets(&turn.text);
            let collapsed = collapse_whitespace(&redacted_text);
            let redacted_preview = if collapsed.len() > MAX_TURN_PREVIEW_BYTES {
                format!(
                    "{}...",
                    truncate_utf8_prefix(&collapsed, MAX_TURN_PREVIEW_BYTES)
                )
            } else {
                collapsed
            };
            ScoreCandidate {
                id: format!("turn-{}", turn.index),
                content_key: normalized_fingerprint(&redacted_preview),
                preview: redacted_preview,
                tokens: estimate_tokens_str(&turn.text),
                role: redact_secrets(&turn.role),
                is_mutating: turn.is_mutating,
                has_error: turn.has_error,
                position_ratio: if n <= 1 {
                    1.0
                } else {
                    pos as f64 / (n - 1) as f64
                },
            }
        })
        .collect();

    let request = ScoreRequest { goal, candidates };

    let scorer: Box<dyn SalienceScorer> = ScorerConfig::resolve_with_api_key_file(
        options.scorer_url.clone(),
        options.scorer_fallback_url.clone(),
        options.scorer_timeout_ms,
        options.ca_cert.clone(),
        options.scorer_api_key_file.clone(),
    )
    .and_then(|cfg| cfg.build_scorer(None))
    .unwrap_or_else(|_| Box::new(HeuristicScorer));

    let scores = scorer
        .score(&request)
        .or_else(|_| HeuristicScorer.score(&request))
        .unwrap_or_default();

    let mut scored: Vec<KeptTurn> = turns
        .iter()
        .filter_map(|turn| {
            let id = format!("turn-{}", turn.index);
            let score = scores.get(&id).copied().unwrap_or(0.0);
            if score >= options.threshold {
                Some(KeptTurn {
                    index: turn.index,
                    role: turn.role.clone(),
                    score,
                    preview: turn.preview.clone(),
                })
            } else {
                None
            }
        })
        .collect();

    // Select top-K unique turns by highest score (tie-breaking toward more recent turns).
    scored.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| b.index.cmp(&a.index))
    });

    let mut seen_fingerprints: HashSet<u64> = HashSet::new();
    let mut unique_scored = Vec::with_capacity(scored.len().min(options.top));
    for turn in scored {
        let fp = normalized_fingerprint(&turn.preview);
        if seen_fingerprints.insert(fp) {
            unique_scored.push(turn);
            if unique_scored.len() >= options.top {
                break;
            }
        }
    }

    // Preserve chronological order in output.
    unique_scored.sort_by_key(|t| t.index);
    unique_scored
}

fn push_unique_non_empty(out: &mut Vec<String>, candidate: &str) {
    let trimmed = candidate.trim();
    if !trimmed.is_empty() && !out.iter().any(|existing| existing == trimmed) {
        out.push(trimmed.to_owned());
    }
}

fn generate_hook_compaction_id() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    format!("cmp_pre_{nanos:016x}")
}

#[allow(clippy::too_many_arguments)]
fn record_telemetry(
    sink: Option<&TelemetrySink>,
    session_id: &str,
    format: PreCompactOutputFormat,
    total_turns: usize,
    kept_turns: usize,
    pinned_skills_count: usize,
    extra_instructions_count: usize,
    gated: bool,
    start: Instant,
) {
    let Some(sink) = sink else {
        return;
    };
    let event = PreCompactTelemetryEvent {
        schema: sink.schema().to_owned(),
        event: "pre_compact".to_owned(),
        kind: "compaction_salience".to_owned(),
        timestamp: current_utc_rfc3339(),
        session_id: session_id.to_owned(),
        provider: format.inferred_provider(),
        format: format.as_str().to_owned(),
        total_turns,
        kept_turns,
        pinned_skills_count,
        extra_instructions_count,
        gated,
        duration_ms: start.elapsed().as_millis() as u64,
    };
    let _ = sink.record_serializable(&event);
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn agy_byte_step_defaults_are_raised() {
        assert_eq!(DEFAULT_AGY_MIN_BYTES, 1_600_000);
        assert_eq!(DEFAULT_AGY_STEP_BYTES, 600_000);

        let path = Path::new("/tmp/test-agy.jsonl");
        assert!(!should_fire_agy_gate(
            None,
            "s1",
            path,
            1_599_999,
            DEFAULT_AGY_MIN_BYTES,
            DEFAULT_AGY_STEP_BYTES,
        ));
        assert!(should_fire_agy_gate(
            None,
            "s1",
            path,
            1_600_000,
            DEFAULT_AGY_MIN_BYTES,
            DEFAULT_AGY_STEP_BYTES,
        ));

        let dir = tempfile::tempdir().unwrap();
        let store = StateStore::new(dir.path());
        store
            .save_watermark(&TranscriptWatermark {
                session_id: "s1".to_owned(),
                transcript_path: path.display().to_string(),
                last_bytes: 1_600_000,
                updated_at: "2027-01-01T00:00:00Z".to_owned(),
            })
            .unwrap();
        assert!(!should_fire_agy_gate(
            Some(&store),
            "s1",
            path,
            2_199_999,
            DEFAULT_AGY_MIN_BYTES,
            DEFAULT_AGY_STEP_BYTES,
        ));
        assert!(should_fire_agy_gate(
            Some(&store),
            "s1",
            path,
            2_200_000,
            DEFAULT_AGY_MIN_BYTES,
            DEFAULT_AGY_STEP_BYTES,
        ));
    }

    #[test]
    fn strip_system_message_blocks_handles_case_multiline_utf8_and_unclosed() {
        // Single & case-insensitive
        assert_eq!(
            strip_system_message_blocks("before <SYSTEM_MESSAGE>secret</SYSTEM_MESSAGE> after")
                .trim(),
            "before  after"
        );
        assert_eq!(
            strip_system_message_blocks("before<SYSTEM_MESSAGE>secret</SYSTEM_MESSAGE>after")
                .trim(),
            "before after"
        );
        assert_eq!(
            strip_system_message_blocks("a <system_message>line1\nline2</System_Message> b").trim(),
            "a  b"
        );
        // Multiple blocks
        let multi = "Keep 1 <SYSTEM_MESSAGE>drop 1</SYSTEM_MESSAGE> Keep 2 <system_message>drop 2</system_message> Keep 3";
        let cleaned = strip_system_message_blocks(multi);
        assert!(cleaned.contains("Keep 1"));
        assert!(cleaned.contains("Keep 2"));
        assert!(cleaned.contains("Keep 3"));
        assert!(!cleaned.contains("drop 1"));
        assert!(!cleaned.contains("drop 2"));
        // UTF-8 multibyte text around and inside tags (must not panic)
        let utf8 = "สวัสดี <SYSTEM_MESSAGE>ข้อผิดพลาด error: failed 🚀</SYSTEM_MESSAGE> จบแล้ว";
        let cleaned_utf8 = strip_system_message_blocks(utf8);
        assert!(cleaned_utf8.contains("สวัสดี"));
        assert!(cleaned_utf8.contains("จบแล้ว"));
        assert!(!cleaned_utf8.contains("error:"));
        assert!(!cleaned_utf8.contains("🚀"));
        // Unclosed trailing <SYSTEM_MESSAGE>
        let unclosed = "User goal café <SYSTEM_MESSAGE>trailing unclosed error: panic";
        assert_eq!(
            strip_system_message_blocks(unclosed).trim(),
            "User goal café"
        );
    }

    #[test]
    fn strip_system_message_blocks_handles_nested_and_orphan_tags() {
        // Nested blocks with outer text before/after and mixed casing.
        let nested = "Before <SYSTEM_MESSAGE>outer head <system_message>inner secret</System_Message> outer tail</system_message> After";
        let cleaned = strip_system_message_blocks(nested);
        assert!(cleaned.contains("Before"));
        assert!(cleaned.contains("After"));
        assert!(!cleaned.contains("outer head"));
        assert!(!cleaned.contains("inner secret"));
        assert!(!cleaned.contains("outer tail"));
        assert!(!cleaned.to_ascii_lowercase().contains("system_message"));

        // Nested with unclosed outer tag drops through end of string.
        let nested_unclosed = "Keep <SYSTEM_MESSAGE>outer <system_message>inner</SYSTEM_MESSAGE> still unclosed outer";
        assert_eq!(strip_system_message_blocks(nested_unclosed).trim(), "Keep");

        // Orphan closing tag does not panic or drop valid content.
        let orphan = "Prefix </SYSTEM_MESSAGE> Suffix";
        assert_eq!(strip_system_message_blocks(orphan), orphan);

        // Adjacent nested and sibling blocks with multibyte UTF-8.
        let mixed = "เริ่ม<SYSTEM_MESSAGE>ชั้น1\n<System_Message>ชั้น2</SYSTEM_MESSAGE>\nท้าย1</system_message>กลาง<SYSTEM_MESSAGE>พี่น้อง</SYSTEM_MESSAGE>จบ";
        assert_eq!(strip_system_message_blocks(mixed), "เริ่ม กลาง จบ");
    }

    #[test]
    fn strip_salience_blocks_is_idempotent_and_prevents_recursive_reinjection() {
        let messages = vec![
            json!({"role": "user", "content": "error: build failed in crate alpha"}),
            json!({"role": "assistant", "content": "fixed alpha and all tests pass"}),
        ];

        let opts = PreCompactOptions {
            format: PreCompactOutputFormat::Agy,
            threshold: 0.40,
            ..Default::default()
        };
        let discovery = HookDiscoveryConfig::default();

        let stdin_first = serde_json::to_string(&json!({
            "session_id": "idem-1",
            "messages": messages,
        }))
        .unwrap();
        let first_out = run_pre_compact(opts.clone(), &discovery, Some(&stdin_first)).unwrap();
        let first_val: Value = serde_json::from_str(&first_out).unwrap();
        let injected_text = first_val["injectSteps"][0]["systemMessage"]["systemMessage"]
            .as_str()
            .expect("injected systemMessage string");
        assert!(injected_text.contains("Pre-compaction salience highlights"));

        // Feed the injected output back as both a `system` message AND a `user` message
        // wrapping `<SYSTEM_MESSAGE>` AND a standalone `user` message containing the salience block.
        let reinjected_only = vec![
            json!({"role": "system", "content": injected_text}),
            json!({"role": "user", "content": format!("<SYSTEM_MESSAGE>\n{injected_text}\n</SYSTEM_MESSAGE>")}),
            json!({"role": "user", "content": injected_text}),
        ];
        let stdin_second = serde_json::to_string(&json!({
            "session_id": "idem-2",
            "messages": reinjected_only,
        }))
        .unwrap();
        let second_out = run_pre_compact(opts, &discovery, Some(&stdin_second)).unwrap();
        assert_eq!(second_out, "{}");
    }

    #[test]
    fn stripped_system_message_does_not_trigger_has_error() {
        let msg = json!({
            "role": "user",
            "content": "Discuss release notes.\n<SYSTEM_MESSAGE>error: failed panic traceback exit code 1</SYSTEM_MESSAGE>"
        });
        let turn = extract_single_turn(0, &msg).expect("turn kept");
        assert!(!turn.has_error);
        assert_eq!(turn.text, "Discuss release notes.");
    }

    #[test]
    fn system_role_and_tool_status_noise_are_filtered_out() {
        assert!(
            extract_single_turn(0, &json!({"role": "system", "content": "error: sys"})).is_none()
        );
        assert!(
            extract_single_turn(
                1,
                &json!({"role": "assistant", "content": "[tool_use:run_command]"})
            )
            .is_none()
        );
        assert!(
            extract_single_turn(
                2,
                &json!({"role": "assistant", "content": "[functionCall:read_file]"})
            )
            .is_none()
        );
        assert!(
            extract_single_turn(
                3,
                &json!({"role": "tool", "content": "Command exited with code 0"})
            )
            .is_none()
        );
        assert!(extract_single_turn(4, &json!({"role": "tool", "content": "Command output:\nstatus=completed\nExit code: 0"})).is_none());
        assert!(
            extract_single_turn(
                5,
                &json!({"role": "assistant", "content": "status=completed"})
            )
            .is_none()
        );
        assert!(extract_single_turn(6, &json!({"role": "user", "content": "<SYSTEM_MESSAGE>only injected</SYSTEM_MESSAGE>"})).is_none());

        // Substantive content alongside a tool marker is preserved.
        let substantive = json!({
            "role": "assistant",
            "content": [
                {"type": "tool_use", "name": "edit_file"},
                {"type": "text", "text": "Updated config default to 400000 tokens."}
            ]
        });
        let kept = extract_single_turn(7, &substantive).expect("substantive turn kept");
        assert!(kept.text.contains("Updated config default"));
    }

    #[test]
    fn deduplicates_repeated_and_whitespace_equivalent_turns() {
        let messages = vec![
            json!({"role": "user", "content": "Error: build failed in module alpha"}),
            json!({"role": "user", "content": "  error:   build\tfailed\nin  module   alpha  "}),
            json!({"role": "assistant", "content": "Fixed module beta error: panic resolved"}),
        ];
        let opts = PreCompactOptions {
            format: PreCompactOutputFormat::Json,
            threshold: 0.40,
            top: 10,
            ..Default::default()
        };
        let stdin = serde_json::to_string(&json!({
            "session_id": "dedup-1",
            "messages": messages,
        }))
        .unwrap();
        let out = run_pre_compact(opts, &HookDiscoveryConfig::default(), Some(&stdin)).unwrap();
        let parsed: PreCompactJsonOutput = serde_json::from_str(&out).unwrap();
        let alpha_count = parsed
            .kept
            .iter()
            .filter(|t| t.preview.to_ascii_lowercase().contains("module alpha"))
            .count();
        assert_eq!(alpha_count, 1, "expected duplicate turn to be emitted once");
    }
}
