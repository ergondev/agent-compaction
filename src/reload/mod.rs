use std::collections::BTreeMap;
use std::env;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

use crate::hooks::{PostCompactOutput, RehydrateBlock, SkillRef, default_config_dir};
use crate::pinned_context::{PinnedContextStore, ResolvedPinnedEntry};
use crate::skills::estimate_tokens_str;
use crate::state_blocks::LiveStateEntry;
use crate::telemetry::current_utc_rfc3339;

/// Environment variable overriding the directory used for per-session reload state persistence.
pub const ENV_AGENT_COMPACTION_STATE_DIR: &str = "AGENT_COMPACTION_STATE_DIR";

/// Maximum number of bytes read from any single `SKILL.md` file to keep reload bounded.
pub const MAX_SKILL_FILE_BYTES: usize = 256 * 1024;

static TMP_FILE_SEQ: AtomicU64 = AtomicU64::new(1);

/// Output format for `agent-compaction reload`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, ValueEnum)]
pub enum ReloadOutputFormat {
    /// Emit `PostCompactOutput` JSON (`rehydrate_blocks` and `reload_skills`).
    #[default]
    Json,
    /// Emit raw `<reloaded_skill>` (and optional `<state_context>`) text blocks.
    Text,
    /// Emit Claude Code `SessionStart` hook JSON envelope (`{}` when empty).
    Claude,
    /// Emit Gemini CLI `SessionStart` hook JSON envelope (`{}` when empty).
    Gemini,
    /// Emit Antigravity (`agy`) `injectSteps` hook JSON envelope (`{}` when empty).
    Agy,
}

/// Output format for `agent-compaction reload track-stdin`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, ValueEnum)]
pub enum TrackStdinFormat {
    /// Emit empty string (suitable for Claude, Codex, and OpenCode hooks).
    #[default]
    Default,
    /// Emit `{}` JSON (suitable for Gemini CLI `AfterTool` hooks).
    Gemini,
    /// Emit `{}` JSON (suitable for Antigravity `agy` `PostToolUse` hooks).
    Agy,
    /// Emit JSON summary when skills are pinned, or `{}` on no-op/fail-open.
    Json,
}

/// Persisted transcript byte watermark for `agy` byte-step pre-compact gating.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranscriptWatermark {
    pub session_id: String,
    pub transcript_path: String,
    pub last_bytes: u64,
    #[serde(default)]
    pub updated_at: String,
}

/// Errors produced by reload state persistence or skill file loading.
#[derive(Debug, Error)]
pub enum ReloadError {
    #[error("failed to read state file '{path}': {source}")]
    Read {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to write state file '{path}': {source}")]
    Write {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to parse state JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid skill pin: {0}")]
    InvalidSkill(String),
}

/// Persisted per-session/per-thread reload state including pinned skills and `STATE_CONTEXT`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SessionState {
    pub session_id: String,
    #[serde(default)]
    pub pinned_skills: Vec<SkillRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state_context: Option<Value>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub live_state: BTreeMap<String, LiveStateEntry>,
    #[serde(default)]
    pub updated_at: String,
}

impl SessionState {
    pub fn new(session_id: impl Into<String>) -> Self {
        Self {
            session_id: session_id.into(),
            pinned_skills: Vec::new(),
            state_context: None,
            live_state: BTreeMap::new(),
            updated_at: current_utc_rfc3339(),
        }
    }

    /// Pins a skill, updating its path if the same skill name is already pinned.
    pub fn pin(&mut self, skill: SkillRef) {
        if let Some(existing) = self.pinned_skills.iter_mut().find(|s| s.name == skill.name) {
            existing.path = skill.path;
        } else {
            self.pinned_skills.push(skill);
        }
        self.updated_at = current_utc_rfc3339();
    }

    /// Removes a pinned skill by name. Returns `true` if a skill was removed.
    pub fn unpin(&mut self, name: &str) -> bool {
        let before = self.pinned_skills.len();
        self.pinned_skills.retain(|s| s.name != name);
        let removed = self.pinned_skills.len() != before;
        if removed {
            self.updated_at = current_utc_rfc3339();
        }
        removed
    }

    /// Updates `STATE_CONTEXT` JSON for this session.
    pub fn set_state_context(&mut self, context: Option<Value>) {
        self.state_context = context;
        self.updated_at = current_utc_rfc3339();
    }
}

/// Directory-backed store persisting per-session pinned skills and `STATE_CONTEXT` JSON.
#[derive(Debug, Clone)]
pub struct StateStore {
    root_dir: PathBuf,
}

impl StateStore {
    pub fn new(root_dir: impl Into<PathBuf>) -> Self {
        Self {
            root_dir: root_dir.into(),
        }
    }

    /// Resolves state directory from explicit override, `$AGENT_COMPACTION_STATE_DIR`,
    /// or `<config_dir>/state`.
    pub fn resolve(explicit: Option<PathBuf>, config_dir: Option<&Path>) -> Option<Self> {
        if let Some(dir) = explicit {
            return Some(Self::new(dir));
        }
        if let Ok(env_dir) = env::var(ENV_AGENT_COMPACTION_STATE_DIR) {
            let trimmed = env_dir.trim();
            if !trimmed.is_empty() {
                return Some(Self::new(PathBuf::from(trimmed)));
            }
        }
        if let Some(cfg) = config_dir {
            return Some(Self::new(cfg.join("state")));
        }
        default_config_dir().map(|cfg| Self::new(cfg.join("state")))
    }

    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    /// Computes the sanitized state file path for `session_id`.
    pub fn session_file_path(&self, session_id: &str) -> PathBuf {
        let safe = sanitize_session_id(session_id);
        self.root_dir.join(format!("{safe}.json"))
    }

    /// Loads session state, returning a fresh empty `SessionState` if no file exists yet.
    pub fn load_session(&self, session_id: &str) -> Result<SessionState, ReloadError> {
        let path = self.session_file_path(session_id);
        if !path.exists() {
            return Ok(SessionState::new(session_id));
        }
        let raw = fs::read_to_string(&path).map_err(|source| ReloadError::Read {
            path: path.display().to_string(),
            source,
        })?;
        let mut parsed: SessionState = serde_json::from_str(&raw)?;
        if parsed.session_id.is_empty() {
            parsed.session_id = session_id.to_owned();
        }
        Ok(parsed)
    }

    /// Atomically persists session state using a temporary file in the same directory + rename.
    pub fn save_session(&self, state: &SessionState) -> Result<(), ReloadError> {
        fs::create_dir_all(&self.root_dir).map_err(|source| ReloadError::Write {
            path: self.root_dir.display().to_string(),
            source,
        })?;

        let target = self.session_file_path(&state.session_id);
        let seq = TMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let tmp_name = format!(
            ".{}.tmp.{pid}.{seq}",
            sanitize_session_id(&state.session_id)
        );
        let tmp_path = self.root_dir.join(tmp_name);

        let body = serde_json::to_string_pretty(state)?;
        fs::write(&tmp_path, body).map_err(|source| ReloadError::Write {
            path: tmp_path.display().to_string(),
            source,
        })?;
        fs::rename(&tmp_path, &target).map_err(|source| {
            let _ = fs::remove_file(&tmp_path);
            ReloadError::Write {
                path: target.display().to_string(),
                source,
            }
        })
    }

    pub fn pin_skill(
        &self,
        session_id: &str,
        skill: SkillRef,
    ) -> Result<SessionState, ReloadError> {
        if skill.name.trim().is_empty() || skill.path.trim().is_empty() {
            return Err(ReloadError::InvalidSkill(
                "skill name and path must be non-empty".to_owned(),
            ));
        }
        let mut state = self.load_session(session_id)?;
        state.pin(skill);
        self.save_session(&state)?;
        Ok(state)
    }

    pub fn unpin_skill(&self, session_id: &str, name: &str) -> Result<bool, ReloadError> {
        let mut state = self.load_session(session_id)?;
        let removed = state.unpin(name);
        if removed {
            self.save_session(&state)?;
        }
        Ok(removed)
    }

    pub fn list_skills(&self, session_id: &str) -> Result<Vec<SkillRef>, ReloadError> {
        Ok(self.load_session(session_id)?.pinned_skills)
    }

    pub fn set_state_context(
        &self,
        session_id: &str,
        context: Option<Value>,
    ) -> Result<SessionState, ReloadError> {
        let mut state = self.load_session(session_id)?;
        state.set_state_context(context);
        self.save_session(&state)?;
        Ok(state)
    }

    pub fn get_state_context(&self, session_id: &str) -> Result<Option<Value>, ReloadError> {
        Ok(self.load_session(session_id)?.state_context)
    }

    /// Upserts live-state entries keyed by `state_key` atomically into the session state file.
    pub fn upsert_live_state(
        &self,
        session_id: &str,
        entries: &[LiveStateEntry],
    ) -> Result<(), ReloadError> {
        if entries.is_empty() {
            return Ok(());
        }
        let mut state = self.load_session(session_id)?;
        for entry in entries {
            state
                .live_state
                .insert(entry.state_key.clone(), entry.clone());
        }
        state.updated_at = current_utc_rfc3339();
        self.save_session(&state)
    }

    /// Computes the sanitized watermark file path for `session_id`.
    pub fn watermark_file_path(&self, session_id: &str) -> PathBuf {
        let safe = sanitize_session_id(session_id);
        self.root_dir
            .join("watermarks")
            .join(format!("{safe}.json"))
    }

    /// Loads a persisted transcript byte watermark for `session_id`, if present.
    pub fn load_watermark(
        &self,
        session_id: &str,
    ) -> Result<Option<TranscriptWatermark>, ReloadError> {
        let path = self.watermark_file_path(session_id);
        if !path.exists() {
            return Ok(None);
        }
        let raw = fs::read_to_string(&path).map_err(|source| ReloadError::Read {
            path: path.display().to_string(),
            source,
        })?;
        let parsed: TranscriptWatermark = serde_json::from_str(&raw)?;
        Ok(Some(parsed))
    }

    /// Atomically persists a transcript byte watermark for `session_id`.
    pub fn save_watermark(&self, watermark: &TranscriptWatermark) -> Result<(), ReloadError> {
        let dir = self.root_dir.join("watermarks");
        fs::create_dir_all(&dir).map_err(|source| ReloadError::Write {
            path: dir.display().to_string(),
            source,
        })?;

        let target = self.watermark_file_path(&watermark.session_id);
        let seq = TMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let tmp_name = format!(
            ".{}.tmp.{pid}.{seq}",
            sanitize_session_id(&watermark.session_id)
        );
        let tmp_path = dir.join(tmp_name);

        let body = serde_json::to_string_pretty(watermark)?;
        fs::write(&tmp_path, body).map_err(|source| ReloadError::Write {
            path: tmp_path.display().to_string(),
            source,
        })?;
        fs::rename(&tmp_path, &target).map_err(|source| {
            let _ = fs::remove_file(&tmp_path);
            ReloadError::Write {
                path: target.display().to_string(),
                source,
            }
        })
    }
}

/// Sanitizes a session or thread identifier into a safe filename stem without path separators.
pub fn sanitize_session_id(session_id: &str) -> String {
    let sanitized: String = session_id
        .trim()
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' || ch == '.' {
                ch
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = sanitized.trim_matches('.');
    if trimmed.is_empty() {
        "default".to_owned()
    } else if trimmed.len() > 128 {
        trimmed[..128].to_owned()
    } else {
        trimmed.to_owned()
    }
}

/// Escapes XML attribute characters (`&`, `"`, `<`, `>`).
pub fn escape_xml_attr(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '"' => out.push_str("&quot;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            other => out.push(other),
        }
    }
    out
}

/// Safely reads a `SKILL.md` file with a hard byte bound and valid UTF-8 output.
pub fn read_skill_file_bounded(path: &Path, max_bytes: usize) -> Option<String> {
    let file = File::open(path).ok()?;
    let limit = max_bytes.max(1) as u64;
    let mut buf = Vec::new();
    let bytes_read = file.take(limit + 1).read_to_end(&mut buf).ok()?;
    let truncated = bytes_read > max_bytes;
    if truncated {
        buf.truncate(max_bytes);
    }

    let mut text = String::from_utf8_lossy(&buf).into_owned();
    if truncated {
        text.push_str("\n...[truncated]");
    }
    Some(text)
}

/// Formats a `BTreeMap` of persisted `LiveStateEntry` snapshots as a concise `## Live State` markdown section.
pub fn format_live_state_section(live_state: &BTreeMap<String, LiveStateEntry>) -> Option<String> {
    if live_state.is_empty() {
        return None;
    }
    let mut lines = Vec::with_capacity(live_state.len() + 1);
    lines.push("## Live State".to_owned());
    for (key, entry) in live_state {
        let collapsed = entry
            .content
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        let preview = truncate_utf8_prefix(&collapsed, 400);
        if preview.len() < collapsed.len() {
            lines.push(format!("- **{key}** ({}): {preview}...", entry.role));
        } else {
            lines.push(format!("- **{key}** ({}): {preview}", entry.role));
        }
    }
    Some(lines.join("\n"))
}

/// Formats `<reloaded_skill name="..." path="...">...</reloaded_skill>` blocks and optional
/// `STATE_CONTEXT` into a `PostCompactOutput` payload respecting `budget_tokens`.
pub fn build_reload_output(
    skills: &[SkillRef],
    state_context: Option<&Value>,
    budget_tokens: Option<u64>,
) -> PostCompactOutput {
    build_reload_output_with_live_state(skills, state_context, None, budget_tokens)
}

/// Formats reload blocks including optional `STATE_CONTEXT`, persisted `## Live State` snapshots,
/// and active pinned context entries.
pub fn build_reload_output_with_live_state(
    skills: &[SkillRef],
    state_context: Option<&Value>,
    live_state: Option<&BTreeMap<String, LiveStateEntry>>,
    budget_tokens: Option<u64>,
) -> PostCompactOutput {
    build_reload_output_with_pinned(skills, state_context, live_state, &[], budget_tokens)
}

/// Formats reload blocks including optional `STATE_CONTEXT`, persisted `## Live State` snapshots,
/// and active `<pinned_context ...>` blocks.
pub fn build_reload_output_with_pinned(
    skills: &[SkillRef],
    state_context: Option<&Value>,
    live_state: Option<&BTreeMap<String, LiveStateEntry>>,
    pinned_entries: &[ResolvedPinnedEntry],
    budget_tokens: Option<u64>,
) -> PostCompactOutput {
    let mut remaining = budget_tokens;
    let mut rehydrate_blocks = Vec::new();
    let mut reload_skills = Vec::new();

    // Include active pinned context blocks first (highest priority survival across compaction).
    for resolved in pinned_entries {
        if !resolved.entry.enabled {
            continue;
        }
        let formatted = PinnedContextStore::render_block(resolved);
        let cost = estimate_tokens_str(&formatted);
        let fits = match remaining {
            Some(budget) if cost <= budget => {
                remaining = Some(budget - cost);
                true
            }
            Some(_) => false,
            None => true,
        };
        if fits {
            rehydrate_blocks.push(RehydrateBlock {
                id: format!(
                    "pinned-context:{}:{}",
                    resolved.entry.scope.as_str(),
                    resolved.entry.key
                ),
                role: "system".to_owned(),
                text: formatted,
            });
        }
    }

    // Include STATE_CONTEXT first when present and within budget.
    if let Some(ctx) = state_context
        && !ctx.is_null()
    {
        let body = serde_json::to_string_pretty(ctx).unwrap_or_else(|_| ctx.to_string());
        let formatted = format!("<state_context>\n{body}\n</state_context>");
        let cost = estimate_tokens_str(&formatted);
        let fits = match remaining {
            Some(budget) if cost <= budget => {
                remaining = Some(budget - cost);
                true
            }
            Some(_) => false,
            None => true,
        };
        if fits {
            rehydrate_blocks.push(RehydrateBlock {
                id: "state-context".to_owned(),
                role: "user".to_owned(),
                text: formatted,
            });
        }
    }

    // Include concise `## Live State` section when persisted live-state entries exist.
    if let Some(entries) = live_state
        && let Some(section) = format_live_state_section(entries)
    {
        let cost = estimate_tokens_str(&section);
        let fits = match remaining {
            Some(budget) if cost <= budget => {
                remaining = Some(budget - cost);
                true
            }
            Some(_) => false,
            None => true,
        };
        if fits {
            rehydrate_blocks.push(RehydrateBlock {
                id: "live-state".to_owned(),
                role: "user".to_owned(),
                text: section,
            });
        }
    }

    for skill in skills {
        let open_tag = format!(
            "<reloaded_skill name=\"{}\" path=\"{}\">",
            escape_xml_attr(&skill.name),
            escape_xml_attr(&skill.path)
        );
        let close_tag = "</reloaded_skill>";
        let raw_body = read_skill_file_bounded(Path::new(&skill.path), MAX_SKILL_FILE_BYTES)
            .unwrap_or_else(|| {
                format!(
                    "Reload active skill '{}' from '{}' before continuing.",
                    skill.name, skill.path
                )
            });

        let full_block = format!("{open_tag}\n{raw_body}\n{close_tag}");
        let full_cost = estimate_tokens_str(&full_block);

        let block_text = match remaining {
            None => Some(full_block),
            Some(budget) if full_cost <= budget => {
                remaining = Some(budget - full_cost);
                Some(full_block)
            }
            Some(budget) => {
                // Attempt to fit a truncated body within the remaining token budget.
                let overhead = format!("{open_tag}\n\n...[truncated]\n{close_tag}");
                let overhead_tokens = estimate_tokens_str(&overhead);
                if budget <= overhead_tokens + 4 {
                    None
                } else {
                    let allowed_body_bytes = ((budget - overhead_tokens) as usize) * 4;
                    let clipped = truncate_utf8_prefix(&raw_body, allowed_body_bytes);
                    let candidate = format!("{open_tag}\n{clipped}\n...[truncated]\n{close_tag}");
                    let cost = estimate_tokens_str(&candidate);
                    if cost <= budget {
                        remaining = Some(budget - cost);
                        Some(candidate)
                    } else {
                        None
                    }
                }
            }
        };

        if let Some(text) = block_text {
            reload_skills.push(skill.clone());
            rehydrate_blocks.push(RehydrateBlock {
                id: format!("reload-skill:{}", skill.name),
                role: "user".to_owned(),
                text,
            });
        } else {
            break;
        }
    }

    PostCompactOutput {
        rehydrate_blocks,
        reload_skills,
    }
}

/// Renders a `PostCompactOutput` as concatenated raw text blocks.
pub fn render_reload_text(output: &PostCompactOutput) -> String {
    output
        .rehydrate_blocks
        .iter()
        .map(|b| b.text.as_str())
        .collect::<Vec<_>>()
        .join("\n\n")
}

/// Returns the empty fail-open output string for a given `ReloadOutputFormat`.
pub fn empty_reload_output(format: ReloadOutputFormat) -> String {
    match format {
        ReloadOutputFormat::Text => String::new(),
        ReloadOutputFormat::Json
        | ReloadOutputFormat::Claude
        | ReloadOutputFormat::Gemini
        | ReloadOutputFormat::Agy => "{}".to_owned(),
    }
}

/// Renders a `PostCompactOutput` in the requested provider-native or generic format.
pub fn render_reload_output(
    output: &PostCompactOutput,
    format: ReloadOutputFormat,
) -> Result<String, String> {
    match format {
        ReloadOutputFormat::Json => serde_json::to_string_pretty(output).map_err(|e| e.to_string()),
        ReloadOutputFormat::Text => Ok(render_reload_text(output)),
        ReloadOutputFormat::Claude => {
            let text = render_reload_text(output);
            if text.trim().is_empty() {
                return Ok("{}".to_owned());
            }
            let envelope = serde_json::json!({
                "hookSpecificOutput": {
                    "hookEventName": "SessionStart",
                    "additionalContext": text,
                }
            });
            serde_json::to_string(&envelope).map_err(|e| e.to_string())
        }
        ReloadOutputFormat::Gemini => {
            let text = render_reload_text(output);
            if text.trim().is_empty() {
                return Ok("{}".to_owned());
            }
            let envelope = serde_json::json!({
                "systemMessage": text,
                "hookSpecificOutput": {
                    "hookEventName": "SessionStart",
                    "additionalContext": text,
                }
            });
            serde_json::to_string(&envelope).map_err(|e| e.to_string())
        }
        ReloadOutputFormat::Agy => {
            let text = render_reload_text(output);
            if text.trim().is_empty() {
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
    }
}

/// Extracts a session or conversation identifier from arbitrary provider hook JSON.
pub fn extract_session_id_from_json(value: &Value) -> Option<String> {
    let obj = value.as_object()?;
    for key in [
        "thread_id",
        "threadId",
        "session_id",
        "sessionId",
        "conversation_id",
        "conversationId",
    ] {
        if let Some(raw) = obj.get(key).and_then(Value::as_str) {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_owned());
            }
        }
    }
    None
}

/// Returns true if a hook stdin JSON payload indicates a compaction event.
pub fn is_compaction_trigger_json(value: &Value) -> bool {
    let Some(obj) = value.as_object() else {
        return false;
    };
    if let Some(event) = obj.get("event").and_then(Value::as_str) {
        let lower = event.trim().to_ascii_lowercase();
        if matches!(
            lower.as_str(),
            "post_compact" | "post-compact" | "pre_compact" | "pre-compact" | "pre_compress"
        ) {
            return true;
        }
    }
    for key in ["source", "trigger", "reason"] {
        if let Some(raw) = obj.get(key).and_then(Value::as_str) {
            let lower = raw.trim().to_ascii_lowercase();
            if matches!(
                lower.as_str(),
                "compact"
                    | "compaction"
                    | "post_compact"
                    | "post-compact"
                    | "auto_compact"
                    | "auto-compact"
                    | "manual_compact"
                    | "manual-compact"
                    | "pre_compress"
                    | "pre-compress"
                    | "compress"
                    | "compression"
            ) {
                return true;
            }
        }
    }
    false
}

/// Returns the fail-open empty output for `reload track-stdin`.
pub fn empty_track_stdin_output(format: TrackStdinFormat) -> String {
    match format {
        TrackStdinFormat::Default => String::new(),
        TrackStdinFormat::Gemini | TrackStdinFormat::Agy | TrackStdinFormat::Json => {
            "{}".to_owned()
        }
    }
}

/// Renders output for `reload track-stdin`.
pub fn render_track_stdin_output(
    format: TrackStdinFormat,
    session_id: &str,
    pinned: &[SkillRef],
) -> String {
    match format {
        TrackStdinFormat::Default => String::new(),
        TrackStdinFormat::Gemini | TrackStdinFormat::Agy => "{}".to_owned(),
        TrackStdinFormat::Json => {
            if pinned.is_empty() {
                "{}".to_owned()
            } else {
                serde_json::to_string_pretty(&serde_json::json!({
                    "session_id": session_id,
                    "pinned": pinned,
                }))
                .unwrap_or_else(|_| "{}".to_owned())
            }
        }
    }
}

/// Extracts `SKILL.md` or explicit `Skill` tool references from a provider tool-use hook payload.
pub fn extract_skills_from_tool_hook_json(value: &Value) -> Vec<SkillRef> {
    let mut found: Vec<SkillRef> = Vec::new();
    let Some(obj) = value.as_object() else {
        return found;
    };

    let tool_name = ["tool_name", "toolName", "tool", "name"]
        .into_iter()
        .find_map(|k| obj.get(k).and_then(Value::as_str))
        .unwrap_or("");

    let normalized_tool = tool_name
        .trim()
        .to_ascii_lowercase()
        .rsplit("::")
        .next()
        .unwrap_or("")
        .rsplit("__")
        .next()
        .unwrap_or("")
        .to_owned();

    // Parse tool input container (supporting nested JSON strings for Codex/OpenAI arguments).
    let mut input_containers: Vec<Value> = Vec::new();
    for key in ["tool_input", "toolInput", "input", "arguments", "args"] {
        if let Some(raw) = obj.get(key) {
            match raw {
                Value::String(s) => {
                    if let Ok(parsed) = serde_json::from_str::<Value>(s) {
                        input_containers.push(parsed);
                    } else {
                        input_containers.push(Value::String(s.clone()));
                    }
                }
                other => input_containers.push(other.clone()),
            }
        }
    }

    // 1. Explicit `Skill` tool invocation.
    if normalized_tool == "skill" {
        for container in &input_containers {
            if let Some(map) = container.as_object() {
                let explicit_name = ["skill", "name", "skill_name", "skillName"]
                    .into_iter()
                    .find_map(|k| map.get(k).and_then(Value::as_str))
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                let explicit_path = [
                    "path",
                    "file_path",
                    "filePath",
                    "Path",
                    "AbsolutePath",
                    "skill_path",
                    "skillPath",
                ]
                .into_iter()
                .find_map(|k| map.get(k).and_then(Value::as_str))
                .map(str::trim)
                .filter(|s| !s.is_empty());

                if let Some(path) = explicit_path {
                    if !has_unsafe_path(path) {
                        let name = explicit_name
                            .map(str::to_owned)
                            .unwrap_or_else(|| derive_skill_name_from_path(path));
                        push_unique_skill(&mut found, SkillRef::new(name, path));
                    }
                } else if let Some(raw_skill) = explicit_name
                    && is_skill_md_path(raw_skill)
                {
                    let name = derive_skill_name_from_path(raw_skill);
                    push_unique_skill(&mut found, SkillRef::new(name, raw_skill));
                }
            }
        }
    }

    // 2. Scan input containers (and top-level path fields) for SKILL.md paths.
    let mut paths: Vec<String> = Vec::new();
    for container in &input_containers {
        collect_skill_md_paths(container, &mut paths);
    }
    for key in [
        "path",
        "file_path",
        "filePath",
        "Path",
        "AbsolutePath",
        "target_file",
    ] {
        if let Some(val) = obj.get(key) {
            collect_skill_md_paths(val, &mut paths);
        }
    }

    for path in paths {
        let name = derive_skill_name_from_path(&path);
        push_unique_skill(&mut found, SkillRef::new(name, path));
    }

    found
}

fn push_unique_skill(out: &mut Vec<SkillRef>, skill: SkillRef) {
    if !out.iter().any(|existing| existing.path == skill.path) {
        out.push(skill);
    }
}

fn has_unsafe_path(raw: &str) -> bool {
    if raw.contains('\0') {
        return true;
    }
    if Path::new(raw)
        .components()
        .any(|c| matches!(c, Component::ParentDir))
    {
        return true;
    }
    // Also catch Windows-style `..\` traversal on Unix hosts.
    raw.replace('\\', "/").split('/').any(|seg| seg == "..")
}

fn is_skill_md_path(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.contains('\n')
        || trimmed.contains('\r')
        || has_unsafe_path(trimmed)
    {
        return false;
    }
    trimmed == "SKILL.md" || trimmed.ends_with("/SKILL.md") || trimmed.ends_with("\\SKILL.md")
}

fn derive_skill_name_from_path(path: &str) -> String {
    let trimmed = path.trim();
    let normalized = trimmed.replace('\\', "/");
    let parts: Vec<&str> = normalized.split('/').filter(|p| !p.is_empty()).collect();
    if parts.len() >= 2 && parts[parts.len() - 1] == "SKILL.md" {
        let parent = parts[parts.len() - 2].trim();
        if !parent.is_empty() && parent != "." && parent != ".." {
            return parent.to_owned();
        }
    }
    Path::new(trimmed)
        .file_stem()
        .and_then(|s| s.to_str())
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != "SKILL" && *s != "." && *s != "..")
        .unwrap_or("skill")
        .to_owned()
}

fn collect_skill_md_paths(value: &Value, out: &mut Vec<String>) {
    match value {
        Value::String(s) => {
            let trimmed = s.trim();
            if is_skill_md_path(trimmed) {
                out.push(trimmed.to_owned());
            }
        }
        Value::Array(items) => {
            for item in items {
                collect_skill_md_paths(item, out);
            }
        }
        Value::Object(map) => {
            for key in [
                "path",
                "file_path",
                "filePath",
                "filepath",
                "target_file",
                "targetFile",
                "paths",
                "files",
                "file",
                "uri",
                "pattern",
                "include",
                "skill_path",
                "skillPath",
                "Path",
                "AbsolutePath",
                "tool_input",
                "input",
                "arguments",
                "args",
            ] {
                if let Some(v) = map.get(key) {
                    collect_skill_md_paths(v, out);
                }
            }
        }
        _ => {}
    }
}

/// Truncates `text` to at most `max_bytes` bytes without splitting a UTF-8 code point.
pub(crate) fn truncate_utf8_prefix(text: &str, max_bytes: usize) -> &str {
    if text.len() <= max_bytes {
        return text;
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}
