use std::env;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

use crate::hooks::{PostCompactOutput, RehydrateBlock, SkillRef, default_config_dir};
use crate::skills::estimate_tokens_str;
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
    #[serde(default)]
    pub updated_at: String,
}

impl SessionState {
    pub fn new(session_id: impl Into<String>) -> Self {
        Self {
            session_id: session_id.into(),
            pinned_skills: Vec::new(),
            state_context: None,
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

/// Formats `<reloaded_skill name="..." path="...">...</reloaded_skill>` blocks and optional
/// `STATE_CONTEXT` into a `PostCompactOutput` payload respecting `budget_tokens`.
pub fn build_reload_output(
    skills: &[SkillRef],
    state_context: Option<&Value>,
    budget_tokens: Option<u64>,
) -> PostCompactOutput {
    let mut remaining = budget_tokens;
    let mut rehydrate_blocks = Vec::new();
    let mut reload_skills = Vec::new();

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

/// Truncates `text` to at most `max_bytes` bytes without splitting a UTF-8 code point.
fn truncate_utf8_prefix(text: &str, max_bytes: usize) -> &str {
    if text.len() <= max_bytes {
        return text;
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}
