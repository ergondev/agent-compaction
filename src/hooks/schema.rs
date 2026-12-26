use std::fmt;
use std::str::FromStr;

use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Locked v1 hook contract schema version.
pub const HOOK_SCHEMA_VERSION_V1: u32 = 1;

/// Default bounded per-hook execution timeout in milliseconds.
pub const DEFAULT_HOOK_TIMEOUT_MS: u64 = 2_000;

/// Maximum byte length stored in `EvictedItem::content` previews sent to hooks.
pub const MAX_EVICTED_ITEM_CONTENT_BYTES: usize = 2_048;

fn default_true() -> bool {
    true
}

/// Lifecycle hook event name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum HookEvent {
    #[serde(alias = "pre-compact")]
    #[value(name = "pre-compact", alias = "pre_compact")]
    PreCompact,
    #[serde(rename = "pre-evict", alias = "pre_evict")]
    #[value(name = "pre-evict", alias = "pre_evict")]
    PreEvict,
    #[serde(alias = "post-compact")]
    #[value(name = "post-compact", alias = "post_compact")]
    PostCompact,
}

impl HookEvent {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::PreCompact => "pre_compact",
            Self::PreEvict => "pre-evict",
            Self::PostCompact => "post_compact",
        }
    }

    pub fn dir_name(self) -> &'static str {
        match self {
            Self::PreCompact => "pre-compact",
            Self::PreEvict => "pre-evict",
            Self::PostCompact => "post-compact",
        }
    }
}

impl fmt::Display for HookEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Supported coding-agent provider identifiers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum ProviderKind {
    Claude,
    Gemini,
    Codex,
    Opencode,
    Grok,
    Kimi,
    Pi,
    Zcode,
    #[default]
    Generic,
}

impl ProviderKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Claude => "claude",
            Self::Gemini => "gemini",
            Self::Codex => "codex",
            Self::Opencode => "opencode",
            Self::Grok => "grok",
            Self::Kimi => "kimi",
            Self::Pi => "pi",
            Self::Zcode => "zcode",
            Self::Generic => "generic",
        }
    }
}

impl fmt::Display for ProviderKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ProviderKind {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "claude" => Ok(Self::Claude),
            "gemini" => Ok(Self::Gemini),
            "codex" => Ok(Self::Codex),
            "opencode" => Ok(Self::Opencode),
            "grok" => Ok(Self::Grok),
            "kimi" => Ok(Self::Kimi),
            "pi" => Ok(Self::Pi),
            "zcode" => Ok(Self::Zcode),
            "generic" => Ok(Self::Generic),
            other => Err(format!("unknown provider: {other}")),
        }
    }
}

/// Reason a compaction attempt was triggered.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum CompactionTrigger {
    Periodic,
    #[default]
    Auto,
    Manual,
    Overflow,
}

impl CompactionTrigger {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Periodic => "periodic",
            Self::Auto => "auto",
            Self::Manual => "manual",
            Self::Overflow => "overflow",
        }
    }
}

impl fmt::Display for CompactionTrigger {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for CompactionTrigger {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "periodic" => Ok(Self::Periodic),
            "auto" => Ok(Self::Auto),
            "manual" => Ok(Self::Manual),
            "overflow" => Ok(Self::Overflow),
            other => Err(format!("unknown trigger: {other}")),
        }
    }
}

/// Decision returned by a `PreCompact` hook.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HookDecision {
    #[default]
    Allow,
    Defer,
}

/// Final outcome of a compaction attempt reported to `PostCompact` hooks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum CompactionOutcome {
    Applied,
    Fallback,
    Deferred,
    Error,
}

impl CompactionOutcome {
    /// Returns true only when compaction actually modified the conversation context.
    pub fn modified_context(self) -> bool {
        matches!(self, Self::Applied | Self::Fallback)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Applied => "applied",
            Self::Fallback => "fallback",
            Self::Deferred => "deferred",
            Self::Error => "error",
        }
    }
}

impl fmt::Display for CompactionOutcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for CompactionOutcome {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "applied" => Ok(Self::Applied),
            "fallback" => Ok(Self::Fallback),
            "deferred" => Ok(Self::Deferred),
            "error" => Ok(Self::Error),
            other => Err(format!("unknown outcome: {other}")),
        }
    }
}

/// Reference to an active agent skill (`SKILL.md`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SkillRef {
    pub name: String,
    pub path: String,
}

impl SkillRef {
    pub fn new(name: impl Into<String>, path: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            path: path.into(),
        }
    }
}

/// Context snippet pinned across compaction by a `PreCompact` hook.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PinnedContext {
    pub id: String,
    pub text: String,
}

/// Rehydration message block returned by a `PostCompact` hook.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RehydrateBlock {
    pub id: String,
    pub role: String,
    pub text: String,
}

/// `PreCompact` stdin payload (`schema_version: 1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PreCompactInput {
    pub schema_version: u32,
    pub event: HookEvent,
    pub compaction_id: String,
    pub session_id: String,
    pub thread_id: Option<String>,
    pub parent_thread_id: Option<String>,
    pub run_id: Option<String>,
    pub project: Option<String>,
    pub provider: ProviderKind,
    pub model: String,
    pub trigger: CompactionTrigger,
    pub tokens_before: u64,
    pub target_tokens: u64,
    pub cwd: Option<String>,
    pub transcript_path: Option<String>,
    #[serde(default)]
    pub issue_ids: Vec<String>,
    #[serde(default)]
    pub active_skills: Vec<SkillRef>,
    #[serde(default)]
    pub messages: Vec<Value>,
}

/// `PreCompact` stdout payload (all fields optional).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PreCompactOutput {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decision: Option<HookDecision>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub protect_indices: Vec<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub protect_tool_use_ids: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pinned_context: Vec<PinnedContext>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_instructions: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pinned_skills: Vec<SkillRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Map<String, Value>>,
}

/// Action taken on an evicted or modified message during compaction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvictionAction {
    Drop,
    Abridge,
    Supersede,
}

impl EvictionAction {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Drop => "drop",
            Self::Abridge => "abridge",
            Self::Supersede => "supersede",
        }
    }
}

impl fmt::Display for EvictionAction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Describes one message that is a candidate for eviction, abridging, or superseding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvictedItem {
    pub index: usize,
    pub action: EvictionAction,
    pub reason: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub score: Option<f64>,
    pub role: String,
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state_key: Option<String>,
}

/// Condensed summary note pinned across compaction by a `PreEvict` hook.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PinSummary {
    pub index: usize,
    pub summary: String,
}

/// Category classification assigned to an evicted message by a `PreEvict` hook.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvictionCategory {
    pub index: usize,
    pub category: String,
    #[serde(default)]
    pub tags: Vec<String>,
}

/// Truncates a string to at most `max_bytes` bytes on a valid UTF-8 char boundary.
pub fn truncate_utf8_bytes(input: &str, max_bytes: usize) -> String {
    if input.len() <= max_bytes {
        return input.to_owned();
    }
    let mut end = max_bytes;
    while end > 0 && !input.is_char_boundary(end) {
        end -= 1;
    }
    input[..end].to_owned()
}

/// Extracts a UTF-8 safe bounded preview string from a message JSON value.
pub fn extract_evicted_content_preview(msg: &Value, max_bytes: usize) -> String {
    if let Some(s) = msg.get("content").and_then(Value::as_str) {
        return truncate_utf8_bytes(s, max_bytes);
    }
    if let Some(s) = msg.get("text").and_then(Value::as_str) {
        return truncate_utf8_bytes(s, max_bytes);
    }
    if let Some(s) = msg.get("output").and_then(Value::as_str) {
        return truncate_utf8_bytes(s, max_bytes);
    }
    if let Some(blocks) = msg.get("content").and_then(Value::as_array) {
        let mut combined = String::new();
        for block in blocks {
            if let Some(text) = block.get("text").and_then(Value::as_str) {
                if !combined.is_empty() {
                    combined.push('\n');
                }
                combined.push_str(text);
            } else if let Some(content) = block.get("content").and_then(Value::as_str) {
                if !combined.is_empty() {
                    combined.push('\n');
                }
                combined.push_str(content);
            }
            if combined.len() >= max_bytes {
                break;
            }
        }
        if !combined.is_empty() {
            return truncate_utf8_bytes(&combined, max_bytes);
        }
    }
    if let Some(parts) = msg.get("parts").and_then(Value::as_array) {
        let mut combined = String::new();
        for part in parts {
            if let Some(text) = part.get("text").and_then(Value::as_str) {
                if !combined.is_empty() {
                    combined.push('\n');
                }
                combined.push_str(text);
            }
            if combined.len() >= max_bytes {
                break;
            }
        }
        if !combined.is_empty() {
            return truncate_utf8_bytes(&combined, max_bytes);
        }
    }
    truncate_utf8_bytes(&msg.to_string(), max_bytes)
}

/// `PreEvict` stdin payload (`schema_version: 1`, event `"pre-evict"`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PreEvictInput {
    pub schema_version: u32,
    pub event: HookEvent,
    pub compaction_id: String,
    pub session_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thread_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    #[serde(default)]
    pub evicted_items: Vec<EvictedItem>,
    pub context_tokens_before: u64,
    pub target_tokens: u64,
}

/// `PreEvict` stdout payload (all fields optional).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreEvictOutput {
    #[serde(default)]
    pub veto_indices: Vec<usize>,
    #[serde(default)]
    pub pin_summaries: Vec<PinSummary>,
    #[serde(default)]
    pub categorise: Vec<EvictionCategory>,
    #[serde(default = "default_true")]
    pub continue_compaction: bool,
}

impl Default for PreEvictOutput {
    fn default() -> Self {
        Self {
            veto_indices: Vec::new(),
            pin_summaries: Vec::new(),
            categorise: Vec::new(),
            continue_compaction: true,
        }
    }
}

/// `PostCompact` stdin payload (`schema_version: 1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PostCompactInput {
    pub schema_version: u32,
    pub event: HookEvent,
    pub compaction_id: String,
    pub session_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thread_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_thread_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    pub provider: ProviderKind,
    pub model: String,
    pub trigger: CompactionTrigger,
    pub outcome: CompactionOutcome,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    pub tokens_before: u64,
    pub tokens_after: u64,
    pub duration_ms: u64,
    pub cwd: Option<String>,
    pub transcript_path: Option<String>,
    pub compacted_summary: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rehydrate_budget_tokens: Option<u64>,
    #[serde(default)]
    pub active_skills: Vec<SkillRef>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub evicted_items: Vec<EvictedItem>,
    #[serde(default)]
    pub metadata: Map<String, Value>,
}

/// `PostCompact` stdout payload (all fields optional).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PostCompactOutput {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rehydrate_blocks: Vec<RehydrateBlock>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reload_skills: Vec<SkillRef>,
}
