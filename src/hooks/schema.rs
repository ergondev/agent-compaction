use std::fmt;
use std::str::FromStr;

use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Locked v1 hook contract schema version.
pub const HOOK_SCHEMA_VERSION_V1: u32 = 1;

/// Default bounded per-hook execution timeout in milliseconds.
pub const DEFAULT_HOOK_TIMEOUT_MS: u64 = 2_000;

/// Lifecycle hook event name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum HookEvent {
    #[serde(alias = "pre-compact")]
    #[value(name = "pre-compact", alias = "pre_compact")]
    PreCompact,
    #[serde(alias = "post-compact")]
    #[value(name = "post-compact", alias = "post_compact")]
    PostCompact,
}

impl HookEvent {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::PreCompact => "pre_compact",
            Self::PostCompact => "post_compact",
        }
    }

    pub fn dir_name(self) -> &'static str {
        match self {
            Self::PreCompact => "pre-compact",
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

/// `PostCompact` stdin payload (`schema_version: 1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PostCompactInput {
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
