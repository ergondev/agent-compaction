use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use thiserror::Error;

use crate::reload::{StateStore, escape_xml_attr, sanitize_session_id};
use crate::skills::estimate_tokens_str;
use crate::telemetry::current_utc_rfc3339;

/// Schema version for [`PinnedContextSnapshot`] payloads.
pub const PINNED_CONTEXT_SCHEMA_VERSION_V1: &str = "pinned-context/v1";

/// Schema version for [`PinnedContextEvent`] audit events.
pub const PINNED_CONTEXT_EVENT_SCHEMA_VERSION_V1: &str = "pinned-context-event/v1";

/// Maximum number of bytes read from any single file-backed pinned context source (e.g. `GLOBAL.md`).
pub const MAX_PINNED_FILE_BYTES: usize = 256 * 1024;

/// Maximum length (in ASCII characters) of a pinned context entry key.
pub const MAX_PINNED_KEY_LEN: usize = 128;

/// Dynamic UI component identifier emitted in [`PinnedContextUiPayload`].
pub const PINNED_CONTEXT_UI_COMPONENT: &str = "pinned_context_panel";

/// Dynamic UI component schema version emitted in [`PinnedContextUiPayload`].
pub const PINNED_CONTEXT_UI_VERSION: &str = "1";

/// Supported interactive UI actions emitted in [`PinnedContextUiPayload`].
pub const PINNED_CONTEXT_UI_ACTIONS: &[&str] = &["pin", "update", "unpin", "toggle", "inspect"];

/// Maximum byte length of the single-line preview string in [`PinnedContextUiItem`].
const MAX_UI_PREVIEW_BYTES: usize = 200;

static TMP_FILE_SEQ: AtomicU64 = AtomicU64::new(1);

/// Errors returned by pinned context validation, persistence, or slash-command parsing.
#[derive(Debug, Error)]
pub enum PinnedContextError {
    #[error("invalid pinned context key '{key}': {reason}")]
    InvalidKey { key: String, reason: String },
    #[error("invalid pinned context entry: {0}")]
    InvalidEntry(String),
    #[error("pinned context entry ({scope}:{key}) is locked and cannot be modified by agent")]
    Locked { scope: String, key: String },
    #[error("invalid slash command: {0}")]
    InvalidSlashCommand(String),
    #[error("failed to read pinned context store '{path}': {source}")]
    Read {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to write pinned context store '{path}': {source}")]
    Write {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to serialize or parse pinned context JSON: {0}")]
    Json(#[from] serde_json::Error),
}

/// Scope of a persistent pinned context entry.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, ValueEnum,
)]
#[serde(rename_all = "snake_case")]
pub enum PinnedContextScope {
    Global,
    Thread,
}

impl PinnedContextScope {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Global => "global",
            Self::Thread => "thread",
        }
    }
}

/// Semantic kind of a pinned context entry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum PinnedContextKind {
    #[default]
    Directive,
    Memory,
    Constraint,
    Custom,
}

impl PinnedContextKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Directive => "directive",
            Self::Memory => "memory",
            Self::Constraint => "constraint",
            Self::Custom => "custom",
        }
    }
}

/// Controls when a pinned context entry is injected into outgoing model prompts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum PinnedContextInjectMode {
    #[default]
    EveryTurn,
    OnCompaction,
}

impl PinnedContextInjectMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::EveryTurn => "every_turn",
            Self::OnCompaction => "on_compaction",
        }
    }
}

/// Actor initiating a pinned context mutation or event.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum PinnedContextActor {
    #[default]
    Agent,
    User,
    System,
}

impl PinnedContextActor {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Agent => "agent",
            Self::User => "user",
            Self::System => "system",
        }
    }

    pub fn can_modify_locked(self) -> bool {
        matches!(self, Self::User | Self::System)
    }
}

/// Event kind emitted when pinned context entries change or are injected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PinnedContextEventKind {
    Pinned,
    Updated,
    Unpinned,
    Cleared,
    Injected,
}

/// Persisted pinned context entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PinnedContextEntry {
    pub key: String,
    pub scope: PinnedContextScope,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thread_id: Option<String>,
    #[serde(default)]
    pub kind: PinnedContextKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_path: Option<String>,
    #[serde(default)]
    pub inject_mode: PinnedContextInjectMode,
    #[serde(default)]
    pub priority: i32,
    #[serde(default)]
    pub actor: PinnedContextActor,
    #[serde(default)]
    pub locked: bool,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    #[serde(default = "default_version")]
    pub version: u64,
    #[serde(default)]
    pub created_at: String,
    #[serde(default)]
    pub updated_at: String,
}

fn default_true() -> bool {
    true
}

fn default_version() -> u64 {
    1
}

/// Input parameters for creating or updating a [`PinnedContextEntry`].
#[derive(Debug, Clone)]
pub struct PinnedContextUpsert {
    pub key: String,
    pub scope: PinnedContextScope,
    pub thread_id: Option<String>,
    pub kind: PinnedContextKind,
    pub title: Option<String>,
    pub content: Option<String>,
    pub source_path: Option<String>,
    pub inject_mode: PinnedContextInjectMode,
    pub priority: i32,
    pub actor: PinnedContextActor,
    pub locked: bool,
    pub enabled: bool,
    pub tags: Vec<String>,
    pub force: bool,
}

impl Default for PinnedContextUpsert {
    fn default() -> Self {
        Self {
            key: String::new(),
            scope: PinnedContextScope::Thread,
            thread_id: None,
            kind: PinnedContextKind::Directive,
            title: None,
            content: None,
            source_path: None,
            inject_mode: PinnedContextInjectMode::EveryTurn,
            priority: 0,
            actor: PinnedContextActor::Agent,
            locked: false,
            enabled: true,
            tags: Vec::new(),
            force: false,
        }
    }
}

/// A [`PinnedContextEntry`] resolved with its effective text and bounded file-load metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedPinnedEntry {
    pub entry: PinnedContextEntry,
    pub resolved_text: String,
    pub estimated_tokens: u64,
    pub source_missing: bool,
    pub truncated: bool,
}

/// Compact item descriptor emitted in [`PinnedContextUiPayload`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PinnedContextUiItem {
    pub key: String,
    pub scope: PinnedContextScope,
    pub kind: PinnedContextKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    pub preview: String,
    pub inject_mode: PinnedContextInjectMode,
    pub priority: i32,
    pub actor: PinnedContextActor,
    pub locked: bool,
    pub enabled: bool,
    pub estimated_tokens: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_path: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    pub version: u64,
    pub updated_at: String,
}

/// Structured dynamic UI descriptor for host interfaces rendering pinned context state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PinnedContextUiPayload {
    pub component: String,
    pub version: String,
    pub summary: String,
    pub actions: Vec<String>,
    pub items: Vec<PinnedContextUiItem>,
}

/// Structured snapshot contract (`pinned-context/v1`) for UI, CLI, and MCP consumers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PinnedContextSnapshot {
    pub schema_version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thread_id: Option<String>,
    pub generated_at: String,
    pub total_entries: usize,
    pub enabled_entries: usize,
    pub total_estimated_tokens: u64,
    /// All matching entries sorted deterministically by `priority DESC, scope ASC, key ASC`.
    /// Both `global` and `thread` entries are retained with explicit `scope` for inspection;
    /// prompt injection uses [`PinnedContextStore::effective_entries`] where a `thread` entry
    /// overrides a `global` entry with the same `key`.
    pub entries: Vec<ResolvedPinnedEntry>,
    pub ui_component: PinnedContextUiPayload,
}

/// Audit/notification event (`pinned-context-event/v1`) produced on mutations or injections.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PinnedContextEvent {
    pub schema_version: String,
    pub event: PinnedContextEventKind,
    pub actor: PinnedContextActor,
    pub scope: PinnedContextScope,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thread_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<u64>,
    pub timestamp: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapshot: Option<PinnedContextSnapshot>,
}

/// On-disk JSON envelope stored in `global.pinned.json` and `<thread_id>.pinned.json`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct PinnedContextFile {
    #[serde(default = "default_schema_version")]
    schema_version: String,
    #[serde(default)]
    entries: BTreeMap<String, PinnedContextEntry>,
    #[serde(default)]
    updated_at: String,
}

fn default_schema_version() -> String {
    PINNED_CONTEXT_SCHEMA_VERSION_V1.to_owned()
}

/// Validates and trims a pinned context key (`[a-zA-Z0-9._:/-]`, non-empty, max 128 chars).
pub fn validate_pinned_key(raw: &str) -> Result<String, PinnedContextError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(PinnedContextError::InvalidKey {
            key: raw.to_owned(),
            reason: "key must not be empty".to_owned(),
        });
    }
    if trimmed.len() > MAX_PINNED_KEY_LEN {
        return Err(PinnedContextError::InvalidKey {
            key: trimmed.to_owned(),
            reason: format!("key length exceeds {MAX_PINNED_KEY_LEN} characters"),
        });
    }
    if let Some(bad) = trimmed
        .chars()
        .find(|c| !(c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | ':' | '/' | '-')))
    {
        return Err(PinnedContextError::InvalidKey {
            key: trimmed.to_owned(),
            reason: format!("unsupported character '{bad}'; allowed: [a-zA-Z0-9._:/-]"),
        });
    }
    Ok(trimmed.to_owned())
}

/// Reads a pinned context source file with a hard byte bound and valid UTF-8 boundary truncation.
pub fn read_pinned_file_bounded(path: &Path, max_bytes: usize) -> Option<(String, bool)> {
    let file = File::open(path).ok()?;
    let limit = max_bytes.max(1) as u64;
    let mut buf = Vec::new();
    let bytes_read = file.take(limit + 1).read_to_end(&mut buf).ok()?;
    let truncated = bytes_read > max_bytes;
    if truncated {
        buf.truncate(max_bytes);
        while !buf.is_empty() && std::str::from_utf8(&buf).is_err() {
            buf.pop();
        }
    }
    let mut text = String::from_utf8_lossy(&buf).into_owned();
    if truncated {
        text.push_str("\n...[truncated]");
    }
    Some((text, truncated))
}

fn resolve_confined_source_file(path_str: &str, allowed_roots: &[PathBuf]) -> Option<PathBuf> {
    if allowed_roots.is_empty() {
        return None;
    }
    let trimmed = path_str.trim();
    if trimmed.is_empty() || trimmed.contains('\0') {
        return None;
    }
    if Path::new(trimmed)
        .components()
        .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return None;
    }
    let canon = fs::canonicalize(trimmed).ok()?;
    if !canon.is_file() {
        return None;
    }
    if allowed_roots.iter().any(|root| canon.starts_with(root)) {
        Some(canon)
    } else {
        None
    }
}

fn canonicalize_allowed_roots(allowed_roots: &[PathBuf]) -> Vec<PathBuf> {
    allowed_roots
        .iter()
        .filter_map(|p| fs::canonicalize(p).ok())
        .filter(|p| p.is_dir())
        .collect()
}

/// Resolves a [`PinnedContextEntry`] into a [`ResolvedPinnedEntry`] by loading `source_path`
/// (when present) and combining it cleanly with inline `content`.
pub fn resolve_entry(entry: &PinnedContextEntry) -> ResolvedPinnedEntry {
    resolve_entry_inner(entry, None)
}

/// Resolves a [`PinnedContextEntry`] while confining any `source_path` read strictly to
/// canonicalized directories inside `allowed_roots`. Entries pointing outside `allowed_roots`
/// (or when `allowed_roots` is empty) are never read from disk and report `source_missing: true`.
pub fn resolve_entry_confined(
    entry: &PinnedContextEntry,
    allowed_roots: &[PathBuf],
) -> ResolvedPinnedEntry {
    let canon_roots = canonicalize_allowed_roots(allowed_roots);
    resolve_entry_inner(entry, Some(&canon_roots))
}

fn resolve_entry_inner(
    entry: &PinnedContextEntry,
    canonical_allowed_roots: Option<&[PathBuf]>,
) -> ResolvedPinnedEntry {
    let inline = entry
        .content
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let mut source_missing = false;
    let mut source_refused = false;
    let mut truncated = false;
    let file_text = match entry
        .source_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(path_str) => {
            let readable_path = match canonical_allowed_roots {
                Some(roots) => match resolve_confined_source_file(path_str, roots) {
                    Some(canon) => Some(canon),
                    None => {
                        source_missing = true;
                        source_refused = true;
                        None
                    }
                },
                None => Some(PathBuf::from(path_str)),
            };
            match readable_path {
                Some(path) => match read_pinned_file_bounded(&path, MAX_PINNED_FILE_BYTES) {
                    Some((text, was_truncated)) => {
                        truncated = was_truncated;
                        Some(text)
                    }
                    None => {
                        source_missing = true;
                        None
                    }
                },
                None => None,
            }
        }
        None => None,
    };

    let resolved_text = match (inline, file_text.as_deref()) {
        (Some(c), Some(f)) => {
            if f.trim().is_empty() {
                c.to_owned()
            } else {
                format!("{c}\n\n{f}")
            }
        }
        (Some(c), None) => c.to_owned(),
        (None, Some(f)) => f.to_owned(),
        (None, None) => {
            if source_refused {
                "Pinned context source file refused: path is outside configured --context-dir roots"
                    .to_owned()
            } else if source_missing {
                let p = entry.source_path.as_deref().unwrap_or("<unknown>");
                format!("Pinned context source file missing: {p}")
            } else {
                String::new()
            }
        }
    };

    let estimated_tokens = estimate_tokens_str(&resolved_text);

    ResolvedPinnedEntry {
        entry: entry.clone(),
        resolved_text,
        estimated_tokens,
        source_missing,
        truncated,
    }
}

/// Directory-backed persistent store for global and per-thread pinned context entries.
#[derive(Debug, Clone)]
pub struct PinnedContextStore {
    root_dir: PathBuf,
}

impl PinnedContextStore {
    pub fn new(root_dir: impl Into<PathBuf>) -> Self {
        Self {
            root_dir: root_dir.into(),
        }
    }

    pub fn from_state_store(store: &StateStore) -> Self {
        Self::new(store.root_dir().to_path_buf())
    }

    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    /// Path for the global pinned context store (`<root>/global.pinned.json`).
    pub fn global_file_path(&self) -> PathBuf {
        self.root_dir.join("global.pinned.json")
    }

    /// Path for a thread's pinned context store (`<root>/<sanitized_thread_id>.pinned.json`).
    pub fn thread_file_path(&self, thread_id: &str) -> PathBuf {
        let safe = sanitize_session_id(thread_id);
        self.root_dir.join(format!("{safe}.pinned.json"))
    }

    fn file_path_for(
        &self,
        scope: PinnedContextScope,
        thread_id: Option<&str>,
    ) -> Result<PathBuf, PinnedContextError> {
        match scope {
            PinnedContextScope::Global => Ok(self.global_file_path()),
            PinnedContextScope::Thread => {
                let tid = thread_id
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        PinnedContextError::InvalidEntry(
                            "thread scope requires a non-empty thread_id".to_owned(),
                        )
                    })?;
                Ok(self.thread_file_path(tid))
            }
        }
    }

    fn load_file(&self, path: &Path) -> Result<PinnedContextFile, PinnedContextError> {
        if !path.exists() {
            return Ok(PinnedContextFile {
                schema_version: PINNED_CONTEXT_SCHEMA_VERSION_V1.to_owned(),
                entries: BTreeMap::new(),
                updated_at: current_utc_rfc3339(),
            });
        }
        let raw = fs::read_to_string(path).map_err(|source| PinnedContextError::Read {
            path: path.display().to_string(),
            source,
        })?;
        let mut parsed: PinnedContextFile = serde_json::from_str(&raw)?;
        if parsed.schema_version.is_empty() {
            parsed.schema_version = PINNED_CONTEXT_SCHEMA_VERSION_V1.to_owned();
        }
        Ok(parsed)
    }

    fn save_file(&self, path: &Path, data: &PinnedContextFile) -> Result<(), PinnedContextError> {
        fs::create_dir_all(&self.root_dir).map_err(|source| PinnedContextError::Write {
            path: self.root_dir.display().to_string(),
            source,
        })?;

        let stem = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("pinned");
        let seq = TMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let tmp_path = self.root_dir.join(format!(".{stem}.tmp.{pid}.{seq}"));

        let body = serde_json::to_string_pretty(data)?;
        fs::write(&tmp_path, body).map_err(|source| PinnedContextError::Write {
            path: tmp_path.display().to_string(),
            source,
        })?;
        fs::rename(&tmp_path, path).map_err(|source| {
            let _ = fs::remove_file(&tmp_path);
            PinnedContextError::Write {
                path: path.display().to_string(),
                source,
            }
        })
    }

    /// Creates or updates a pinned context entry atomically, enforcing lock rules for `Agent` actors.
    pub fn upsert(
        &self,
        input: PinnedContextUpsert,
    ) -> Result<(PinnedContextEntry, PinnedContextEvent), PinnedContextError> {
        let key = validate_pinned_key(&input.key)?;
        let normalized_content = input
            .content
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let normalized_source = input
            .source_path
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);

        if normalized_content.is_none() && normalized_source.is_none() {
            return Err(PinnedContextError::InvalidEntry(
                "at least one of 'content' or 'source_path' must be provided".to_owned(),
            ));
        }

        let normalized_thread_id = match input.scope {
            PinnedContextScope::Global => None,
            PinnedContextScope::Thread => {
                let tid = input
                    .thread_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        PinnedContextError::InvalidEntry(
                            "thread scope requires a non-empty thread_id".to_owned(),
                        )
                    })?;
                Some(tid.to_owned())
            }
        };

        let path = self.file_path_for(input.scope, normalized_thread_id.as_deref())?;
        let mut file = self.load_file(&path)?;
        let now = current_utc_rfc3339();

        let (entry, event_kind) = if let Some(existing) = file.entries.get(&key) {
            if existing.locked && !input.actor.can_modify_locked() {
                return Err(PinnedContextError::Locked {
                    scope: input.scope.as_str().to_owned(),
                    key,
                });
            }
            let updated = PinnedContextEntry {
                key: key.clone(),
                scope: input.scope,
                thread_id: normalized_thread_id.clone(),
                kind: input.kind,
                title: input
                    .title
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned),
                content: normalized_content,
                source_path: normalized_source,
                inject_mode: input.inject_mode,
                priority: input.priority,
                actor: input.actor,
                locked: input.locked || (existing.locked && !input.force),
                enabled: input.enabled,
                tags: normalize_tags(input.tags),
                version: existing.version.saturating_add(1),
                created_at: existing.created_at.clone(),
                updated_at: now.clone(),
            };
            (updated, PinnedContextEventKind::Updated)
        } else {
            let created = PinnedContextEntry {
                key: key.clone(),
                scope: input.scope,
                thread_id: normalized_thread_id.clone(),
                kind: input.kind,
                title: input
                    .title
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned),
                content: normalized_content,
                source_path: normalized_source,
                inject_mode: input.inject_mode,
                priority: input.priority,
                actor: input.actor,
                locked: input.locked,
                enabled: input.enabled,
                tags: normalize_tags(input.tags),
                version: 1,
                created_at: now.clone(),
                updated_at: now.clone(),
            };
            (created, PinnedContextEventKind::Pinned)
        };

        file.entries.insert(key.clone(), entry.clone());
        file.updated_at = now.clone();
        self.save_file(&path, &file)?;

        let snap = self.snapshot(normalized_thread_id.as_deref(), true).ok();
        let event = PinnedContextEvent {
            schema_version: PINNED_CONTEXT_EVENT_SCHEMA_VERSION_V1.to_owned(),
            event: event_kind,
            actor: input.actor,
            scope: input.scope,
            thread_id: normalized_thread_id,
            key: Some(key),
            version: Some(entry.version),
            timestamp: now,
            snapshot: snap,
        };

        Ok((entry, event))
    }

    /// Removes a pinned context entry by `(scope, thread_id, key)`, enforcing lock rules.
    pub fn remove(
        &self,
        scope: PinnedContextScope,
        thread_id: Option<&str>,
        key: &str,
        actor: PinnedContextActor,
    ) -> Result<Option<PinnedContextEvent>, PinnedContextError> {
        let key = validate_pinned_key(key)?;
        let normalized_thread_id = match scope {
            PinnedContextScope::Global => None,
            PinnedContextScope::Thread => thread_id
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned),
        };
        let path = self.file_path_for(scope, normalized_thread_id.as_deref())?;
        if !path.exists() {
            return Ok(None);
        }
        let mut file = self.load_file(&path)?;
        let Some(existing) = file.entries.get(&key) else {
            return Ok(None);
        };
        if existing.locked && !actor.can_modify_locked() {
            return Err(PinnedContextError::Locked {
                scope: scope.as_str().to_owned(),
                key,
            });
        }
        let removed_version = existing.version;
        file.entries.remove(&key);
        let now = current_utc_rfc3339();
        file.updated_at = now.clone();
        self.save_file(&path, &file)?;

        let snap = self.snapshot(normalized_thread_id.as_deref(), true).ok();
        Ok(Some(PinnedContextEvent {
            schema_version: PINNED_CONTEXT_EVENT_SCHEMA_VERSION_V1.to_owned(),
            event: PinnedContextEventKind::Unpinned,
            actor,
            scope,
            thread_id: normalized_thread_id,
            key: Some(key),
            version: Some(removed_version),
            timestamp: now,
            snapshot: snap,
        }))
    }

    /// Clears all entries in the specified scope, refusing if any locked entry exists and
    /// `actor` is `Agent`.
    pub fn clear(
        &self,
        scope: PinnedContextScope,
        thread_id: Option<&str>,
        actor: PinnedContextActor,
    ) -> Result<PinnedContextEvent, PinnedContextError> {
        let normalized_thread_id = match scope {
            PinnedContextScope::Global => None,
            PinnedContextScope::Thread => thread_id
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned),
        };
        let path = self.file_path_for(scope, normalized_thread_id.as_deref())?;
        let mut file = self.load_file(&path)?;
        if !actor.can_modify_locked()
            && let Some(locked_entry) = file.entries.values().find(|e| e.locked)
        {
            return Err(PinnedContextError::Locked {
                scope: scope.as_str().to_owned(),
                key: locked_entry.key.clone(),
            });
        }
        file.entries.clear();
        let now = current_utc_rfc3339();
        file.updated_at = now.clone();
        self.save_file(&path, &file)?;

        let snap = self.snapshot(normalized_thread_id.as_deref(), true).ok();
        Ok(PinnedContextEvent {
            schema_version: PINNED_CONTEXT_EVENT_SCHEMA_VERSION_V1.to_owned(),
            event: PinnedContextEventKind::Cleared,
            actor,
            scope,
            thread_id: normalized_thread_id,
            key: None,
            version: None,
            timestamp: now,
            snapshot: snap,
        })
    }

    /// Toggles `enabled` on an existing entry without altering its content.
    pub fn set_enabled(
        &self,
        scope: PinnedContextScope,
        thread_id: Option<&str>,
        key: &str,
        enabled: bool,
        actor: PinnedContextActor,
    ) -> Result<Option<(PinnedContextEntry, PinnedContextEvent)>, PinnedContextError> {
        let key = validate_pinned_key(key)?;
        let normalized_thread_id = match scope {
            PinnedContextScope::Global => None,
            PinnedContextScope::Thread => thread_id
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned),
        };
        let path = self.file_path_for(scope, normalized_thread_id.as_deref())?;
        if !path.exists() {
            return Ok(None);
        }
        let mut file = self.load_file(&path)?;
        let Some(existing) = file.entries.get_mut(&key) else {
            return Ok(None);
        };
        if existing.locked && !actor.can_modify_locked() {
            return Err(PinnedContextError::Locked {
                scope: scope.as_str().to_owned(),
                key,
            });
        }
        let now = current_utc_rfc3339();
        existing.enabled = enabled;
        existing.actor = actor;
        existing.version = existing.version.saturating_add(1);
        existing.updated_at = now.clone();
        let updated = existing.clone();
        file.updated_at = now.clone();
        self.save_file(&path, &file)?;

        let snap = self.snapshot(normalized_thread_id.as_deref(), true).ok();
        let event = PinnedContextEvent {
            schema_version: PINNED_CONTEXT_EVENT_SCHEMA_VERSION_V1.to_owned(),
            event: PinnedContextEventKind::Updated,
            actor,
            scope,
            thread_id: normalized_thread_id,
            key: Some(key),
            version: Some(updated.version),
            timestamp: now,
            snapshot: snap,
        };
        Ok(Some((updated, event)))
    }

    /// Lists pinned context entries matching `thread_id`, optional `scope_filter`, and
    /// `include_disabled`, sorted deterministically by `priority DESC, scope ASC, key ASC`.
    pub fn list(
        &self,
        thread_id: Option<&str>,
        scope_filter: Option<PinnedContextScope>,
        include_disabled: bool,
    ) -> Result<Vec<PinnedContextEntry>, PinnedContextError> {
        let mut entries = Vec::new();

        if scope_filter.is_none() || scope_filter == Some(PinnedContextScope::Global) {
            let global_path = self.global_file_path();
            if global_path.exists() {
                let global_file = self.load_file(&global_path)?;
                entries.extend(global_file.entries.into_values());
            }
        }

        if (scope_filter.is_none() || scope_filter == Some(PinnedContextScope::Thread))
            && let Some(tid) = thread_id.map(str::trim).filter(|s| !s.is_empty())
        {
            let thread_path = self.thread_file_path(tid);
            if thread_path.exists() {
                let thread_file = self.load_file(&thread_path)?;
                entries.extend(thread_file.entries.into_values());
            }
        }

        if !include_disabled {
            entries.retain(|e| e.enabled);
        }

        sort_entries(&mut entries);
        Ok(entries)
    }

    /// Resolves effective enabled entries for injection: merges `Global` + `Thread` entries,
    /// with a `Thread` entry of the same `key` overriding the `Global` entry, optionally
    /// filtered by `inject_mode`.
    pub fn effective_entries(
        &self,
        thread_id: Option<&str>,
        mode_filter: Option<PinnedContextInjectMode>,
    ) -> Result<Vec<ResolvedPinnedEntry>, PinnedContextError> {
        self.effective_entries_with_roots(thread_id, mode_filter, None)
    }

    /// Like [`Self::effective_entries`], but confines any `source_path` disk reads strictly to
    /// canonicalized directories inside `allowed_roots`.
    pub fn effective_entries_confined(
        &self,
        thread_id: Option<&str>,
        mode_filter: Option<PinnedContextInjectMode>,
        allowed_roots: &[PathBuf],
    ) -> Result<Vec<ResolvedPinnedEntry>, PinnedContextError> {
        let canon = canonicalize_allowed_roots(allowed_roots);
        self.effective_entries_with_roots(thread_id, mode_filter, Some(&canon))
    }

    fn effective_entries_with_roots(
        &self,
        thread_id: Option<&str>,
        mode_filter: Option<PinnedContextInjectMode>,
        canonical_allowed_roots: Option<&[PathBuf]>,
    ) -> Result<Vec<ResolvedPinnedEntry>, PinnedContextError> {
        let all_enabled = self.list(thread_id, None, false)?;
        let mut by_key: BTreeMap<String, PinnedContextEntry> = BTreeMap::new();
        // Insert Global first so Thread entries with the same key override cleanly.
        for entry in all_enabled
            .iter()
            .filter(|e| e.scope == PinnedContextScope::Global)
        {
            by_key.insert(entry.key.clone(), entry.clone());
        }
        for entry in all_enabled
            .iter()
            .filter(|e| e.scope == PinnedContextScope::Thread)
        {
            by_key.insert(entry.key.clone(), entry.clone());
        }

        let mut entries: Vec<PinnedContextEntry> = by_key
            .into_values()
            .filter(|e| mode_filter.is_none_or(|m| e.inject_mode == m))
            .collect();
        sort_entries(&mut entries);
        Ok(entries
            .iter()
            .map(|e| resolve_entry_inner(e, canonical_allowed_roots))
            .collect())
    }

    /// Builds the structured `pinned-context/v1` snapshot including `ui_component` payload.
    pub fn snapshot(
        &self,
        thread_id: Option<&str>,
        include_disabled: bool,
    ) -> Result<PinnedContextSnapshot, PinnedContextError> {
        self.snapshot_with_roots(thread_id, include_disabled, None)
    }

    /// Like [`Self::snapshot`], but confines any `source_path` disk reads strictly to
    /// canonicalized directories inside `allowed_roots`.
    pub fn snapshot_confined(
        &self,
        thread_id: Option<&str>,
        include_disabled: bool,
        allowed_roots: &[PathBuf],
    ) -> Result<PinnedContextSnapshot, PinnedContextError> {
        let canon = canonicalize_allowed_roots(allowed_roots);
        self.snapshot_with_roots(thread_id, include_disabled, Some(&canon))
    }

    fn snapshot_with_roots(
        &self,
        thread_id: Option<&str>,
        include_disabled: bool,
        canonical_allowed_roots: Option<&[PathBuf]>,
    ) -> Result<PinnedContextSnapshot, PinnedContextError> {
        let normalized_thread_id = thread_id
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let raw_entries = self.list(normalized_thread_id.as_deref(), None, include_disabled)?;
        let resolved: Vec<ResolvedPinnedEntry> = raw_entries
            .iter()
            .map(|e| resolve_entry_inner(e, canonical_allowed_roots))
            .collect();

        let total_entries = resolved.len();
        let enabled_entries = resolved.iter().filter(|r| r.entry.enabled).count();
        let total_estimated_tokens: u64 = resolved
            .iter()
            .filter(|r| r.entry.enabled)
            .map(|r| r.estimated_tokens)
            .sum();

        let items: Vec<PinnedContextUiItem> = resolved
            .iter()
            .map(|r| PinnedContextUiItem {
                key: r.entry.key.clone(),
                scope: r.entry.scope,
                kind: r.entry.kind,
                title: r.entry.title.clone(),
                preview: single_line_preview(&r.resolved_text, MAX_UI_PREVIEW_BYTES),
                inject_mode: r.entry.inject_mode,
                priority: r.entry.priority,
                actor: r.entry.actor,
                locked: r.entry.locked,
                enabled: r.entry.enabled,
                estimated_tokens: r.estimated_tokens,
                source_path: r.entry.source_path.clone(),
                tags: r.entry.tags.clone(),
                version: r.entry.version,
                updated_at: r.entry.updated_at.clone(),
            })
            .collect();

        let summary = format!(
            "{enabled_entries} active / {total_entries} total pinned context entries (~{total_estimated_tokens} tokens)"
        );

        let ui_component = PinnedContextUiPayload {
            component: PINNED_CONTEXT_UI_COMPONENT.to_owned(),
            version: PINNED_CONTEXT_UI_VERSION.to_owned(),
            summary,
            actions: PINNED_CONTEXT_UI_ACTIONS
                .iter()
                .map(|s| (*s).to_owned())
                .collect(),
            items,
        };

        Ok(PinnedContextSnapshot {
            schema_version: PINNED_CONTEXT_SCHEMA_VERSION_V1.to_owned(),
            thread_id: normalized_thread_id,
            generated_at: current_utc_rfc3339(),
            total_entries,
            enabled_entries,
            total_estimated_tokens,
            entries: resolved,
            ui_component,
        })
    }

    /// Renders a [`ResolvedPinnedEntry`] with deterministic `<pinned_context ...>` tags so
    /// compaction and proxy passes can detect, protect, and supersede stale copies in-place.
    pub fn render_block(entry: &ResolvedPinnedEntry) -> String {
        Self::render_entry_block(&entry.entry, &entry.resolved_text)
    }

    /// Renders a [`PinnedContextEntry`] and its resolved text inside deterministic tags.
    pub fn render_entry_block(entry: &PinnedContextEntry, text: &str) -> String {
        format!(
            "<pinned_context scope=\"{}\" key=\"{}\" kind=\"{}\" version=\"{}\">\n{}\n</pinned_context>",
            escape_xml_attr(entry.scope.as_str()),
            escape_xml_attr(&entry.key),
            escape_xml_attr(entry.kind.as_str()),
            entry.version,
            text
        )
    }
}

fn sort_entries(entries: &mut [PinnedContextEntry]) {
    entries.sort_by(|a, b| {
        b.priority
            .cmp(&a.priority)
            .then_with(|| a.scope.cmp(&b.scope))
            .then_with(|| a.key.cmp(&b.key))
    });
}

fn normalize_tags(tags: Vec<String>) -> Vec<String> {
    let mut set = BTreeSet::new();
    for raw in tags {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            set.insert(trimmed.to_owned());
        }
    }
    set.into_iter().collect()
}

fn single_line_preview(text: &str, max_bytes: usize) -> String {
    let collapsed = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.len() <= max_bytes {
        return collapsed;
    }
    let ellipsis = "...";
    if max_bytes <= ellipsis.len() {
        let mut end = max_bytes;
        while end > 0 && !collapsed.is_char_boundary(end) {
            end -= 1;
        }
        return collapsed[..end].to_owned();
    }
    let mut end = max_bytes - ellipsis.len();
    while end > 0 && !collapsed.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}{ellipsis}", &collapsed[..end])
}

/// Extracts all `(scope, key)` pairs from `<pinned_context ...>` tags inside `text`.
pub fn find_all_pinned_context_tags(text: &str) -> Vec<(String, String)> {
    let mut found = Vec::new();
    let mut rest = text;
    while let Some(pos) = rest.find("<pinned_context") {
        let after = &rest[pos + "<pinned_context".len()..];
        let Some(tag_end) = after.find('>') else {
            break;
        };
        let attrs = &after[..tag_end];
        if let (Some(scope), Some(key)) =
            (parse_xml_attr(attrs, "scope"), parse_xml_attr(attrs, "key"))
        {
            found.push((scope, key));
        }
        rest = &after[tag_end + 1..];
    }
    found
}

fn parse_xml_attr(attrs: &str, name: &str) -> Option<String> {
    let mut rest = attrs;
    while let Some(pos) = rest.find(name) {
        let valid_start = pos == 0
            || rest[..pos]
                .chars()
                .next_back()
                .is_some_and(char::is_whitespace);
        let after_name = &rest[pos + name.len()..];
        if !valid_start {
            rest = after_name;
            continue;
        }
        let after_ws = after_name.trim_start();
        let Some(after_eq) = after_ws.strip_prefix('=') else {
            rest = after_name;
            continue;
        };
        let after_eq = after_eq.trim_start();
        let Some(quote) = after_eq.chars().next().filter(|&c| c == '"' || c == '\'') else {
            rest = after_eq;
            continue;
        };
        let content = &after_eq[quote.len_utf8()..];
        let end = content.find(quote)?;
        return Some(content[..end].to_owned());
    }
    None
}

fn message_text_segments(msg: &Value) -> Vec<String> {
    let mut out = Vec::new();
    match msg.get("content") {
        Some(Value::String(s)) => out.push(s.clone()),
        Some(Value::Array(blocks)) => {
            for b in blocks {
                if let Some(t) = b.get("text").and_then(Value::as_str) {
                    out.push(t.to_owned());
                }
            }
        }
        _ => {}
    }
    if let Some(parts) = msg.get("parts").and_then(Value::as_array) {
        for p in parts {
            if let Some(t) = p.get("text").and_then(Value::as_str) {
                out.push(t.to_owned());
            }
        }
    }
    out
}

fn message_has_tool_blocks(msg: &Value) -> bool {
    if msg
        .get("tool_calls")
        .and_then(Value::as_array)
        .is_some_and(|calls| !calls.is_empty())
    {
        return true;
    }
    if let Some(msg_type) = msg.get("type").and_then(Value::as_str)
        && matches!(
            msg_type,
            "function_call" | "function_call_output" | "tool_use" | "tool_result"
        )
    {
        return true;
    }
    if let Some(blocks) = msg.get("content").and_then(Value::as_array) {
        for block in blocks {
            if let Some(block_type) = block.get("type").and_then(Value::as_str)
                && matches!(
                    block_type,
                    "tool_use"
                        | "tool_result"
                        | "tool_call"
                        | "function_call"
                        | "function_response"
                )
            {
                return true;
            }
        }
    }
    if let Some(parts) = msg.get("parts").and_then(Value::as_array) {
        for part in parts {
            if part.get("functionCall").is_some()
                || part.get("function_call").is_some()
                || part.get("functionResponse").is_some()
                || part.get("function_response").is_some()
            {
                return true;
            }
        }
    }
    false
}

fn is_supersedeable_pinned_message(msg: &Value) -> bool {
    if message_has_tool_blocks(msg) {
        return false;
    }
    let has_pinned_meta = msg
        .get("metadata")
        .and_then(Value::as_object)
        .and_then(|meta| meta.get("pinned_context"))
        .and_then(Value::as_bool)
        == Some(true);
    let is_system = msg.get("role").and_then(Value::as_str) == Some("system");
    has_pinned_meta || is_system
}

/// Returns the `(scope, key)` tag(s) carried by a message, if it is a supersedeable
/// pinned-context message (`metadata.pinned_context == true`, or `role == "system"` with no
/// tool call/result blocks). Prose or tool messages quoting `<pinned_context ...>` are ignored.
pub fn extract_message_pinned_keys(msg: &Value) -> Vec<(String, String)> {
    if !is_supersedeable_pinned_message(msg) {
        return Vec::new();
    }
    let mut keys = Vec::new();
    if let Some(meta) = msg.get("metadata").and_then(Value::as_object)
        && meta.get("pinned_context").and_then(Value::as_bool) == Some(true)
        && let (Some(scope), Some(key)) = (
            meta.get("scope").and_then(Value::as_str),
            meta.get("key").and_then(Value::as_str),
        )
    {
        keys.push((scope.to_owned(), key.to_owned()));
        return keys;
    }
    for seg in message_text_segments(msg) {
        keys.extend(find_all_pinned_context_tags(&seg));
    }
    keys
}

/// Returns `true` if `msg` contains a `<pinned_context ...>` marker or pinned-context metadata.
pub fn is_pinned_context_message(msg: &Value) -> bool {
    !extract_message_pinned_keys(msg).is_empty()
}

/// Deduplicates/supersedes stale copies of `<pinned_context scope="..." key="...">` in `messages`,
/// injects or updates active `entries` in-place, and returns `(updated_messages, protected_indices)`.
pub fn inject_and_protect_pinned_context(
    messages: &[Value],
    entries: &[ResolvedPinnedEntry],
) -> (Vec<Value>, BTreeSet<usize>) {
    // Map each (scope, key) present in `entries` to its latest rendered block.
    let mut entry_by_id: BTreeMap<(String, String), &ResolvedPinnedEntry> = BTreeMap::new();
    for entry in entries {
        if entry.entry.enabled {
            entry_by_id.insert(
                (
                    entry.entry.scope.as_str().to_owned(),
                    entry.entry.key.clone(),
                ),
                entry,
            );
        }
    }

    // Track last occurrence of each (scope, key) in existing messages to supersede older duplicates.
    let msg_keys: Vec<Vec<(String, String)>> =
        messages.iter().map(extract_message_pinned_keys).collect();
    let mut last_idx_by_key: BTreeMap<(String, String), usize> = BTreeMap::new();
    for (idx, keys) in msg_keys.iter().enumerate() {
        for key in keys {
            last_idx_by_key.insert(key.clone(), idx);
        }
    }

    let mut out = Vec::with_capacity(messages.len() + entries.len());
    let mut protected = BTreeSet::new();
    let mut handled_keys: BTreeSet<(String, String)> = BTreeSet::new();

    for (idx, msg) in messages.iter().enumerate() {
        let keys = &msg_keys[idx];
        if keys.is_empty() {
            out.push(msg.clone());
            continue;
        }

        // If every pinned key on this message has a newer occurrence later in the slice, drop it.
        let is_superseded = keys
            .iter()
            .all(|k| last_idx_by_key.get(k).is_some_and(|&last| last > idx));
        if is_superseded {
            continue;
        }

        // If this message carries a single pinned key that matches an active entry, update in-place.
        if keys.len() == 1
            && let Some(resolved) = entry_by_id.get(&keys[0])
        {
            let new_idx = out.len();
            out.push(build_pinned_context_message(resolved));
            protected.insert(new_idx);
            handled_keys.insert(keys[0].clone());
            continue;
        }

        // Preserve non-superseded existing pinned-context message and mark it protected.
        let new_idx = out.len();
        out.push(msg.clone());
        protected.insert(new_idx);
        for k in keys {
            handled_keys.insert(k.clone());
        }
    }

    // Prepend any active entries not already updated in-place, preserving deterministic order.
    let mut to_prepend = Vec::new();
    for entry in entries {
        if !entry.entry.enabled {
            continue;
        }
        let id = (
            entry.entry.scope.as_str().to_owned(),
            entry.entry.key.clone(),
        );
        if !handled_keys.contains(&id) {
            to_prepend.push(build_pinned_context_message(entry));
        }
    }

    if !to_prepend.is_empty() {
        let shift = to_prepend.len();
        let mut combined = Vec::with_capacity(shift + out.len());
        combined.extend(to_prepend);
        combined.extend(out);
        let mut new_protected = BTreeSet::new();
        for i in 0..shift {
            new_protected.insert(i);
        }
        for i in protected {
            new_protected.insert(i + shift);
        }
        return (combined, new_protected);
    }

    (out, protected)
}

/// Builds the canonical wire message representing a resolved pinned context entry.
pub fn build_pinned_context_message(resolved: &ResolvedPinnedEntry) -> Value {
    let e = &resolved.entry;
    json!({
        "role": "system",
        "id": format!("pinned-context:{}:{}", e.scope.as_str(), e.key),
        "content": PinnedContextStore::render_block(resolved),
        "pinned": true,
        "metadata": {
            "pinned_context": true,
            "scope": e.scope.as_str(),
            "key": e.key,
            "kind": e.kind.as_str(),
            "version": e.version,
            "priority": e.priority,
            "inject_mode": e.inject_mode.as_str(),
        }
    })
}

/// Parsed `/context ...` slash command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SlashCommand {
    Show,
    List {
        scope: Option<PinnedContextScope>,
    },
    Pin {
        key: String,
        scope: PinnedContextScope,
        kind: PinnedContextKind,
        inject_mode: PinnedContextInjectMode,
        source_path: Option<String>,
        priority: i32,
        locked: bool,
        content: Option<String>,
    },
    Unpin {
        key: String,
        scope: PinnedContextScope,
    },
}

/// Parses chat slash commands:
/// - `/context show`
/// - `/context list [--scope global|thread|all]`
/// - `/context pin <key> [--scope global|thread] [--kind directive|memory|constraint|custom] [--mode every_turn|on_compaction] [--file <path>] [--priority <n>] [--lock] [--] <text...>`
/// - `/context unpin <key> [--scope global|thread]`
pub fn parse_slash_command(input: &str) -> Result<SlashCommand, PinnedContextError> {
    let tokens = tokenize_shell_like(input.trim())?;
    if tokens.is_empty() {
        return Err(PinnedContextError::InvalidSlashCommand(
            "empty command".to_owned(),
        ));
    }
    if tokens[0] != "/context" {
        return Err(PinnedContextError::InvalidSlashCommand(format!(
            "expected '/context', got '{}'",
            tokens[0]
        )));
    }
    if tokens.len() < 2 {
        return Ok(SlashCommand::Show);
    }

    match tokens[1].as_str() {
        "show" => Ok(SlashCommand::Show),
        "list" => {
            let mut scope = None;
            let mut i = 2;
            while i < tokens.len() {
                match tokens[i].as_str() {
                    "--scope" => {
                        i += 1;
                        let val = tokens.get(i).ok_or_else(|| {
                            PinnedContextError::InvalidSlashCommand(
                                "--scope requires a value (global, thread, or all)".to_owned(),
                            )
                        })?;
                        scope = parse_scope_filter(val)?;
                    }
                    other => {
                        return Err(PinnedContextError::InvalidSlashCommand(format!(
                            "unexpected argument '{other}' for '/context list'"
                        )));
                    }
                }
                i += 1;
            }
            Ok(SlashCommand::List { scope })
        }
        "pin" => {
            let raw_key = tokens.get(2).ok_or_else(|| {
                PinnedContextError::InvalidSlashCommand(
                    "'/context pin' requires a <key>".to_owned(),
                )
            })?;
            let key = validate_pinned_key(raw_key)?;

            let mut scope = PinnedContextScope::Thread;
            let mut kind = PinnedContextKind::Directive;
            let mut inject_mode = PinnedContextInjectMode::EveryTurn;
            let mut source_path: Option<String> = None;
            let mut priority: i32 = 0;
            let mut locked = false;
            let mut text_parts: Vec<String> = Vec::new();
            let mut rest_is_text = false;

            let mut i = 3;
            while i < tokens.len() {
                let tok = tokens[i].as_str();
                if rest_is_text {
                    text_parts.push(tokens[i].clone());
                    i += 1;
                    continue;
                }
                match tok {
                    "--" => rest_is_text = true,
                    "--scope" => {
                        i += 1;
                        let val = tokens.get(i).ok_or_else(|| {
                            PinnedContextError::InvalidSlashCommand(
                                "--scope requires global or thread".to_owned(),
                            )
                        })?;
                        scope = parse_scope_value(val)?;
                    }
                    "--kind" => {
                        i += 1;
                        let val = tokens.get(i).ok_or_else(|| {
                            PinnedContextError::InvalidSlashCommand(
                                "--kind requires directive, memory, constraint, or custom"
                                    .to_owned(),
                            )
                        })?;
                        kind = parse_kind_value(val)?;
                    }
                    "--mode" => {
                        i += 1;
                        let val = tokens.get(i).ok_or_else(|| {
                            PinnedContextError::InvalidSlashCommand(
                                "--mode requires every_turn or on_compaction".to_owned(),
                            )
                        })?;
                        inject_mode = parse_mode_value(val)?;
                    }
                    "--file" => {
                        i += 1;
                        let val = tokens.get(i).ok_or_else(|| {
                            PinnedContextError::InvalidSlashCommand(
                                "--file requires a path".to_owned(),
                            )
                        })?;
                        source_path = Some(val.clone());
                    }
                    "--priority" => {
                        i += 1;
                        let val = tokens.get(i).ok_or_else(|| {
                            PinnedContextError::InvalidSlashCommand(
                                "--priority requires an integer".to_owned(),
                            )
                        })?;
                        priority = val.parse::<i32>().map_err(|e| {
                            PinnedContextError::InvalidSlashCommand(format!(
                                "invalid --priority '{val}': {e}"
                            ))
                        })?;
                    }
                    "--lock" => locked = true,
                    other if other.starts_with("--") => {
                        return Err(PinnedContextError::InvalidSlashCommand(format!(
                            "unknown flag '{other}' for '/context pin'"
                        )));
                    }
                    _ => {
                        text_parts.push(tokens[i].clone());
                    }
                }
                i += 1;
            }

            let content = if text_parts.is_empty() {
                None
            } else {
                Some(text_parts.join(" "))
            };
            if content.is_none() && source_path.is_none() {
                return Err(PinnedContextError::InvalidSlashCommand(
                    "'/context pin' requires inline text or --file <path>".to_owned(),
                ));
            }

            Ok(SlashCommand::Pin {
                key,
                scope,
                kind,
                inject_mode,
                source_path,
                priority,
                locked,
                content,
            })
        }
        "unpin" => {
            let raw_key = tokens.get(2).ok_or_else(|| {
                PinnedContextError::InvalidSlashCommand(
                    "'/context unpin' requires a <key>".to_owned(),
                )
            })?;
            let key = validate_pinned_key(raw_key)?;
            let mut scope = PinnedContextScope::Thread;
            let mut i = 3;
            while i < tokens.len() {
                match tokens[i].as_str() {
                    "--scope" => {
                        i += 1;
                        let val = tokens.get(i).ok_or_else(|| {
                            PinnedContextError::InvalidSlashCommand(
                                "--scope requires global or thread".to_owned(),
                            )
                        })?;
                        scope = parse_scope_value(val)?;
                    }
                    other => {
                        return Err(PinnedContextError::InvalidSlashCommand(format!(
                            "unexpected argument '{other}' for '/context unpin'"
                        )));
                    }
                }
                i += 1;
            }
            Ok(SlashCommand::Unpin { key, scope })
        }
        other => Err(PinnedContextError::InvalidSlashCommand(format!(
            "unknown subcommand '{other}'; expected show, list, pin, or unpin"
        ))),
    }
}

fn parse_scope_filter(raw: &str) -> Result<Option<PinnedContextScope>, PinnedContextError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "all" => Ok(None),
        "global" => Ok(Some(PinnedContextScope::Global)),
        "thread" => Ok(Some(PinnedContextScope::Thread)),
        other => Err(PinnedContextError::InvalidSlashCommand(format!(
            "invalid scope '{other}'; expected global, thread, or all"
        ))),
    }
}

fn parse_scope_value(raw: &str) -> Result<PinnedContextScope, PinnedContextError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "global" => Ok(PinnedContextScope::Global),
        "thread" => Ok(PinnedContextScope::Thread),
        other => Err(PinnedContextError::InvalidSlashCommand(format!(
            "invalid scope '{other}'; expected global or thread"
        ))),
    }
}

fn parse_kind_value(raw: &str) -> Result<PinnedContextKind, PinnedContextError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "directive" => Ok(PinnedContextKind::Directive),
        "memory" => Ok(PinnedContextKind::Memory),
        "constraint" => Ok(PinnedContextKind::Constraint),
        "custom" => Ok(PinnedContextKind::Custom),
        other => Err(PinnedContextError::InvalidSlashCommand(format!(
            "invalid kind '{other}'; expected directive, memory, constraint, or custom"
        ))),
    }
}

fn parse_mode_value(raw: &str) -> Result<PinnedContextInjectMode, PinnedContextError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "every_turn" | "every-turn" => Ok(PinnedContextInjectMode::EveryTurn),
        "on_compaction" | "on-compaction" => Ok(PinnedContextInjectMode::OnCompaction),
        other => Err(PinnedContextError::InvalidSlashCommand(format!(
            "invalid mode '{other}'; expected every_turn or on_compaction"
        ))),
    }
}

fn tokenize_shell_like(input: &str) -> Result<Vec<String>, PinnedContextError> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut in_quote: Option<char> = None;
    let mut chars = input.chars().peekable();
    let mut has_token = false;

    while let Some(ch) = chars.next() {
        match in_quote {
            Some(q) => {
                if ch == q {
                    in_quote = None;
                } else if ch == '\\' && q == '"' {
                    if let Some(next) = chars.next() {
                        current.push(next);
                    }
                } else {
                    current.push(ch);
                }
            }
            None => {
                if ch.is_whitespace() {
                    if has_token {
                        tokens.push(std::mem::take(&mut current));
                        has_token = false;
                    }
                } else if ch == '"' || ch == '\'' {
                    in_quote = Some(ch);
                    has_token = true;
                } else if ch == '\\' {
                    if let Some(next) = chars.next() {
                        current.push(next);
                        has_token = true;
                    }
                } else {
                    current.push(ch);
                    has_token = true;
                }
            }
        }
    }

    if in_quote.is_some() {
        return Err(PinnedContextError::InvalidSlashCommand(
            "unterminated quote in slash command".to_owned(),
        ));
    }
    if has_token {
        tokens.push(current);
    }
    Ok(tokens)
}

/// Renders a [`PinnedContextSnapshot`] as human-readable text.
pub fn render_snapshot_text(snapshot: &PinnedContextSnapshot) -> String {
    if snapshot.entries.is_empty() {
        return "No pinned context entries.".to_owned();
    }
    let mut lines = Vec::with_capacity(snapshot.entries.len() + 1);
    lines.push(format!(
        "Pinned context ({} active / {} total, ~{} tokens):",
        snapshot.enabled_entries, snapshot.total_entries, snapshot.total_estimated_tokens
    ));
    for r in &snapshot.entries {
        let e = &r.entry;
        let state = if e.enabled { "active" } else { "disabled" };
        let lock = if e.locked { " locked" } else { "" };
        let preview = single_line_preview(&r.resolved_text, 120);
        lines.push(format!(
            "- [{} | {} | {} | p={} | v{} | {}{}] {}: {}",
            e.scope.as_str(),
            e.kind.as_str(),
            e.inject_mode.as_str(),
            e.priority,
            e.version,
            state,
            lock,
            e.key,
            preview
        ));
    }
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn key_validation_allows_safe_chars_and_rejects_bad_keys() {
        assert_eq!(
            validate_pinned_key(" global/rules:v1-2.0_a ").unwrap(),
            "global/rules:v1-2.0_a"
        );
        assert!(validate_pinned_key("").is_err());
        assert!(validate_pinned_key("   ").is_err());
        assert!(validate_pinned_key("bad key").is_err());
        assert!(validate_pinned_key("bad\0key").is_err());
        assert!(validate_pinned_key("bad<tag>").is_err());
        assert!(validate_pinned_key(&"k".repeat(MAX_PINNED_KEY_LEN + 1)).is_err());
        assert!(validate_pinned_key(&"k".repeat(MAX_PINNED_KEY_LEN)).is_ok());
    }

    #[test]
    fn store_crud_atomic_persistence_and_lock_enforcement() {
        let dir = tempdir().unwrap();
        let store = PinnedContextStore::new(dir.path());

        let (global, ev1) = store
            .upsert(PinnedContextUpsert {
                key: "global.rules".to_owned(),
                scope: PinnedContextScope::Global,
                kind: PinnedContextKind::Directive,
                title: Some("Global Rules".to_owned()),
                content: Some("Use UK English.".to_owned()),
                priority: 100,
                actor: PinnedContextActor::User,
                locked: true,
                tags: vec!["policy".to_owned(), "policy".to_owned(), "core".to_owned()],
                ..Default::default()
            })
            .unwrap();
        assert_eq!(global.version, 1);
        assert_eq!(global.tags, vec!["core", "policy"]);
        assert_eq!(ev1.event, PinnedContextEventKind::Pinned);
        assert_eq!(ev1.schema_version, PINNED_CONTEXT_EVENT_SCHEMA_VERSION_V1);

        // Agent cannot overwrite or delete a locked entry.
        let err = store
            .upsert(PinnedContextUpsert {
                key: "global.rules".to_owned(),
                scope: PinnedContextScope::Global,
                content: Some("Overwrite attempt".to_owned()),
                actor: PinnedContextActor::Agent,
                ..Default::default()
            })
            .unwrap_err();
        assert!(matches!(err, PinnedContextError::Locked { .. }));

        let rm_err = store
            .remove(
                PinnedContextScope::Global,
                None,
                "global.rules",
                PinnedContextActor::Agent,
            )
            .unwrap_err();
        assert!(matches!(rm_err, PinnedContextError::Locked { .. }));

        // User can update the locked entry and version increments.
        let (updated, ev2) = store
            .upsert(PinnedContextUpsert {
                key: "global.rules".to_owned(),
                scope: PinnedContextScope::Global,
                content: Some("Use UK English and active voice.".to_owned()),
                priority: 100,
                actor: PinnedContextActor::User,
                locked: true,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(updated.version, 2);
        assert_eq!(ev2.event, PinnedContextEventKind::Updated);

        // Thread entry overrides global entry of same key in effective_entries().
        store
            .upsert(PinnedContextUpsert {
                key: "global.rules".to_owned(),
                scope: PinnedContextScope::Thread,
                thread_id: Some("t-1".to_owned()),
                content: Some("Thread override rule.".to_owned()),
                priority: 50,
                actor: PinnedContextActor::Agent,
                ..Default::default()
            })
            .unwrap();

        let snap = store.snapshot(Some("t-1"), false).unwrap();
        assert_eq!(snap.schema_version, PINNED_CONTEXT_SCHEMA_VERSION_V1);
        assert_eq!(snap.total_entries, 2);
        assert_eq!(snap.ui_component.component, PINNED_CONTEXT_UI_COMPONENT);
        assert_eq!(snap.entries[0].entry.priority, 100);
        assert_eq!(snap.entries[0].entry.scope, PinnedContextScope::Global);

        let effective = store.effective_entries(Some("t-1"), None).unwrap();
        assert_eq!(effective.len(), 1);
        assert_eq!(effective[0].entry.scope, PinnedContextScope::Thread);
        assert_eq!(effective[0].resolved_text, "Thread override rule.");

        // Remove thread entry and verify no temp files remain.
        let rm_ev = store
            .remove(
                PinnedContextScope::Thread,
                Some("t-1"),
                "global.rules",
                PinnedContextActor::Agent,
            )
            .unwrap()
            .expect("should remove");
        assert_eq!(rm_ev.event, PinnedContextEventKind::Unpinned);

        let leftovers: Vec<_> = fs::read_dir(dir.path())
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp."))
            .collect();
        assert!(leftovers.is_empty());
    }

    #[test]
    fn file_backed_entry_loads_and_truncates_at_utf8_boundary() {
        let dir = tempdir().unwrap();
        let file_path = dir.path().join("GLOBAL.md");
        // Write > MAX_PINNED_FILE_BYTES with multi-byte UTF-8 chars.
        let content = "é".repeat(MAX_PINNED_FILE_BYTES / 2 + 100);
        fs::write(&file_path, content).unwrap();

        let entry = PinnedContextEntry {
            key: "global-md".to_owned(),
            scope: PinnedContextScope::Global,
            thread_id: None,
            kind: PinnedContextKind::Memory,
            title: Some("GLOBAL.md".to_owned()),
            content: Some("Header note.".to_owned()),
            source_path: Some(file_path.display().to_string()),
            inject_mode: PinnedContextInjectMode::EveryTurn,
            priority: 10,
            actor: PinnedContextActor::System,
            locked: true,
            enabled: true,
            tags: Vec::new(),
            version: 1,
            created_at: "2026-01-01T00:00:00Z".to_owned(),
            updated_at: "2026-01-01T00:00:00Z".to_owned(),
        };

        let resolved = resolve_entry(&entry);
        assert!(!resolved.source_missing);
        assert!(resolved.truncated);
        assert!(resolved.resolved_text.starts_with("Header note.\n\n"));
        assert!(resolved.resolved_text.ends_with("\n...[truncated]"));
    }

    #[test]
    fn inject_and_protect_supersedes_duplicates_in_place() {
        let entry = ResolvedPinnedEntry {
            entry: PinnedContextEntry {
                key: "delegation".to_owned(),
                scope: PinnedContextScope::Thread,
                thread_id: Some("t-1".to_owned()),
                kind: PinnedContextKind::Directive,
                title: None,
                content: Some("Always delegate workers.".to_owned()),
                source_path: None,
                inject_mode: PinnedContextInjectMode::EveryTurn,
                priority: 10,
                actor: PinnedContextActor::User,
                locked: false,
                enabled: true,
                tags: Vec::new(),
                version: 2,
                created_at: "2026-01-01T00:00:00Z".to_owned(),
                updated_at: "2026-01-01T00:00:00Z".to_owned(),
            },
            resolved_text: "Always delegate workers.".to_owned(),
            estimated_tokens: 4,
            source_missing: false,
            truncated: false,
        };

        let messages = vec![
            json!({
                "role": "system",
                "content": "<pinned_context scope=\"thread\" key=\"delegation\" kind=\"directive\" version=\"1\">\nOld rule.\n</pinned_context>"
            }),
            json!({"role": "user", "content": "turn 1"}),
            json!({
                "role": "system",
                "content": "<pinned_context scope=\"thread\" key=\"delegation\" kind=\"directive\" version=\"1\">\nOlder copy.\n</pinned_context>"
            }),
            json!({"role": "assistant", "content": "ok"}),
        ];

        let (out, protected) = inject_and_protect_pinned_context(&messages, &[entry]);
        assert_eq!(out.len(), 3);
        assert_eq!(protected, BTreeSet::from([1]));
        let text = out[1]["content"].as_str().unwrap();
        assert!(text.contains("version=\"2\""));
        assert!(text.contains("Always delegate workers."));
    }

    #[test]
    fn inject_and_protect_never_supersedes_user_assistant_or_tool_messages() {
        let entry = ResolvedPinnedEntry {
            entry: PinnedContextEntry {
                key: "role/orchestrator".to_owned(),
                scope: PinnedContextScope::Thread,
                thread_id: Some("t-safe".to_owned()),
                kind: PinnedContextKind::Directive,
                title: None,
                content: Some("Updated orchestrator directive.".to_owned()),
                source_path: None,
                inject_mode: PinnedContextInjectMode::EveryTurn,
                priority: 10,
                actor: PinnedContextActor::User,
                locked: false,
                enabled: true,
                tags: Vec::new(),
                version: 2,
                created_at: "2026-01-01T00:00:00Z".to_owned(),
                updated_at: "2026-01-01T00:00:00Z".to_owned(),
            },
            resolved_text: "Updated orchestrator directive.".to_owned(),
            estimated_tokens: 4,
            source_missing: false,
            truncated: false,
        };

        let quoted = "<pinned_context scope=\"thread\" key=\"role/orchestrator\" kind=\"directive\" version=\"1\">\nQuoted example.\n</pinned_context>";
        let messages = vec![
            json!({
                "role": "system",
                "content": "<pinned_context scope=\"thread\" key=\"role/orchestrator\" kind=\"directive\" version=\"1\">\nReal old system pin.\n</pinned_context>"
            }),
            json!({
                "role": "user",
                "content": format!("Please explain {quoted}")
            }),
            json!({
                "role": "assistant",
                "content": format!("Here is a literal quote: {quoted}")
            }),
            json!({
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": quoted
                    },
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "read_file",
                        "input": {"path": "README.md"}
                    }
                ],
                "metadata": {
                    "pinned_context": true,
                    "scope": "thread",
                    "key": "role/orchestrator"
                }
            }),
            json!({
                "role": "system",
                "content": "<pinned_context scope=\"thread\" key=\"role/orchestrator\" kind=\"directive\" version=\"1\">\nReal newer system pin.\n</pinned_context>"
            }),
        ];

        let (out, protected) = inject_and_protect_pinned_context(&messages, &[entry]);
        // First real system pin dropped (superseded by last system pin); user, assistant, and tool_use preserved untouched.
        assert_eq!(out.len(), 4);
        assert_eq!(out[0]["role"], "user");
        assert!(
            out[0]["content"]
                .as_str()
                .unwrap()
                .contains("Quoted example.")
        );
        assert_eq!(out[1]["role"], "assistant");
        assert!(
            out[1]["content"]
                .as_str()
                .unwrap()
                .contains("Here is a literal quote:")
        );
        assert_eq!(out[2]["role"], "assistant");
        assert_eq!(out[2]["content"][1]["type"], "tool_use");
        // Final real system pin updated in-place and protected.
        assert_eq!(out[3]["role"], "system");
        assert!(
            out[3]["content"]
                .as_str()
                .unwrap()
                .contains("Updated orchestrator directive.")
        );
        assert_eq!(protected, BTreeSet::from([3]));
    }

    #[test]
    fn parse_slash_commands_handles_all_forms() {
        assert_eq!(
            parse_slash_command("/context show").unwrap(),
            SlashCommand::Show
        );
        assert_eq!(
            parse_slash_command("/context list --scope global").unwrap(),
            SlashCommand::List {
                scope: Some(PinnedContextScope::Global)
            }
        );
        assert_eq!(
            parse_slash_command(
                "/context pin ui-rule --scope thread --kind constraint --mode on_compaction --priority 5 --lock -- Always use OpenUI"
            )
            .unwrap(),
            SlashCommand::Pin {
                key: "ui-rule".to_owned(),
                scope: PinnedContextScope::Thread,
                kind: PinnedContextKind::Constraint,
                inject_mode: PinnedContextInjectMode::OnCompaction,
                source_path: None,
                priority: 5,
                locked: true,
                content: Some("Always use OpenUI".to_owned()),
            }
        );
        assert_eq!(
            parse_slash_command("/context unpin ui-rule --scope global").unwrap(),
            SlashCommand::Unpin {
                key: "ui-rule".to_owned(),
                scope: PinnedContextScope::Global,
            }
        );
        assert!(parse_slash_command("/context pin only-key").is_err());
        assert!(parse_slash_command("/other cmd").is_err());
    }
}
