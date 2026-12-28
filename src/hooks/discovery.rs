use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::schema::{DEFAULT_HOOK_TIMEOUT_MS, HookEvent};

/// Environment variable for JSON hook configuration (inline JSON or file path).
pub const ENV_AGENT_COMPACTION_HOOKS: &str = "AGENT_COMPACTION_HOOKS";

/// Environment variable overriding `<config_dir>` for drop-in hook discovery.
pub const ENV_AGENT_COMPACTION_CONFIG_DIR: &str = "AGENT_COMPACTION_CONFIG_DIR";

/// Origin of a discovered hook definition.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HookSource {
    EnvConfig,
    DropIn(PathBuf),
}

/// Executable hook definition ready for invocation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HookDefinition {
    pub name: String,
    pub event: HookEvent,
    pub command: PathBuf,
    #[serde(default)]
    pub args: Vec<String>,
    pub timeout_ms: u64,
    pub source: HookSource,
}

/// Configuration controlling hook discovery.
#[derive(Debug, Clone)]
pub struct HookDiscoveryConfig {
    /// Raw `$AGENT_COMPACTION_HOOKS` value (inline JSON or path to a JSON file).
    pub hooks_env: Option<String>,
    /// `<config_dir>` containing `hooks.d/pre-compact/`, `hooks.d/pre-evict/`, and `hooks.d/post-compact/`.
    pub config_dir: Option<PathBuf>,
    /// Default timeout in milliseconds when a hook does not specify `timeout_ms`.
    pub default_timeout_ms: u64,
}

impl Default for HookDiscoveryConfig {
    fn default() -> Self {
        Self {
            hooks_env: None,
            config_dir: None,
            default_timeout_ms: DEFAULT_HOOK_TIMEOUT_MS,
        }
    }
}

impl HookDiscoveryConfig {
    /// Reads discovery settings from standard environment variables.
    pub fn from_env() -> Self {
        Self {
            hooks_env: env::var(ENV_AGENT_COMPACTION_HOOKS)
                .ok()
                .filter(|v| !v.trim().is_empty()),
            config_dir: default_config_dir(),
            default_timeout_ms: DEFAULT_HOOK_TIMEOUT_MS,
        }
    }

    /// Returns a configuration that discovers no external hooks.
    pub fn disabled() -> Self {
        Self {
            hooks_env: None,
            config_dir: None,
            default_timeout_ms: DEFAULT_HOOK_TIMEOUT_MS,
        }
    }

    pub fn with_hooks_env(mut self, hooks_env: impl Into<String>) -> Self {
        self.hooks_env = Some(hooks_env.into());
        self
    }

    pub fn with_config_dir(mut self, config_dir: impl Into<PathBuf>) -> Self {
        self.config_dir = Some(config_dir.into());
        self
    }

    pub fn with_default_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.default_timeout_ms = timeout_ms;
        self
    }
}

/// Result of hook discovery across `$AGENT_COMPACTION_HOOKS` and drop-in directories.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DiscoveredHooks {
    pub pre_compact: Vec<HookDefinition>,
    #[serde(default)]
    pub pre_evict: Vec<HookDefinition>,
    pub post_compact: Vec<HookDefinition>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

impl DiscoveredHooks {
    pub fn for_event(&self, event: HookEvent) -> &[HookDefinition] {
        match event {
            HookEvent::PreCompact => &self.pre_compact,
            HookEvent::PreEvict => &self.pre_evict,
            HookEvent::PostCompact => &self.post_compact,
        }
    }

    fn sort_all(&mut self) {
        self.pre_compact
            .sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.command.cmp(&b.command)));
        self.pre_evict
            .sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.command.cmp(&b.command)));
        self.post_compact
            .sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.command.cmp(&b.command)));
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum EnvHooksConfigFile {
    Wrapped { hooks: Vec<EnvHookEntry> },
    List(Vec<EnvHookEntry>),
}

#[derive(Debug, Deserialize)]
struct EnvHookEntry {
    name: String,
    event: HookEvent,
    command: PathBuf,
    #[serde(default)]
    args: Vec<String>,
    #[serde(default)]
    timeout_ms: Option<u64>,
}

/// Resolves default `<config_dir>` from environment variables.
pub fn default_config_dir() -> Option<PathBuf> {
    if let Ok(explicit) = env::var(ENV_AGENT_COMPACTION_CONFIG_DIR) {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed));
        }
    }
    if let Ok(xdg) = env::var("XDG_CONFIG_HOME") {
        let trimmed = xdg.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed).join("agent-compaction"));
        }
    }
    if let Ok(home) = env::var("HOME") {
        let trimmed = home.trim();
        if !trimmed.is_empty() {
            return Some(
                PathBuf::from(trimmed)
                    .join(".config")
                    .join("agent-compaction"),
            );
        }
    }
    None
}

/// Discovers hooks from `$AGENT_COMPACTION_HOOKS` and `<config_dir>/hooks.d/`.
///
/// Discovery fails open: malformed config or unreadable directories emit warnings
/// without aborting compaction.
pub fn discover_hooks(config: &HookDiscoveryConfig) -> DiscoveredHooks {
    let mut discovered = DiscoveredHooks::default();

    if let Some(raw) = &config.hooks_env {
        load_env_hooks(raw, config.default_timeout_ms, &mut discovered);
    }

    if let Some(config_dir) = &config.config_dir {
        let hooks_d = config_dir.join("hooks.d");
        load_drop_in_dir(
            &hooks_d.join(HookEvent::PreCompact.dir_name()),
            HookEvent::PreCompact,
            config.default_timeout_ms,
            &mut discovered,
        );
        load_drop_in_dir(
            &hooks_d.join(HookEvent::PreEvict.dir_name()),
            HookEvent::PreEvict,
            config.default_timeout_ms,
            &mut discovered,
        );
        load_drop_in_dir(
            &hooks_d.join(HookEvent::PostCompact.dir_name()),
            HookEvent::PostCompact,
            config.default_timeout_ms,
            &mut discovered,
        );
    }

    discovered.sort_all();
    discovered
}

fn load_env_hooks(raw: &str, default_timeout_ms: u64, out: &mut DiscoveredHooks) {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return;
    }

    let json_text = if trimmed.starts_with('{') || trimmed.starts_with('[') {
        trimmed.to_owned()
    } else {
        match fs::read_to_string(trimmed) {
            Ok(content) => content,
            Err(err) => {
                out.warnings.push(format!(
                    "failed to read {ENV_AGENT_COMPACTION_HOOKS} file '{trimmed}': {err}"
                ));
                return;
            }
        }
    };

    let parsed: EnvHooksConfigFile = match serde_json::from_str(&json_text) {
        Ok(cfg) => cfg,
        Err(err) => {
            out.warnings.push(format!(
                "failed to parse {ENV_AGENT_COMPACTION_HOOKS} JSON: {err}"
            ));
            return;
        }
    };

    let entries = match parsed {
        EnvHooksConfigFile::Wrapped { hooks } => hooks,
        EnvHooksConfigFile::List(hooks) => hooks,
    };

    for entry in entries {
        if entry.name.trim().is_empty() {
            out.warnings
                .push("skipping hook entry with empty name".to_owned());
            continue;
        }
        let def = HookDefinition {
            name: entry.name,
            event: entry.event,
            command: entry.command,
            args: entry.args,
            timeout_ms: entry.timeout_ms.unwrap_or(default_timeout_ms).max(1),
            source: HookSource::EnvConfig,
        };
        match def.event {
            HookEvent::PreCompact => out.pre_compact.push(def),
            HookEvent::PreEvict => out.pre_evict.push(def),
            HookEvent::PostCompact => out.post_compact.push(def),
        }
    }
}

fn load_drop_in_dir(
    dir: &Path,
    event: HookEvent,
    default_timeout_ms: u64,
    out: &mut DiscoveredHooks,
) {
    if !dir.exists() {
        return;
    }

    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(err) => {
            out.warnings.push(format!(
                "failed to read drop-in directory '{}': {err}",
                dir.display()
            ));
            return;
        }
    };

    for entry_res in entries {
        let entry = match entry_res {
            Ok(entry) => entry,
            Err(err) => {
                out.warnings.push(format!(
                    "failed to inspect entry in '{}': {err}",
                    dir.display()
                ));
                continue;
            }
        };

        let path = entry.path();
        if !is_executable_file(&path) {
            continue;
        }

        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };

        let def = HookDefinition {
            name: name.to_owned(),
            event,
            command: path.clone(),
            args: Vec::new(),
            timeout_ms: default_timeout_ms.max(1),
            source: HookSource::DropIn(path),
        };

        match event {
            HookEvent::PreCompact => out.pre_compact.push(def),
            HookEvent::PreEvict => out.pre_evict.push(def),
            HookEvent::PostCompact => out.post_compact.push(def),
        }
    }
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(metadata) = fs::metadata(path) else {
        return false;
    };
    if !metadata.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        metadata.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}
