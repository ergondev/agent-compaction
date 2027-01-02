use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use clap::{Args, Parser, Subcommand};
use serde_json::{Map, Value};

use crate::adapters::{TranscriptAdapter, WireFormat, resolve_adapter};
use crate::config::BudgetTier;
use crate::engine::{CompactionEngine, CompactionRequest, DeterministicOverflowFallback};
use crate::facade::BuiltinProfile;
use crate::hooks::{
    CompactionOutcome, CompactionTrigger, HOOK_SCHEMA_VERSION_V1, HookDiscoveryConfig, HookEvent,
    HookRunner, PostCompactInput, PreCompactInput, PreEvictInput, ProviderKind, SkillRef,
    discover_hooks,
};
use crate::mcp::{McpServer, McpServerConfig};
use crate::pinned_context::{
    PinnedContextActor, PinnedContextInjectMode, PinnedContextKind, PinnedContextScope,
    PinnedContextStore, PinnedContextUpsert, SlashCommand, parse_slash_command,
    render_snapshot_text,
};
use crate::pre_compact::{
    DEFAULT_SALIENCE_THRESHOLD, DEFAULT_TOP_TURNS, PreCompactOptions, PreCompactOutputFormat,
    run_pre_compact,
};
use crate::profiles::CompactionProfile;
use crate::proxy::{
    DEFAULT_INLINE_WAIT_MS, DEFAULT_MAX_COMPACT_BYTES, DEFAULT_TARGET_TOKENS,
    DEFAULT_THRESHOLD_TOKENS, ENV_AGENT_COMPACTION_MODEL_CONTEXT_WINDOWS,
    ENV_AGENT_COMPACTION_PROXY_MODE, MIN_MODEL_CONTEXT_WINDOW_TOKENS, ProxyConfig, ProxyMode,
    ProxyServer, RouteRule, UpstreamUrl,
};
use crate::reload::{
    ReloadOutputFormat, StateStore, TrackStdinFormat, build_reload_output_with_pinned,
    empty_reload_output, empty_track_stdin_output, extract_session_id_from_json,
    extract_skills_from_tool_hook_json, is_compaction_trigger_json, render_reload_output,
    render_track_stdin_output,
};
use crate::scoring::{
    ENV_AGENT_COMPACTION_CA_CERT, SalienceCompactionStrategy, SalienceConfig, ScorerConfig,
};
use crate::skills::SkillPinStore;
use crate::telemetry::TelemetrySink;

/// Standalone context-compaction engine and layered hook runner for AI coding agents.
#[derive(Debug, Parser)]
#[command(name = "agent-compaction", version, about)]
pub struct Cli {
    /// Override `<config_dir>` used for `hooks.d/` drop-in discovery.
    #[arg(long, global = true)]
    pub config_dir: Option<PathBuf>,

    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Run a compaction pass with PreCompact and PostCompact hooks.
    Compact(CompactArgs),
    /// Score transcript turns and emit pre-compaction salience highlights for provider hooks.
    #[command(name = "pre-compact", visible_alias = "salience")]
    PreCompact(PreCompactArgs),
    /// Run the loopback HTTP compaction proxy.
    Proxy(ProxyArgs),
    /// Manage pinned skills, persist STATE_CONTEXT, and emit post-compact reload blocks.
    Reload(ReloadArgs),
    /// Inspect or dry-run configured PreCompact/PostCompact hooks.
    Hooks(HooksArgs),
    /// Manage persistent global and per-thread pinned context entries.
    Context(ContextArgs),
    /// Run the stdio JSON-RPC 2.0 MCP server.
    Mcp(McpArgs),
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum ContextOutputFormat {
    #[default]
    Json,
    Text,
    Ui,
}

#[derive(Debug, Args)]
pub struct ContextArgs {
    #[command(subcommand)]
    pub action: ContextAction,
}

#[derive(Debug, Subcommand)]
pub enum ContextAction {
    /// Pin or update a global or thread context entry.
    Pin(ContextPinArgs),
    /// Remove a pinned context entry.
    Unpin(ContextUnpinArgs),
    /// List pinned context entries.
    List(ContextListArgs),
    /// Show full pinned-context/v1 snapshot with UI descriptor.
    Show(ContextShowArgs),
    /// Parse and execute a `/context ...` chat slash command.
    Slash(ContextSlashArgs),
}

#[derive(Debug, Args)]
pub struct ContextPinArgs {
    #[arg(long)]
    pub key: String,
    #[arg(long, default_value = "thread")]
    pub scope: PinnedContextScope,
    #[arg(long)]
    pub thread_id: Option<String>,
    #[arg(long, default_value = "directive")]
    pub kind: PinnedContextKind,
    #[arg(long = "mode", default_value = "every-turn")]
    pub inject_mode: PinnedContextInjectMode,
    #[arg(long)]
    pub content: Option<String>,
    #[arg(long)]
    pub file: Option<PathBuf>,
    #[arg(long)]
    pub title: Option<String>,
    #[arg(long, default_value_t = 0)]
    pub priority: i32,
    #[arg(long, default_value = "user")]
    pub actor: PinnedContextActor,
    #[arg(long)]
    pub lock: bool,
    #[arg(long = "tag")]
    pub tags: Vec<String>,
    #[arg(long)]
    pub state_dir: Option<PathBuf>,
    #[arg(long, default_value = "json")]
    pub format: ContextOutputFormat,
}

#[derive(Debug, Args)]
pub struct ContextUnpinArgs {
    #[arg(long)]
    pub key: String,
    #[arg(long, default_value = "thread")]
    pub scope: PinnedContextScope,
    #[arg(long)]
    pub thread_id: Option<String>,
    #[arg(long, default_value = "user")]
    pub actor: PinnedContextActor,
    #[arg(long)]
    pub state_dir: Option<PathBuf>,
    #[arg(long, default_value = "json")]
    pub format: ContextOutputFormat,
}

#[derive(Debug, Args)]
pub struct ContextListArgs {
    #[arg(long)]
    pub thread_id: Option<String>,
    #[arg(long)]
    pub scope: Option<PinnedContextScope>,
    #[arg(long)]
    pub include_disabled: bool,
    #[arg(long)]
    pub state_dir: Option<PathBuf>,
    #[arg(long, default_value = "json")]
    pub format: ContextOutputFormat,
}

#[derive(Debug, Args)]
pub struct ContextShowArgs {
    #[arg(long)]
    pub thread_id: Option<String>,
    #[arg(long)]
    pub include_disabled: bool,
    #[arg(long)]
    pub state_dir: Option<PathBuf>,
    #[arg(long, default_value = "json")]
    pub format: ContextOutputFormat,
}

#[derive(Debug, Args)]
pub struct ContextSlashArgs {
    #[arg(long)]
    pub thread_id: Option<String>,
    #[arg(long, default_value = "user")]
    pub actor: PinnedContextActor,
    #[arg(long)]
    pub state_dir: Option<PathBuf>,
    #[arg(long, default_value = "json")]
    pub format: ContextOutputFormat,
    #[arg(trailing_var_arg = true, required = true)]
    pub command: Vec<String>,
}

#[derive(Debug, Args)]
pub struct McpArgs {
    /// Default built-in compaction profile (`inbox`, `orchestrator`, or `worker`).
    #[arg(long)]
    pub default_profile: Option<String>,

    /// Default context budget tier (`small`, `medium`, or `frontier`).
    #[arg(long, ignore_case = true)]
    pub budget_tier: Option<BudgetTier>,

    /// Config directory containing `hooks.d/` drop-ins for hook inspection/execution (repeatable).
    #[arg(long = "hooks-dir")]
    pub hooks_dirs: Vec<PathBuf>,

    /// Directory containing `SKILL.md` skills for rehydration (repeatable).
    #[arg(long = "skills-dir")]
    pub skills_dirs: Vec<PathBuf>,

    /// Directory containing allowed file-backed pinned context sources (repeatable).
    #[arg(long = "context-dir")]
    pub context_dirs: Vec<PathBuf>,

    /// Directory for persisted session and pinned context state (or `$AGENT_COMPACTION_STATE_DIR`).
    #[arg(long)]
    pub state_dir: Option<PathBuf>,
}

#[derive(Debug, Args)]
pub struct PreCompactArgs {
    /// Output format: `default`, `text`, `claude`, `codex`, `gemini`, `agy`, or `json`.
    #[arg(long, default_value = "default")]
    pub format: PreCompactOutputFormat,

    /// Optional transcript JSON/JSONL file path (reads hook JSON from stdin when omitted).
    #[arg(long)]
    pub transcript: Option<PathBuf>,

    /// Optional session or conversation identifier (inferred from stdin JSON or transcript stem if omitted).
    #[arg(long)]
    pub session_id: Option<String>,

    /// Maximum number of highest-salience turns to include.
    #[arg(long, default_value_t = DEFAULT_TOP_TURNS)]
    pub top: usize,

    /// Minimum salience score threshold `[0.0, 1.0]` required to keep a turn.
    #[arg(long, default_value_t = DEFAULT_SALIENCE_THRESHOLD)]
    pub threshold: f64,

    /// Directory for per-session pinned skills and byte watermarks (or `$AGENT_COMPACTION_STATE_DIR`).
    #[arg(long)]
    pub state_dir: Option<PathBuf>,

    /// Minimum transcript byte size before `--format agy` fires (or `$AGENT_COMPACTION_AGY_MIN_BYTES`, default `1600000`).
    #[arg(long)]
    pub min_bytes: Option<u64>,

    /// Byte growth step between subsequent `--format agy` runs (or `$AGENT_COMPACTION_AGY_STEP_BYTES`, default `600000`).
    #[arg(long)]
    pub step_bytes: Option<u64>,

    /// Optional HTTP/HTTPS salience scorer endpoint URL (or `$AGENT_COMPACTION_SCORER_URL`).
    #[arg(long)]
    pub scorer_url: Option<String>,

    /// Optional fallback HTTP/HTTPS salience scorer URL (or `$AGENT_COMPACTION_SCORER_FALLBACK_URL`).
    #[arg(long)]
    pub scorer_fallback_url: Option<String>,

    /// HTTP salience scorer timeout in milliseconds (or `$AGENT_COMPACTION_SCORER_TIMEOUT_MS`, default `4000`).
    #[arg(long)]
    pub scorer_timeout_ms: Option<u64>,

    /// Optional file containing the bearer API key for HTTP salience scorers (or `$AGENT_COMPACTION_SCORER_API_KEY_FILE` / `$AGENT_COMPACTION_SCORER_API_KEY`).
    #[arg(long)]
    pub scorer_api_key_file: Option<PathBuf>,

    /// Optional PEM root CA certificate bundle for HTTPS scorer endpoints (or `$AGENT_COMPACTION_CA_CERT`).
    #[arg(long)]
    pub ca_cert: Option<PathBuf>,

    /// Optional append-only JSONL telemetry log file (or `$AGENT_COMPACTION_LOG`).
    #[arg(long)]
    pub log_file: Option<PathBuf>,

    /// Schema identifier for JSONL telemetry events (default `agent-compaction/v1`).
    #[arg(long)]
    pub log_schema: Option<String>,

    /// Role profile name (`inbox`, `orchestrator`, `worker`) or path to a custom JSON profile (or `$AGENT_COMPACTION_PROFILE`).
    #[arg(long)]
    pub profile: Option<String>,

    /// Default context budget tier (`small`, `medium`, `frontier`, or `$AGENT_COMPACTION_BUDGET_TIER`).
    #[arg(long, ignore_case = true)]
    pub budget_tier: Option<BudgetTier>,
}

#[derive(Debug, Args)]
pub struct CompactArgs {
    /// Path to a JSON or JSONL payload. Reads stdin if omitted.
    #[arg(short, long)]
    pub input: Option<PathBuf>,

    /// Wire format of the input payload (`auto` detects format automatically).
    #[arg(long, default_value = "auto")]
    pub format: WireFormat,

    #[arg(long, default_value = "generic")]
    pub provider: ProviderKind,

    #[arg(long, default_value = "default")]
    pub model: String,

    #[arg(long, default_value = "manual")]
    pub trigger: CompactionTrigger,

    #[arg(long, default_value = "session-local")]
    pub session_id: String,

    /// Target token budget after compaction (overrides `--budget-tier` default when specified).
    #[arg(long)]
    pub target_tokens: Option<u64>,

    #[arg(long)]
    pub tokens_before: Option<u64>,

    #[arg(long)]
    pub rehydrate_budget_tokens: Option<u64>,

    /// Active skill pin in `name=path` form (repeatable).
    #[arg(long = "skill")]
    pub skills: Vec<String>,

    /// Directory for persisted pinned context and session state (or `$AGENT_COMPACTION_STATE_DIR`).
    #[arg(long)]
    pub state_dir: Option<PathBuf>,

    /// Include compaction statistics alongside the compacted payload in the JSON output.
    #[arg(long)]
    pub stats: bool,

    /// Optional append-only JSONL telemetry log file (or `$AGENT_COMPACTION_LOG`).
    #[arg(long)]
    pub log_file: Option<PathBuf>,

    /// Schema identifier for JSONL telemetry events (default `agent-compaction/v1`).
    #[arg(long)]
    pub log_schema: Option<String>,

    /// Optional HTTP/HTTPS salience scorer endpoint URL (or `$AGENT_COMPACTION_SCORER_URL`).
    #[arg(long)]
    pub scorer_url: Option<String>,

    /// Optional fallback HTTP/HTTPS salience scorer URL (or `$AGENT_COMPACTION_SCORER_FALLBACK_URL`).
    #[arg(long)]
    pub scorer_fallback_url: Option<String>,

    /// HTTP salience scorer timeout in milliseconds (or `$AGENT_COMPACTION_SCORER_TIMEOUT_MS`, default `4000`).
    #[arg(long)]
    pub scorer_timeout_ms: Option<u64>,

    /// Optional file containing the bearer API key for HTTP salience scorers (or `$AGENT_COMPACTION_SCORER_API_KEY_FILE` / `$AGENT_COMPACTION_SCORER_API_KEY`).
    #[arg(long)]
    pub scorer_api_key_file: Option<PathBuf>,

    /// Optional PEM root CA certificate bundle for HTTPS scorer endpoints (or `$AGENT_COMPACTION_CA_CERT`).
    #[arg(long)]
    pub ca_cert: Option<PathBuf>,

    /// Role profile name (`inbox`, `orchestrator`, `worker`) or path to a custom JSON profile (or `$AGENT_COMPACTION_PROFILE`).
    #[arg(long)]
    pub profile: Option<String>,

    /// Default context budget tier (`small`, `medium`, `frontier`, or `$AGENT_COMPACTION_BUDGET_TIER`).
    #[arg(long, ignore_case = true)]
    pub budget_tier: Option<BudgetTier>,
}

#[derive(Debug, Args)]
pub struct ProxyArgs {
    /// Listen address (`host:port`) for the loopback compaction proxy.
    #[arg(long, default_value = "127.0.0.1:0")]
    pub listen: String,

    /// Default upstream HTTP/HTTPS provider API base URL (optional when `--route` is provided).
    #[arg(long)]
    pub upstream: Option<String>,

    /// Prefix route mapping in `<prefix>=<upstream_url>` form (repeatable, longest-prefix match).
    #[arg(long = "route")]
    pub routes: Vec<String>,

    /// Write the bound numeric listen port atomically to this file once ready.
    #[arg(long)]
    pub port_file: Option<PathBuf>,

    /// Optional PEM root CA certificate bundle for HTTPS upstreams/scorers (or `$AGENT_COMPACTION_CA_CERT`).
    #[arg(long)]
    pub ca_cert: Option<PathBuf>,

    /// Optional HTTP/HTTPS salience scorer endpoint URL (or `$AGENT_COMPACTION_SCORER_URL`).
    #[arg(long)]
    pub scorer_url: Option<String>,

    /// Optional fallback HTTP/HTTPS salience scorer URL (or `$AGENT_COMPACTION_SCORER_FALLBACK_URL`).
    #[arg(long)]
    pub scorer_fallback_url: Option<String>,

    /// HTTP salience scorer timeout in milliseconds (or `$AGENT_COMPACTION_SCORER_TIMEOUT_MS`, default `4000`).
    #[arg(long)]
    pub scorer_timeout_ms: Option<u64>,

    /// Optional file containing the bearer API key for HTTP salience scorers (or `$AGENT_COMPACTION_SCORER_API_KEY_FILE` / `$AGENT_COMPACTION_SCORER_API_KEY`).
    #[arg(long)]
    pub scorer_api_key_file: Option<PathBuf>,

    /// Default provider identifier when not inferred from wire format.
    #[arg(long, default_value = "generic")]
    pub provider: ProviderKind,

    /// Operating mode controlling request rewriting (`proactive`, `overflow-only`, `passthrough`, or `$AGENT_COMPACTION_PROXY_MODE`).
    #[arg(long, ignore_case = true)]
    pub mode: Option<ProxyMode>,

    /// Estimated token threshold that triggers automatic compaction (overrides `--budget-tier` default when specified).
    #[arg(long)]
    pub threshold_tokens: Option<u64>,

    /// Target token budget after compaction (overrides `--budget-tier` default when specified).
    #[arg(long)]
    pub target_tokens: Option<u64>,

    /// Default context budget tier (`small`, `medium`, `frontier`, or `$AGENT_COMPACTION_BUDGET_TIER`).
    #[arg(long, ignore_case = true)]
    pub budget_tier: Option<BudgetTier>,

    /// Per-model context window override in `<model>=<tokens>` form (repeatable; overrides `$AGENT_COMPACTION_MODEL_CONTEXT_WINDOWS`). Use `--model-context-window=<model>=<tokens>` when `<model>` starts with `-`.
    #[arg(long = "model-context-window", allow_hyphen_values = true)]
    pub model_context_windows: Vec<String>,

    /// Maximum inline wait time in milliseconds before failing open.
    #[arg(long, default_value_t = DEFAULT_INLINE_WAIT_MS)]
    pub inline_wait_ms: u64,

    /// Maximum request body size in bytes eligible for compaction inspection.
    #[arg(long, default_value_t = DEFAULT_MAX_COMPACT_BYTES)]
    pub max_compact_bytes: usize,

    /// Optional rehydration token budget passed to PostCompact hooks.
    #[arg(long)]
    pub rehydrate_budget_tokens: Option<u64>,

    /// Active skill pin in `name=path` form (repeatable).
    #[arg(long = "skill")]
    pub skills: Vec<String>,

    /// Directory for per-session pinned skills and STATE_CONTEXT (or `$AGENT_COMPACTION_STATE_DIR`).
    #[arg(long)]
    pub state_dir: Option<PathBuf>,

    /// Optional append-only JSONL telemetry log file (or `$AGENT_COMPACTION_LOG`).
    #[arg(long)]
    pub log_file: Option<PathBuf>,

    /// Schema identifier for JSONL telemetry events (default `agent-compaction/v1`).
    #[arg(long)]
    pub log_schema: Option<String>,

    /// Role profile name (`inbox`, `orchestrator`, `worker`) or path to a custom JSON profile (or `$AGENT_COMPACTION_PROFILE`).
    #[arg(long)]
    pub profile: Option<String>,
}

#[derive(Debug, Args)]
pub struct ReloadArgs {
    #[command(subcommand)]
    pub action: Option<ReloadAction>,

    /// Directory for per-session pinned skills and STATE_CONTEXT (or `$AGENT_COMPACTION_STATE_DIR`).
    #[arg(long, global = true)]
    pub state_dir: Option<PathBuf>,

    /// Session or thread identifier for persisted reload state.
    #[arg(long, default_value = "default", global = true)]
    pub session_id: String,

    /// Optional standalone JSON skill-pin store file.
    #[arg(long)]
    pub store: Option<PathBuf>,

    /// Active skill in `name=path` form (repeatable).
    #[arg(long = "skill")]
    pub skills: Vec<String>,

    /// Maximum token budget for emitted reload blocks.
    #[arg(long)]
    pub budget_tokens: Option<u64>,

    /// Output format: `json`, `text`, `claude`, `gemini`, or `agy`.
    #[arg(long, default_value = "json")]
    pub format: ReloadOutputFormat,

    /// Read hook JSON payload from stdin (v1 `PostCompactInput` or provider `SessionStart` hook JSON).
    #[arg(long)]
    pub hook_stdin: bool,

    /// With `--hook-stdin`, emit empty output unless stdin indicates a compaction event.
    #[arg(long)]
    pub only_on_compact: bool,
}

#[derive(Debug, Subcommand)]
pub enum ReloadAction {
    /// Pin a skill to a session's persisted state.
    Pin {
        /// Skill name.
        name: String,
        /// Path to `SKILL.md`.
        path: String,
    },
    /// Unpin a skill from a session's persisted state.
    Unpin {
        /// Skill name to remove.
        name: String,
    },
    /// List pinned skills for a session.
    List,
    /// Persist `STATE_CONTEXT` JSON for a session.
    SetState {
        /// Inline JSON string for `STATE_CONTEXT`.
        #[arg(long)]
        json: Option<String>,
        /// Path to a JSON file for `STATE_CONTEXT`.
        #[arg(long)]
        file: Option<PathBuf>,
    },
    /// Print persisted `STATE_CONTEXT` JSON for a session.
    GetState,
    /// Inspect tool-use hook JSON on stdin and automatically pin accessed SKILL.md skills.
    TrackStdin {
        /// Output format: `default` (empty string), `gemini` (`{}`), `agy` (`{}`), or `json`.
        #[arg(long, default_value = "default")]
        format: TrackStdinFormat,
    },
}

#[derive(Debug, Args)]
pub struct HooksArgs {
    #[command(subcommand)]
    pub command: HooksSubcommand,
}

#[derive(Debug, Subcommand)]
pub enum HooksSubcommand {
    /// List discovered PreCompact and PostCompact hooks in execution order.
    List,
    /// Dry-run discovered hooks with a sample v1 payload.
    Test(HooksTestArgs),
}

#[derive(Debug, Args)]
pub struct HooksTestArgs {
    #[arg(long, default_value = "pre-compact")]
    pub event: HookEvent,

    #[arg(long, default_value = "generic")]
    pub provider: ProviderKind,

    #[arg(long, default_value = "manual")]
    pub trigger: CompactionTrigger,

    #[arg(long, default_value = "applied")]
    pub outcome: CompactionOutcome,
}

pub fn run(cli: Cli) -> Result<String, String> {
    let mut discovery_cfg = HookDiscoveryConfig::from_env();
    if let Some(dir) = cli.config_dir {
        discovery_cfg = discovery_cfg.with_config_dir(dir);
    }

    match cli.command {
        Commands::Compact(args) => run_compact(args, &discovery_cfg),
        Commands::PreCompact(args) => run_pre_compact(
            PreCompactOptions {
                format: args.format,
                transcript: args.transcript,
                session_id: args.session_id,
                top: args.top,
                threshold: args.threshold,
                state_dir: args.state_dir,
                min_bytes: args.min_bytes,
                step_bytes: args.step_bytes,
                scorer_url: args.scorer_url,
                scorer_fallback_url: args.scorer_fallback_url,
                scorer_timeout_ms: args.scorer_timeout_ms,
                scorer_api_key_file: args.scorer_api_key_file,
                ca_cert: args.ca_cert,
                log_file: args.log_file,
                log_schema: args.log_schema,
                profile: args.profile,
                budget_tier: args.budget_tier,
            },
            &discovery_cfg,
            None,
        ),
        Commands::Proxy(args) => run_proxy(args, &discovery_cfg),
        Commands::Reload(args) => run_reload(args, &discovery_cfg),
        Commands::Hooks(args) => run_hooks(args, &discovery_cfg),
        Commands::Context(args) => run_context(args, &discovery_cfg),
        Commands::Mcp(args) => run_mcp(args),
    }
}

fn run_mcp(args: McpArgs) -> Result<String, String> {
    let default_profile = match args.default_profile.as_deref() {
        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            "inbox" => Some(BuiltinProfile::Inbox),
            "orchestrator" => Some(BuiltinProfile::Orchestrator),
            "worker" => Some(BuiltinProfile::Worker),
            other => {
                return Err(format!(
                    "invalid --default-profile '{other}'; expected one of: inbox, orchestrator, worker"
                ));
            }
        },
        None => None,
    };

    let server = McpServer::new(McpServerConfig {
        default_profile,
        budget_tier: args.budget_tier,
        hooks_dirs: args.hooks_dirs,
        skills_dirs: args.skills_dirs,
        context_dirs: args.context_dirs,
        state_dir: args.state_dir,
    });
    server
        .serve_stdio()
        .map_err(|e| format!("mcp server error: {e}"))?;
    Ok(String::new())
}

fn resolve_context_store(
    explicit: Option<PathBuf>,
    discovery_cfg: &HookDiscoveryConfig,
) -> Result<PinnedContextStore, String> {
    let state_store = StateStore::resolve(explicit, discovery_cfg.config_dir.as_deref())
        .ok_or_else(|| {
            "unable to resolve state directory; pass --state-dir or set AGENT_COMPACTION_STATE_DIR"
                .to_owned()
        })?;
    Ok(PinnedContextStore::from_state_store(&state_store))
}

fn format_context_snapshot(
    snapshot: &crate::pinned_context::PinnedContextSnapshot,
    format: ContextOutputFormat,
) -> Result<String, String> {
    match format {
        ContextOutputFormat::Json => {
            serde_json::to_string_pretty(snapshot).map_err(|e| e.to_string())
        }
        ContextOutputFormat::Text => Ok(render_snapshot_text(snapshot)),
        ContextOutputFormat::Ui => {
            serde_json::to_string_pretty(&snapshot.ui_component).map_err(|e| e.to_string())
        }
    }
}

fn run_context(args: ContextArgs, discovery_cfg: &HookDiscoveryConfig) -> Result<String, String> {
    match args.action {
        ContextAction::Pin(pin) => {
            let store = resolve_context_store(pin.state_dir, discovery_cfg)?;
            let (_entry, event) = store
                .upsert(PinnedContextUpsert {
                    key: pin.key,
                    scope: pin.scope,
                    thread_id: pin.thread_id,
                    kind: pin.kind,
                    title: pin.title,
                    content: pin.content,
                    source_path: pin.file.map(|p| p.display().to_string()),
                    inject_mode: pin.inject_mode,
                    priority: pin.priority,
                    actor: pin.actor,
                    locked: pin.lock,
                    enabled: true,
                    tags: pin.tags,
                    force: false,
                })
                .map_err(|e| e.to_string())?;
            match pin.format {
                ContextOutputFormat::Json => {
                    serde_json::to_string_pretty(&event).map_err(|e| e.to_string())
                }
                ContextOutputFormat::Text | ContextOutputFormat::Ui => {
                    if let Some(snap) = &event.snapshot {
                        format_context_snapshot(snap, pin.format)
                    } else {
                        serde_json::to_string_pretty(&event).map_err(|e| e.to_string())
                    }
                }
            }
        }
        ContextAction::Unpin(unpin) => {
            let store = resolve_context_store(unpin.state_dir, discovery_cfg)?;
            let event = store
                .remove(
                    unpin.scope,
                    unpin.thread_id.as_deref(),
                    &unpin.key,
                    unpin.actor,
                )
                .map_err(|e| e.to_string())?;
            match unpin.format {
                ContextOutputFormat::Json | ContextOutputFormat::Ui => {
                    serde_json::to_string_pretty(&serde_json::json!({
                        "removed": event.is_some(),
                        "key": unpin.key,
                        "scope": unpin.scope.as_str(),
                        "event": event,
                    }))
                    .map_err(|e| e.to_string())
                }
                ContextOutputFormat::Text => {
                    if event.is_some() {
                        Ok(format!("Unpinned {}:{}", unpin.scope.as_str(), unpin.key))
                    } else {
                        Ok(format!(
                            "No pinned entry found for {}:{}",
                            unpin.scope.as_str(),
                            unpin.key
                        ))
                    }
                }
            }
        }
        ContextAction::List(list) => {
            let store = resolve_context_store(list.state_dir, discovery_cfg)?;
            let entries = store
                .list(list.thread_id.as_deref(), list.scope, list.include_disabled)
                .map_err(|e| e.to_string())?;
            match list.format {
                ContextOutputFormat::Json => {
                    serde_json::to_string_pretty(&entries).map_err(|e| e.to_string())
                }
                ContextOutputFormat::Text | ContextOutputFormat::Ui => {
                    let snap = store
                        .snapshot(list.thread_id.as_deref(), list.include_disabled)
                        .map_err(|e| e.to_string())?;
                    format_context_snapshot(&snap, list.format)
                }
            }
        }
        ContextAction::Show(show) => {
            let store = resolve_context_store(show.state_dir, discovery_cfg)?;
            let snap = store
                .snapshot(show.thread_id.as_deref(), show.include_disabled)
                .map_err(|e| e.to_string())?;
            format_context_snapshot(&snap, show.format)
        }
        ContextAction::Slash(slash) => {
            let store = resolve_context_store(slash.state_dir, discovery_cfg)?;
            let raw_cmd = slash.command.join(" ");
            match parse_slash_command(&raw_cmd).map_err(|e| e.to_string())? {
                SlashCommand::Show => {
                    let snap = store
                        .snapshot(slash.thread_id.as_deref(), false)
                        .map_err(|e| e.to_string())?;
                    format_context_snapshot(&snap, slash.format)
                }
                SlashCommand::List { scope } => {
                    let entries = store
                        .list(slash.thread_id.as_deref(), scope, false)
                        .map_err(|e| e.to_string())?;
                    match slash.format {
                        ContextOutputFormat::Json => {
                            serde_json::to_string_pretty(&entries).map_err(|e| e.to_string())
                        }
                        ContextOutputFormat::Text | ContextOutputFormat::Ui => {
                            let snap = store
                                .snapshot(slash.thread_id.as_deref(), false)
                                .map_err(|e| e.to_string())?;
                            format_context_snapshot(&snap, slash.format)
                        }
                    }
                }
                SlashCommand::Pin {
                    key,
                    scope,
                    kind,
                    inject_mode,
                    source_path,
                    priority,
                    locked,
                    content,
                } => {
                    let (_entry, event) = store
                        .upsert(PinnedContextUpsert {
                            key,
                            scope,
                            thread_id: slash.thread_id,
                            kind,
                            title: None,
                            content,
                            source_path,
                            inject_mode,
                            priority,
                            actor: slash.actor,
                            locked,
                            enabled: true,
                            tags: Vec::new(),
                            force: false,
                        })
                        .map_err(|e| e.to_string())?;
                    match slash.format {
                        ContextOutputFormat::Json => {
                            serde_json::to_string_pretty(&event).map_err(|e| e.to_string())
                        }
                        ContextOutputFormat::Text | ContextOutputFormat::Ui => {
                            if let Some(snap) = &event.snapshot {
                                format_context_snapshot(snap, slash.format)
                            } else {
                                serde_json::to_string_pretty(&event).map_err(|e| e.to_string())
                            }
                        }
                    }
                }
                SlashCommand::Unpin { key, scope } => {
                    let event = store
                        .remove(scope, slash.thread_id.as_deref(), &key, slash.actor)
                        .map_err(|e| e.to_string())?;
                    match slash.format {
                        ContextOutputFormat::Json | ContextOutputFormat::Ui => {
                            serde_json::to_string_pretty(&serde_json::json!({
                                "removed": event.is_some(),
                                "key": key,
                                "scope": scope.as_str(),
                                "event": event,
                            }))
                            .map_err(|e| e.to_string())
                        }
                        ContextOutputFormat::Text => {
                            if event.is_some() {
                                Ok(format!("Unpinned {}:{key}", scope.as_str()))
                            } else {
                                Ok(format!(
                                    "No pinned entry found for {}:{key}",
                                    scope.as_str()
                                ))
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Maximum byte size accepted by `agent-compaction compact` from `--input` or stdin (`64 MiB`),
/// matching `DEFAULT_MAX_COMPACT_BYTES` in the compaction proxy.
pub const MAX_CLI_COMPACT_INPUT_BYTES: u64 = DEFAULT_MAX_COMPACT_BYTES as u64;

/// Maximum byte size accepted by `agent-compaction reload set-state --file` (`4 MiB`).
pub const MAX_CLI_STATE_FILE_BYTES: u64 = 4 * 1024 * 1024;

/// Maximum byte size accepted from hook stdin by `reload --hook-stdin` and `reload track-stdin` (`4 MiB`).
pub const MAX_CLI_HOOK_STDIN_BYTES: u64 = 4 * 1024 * 1024;

fn read_file_utf8_bounded(path: &Path, max_bytes: u64, label: &str) -> Result<String, String> {
    let file = File::open(path)
        .map_err(|e| format!("failed to read {label} '{}': {e}", path.display()))?;
    if let Ok(meta) = file.metadata()
        && meta.is_file()
        && meta.len() > max_bytes
    {
        return Err(format!(
            "{label} '{}' is {} bytes, exceeding maximum allowed size of {} bytes",
            path.display(),
            meta.len(),
            max_bytes
        ));
    }
    let mut raw = Vec::new();
    let read_len = file
        .take(max_bytes.saturating_add(1))
        .read_to_end(&mut raw)
        .map_err(|e| format!("failed to read {label} '{}': {e}", path.display()))?;
    if (read_len as u64) > max_bytes {
        return Err(format!(
            "{label} '{}' exceeds maximum allowed size of {} bytes",
            path.display(),
            max_bytes
        ));
    }
    String::from_utf8(raw).map_err(|e| {
        format!(
            "failed to decode {label} '{}' as UTF-8: {e}",
            path.display()
        )
    })
}

fn read_stdin_utf8_bounded(max_bytes: u64) -> Result<String, String> {
    let mut raw = Vec::new();
    let read_len = io::stdin()
        .take(max_bytes.saturating_add(1))
        .read_to_end(&mut raw)
        .map_err(|e| format!("failed to read stdin: {e}"))?;
    if (read_len as u64) > max_bytes {
        return Err(format!(
            "stdin input exceeds maximum allowed size of {} bytes",
            max_bytes
        ));
    }
    String::from_utf8(raw).map_err(|e| format!("failed to decode stdin as UTF-8: {e}"))
}

fn run_compact(args: CompactArgs, discovery_cfg: &HookDiscoveryConfig) -> Result<String, String> {
    let raw_text = match &args.input {
        Some(path) => read_file_utf8_bounded(path, MAX_CLI_COMPACT_INPUT_BYTES, "input")?,
        None => read_stdin_utf8_bounded(MAX_CLI_COMPACT_INPUT_BYTES)?,
    };

    let raw_json: Value = match serde_json::from_str(&raw_text) {
        Ok(val) => val,
        Err(json_err) => {
            if matches!(args.format, WireFormat::Transcript | WireFormat::Auto) {
                match TranscriptAdapter::decode_jsonl(&raw_text) {
                    Ok(items) if !items.is_empty() => Value::Array(items),
                    _ => return Err(format!("invalid input JSON: {json_err}")),
                }
            } else {
                return Err(format!("invalid input JSON: {json_err}"));
            }
        }
    };
    drop(raw_text);

    let adapter = resolve_adapter(args.format, args.provider, &raw_json);
    let detected_format = adapter.format();
    let decoded = adapter
        .decode_payload(raw_json)
        .map_err(|e| e.to_string())?;
    let budget_tier = BudgetTier::resolve_optional(args.budget_tier)?;
    let target_tokens = resolve_compact_target_tokens(budget_tier, args.target_tokens);
    let effective_target = target_tokens.saturating_sub(decoded.overhead_tokens);

    let active_skills = parse_skill_args(&args.skills)?;
    let runner = HookRunner::from_config(discovery_cfg);
    let encode_adapter = resolve_adapter(detected_format, args.provider, &decoded.envelope);
    let scorer_cfg = ScorerConfig::resolve_with_api_key_file(
        args.scorer_url,
        args.scorer_fallback_url,
        args.scorer_timeout_ms,
        args.ca_cert,
        args.scorer_api_key_file,
    )?;
    let scorer = scorer_cfg.build_scorer(None)?;
    let profile = CompactionProfile::resolve_optional(args.profile.as_deref())?;
    let salience_cfg = profile
        .as_ref()
        .map(CompactionProfile::salience_config)
        .unwrap_or_else(SalienceConfig::default);
    let strategy = Box::new(SalienceCompactionStrategy::new(scorer, salience_cfg));
    let engine = CompactionEngine::new(
        runner,
        adapter,
        strategy,
        Some(Box::new(DeterministicOverflowFallback)),
    );
    let telemetry = TelemetrySink::from_options(args.log_file, args.log_schema);

    let session_id = args.session_id;
    let model = args.model;
    let trigger = args.trigger;
    let provider = args.provider;

    let pinned_context = StateStore::resolve(args.state_dir, discovery_cfg.config_dir.as_deref())
        .map(|store| {
            let pin_store = PinnedContextStore::from_state_store(&store);
            pin_store
                .effective_entries(Some(session_id.as_str()), None)
                .map(|resolved| resolved.into_iter().map(|r| r.entry).collect())
                .unwrap_or_default()
        })
        .unwrap_or_default();

    let result = engine.compact(CompactionRequest {
        compaction_id: None,
        session_id: session_id.clone(),
        thread_id: None,
        parent_thread_id: None,
        run_id: None,
        project: None,
        provider,
        model: model.clone(),
        trigger,
        tokens_before: args.tokens_before,
        target_tokens: effective_target,
        cwd: std::env::current_dir()
            .ok()
            .map(|p| p.display().to_string()),
        transcript_path: args.input.map(|p| p.display().to_string()),
        issue_ids: Vec::new(),
        active_skills,
        rehydrate_budget_tokens: args.rehydrate_budget_tokens,
        profile,
        pinned_context,
        messages: decoded.messages,
    });

    if let Some(sink) = telemetry {
        let _ = sink.record_result(session_id, provider, model, trigger, &result);
    }

    let compacted_payload = encode_adapter
        .encode_payload(decoded.envelope, result.messages)
        .map_err(|e| e.to_string())?;

    if args.stats {
        let output = serde_json::json!({
            "format": detected_format.as_str(),
            "outcome": result.outcome,
            "stats": {
                "compaction_id": result.compaction_id,
                "outcome": result.outcome,
                "reason": result.reason,
                "tokens_before": result.tokens_before,
                "tokens_after": result.tokens_after,
                "overhead_tokens": decoded.overhead_tokens,
                "duration_ms": result.duration_ms,
                "protected_count": result.protected_count,
                "dropped_count": result.dropped_count,
                "rehydrated_count": result.rehydrate_blocks.len(),
                "compacted_summary": result.compacted_summary,
                "rehydrate_blocks": result.rehydrate_blocks,
                "reload_skills": result.reload_skills,
            },
            "payload": compacted_payload,
        });
        serde_json::to_string_pretty(&output).map_err(|e| e.to_string())
    } else {
        serde_json::to_string_pretty(&compacted_payload).map_err(|e| e.to_string())
    }
}

fn run_proxy(args: ProxyArgs, discovery_cfg: &HookDiscoveryConfig) -> Result<String, String> {
    let upstream = args
        .upstream
        .as_deref()
        .map(UpstreamUrl::parse)
        .transpose()?;
    let mut routes = Vec::with_capacity(args.routes.len());
    for raw in &args.routes {
        routes.push(RouteRule::parse(raw)?);
    }
    if upstream.is_none() && routes.is_empty() {
        return Err(
            "proxy requires at least one upstream: pass --upstream or at least one --route"
                .to_owned(),
        );
    }

    let ca_cert = args.ca_cert.or_else(|| {
        std::env::var(ENV_AGENT_COMPACTION_CA_CERT)
            .ok()
            .map(|v| v.trim().to_owned())
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    });
    let scorer_cfg = ScorerConfig::resolve_with_api_key_file(
        args.scorer_url,
        args.scorer_fallback_url,
        args.scorer_timeout_ms,
        ca_cert.clone(),
        args.scorer_api_key_file,
    )?;

    let active_skills = parse_skill_args(&args.skills)?;
    let env_model_windows = std::env::var(ENV_AGENT_COMPACTION_MODEL_CONTEXT_WINDOWS).ok();
    let model_context_windows =
        parse_model_context_windows(env_model_windows.as_deref(), &args.model_context_windows)?;
    let telemetry = TelemetrySink::from_options(args.log_file, args.log_schema).map(Arc::new);
    let state_store = StateStore::resolve(args.state_dir, discovery_cfg.config_dir.as_deref());

    let mut cfg = match upstream {
        Some(u) => {
            let mut c = ProxyConfig::new(args.listen, u);
            c.routes = routes;
            c
        }
        None => ProxyConfig::with_routes(args.listen, routes),
    };
    cfg.port_file = args.port_file;
    cfg.ca_cert = ca_cert;
    cfg.scorer_config = if scorer_cfg.scorer_url.is_some() {
        Some(scorer_cfg)
    } else {
        None
    };
    let mode = resolve_proxy_mode(args.mode)?;
    let budget_tier = BudgetTier::resolve_optional(args.budget_tier)?;
    let (threshold_tokens, target_tokens, threshold_explicit, target_explicit) =
        resolve_proxy_budget(budget_tier, args.threshold_tokens, args.target_tokens);
    cfg.provider = args.provider;
    cfg.mode = mode;
    cfg.threshold_tokens = threshold_tokens;
    cfg.target_tokens = target_tokens;
    cfg.budget_tier = budget_tier;
    cfg.threshold_tokens_explicit = threshold_explicit;
    cfg.target_tokens_explicit = target_explicit;
    cfg.model_context_windows = model_context_windows;
    cfg.inline_wait_ms = args.inline_wait_ms;
    cfg.max_compact_bytes = args.max_compact_bytes;
    cfg.rehydrate_budget_tokens = args.rehydrate_budget_tokens;
    let profile = CompactionProfile::resolve_optional(args.profile.as_deref())?;
    cfg.active_skills = active_skills;
    cfg.hook_discovery = discovery_cfg.clone();
    cfg.telemetry = telemetry;
    cfg.state_store = state_store;
    cfg.profile = profile;

    ProxyServer::serve(cfg).map_err(|e| format!("proxy server error: {e}"))?;
    Ok(String::new())
}

fn run_reload(args: ReloadArgs, discovery_cfg: &HookDiscoveryConfig) -> Result<String, String> {
    let resolved_store =
        StateStore::resolve(args.state_dir.clone(), discovery_cfg.config_dir.as_deref());

    if let Some(action) = args.action {
        if let ReloadAction::TrackStdin { format } = action {
            return Ok(run_reload_track_stdin(
                resolved_store.as_ref(),
                &args.session_id,
                format,
            ));
        }
        let store = resolved_store.ok_or_else(|| {
            "unable to resolve state directory; pass --state-dir or set AGENT_COMPACTION_STATE_DIR"
                .to_owned()
        })?;
        return match action {
            ReloadAction::Pin { name, path } => {
                let state = store
                    .pin_skill(&args.session_id, SkillRef::new(name, path))
                    .map_err(|e| e.to_string())?;
                serde_json::to_string_pretty(&state).map_err(|e| e.to_string())
            }
            ReloadAction::Unpin { name } => {
                let removed = store
                    .unpin_skill(&args.session_id, &name)
                    .map_err(|e| e.to_string())?;
                let out = serde_json::json!({
                    "session_id": args.session_id,
                    "skill": name,
                    "removed": removed,
                });
                serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
            }
            ReloadAction::List => {
                let skills = store
                    .list_skills(&args.session_id)
                    .map_err(|e| e.to_string())?;
                let out = serde_json::json!({
                    "session_id": args.session_id,
                    "pinned_skills": skills,
                });
                serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
            }
            ReloadAction::SetState { json, file } => {
                let raw = match (json, file) {
                    (Some(inline), _) => inline,
                    (None, Some(path)) => {
                        read_file_utf8_bounded(&path, MAX_CLI_STATE_FILE_BYTES, "state file")?
                    }
                    (None, None) => {
                        return Err("set-state requires either --json or --file".to_owned());
                    }
                };
                let value: Value =
                    serde_json::from_str(&raw).map_err(|e| format!("invalid JSON: {e}"))?;
                let state = store
                    .set_state_context(&args.session_id, Some(value))
                    .map_err(|e| e.to_string())?;
                serde_json::to_string_pretty(&state).map_err(|e| e.to_string())
            }
            ReloadAction::GetState => {
                let ctx = store
                    .get_state_context(&args.session_id)
                    .map_err(|e| e.to_string())?;
                serde_json::to_string_pretty(&ctx).map_err(|e| e.to_string())
            }
            ReloadAction::TrackStdin { .. } => unreachable!(),
        };
    }

    // Default emit mode: merge optional hook stdin JSON, persisted session state,
    // legacy --store, and explicit --skill flags.
    let stdin_json: Option<Value> = if args.hook_stdin {
        let Ok(buf) = read_stdin_utf8_bounded(MAX_CLI_HOOK_STDIN_BYTES) else {
            return Ok(empty_reload_output(args.format));
        };
        let trimmed = buf.trim();
        if trimmed.is_empty() {
            None
        } else {
            serde_json::from_str::<Value>(trimmed).ok()
        }
    } else {
        None
    };

    if args.only_on_compact && args.hook_stdin {
        let is_compact = stdin_json.as_ref().is_some_and(is_compaction_trigger_json);
        if !is_compact {
            return Ok(empty_reload_output(args.format));
        }
    }

    let hook_input: Option<PostCompactInput> = stdin_json
        .as_ref()
        .and_then(|val| serde_json::from_value::<PostCompactInput>(val.clone()).ok());

    let effective_session_id = if args.session_id != "default" {
        args.session_id.clone()
    } else {
        hook_input
            .as_ref()
            .and_then(|h| h.thread_id.clone())
            .or_else(|| hook_input.as_ref().map(|h| h.session_id.clone()))
            .or_else(|| stdin_json.as_ref().and_then(extract_session_id_from_json))
            .unwrap_or_else(|| args.session_id.clone())
    };

    let effective_budget = args
        .budget_tokens
        .or_else(|| hook_input.as_ref().and_then(|h| h.rehydrate_budget_tokens));

    let mut skills_store = match &args.store {
        Some(path) => SkillPinStore::load(path).map_err(|e| e.to_string())?,
        None => SkillPinStore::new(),
    };

    let mut state_context: Option<Value> = None;
    let mut live_state: Option<BTreeMap<String, crate::state_blocks::LiveStateEntry>> = None;
    let mut pinned_entries: Vec<crate::pinned_context::ResolvedPinnedEntry> = Vec::new();
    if let Some(store) = resolved_store
        && (args.state_dir.is_some()
            || std::env::var(crate::reload::ENV_AGENT_COMPACTION_STATE_DIR).is_ok()
            || args.hook_stdin)
    {
        match store.load_session(&effective_session_id) {
            Ok(session) => {
                for skill in session.pinned_skills {
                    skills_store.pin(skill);
                }
                state_context = session.state_context;
                if !session.live_state.is_empty() {
                    live_state = Some(session.live_state);
                }
            }
            Err(err) => {
                if args.hook_stdin {
                    return Ok(empty_reload_output(args.format));
                }
                return Err(err.to_string());
            }
        }
        let pin_store = PinnedContextStore::from_state_store(&store);
        if let Ok(resolved) = pin_store.effective_entries(Some(&effective_session_id), None) {
            pinned_entries = resolved;
        }
    }

    if let Some(input) = &hook_input {
        for skill in &input.active_skills {
            skills_store.pin(skill.clone());
        }
    }

    for skill in parse_skill_args(&args.skills)? {
        skills_store.pin(skill);
    }

    let output = build_reload_output_with_pinned(
        skills_store.list(),
        state_context.as_ref(),
        live_state.as_ref(),
        &pinned_entries,
        effective_budget,
    );

    render_reload_output(&output, args.format)
}

fn run_reload_track_stdin(
    resolved_store: Option<&StateStore>,
    cli_session_id: &str,
    format: TrackStdinFormat,
) -> String {
    let Ok(buf) = read_stdin_utf8_bounded(MAX_CLI_HOOK_STDIN_BYTES) else {
        return empty_track_stdin_output(format);
    };
    let trimmed = buf.trim();
    if trimmed.is_empty() {
        return empty_track_stdin_output(format);
    }
    let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
        return empty_track_stdin_output(format);
    };

    let effective_session_id = if cli_session_id != "default" {
        cli_session_id.to_owned()
    } else {
        extract_session_id_from_json(&val).unwrap_or_else(|| cli_session_id.to_owned())
    };

    let skills = extract_skills_from_tool_hook_json(&val);
    if skills.is_empty() {
        return empty_track_stdin_output(format);
    }

    let mut pinned = Vec::new();
    if let Some(store) = resolved_store {
        for skill in skills {
            if store
                .pin_skill(&effective_session_id, skill.clone())
                .is_ok()
            {
                pinned.push(skill);
            }
        }
    }

    render_track_stdin_output(format, &effective_session_id, &pinned)
}

fn run_hooks(args: HooksArgs, discovery_cfg: &HookDiscoveryConfig) -> Result<String, String> {
    match args.command {
        HooksSubcommand::List => {
            let discovered = discover_hooks(discovery_cfg);
            serde_json::to_string_pretty(&discovered).map_err(|e| e.to_string())
        }
        HooksSubcommand::Test(test_args) => {
            let runner = HookRunner::from_config(discovery_cfg);
            match test_args.event {
                HookEvent::PreCompact => {
                    let input = PreCompactInput {
                        schema_version: HOOK_SCHEMA_VERSION_V1,
                        event: HookEvent::PreCompact,
                        compaction_id: "cmp_01dryrun0000000000".to_owned(),
                        session_id: "dry-run".to_owned(),
                        thread_id: None,
                        parent_thread_id: None,
                        run_id: None,
                        project: None,
                        provider: test_args.provider,
                        model: "dry-run-model".to_owned(),
                        trigger: test_args.trigger,
                        tokens_before: 100_000,
                        target_tokens: 60_000,
                        cwd: None,
                        transcript_path: None,
                        issue_ids: Vec::new(),
                        active_skills: Vec::new(),
                        messages: Vec::new(),
                    };
                    let report = runner.run_pre_compact(&input);
                    serde_json::to_string_pretty(&report).map_err(|e| e.to_string())
                }
                HookEvent::PreEvict => {
                    let input = PreEvictInput {
                        schema_version: HOOK_SCHEMA_VERSION_V1,
                        event: HookEvent::PreEvict,
                        compaction_id: "cmp_01dryrun0000000000".to_owned(),
                        session_id: "dry-run".to_owned(),
                        thread_id: None,
                        run_id: None,
                        project: None,
                        evicted_items: Vec::new(),
                        context_tokens_before: 100_000,
                        target_tokens: 60_000,
                    };
                    let report = runner.run_pre_evict(&input);
                    serde_json::to_string_pretty(&report).map_err(|e| e.to_string())
                }
                HookEvent::PostCompact => {
                    let input = PostCompactInput {
                        schema_version: HOOK_SCHEMA_VERSION_V1,
                        event: HookEvent::PostCompact,
                        compaction_id: "cmp_01dryrun0000000000".to_owned(),
                        session_id: "dry-run".to_owned(),
                        thread_id: None,
                        parent_thread_id: None,
                        run_id: None,
                        project: None,
                        provider: test_args.provider,
                        model: "dry-run-model".to_owned(),
                        trigger: test_args.trigger,
                        outcome: test_args.outcome,
                        reason: None,
                        tokens_before: 100_000,
                        tokens_after: 50_000,
                        duration_ms: 10,
                        cwd: None,
                        transcript_path: None,
                        compacted_summary: Some("dry-run summary".to_owned()),
                        rehydrate_budget_tokens: Some(4_000),
                        active_skills: Vec::new(),
                        evicted_items: Vec::new(),
                        metadata: Map::new(),
                    };
                    let report = runner.run_post_compact(&input, &BTreeMap::new());
                    serde_json::to_string_pretty(&report).map_err(|e| e.to_string())
                }
            }
        }
    }
}

fn parse_skill_args(raw_skills: &[String]) -> Result<Vec<SkillRef>, String> {
    let mut parsed = Vec::with_capacity(raw_skills.len());
    for entry in raw_skills {
        let Some((name, path)) = entry.split_once('=') else {
            return Err(format!("invalid --skill '{entry}'; expected 'name=path'"));
        };
        if name.trim().is_empty() || path.trim().is_empty() {
            return Err(format!(
                "invalid --skill '{entry}'; both name and path must be non-empty"
            ));
        }
        parsed.push(SkillRef::new(name.trim(), path.trim()));
    }
    Ok(parsed)
}

pub fn resolve_compact_target_tokens(
    budget_tier: Option<BudgetTier>,
    target_explicit: Option<u64>,
) -> u64 {
    target_explicit
        .or_else(|| budget_tier.map(BudgetTier::target_tokens))
        .unwrap_or(DEFAULT_TARGET_TOKENS)
}

pub fn resolve_proxy_mode(cli_mode: Option<ProxyMode>) -> Result<ProxyMode, String> {
    if let Some(mode) = cli_mode {
        return Ok(mode);
    }
    match std::env::var_os(ENV_AGENT_COMPACTION_PROXY_MODE) {
        Some(raw) => {
            let text = raw.to_str().ok_or_else(|| {
                format!("invalid {ENV_AGENT_COMPACTION_PROXY_MODE}: value is not valid UTF-8")
            })?;
            if text.trim().is_empty() {
                return Ok(ProxyMode::Proactive);
            }
            text.parse::<ProxyMode>()
                .map_err(|e| format!("invalid {ENV_AGENT_COMPACTION_PROXY_MODE}: {e}"))
        }
        None => Ok(ProxyMode::Proactive),
    }
}

pub fn resolve_proxy_budget(
    budget_tier: Option<BudgetTier>,
    threshold_explicit: Option<u64>,
    target_explicit: Option<u64>,
) -> (u64, u64, bool, bool) {
    let threshold = threshold_explicit
        .or_else(|| budget_tier.map(BudgetTier::threshold_tokens))
        .unwrap_or(DEFAULT_THRESHOLD_TOKENS);
    let target = target_explicit
        .or_else(|| budget_tier.map(BudgetTier::target_tokens))
        .unwrap_or(DEFAULT_TARGET_TOKENS);
    (
        threshold,
        target,
        threshold_explicit.is_some(),
        target_explicit.is_some(),
    )
}

pub fn parse_model_context_windows(
    env_raw: Option<&str>,
    cli_entries: &[String],
) -> Result<BTreeMap<String, u64>, String> {
    let mut map = BTreeMap::new();
    if let Some(raw) = env_raw {
        for part in raw.split(',') {
            let trimmed = part.trim();
            if trimmed.is_empty() {
                continue;
            }
            let (model, tokens) = parse_model_context_window_entry(
                trimmed,
                ENV_AGENT_COMPACTION_MODEL_CONTEXT_WINDOWS,
            )?;
            map.insert(model, tokens);
        }
    }
    for entry in cli_entries {
        let (model, tokens) = parse_model_context_window_entry(entry, "--model-context-window")?;
        map.insert(model, tokens);
    }
    Ok(map)
}

fn parse_model_context_window_entry(raw: &str, source: &str) -> Result<(String, u64), String> {
    let Some((raw_model, raw_tokens)) = raw.split_once('=') else {
        return Err(format!(
            "invalid {source} entry '{raw}'; expected '<model>=<tokens>'"
        ));
    };
    let model = raw_model.trim().to_ascii_lowercase();
    if model.is_empty() {
        return Err(format!(
            "invalid {source} entry '{raw}'; model name must be non-empty"
        ));
    }
    let tokens_str = raw_tokens.trim();
    let tokens = tokens_str
        .parse::<u64>()
        .map_err(|e| format!("invalid {source} token count '{tokens_str}' in '{raw}': {e}"))?;
    if tokens < MIN_MODEL_CONTEXT_WINDOW_TOKENS {
        return Err(format!(
            "invalid {source} entry '{raw}'; context window must be >= {MIN_MODEL_CONTEXT_WINDOW_TOKENS} tokens"
        ));
    }
    Ok((model, tokens))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_model_context_windows_normalizes_and_overrides() {
        let map = parse_model_context_windows(
            Some("  Qwen4-35B = 32768 , claude-200k = 200000 , "),
            &["qwen4-35b=65536".to_owned(), "*=128000".to_owned()],
        )
        .unwrap();
        assert_eq!(map.get("qwen4-35b"), Some(&65_536));
        assert_eq!(map.get("claude-200k"), Some(&200_000));
        assert_eq!(map.get("*"), Some(&128_000));
    }

    #[test]
    fn parse_model_context_windows_rejects_invalid_entries() {
        assert!(parse_model_context_windows(None, &["=65536".to_owned()]).is_err());
        assert!(parse_model_context_windows(None, &["model=1023".to_owned()]).is_err());
        assert!(parse_model_context_windows(None, &["noequals".to_owned()]).is_err());
        assert!(parse_model_context_windows(Some("bad=abc"), &[]).is_err());
    }

    #[test]
    fn resolve_budget_helpers_follow_precedence_and_legacy_defaults() {
        assert_eq!(
            resolve_proxy_budget(None, None, None),
            (
                DEFAULT_THRESHOLD_TOKENS,
                DEFAULT_TARGET_TOKENS,
                false,
                false
            )
        );
        assert_eq!(
            resolve_proxy_budget(Some(BudgetTier::Small), None, None),
            (100_000, 55_000, false, false)
        );
        assert_eq!(
            resolve_proxy_budget(Some(BudgetTier::Medium), Some(90_000), None),
            (90_000, 120_000, true, false)
        );
        assert_eq!(
            resolve_proxy_budget(Some(BudgetTier::Frontier), None, Some(80_000)),
            (400_000, 80_000, false, true)
        );
        assert_eq!(
            resolve_proxy_budget(Some(BudgetTier::Small), Some(70_000), Some(35_000)),
            (70_000, 35_000, true, true)
        );

        assert_eq!(
            resolve_compact_target_tokens(None, None),
            DEFAULT_TARGET_TOKENS
        );
        assert_eq!(
            resolve_compact_target_tokens(Some(BudgetTier::Small), None),
            55_000
        );
        assert_eq!(
            resolve_compact_target_tokens(Some(BudgetTier::Medium), None),
            120_000
        );
        assert_eq!(
            resolve_compact_target_tokens(Some(BudgetTier::Frontier), None),
            240_000
        );
        assert_eq!(
            resolve_compact_target_tokens(Some(BudgetTier::Small), Some(32_000)),
            32_000
        );
    }

    #[test]
    fn cli_parses_budget_tier_for_proxy_compact_and_pre_compact() {
        let proxy = Cli::try_parse_from([
            "agent-compaction",
            "proxy",
            "--upstream",
            "http://127.0.0.1:8080",
            "--budget-tier",
            "MeDiUm",
            "--threshold-tokens",
            "85000",
        ])
        .unwrap();
        match proxy.command {
            Commands::Proxy(args) => {
                assert_eq!(args.budget_tier, Some(BudgetTier::Medium));
                assert_eq!(args.threshold_tokens, Some(85_000));
                assert_eq!(args.target_tokens, None);
            }
            _ => panic!("expected proxy subcommand"),
        }

        let compact =
            Cli::try_parse_from(["agent-compaction", "compact", "--budget-tier", "SMALL"]).unwrap();
        match compact.command {
            Commands::Compact(args) => {
                assert_eq!(args.budget_tier, Some(BudgetTier::Small));
                assert_eq!(args.target_tokens, None);
            }
            _ => panic!("expected compact subcommand"),
        }

        let pre = Cli::try_parse_from([
            "agent-compaction",
            "pre-compact",
            "--budget-tier",
            "frontier",
        ])
        .unwrap();
        match pre.command {
            Commands::PreCompact(args) => {
                assert_eq!(args.budget_tier, Some(BudgetTier::Frontier));
            }
            _ => panic!("expected pre-compact subcommand"),
        }

        // Reject invalid tier values.
        assert!(
            Cli::try_parse_from([
                "agent-compaction",
                "proxy",
                "--upstream",
                "http://127.0.0.1:8080",
                "--budget-tier",
                "xl",
            ])
            .is_err()
        );
    }

    #[test]
    fn cli_parses_leading_dash_model_context_window() {
        let eq_form = Cli::try_parse_from([
            "agent-compaction",
            "proxy",
            "--upstream",
            "http://127.0.0.1:8080",
            "--model-context-window=-custom=32768",
        ])
        .unwrap();
        match eq_form.command {
            Commands::Proxy(args) => {
                let map = parse_model_context_windows(None, &args.model_context_windows).unwrap();
                assert_eq!(map.get("-custom"), Some(&32_768));
            }
            _ => panic!("expected proxy subcommand"),
        }

        let space_form = Cli::try_parse_from([
            "agent-compaction",
            "proxy",
            "--upstream",
            "http://127.0.0.1:8080",
            "--model-context-window",
            "-custom=32768",
        ])
        .unwrap();
        match space_form.command {
            Commands::Proxy(args) => {
                let map = parse_model_context_windows(None, &args.model_context_windows).unwrap();
                assert_eq!(map.get("-custom"), Some(&32_768));
            }
            _ => panic!("expected proxy subcommand"),
        }
    }

    #[test]
    fn cli_rejects_model_context_window_followed_by_another_flag() {
        let parsed = Cli::try_parse_from([
            "agent-compaction",
            "proxy",
            "--model-context-window",
            "--upstream",
            "http://127.0.0.1:8080",
        ]);
        match parsed {
            Ok(cli) => match cli.command {
                Commands::Proxy(args) => {
                    assert!(
                        parse_model_context_windows(None, &args.model_context_windows).is_err(),
                        "expected parse_model_context_windows to reject '--upstream' value"
                    );
                }
                _ => panic!("expected proxy subcommand"),
            },
            Err(_) => {
                // Rejecting at CLI parse time is also acceptable.
            }
        }
    }

    #[test]
    fn cli_parses_scorer_api_key_file_for_proxy_compact_and_pre_compact() {
        let proxy = Cli::try_parse_from([
            "agent-compaction",
            "proxy",
            "--upstream",
            "http://127.0.0.1:8080",
            "--scorer-api-key-file",
            "/path/to/proxy.token",
        ])
        .unwrap();
        match proxy.command {
            Commands::Proxy(args) => {
                assert_eq!(
                    args.scorer_api_key_file,
                    Some(PathBuf::from("/path/to/proxy.token"))
                );
            }
            _ => panic!("expected proxy subcommand"),
        }

        let compact = Cli::try_parse_from([
            "agent-compaction",
            "compact",
            "--scorer-api-key-file",
            "/path/to/compact.token",
        ])
        .unwrap();
        match compact.command {
            Commands::Compact(args) => {
                assert_eq!(
                    args.scorer_api_key_file,
                    Some(PathBuf::from("/path/to/compact.token"))
                );
            }
            _ => panic!("expected compact subcommand"),
        }

        let pre = Cli::try_parse_from([
            "agent-compaction",
            "pre-compact",
            "--scorer-api-key-file",
            "/path/to/pre.token",
        ])
        .unwrap();
        match pre.command {
            Commands::PreCompact(args) => {
                assert_eq!(
                    args.scorer_api_key_file,
                    Some(PathBuf::from("/path/to/pre.token"))
                );
            }
            _ => panic!("expected pre-compact subcommand"),
        }
    }

    #[test]
    fn read_file_utf8_bounded_rejects_oversized_files_without_reading_all() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("oversized.json");
        std::fs::write(&path, "a".repeat(256)).unwrap();

        let ok = read_file_utf8_bounded(&path, 256, "input").unwrap();
        assert_eq!(ok.len(), 256);

        let err = read_file_utf8_bounded(&path, 255, "input").unwrap_err();
        assert!(err.contains("exceeding maximum allowed size of 255 bytes"));
    }
}
