use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Read};
use std::path::PathBuf;

use clap::{Args, Parser, Subcommand};
use serde_json::{Map, Value};

use crate::engine::{CompactionEngine, CompactionRequest, GenericWireAdapter, WireAdapter};
use crate::hooks::{
    CompactionOutcome, CompactionTrigger, HOOK_SCHEMA_VERSION_V1, HookDiscoveryConfig, HookEvent,
    HookRunner, PostCompactInput, PreCompactInput, ProviderKind, SkillRef, discover_hooks,
};
use crate::skills::{SkillPinStore, format_skill_reload_blocks};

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
    /// Run a transparent provider wire proxy (skeleton).
    Proxy(ProxyArgs),
    /// Format active skills into post-compact reload blocks.
    Reload(ReloadArgs),
    /// Inspect or dry-run configured PreCompact/PostCompact hooks.
    Hooks(HooksArgs),
}

#[derive(Debug, Args)]
pub struct CompactArgs {
    /// Path to a JSON transcript (array of messages or object with `messages`). Reads stdin if omitted.
    #[arg(short, long)]
    pub input: Option<PathBuf>,

    #[arg(long, default_value = "generic")]
    pub provider: ProviderKind,

    #[arg(long, default_value = "default")]
    pub model: String,

    #[arg(long, default_value = "manual")]
    pub trigger: CompactionTrigger,

    #[arg(long, default_value = "session-local")]
    pub session_id: String,

    #[arg(long, default_value_t = 120_000)]
    pub target_tokens: u64,

    #[arg(long)]
    pub tokens_before: Option<u64>,

    #[arg(long)]
    pub rehydrate_budget_tokens: Option<u64>,

    /// Active skill pin in `name=path` form (repeatable).
    #[arg(long = "skill")]
    pub skills: Vec<String>,
}

#[derive(Debug, Args)]
pub struct ProxyArgs {
    /// Listen address for the local compaction proxy.
    #[arg(long, default_value = "127.0.0.1:8787")]
    pub listen: String,

    /// Upstream provider API base URL.
    #[arg(long)]
    pub upstream: Option<String>,

    /// Provider wire format to intercept.
    #[arg(long, default_value = "generic")]
    pub provider: ProviderKind,

    /// Target token budget for automatic compaction.
    #[arg(long, default_value_t = 120_000)]
    pub target_tokens: u64,
}

#[derive(Debug, Args)]
pub struct ReloadArgs {
    /// Optional JSON skill-pin store file.
    #[arg(long)]
    pub store: Option<PathBuf>,

    /// Active skill in `name=path` form (repeatable).
    #[arg(long = "skill")]
    pub skills: Vec<String>,

    /// Maximum token budget for emitted reload blocks.
    #[arg(long)]
    pub budget_tokens: Option<u64>,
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
        Commands::Proxy(args) => run_proxy(args),
        Commands::Reload(args) => run_reload(args),
        Commands::Hooks(args) => run_hooks(args, &discovery_cfg),
    }
}

fn run_compact(args: CompactArgs, discovery_cfg: &HookDiscoveryConfig) -> Result<String, String> {
    let raw_text = match &args.input {
        Some(path) => fs::read_to_string(path)
            .map_err(|e| format!("failed to read input '{}': {e}", path.display()))?,
        None => {
            let mut buf = String::new();
            io::stdin()
                .read_to_string(&mut buf)
                .map_err(|e| format!("failed to read stdin: {e}"))?;
            buf
        }
    };

    let raw_json: Value =
        serde_json::from_str(&raw_text).map_err(|e| format!("invalid input JSON: {e}"))?;
    let adapter = GenericWireAdapter::new(args.provider);
    let messages = adapter
        .decode_messages(raw_json)
        .map_err(|e| e.to_string())?;

    let active_skills = parse_skill_args(&args.skills)?;
    let runner = HookRunner::from_config(discovery_cfg);
    let engine = CompactionEngine::with_defaults(runner, args.provider);

    let result = engine.compact(CompactionRequest {
        compaction_id: None,
        session_id: args.session_id,
        thread_id: None,
        parent_thread_id: None,
        run_id: None,
        project: None,
        provider: args.provider,
        model: args.model,
        trigger: args.trigger,
        tokens_before: args.tokens_before,
        target_tokens: args.target_tokens,
        cwd: std::env::current_dir()
            .ok()
            .map(|p| p.display().to_string()),
        transcript_path: args.input.map(|p| p.display().to_string()),
        issue_ids: Vec::new(),
        active_skills,
        rehydrate_budget_tokens: args.rehydrate_budget_tokens,
        messages,
    });

    serde_json::to_string_pretty(&result).map_err(|e| e.to_string())
}

fn run_proxy(args: ProxyArgs) -> Result<String, String> {
    let payload = serde_json::json!({
        "status": "not_implemented",
        "message": "Transparent HTTP wire proxy mode is scheduled for a subsequent milestone.",
        "listen": args.listen,
        "upstream": args.upstream,
        "provider": args.provider,
        "target_tokens": args.target_tokens,
    });
    serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())
}

fn run_reload(args: ReloadArgs) -> Result<String, String> {
    let mut store = match &args.store {
        Some(path) => SkillPinStore::load(path).map_err(|e| e.to_string())?,
        None => SkillPinStore::new(),
    };

    for skill in parse_skill_args(&args.skills)? {
        store.pin(skill);
    }

    let blocks = format_skill_reload_blocks(store.list(), args.budget_tokens);
    let payload = serde_json::json!({
        "reload_skills": store.list(),
        "rehydrate_blocks": blocks,
    });
    serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())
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
