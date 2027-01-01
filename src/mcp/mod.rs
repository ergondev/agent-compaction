use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Component, Path, PathBuf};

use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::config::BudgetTier;
use crate::facade::{BuiltinProfile, Compactor};
use crate::hooks::{
    CompactionTrigger, DiscoveredHooks, HOOK_SCHEMA_VERSION_V1, HookDiscoveryConfig, HookRunner,
    ProviderKind, SkillRef, discover_hooks,
};
use crate::pinned_context::{
    PinnedContextActor, PinnedContextInjectMode, PinnedContextKind, PinnedContextScope,
    PinnedContextStore, PinnedContextUpsert, render_snapshot_text,
};
use crate::profiles::{CompactionLevel, CompactionProfile};
use crate::reload::build_reload_output_with_live_state;
use crate::state_blocks::{LiveStateEntry, normalize_state_key};

/// Supported MCP protocol version returned by default on `initialize`.
pub const DEFAULT_MCP_PROTOCOL_VERSION: &str = "2025-03-26";

/// Canonical list of provider strings accepted by `compact_messages`.
pub const SUPPORTED_PROVIDERS: &[&str] = &[
    "anthropic",
    "claude",
    "openai",
    "codex",
    "gemini",
    "opencode",
    "grok",
    "kimi",
    "pi",
    "zcode",
    "generic",
];

/// Known MCP protocol versions negotiated transparently when requested by a client.
const SUPPORTED_PROTOCOL_VERSIONS: &[&str] = &["2024-11-05", "2025-03-26", "2025-06-18"];

/// JSON-RPC 2.0 error codes.
pub const JSONRPC_PARSE_ERROR: i64 = -32700;
pub const JSONRPC_INVALID_REQUEST: i64 = -32600;
pub const JSONRPC_METHOD_NOT_FOUND: i64 = -32601;
pub const JSONRPC_INVALID_PARAMS: i64 = -32602;

/// Server configuration passed from `agent-compaction mcp` CLI flags or library callers.
#[derive(Debug, Clone, Default)]
pub struct McpServerConfig {
    pub default_profile: Option<BuiltinProfile>,
    pub budget_tier: Option<BudgetTier>,
    pub hooks_dirs: Vec<PathBuf>,
    pub skills_dirs: Vec<PathBuf>,
    pub context_dirs: Vec<PathBuf>,
    pub state_dir: Option<PathBuf>,
}

/// Stateful stdio JSON-RPC 2.0 MCP server wrapping the `agent-compaction` v2 facade.
pub struct McpServer {
    config: McpServerConfig,
}

impl McpServer {
    pub fn new(config: McpServerConfig) -> Self {
        Self { config }
    }

    /// Runs the newline-delimited JSON-RPC 2.0 loop over stdin/stdout until EOF.
    ///
    /// Diagnostic messages are written exclusively to stderr so stdout remains
    /// clean for protocol frames.
    pub fn serve_stdio(&self) -> io::Result<()> {
        let stdin = io::stdin();
        let stdout = io::stdout();
        let mut reader = stdin.lock();
        let mut writer = stdout.lock();
        self.serve_io(&mut reader, &mut writer)
    }

    /// Runs the newline-delimited JSON-RPC 2.0 loop over arbitrary buffered readers/writers.
    pub fn serve_io<R: BufRead, W: Write>(&self, reader: &mut R, writer: &mut W) -> io::Result<()> {
        let mut line = String::new();
        loop {
            line.clear();
            let bytes = reader.read_line(&mut line)?;
            if bytes == 0 {
                break;
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(response) = self.handle_raw_line(trimmed) {
                serde_json::to_writer(&mut *writer, &response).map_err(io::Error::other)?;
                writer.write_all(b"\n")?;
                writer.flush()?;
            }
        }
        Ok(())
    }

    /// Processes a single JSON-RPC 2.0 line and returns an optional JSON response value.
    /// Notifications (no `id`) return `None`.
    pub fn handle_raw_line(&self, line: &str) -> Option<Value> {
        let parsed: Value = match serde_json::from_str(line) {
            Ok(v) => v,
            Err(err) => {
                return Some(jsonrpc_error(
                    Value::Null,
                    JSONRPC_PARSE_ERROR,
                    format!("Parse error: {err}"),
                    None,
                ));
            }
        };
        self.handle_value(parsed)
    }

    /// Processes an already-parsed JSON-RPC 2.0 request value.
    pub fn handle_value(&self, value: Value) -> Option<Value> {
        let obj = match value.as_object() {
            Some(map) => map,
            None => {
                return Some(jsonrpc_error(
                    Value::Null,
                    JSONRPC_INVALID_REQUEST,
                    "Invalid Request: expected JSON object",
                    None,
                ));
            }
        };

        let id = obj.get("id").cloned();
        let is_notification = id.is_none();

        if obj.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
            return Some(jsonrpc_error(
                id.unwrap_or(Value::Null),
                JSONRPC_INVALID_REQUEST,
                "Invalid Request: 'jsonrpc' must be \"2.0\"",
                None,
            ));
        }

        let Some(method) = obj.get("method").and_then(Value::as_str) else {
            return Some(jsonrpc_error(
                id.unwrap_or(Value::Null),
                JSONRPC_INVALID_REQUEST,
                "Invalid Request: missing string 'method'",
                None,
            ));
        };

        let params = obj.get("params").cloned().unwrap_or(Value::Null);

        if is_notification {
            match method {
                "notifications/initialized" | "notifications/cancelled" => {}
                other => {
                    eprintln!("agent-compaction mcp: ignoring unknown notification '{other}'");
                }
            }
            return None;
        }

        let req_id = id.unwrap_or(Value::Null);
        match method {
            "initialize" => Some(jsonrpc_ok(req_id, self.handle_initialize(&params))),
            "ping" => Some(jsonrpc_ok(req_id, json!({}))),
            "tools/list" => Some(jsonrpc_ok(req_id, json!({ "tools": tool_definitions() }))),
            "tools/call" => Some(self.handle_tools_call(req_id, &params)),
            other => Some(jsonrpc_error(
                req_id,
                JSONRPC_METHOD_NOT_FOUND,
                format!("Method not found: {other}"),
                None,
            )),
        }
    }

    fn handle_initialize(&self, params: &Value) -> Value {
        let requested_version = params
            .get("protocolVersion")
            .and_then(Value::as_str)
            .filter(|v| SUPPORTED_PROTOCOL_VERSIONS.contains(v));
        let protocol_version = requested_version.unwrap_or(DEFAULT_MCP_PROTOCOL_VERSION);

        json!({
            "protocolVersion": protocol_version,
            "capabilities": {
                "tools": {}
            },
            "serverInfo": {
                "name": "agent-compaction",
                "version": env!("CARGO_PKG_VERSION")
            }
        })
    }

    fn handle_tools_call(&self, id: Value, params: &Value) -> Value {
        let Some(params_obj) = params.as_object() else {
            return jsonrpc_error(
                id,
                JSONRPC_INVALID_PARAMS,
                "Invalid params: expected object",
                None,
            );
        };

        let Some(name) = params_obj.get("name").and_then(Value::as_str) else {
            return jsonrpc_error(
                id,
                JSONRPC_INVALID_PARAMS,
                "Invalid params: missing string 'name'",
                None,
            );
        };

        let args = match params_obj.get("arguments") {
            None | Some(Value::Null) => Value::Object(Map::new()),
            Some(v @ Value::Object(_)) => v.clone(),
            Some(_) => {
                return jsonrpc_error(
                    id,
                    JSONRPC_INVALID_PARAMS,
                    "Invalid params: 'arguments' must be an object",
                    None,
                );
            }
        };

        let result = match name {
            "compact_messages" => self.tool_compact_messages(args),
            "supersede_live_state" => self.tool_supersede_live_state(args),
            "list_profiles" => Ok(self.tool_list_profiles()),
            "inspect_hooks" => self.tool_inspect_hooks(args),
            "rehydrate_skills" => self.tool_rehydrate_skills(args),
            "pin_context" => self.tool_pin_context(args),
            "unpin_context" => self.tool_unpin_context(args),
            "list_pinned_context" => self.tool_list_pinned_context(args),
            "show_pinned_context" => self.tool_show_pinned_context(args),
            other => {
                return jsonrpc_ok(id, tool_error_result(format!("Unknown tool: {other}")));
            }
        };

        match result {
            Ok(structured) => jsonrpc_ok(id, tool_ok_result(structured)),
            Err(err) => jsonrpc_ok(id, tool_error_result(err)),
        }
    }

    fn tool_compact_messages(&self, args: Value) -> Result<Value, String> {
        let input: CompactMessagesInput =
            serde_json::from_value(args).map_err(|e| format!("invalid arguments: {e}"))?;

        let tier = input.budget_tier.or(self.config.budget_tier);
        let provider = parse_provider(input.provider.as_deref())?;
        let trigger = input.trigger.unwrap_or(CompactionTrigger::Manual);

        let mut profile = resolve_profile_input(input.profile, self.config.default_profile)?;
        if let Some(level_raw) = input.level.as_deref() {
            let level = parse_compaction_level(level_raw)?;
            let mut p = profile.unwrap_or_else(|| BuiltinProfile::Orchestrator.into_profile());
            p.level = level;
            profile = Some(p);
        }

        let discover = input.discover_hooks.unwrap_or(false);
        let mut builder = Compactor::builder().with_default_provider(provider);

        if let Some(p) = &profile {
            builder = builder.with_profile(p.clone());
        }
        if let Some(enabled) = input.supersede_live_state {
            builder = builder.with_live_state_superseding(enabled);
        }
        if discover {
            let runner = build_hook_runner(&self.config.hooks_dirs);
            builder = builder.with_hook_runner(runner);
        } else {
            builder = builder.with_hook_runner(HookRunner::default());
        }
        let compactor = builder.build().map_err(|e| e.to_string())?;

        let (_effective_threshold, effective_target) = resolve_effective_limits(
            profile.as_ref(),
            tier,
            input.threshold_tokens,
            input.target_tokens,
        );

        let active_skills = parse_skill_inputs(input.active_skills, &self.config.skills_dirs)?;
        let session_id = input.session_id.unwrap_or_else(|| "mcp-session".to_owned());

        let pinned_context = if let Some(dir) = &self.config.state_dir {
            let store = PinnedContextStore::new(dir);
            store
                .effective_entries_confined(Some(&session_id), None, &self.config.context_dirs)
                .map(|resolved| {
                    resolved
                        .into_iter()
                        .map(|r| {
                            let mut entry = r.entry;
                            if entry.source_path.is_some() {
                                // Pre-resolve under --context-dir confinement and strip
                                // source_path so the engine cannot re-read unconfined paths.
                                entry.source_path = None;
                                entry.content = Some(r.resolved_text);
                            }
                            entry
                        })
                        .collect()
                })
                .unwrap_or_default()
        } else {
            Vec::new()
        };

        let mut req_builder = crate::CompactionRequest::builder()
            .messages(input.messages)
            .provider(provider)
            .model(input.model.unwrap_or_else(|| "default".to_owned()))
            .session_id(session_id)
            .trigger(trigger)
            .token_budget(effective_target)
            .active_skills(active_skills)
            .pinned_context(pinned_context);

        if let Some(p) = profile {
            req_builder = req_builder.profile(p);
        }
        if let Some(tokens_before) = input.tokens_before {
            req_builder = req_builder.tokens_before(tokens_before);
        }
        if let Some(rehydrate_budget) = input.rehydrate_budget_tokens {
            req_builder = req_builder.rehydrate_budget_tokens(rehydrate_budget);
        }
        if let Some(key) = input.state_key_override {
            req_builder = req_builder.state_key_override(key);
        }

        let result = compactor
            .compact_sync(req_builder.build())
            .map_err(|e| e.to_string())?;

        Ok(json!({
            "compaction_id": result.compaction_id,
            "outcome": result.outcome,
            "reason": result.reason,
            "messages": result.messages,
            "evicted_items": result.evicted_items,
            "superseded_records": result.superseded,
            "live_state_entries": result.live_state,
            "tokens_before": result.tokens_before,
            "tokens_after": result.tokens_after,
            "protected_count": result.protected_count,
            "dropped_count": result.dropped_count,
            "duration_ms": result.duration_ms,
            "compacted_summary": result.compacted_summary,
            "rehydrate_blocks": result.rehydrate_blocks,
            "reload_skills": result.reload_skills,
        }))
    }

    fn tool_supersede_live_state(&self, args: Value) -> Result<Value, String> {
        let mut input: SupersedeLiveStateInput =
            serde_json::from_value(args).map_err(|e| format!("invalid arguments: {e}"))?;

        if let Some(raw_key) = input.state_key_override.as_deref()
            && let Some(key) = normalize_state_key(raw_key)
            && let Some(Value::Object(last_obj)) = input.messages.last_mut()
        {
            let metadata = last_obj
                .entry("metadata")
                .or_insert_with(|| Value::Object(Map::new()));
            if let Value::Object(meta_map) = metadata {
                meta_map.insert("state_key".to_owned(), Value::String(key));
            }
        }

        let protected: BTreeSet<usize> = input.protected_indices.into_iter().collect();
        let compactor = Compactor::builder()
            .with_hook_runner(HookRunner::default())
            .build()
            .map_err(|e| e.to_string())?;

        let out = compactor.supersede_live_state_only(&input.messages, &protected);
        let latest_indices: Vec<usize> = out.latest_indices.into_iter().collect();

        Ok(json!({
            "messages": out.messages,
            "superseded": out.superseded,
            "live_state": out.live_entries,
            "original_indices": out.original_indices,
            "latest_indices": latest_indices,
        }))
    }

    fn tool_list_profiles(&self) -> Value {
        let profiles: Vec<CompactionProfile> = [
            BuiltinProfile::Inbox,
            BuiltinProfile::Orchestrator,
            BuiltinProfile::Worker,
        ]
        .into_iter()
        .map(BuiltinProfile::into_profile)
        .collect();

        let tiers = [BudgetTier::Small, BudgetTier::Medium, BudgetTier::Frontier]
            .into_iter()
            .map(|tier| {
                json!({
                    "tier": tier.as_str(),
                    "threshold_tokens": tier.threshold_tokens(),
                    "target_tokens": tier.target_tokens(),
                })
            })
            .collect::<Vec<_>>();

        json!({
            "profiles": profiles,
            "budget_tiers": tiers,
            "default_profile": self.config.default_profile.map(BuiltinProfile::as_str),
            "default_budget_tier": self.config.budget_tier.map(BudgetTier::as_str),
        })
    }

    fn tool_inspect_hooks(&self, args: Value) -> Result<Value, String> {
        let input: InspectHooksInput =
            serde_json::from_value(args).map_err(|e| format!("invalid arguments: {e}"))?;

        let mut dirs = self.config.hooks_dirs.clone();
        if let Some(dir) = input.hooks_dir.as_deref() {
            dirs.push(validate_confined_dir(
                dir,
                &self.config.hooks_dirs,
                "--hooks-dir",
            )?);
        }
        for dir in &input.hooks_dirs {
            dirs.push(validate_confined_dir(
                dir,
                &self.config.hooks_dirs,
                "--hooks-dir",
            )?);
        }

        let mut pre_compact = Vec::new();
        let mut pre_evict = Vec::new();
        let mut post_compact = Vec::new();
        let mut warnings = Vec::new();
        let mut inspected_dirs = Vec::new();

        if dirs.is_empty() {
            let discovered = discover_hooks(&HookDiscoveryConfig::default());
            pre_compact.extend(discovered.pre_compact);
            pre_evict.extend(discovered.pre_evict);
            post_compact.extend(discovered.post_compact);
            warnings.extend(discovered.warnings);
        } else {
            for dir in &dirs {
                inspected_dirs.push(dir.display().to_string());
                let cfg = HookDiscoveryConfig::default().with_config_dir(dir);
                let discovered = discover_hooks(&cfg);
                pre_compact.extend(discovered.pre_compact);
                pre_evict.extend(discovered.pre_evict);
                post_compact.extend(discovered.post_compact);
                warnings.extend(discovered.warnings);
            }
        }

        Ok(json!({
            "schema_version": HOOK_SCHEMA_VERSION_V1,
            "schemas": {
                "hook_contract": "schemas/hook-contract-v1.schema.json",
                "eviction_event": "schemas/eviction-event-v1.schema.json",
                "compaction_profile": "schemas/compaction-profile-v1.schema.json",
                "mcp_tools": "schemas/mcp-tools.schema.json",
            },
            "inspected_dirs": inspected_dirs,
            "pre_compact": pre_compact,
            "pre_evict": pre_evict,
            "post_compact": post_compact,
            "warnings": warnings,
        }))
    }

    fn tool_rehydrate_skills(&self, args: Value) -> Result<Value, String> {
        let input: RehydrateSkillsInput =
            serde_json::from_value(args).map_err(|e| format!("invalid arguments: {e}"))?;

        let mut skills_by_name: BTreeMap<String, SkillRef> = BTreeMap::new();

        let mut dirs = self.config.skills_dirs.clone();
        for dir in &input.skills_dirs {
            dirs.push(validate_confined_dir(
                dir,
                &self.config.skills_dirs,
                "--skills-dir",
            )?);
        }

        for dir in &dirs {
            for skill in discover_skills_in_dir(dir) {
                skills_by_name.entry(skill.name.clone()).or_insert(skill);
            }
        }

        for skill in parse_skill_inputs(input.skills, &self.config.skills_dirs)? {
            skills_by_name.insert(skill.name.clone(), skill);
        }

        let ordered_skills: Vec<SkillRef> = skills_by_name.into_values().collect();
        let live_state_ref = if input.live_state.is_empty() {
            None
        } else {
            Some(&input.live_state)
        };
        let output = build_reload_output_with_live_state(
            &ordered_skills,
            input.state_context.as_ref(),
            live_state_ref,
            input.budget_tokens,
        );

        Ok(json!({
            "rehydrate_blocks": output.rehydrate_blocks,
            "reload_skills": output.reload_skills,
            "discovered_count": ordered_skills.len(),
        }))
    }

    fn resolve_context_store(&self, explicit: Option<&str>) -> Result<PinnedContextStore, String> {
        if let Some(dir) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
            let allowed_roots: Vec<PathBuf> = self.config.state_dir.iter().cloned().collect();
            let canon = validate_confined_dir(dir, &allowed_roots, "--state-dir")?;
            return Ok(PinnedContextStore::new(canon));
        }
        if let Some(dir) = &self.config.state_dir {
            return Ok(PinnedContextStore::new(dir));
        }
        if let Ok(env_dir) = std::env::var(crate::reload::ENV_AGENT_COMPACTION_STATE_DIR) {
            let trimmed = env_dir.trim();
            if !trimmed.is_empty() {
                return Ok(PinnedContextStore::new(PathBuf::from(trimmed)));
            }
        }
        if let Some(cfg) = crate::hooks::default_config_dir() {
            return Ok(PinnedContextStore::new(cfg.join("state")));
        }
        Err("unable to resolve state directory for pinned context; configure --state-dir or AGENT_COMPACTION_STATE_DIR".to_owned())
    }

    fn enforce_mcp_agent_actor(
        requested: Option<PinnedContextActor>,
    ) -> Result<PinnedContextActor, String> {
        match requested {
            None | Some(PinnedContextActor::Agent) => Ok(PinnedContextActor::Agent),
            Some(other) => Err(format!(
                "actor '{}' rejected: MCP tools execute with 'agent' actor privileges and cannot claim 'user' or 'system' actor to bypass locked entries",
                other.as_str()
            )),
        }
    }

    fn tool_pin_context(&self, args: Value) -> Result<Value, String> {
        let input: PinContextInput =
            serde_json::from_value(args).map_err(|e| format!("invalid arguments: {e}"))?;
        let actor = Self::enforce_mcp_agent_actor(input.actor)?;
        let store = self.resolve_context_store(input.state_dir.as_deref())?;

        let source_path = match input.source_path.as_deref() {
            Some(raw) if !raw.trim().is_empty() => {
                let canon = validate_confined_context_file(raw, &self.config.context_dirs)?;
                Some(canon.display().to_string())
            }
            _ => None,
        };

        let (entry, event) = store
            .upsert(PinnedContextUpsert {
                key: input.key,
                scope: input.scope,
                thread_id: input.thread_id,
                kind: input.kind.unwrap_or_default(),
                title: input.title,
                content: input.content,
                source_path,
                inject_mode: input.inject_mode.unwrap_or_default(),
                priority: input.priority.unwrap_or(0),
                actor,
                locked: input.locked.unwrap_or(false),
                enabled: input.enabled.unwrap_or(true),
                tags: input.tags,
                force: input.force.unwrap_or(false),
            })
            .map_err(|e| e.to_string())?;

        Ok(json!({
            "entry": entry,
            "event": event,
        }))
    }

    fn tool_unpin_context(&self, args: Value) -> Result<Value, String> {
        let input: UnpinContextInput =
            serde_json::from_value(args).map_err(|e| format!("invalid arguments: {e}"))?;
        let actor = Self::enforce_mcp_agent_actor(input.actor)?;
        let store = self.resolve_context_store(input.state_dir.as_deref())?;
        let event = store
            .remove(input.scope, input.thread_id.as_deref(), &input.key, actor)
            .map_err(|e| e.to_string())?;
        Ok(json!({
            "removed": event.is_some(),
            "key": input.key,
            "scope": input.scope.as_str(),
            "event": event,
        }))
    }

    fn tool_list_pinned_context(&self, args: Value) -> Result<Value, String> {
        let input: ListPinnedContextInput =
            serde_json::from_value(args).map_err(|e| format!("invalid arguments: {e}"))?;
        let store = self.resolve_context_store(input.state_dir.as_deref())?;
        let scope_filter = match input.scope.as_deref() {
            None | Some("all") => None,
            Some("global") => Some(PinnedContextScope::Global),
            Some("thread") => Some(PinnedContextScope::Thread),
            Some(other) => {
                return Err(format!(
                    "invalid scope '{other}'; expected global, thread, or all"
                ));
            }
        };
        let entries = store
            .list(
                input.thread_id.as_deref(),
                scope_filter,
                input.include_disabled.unwrap_or(false),
            )
            .map_err(|e| e.to_string())?;
        Ok(json!({
            "count": entries.len(),
            "entries": entries,
        }))
    }

    fn tool_show_pinned_context(&self, args: Value) -> Result<Value, String> {
        let input: ShowPinnedContextInput =
            serde_json::from_value(args).map_err(|e| format!("invalid arguments: {e}"))?;
        let store = self.resolve_context_store(input.state_dir.as_deref())?;
        let snapshot = store
            .snapshot_confined(
                input.thread_id.as_deref(),
                input.include_disabled.unwrap_or(false),
                &self.config.context_dirs,
            )
            .map_err(|e| e.to_string())?;
        let rendered_text = if input.include_rendered.unwrap_or(false) {
            Some(render_snapshot_text(&snapshot))
        } else {
            None
        };
        let mut out = serde_json::to_value(&snapshot).map_err(|e| e.to_string())?;
        if let (Some(obj), Some(text)) = (out.as_object_mut(), rendered_text) {
            obj.insert("rendered_text".to_owned(), Value::String(text));
        }
        Ok(out)
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CompactMessagesInput {
    messages: Vec<Value>,
    #[serde(default)]
    profile: Option<Value>,
    #[serde(default)]
    level: Option<String>,
    #[serde(default)]
    provider: Option<String>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    session_id: Option<String>,
    #[serde(default)]
    trigger: Option<CompactionTrigger>,
    #[serde(default)]
    tokens_before: Option<u64>,
    #[serde(default)]
    threshold_tokens: Option<u64>,
    #[serde(default)]
    target_tokens: Option<u64>,
    #[serde(default)]
    budget_tier: Option<BudgetTier>,
    #[serde(default)]
    supersede_live_state: Option<bool>,
    #[serde(default)]
    state_key_override: Option<String>,
    #[serde(default)]
    discover_hooks: Option<bool>,
    #[serde(default)]
    rehydrate_budget_tokens: Option<u64>,
    #[serde(default)]
    active_skills: Vec<SkillInput>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SupersedeLiveStateInput {
    messages: Vec<Value>,
    #[serde(default)]
    state_key_override: Option<String>,
    #[serde(default)]
    protected_indices: Vec<usize>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct InspectHooksInput {
    #[serde(default)]
    hooks_dir: Option<String>,
    #[serde(default)]
    hooks_dirs: Vec<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RehydrateSkillsInput {
    #[serde(default)]
    skills: Vec<SkillInput>,
    #[serde(default)]
    skills_dirs: Vec<String>,
    #[serde(default)]
    budget_tokens: Option<u64>,
    #[serde(default)]
    state_context: Option<Value>,
    #[serde(default)]
    live_state: BTreeMap<String, LiveStateEntry>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PinContextInput {
    key: String,
    scope: PinnedContextScope,
    #[serde(default)]
    thread_id: Option<String>,
    #[serde(default)]
    kind: Option<PinnedContextKind>,
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    source_path: Option<String>,
    #[serde(default)]
    inject_mode: Option<PinnedContextInjectMode>,
    #[serde(default)]
    priority: Option<i32>,
    #[serde(default)]
    actor: Option<PinnedContextActor>,
    #[serde(default)]
    locked: Option<bool>,
    #[serde(default)]
    enabled: Option<bool>,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default)]
    force: Option<bool>,
    #[serde(default)]
    state_dir: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct UnpinContextInput {
    key: String,
    scope: PinnedContextScope,
    #[serde(default)]
    thread_id: Option<String>,
    #[serde(default)]
    actor: Option<PinnedContextActor>,
    #[serde(default)]
    state_dir: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ListPinnedContextInput {
    #[serde(default)]
    thread_id: Option<String>,
    #[serde(default)]
    scope: Option<String>,
    #[serde(default)]
    include_disabled: Option<bool>,
    #[serde(default)]
    state_dir: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ShowPinnedContextInput {
    #[serde(default)]
    thread_id: Option<String>,
    #[serde(default)]
    include_disabled: Option<bool>,
    #[serde(default)]
    include_rendered: Option<bool>,
    #[serde(default)]
    state_dir: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SkillRefInput {
    name: String,
    path: String,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum SkillInput {
    Ref(SkillRefInput),
    Spec(String),
}

fn reject_unsafe_path_syntax(raw: &str, label: &str) -> Result<(), String> {
    if raw.trim().is_empty() {
        return Err(format!("{label} must not be empty"));
    }
    if raw.contains('\0') {
        return Err(format!("{label} contains forbidden NUL byte"));
    }
    if Path::new(raw)
        .components()
        .any(|c| matches!(c, Component::ParentDir))
    {
        return Err(format!("{label} '{raw}' must not contain '..' traversal"));
    }
    Ok(())
}

fn canonicalize_configured_roots(roots: &[PathBuf], label: &str) -> Result<Vec<PathBuf>, String> {
    if roots.is_empty() {
        return Err(format!(
            "caller-supplied path rejected: no server {label} root is configured"
        ));
    }
    let canon: Vec<PathBuf> = roots
        .iter()
        .filter_map(|p| fs::canonicalize(p).ok())
        .filter(|p| p.is_dir())
        .collect();
    if canon.is_empty() {
        return Err(format!(
            "caller-supplied path rejected: no configured {label} root exists on disk"
        ));
    }
    Ok(canon)
}

fn validate_confined_dir(
    raw: &str,
    configured_roots: &[PathBuf],
    label: &str,
) -> Result<PathBuf, String> {
    let trimmed = raw.trim();
    reject_unsafe_path_syntax(trimmed, &format!("{label} path"))?;
    let roots = canonicalize_configured_roots(configured_roots, label)?;
    let canon = fs::canonicalize(trimmed)
        .map_err(|e| format!("{label} path '{trimmed}' cannot be resolved: {e}"))?;
    if !canon.is_dir() {
        return Err(format!("{label} path '{trimmed}' is not a directory"));
    }
    if !roots.iter().any(|root| canon.starts_with(root)) {
        return Err(format!(
            "{label} path '{trimmed}' is outside configured {label} roots"
        ));
    }
    Ok(canon)
}

fn validate_confined_skill_file(
    raw: &str,
    configured_roots: &[PathBuf],
) -> Result<PathBuf, String> {
    let trimmed = raw.trim();
    reject_unsafe_path_syntax(trimmed, "skill path")?;
    let raw_name = Path::new(trimmed).file_name().and_then(|n| n.to_str());
    if raw_name != Some("SKILL.md") {
        return Err(format!(
            "skill path '{trimmed}' rejected: filename must be SKILL.md"
        ));
    }
    let roots = canonicalize_configured_roots(configured_roots, "--skills-dir")?;
    let canon = fs::canonicalize(trimmed)
        .map_err(|e| format!("skill path '{trimmed}' cannot be resolved: {e}"))?;
    if !canon.is_file() {
        return Err(format!("skill path '{trimmed}' is not a regular file"));
    }
    if canon.file_name().and_then(|n| n.to_str()) != Some("SKILL.md") {
        return Err(format!(
            "skill path '{trimmed}' rejected: resolved filename must be SKILL.md"
        ));
    }
    if !roots.iter().any(|root| canon.starts_with(root)) {
        return Err(format!(
            "skill path '{trimmed}' is outside configured --skills-dir roots"
        ));
    }
    Ok(canon)
}

fn validate_confined_context_file(
    raw: &str,
    configured_roots: &[PathBuf],
) -> Result<PathBuf, String> {
    let trimmed = raw.trim();
    reject_unsafe_path_syntax(trimmed, "source_path")?;
    let roots = canonicalize_configured_roots(configured_roots, "--context-dir")?;
    let canon = fs::canonicalize(trimmed)
        .map_err(|e| format!("source_path '{trimmed}' cannot be resolved: {e}"))?;
    if !canon.is_file() {
        return Err(format!("source_path '{trimmed}' is not a regular file"));
    }
    if !roots.iter().any(|root| canon.starts_with(root)) {
        return Err(format!(
            "source_path '{trimmed}' is outside configured --context-dir roots"
        ));
    }
    Ok(canon)
}

fn parse_skill_inputs(
    inputs: Vec<SkillInput>,
    allowed_roots: &[PathBuf],
) -> Result<Vec<SkillRef>, String> {
    let mut out = Vec::with_capacity(inputs.len());
    for item in inputs {
        match item {
            SkillInput::Ref(r) => {
                if r.name.trim().is_empty() || r.path.trim().is_empty() {
                    return Err("skill ref must have non-empty 'name' and 'path'".to_owned());
                }
                let canon = validate_confined_skill_file(&r.path, allowed_roots)?;
                out.push(SkillRef::new(r.name.trim(), canon.display().to_string()));
            }
            SkillInput::Spec(spec) => {
                if let Some((name, path)) = spec.split_once('=') {
                    if name.trim().is_empty() || path.trim().is_empty() {
                        return Err(format!(
                            "invalid skill spec '{spec}'; expected non-empty 'name=path'"
                        ));
                    }
                    let canon = validate_confined_skill_file(path, allowed_roots)?;
                    out.push(SkillRef::new(name.trim(), canon.display().to_string()));
                } else {
                    let trimmed = spec.trim();
                    let canon = validate_confined_skill_file(trimmed, allowed_roots)?;
                    let path = Path::new(trimmed);
                    let name = path
                        .parent()
                        .and_then(|p| p.file_name())
                        .or_else(|| path.file_stem())
                        .and_then(|s| s.to_str())
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| {
                            format!("unable to derive skill name from path '{spec}'; use name=path")
                        })?;
                    out.push(SkillRef::new(name, canon.display().to_string()));
                }
            }
        }
    }
    Ok(out)
}

fn discover_skills_in_dir(dir: &Path) -> Vec<SkillRef> {
    let mut found = Vec::new();
    let direct = dir.join("SKILL.md");
    if direct.is_file() {
        let name = dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("skill")
            .to_owned();
        found.push(SkillRef::new(name, direct.display().to_string()));
    }

    let Ok(entries) = fs::read_dir(dir) else {
        return found;
    };
    let mut subdirs: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    subdirs.sort();

    for sub in subdirs {
        let candidate = sub.join("SKILL.md");
        if candidate.is_file()
            && let Some(name) = sub.file_name().and_then(|n| n.to_str())
        {
            found.push(SkillRef::new(name, candidate.display().to_string()));
        }
    }
    found
}

fn resolve_effective_limits(
    profile: Option<&CompactionProfile>,
    tier: Option<BudgetTier>,
    threshold_tokens: Option<u64>,
    target_tokens: Option<u64>,
) -> (u64, u64) {
    let base_threshold = threshold_tokens
        .or_else(|| tier.map(BudgetTier::threshold_tokens))
        .unwrap_or_else(|| {
            profile
                .and_then(|p| p.threshold_tokens_cap)
                .unwrap_or(crate::proxy::DEFAULT_THRESHOLD_TOKENS)
        });

    let base_target = target_tokens
        .or_else(|| tier.map(BudgetTier::target_tokens))
        .unwrap_or_else(|| {
            profile
                .and_then(|p| p.target_tokens_cap)
                .unwrap_or(crate::proxy::DEFAULT_TARGET_TOKENS)
        });

    match (profile, threshold_tokens, target_tokens) {
        (_, Some(th), Some(tg)) => {
            let th = th.max(1);
            let mut tg = tg.max(1);
            if th > 1 && tg >= th {
                tg = th - 1;
            }
            (th, tg)
        }
        (Some(p), Some(th), None) => p.effective_limits(None, th, base_target),
        (None, Some(th), None) => {
            let th = th.max(1);
            let mut tg = base_target.max(1);
            if th > 1 && tg >= th {
                tg = th - 1;
            }
            (th, tg)
        }
        (_, None, Some(tg)) => (base_threshold.max(1), tg.max(1)),
        (Some(p), None, None) => p.effective_limits(None, base_threshold, base_target),
        (None, None, None) => (base_threshold.max(1), base_target.max(1)),
    }
}

fn build_hook_runner(hooks_dirs: &[PathBuf]) -> HookRunner {
    if hooks_dirs.is_empty() {
        return HookRunner::from_config(&HookDiscoveryConfig::from_env());
    }
    let mut merged = DiscoveredHooks::default();
    for dir in hooks_dirs {
        let discovered = discover_hooks(&HookDiscoveryConfig::default().with_config_dir(dir));
        merged.pre_compact.extend(discovered.pre_compact);
        merged.pre_evict.extend(discovered.pre_evict);
        merged.post_compact.extend(discovered.post_compact);
        merged.warnings.extend(discovered.warnings);
    }
    merged
        .pre_compact
        .sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.command.cmp(&b.command)));
    merged
        .pre_evict
        .sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.command.cmp(&b.command)));
    merged
        .post_compact
        .sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.command.cmp(&b.command)));
    HookRunner::new(merged)
}

fn resolve_profile_input(
    raw: Option<Value>,
    default_profile: Option<BuiltinProfile>,
) -> Result<Option<CompactionProfile>, String> {
    match raw {
        None | Some(Value::Null) => Ok(default_profile.map(BuiltinProfile::into_profile)),
        Some(Value::String(name)) => {
            let trimmed = name.trim();
            if trimmed.is_empty() {
                return Ok(default_profile.map(BuiltinProfile::into_profile));
            }
            CompactionProfile::builtin(trimmed)
                .ok_or_else(|| {
                    format!(
                        "unknown profile '{trimmed}'; expected one of: inbox, orchestrator, worker"
                    )
                })
                .map(Some)
        }
        Some(obj @ Value::Object(_)) => {
            let profile: CompactionProfile = serde_json::from_value(obj)
                .map_err(|e| format!("invalid custom profile object: {e}"))?;
            profile.validate()?;
            Ok(Some(profile))
        }
        Some(_) => Err("invalid 'profile': expected profile name string or object".to_owned()),
    }
}

fn parse_provider(raw: Option<&str>) -> Result<ProviderKind, String> {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(ProviderKind::Generic);
    };
    match s.to_ascii_lowercase().as_str() {
        "anthropic" | "claude" => Ok(ProviderKind::Claude),
        "openai" | "codex" => Ok(ProviderKind::Codex),
        "gemini" => Ok(ProviderKind::Gemini),
        "opencode" => Ok(ProviderKind::Opencode),
        "grok" => Ok(ProviderKind::Grok),
        "kimi" => Ok(ProviderKind::Kimi),
        "pi" => Ok(ProviderKind::Pi),
        "zcode" => Ok(ProviderKind::Zcode),
        "generic" => Ok(ProviderKind::Generic),
        other => Err(format!(
            "unknown provider '{other}'; expected one of: {}",
            SUPPORTED_PROVIDERS.join(", ")
        )),
    }
}

fn parse_compaction_level(raw: &str) -> Result<CompactionLevel, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "l1" | "light" => Ok(CompactionLevel::Light),
        "l2" | "balanced" => Ok(CompactionLevel::Balanced),
        "l3" | "aggressive" => Ok(CompactionLevel::Aggressive),
        "razor" => Ok(CompactionLevel::Razor),
        other => Err(format!(
            "unknown level '{other}'; expected one of: l1, l2, l3, light, balanced, aggressive, razor"
        )),
    }
}

fn jsonrpc_ok(id: Value, result: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result,
    })
}

fn jsonrpc_error(id: Value, code: i64, message: impl Into<String>, data: Option<Value>) -> Value {
    let mut err = Map::new();
    err.insert("code".to_owned(), Value::Number(code.into()));
    err.insert("message".to_owned(), Value::String(message.into()));
    if let Some(d) = data {
        err.insert("data".to_owned(), d);
    }
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": Value::Object(err),
    })
}

fn tool_ok_result(structured: Value) -> Value {
    let text = serde_json::to_string(&structured).unwrap_or_else(|_| "{}".to_owned());
    json!({
        "content": [{ "type": "text", "text": text }],
        "structuredContent": structured,
        "isError": false,
    })
}

fn tool_error_result(message: impl Into<String>) -> Value {
    let msg = message.into();
    json!({
        "content": [{ "type": "text", "text": msg }],
        "isError": true,
    })
}

fn skill_input_schema() -> Value {
    json!({
        "oneOf": [
            { "type": "string", "minLength": 1 },
            {
                "type": "object",
                "additionalProperties": false,
                "required": ["name", "path"],
                "properties": {
                    "name": { "type": "string", "minLength": 1 },
                    "path": { "type": "string", "minLength": 1 }
                }
            }
        ]
    })
}

/// Returns the MCP `tools/list` definitions with Draft 2020-12 `inputSchema` objects.
pub fn tool_definitions() -> Value {
    let skill_schema = skill_input_schema();
    let compact_messages = json!({
        "name": "compact_messages",
        "description": "Compact a conversation message array using the v2 Rust Compactor facade with optional role profile, compaction level, budget tier, keyed live-state superseding, and hook discovery.",
        "inputSchema": {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "required": ["messages"],
            "additionalProperties": false,
            "properties": {
                "messages": {
                    "type": "array",
                    "description": "Conversation messages as JSON objects.",
                    "items": { "type": "object" }
                },
                "profile": {
                    "description": "Built-in profile name ('inbox', 'orchestrator', 'worker') or a CompactionProfileV1 object.",
                    "oneOf": [
                        { "type": "string", "enum": ["inbox", "orchestrator", "worker"] },
                        { "type": "object" }
                    ]
                },
                "level": {
                    "type": "string",
                    "enum": ["l1", "l2", "l3", "light", "balanced", "aggressive", "razor"]
                },
                "provider": {
                    "type": "string",
                    "enum": SUPPORTED_PROVIDERS
                },
                "model": { "type": "string" },
                "session_id": { "type": "string" },
                "trigger": {
                    "type": "string",
                    "enum": ["periodic", "auto", "manual", "overflow"]
                },
                "tokens_before": { "type": "integer", "minimum": 0 },
                "threshold_tokens": { "type": "integer", "minimum": 1 },
                "target_tokens": { "type": "integer", "minimum": 1 },
                "budget_tier": {
                    "type": "string",
                    "enum": ["small", "medium", "frontier"]
                },
                "supersede_live_state": { "type": "boolean" },
                "state_key_override": { "type": "string" },
                "discover_hooks": { "type": "boolean", "default": false },
                "rehydrate_budget_tokens": { "type": "integer", "minimum": 0 },
                "active_skills": {
                    "type": "array",
                    "items": skill_schema.clone(),
                    "default": []
                }
            }
        }
    });
    let supersede_live_state = json!({
        "name": "supersede_live_state",
        "description": "Run deterministic keyed live-state superseding without full compaction, scoring, or hooks.",
        "inputSchema": {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "required": ["messages"],
            "additionalProperties": false,
            "properties": {
                "messages": {
                    "type": "array",
                    "items": { "type": "object" }
                },
                "state_key_override": { "type": "string" },
                "protected_indices": {
                    "type": "array",
                    "items": { "type": "integer", "minimum": 0 },
                    "default": []
                }
            }
        }
    });
    let list_profiles = json!({
        "name": "list_profiles",
        "description": "List built-in compaction profiles (inbox, orchestrator, worker) and BudgetTier defaults (small, medium, frontier).",
        "inputSchema": {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "additionalProperties": false,
            "properties": {}
        }
    });
    let inspect_hooks = json!({
        "name": "inspect_hooks",
        "description": "Read-only discovery and inspection of configured PreCompact, PreEvict, and PostCompact hooks along with schema paths and version.",
        "inputSchema": {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "hooks_dir": { "type": "string" },
                "hooks_dirs": {
                    "type": "array",
                    "items": { "type": "string" },
                    "default": []
                }
            }
        }
    });
    let rehydrate_skills = json!({
        "name": "rehydrate_skills",
        "description": "Build deterministic post-compact skill rehydration blocks from requested skill refs or directories.",
        "inputSchema": {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "skills": {
                    "type": "array",
                    "items": skill_schema,
                    "default": []
                },
                "skills_dirs": {
                    "type": "array",
                    "items": { "type": "string" },
                    "default": []
                },
                "budget_tokens": { "type": "integer", "minimum": 0 },
                "state_context": {},
                "live_state": { "type": "object" }
            }
        }
    });

    let pin_context = json!({
        "name": "pin_context",
        "description": "Create or update a persistent global or thread pinned context entry. Executes with 'agent' actor privileges (cannot claim 'user'/'system' to bypass locked entries). File-backed source_path values are confined to configured --context-dir roots.",
        "inputSchema": {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "required": ["key", "scope"],
            "additionalProperties": false,
            "properties": {
                "key": { "type": "string", "minLength": 1, "maxLength": 128 },
                "scope": { "type": "string", "enum": ["global", "thread"] },
                "thread_id": { "type": "string" },
                "kind": { "type": "string", "enum": ["directive", "memory", "constraint", "custom"] },
                "title": { "type": "string" },
                "content": { "type": "string" },
                "source_path": { "type": "string" },
                "inject_mode": { "type": "string", "enum": ["every_turn", "on_compaction"] },
                "priority": { "type": "integer" },
                "actor": { "type": "string", "enum": ["agent"] },
                "locked": { "type": "boolean" },
                "enabled": { "type": "boolean" },
                "tags": {
                    "type": "array",
                    "items": { "type": "string" },
                    "default": []
                },
                "force": { "type": "boolean" },
                "state_dir": { "type": "string" }
            }
        }
    });
    let unpin_context = json!({
        "name": "unpin_context",
        "description": "Remove a persistent global or thread pinned context entry by key. Executes with 'agent' actor privileges and enforces lock rules.",
        "inputSchema": {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "required": ["key", "scope"],
            "additionalProperties": false,
            "properties": {
                "key": { "type": "string", "minLength": 1, "maxLength": 128 },
                "scope": { "type": "string", "enum": ["global", "thread"] },
                "thread_id": { "type": "string" },
                "actor": { "type": "string", "enum": ["agent"] },
                "state_dir": { "type": "string" }
            }
        }
    });
    let list_pinned_context = json!({
        "name": "list_pinned_context",
        "description": "List persisted global and/or thread pinned context entries sorted by priority desc, scope asc, key asc.",
        "inputSchema": {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "thread_id": { "type": "string" },
                "scope": { "type": "string", "enum": ["global", "thread", "all"] },
                "include_disabled": { "type": "boolean", "default": false },
                "state_dir": { "type": "string" }
            }
        }
    });
    let show_pinned_context = json!({
        "name": "show_pinned_context",
        "description": "Return the full pinned-context/v1 snapshot including resolved entries and dynamic ui_component payload.",
        "inputSchema": {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "thread_id": { "type": "string" },
                "include_disabled": { "type": "boolean", "default": false },
                "include_rendered": { "type": "boolean", "default": false },
                "state_dir": { "type": "string" }
            }
        }
    });

    Value::Array(vec![
        compact_messages,
        supersede_live_state,
        list_profiles,
        inspect_hooks,
        rehydrate_skills,
        pin_context,
        unpin_context,
        list_pinned_context,
        show_pinned_context,
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn initialize_negotiates_version_and_reports_tools_capability() {
        let server = McpServer::new(McpServerConfig::default());
        let resp = server
            .handle_raw_line(
                r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05"}}"#,
            )
            .expect("response");
        assert_eq!(resp["result"]["protocolVersion"], "2024-11-05");
        assert_eq!(resp["result"]["capabilities"]["tools"], json!({}));
        assert_eq!(resp["result"]["serverInfo"]["name"], "agent-compaction");
    }

    #[test]
    fn notification_returns_no_response() {
        let server = McpServer::new(McpServerConfig::default());
        assert!(
            server
                .handle_raw_line(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#)
                .is_none()
        );
    }

    #[test]
    fn invalid_json_and_unknown_method_return_jsonrpc_errors() {
        let server = McpServer::new(McpServerConfig::default());
        let parse_err = server.handle_raw_line("{not valid json").expect("error");
        assert_eq!(parse_err["error"]["code"], JSONRPC_PARSE_ERROR);

        let method_err = server
            .handle_raw_line(r#"{"jsonrpc":"2.0","id":9,"method":"does/not_exist"}"#)
            .expect("error");
        assert_eq!(method_err["id"], 9);
        assert_eq!(method_err["error"]["code"], JSONRPC_METHOD_NOT_FOUND);
    }

    #[test]
    fn unknown_tool_returns_is_error_true() {
        let server = McpServer::new(McpServerConfig::default());
        let resp = server
            .handle_raw_line(
                r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"nope","arguments":{}}}"#,
            )
            .expect("response");
        assert_eq!(resp["result"]["isError"], true);
    }

    #[test]
    fn invalid_compact_messages_arguments_return_is_error() {
        let server = McpServer::new(McpServerConfig::default());
        let resp = server
            .handle_raw_line(
                r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"compact_messages","arguments":{"provider":"unknown_vendor","messages":[]}}}"#,
            )
            .expect("response");
        assert_eq!(resp["result"]["isError"], true);
    }

    #[test]
    fn resolve_effective_limits_honours_threshold_and_target() {
        // threshold_tokens alone without profile clamps default target (240_000) below threshold.
        assert_eq!(
            resolve_effective_limits(None, None, Some(500), None),
            (500, 499)
        );
        // target_tokens alone without profile honours target_tokens.
        assert_eq!(
            resolve_effective_limits(None, None, None, Some(1_200)),
            (400_000, 1_200)
        );
        // Both supplied: honours both when target < threshold.
        assert_eq!(
            resolve_effective_limits(None, None, Some(1_000), Some(400)),
            (1_000, 400)
        );
        // Both supplied with target >= threshold: clamps target below threshold.
        assert_eq!(
            resolve_effective_limits(None, None, Some(1_000), Some(1_200)),
            (1_000, 999)
        );
        // With inbox profile and threshold_tokens alone: effective_limits clamps target below threshold.
        let inbox = BuiltinProfile::Inbox.into_profile();
        assert_eq!(
            resolve_effective_limits(Some(&inbox), None, Some(800), None),
            (800, 799)
        );
        // With inbox profile and both supplied: honours caller's explicit limits.
        assert_eq!(
            resolve_effective_limits(Some(&inbox), None, Some(900), Some(300)),
            (900, 300)
        );
    }

    #[test]
    fn parse_skill_inputs_rejects_nul_traversal_non_skill_and_unconfigured_roots() {
        let err_nul = parse_skill_inputs(vec![SkillInput::Spec("bad\0/SKILL.md".to_owned())], &[])
            .unwrap_err();
        assert!(err_nul.contains("NUL"), "unexpected error: {err_nul}");

        let err_trav =
            parse_skill_inputs(vec![SkillInput::Spec("../escape/SKILL.md".to_owned())], &[])
                .unwrap_err();
        assert!(err_trav.contains(".."), "unexpected error: {err_trav}");

        let err_name =
            parse_skill_inputs(vec![SkillInput::Spec("/etc/passwd".to_owned())], &[]).unwrap_err();
        assert!(
            err_name.contains("SKILL.md"),
            "unexpected error: {err_name}"
        );

        let err_unconf = parse_skill_inputs(
            vec![SkillInput::Spec("/some/skill/SKILL.md".to_owned())],
            &[],
        )
        .unwrap_err();
        assert!(
            err_unconf.contains("no server --skills-dir"),
            "unexpected error: {err_unconf}"
        );
    }
}
