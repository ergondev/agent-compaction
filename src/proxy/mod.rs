pub mod http;
pub mod prefix_cache;

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::fs;
use std::io::{self, BufReader, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use rustls::ClientConfig;
use serde_json::Value;

use crate::adapters::{WireFormat, detect_format, resolve_adapter};
use crate::config::{BUDGET_TIER_WINDOW_TARGET_PCT, BUDGET_TIER_WINDOW_THRESHOLD_PCT, BudgetTier};
use crate::engine::{
    CompactionEngine, CompactionError, CompactionPlan, CompactionRequest, CompactionResult,
    CompactionStrategy, DeterministicOverflowFallback, StrategyOutput,
};
use crate::hooks::{CompactionTrigger, HookDiscoveryConfig, HookRunner, ProviderKind, SkillRef};
use crate::pinned_context::{
    PinnedContextEntry, PinnedContextInjectMode, PinnedContextStore,
    inject_and_protect_pinned_context,
};
use crate::profiles::CompactionProfile;
use crate::reload::StateStore;
use crate::scoring::{SalienceCompactionStrategy, ScorerConfig};
use crate::telemetry::TelemetrySink;

pub use http::{
    DEFAULT_MAX_COMPACT_BYTES, MAX_SSE_PEEK_BYTES, UpstreamStream, UpstreamUrl,
    build_tls_client_config, is_overflow_error, is_overflow_message, parse_overflow_context_window,
    parse_overflow_prompt_tokens,
};
pub use prefix_cache::{PrefixCache, PrefixSnapshot, fingerprint_messages};

/// Default token threshold at which the proxy triggers automatic compaction.
pub const DEFAULT_THRESHOLD_TOKENS: u64 = 400_000;

/// Default post-compaction target token budget.
pub const DEFAULT_TARGET_TOKENS: u64 = 240_000;

/// Default bounded inline wait ceiling in milliseconds before failing open or
/// invoking in-process deterministic fallback on oversized payloads.
pub const DEFAULT_INLINE_WAIT_MS: u64 = 6_000;

/// Minimum allowed context-window token count for `--model-context-window`.
pub const MIN_MODEL_CONTEXT_WINDOW_TOKENS: u64 = 1_024;

/// Environment variable supplying comma-separated `<model>=<tokens>` context windows.
pub const ENV_AGENT_COMPACTION_MODEL_CONTEXT_WINDOWS: &str =
    "AGENT_COMPACTION_MODEL_CONTEXT_WINDOWS";

/// Environment variable selecting the proxy compaction mode (`proactive`, `overflow-only`, `passthrough`).
pub const ENV_AGENT_COMPACTION_PROXY_MODE: &str = "AGENT_COMPACTION_PROXY_MODE";

/// Operating mode controlling when the proxy inspects and rewrites requests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum ProxyMode {
    /// Splice cached compacted prefixes, compact proactively above threshold, and retry on overflow.
    #[default]
    Proactive,
    /// Forward normal turns untouched (keeping prompt caches hot) and compact only on upstream overflow.
    OverflowOnly,
    /// Forward HTTP requests and responses transparently without compaction or overflow retry.
    Passthrough,
}

impl ProxyMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Proactive => "proactive",
            Self::OverflowOnly => "overflow-only",
            Self::Passthrough => "passthrough",
        }
    }
}

impl fmt::Display for ProxyMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ProxyMode {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "proactive" => Ok(Self::Proactive),
            "overflow-only" | "overflow_only" => Ok(Self::OverflowOnly),
            "passthrough" => Ok(Self::Passthrough),
            other => Err(format!(
                "invalid proxy mode '{other}'; expected one of: proactive, overflow-only, passthrough"
            )),
        }
    }
}

static PORT_FILE_SEQ: AtomicU64 = AtomicU64::new(1);

/// Factory creating a primary `CompactionStrategy` per compaction attempt.
pub type StrategyFactory = Arc<dyn Fn() -> Box<dyn CompactionStrategy> + Send + Sync>;

/// Prefix-based upstream routing rule (`--route <prefix>=<upstream_url>`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RouteRule {
    pub prefix: String,
    pub upstream: UpstreamUrl,
}

impl RouteRule {
    /// Parses `<prefix>=<upstream_url>`, normalizing trailing slashes on `prefix`.
    pub fn parse(raw: &str) -> Result<Self, String> {
        let Some((raw_prefix, raw_url)) = raw.split_once('=') else {
            return Err(format!(
                "invalid --route '{raw}': expected '<prefix>=<upstream_url>'"
            ));
        };
        let trimmed_prefix = raw_prefix.trim();
        if !trimmed_prefix.starts_with('/') {
            return Err(format!(
                "invalid --route prefix '{trimmed_prefix}': prefix must start with '/'"
            ));
        }
        let normalized = trimmed_prefix.trim_end_matches('/');
        let prefix = if normalized.is_empty() {
            "/".to_owned()
        } else {
            normalized.to_owned()
        };
        let upstream = UpstreamUrl::parse(raw_url.trim())
            .map_err(|e| format!("invalid --route upstream in '{raw}': {e}"))?;
        Ok(Self { prefix, upstream })
    }

    /// Matches `target` against `self.prefix` (exact prefix, or followed by `/` or `?`).
    /// Returns the forwarded target with `self.prefix` stripped (retaining leading `/` and query).
    pub fn match_target(&self, target: &str) -> Option<String> {
        let (path, query) = match target.find('?') {
            Some(idx) => (&target[..idx], &target[idx..]),
            None => (target, ""),
        };

        if self.prefix == "/" {
            if path.starts_with('/') {
                return Some(format!("{path}{query}"));
            }
            return None;
        }

        if path == self.prefix {
            return Some(format!("/{query}"));
        }

        if let Some(rest) = path.strip_prefix(&self.prefix)
            && rest.starts_with('/')
        {
            return Some(format!("{rest}{query}"));
        }

        None
    }
}

/// Resolves the best matching upstream and forwarded request target using longest-prefix match,
/// falling back to `default_upstream` when no route matches.
pub fn resolve_route<'a>(
    routes: &'a [RouteRule],
    default_upstream: Option<&'a UpstreamUrl>,
    target: &str,
) -> Option<(&'a UpstreamUrl, String)> {
    let mut best: Option<(usize, &'a UpstreamUrl, String)> = None;
    for rule in routes {
        if let Some(stripped) = rule.match_target(target) {
            let prefix_len = rule.prefix.len();
            if best
                .as_ref()
                .is_none_or(|(best_len, _, _)| prefix_len > *best_len)
            {
                best = Some((prefix_len, &rule.upstream, stripped));
            }
        }
    }
    if let Some((_, upstream, stripped)) = best {
        return Some((upstream, stripped));
    }
    default_upstream.map(|u| (u, target.to_owned()))
}

/// Configuration for the loopback HTTP compaction proxy.
#[derive(Clone)]
pub struct ProxyConfig {
    pub listen: String,
    pub upstream: Option<UpstreamUrl>,
    pub routes: Vec<RouteRule>,
    pub port_file: Option<PathBuf>,
    pub ca_cert: Option<PathBuf>,
    pub scorer_config: Option<ScorerConfig>,
    pub provider: ProviderKind,
    pub mode: ProxyMode,
    pub threshold_tokens: u64,
    pub target_tokens: u64,
    pub budget_tier: Option<BudgetTier>,
    pub threshold_tokens_explicit: bool,
    pub target_tokens_explicit: bool,
    pub model_context_windows: BTreeMap<String, u64>,
    pub inline_wait_ms: u64,
    pub max_compact_bytes: usize,
    pub rehydrate_budget_tokens: Option<u64>,
    pub active_skills: Vec<SkillRef>,
    pub hook_discovery: HookDiscoveryConfig,
    pub telemetry: Option<Arc<TelemetrySink>>,
    pub state_store: Option<StateStore>,
    pub strategy_factory: Option<StrategyFactory>,
    pub profile: Option<CompactionProfile>,
}

impl ProxyConfig {
    pub fn new(listen: impl Into<String>, upstream: UpstreamUrl) -> Self {
        Self {
            listen: listen.into(),
            upstream: Some(upstream),
            routes: Vec::new(),
            port_file: None,
            ca_cert: None,
            scorer_config: None,
            provider: ProviderKind::Generic,
            mode: ProxyMode::Proactive,
            threshold_tokens: DEFAULT_THRESHOLD_TOKENS,
            target_tokens: DEFAULT_TARGET_TOKENS,
            budget_tier: None,
            threshold_tokens_explicit: false,
            target_tokens_explicit: false,
            model_context_windows: BTreeMap::new(),
            inline_wait_ms: DEFAULT_INLINE_WAIT_MS,
            max_compact_bytes: DEFAULT_MAX_COMPACT_BYTES,
            rehydrate_budget_tokens: None,
            active_skills: Vec::new(),
            hook_discovery: HookDiscoveryConfig::default(),
            telemetry: None,
            state_store: None,
            strategy_factory: None,
            profile: None,
        }
    }

    pub fn with_routes(listen: impl Into<String>, routes: Vec<RouteRule>) -> Self {
        Self {
            listen: listen.into(),
            upstream: None,
            routes,
            port_file: None,
            ca_cert: None,
            scorer_config: None,
            provider: ProviderKind::Generic,
            mode: ProxyMode::Proactive,
            threshold_tokens: DEFAULT_THRESHOLD_TOKENS,
            target_tokens: DEFAULT_TARGET_TOKENS,
            budget_tier: None,
            threshold_tokens_explicit: false,
            target_tokens_explicit: false,
            model_context_windows: BTreeMap::new(),
            inline_wait_ms: DEFAULT_INLINE_WAIT_MS,
            max_compact_bytes: DEFAULT_MAX_COMPACT_BYTES,
            rehydrate_budget_tokens: None,
            active_skills: Vec::new(),
            hook_discovery: HookDiscoveryConfig::default(),
            telemetry: None,
            state_store: None,
            strategy_factory: None,
            profile: None,
        }
    }

    /// Computes effective `(threshold_tokens, target_tokens)` for a given resolved model context
    /// window, applying the profile's ratios and hard caps when set (always choosing the tighter limit).
    ///
    /// When `budget_tier` is active, known model context windows cap unset limits to 60% trigger
    /// and 40% target. Without `budget_tier`, legacy 72%/45% window caps are preserved. Explicit
    /// threshold/target overrides are not lowered by window caps.
    pub fn effective_limits_for_request(&self, window: Option<u64>) -> (u64, u64) {
        let (mut threshold, mut target) = match &self.profile {
            Some(profile) => {
                profile.effective_limits(window, self.threshold_tokens, self.target_tokens)
            }
            None => (self.threshold_tokens, self.target_tokens),
        };
        if let Some(window) = window {
            let (threshold_pct, target_pct) = if self.budget_tier.is_some() {
                (
                    BUDGET_TIER_WINDOW_THRESHOLD_PCT,
                    BUDGET_TIER_WINDOW_TARGET_PCT,
                )
            } else {
                (72, 45)
            };
            if !self.threshold_tokens_explicit {
                threshold = threshold.min(window.saturating_mul(threshold_pct) / 100);
            }
            if !self.target_tokens_explicit {
                target = target.min(window.saturating_mul(target_pct) / 100);
            }
        }
        threshold = threshold.max(1);
        target = target.max(1);
        if threshold > 1 && target >= threshold {
            target = threshold - 1;
        }
        (threshold, target)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.upstream.is_none() && self.routes.is_empty() {
            return Err(
                "proxy requires at least one upstream: pass --upstream or at least one --route"
                    .to_owned(),
            );
        }
        Ok(())
    }

    fn needs_tls(&self) -> bool {
        self.ca_cert.is_some()
            || self.upstream.as_ref().is_some_and(|u| u.tls)
            || self.routes.iter().any(|r| r.upstream.tls)
            || self.scorer_config.as_ref().is_some_and(|s| {
                s.ca_cert.is_some()
                    || s.scorer_url
                        .as_deref()
                        .is_some_and(|u| u.starts_with("https://"))
                    || s.scorer_fallback_url
                        .as_deref()
                        .is_some_and(|u| u.starts_with("https://"))
            })
    }
}

/// Live atomic counters exposed by a running proxy instance.
#[derive(Debug, Default)]
pub struct ProxyStats {
    pub requests_total: AtomicU64,
    pub compactions_triggered: AtomicU64,
    pub compactions_applied: AtomicU64,
    pub prefix_cache_hits: AtomicU64,
    pub inline_wait_timeouts: AtomicU64,
    pub inline_wait_fallback_compactions: AtomicU64,
    pub overflow_retries: AtomicU64,
    pub sse_overflow_retries: AtomicU64,
    pub websocket_rejections: AtomicU64,
}

/// Snapshot of `ProxyStats` counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProxyStatsSnapshot {
    pub requests_total: u64,
    pub compactions_triggered: u64,
    pub compactions_applied: u64,
    pub prefix_cache_hits: u64,
    pub inline_wait_timeouts: u64,
    pub inline_wait_fallback_compactions: u64,
    pub overflow_retries: u64,
    pub sse_overflow_retries: u64,
    pub websocket_rejections: u64,
}

impl ProxyStats {
    pub fn snapshot(&self) -> ProxyStatsSnapshot {
        ProxyStatsSnapshot {
            requests_total: self.requests_total.load(Ordering::Relaxed),
            compactions_triggered: self.compactions_triggered.load(Ordering::Relaxed),
            compactions_applied: self.compactions_applied.load(Ordering::Relaxed),
            prefix_cache_hits: self.prefix_cache_hits.load(Ordering::Relaxed),
            inline_wait_timeouts: self.inline_wait_timeouts.load(Ordering::Relaxed),
            inline_wait_fallback_compactions: self
                .inline_wait_fallback_compactions
                .load(Ordering::Relaxed),
            overflow_retries: self.overflow_retries.load(Ordering::Relaxed),
            sse_overflow_retries: self.sse_overflow_retries.load(Ordering::Relaxed),
            websocket_rejections: self.websocket_rejections.load(Ordering::Relaxed),
        }
    }
}

struct ProxyState {
    config: ProxyConfig,
    tls_config: Option<Arc<ClientConfig>>,
    prefix_cache: Mutex<PrefixCache>,
    learned_context_windows: Mutex<HashMap<String, u64>>,
    max_succeeded_prompt_tokens: Mutex<HashMap<String, u64>>,
    stats: ProxyStats,
}

fn normalize_model_key(model: &str) -> String {
    model.trim().to_ascii_lowercase()
}

/// Built-in fallback context windows for known models when `--model-context-window` is not
/// explicitly configured and no runtime overflow window has been learned yet.
///
/// Always lowest precedence in `resolve_model_context_window`: any explicit exact, learned exact,
/// explicit stripped, learned stripped, or explicit wildcard `*` entry overrides this fallback.
fn builtin_model_context_window(model: &str) -> Option<u64> {
    let normalized = normalize_model_key(model);
    let candidate = match normalized.split_once('/') {
        Some((_, stripped)) if !stripped.trim().is_empty() => stripped.trim(),
        _ => normalized.as_str(),
    };
    match candidate {
        "gpt-6.3-astra" | "gpt-6.2-astra" | "gpt-6.2-sol" | "gpt-6.1-terra" | "gpt-6-luna" => {
            Some(272_000)
        }
        _ => None,
    }
}

fn resolve_model_context_window(state: &ProxyState, model: &str) -> Option<u64> {
    let normalized = normalize_model_key(model);
    if normalized.is_empty() {
        return state.config.model_context_windows.get("*").copied();
    }

    // 1. Exact match in configured map.
    if let Some(&window) = state.config.model_context_windows.get(&normalized) {
        return Some(window);
    }

    // 2. Exact match in learned map.
    {
        let learned = state
            .learned_context_windows
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(&window) = learned.get(&normalized) {
            return Some(window);
        }

        // 3. Stripped `provider/` prefix in configured then learned maps.
        if let Some((_, stripped)) = normalized.split_once('/') {
            let stripped = stripped.trim();
            if !stripped.is_empty() {
                if let Some(&window) = state.config.model_context_windows.get(stripped) {
                    return Some(window);
                }
                if let Some(&window) = learned.get(stripped) {
                    return Some(window);
                }
            }
        }
    }

    // 4. Wildcard `*` entry in configured map.
    if let Some(&window) = state.config.model_context_windows.get("*") {
        return Some(window);
    }

    // 5. Built-in known-model context window fallback (lowest precedence).
    builtin_model_context_window(&normalized)
}

fn record_succeeded_prompt_tokens(state: &ProxyState, model: &str, tokens: u64) {
    if tokens == 0 {
        return;
    }
    let normalized = normalize_model_key(model);
    if normalized.is_empty() || normalized == "unknown" {
        return;
    }
    let mut floors = state
        .max_succeeded_prompt_tokens
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let entry = floors.entry(normalized.clone()).or_insert(0);
    if tokens > *entry {
        *entry = tokens;
    }
    if let Some((_, stripped)) = normalized.split_once('/') {
        let stripped = stripped.trim();
        if !stripped.is_empty() {
            let entry = floors.entry(stripped.to_owned()).or_insert(0);
            if tokens > *entry {
                *entry = tokens;
            }
        }
    }
}

fn get_max_succeeded_prompt_tokens(state: &ProxyState, model: &str) -> Option<u64> {
    let normalized = normalize_model_key(model);
    if normalized.is_empty() || normalized == "unknown" {
        return None;
    }
    let floors = state
        .max_succeeded_prompt_tokens
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if let Some(&floor) = floors.get(&normalized) {
        return Some(floor);
    }
    if let Some((_, stripped)) = normalized.split_once('/') {
        let stripped = stripped.trim();
        if !stripped.is_empty() {
            return floors.get(stripped).copied();
        }
    }
    None
}

fn learn_model_context_window(state: &ProxyState, model: &str, window: u64) {
    let normalized = normalize_model_key(model);
    if normalized.is_empty() || normalized == "unknown" {
        return;
    }
    // Never shrink an unconfigured model below a prompt size that already succeeded.
    if let Some(floor) = get_max_succeeded_prompt_tokens(state, model)
        && window < floor
    {
        return;
    }
    let mut learned = state
        .learned_context_windows
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    learned.insert(normalized.clone(), window);
    if let Some((_, stripped)) = normalized.split_once('/') {
        let stripped = stripped.trim();
        if !stripped.is_empty() {
            learned.insert(stripped.to_owned(), window);
        }
    }
}

fn resolve_proactive_limits(state: &ProxyState, model: &str) -> (u64, u64) {
    let window = resolve_model_context_window(state, model);
    state.config.effective_limits_for_request(window)
}

/// Handle to a background loopback proxy server (primarily for embedding and integration tests).
pub struct ProxyHandle {
    local_addr: SocketAddr,
    shutdown: Arc<AtomicBool>,
    state: Arc<ProxyState>,
    accept_thread: Option<JoinHandle<()>>,
}

impl ProxyHandle {
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    pub fn stats(&self) -> ProxyStatsSnapshot {
        self.state.stats.snapshot()
    }

    pub fn shutdown(mut self) {
        self.stop_inner();
    }

    fn stop_inner(&mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        // Wake up the accept loop immediately.
        let _ = TcpStream::connect(self.local_addr);
        if let Some(handle) = self.accept_thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for ProxyHandle {
    fn drop(&mut self) {
        self.stop_inner();
    }
}

/// Generic loopback HTTP compaction proxy server.
pub struct ProxyServer;

impl ProxyServer {
    /// Binds the listener and spawns the accept loop on a background thread.
    pub fn start(config: ProxyConfig) -> io::Result<ProxyHandle> {
        let (listener, local_addr, state) = prepare_listener_and_state(config)?;
        let shutdown = Arc::new(AtomicBool::new(false));

        let accept_shutdown = Arc::clone(&shutdown);
        let accept_state = Arc::clone(&state);
        let accept_thread = thread::spawn(move || {
            run_accept_loop(listener, accept_state, accept_shutdown);
        });

        Ok(ProxyHandle {
            local_addr,
            shutdown,
            state,
            accept_thread: Some(accept_thread),
        })
    }

    /// Binds and serves blocking on the current thread until the listener fails.
    pub fn serve(config: ProxyConfig) -> io::Result<()> {
        let (listener, local_addr, state) = prepare_listener_and_state(config)?;
        if let Some(upstream) = &state.config.upstream {
            eprintln!(
                "agent-compaction proxy listening on http://{local_addr} -> {} ({} route(s))",
                upstream.display_base(),
                state.config.routes.len()
            );
        } else {
            eprintln!(
                "agent-compaction proxy listening on http://{local_addr} ({} route(s))",
                state.config.routes.len()
            );
        }
        let shutdown = Arc::new(AtomicBool::new(false));
        run_accept_loop(listener, state, shutdown);
        Ok(())
    }
}

fn prepare_listener_and_state(
    config: ProxyConfig,
) -> io::Result<(TcpListener, SocketAddr, Arc<ProxyState>)> {
    config
        .validate()
        .map_err(|msg| io::Error::new(io::ErrorKind::InvalidInput, msg))?;

    let tls_config = if config.needs_tls() {
        let ca_path = config.ca_cert.as_deref().or_else(|| {
            config
                .scorer_config
                .as_ref()
                .and_then(|s| s.ca_cert.as_deref())
        });
        let cfg = build_tls_client_config(ca_path)
            .map_err(|msg| io::Error::new(io::ErrorKind::InvalidInput, msg))?;
        Some(cfg)
    } else {
        None
    };

    let listener = TcpListener::bind(&config.listen)?;
    let local_addr = listener.local_addr()?;

    if let Some(port_file) = &config.port_file {
        write_port_file_atomic(port_file, local_addr.port())?;
    }

    let state = Arc::new(ProxyState {
        config,
        tls_config,
        prefix_cache: Mutex::new(PrefixCache::default()),
        learned_context_windows: Mutex::new(HashMap::new()),
        max_succeeded_prompt_tokens: Mutex::new(HashMap::new()),
        stats: ProxyStats::default(),
    });

    Ok((listener, local_addr, state))
}

fn write_port_file_atomic(port_file: &Path, port: u16) -> io::Result<()> {
    let parent = port_file.parent().filter(|p| !p.as_os_str().is_empty());
    if let Some(dir) = parent {
        fs::create_dir_all(dir)?;
    }
    let file_name = port_file
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("port");
    let seq = PORT_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!(".{file_name}.tmp.{}.{seq}", std::process::id());
    let tmp_path = match parent {
        Some(dir) => dir.join(tmp_name),
        None => PathBuf::from(tmp_name),
    };

    let result = (|| -> io::Result<()> {
        let mut file = fs::File::create(&tmp_path)?;
        writeln!(file, "{port}")?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp_path, port_file)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    result
}

fn run_accept_loop(listener: TcpListener, state: Arc<ProxyState>, shutdown: Arc<AtomicBool>) {
    for incoming in listener.incoming() {
        if shutdown.load(Ordering::SeqCst) {
            break;
        }
        match incoming {
            Ok(stream) => {
                if shutdown.load(Ordering::SeqCst) {
                    break;
                }
                let conn_state = Arc::clone(&state);
                thread::spawn(move || {
                    handle_connection(stream, conn_state);
                });
            }
            Err(_) => {
                if shutdown.load(Ordering::SeqCst) {
                    break;
                }
            }
        }
    }
}

struct ParsedWireContext {
    format: WireFormat,
    provider: ProviderKind,
    model: String,
    session_id: String,
    envelope: Value,
    overhead_tokens: u64,
    original_messages: Vec<Value>,
    working_messages: Vec<Value>,
    active_skills: Vec<SkillRef>,
    pinned_every_turn: Vec<PinnedContextEntry>,
    pinned_all_effective: Vec<PinnedContextEntry>,
}

fn handle_connection(mut client: TcpStream, state: Arc<ProxyState>) {
    let _ = client.set_nodelay(true);
    let mut reader = BufReader::new(match client.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    });

    let req = match http::read_http_request(&mut reader, state.config.max_compact_bytes) {
        Ok(Some(r)) => r,
        Ok(None) => return,
        Err(err) => {
            http::write_proxy_error(
                &mut client,
                400,
                "Bad Request",
                &format!("failed to read HTTP request: {err}"),
            );
            return;
        }
    };

    state.stats.requests_total.fetch_add(1, Ordering::Relaxed);

    // 0. Reject WebSocket upgrades immediately with 426 Upgrade Required.
    if req.is_websocket_upgrade() {
        state
            .stats
            .websocket_rejections
            .fetch_add(1, Ordering::Relaxed);
        http::write_websocket_426(&mut client);
        return;
    }

    // 0b. Resolve target upstream via longest-prefix --route matching or default --upstream.
    let Some((upstream, forward_target)) = resolve_route(
        &state.config.routes,
        state.config.upstream.as_ref(),
        &req.target,
    ) else {
        http::write_proxy_error(
            &mut client,
            404,
            "Not Found",
            &format!("no upstream route matched '{}'", req.target),
        );
        return;
    };

    let mut forward_body = req.body.clone();
    let mode = state.config.mode;
    let mut wire_ctx = if mode == ProxyMode::Passthrough {
        None
    } else {
        inspect_wire_request(&req, &state)
    };
    let mut sent_prompt_tokens: u64 = 0;

    if let Some(ctx) = wire_ctx.as_mut() {
        if mode == ProxyMode::Proactive {
            // 0c. Inject active EveryTurn pinned context entries (in-place update/dedup).
            // Gated to Proactive so OverflowOnly normal turns remain byte-for-byte untouched
            // and preserve provider prompt caches; OverflowOnly overflow recovery still injects
            // `ctx.pinned_all_effective`.
            if !ctx.pinned_every_turn.is_empty() {
                let resolved: Vec<_> = ctx
                    .pinned_every_turn
                    .iter()
                    .map(crate::pinned_context::resolve_entry)
                    .collect();
                let (updated_msgs, _protected) =
                    inject_and_protect_pinned_context(&ctx.working_messages, &resolved);
                ctx.working_messages = updated_msgs;
                let adapter = resolve_adapter(ctx.format, ctx.provider, &ctx.envelope);
                if let Ok(encoded) =
                    adapter.encode_payload(ctx.envelope.clone(), ctx.working_messages.clone())
                    && let Ok(bytes) = serde_json::to_vec(&encoded)
                {
                    forward_body = bytes;
                }
            }

            // 1. Prefix-cache splicing before checking threshold.
            let spliced_opt = {
                let cache = state.prefix_cache.lock().unwrap_or_else(|e| e.into_inner());
                cache.try_splice(&ctx.session_id, ctx.format, &ctx.original_messages)
            };

            if let Some(spliced) = spliced_opt {
                state
                    .stats
                    .prefix_cache_hits
                    .fetch_add(1, Ordering::Relaxed);
                ctx.working_messages = spliced;
                let adapter = resolve_adapter(ctx.format, ctx.provider, &ctx.envelope);
                if let Ok(encoded) =
                    adapter.encode_payload(ctx.envelope.clone(), ctx.working_messages.clone())
                    && let Ok(bytes) = serde_json::to_vec(&encoded)
                {
                    forward_body = bytes;
                }
            }

            // 2. Threshold-triggered compaction with bounded inline wait ceiling.
            let adapter = resolve_adapter(ctx.format, ctx.provider, &ctx.envelope);
            let estimated_tokens = ctx
                .overhead_tokens
                .saturating_add(adapter.estimate_tokens(&ctx.working_messages));
            sent_prompt_tokens = estimated_tokens;

            let (effective_threshold, effective_target_total) =
                resolve_proactive_limits(&state, &ctx.model);
            if estimated_tokens > effective_threshold {
                state
                    .stats
                    .compactions_triggered
                    .fetch_add(1, Ordering::Relaxed);
                let effective_target = effective_target_total
                    .saturating_sub(ctx.overhead_tokens)
                    .max(1);

                let (result_opt, used_sync_fallback) = match run_compaction_bounded(
                    &state,
                    ctx,
                    CompactionTrigger::Auto,
                    estimated_tokens,
                    effective_target,
                    false,
                ) {
                    Some(result) => (Some(result), false),
                    None => {
                        state
                            .stats
                            .inline_wait_timeouts
                            .fetch_add(1, Ordering::Relaxed);
                        let resolved_window = resolve_model_context_window(&state, &ctx.model);
                        let floor =
                            get_max_succeeded_prompt_tokens(&state, &ctx.model).unwrap_or(0);
                        let must_compact_before_forward = resolved_window
                            .is_some_and(|w| estimated_tokens >= w)
                            || (resolved_window.is_none()
                                && estimated_tokens >= DEFAULT_THRESHOLD_TOKENS
                                && estimated_tokens > floor);
                        if must_compact_before_forward {
                            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                run_deterministic_fallback_sync(
                                    &state,
                                    ctx,
                                    CompactionTrigger::Auto,
                                    estimated_tokens,
                                    effective_target,
                                )
                            })) {
                                Ok(fallback_result) => (Some(fallback_result), true),
                                Err(_) => (None, false),
                            }
                        } else {
                            (None, false)
                        }
                    }
                };

                if let Some(result) = result_opt {
                    record_telemetry(&state, ctx, CompactionTrigger::Auto, &result);
                    let wiped_conversation =
                        result_wipes_conversation(&ctx.working_messages, &result.messages);
                    if result.outcome.modified_context() && !wiped_conversation {
                        let enc_adapter = resolve_adapter(ctx.format, ctx.provider, &ctx.envelope);
                        if let Ok(encoded) = enc_adapter
                            .encode_payload(ctx.envelope.clone(), result.messages.clone())
                            && let Ok(bytes) = serde_json::to_vec(&encoded)
                        {
                            forward_body = bytes;
                            ctx.working_messages = result.messages.clone();
                            sent_prompt_tokens = ctx
                                .overhead_tokens
                                .saturating_add(enc_adapter.estimate_tokens(&ctx.working_messages));
                            update_prefix_cache(
                                &state,
                                &ctx.session_id,
                                ctx.format,
                                &ctx.original_messages,
                                result.messages,
                            );
                            state
                                .stats
                                .compactions_applied
                                .fetch_add(1, Ordering::Relaxed);
                            if used_sync_fallback {
                                state
                                    .stats
                                    .inline_wait_fallback_compactions
                                    .fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    }
                }
            }
        } else {
            // OverflowOnly: leave request bytes untouched; track estimated tokens for floor guard.
            let adapter = resolve_adapter(ctx.format, ctx.provider, &ctx.envelope);
            sent_prompt_tokens = ctx
                .overhead_tokens
                .saturating_add(adapter.estimate_tokens(&ctx.working_messages));
        }
    }

    // 3. Forward to upstream (HTTP or HTTPS).
    let is_head = req.method.eq_ignore_ascii_case("HEAD");
    let mut upstream_stream =
        match UpstreamStream::connect(upstream, state.tls_config.as_ref(), None) {
            Ok(s) => s,
            Err(err) => {
                http::write_proxy_error(
                    &mut client,
                    502,
                    "Bad Gateway",
                    &format!("failed to connect to upstream: {err}"),
                );
                return;
            }
        };

    if let Err(err) = http::write_upstream_request_with_target(
        &mut upstream_stream,
        upstream,
        &req,
        &forward_target,
        &forward_body,
    ) {
        http::write_proxy_error(
            &mut client,
            502,
            "Bad Gateway",
            &format!("failed to send upstream request: {err}"),
        );
        return;
    }

    let mut upstream_reader = BufReader::new(upstream_stream);
    let resp_head = match http::read_response_head(&mut upstream_reader) {
        Ok(h) => h,
        Err(err) => {
            http::write_proxy_error(
                &mut client,
                502,
                "Bad Gateway",
                &format!("failed to read upstream response: {err}"),
            );
            return;
        }
    };

    // 4a. Check for upstream HTTP overflow errors (400/413/422/500) and retry once.
    if matches!(resp_head.status_code, 400 | 413 | 422 | 500)
        && !is_head
        && let Some(ctx) = wire_ctx.as_mut()
    {
        let err_body = match http::read_response_body_bounded(
            &mut upstream_reader,
            &resp_head,
            http::MAX_OVERFLOW_ERROR_BODY_BYTES,
        ) {
            Ok(b) => b,
            Err(_) => {
                http::write_proxy_error(
                    &mut client,
                    502,
                    "Bad Gateway",
                    "failed to read upstream error body",
                );
                return;
            }
        };

        if is_overflow_error(resp_head.status_code, &err_body)
            && attempt_overflow_retry(
                &mut client,
                &state,
                ctx,
                upstream,
                &req,
                &forward_target,
                &err_body,
            )
        {
            return;
        }

        // Not an overflow error or retry could not proceed: return original error response.
        let _ = http::write_buffered_response(&mut client, &resp_head, &err_body);
        return;
    }

    // 4b. Check 200 text/event-stream responses for early `response.failed` / overflow SSE events.
    if resp_head.status_code == 200
        && resp_head.is_sse()
        && !is_head
        && let Some(ctx) = wire_ctx.as_mut()
    {
        if resp_head.is_chunked() {
            let mut decoded_reader = BufReader::new(http::ChunkedDecoder::new(upstream_reader));
            match http::peek_sse_for_overflow(&mut decoded_reader, MAX_SSE_PEEK_BYTES) {
                Ok(http::SsePeekOutcome::OverflowDetected(event_bytes)) => {
                    drop(decoded_reader);
                    state
                        .stats
                        .sse_overflow_retries
                        .fetch_add(1, Ordering::Relaxed);
                    if !attempt_overflow_retry(
                        &mut client,
                        &state,
                        ctx,
                        upstream,
                        &req,
                        &forward_target,
                        &event_bytes,
                    ) {
                        http::write_proxy_error(
                            &mut client,
                            502,
                            "Bad Gateway",
                            "upstream SSE overflow retry failed",
                        );
                    }
                    return;
                }
                Ok(http::SsePeekOutcome::Forward(buffered)) => {
                    record_succeeded_prompt_tokens(&state, &ctx.model, sent_prompt_tokens);
                    let _ = http::stream_sse_after_peek(
                        &mut client,
                        &resp_head,
                        &buffered,
                        &mut decoded_reader,
                    );
                    return;
                }
                Err(err) => {
                    http::write_proxy_error(
                        &mut client,
                        502,
                        "Bad Gateway",
                        &format!("failed to read upstream SSE stream: {err}"),
                    );
                    return;
                }
            }
        } else {
            match http::peek_sse_for_overflow(&mut upstream_reader, MAX_SSE_PEEK_BYTES) {
                Ok(http::SsePeekOutcome::OverflowDetected(event_bytes)) => {
                    drop(upstream_reader);
                    state
                        .stats
                        .sse_overflow_retries
                        .fetch_add(1, Ordering::Relaxed);
                    if !attempt_overflow_retry(
                        &mut client,
                        &state,
                        ctx,
                        upstream,
                        &req,
                        &forward_target,
                        &event_bytes,
                    ) {
                        http::write_proxy_error(
                            &mut client,
                            502,
                            "Bad Gateway",
                            "upstream SSE overflow retry failed",
                        );
                    }
                    return;
                }
                Ok(http::SsePeekOutcome::Forward(buffered)) => {
                    record_succeeded_prompt_tokens(&state, &ctx.model, sent_prompt_tokens);
                    let _ = http::stream_sse_after_peek(
                        &mut client,
                        &resp_head,
                        &buffered,
                        &mut upstream_reader,
                    );
                    return;
                }
                Err(err) => {
                    http::write_proxy_error(
                        &mut client,
                        502,
                        "Bad Gateway",
                        &format!("failed to read upstream SSE stream: {err}"),
                    );
                    return;
                }
            }
        }
    }

    // 5. Stream normal / SSE response directly to client.
    if (200..300).contains(&resp_head.status_code)
        && let Some(ctx) = wire_ctx.as_ref()
    {
        record_succeeded_prompt_tokens(&state, &ctx.model, sent_prompt_tokens);
    }
    let _ = http::stream_response_to_client(&mut client, &resp_head, &mut upstream_reader, is_head);
}

fn attempt_overflow_retry(
    client: &mut TcpStream,
    state: &ProxyState,
    ctx: &mut ParsedWireContext,
    upstream: &UpstreamUrl,
    req: &http::HttpRequest,
    forward_target: &str,
    error_body: &[u8],
) -> bool {
    state.stats.overflow_retries.fetch_add(1, Ordering::Relaxed);
    let parsed_window = parse_overflow_context_window(error_body);
    let effective_parsed_window = parsed_window.filter(|&window| {
        get_max_succeeded_prompt_tokens(state, &ctx.model).is_none_or(|floor| window >= floor)
    });
    if let Some(window) = effective_parsed_window {
        learn_model_context_window(state, &ctx.model, window);
    }

    let adapter = resolve_adapter(ctx.format, ctx.provider, &ctx.envelope);
    let current_tokens = ctx
        .overhead_tokens
        .saturating_add(adapter.estimate_tokens(&ctx.working_messages));

    let mut target_total = state.config.target_tokens.min(current_tokens / 2);
    if let Some(profile) = &state.config.profile
        && let Some(cap) = profile.target_tokens_cap
    {
        target_total = target_total.min(cap);
    }
    if let Some(window) =
        effective_parsed_window.or_else(|| resolve_model_context_window(state, &ctx.model))
    {
        let window_target_pct = if state.config.budget_tier.is_some() {
            BUDGET_TIER_WINDOW_TARGET_PCT
        } else {
            45
        };
        target_total = target_total.min(window.saturating_mul(window_target_pct) / 100);
    }
    if let Some(reported_prompt) = parse_overflow_prompt_tokens(error_body)
        && reported_prompt > current_tokens
        && current_tokens > 0
    {
        target_total =
            ((target_total as u128 * current_tokens as u128) / reported_prompt as u128) as u64;
    }
    let overflow_target = target_total.saturating_sub(ctx.overhead_tokens).max(1);

    let (result, used_sync_fallback) = match run_compaction_bounded(
        state,
        ctx,
        CompactionTrigger::Overflow,
        current_tokens,
        overflow_target,
        true,
    ) {
        Some(result) => (result, false),
        None => {
            state
                .stats
                .inline_wait_timeouts
                .fetch_add(1, Ordering::Relaxed);
            let Ok(fallback_result) =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    run_deterministic_fallback_sync(
                        state,
                        ctx,
                        CompactionTrigger::Overflow,
                        current_tokens,
                        overflow_target,
                    )
                }))
            else {
                return false;
            };
            (fallback_result, true)
        }
    };

    record_telemetry(state, ctx, CompactionTrigger::Overflow, &result);
    if !result.outcome.modified_context()
        || result_wipes_conversation(&ctx.working_messages, &result.messages)
    {
        return false;
    }

    let enc_adapter = resolve_adapter(ctx.format, ctx.provider, &ctx.envelope);
    let Ok(encoded) = enc_adapter.encode_payload(ctx.envelope.clone(), result.messages.clone())
    else {
        return false;
    };
    let Ok(retry_body) = serde_json::to_vec(&encoded) else {
        return false;
    };

    if used_sync_fallback {
        state
            .stats
            .inline_wait_fallback_compactions
            .fetch_add(1, Ordering::Relaxed);
    }

    if state.config.mode != ProxyMode::OverflowOnly {
        update_prefix_cache(
            state,
            &ctx.session_id,
            ctx.format,
            &ctx.original_messages,
            result.messages,
        );
    }

    let Ok(mut retry_stream) = UpstreamStream::connect(upstream, state.tls_config.as_ref(), None)
    else {
        return false;
    };
    if http::write_upstream_request_with_target(
        &mut retry_stream,
        upstream,
        req,
        forward_target,
        &retry_body,
    )
    .is_err()
    {
        return false;
    }

    let mut retry_reader = BufReader::new(retry_stream);
    let Ok(retry_head) = http::read_response_head(&mut retry_reader) else {
        return false;
    };
    if (200..300).contains(&retry_head.status_code) {
        let retry_tokens = ctx.overhead_tokens.saturating_add(result.tokens_after);
        record_succeeded_prompt_tokens(state, &ctx.model, retry_tokens);
    }
    let _ = http::stream_response_to_client(client, &retry_head, &mut retry_reader, false);
    true
}

fn inspect_wire_request(req: &http::HttpRequest, state: &ProxyState) -> Option<ParsedWireContext> {
    if !req.method.eq_ignore_ascii_case("POST") || req.body.is_empty() {
        return None;
    }
    if !is_compaction_eligible_target(&req.target) {
        return None;
    }

    let json: Value = serde_json::from_slice(&req.body).ok()?;
    if !json.is_object() {
        return None;
    }

    let format = detect_format(&json);
    if !matches!(
        format,
        WireFormat::Anthropic
            | WireFormat::OpenAiChat
            | WireFormat::OpenAiResponses
            | WireFormat::Gemini
    ) {
        return None;
    }

    let provider = if state.config.provider == ProviderKind::Generic {
        format.default_provider()
    } else {
        state.config.provider
    };

    let model = extract_model(&json, &req.target);
    let session_id = extract_session_id(req, &json);

    let adapter = resolve_adapter(format, provider, &json);
    let decoded = adapter.decode_payload(json).ok()?;

    let mut active_skills = state.config.active_skills.clone();
    let mut pinned_every_turn = Vec::new();
    let mut pinned_all_effective = Vec::new();
    if let Some(store) = &state.config.state_store {
        if let Ok(persisted) = store.list_skills(&session_id) {
            for skill in persisted {
                if !active_skills.iter().any(|s| s.name == skill.name) {
                    active_skills.push(skill);
                }
            }
        }
        let pin_store = PinnedContextStore::from_state_store(store);
        if let Ok(resolved) = pin_store.effective_entries(Some(&session_id), None) {
            for r in resolved {
                if r.entry.inject_mode == PinnedContextInjectMode::EveryTurn {
                    pinned_every_turn.push(r.entry.clone());
                }
                pinned_all_effective.push(r.entry);
            }
        }
    }

    let working_messages = decoded.messages.clone();
    Some(ParsedWireContext {
        format,
        provider,
        model,
        session_id,
        envelope: decoded.envelope,
        overhead_tokens: decoded.overhead_tokens,
        original_messages: decoded.messages,
        working_messages,
        active_skills,
        pinned_every_turn,
        pinned_all_effective,
    })
}

/// Returns `false` for non-generation Gemini / Cloud Code Assist RPC endpoints
/// (such as `:countTokens`, `:loadCodeAssist`, `:fetchAvailableModels`, `:onboardUser`)
/// so they pass through transparently without mutating payloads, `PrefixCache`, or stats.
fn is_compaction_eligible_target(target: &str) -> bool {
    let path = target.split('?').next().unwrap_or(target);
    let lower = path.to_ascii_lowercase().replace("%3a", ":");

    // Gemini / Cloud Code Assist RPC action suffix (`...:<action>`).
    if let Some((_, action)) = lower.rsplit_once(':')
        && !action.contains('/')
        && !matches!(action, "generatecontent" | "streamgeneratecontent")
    {
        return false;
    }

    true
}

fn extract_model(json: &Value, target: &str) -> String {
    if let Some(m) = json.get("model").and_then(Value::as_str)
        && !m.trim().is_empty()
    {
        return m.trim().to_owned();
    }
    // Gemini URL path: /v1beta/models/<model>:streamGenerateContent
    if let Some(pos) = target.find("/models/") {
        let rest = &target[pos + "/models/".len()..];
        let model_part = rest.split([':', '?', '/']).next().unwrap_or("").trim();
        if !model_part.is_empty() {
            return model_part.to_owned();
        }
    }
    "unknown".to_owned()
}

fn extract_session_id(req: &http::HttpRequest, json: &Value) -> String {
    for header in [
        "x-session-id",
        "x-thread-id",
        "x-conversation-id",
        "anthropic-session-id",
    ] {
        if let Some(v) = req.header(header)
            && !v.trim().is_empty()
        {
            return v.trim().to_owned();
        }
    }
    if let Some(meta) = json.get("metadata").and_then(Value::as_object) {
        for key in ["session_id", "thread_id", "user_id"] {
            if let Some(v) = meta.get(key).and_then(Value::as_str)
                && !v.trim().is_empty()
            {
                return v.trim().to_owned();
            }
        }
    }
    if let Some(req_obj) = json.get("request").and_then(Value::as_object) {
        for key in ["session_id", "sessionId"] {
            if let Some(v) = req_obj.get(key).and_then(Value::as_str)
                && !v.trim().is_empty()
            {
                return v.trim().to_owned();
            }
        }
    }
    for key in ["session_id", "sessionId"] {
        if let Some(v) = json.get(key).and_then(Value::as_str)
            && !v.trim().is_empty()
        {
            return v.trim().to_owned();
        }
    }
    "proxy-session".to_owned()
}

struct OverflowTriggerStrategy;

impl CompactionStrategy for OverflowTriggerStrategy {
    fn compact(&self, _plan: &CompactionPlan<'_>) -> Result<StrategyOutput, CompactionError> {
        Err(CompactionError::StrategyFailed(
            "upstream context overflow triggered deterministic fallback".to_owned(),
        ))
    }
}

fn is_synthetic_only_message(msg: &Value) -> bool {
    crate::scoring::is_role_contract_message(msg)
        || msg.get("pinned").and_then(Value::as_bool) == Some(true)
        || msg.get("rehydrated").and_then(Value::as_bool) == Some(true)
        || msg
            .get("metadata")
            .and_then(|m| m.get("rehydrated"))
            .and_then(Value::as_bool)
            == Some(true)
}

fn is_non_conversation_message(msg: &Value) -> bool {
    is_synthetic_only_message(msg)
        || msg.get("role").and_then(Value::as_str).is_some_and(|r| {
            r.eq_ignore_ascii_case("system") || r.eq_ignore_ascii_case("developer")
        })
}

fn result_wipes_conversation(original: &[Value], result: &[Value]) -> bool {
    if original.is_empty() {
        return false;
    }
    if result.is_empty() {
        return true;
    }
    let orig_has_conversation = original.iter().any(|m| !is_non_conversation_message(m));
    if !orig_has_conversation {
        return false;
    }
    result.iter().all(is_non_conversation_message)
}

fn run_deterministic_fallback_sync(
    state: &ProxyState,
    ctx: &ParsedWireContext,
    trigger: CompactionTrigger,
    tokens_before: u64,
    target_tokens: u64,
) -> CompactionResult {
    let request = CompactionRequest {
        compaction_id: None,
        session_id: ctx.session_id.clone(),
        thread_id: Some(ctx.session_id.clone()),
        parent_thread_id: None,
        run_id: None,
        project: None,
        provider: ctx.provider,
        model: ctx.model.clone(),
        trigger,
        tokens_before: Some(tokens_before),
        target_tokens,
        cwd: std::env::current_dir()
            .ok()
            .map(|p| p.display().to_string()),
        transcript_path: None,
        issue_ids: Vec::new(),
        active_skills: ctx.active_skills.clone(),
        rehydrate_budget_tokens: state.config.rehydrate_budget_tokens,
        profile: state.config.profile.clone(),
        pinned_context: ctx.pinned_all_effective.clone(),
        messages: ctx.working_messages.clone(),
    };
    let runner = HookRunner::from_config(&HookDiscoveryConfig::disabled());
    let adapter = resolve_adapter(ctx.format, ctx.provider, &ctx.envelope);
    let engine = CompactionEngine::new(
        runner,
        adapter,
        Box::new(OverflowTriggerStrategy),
        Some(Box::new(DeterministicOverflowFallback)),
    );
    engine.compact(request)
}

fn run_compaction_bounded(
    state: &ProxyState,
    ctx: &ParsedWireContext,
    trigger: CompactionTrigger,
    tokens_before: u64,
    target_tokens: u64,
    use_overflow_fallback: bool,
) -> Option<CompactionResult> {
    let hook_discovery = state.config.hook_discovery.clone();
    let format = ctx.format;
    let provider = ctx.provider;
    let envelope = ctx.envelope.clone();
    let strategy_factory = state.config.strategy_factory.clone();
    let scorer_config = state.config.scorer_config.clone();
    let tls_config = state.tls_config.clone();
    let salience_cfg = state
        .config
        .profile
        .as_ref()
        .map(CompactionProfile::salience_config)
        .unwrap_or_default();
    let request = CompactionRequest {
        compaction_id: None,
        session_id: ctx.session_id.clone(),
        thread_id: Some(ctx.session_id.clone()),
        parent_thread_id: None,
        run_id: None,
        project: None,
        provider,
        model: ctx.model.clone(),
        trigger,
        tokens_before: Some(tokens_before),
        target_tokens,
        cwd: std::env::current_dir()
            .ok()
            .map(|p| p.display().to_string()),
        transcript_path: None,
        issue_ids: Vec::new(),
        active_skills: ctx.active_skills.clone(),
        rehydrate_budget_tokens: state.config.rehydrate_budget_tokens,
        profile: state.config.profile.clone(),
        pinned_context: ctx.pinned_all_effective.clone(),
        messages: ctx.working_messages.clone(),
    };

    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let runner = HookRunner::from_config(&hook_discovery);
        let adapter = resolve_adapter(format, provider, &envelope);
        let strategy: Box<dyn CompactionStrategy> = if use_overflow_fallback {
            Box::new(OverflowTriggerStrategy)
        } else if let Some(factory) = strategy_factory {
            factory()
        } else if let Some(sc) = scorer_config {
            match sc.build_scorer(tls_config) {
                Ok(scorer) => Box::new(SalienceCompactionStrategy::new(scorer, salience_cfg)),
                Err(_) => Box::new(SalienceCompactionStrategy::with_heuristic(salience_cfg)),
            }
        } else {
            Box::new(SalienceCompactionStrategy::with_heuristic(salience_cfg))
        };
        let engine = CompactionEngine::new(
            runner,
            adapter,
            strategy,
            Some(Box::new(DeterministicOverflowFallback)),
        );
        let result = engine.compact(request);
        let _ = tx.send(result);
    });

    rx.recv_timeout(Duration::from_millis(state.config.inline_wait_ms))
        .ok()
}

fn update_prefix_cache(
    state: &ProxyState,
    session_id: &str,
    format: WireFormat,
    original_messages: &[Value],
    compacted_messages: Vec<Value>,
) {
    let original_hash = fingerprint_messages(original_messages);
    let mut cache = state.prefix_cache.lock().unwrap_or_else(|e| e.into_inner());
    cache.insert(
        session_id.to_owned(),
        format,
        original_messages.len(),
        original_hash,
        compacted_messages,
    );
}

fn record_telemetry(
    state: &ProxyState,
    ctx: &ParsedWireContext,
    trigger: CompactionTrigger,
    result: &CompactionResult,
) {
    if let Some(sink) = &state.config.telemetry {
        let _ = sink.record_result(
            ctx.session_id.clone(),
            ctx.provider,
            ctx.model.clone(),
            trigger,
            result,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_port_file_atomic_cleans_up_temp_file_on_failure() {
        let base = std::env::temp_dir().join(format!(
            "agent-compaction-port-test-{}-{}",
            std::process::id(),
            PORT_FILE_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let target_dir = base.join("target_is_dir");
        fs::create_dir_all(&target_dir).unwrap();

        let err = write_port_file_atomic(&target_dir, 4000).unwrap_err();
        assert!(!err.to_string().is_empty());

        let leftovers: Vec<_> = fs::read_dir(&base)
            .unwrap()
            .filter_map(Result::ok)
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|name| name.contains(".tmp."))
            .collect();
        let _ = fs::remove_dir_all(&base);
        assert!(
            leftovers.is_empty(),
            "expected no temp files left behind, found: {leftovers:?}"
        );
    }

    #[test]
    fn resolve_model_context_window_follows_precedence_order() {
        let upstream = UpstreamUrl::parse("http://127.0.0.1:8080").unwrap();
        let mut cfg = ProxyConfig::new("127.0.0.1:0", upstream);
        cfg.model_context_windows.insert("*".to_owned(), 128_000);
        cfg.model_context_windows
            .insert("qwen4-35b".to_owned(), 65_536);
        cfg.model_context_windows
            .insert("acme/qwen4-35b".to_owned(), 32_768);

        let state = ProxyState {
            config: cfg,
            tls_config: None,
            prefix_cache: Mutex::new(PrefixCache::default()),
            learned_context_windows: Mutex::new(HashMap::new()),
            max_succeeded_prompt_tokens: Mutex::new(HashMap::new()),
            stats: ProxyStats::default(),
        };

        // 1. Exact configured match wins over stripped prefix and wildcard.
        assert_eq!(
            resolve_model_context_window(&state, "  ACME/Qwen4-35B "),
            Some(32_768)
        );
        // 2. Exact learned match wins over configured stripped prefix.
        learn_model_context_window(&state, "other/qwen4-35b", 49_152);
        assert_eq!(
            resolve_model_context_window(&state, "other/qwen4-35b"),
            Some(49_152)
        );
        // 3. Stripped prefix in configured map wins over learned stripped prefix.
        assert_eq!(
            resolve_model_context_window(&state, "vendor/qwen4-35b"),
            Some(65_536)
        );
        // 3b. Stripped prefix in learned map wins over wildcard.
        learn_model_context_window(&state, "local/new-model", 16_384);
        assert_eq!(
            resolve_model_context_window(&state, "another/new-model"),
            Some(16_384)
        );
        // 4. Wildcard fallback.
        assert_eq!(
            resolve_model_context_window(&state, "unknown-model"),
            Some(128_000)
        );
    }

    #[test]
    fn resolve_model_context_window_uses_builtin_272k_astra_fallback() {
        let upstream = UpstreamUrl::parse("http://127.0.0.1:8080").unwrap();
        let cfg = ProxyConfig::new("127.0.0.1:0", upstream.clone());
        let state = ProxyState {
            config: cfg,
            tls_config: None,
            prefix_cache: Mutex::new(PrefixCache::default()),
            learned_context_windows: Mutex::new(HashMap::new()),
            max_succeeded_prompt_tokens: Mutex::new(HashMap::new()),
            stats: ProxyStats::default(),
        };

        for model in [
            "gpt-6.3-astra",
            "codex/gpt-6.3-astra",
            "GPT-6.2-ASTRA",
            "openai/gpt-6.2-sol",
            "gpt-6.1-terra",
            "gpt-6-luna",
        ] {
            assert_eq!(
                resolve_model_context_window(&state, model),
                Some(272_000),
                "expected built-in 272K fallback for {model}"
            );
        }
        assert_eq!(
            resolve_model_context_window(&state, "unknown-1m-model"),
            None
        );

        // Frontier tier with 272,000 window caps to 60% trigger / 40% target.
        let mut frontier_cfg = ProxyConfig::new("127.0.0.1:0", upstream.clone());
        frontier_cfg.budget_tier = Some(BudgetTier::Frontier);
        frontier_cfg.threshold_tokens = BudgetTier::Frontier.threshold_tokens();
        frontier_cfg.target_tokens = BudgetTier::Frontier.target_tokens();
        assert_eq!(
            frontier_cfg.effective_limits_for_request(Some(272_000)),
            (163_200, 108_800)
        );
        // Uncapped 1M/unknown model remains at Frontier defaults (400,000 / 240,000).
        assert_eq!(
            frontier_cfg.effective_limits_for_request(None),
            (400_000, 240_000)
        );

        // Explicit --model-context-window (wildcard, stripped, exact) overrides built-in fallback.
        let mut override_cfg = ProxyConfig::new("127.0.0.1:0", upstream.clone());
        override_cfg
            .model_context_windows
            .insert("*".to_owned(), 500_000);
        let override_state = ProxyState {
            config: override_cfg,
            tls_config: None,
            prefix_cache: Mutex::new(PrefixCache::default()),
            learned_context_windows: Mutex::new(HashMap::new()),
            max_succeeded_prompt_tokens: Mutex::new(HashMap::new()),
            stats: ProxyStats::default(),
        };
        assert_eq!(
            resolve_model_context_window(&override_state, "gpt-6.3-astra"),
            Some(500_000)
        );

        // Learned runtime window also overrides built-in fallback.
        learn_model_context_window(&state, "gpt-6.3-astra", 200_000);
        assert_eq!(
            resolve_model_context_window(&state, "gpt-6.3-astra"),
            Some(200_000)
        );
        assert_eq!(
            resolve_model_context_window(&state, "codex/gpt-6.3-astra"),
            Some(200_000)
        );
    }

    #[test]
    fn resolve_proactive_limits_caps_and_keeps_target_below_threshold() {
        let upstream = UpstreamUrl::parse("http://127.0.0.1:8080").unwrap();
        let mut cfg = ProxyConfig::new("127.0.0.1:0", upstream);
        cfg.threshold_tokens = 200_000;
        cfg.target_tokens = 120_000;
        cfg.model_context_windows
            .insert("qwen4-35b".to_owned(), 65_536);

        let state = ProxyState {
            config: cfg,
            tls_config: None,
            prefix_cache: Mutex::new(PrefixCache::default()),
            learned_context_windows: Mutex::new(HashMap::new()),
            max_succeeded_prompt_tokens: Mutex::new(HashMap::new()),
            stats: ProxyStats::default(),
        };

        assert_eq!(
            resolve_proactive_limits(&state, "qwen4-35b"),
            (65_536 * 72 / 100, 65_536 * 45 / 100)
        );
        // Unconfigured model retains global defaults.
        assert_eq!(
            resolve_proactive_limits(&state, "claude-test-200k"),
            (200_000, 120_000)
        );
    }

    #[test]
    fn resolve_proactive_limits_applies_budget_tier_60_40_cap_and_explicit_overrides() {
        let upstream = UpstreamUrl::parse("http://127.0.0.1:8080").unwrap();

        // Medium tier on 65,536 window caps to 60% trigger / 40% target.
        let mut cfg = ProxyConfig::new("127.0.0.1:0", upstream.clone());
        cfg.budget_tier = Some(BudgetTier::Medium);
        cfg.threshold_tokens = BudgetTier::Medium.threshold_tokens();
        cfg.target_tokens = BudgetTier::Medium.target_tokens();
        assert_eq!(cfg.effective_limits_for_request(None), (200_000, 120_000));
        assert_eq!(
            cfg.effective_limits_for_request(Some(65_536)),
            (65_536 * 60 / 100, 65_536 * 40 / 100)
        );

        // Frontier tier on 65,536 window also caps to 60% / 40%.
        let mut frontier_cfg = ProxyConfig::new("127.0.0.1:0", upstream.clone());
        frontier_cfg.budget_tier = Some(BudgetTier::Frontier);
        frontier_cfg.threshold_tokens = BudgetTier::Frontier.threshold_tokens();
        frontier_cfg.target_tokens = BudgetTier::Frontier.target_tokens();
        assert_eq!(
            frontier_cfg.effective_limits_for_request(None),
            (400_000, 240_000)
        );
        assert_eq!(
            frontier_cfg.effective_limits_for_request(Some(65_536)),
            (39_321, 26_214)
        );

        // Small tier on 65,536 window caps 100,000 -> 39,321 and 55,000 -> 26,214.
        let mut small_cfg = ProxyConfig::new("127.0.0.1:0", upstream.clone());
        small_cfg.budget_tier = Some(BudgetTier::Small);
        small_cfg.threshold_tokens = BudgetTier::Small.threshold_tokens();
        small_cfg.target_tokens = BudgetTier::Small.target_tokens();
        assert_eq!(
            small_cfg.effective_limits_for_request(None),
            (100_000, 55_000)
        );
        assert_eq!(
            small_cfg.effective_limits_for_request(Some(65_536)),
            (39_321, 26_214)
        );

        // Explicit --threshold-tokens and --target-tokens win over window cap.
        let mut explicit_cfg = ProxyConfig::new("127.0.0.1:0", upstream);
        explicit_cfg.budget_tier = Some(BudgetTier::Medium);
        explicit_cfg.threshold_tokens = 50_000;
        explicit_cfg.target_tokens = 30_000;
        explicit_cfg.threshold_tokens_explicit = true;
        explicit_cfg.target_tokens_explicit = true;
        assert_eq!(
            explicit_cfg.effective_limits_for_request(Some(65_536)),
            (50_000, 30_000)
        );
        // Only threshold explicit: target still capped to 40%.
        explicit_cfg.target_tokens = BudgetTier::Medium.target_tokens();
        explicit_cfg.target_tokens_explicit = false;
        assert_eq!(
            explicit_cfg.effective_limits_for_request(Some(65_536)),
            (50_000, 26_214)
        );
        // Explicit target >= threshold is clamped to threshold - 1.
        explicit_cfg.threshold_tokens = 40_000;
        explicit_cfg.target_tokens = 45_000;
        explicit_cfg.target_tokens_explicit = true;
        assert_eq!(
            explicit_cfg.effective_limits_for_request(None),
            (40_000, 39_999)
        );
    }

    #[test]
    fn learn_model_context_window_respects_succeeded_prompt_floor() {
        let upstream = UpstreamUrl::parse("http://127.0.0.1:8080").unwrap();
        let cfg = ProxyConfig::new("127.0.0.1:0", upstream);
        let state = ProxyState {
            config: cfg,
            tls_config: None,
            prefix_cache: Mutex::new(PrefixCache::default()),
            learned_context_windows: Mutex::new(HashMap::new()),
            max_succeeded_prompt_tokens: Mutex::new(HashMap::new()),
            stats: ProxyStats::default(),
        };

        record_succeeded_prompt_tokens(&state, "local/custom-model", 20_000);
        // Smaller prompt must not lower the floor.
        record_succeeded_prompt_tokens(&state, "local/custom-model", 5_000);
        assert_eq!(
            get_max_succeeded_prompt_tokens(&state, "custom-model"),
            Some(20_000)
        );

        // Bogus smaller window is ignored (both full and stripped model keys).
        learn_model_context_window(&state, "local/custom-model", 4_096);
        learn_model_context_window(&state, "custom-model", 4_096);
        assert_eq!(resolve_model_context_window(&state, "custom-model"), None);
        assert_eq!(
            resolve_model_context_window(&state, "local/custom-model"),
            None
        );

        // Valid window >= floor is learned normally.
        learn_model_context_window(&state, "local/custom-model", 32_768);
        assert_eq!(
            resolve_model_context_window(&state, "custom-model"),
            Some(32_768)
        );
    }

    #[test]
    fn is_compaction_eligible_target_filters_non_generation_gemini_endpoints() {
        assert!(!is_compaction_eligible_target("/v1internal:loadCodeAssist"));
        assert!(!is_compaction_eligible_target(
            "/v1internal:fetchAvailableModels"
        ));
        assert!(!is_compaction_eligible_target("/v1internal:onboardUser"));
        assert!(!is_compaction_eligible_target("/v1internal:countTokens"));
        assert!(!is_compaction_eligible_target(
            "/v1beta/models/gemini-4-neon:countTokens"
        ));
        assert!(!is_compaction_eligible_target(
            "/v1beta/models/gemini-4-neon:countTokens?key=abc"
        ));
        assert!(!is_compaction_eligible_target(
            "/v1internal%3AloadCodeAssist"
        ));
        assert!(!is_compaction_eligible_target(
            "/v1internal%3aloadCodeAssist"
        ));
        assert!(!is_compaction_eligible_target(
            "/v1beta/models/gemini-4-neon%3AcountTokens"
        ));
        assert!(!is_compaction_eligible_target(
            "/v1beta/models/gemini-4-neon%3acountTokens?key=abc"
        ));

        assert!(is_compaction_eligible_target("/v1internal:generateContent"));
        assert!(is_compaction_eligible_target(
            "/v1internal:streamGenerateContent?alt=sse"
        ));
        assert!(is_compaction_eligible_target(
            "/v1internal%3AstreamGenerateContent?alt=sse"
        ));
        assert!(is_compaction_eligible_target(
            "/v1beta/models/gemini-4-neon:generateContent"
        ));
        assert!(is_compaction_eligible_target(
            "/v1beta/models/gemini-4-neon%3agenerateContent"
        ));
        assert!(is_compaction_eligible_target(
            "/v1beta/models/gemini-4-neon:streamGenerateContent?alt=sse"
        ));
        assert!(is_compaction_eligible_target("/v1/messages"));
        assert!(is_compaction_eligible_target("/v1/chat/completions"));
        assert!(is_compaction_eligible_target("/v1/responses"));
    }

    #[test]
    fn extract_session_id_supports_cloud_code_assist_fields_without_user_prompt_id() {
        let make_req = |headers: Vec<(String, String)>| http::HttpRequest {
            method: "POST".to_owned(),
            target: "/v1internal:streamGenerateContent?alt=sse".to_owned(),
            version: "HTTP/1.1".to_owned(),
            headers,
            body: Vec::new(),
        };

        let req = make_req(vec![]);
        let nested_snake = serde_json::json!({
            "request": { "session_id": "agy-nested-snake" },
            "user_prompt_id": "turn-1"
        });
        assert_eq!(extract_session_id(&req, &nested_snake), "agy-nested-snake");

        let nested_camel = serde_json::json!({
            "request": { "sessionId": "agy-nested-camel" },
            "user_prompt_id": "turn-1"
        });
        assert_eq!(extract_session_id(&req, &nested_camel), "agy-nested-camel");

        let top_snake = serde_json::json!({
            "session_id": "agy-top-snake",
            "user_prompt_id": "turn-1"
        });
        assert_eq!(extract_session_id(&req, &top_snake), "agy-top-snake");

        let top_camel = serde_json::json!({
            "sessionId": "agy-top-camel",
            "user_prompt_id": "turn-1"
        });
        assert_eq!(extract_session_id(&req, &top_camel), "agy-top-camel");

        // `user_prompt_id` changes per turn and must never be used as session_id.
        let only_prompt_id = serde_json::json!({
            "user_prompt_id": "turn-changing-id"
        });
        assert_eq!(extract_session_id(&req, &only_prompt_id), "proxy-session");

        // Header and metadata take precedence over Cloud Code Assist body fields.
        let with_meta = serde_json::json!({
            "metadata": { "session_id": "meta-sess" },
            "request": { "session_id": "agy-nested-snake" }
        });
        assert_eq!(extract_session_id(&req, &with_meta), "meta-sess");

        let req_with_header = make_req(vec![("x-session-id".to_owned(), "hdr-sess".to_owned())]);
        assert_eq!(extract_session_id(&req_with_header, &with_meta), "hdr-sess");
    }
}
