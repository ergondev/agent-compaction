pub mod http;
pub mod prefix_cache;

use std::io::{self, BufReader};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use serde_json::Value;

use crate::adapters::{WireFormat, detect_format, resolve_adapter};
use crate::engine::{
    CompactionEngine, CompactionError, CompactionPlan, CompactionRequest, CompactionResult,
    CompactionStrategy, DeterministicOverflowFallback, StrategyOutput,
};
use crate::hooks::{CompactionTrigger, HookDiscoveryConfig, HookRunner, ProviderKind, SkillRef};
use crate::reload::StateStore;
use crate::scoring::SalienceCompactionStrategy;
use crate::telemetry::TelemetrySink;

pub use http::{DEFAULT_MAX_COMPACT_BYTES, UpstreamUrl, is_overflow_error};
pub use prefix_cache::{PrefixCache, PrefixSnapshot, fingerprint_messages};

/// Default token threshold at which the proxy triggers automatic compaction.
pub const DEFAULT_THRESHOLD_TOKENS: u64 = 200_000;

/// Default post-compaction target token budget.
pub const DEFAULT_TARGET_TOKENS: u64 = 120_000;

/// Default bounded inline wait ceiling in milliseconds before failing open.
pub const DEFAULT_INLINE_WAIT_MS: u64 = 6_000;

/// Factory creating a primary `CompactionStrategy` per compaction attempt.
pub type StrategyFactory = Arc<dyn Fn() -> Box<dyn CompactionStrategy> + Send + Sync>;

/// Configuration for the loopback HTTP compaction proxy.
#[derive(Clone)]
pub struct ProxyConfig {
    pub listen: String,
    pub upstream: UpstreamUrl,
    pub provider: ProviderKind,
    pub threshold_tokens: u64,
    pub target_tokens: u64,
    pub inline_wait_ms: u64,
    pub max_compact_bytes: usize,
    pub rehydrate_budget_tokens: Option<u64>,
    pub active_skills: Vec<SkillRef>,
    pub hook_discovery: HookDiscoveryConfig,
    pub telemetry: Option<Arc<TelemetrySink>>,
    pub state_store: Option<StateStore>,
    pub strategy_factory: Option<StrategyFactory>,
}

impl ProxyConfig {
    pub fn new(listen: impl Into<String>, upstream: UpstreamUrl) -> Self {
        Self {
            listen: listen.into(),
            upstream,
            provider: ProviderKind::Generic,
            threshold_tokens: DEFAULT_THRESHOLD_TOKENS,
            target_tokens: DEFAULT_TARGET_TOKENS,
            inline_wait_ms: DEFAULT_INLINE_WAIT_MS,
            max_compact_bytes: DEFAULT_MAX_COMPACT_BYTES,
            rehydrate_budget_tokens: None,
            active_skills: Vec::new(),
            hook_discovery: HookDiscoveryConfig::default(),
            telemetry: None,
            state_store: None,
            strategy_factory: None,
        }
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
    pub overflow_retries: AtomicU64,
}

/// Snapshot of `ProxyStats` counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProxyStatsSnapshot {
    pub requests_total: u64,
    pub compactions_triggered: u64,
    pub compactions_applied: u64,
    pub prefix_cache_hits: u64,
    pub inline_wait_timeouts: u64,
    pub overflow_retries: u64,
}

impl ProxyStats {
    pub fn snapshot(&self) -> ProxyStatsSnapshot {
        ProxyStatsSnapshot {
            requests_total: self.requests_total.load(Ordering::Relaxed),
            compactions_triggered: self.compactions_triggered.load(Ordering::Relaxed),
            compactions_applied: self.compactions_applied.load(Ordering::Relaxed),
            prefix_cache_hits: self.prefix_cache_hits.load(Ordering::Relaxed),
            inline_wait_timeouts: self.inline_wait_timeouts.load(Ordering::Relaxed),
            overflow_retries: self.overflow_retries.load(Ordering::Relaxed),
        }
    }
}

struct ProxyState {
    config: ProxyConfig,
    prefix_cache: Mutex<PrefixCache>,
    stats: ProxyStats,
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
        let listener = TcpListener::bind(&config.listen)?;
        let local_addr = listener.local_addr()?;
        let shutdown = Arc::new(AtomicBool::new(false));
        let state = Arc::new(ProxyState {
            config,
            prefix_cache: Mutex::new(PrefixCache::default()),
            stats: ProxyStats::default(),
        });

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
        let listener = TcpListener::bind(&config.listen)?;
        let local_addr = listener.local_addr()?;
        eprintln!(
            "agent-compaction proxy listening on http://{local_addr} -> http://{}{}",
            config.upstream.host_header, config.upstream.base_path
        );
        let shutdown = Arc::new(AtomicBool::new(false));
        let state = Arc::new(ProxyState {
            config,
            prefix_cache: Mutex::new(PrefixCache::default()),
            stats: ProxyStats::default(),
        });
        run_accept_loop(listener, state, shutdown);
        Ok(())
    }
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

    let mut forward_body = req.body.clone();
    let mut wire_ctx = inspect_wire_request(&req, &state);

    if let Some(ctx) = wire_ctx.as_mut() {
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

        if estimated_tokens > state.config.threshold_tokens {
            state
                .stats
                .compactions_triggered
                .fetch_add(1, Ordering::Relaxed);
            let effective_target = state
                .config
                .target_tokens
                .saturating_sub(ctx.overhead_tokens)
                .max(1);

            match run_compaction_bounded(
                &state,
                ctx,
                CompactionTrigger::Auto,
                estimated_tokens,
                effective_target,
                false,
            ) {
                Some(result) => {
                    record_telemetry(&state, ctx, CompactionTrigger::Auto, &result);
                    if result.outcome.modified_context() {
                        let enc_adapter = resolve_adapter(ctx.format, ctx.provider, &ctx.envelope);
                        if let Ok(encoded) = enc_adapter
                            .encode_payload(ctx.envelope.clone(), result.messages.clone())
                            && let Ok(bytes) = serde_json::to_vec(&encoded)
                        {
                            forward_body = bytes;
                            ctx.working_messages = result.messages.clone();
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
                        }
                    }
                }
                None => {
                    // Inline wait ceiling exceeded: fail-open with current forward_body.
                    state
                        .stats
                        .inline_wait_timeouts
                        .fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    }

    // 3. Forward to upstream.
    let is_head = req.method.eq_ignore_ascii_case("HEAD");
    let mut upstream_stream = match TcpStream::connect(state.config.upstream.connect_addr()) {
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

    if let Err(err) = http::write_upstream_request(
        &mut upstream_stream,
        &state.config.upstream,
        &req,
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

    // 4. Check for upstream overflow errors (400/413/422) and retry once with deterministic fallback.
    if matches!(resp_head.status_code, 400 | 413 | 422)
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

        if is_overflow_error(resp_head.status_code, &err_body) {
            state.stats.overflow_retries.fetch_add(1, Ordering::Relaxed);
            let adapter = resolve_adapter(ctx.format, ctx.provider, &ctx.envelope);
            let current_tokens = ctx
                .overhead_tokens
                .saturating_add(adapter.estimate_tokens(&ctx.working_messages));
            let overflow_target = state
                .config
                .target_tokens
                .min(current_tokens / 2)
                .saturating_sub(ctx.overhead_tokens)
                .max(1);

            if let Some(result) = run_compaction_bounded(
                &state,
                ctx,
                CompactionTrigger::Overflow,
                current_tokens,
                overflow_target,
                true,
            ) {
                record_telemetry(&state, ctx, CompactionTrigger::Overflow, &result);
                if result.outcome.modified_context() {
                    let enc_adapter = resolve_adapter(ctx.format, ctx.provider, &ctx.envelope);
                    if let Ok(encoded) =
                        enc_adapter.encode_payload(ctx.envelope.clone(), result.messages.clone())
                        && let Ok(retry_body) = serde_json::to_vec(&encoded)
                    {
                        update_prefix_cache(
                            &state,
                            &ctx.session_id,
                            ctx.format,
                            &ctx.original_messages,
                            result.messages,
                        );
                        if let Ok(mut retry_stream) =
                            TcpStream::connect(state.config.upstream.connect_addr())
                            && http::write_upstream_request(
                                &mut retry_stream,
                                &state.config.upstream,
                                &req,
                                &retry_body,
                            )
                            .is_ok()
                        {
                            let mut retry_reader = BufReader::new(retry_stream);
                            if let Ok(retry_head) = http::read_response_head(&mut retry_reader) {
                                let _ = http::stream_response_to_client(
                                    &mut client,
                                    &retry_head,
                                    &mut retry_reader,
                                    false,
                                );
                                return;
                            }
                        }
                    }
                }
            }
        }

        // Not an overflow error or retry could not proceed: return original error response.
        let _ = http::write_buffered_response(&mut client, &resp_head, &err_body);
        return;
    }

    // 5. Stream normal / SSE response directly to client.
    let _ = http::stream_response_to_client(&mut client, &resp_head, &mut upstream_reader, is_head);
}

fn inspect_wire_request(req: &http::HttpRequest, state: &ProxyState) -> Option<ParsedWireContext> {
    if !req.method.eq_ignore_ascii_case("POST") || req.body.is_empty() {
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
    if let Some(store) = &state.config.state_store
        && let Ok(persisted) = store.list_skills(&session_id)
    {
        for skill in persisted {
            if !active_skills.iter().any(|s| s.name == skill.name) {
                active_skills.push(skill);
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
    })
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
        } else {
            Box::new(SalienceCompactionStrategy::default())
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
