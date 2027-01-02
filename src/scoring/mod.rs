pub mod compress;
pub mod groups;
pub mod redact;
pub mod strategy;

use std::collections::{HashMap, VecDeque};
use std::io::{BufReader, Read, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use rustls::ClientConfig;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::engine::CompactionError;
use crate::proxy::http::{
    UpstreamStream, UpstreamUrl, build_tls_client_config, read_response_body_bounded,
    read_response_head,
};

/// Environment variable configuring the primary HTTP salience scorer endpoint URL.
pub const ENV_AGENT_COMPACTION_SCORER_URL: &str = "AGENT_COMPACTION_SCORER_URL";

/// Environment variable configuring the fallback HTTP salience scorer endpoint URL.
pub const ENV_AGENT_COMPACTION_SCORER_FALLBACK_URL: &str = "AGENT_COMPACTION_SCORER_FALLBACK_URL";

/// Environment variable configuring the HTTP salience scorer timeout in milliseconds.
pub const ENV_AGENT_COMPACTION_SCORER_TIMEOUT_MS: &str = "AGENT_COMPACTION_SCORER_TIMEOUT_MS";

/// Environment variable configuring a file path containing the bearer API key for HTTP salience scorers.
pub const ENV_AGENT_COMPACTION_SCORER_API_KEY_FILE: &str = "AGENT_COMPACTION_SCORER_API_KEY_FILE";

/// Environment variable configuring a bearer API key directly for HTTP salience scorers.
pub const ENV_AGENT_COMPACTION_SCORER_API_KEY: &str = "AGENT_COMPACTION_SCORER_API_KEY";

/// Environment variable configuring an optional PEM CA bundle for HTTPS upstreams and scorers.
pub const ENV_AGENT_COMPACTION_CA_CERT: &str = "AGENT_COMPACTION_CA_CERT";

/// Environment variable configuring an optional model name for `/systemone` HTTP salience scorers.
pub const ENV_AGENT_COMPACTION_SCORER_MODEL: &str = "AGENT_COMPACTION_SCORER_MODEL";

/// Default model name sent to `/systemone` salience scorer endpoints when unconfigured.
pub const DEFAULT_SYSTEMONE_SCORER_MODEL: &str = "subq-snap-latest";

/// Default timeout in milliseconds for HTTP salience scorer requests.
pub const DEFAULT_SCORER_TIMEOUT_MS: u64 = 4_000;

/// Maximum response body size accepted from an HTTP salience scorer (2 MiB).
const MAX_SCORER_RESPONSE_BYTES: usize = 2 * 1024 * 1024;

/// Maximum size accepted when reading a scorer API key file (64 KiB).
const MAX_SCORER_API_KEY_FILE_BYTES: u64 = 64 * 1024;

const SYSTEMONE_CONTEXT: &str = "Score each conversation block from 0.0 to 1.0 for salience to the current goal. High scores preserve decisions, edited paths, errors, and user constraints.";

pub use compress::{
    PrescoreTransformOutput, abridge_message, apply_profile_prescore_transform,
    fold_short_narration, is_role_contract_message, truncate_tool_result_preserving_failures,
};
pub use groups::{AtomicGroup, build_atomic_groups, is_mutating_tool_name, safe_tail_start};
pub use redact::{redact_json_value, redact_score_request, redact_secrets};
pub use strategy::{SalienceCompactionStrategy, SalienceConfig, compact_deterministic_overflow};

/// Margin around a score threshold within which cached scores are re-asked.
pub const REASK_MARGIN: f64 = 0.15;

/// Default maximum number of cached FNV-1a score entries.
pub const DEFAULT_MAX_CACHE_ENTRIES: usize = 3_000;

/// FNV-1a 64-bit hash used for deterministic content-addressed score caching.
pub fn fnv1a_64(input: &str) -> u64 {
    const OFFSET_BASIS: u64 = 0xcbf29ce484222325;
    const PRIME: u64 = 0x100000001b3;
    let mut hash = OFFSET_BASIS;
    for byte in input.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(PRIME);
    }
    hash
}

/// Bounded FNV-1a keyed salience score cache with threshold re-ask margin.
#[derive(Debug, Clone)]
pub struct FnScoreCache {
    max_entries: usize,
    entries: HashMap<u64, f64>,
    order: VecDeque<u64>,
}

impl Default for FnScoreCache {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_CACHE_ENTRIES)
    }
}

impl FnScoreCache {
    pub fn new(max_entries: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            entries: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns a cached score for `key` only if it is NOT within `REASK_MARGIN` of either
    /// `keep_threshold` or `abridge_threshold`.
    pub fn get_reusable(
        &self,
        key: u64,
        keep_threshold: f64,
        abridge_threshold: f64,
    ) -> Option<f64> {
        let score = *self.entries.get(&key)?;
        if (score - keep_threshold).abs() < REASK_MARGIN
            || (score - abridge_threshold).abs() < REASK_MARGIN
        {
            return None;
        }
        Some(score)
    }

    pub fn get_raw(&self, key: u64) -> Option<f64> {
        self.entries.get(&key).copied()
    }

    pub fn insert(&mut self, key: u64, score: f64) {
        let clamped = score.clamp(0.0, 1.0);
        if self.entries.insert(key, clamped).is_none() {
            self.order.push_back(key);
            while self.entries.len() > self.max_entries {
                if let Some(oldest) = self.order.pop_front() {
                    self.entries.remove(&oldest);
                } else {
                    break;
                }
            }
        }
    }
}

/// Candidate block submitted to a `SalienceScorer`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScoreCandidate {
    pub id: String,
    pub content_key: u64,
    pub preview: String,
    pub tokens: u64,
    pub role: String,
    pub is_mutating: bool,
    pub has_error: bool,
    pub position_ratio: f64,
}

/// Request payload passed to `SalienceScorer::score`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScoreRequest {
    pub goal: String,
    pub candidates: Vec<ScoreCandidate>,
}

/// Pluggable salience scorer returning relevance scores in `[0.0, 1.0]` keyed by candidate ID.
///
/// Embedded Rust hosts (for example using `ergondev/agent-gateway`) can implement this trait
/// in a few lines to route scoring through their own SDK or local inference client:
///
/// ```rust
/// use std::collections::HashMap;
/// use agent_compaction::{CompactionError, SalienceScorer, ScoreRequest};
///
/// struct ConstantScorer(f64);
///
/// impl SalienceScorer for ConstantScorer {
///     fn score(&self, request: &ScoreRequest) -> Result<HashMap<String, f64>, CompactionError> {
///         Ok(request
///             .candidates
///             .iter()
///             .map(|c| (c.id.clone(), self.0.clamp(0.0, 1.0)))
///             .collect())
///     }
/// }
/// ```
pub trait SalienceScorer: Send + Sync {
    fn score(&self, request: &ScoreRequest) -> Result<HashMap<String, f64>, CompactionError>;
}

impl<T: SalienceScorer + ?Sized> SalienceScorer for Arc<T> {
    fn score(&self, request: &ScoreRequest) -> Result<HashMap<String, f64>, CompactionError> {
        (**self).score(request)
    }
}

/// Deterministic offline heuristic salience scorer.
///
/// Combines recency, error/failure presence, mutating-tool importance, user-turn weight,
/// and lexical overlap with the current goal.
#[derive(Debug, Clone, Copy, Default)]
pub struct HeuristicScorer;

impl SalienceScorer for HeuristicScorer {
    fn score(&self, request: &ScoreRequest) -> Result<HashMap<String, f64>, CompactionError> {
        let goal_tokens: Vec<String> = tokenize_keywords(&request.goal);
        let mut out = HashMap::with_capacity(request.candidates.len());

        for cand in &request.candidates {
            let mut score: f64 = 0.15;

            // Recency boost (0.0 to 0.35)
            score += cand.position_ratio.clamp(0.0, 1.0) * 0.35;

            // User intent and mutating tool calls carry higher baseline salience
            if cand.role == "user" {
                score += 0.20;
            }
            if cand.is_mutating {
                score += 0.25;
            }
            if cand.has_error {
                score += 0.20;
            }

            // Goal keyword overlap (0.0 to 0.25)
            if !goal_tokens.is_empty() {
                let lower = cand.preview.to_ascii_lowercase();
                let matches = goal_tokens
                    .iter()
                    .filter(|kw| lower.contains(kw.as_str()))
                    .count();
                let overlap = (matches as f64 / goal_tokens.len() as f64).min(1.0);
                score += overlap * 0.25;
            }

            out.insert(cand.id.clone(), score.clamp(0.0, 1.0));
        }

        Ok(out)
    }
}

fn tokenize_keywords(text: &str) -> Vec<String> {
    let mut words: Vec<String> = text
        .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
        .map(|w| w.to_ascii_lowercase())
        .filter(|w| w.len() >= 4)
        .collect();
    words.sort();
    words.dedup();
    words.truncate(24);
    words
}

/// Generic HTTP/HTTPS JSON salience scorer client with zero hardcoded/private defaults.
///
/// Always redacts secrets from `goal` and `candidates[].preview` before serializing any outbound
/// request payload.
///
/// Supports two wire protocols:
/// - **Generic JSON** (default): sends `POST <endpoint_url>` with redacted `ScoreRequest` JSON
///   and expects `{ "scores": { "<id>": 0.75, ... } }` or `{ "<id>": 0.75, ... }`.
/// - **SubQ `/systemone`** (detected automatically when the URL path ends with `/systemone` or
///   equals `systemone`): sends `{ "model": ..., "state": ..., "questions": ... }` and expects
///   `{ "answers": { "<id>": { "noul": 0.75 }, ... } }`.
#[derive(Clone)]
pub struct HttpSalienceScorer {
    endpoint_url: String,
    api_key: Option<String>,
    model: Option<String>,
    timeout: Duration,
    tls_config: Option<Arc<ClientConfig>>,
}

impl std::fmt::Debug for HttpSalienceScorer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HttpSalienceScorer")
            .field("endpoint_url", &self.endpoint_url)
            .field("has_api_key", &self.api_key.is_some())
            .field("model", &self.model)
            .field("timeout", &self.timeout)
            .field("has_tls_config", &self.tls_config.is_some())
            .finish()
    }
}

impl HttpSalienceScorer {
    pub fn new(endpoint_url: impl Into<String>) -> Self {
        Self {
            endpoint_url: endpoint_url.into(),
            api_key: None,
            model: None,
            timeout: Duration::from_millis(DEFAULT_SCORER_TIMEOUT_MS),
            tls_config: None,
        }
    }

    pub fn with_api_key(mut self, api_key: impl Into<String>) -> Self {
        self.api_key = Some(api_key.into());
        self
    }

    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        let trimmed = model.into().trim().to_owned();
        self.model = if trimmed.is_empty() {
            None
        } else {
            Some(trimmed)
        };
        self
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    pub fn with_tls_config(mut self, tls_config: Arc<ClientConfig>) -> Self {
        self.tls_config = Some(tls_config);
        self
    }

    pub fn endpoint_url(&self) -> &str {
        &self.endpoint_url
    }

    pub fn model(&self) -> Option<&str> {
        self.model.as_deref()
    }

    /// Convenience builder returning a [`GatewayScorer`] targeting an OpenAI-compatible
    /// `/v1/chat/completions` endpoint exposed by `agent-gateway` or a local inference server.
    ///
    /// Performs zero raw OAuth flows: callers supply an explicit endpoint URL, model name,
    /// and optional bearer API key for gateway, local, or paid endpoints.
    pub fn for_gateway(
        base_url: impl Into<String>,
        model: impl Into<String>,
        api_key: Option<impl Into<String>>,
    ) -> GatewayScorer {
        let mut cfg = GatewayScorerConfig::new(base_url, model);
        if let Some(key) = api_key {
            cfg = cfg.with_api_key(key);
        }
        cfg.build()
    }
}

/// Returns `true` when `path` targets a SubQ `/systemone` endpoint.
fn is_systemone_path(path: &str) -> bool {
    let without_query = path.split('?').next().unwrap_or(path);
    let trimmed = without_query.trim_end_matches('/').to_ascii_lowercase();
    trimmed == "systemone" || trimmed.ends_with("/systemone")
}

fn build_systemone_payload(redacted: &ScoreRequest, model: Option<&str>) -> Value {
    let model_name = model
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(DEFAULT_SYSTEMONE_SCORER_MODEL);

    let blocks: Vec<Value> = redacted
        .candidates
        .iter()
        .map(|cand| {
            serde_json::json!({
                "id": cand.id,
                "role": cand.role,
                "tokens": cand.tokens,
                "is_mutating": cand.is_mutating,
                "has_error": cand.has_error,
                "position_ratio": cand.position_ratio,
                "text": cand.preview,
            })
        })
        .collect();

    let state = redact_json_value(&serde_json::json!({
        "context": SYSTEMONE_CONTEXT,
        "goal": redacted.goal,
        "blocks": blocks,
    }));

    let mut questions = Map::with_capacity(redacted.candidates.len());
    for cand in &redacted.candidates {
        questions.insert(
            cand.id.clone(),
            serde_json::json!({
                "type": "noul",
                "instructions": format!(
                    "Block {} holds load-bearing state (decisions, edited paths, errors, constraints) that must stay in context for the goal.",
                    cand.id
                )
            }),
        );
    }

    serde_json::json!({
        "model": model_name,
        "state": state,
        "questions": Value::Object(questions),
    })
}

fn parse_systemone_scores(
    parsed: &Value,
    request: &ScoreRequest,
) -> Result<HashMap<String, f64>, CompactionError> {
    let Some(answers) = parsed.get("answers").and_then(Value::as_object) else {
        return Err(CompactionError::StrategyFailed(
            "systemone scorer response missing 'answers' object".to_owned(),
        ));
    };

    if !request.candidates.is_empty() && answers.is_empty() {
        return Err(CompactionError::StrategyFailed(
            "systemone scorer returned empty 'answers' object for non-empty request".to_owned(),
        ));
    }

    let mut scores = HashMap::with_capacity(request.candidates.len());
    for cand in &request.candidates {
        let Some(val) = answers.get(&cand.id) else {
            return Err(CompactionError::StrategyFailed(format!(
                "systemone scorer response missing answer for candidate '{}'",
                cand.id
            )));
        };
        let Some(score) = val
            .get("noul")
            .and_then(Value::as_f64)
            .filter(|s| s.is_finite())
        else {
            return Err(CompactionError::StrategyFailed(format!(
                "systemone scorer response missing finite numeric 'noul' score for candidate '{}'",
                cand.id
            )));
        };
        scores.insert(cand.id.clone(), score.clamp(0.0, 1.0));
    }
    Ok(scores)
}

impl SalienceScorer for HttpSalienceScorer {
    fn score(&self, request: &ScoreRequest) -> Result<HashMap<String, f64>, CompactionError> {
        let upstream = UpstreamUrl::parse(&self.endpoint_url)
            .map_err(|e| CompactionError::StrategyFailed(format!("invalid scorer URL: {e}")))?;
        let path = if upstream.base_path.is_empty() {
            "/"
        } else {
            upstream.base_path.as_str()
        };

        let redacted = redact_score_request(request);
        let use_systemone = is_systemone_path(path);

        let body = if use_systemone {
            let payload = build_systemone_payload(&redacted, self.model.as_deref());
            serde_json::to_vec(&payload).map_err(|e| {
                CompactionError::StrategyFailed(format!("serialize systemone request: {e}"))
            })?
        } else {
            serde_json::to_vec(&redacted).map_err(|e| {
                CompactionError::StrategyFailed(format!("serialize score request: {e}"))
            })?
        };

        let mut stream =
            UpstreamStream::connect(&upstream, self.tls_config.as_ref(), Some(self.timeout))
                .map_err(|e| {
                    CompactionError::StrategyFailed(format!(
                        "connect to scorer '{}': {e}",
                        upstream.connect_addr()
                    ))
                })?;

        let mut req_head = format!(
            "POST {path} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
            upstream.host_header,
            body.len()
        );
        if let Some(key) = &self.api_key {
            req_head.push_str(&format!("Authorization: Bearer {key}\r\n"));
        }
        req_head.push_str("\r\n");

        stream
            .write_all(req_head.as_bytes())
            .and_then(|_| stream.write_all(&body))
            .and_then(|_| stream.flush())
            .map_err(|e| CompactionError::StrategyFailed(format!("send scorer request: {e}")))?;

        let mut reader = BufReader::new(stream);
        let resp_head = read_response_head(&mut reader)
            .map_err(|e| CompactionError::StrategyFailed(format!("read scorer response: {e}")))?;

        if !(200..300).contains(&resp_head.status_code) {
            return Err(CompactionError::StrategyFailed(format!(
                "salience scorer returned HTTP {}",
                resp_head.status_code
            )));
        }

        let resp_body =
            read_response_body_bounded(&mut reader, &resp_head, MAX_SCORER_RESPONSE_BYTES)
                .map_err(|e| {
                    CompactionError::StrategyFailed(format!("read scorer response body: {e}"))
                })?;

        let parsed: Value = serde_json::from_slice(&resp_body).map_err(|e| {
            CompactionError::StrategyFailed(format!("invalid JSON from salience scorer: {e}"))
        })?;

        if use_systemone {
            return parse_systemone_scores(&parsed, &redacted);
        }

        let map_val = parsed.get("scores").unwrap_or(&parsed);
        let Some(obj) = map_val.as_object() else {
            return Err(CompactionError::StrategyFailed(
                "salience scorer response must be a JSON object of id -> score".to_owned(),
            ));
        };

        let mut scores = HashMap::new();
        for (k, v) in obj {
            if let Some(score) = v.as_f64() {
                scores.insert(k.clone(), score.clamp(0.0, 1.0));
            }
        }
        Ok(scores)
    }
}

/// Configuration for [`GatewayScorer`], targeting standard OpenAI-compatible
/// `/v1/chat/completions` endpoints exposed by `agent-gateway` or local inference servers.
///
/// This scorer never performs raw OAuth flows; it only connects to an explicit caller-supplied
/// base URL with an optional bearer API key.
#[derive(Clone)]
pub struct GatewayScorerConfig {
    pub base_url: String,
    pub model: String,
    pub api_key: Option<String>,
    pub timeout: Duration,
    pub fallback_to_heuristic: bool,
    pub tls_config: Option<Arc<ClientConfig>>,
}

impl std::fmt::Debug for GatewayScorerConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GatewayScorerConfig")
            .field("base_url", &self.base_url)
            .field("model", &self.model)
            .field("has_api_key", &self.api_key.is_some())
            .field("timeout", &self.timeout)
            .field("fallback_to_heuristic", &self.fallback_to_heuristic)
            .field("has_tls_config", &self.tls_config.is_some())
            .finish()
    }
}

impl GatewayScorerConfig {
    pub fn new(base_url: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into(),
            model: model.into(),
            api_key: None,
            timeout: Duration::from_millis(DEFAULT_SCORER_TIMEOUT_MS),
            fallback_to_heuristic: true,
            tls_config: None,
        }
    }

    pub fn with_api_key(mut self, api_key: impl Into<String>) -> Self {
        self.api_key = Some(api_key.into());
        self
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    pub fn with_fallback_to_heuristic(mut self, enabled: bool) -> Self {
        self.fallback_to_heuristic = enabled;
        self
    }

    pub fn with_tls_config(mut self, tls_config: Arc<ClientConfig>) -> Self {
        self.tls_config = Some(tls_config);
        self
    }

    pub fn completions_url(&self) -> String {
        let trimmed = self.base_url.trim().trim_end_matches('/');
        if trimmed.ends_with("/v1/chat/completions") {
            trimmed.to_owned()
        } else if trimmed.ends_with("/v1") {
            format!("{trimmed}/chat/completions")
        } else {
            format!("{trimmed}/v1/chat/completions")
        }
    }

    pub fn build(self) -> GatewayScorer {
        GatewayScorer { config: self }
    }
}

/// Ready-to-use `SalienceScorer` targeting OpenAI-compatible `/v1/chat/completions` endpoints
/// exposed by `agent-gateway` or local inference servers.
///
/// By default (`fallback_to_heuristic = true`), network, HTTP, timeout, and JSON parse errors
/// fail open to deterministic local [`HeuristicScorer`] scoring.
#[derive(Debug, Clone)]
pub struct GatewayScorer {
    config: GatewayScorerConfig,
}

impl GatewayScorer {
    pub fn new(config: GatewayScorerConfig) -> Self {
        Self { config }
    }

    pub fn config(&self) -> &GatewayScorerConfig {
        &self.config
    }

    pub fn completions_url(&self) -> String {
        self.config.completions_url()
    }

    fn score_remote(
        &self,
        request: &ScoreRequest,
    ) -> Result<HashMap<String, f64>, CompactionError> {
        let endpoint = self.completions_url();
        let upstream = UpstreamUrl::parse(&endpoint).map_err(|e| {
            CompactionError::StrategyFailed(format!("invalid gateway scorer URL: {e}"))
        })?;
        let path = if upstream.base_path.is_empty() {
            "/v1/chat/completions"
        } else {
            upstream.base_path.as_str()
        };

        let redacted = redact_score_request(request);
        let request_json = serde_json::to_string(&redacted).map_err(|e| {
            CompactionError::StrategyFailed(format!("serialize score request: {e}"))
        })?;

        let payload = serde_json::json!({
            "model": self.config.model,
            "temperature": 0.0,
            "response_format": { "type": "json_object" },
            "messages": [
                {
                    "role": "system",
                    "content": "Score each candidate message for relevance to the goal on a scale from 0.0 to 1.0. Respond ONLY with a JSON object of the form {\"scores\":{\"<id>\":<float>}}."
                },
                {
                    "role": "user",
                    "content": request_json
                }
            ]
        });

        let body = serde_json::to_vec(&payload).map_err(|e| {
            CompactionError::StrategyFailed(format!("serialize gateway scorer payload: {e}"))
        })?;

        let mut stream = UpstreamStream::connect(
            &upstream,
            self.config.tls_config.as_ref(),
            Some(self.config.timeout),
        )
        .map_err(|e| {
            CompactionError::StrategyFailed(format!(
                "connect to gateway scorer '{}': {e}",
                upstream.connect_addr()
            ))
        })?;

        let mut req_head = format!(
            "POST {path} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
            upstream.host_header,
            body.len()
        );
        if let Some(key) = &self.config.api_key {
            req_head.push_str(&format!("Authorization: Bearer {key}\r\n"));
        }
        req_head.push_str("\r\n");

        stream
            .write_all(req_head.as_bytes())
            .and_then(|_| stream.write_all(&body))
            .and_then(|_| stream.flush())
            .map_err(|e| {
                CompactionError::StrategyFailed(format!("send gateway scorer request: {e}"))
            })?;

        let mut reader = BufReader::new(stream);
        let resp_head = read_response_head(&mut reader).map_err(|e| {
            CompactionError::StrategyFailed(format!("read gateway scorer response: {e}"))
        })?;

        if !(200..300).contains(&resp_head.status_code) {
            return Err(CompactionError::StrategyFailed(format!(
                "gateway scorer returned HTTP {}",
                resp_head.status_code
            )));
        }

        let resp_body =
            read_response_body_bounded(&mut reader, &resp_head, MAX_SCORER_RESPONSE_BYTES)
                .map_err(|e| {
                    CompactionError::StrategyFailed(format!(
                        "read gateway scorer response body: {e}"
                    ))
                })?;

        parse_gateway_completion_scores(&resp_body)
    }
}

impl SalienceScorer for GatewayScorer {
    fn score(&self, request: &ScoreRequest) -> Result<HashMap<String, f64>, CompactionError> {
        match self.score_remote(request) {
            Ok(scores) => Ok(scores),
            Err(err) if self.config.fallback_to_heuristic => {
                HeuristicScorer.score(request).or(Err(err))
            }
            Err(err) => Err(err),
        }
    }
}

fn parse_gateway_completion_scores(
    resp_body: &[u8],
) -> Result<HashMap<String, f64>, CompactionError> {
    let envelope: Value = serde_json::from_slice(resp_body).map_err(|e| {
        CompactionError::StrategyFailed(format!("invalid JSON from gateway scorer: {e}"))
    })?;

    let content = envelope
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|choices| choices.first())
        .and_then(|choice| choice.get("message"))
        .and_then(|msg| msg.get("content"))
        .and_then(Value::as_str)
        .ok_or_else(|| {
            CompactionError::StrategyFailed(
                "gateway scorer response missing choices[0].message.content string".to_owned(),
            )
        })?;

    let json_text = strip_markdown_json_fence(content);
    let parsed: Value = serde_json::from_str(json_text).map_err(|e| {
        CompactionError::StrategyFailed(format!(
            "invalid JSON score map in gateway scorer content: {e}"
        ))
    })?;

    let map_val = parsed.get("scores").unwrap_or(&parsed);
    let Some(obj) = map_val.as_object() else {
        return Err(CompactionError::StrategyFailed(
            "gateway scorer content must be a JSON object of id -> score".to_owned(),
        ));
    };

    let mut scores = HashMap::new();
    for (k, v) in obj {
        if let Some(score) = v.as_f64() {
            scores.insert(k.clone(), score.clamp(0.0, 1.0));
        }
    }
    Ok(scores)
}

fn strip_markdown_json_fence(text: &str) -> &str {
    let trimmed = text.trim();
    if let Some(rest) = trimmed.strip_prefix("```") {
        let after_lang = rest
            .strip_prefix("json")
            .or_else(|| rest.strip_prefix("JSON"))
            .unwrap_or(rest);
        if let Some(end) = after_lang.rfind("```") {
            return after_lang[..end].trim();
        }
    }
    trimmed
}

/// Ordered failover chain of `SalienceScorer` implementations.
///
/// Tries each scorer in order and returns the first successful score map. When terminated with
/// `HeuristicScorer`, this guarantees fail-open scoring on network, HTTP, timeout, or JSON errors.
pub struct ChainedSalienceScorer {
    scorers: Vec<Box<dyn SalienceScorer>>,
}

impl ChainedSalienceScorer {
    pub fn new(scorers: Vec<Box<dyn SalienceScorer>>) -> Self {
        Self { scorers }
    }
}

impl SalienceScorer for ChainedSalienceScorer {
    fn score(&self, request: &ScoreRequest) -> Result<HashMap<String, f64>, CompactionError> {
        let mut last_err = None;
        for scorer in &self.scorers {
            match scorer.score(request) {
                Ok(scores) => return Ok(scores),
                Err(err) => last_err = Some(err),
            }
        }
        Err(last_err.unwrap_or_else(|| {
            CompactionError::StrategyFailed("no salience scorers configured".to_owned())
        }))
    }
}

/// Resolved CLI / environment configuration for pluggable HTTP salience scoring.
#[derive(Clone, PartialEq, Eq)]
pub struct ScorerConfig {
    pub scorer_url: Option<String>,
    pub scorer_fallback_url: Option<String>,
    pub model: Option<String>,
    pub timeout_ms: u64,
    pub ca_cert: Option<PathBuf>,
    pub api_key: Option<String>,
}

impl std::fmt::Debug for ScorerConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScorerConfig")
            .field("scorer_url", &self.scorer_url)
            .field("scorer_fallback_url", &self.scorer_fallback_url)
            .field("model", &self.model)
            .field("timeout_ms", &self.timeout_ms)
            .field("ca_cert", &self.ca_cert)
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .finish()
    }
}

impl Default for ScorerConfig {
    fn default() -> Self {
        Self {
            scorer_url: None,
            scorer_fallback_url: None,
            model: None,
            timeout_ms: DEFAULT_SCORER_TIMEOUT_MS,
            ca_cert: None,
            api_key: None,
        }
    }
}

impl ScorerConfig {
    /// Resolves scorer settings from explicit CLI arguments and environment variables,
    /// with zero private defaults.
    pub fn resolve(
        scorer_url: Option<String>,
        scorer_fallback_url: Option<String>,
        timeout_ms: Option<u64>,
        ca_cert: Option<PathBuf>,
    ) -> Result<Self, String> {
        Self::resolve_with_api_key_file(scorer_url, scorer_fallback_url, timeout_ms, ca_cert, None)
    }

    /// Resolves scorer settings including an explicit `--scorer-api-key-file` path.
    ///
    /// Bearer token precedence:
    /// 1. Explicit `scorer_api_key_file` CLI argument
    /// 2. `AGENT_COMPACTION_SCORER_API_KEY_FILE` environment variable
    /// 3. `AGENT_COMPACTION_SCORER_API_KEY` environment variable
    pub fn resolve_with_api_key_file(
        scorer_url: Option<String>,
        scorer_fallback_url: Option<String>,
        timeout_ms: Option<u64>,
        ca_cert: Option<PathBuf>,
        scorer_api_key_file: Option<PathBuf>,
    ) -> Result<Self, String> {
        let scorer_url = scorer_url
            .or_else(|| env_non_empty(ENV_AGENT_COMPACTION_SCORER_URL))
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty());

        let scorer_fallback_url = scorer_fallback_url
            .or_else(|| env_non_empty(ENV_AGENT_COMPACTION_SCORER_FALLBACK_URL))
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty());

        let resolved_timeout = match timeout_ms {
            Some(ms) => ms,
            None => match env_non_empty(ENV_AGENT_COMPACTION_SCORER_TIMEOUT_MS) {
                Some(raw) => raw.parse::<u64>().map_err(|e| {
                    format!("invalid {ENV_AGENT_COMPACTION_SCORER_TIMEOUT_MS} '{raw}': {e}")
                })?,
                None => DEFAULT_SCORER_TIMEOUT_MS,
            },
        };

        let ca_cert =
            ca_cert.or_else(|| env_non_empty(ENV_AGENT_COMPACTION_CA_CERT).map(PathBuf::from));

        let model = env_non_empty(ENV_AGENT_COMPACTION_SCORER_MODEL);

        let api_key = resolve_scorer_api_key(
            scorer_api_key_file,
            env_non_empty(ENV_AGENT_COMPACTION_SCORER_API_KEY_FILE).map(PathBuf::from),
            env_non_empty(ENV_AGENT_COMPACTION_SCORER_API_KEY),
        )?;

        if let Some(url) = &scorer_url {
            UpstreamUrl::parse(url).map_err(|e| format!("invalid --scorer-url '{url}': {e}"))?;
        }
        if let Some(url) = &scorer_fallback_url {
            UpstreamUrl::parse(url)
                .map_err(|e| format!("invalid --scorer-fallback-url '{url}': {e}"))?;
        }

        Ok(Self {
            scorer_url,
            scorer_fallback_url,
            model,
            timeout_ms: resolved_timeout.max(1),
            ca_cert,
            api_key,
        })
    }

    /// Builds a fail-open `SalienceScorer`: primary HTTP scorer (if set) -> fallback HTTP scorer
    /// (if set) -> local `HeuristicScorer`.
    pub fn build_scorer(
        &self,
        tls_config: Option<Arc<ClientConfig>>,
    ) -> Result<Box<dyn SalienceScorer>, String> {
        let Some(primary_url) = &self.scorer_url else {
            return Ok(Box::new(HeuristicScorer));
        };

        let primary_parsed = UpstreamUrl::parse(primary_url)
            .map_err(|e| format!("invalid --scorer-url '{primary_url}': {e}"))?;

        let needs_tls = primary_url.starts_with("https://")
            || self
                .scorer_fallback_url
                .as_deref()
                .is_some_and(|u| u.starts_with("https://"));

        let resolved_tls = match tls_config {
            Some(cfg) => Some(cfg),
            None if needs_tls || self.ca_cert.is_some() => {
                Some(build_tls_client_config(self.ca_cert.as_deref())?)
            }
            None => None,
        };

        let timeout = Duration::from_millis(self.timeout_ms);
        let mut chain: Vec<Box<dyn SalienceScorer>> = Vec::new();

        let mut primary = HttpSalienceScorer::new(primary_url.clone()).with_timeout(timeout);
        if let Some(model) = &self.model {
            primary = primary.with_model(model.clone());
        }
        if let Some(key) = &self.api_key {
            primary = primary.with_api_key(key.clone());
        }
        if let Some(cfg) = &resolved_tls {
            primary = primary.with_tls_config(Arc::clone(cfg));
        }
        chain.push(Box::new(primary));

        if let Some(fallback_url) = &self.scorer_fallback_url {
            let fallback_parsed = UpstreamUrl::parse(fallback_url)
                .map_err(|e| format!("invalid --scorer-fallback-url '{fallback_url}': {e}"))?;
            let same_origin = primary_parsed.tls == fallback_parsed.tls
                && primary_parsed
                    .host
                    .eq_ignore_ascii_case(&fallback_parsed.host)
                && primary_parsed.port == fallback_parsed.port;

            let mut fallback = HttpSalienceScorer::new(fallback_url.clone()).with_timeout(timeout);
            if let Some(model) = &self.model {
                fallback = fallback.with_model(model.clone());
            }
            if same_origin && let Some(key) = &self.api_key {
                fallback = fallback.with_api_key(key.clone());
            }
            if let Some(cfg) = &resolved_tls {
                fallback = fallback.with_tls_config(Arc::clone(cfg));
            }
            chain.push(Box::new(fallback));
        }

        chain.push(Box::new(HeuristicScorer));
        Ok(Box::new(ChainedSalienceScorer::new(chain)))
    }
}

fn read_scorer_api_key_file(path: &std::path::Path, source: &str) -> Result<String, String> {
    let file = std::fs::File::open(path)
        .map_err(|e| format!("failed to read {source} '{}': {e}", path.display()))?;
    let mut raw = String::new();
    file.take(MAX_SCORER_API_KEY_FILE_BYTES + 1)
        .read_to_string(&mut raw)
        .map_err(|e| format!("failed to read {source} '{}': {e}", path.display()))?;
    if raw.len() as u64 > MAX_SCORER_API_KEY_FILE_BYTES {
        return Err(format!(
            "{source} exceeds maximum allowed size of {MAX_SCORER_API_KEY_FILE_BYTES} bytes"
        ));
    }
    validate_scorer_api_key(&raw, source)
}

fn validate_scorer_api_key(raw: &str, source: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(format!("{source} is empty"));
    }
    if trimmed.contains('\r') || trimmed.contains('\n') {
        return Err(format!("{source} must not contain CR or LF characters"));
    }
    if trimmed.bytes().any(|b| b.is_ascii_control()) {
        return Err(format!(
            "{source} must not contain ASCII control characters"
        ));
    }
    Ok(trimmed.to_owned())
}

fn resolve_scorer_api_key(
    cli_file: Option<PathBuf>,
    env_file: Option<PathBuf>,
    env_key: Option<String>,
) -> Result<Option<String>, String> {
    if let Some(path) = cli_file {
        return read_scorer_api_key_file(&path, "--scorer-api-key-file").map(Some);
    }
    if let Some(path) = env_file {
        return read_scorer_api_key_file(&path, ENV_AGENT_COMPACTION_SCORER_API_KEY_FILE).map(Some);
    }
    if let Some(raw) = env_key {
        return validate_scorer_api_key(&raw, ENV_AGENT_COMPACTION_SCORER_API_KEY).map(Some);
    }
    Ok(None)
}

fn env_non_empty(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|v| v.trim().to_owned())
        .filter(|v| !v.is_empty())
}

/// Adjusts estimated token counts using real provider usage reports via exponential smoothing.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ScaleCalibrator {
    scale: f64,
    alpha: f64,
    min_scale: f64,
    max_scale: f64,
    observations: u64,
}

impl Default for ScaleCalibrator {
    fn default() -> Self {
        Self::new()
    }
}

impl ScaleCalibrator {
    pub fn new() -> Self {
        Self {
            scale: 1.0,
            alpha: 0.3,
            min_scale: 0.25,
            max_scale: 4.0,
            observations: 0,
        }
    }

    pub fn with_smoothing(mut self, alpha: f64) -> Self {
        self.alpha = alpha.clamp(0.01, 1.0);
        self
    }

    pub fn scale(&self) -> f64 {
        self.scale
    }

    pub fn observations(&self) -> u64 {
        self.observations
    }

    /// Updates the calibration multiplier from an `(estimated, actual)` token pair.
    pub fn observe(&mut self, estimated_tokens: u64, actual_tokens: u64) {
        if estimated_tokens == 0 || actual_tokens == 0 {
            return;
        }
        let ratio =
            (actual_tokens as f64 / estimated_tokens as f64).clamp(self.min_scale, self.max_scale);
        if self.observations == 0 {
            self.scale = ratio;
        } else {
            self.scale = (self.scale * (1.0 - self.alpha) + ratio * self.alpha)
                .clamp(self.min_scale, self.max_scale);
        }
        self.observations = self.observations.saturating_add(1);
    }

    /// Applies the current calibration factor to a raw token estimate.
    pub fn calibrate(&self, estimated_tokens: u64) -> u64 {
        if estimated_tokens == 0 {
            return 0;
        }
        ((estimated_tokens as f64) * self.scale).round().max(1.0) as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scorer_config_reads_and_trims_api_key_file() {
        let dir = tempfile::tempdir().expect("tempdir");
        let key_path = dir.path().join("scorer.token");
        std::fs::write(&key_path, "  secret-token-value \n").expect("write key");

        let cfg = ScorerConfig::resolve_with_api_key_file(
            Some("http://127.0.0.1:9100/score".to_owned()),
            None,
            None,
            None,
            Some(key_path),
        )
        .expect("resolve scorer config");

        assert_eq!(cfg.api_key.as_deref(), Some("secret-token-value"));
    }

    #[test]
    fn scorer_config_errors_on_missing_or_empty_api_key_file() {
        let dir = tempfile::tempdir().expect("tempdir");
        let missing = dir.path().join("does-not-exist.token");
        let missing_err = ScorerConfig::resolve_with_api_key_file(
            Some("http://127.0.0.1:9100/score".to_owned()),
            None,
            None,
            None,
            Some(missing),
        )
        .expect_err("missing file must fail");
        assert!(missing_err.contains("--scorer-api-key-file"));

        let empty = dir.path().join("empty.token");
        std::fs::write(&empty, "  \n\t\r\n").expect("write empty");
        let empty_err = ScorerConfig::resolve_with_api_key_file(
            Some("http://127.0.0.1:9100/score".to_owned()),
            None,
            None,
            None,
            Some(empty),
        )
        .expect_err("empty file must fail");
        assert!(empty_err.contains("empty"));
    }

    #[test]
    fn scorer_config_rejects_crlf_in_api_key() {
        let dir = tempfile::tempdir().expect("tempdir");
        let bad_lf = dir.path().join("bad-lf.token");
        std::fs::write(&bad_lf, "part1\npart2").expect("write lf");
        let err_lf = ScorerConfig::resolve_with_api_key_file(
            Some("http://127.0.0.1:9100/score".to_owned()),
            None,
            None,
            None,
            Some(bad_lf),
        )
        .expect_err("LF inside token must fail");
        assert!(err_lf.contains("CR or LF"));
        assert!(!err_lf.contains("part1"));
        assert!(!err_lf.contains("part2"));

        let bad_cr = dir.path().join("bad-cr.token");
        std::fs::write(&bad_cr, "part1\rpart2").expect("write cr");
        let err_cr = ScorerConfig::resolve_with_api_key_file(
            Some("http://127.0.0.1:9100/score".to_owned()),
            None,
            None,
            None,
            Some(bad_cr),
        )
        .expect_err("CR inside token must fail");
        assert!(err_cr.contains("CR or LF"));
        assert!(!err_cr.contains("part1"));
        assert!(!err_cr.contains("part2"));
    }

    #[test]
    fn scorer_config_debug_redacts_api_key() {
        let cfg = ScorerConfig {
            scorer_url: Some("http://127.0.0.1:9100/score".to_owned()),
            api_key: Some("secret-token".to_owned()),
            ..ScorerConfig::default()
        };
        let rendered = format!("{cfg:?}");
        assert!(!rendered.contains("secret-token"));
        assert!(rendered.contains("[REDACTED]"));
    }

    #[test]
    fn resolve_scorer_api_key_respects_precedence() {
        let dir = tempfile::tempdir().expect("tempdir");
        let cli_path = dir.path().join("cli.token");
        let env_path = dir.path().join("env.token");
        std::fs::write(&cli_path, "from-cli\n").expect("write cli");
        std::fs::write(&env_path, "from-env-file\n").expect("write env");

        assert_eq!(
            resolve_scorer_api_key(
                Some(cli_path),
                Some(env_path.clone()),
                Some("from-env-key".to_owned())
            )
            .unwrap()
            .as_deref(),
            Some("from-cli")
        );
        assert_eq!(
            resolve_scorer_api_key(None, Some(env_path), Some("from-env-key".to_owned()))
                .unwrap()
                .as_deref(),
            Some("from-env-file")
        );
        assert_eq!(
            resolve_scorer_api_key(None, None, Some("from-env-key".to_owned()))
                .unwrap()
                .as_deref(),
            Some("from-env-key")
        );
        assert_eq!(resolve_scorer_api_key(None, None, None).unwrap(), None);
    }

    #[test]
    fn scorer_config_rejects_oversized_and_control_char_api_keys() {
        let dir = tempfile::tempdir().expect("tempdir");
        let big = dir.path().join("big.token");
        std::fs::write(&big, "a".repeat(MAX_SCORER_API_KEY_FILE_BYTES as usize + 1))
            .expect("write big");
        let big_err = read_scorer_api_key_file(&big, "--scorer-api-key-file")
            .expect_err("oversized file must fail");
        assert!(big_err.contains("exceeds maximum"));

        let ctrl_err = validate_scorer_api_key("good\x07bad", "--scorer-api-key-file")
            .expect_err("control char must fail");
        assert!(ctrl_err.contains("control characters"));
        assert!(!ctrl_err.contains("good"));
    }

    #[test]
    fn systemone_path_detection_handles_queries_and_trailing_slashes() {
        assert!(is_systemone_path("/v1/systemone"));
        assert!(is_systemone_path("/gateway/systemone/"));
        assert!(is_systemone_path("/SYSTEMONE?foo=bar"));
        assert!(is_systemone_path("systemone"));
        assert!(!is_systemone_path("/score"));
        assert!(!is_systemone_path("/v1/systemone/extra"));
    }

    #[test]
    fn parse_systemone_scores_clamps_and_requires_complete_finite_noul_answers() {
        let req = ScoreRequest {
            goal: "test".to_owned(),
            candidates: vec![
                ScoreCandidate {
                    id: "g0".to_owned(),
                    content_key: 1,
                    preview: "a".to_owned(),
                    tokens: 5,
                    role: "assistant".to_owned(),
                    is_mutating: false,
                    has_error: false,
                    position_ratio: 0.2,
                },
                ScoreCandidate {
                    id: "g1".to_owned(),
                    content_key: 2,
                    preview: "b".to_owned(),
                    tokens: 5,
                    role: "user".to_owned(),
                    is_mutating: false,
                    has_error: false,
                    position_ratio: 0.8,
                },
            ],
        };

        let ok = serde_json::json!({
            "model": "subq-snap-latest",
            "answers": {
                "g0": {"noul": 1.25},
                "g1": {"noul": -0.1}
            }
        });
        let scores = parse_systemone_scores(&ok, &req).expect("parse answers");
        assert_eq!(scores.get("g0"), Some(&1.0));
        assert_eq!(scores.get("g1"), Some(&0.0));

        let missing = serde_json::json!({"scores": {"g0": 0.5}});
        let err = parse_systemone_scores(&missing, &req).expect_err("missing answers must fail");
        assert!(err.to_string().contains("answers"));

        let empty = serde_json::json!({"answers": {}});
        assert!(parse_systemone_scores(&empty, &req).is_err());

        let partial = serde_json::json!({"answers": {"g0": {"noul": 0.5}}});
        assert!(parse_systemone_scores(&partial, &req).is_err());

        let null_noul = serde_json::json!({"answers": {"g0": {"noul": null}, "g1": {"noul": 0.5}}});
        assert!(parse_systemone_scores(&null_noul, &req).is_err());
    }
}
