pub mod compress;
pub mod groups;
pub mod strategy;

use std::collections::{HashMap, VecDeque};
use std::io::{BufReader, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use rustls::ClientConfig;
use serde::{Deserialize, Serialize};
use serde_json::Value;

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

/// Environment variable configuring an optional PEM CA bundle for HTTPS upstreams and scorers.
pub const ENV_AGENT_COMPACTION_CA_CERT: &str = "AGENT_COMPACTION_CA_CERT";

/// Default timeout in milliseconds for HTTP salience scorer requests.
pub const DEFAULT_SCORER_TIMEOUT_MS: u64 = 4_000;

/// Maximum response body size accepted from an HTTP salience scorer (2 MiB).
const MAX_SCORER_RESPONSE_BYTES: usize = 2 * 1024 * 1024;

pub use compress::{
    PrescoreTransformOutput, abridge_message, apply_profile_prescore_transform,
    fold_short_narration, is_role_contract_message, truncate_tool_result_preserving_failures,
};
pub use groups::{AtomicGroup, build_atomic_groups, is_mutating_tool_name, safe_tail_start};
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
pub trait SalienceScorer: Send + Sync {
    fn score(&self, request: &ScoreRequest) -> Result<HashMap<String, f64>, CompactionError>;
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
/// Sends `POST <endpoint_url>` with `ScoreRequest` JSON and expects either:
/// - `{ "scores": { "<id>": 0.75, ... } }`, or
/// - `{ "<id>": 0.75, ... }`.
#[derive(Clone)]
pub struct HttpSalienceScorer {
    endpoint_url: String,
    api_key: Option<String>,
    timeout: Duration,
    tls_config: Option<Arc<ClientConfig>>,
}

impl std::fmt::Debug for HttpSalienceScorer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HttpSalienceScorer")
            .field("endpoint_url", &self.endpoint_url)
            .field("has_api_key", &self.api_key.is_some())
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
            timeout: Duration::from_millis(DEFAULT_SCORER_TIMEOUT_MS),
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

    pub fn with_tls_config(mut self, tls_config: Arc<ClientConfig>) -> Self {
        self.tls_config = Some(tls_config);
        self
    }

    pub fn endpoint_url(&self) -> &str {
        &self.endpoint_url
    }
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

        let body = serde_json::to_vec(request).map_err(|e| {
            CompactionError::StrategyFailed(format!("serialize score request: {e}"))
        })?;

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
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScorerConfig {
    pub scorer_url: Option<String>,
    pub scorer_fallback_url: Option<String>,
    pub timeout_ms: u64,
    pub ca_cert: Option<PathBuf>,
}

impl Default for ScorerConfig {
    fn default() -> Self {
        Self {
            scorer_url: None,
            scorer_fallback_url: None,
            timeout_ms: DEFAULT_SCORER_TIMEOUT_MS,
            ca_cert: None,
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
            timeout_ms: resolved_timeout.max(1),
            ca_cert,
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
        if let Some(cfg) = &resolved_tls {
            primary = primary.with_tls_config(Arc::clone(cfg));
        }
        chain.push(Box::new(primary));

        if let Some(fallback_url) = &self.scorer_fallback_url {
            let mut fallback = HttpSalienceScorer::new(fallback_url.clone()).with_timeout(timeout);
            if let Some(cfg) = &resolved_tls {
                fallback = fallback.with_tls_config(Arc::clone(cfg));
            }
            chain.push(Box::new(fallback));
        }

        chain.push(Box::new(HeuristicScorer));
        Ok(Box::new(ChainedSalienceScorer::new(chain)))
    }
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
