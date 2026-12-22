pub mod compress;
pub mod groups;
pub mod strategy;

use std::collections::{HashMap, VecDeque};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::engine::CompactionError;

pub use compress::{
    abridge_message, fold_short_narration, truncate_tool_result_preserving_failures,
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

/// Generic HTTP JSON salience scorer client with zero hardcoded/private defaults.
///
/// Sends `POST <endpoint_url>` with `ScoreRequest` JSON and expects either:
/// - `{ "scores": { "<id>": 0.75, ... } }`, or
/// - `{ "<id>": 0.75, ... }`.
#[derive(Debug, Clone)]
pub struct HttpSalienceScorer {
    endpoint_url: String,
    api_key: Option<String>,
    timeout: Duration,
}

impl HttpSalienceScorer {
    pub fn new(endpoint_url: impl Into<String>) -> Self {
        Self {
            endpoint_url: endpoint_url.into(),
            api_key: None,
            timeout: Duration::from_secs(5),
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

    pub fn endpoint_url(&self) -> &str {
        &self.endpoint_url
    }
}

impl SalienceScorer for HttpSalienceScorer {
    fn score(&self, request: &ScoreRequest) -> Result<HashMap<String, f64>, CompactionError> {
        let (host_port, path) = parse_http_url(&self.endpoint_url)?;
        let body = serde_json::to_vec(request).map_err(|e| {
            CompactionError::StrategyFailed(format!("serialize score request: {e}"))
        })?;

        let mut stream = TcpStream::connect(&host_port).map_err(|e| {
            CompactionError::StrategyFailed(format!("connect to scorer '{host_port}': {e}"))
        })?;
        let _ = stream.set_read_timeout(Some(self.timeout));
        let _ = stream.set_write_timeout(Some(self.timeout));

        let mut req_head = format!(
            "POST {path} HTTP/1.1\r\nHost: {host_port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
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

        let mut response_bytes = Vec::new();
        stream
            .read_to_end(&mut response_bytes)
            .map_err(|e| CompactionError::StrategyFailed(format!("read scorer response: {e}")))?;

        let response_str = String::from_utf8_lossy(&response_bytes);
        let Some((headers, resp_body)) = response_str.split_once("\r\n\r\n") else {
            return Err(CompactionError::StrategyFailed(
                "malformed HTTP response from salience scorer".to_owned(),
            ));
        };

        let status_line = headers.lines().next().unwrap_or_default();
        let status_code: u16 = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        if !(200..300).contains(&status_code) {
            return Err(CompactionError::StrategyFailed(format!(
                "salience scorer returned HTTP {status_code}"
            )));
        }

        let parsed: Value = serde_json::from_str(resp_body.trim()).map_err(|e| {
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

fn parse_http_url(url: &str) -> Result<(String, String), CompactionError> {
    let Some(rest) = url.strip_prefix("http://") else {
        return Err(CompactionError::StrategyFailed(format!(
            "unsupported scorer URL scheme (expected http://): {url}"
        )));
    };
    let (authority, path) = match rest.split_once('/') {
        Some((auth, p)) => (auth, format!("/{p}")),
        None => (rest, "/".to_owned()),
    };
    if authority.is_empty() {
        return Err(CompactionError::StrategyFailed(
            "scorer URL missing host".to_owned(),
        ));
    }
    let host_port = if authority.contains(':') {
        authority.to_owned()
    } else {
        format!("{authority}:80")
    };
    Ok((host_port, path))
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
