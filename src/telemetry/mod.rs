use std::env;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::engine::CompactionResult;
use crate::hooks::{CompactionOutcome, CompactionTrigger, ProviderKind};

/// Environment variable specifying an optional append-only JSONL compaction telemetry log path.
pub const ENV_AGENT_COMPACTION_LOG: &str = "AGENT_COMPACTION_LOG";

/// Environment variable overriding the schema identifier recorded in JSONL telemetry events.
pub const ENV_AGENT_COMPACTION_LOG_SCHEMA: &str = "AGENT_COMPACTION_LOG_SCHEMA";

/// Default telemetry event schema identifier.
pub const DEFAULT_TELEMETRY_SCHEMA: &str = "agent-compaction/v1";

/// Structured JSONL telemetry event emitted for each compaction attempt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactionTelemetryEvent {
    pub schema: String,
    pub timestamp: String,
    pub compaction_id: String,
    pub session_id: String,
    pub provider: ProviderKind,
    pub model: String,
    pub trigger: CompactionTrigger,
    pub outcome: CompactionOutcome,
    pub tokens_before: u64,
    pub tokens_after: u64,
    pub duration_ms: u64,
    pub protected_count: usize,
    pub dropped_count: usize,
    pub rehydrated_count: usize,
}

impl CompactionTelemetryEvent {
    /// Builds a telemetry event from a completed `CompactionResult`.
    pub fn from_result(
        schema: impl Into<String>,
        session_id: impl Into<String>,
        provider: ProviderKind,
        model: impl Into<String>,
        trigger: CompactionTrigger,
        result: &CompactionResult,
    ) -> Self {
        Self {
            schema: schema.into(),
            timestamp: current_utc_rfc3339(),
            compaction_id: result.compaction_id.clone(),
            session_id: session_id.into(),
            provider,
            model: model.into(),
            trigger,
            outcome: result.outcome,
            tokens_before: result.tokens_before,
            tokens_after: result.tokens_after,
            duration_ms: result.duration_ms,
            protected_count: result.protected_count,
            dropped_count: result.dropped_count,
            rehydrated_count: result.rehydrate_blocks.len(),
        }
    }
}

/// Thread-safe append-only JSONL telemetry sink.
#[derive(Debug)]
pub struct TelemetrySink {
    path: PathBuf,
    schema: String,
    lock: Mutex<()>,
}

impl TelemetrySink {
    /// Creates a sink writing to `path` with the given `schema` identifier.
    pub fn new(path: impl Into<PathBuf>, schema: impl Into<String>) -> Self {
        let schema = schema.into();
        let schema = if schema.trim().is_empty() {
            DEFAULT_TELEMETRY_SCHEMA.to_owned()
        } else {
            schema
        };
        Self {
            path: path.into(),
            schema,
            lock: Mutex::new(()),
        }
    }

    /// Creates a sink from CLI overrides or environment variables (`AGENT_COMPACTION_LOG` and
    /// `AGENT_COMPACTION_LOG_SCHEMA`). Returns `None` if no log file path is configured.
    pub fn from_options(log_file: Option<PathBuf>, log_schema: Option<String>) -> Option<Self> {
        let path = log_file.or_else(|| {
            env::var(ENV_AGENT_COMPACTION_LOG)
                .ok()
                .map(|v| v.trim().to_owned())
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        })?;

        let schema = log_schema
            .filter(|v| !v.trim().is_empty())
            .or_else(|| {
                env::var(ENV_AGENT_COMPACTION_LOG_SCHEMA)
                    .ok()
                    .map(|v| v.trim().to_owned())
                    .filter(|v| !v.is_empty())
            })
            .unwrap_or_else(|| DEFAULT_TELEMETRY_SCHEMA.to_owned());

        Some(Self::new(path, schema))
    }

    /// Creates a sink purely from environment variables, if `AGENT_COMPACTION_LOG` is set.
    pub fn from_env() -> Option<Self> {
        Self::from_options(None, None)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn schema(&self) -> &str {
        &self.schema
    }

    /// Appends a single JSONL telemetry record to disk.
    pub fn record(&self, event: &CompactionTelemetryEvent) -> io::Result<()> {
        self.record_serializable(event)
    }

    /// Appends any JSON-serializable telemetry event as a single JSONL line.
    pub fn record_serializable<T: Serialize>(&self, event: &T) -> io::Result<()> {
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(parent) = self.path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let mut line = serde_json::to_string(event)
            .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;
        line.push('\n');

        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;
        file.write_all(line.as_bytes())?;
        file.flush()
    }

    /// Convenience helper that builds a `CompactionTelemetryEvent` with this sink's schema
    /// and appends it to disk.
    pub fn record_result(
        &self,
        session_id: impl Into<String>,
        provider: ProviderKind,
        model: impl Into<String>,
        trigger: CompactionTrigger,
        result: &CompactionResult,
    ) -> io::Result<CompactionTelemetryEvent> {
        let event = CompactionTelemetryEvent::from_result(
            self.schema.clone(),
            session_id,
            provider,
            model,
            trigger,
            result,
        );
        self.record(&event)?;
        Ok(event)
    }
}

/// Formats the current wall-clock time as an RFC-3339 UTC timestamp with millisecond precision.
pub fn current_utc_rfc3339() -> String {
    let duration = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let total_secs = duration.as_secs();
    let millis = duration.subsec_millis();

    let days = (total_secs / 86_400) as i64;
    let secs_of_day = total_secs % 86_400;
    let hour = secs_of_day / 3_600;
    let minute = (secs_of_day % 3_600) / 60;
    let second = secs_of_day % 60;

    let (year, month, day) = civil_from_days(days);
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{millis:03}Z")
}

/// Howard Hinnant's civil-from-days algorithm (days since 1970-01-01 -> UTC Y-M-D).
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    (year, m as u32, d as u32)
}
