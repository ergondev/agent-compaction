mod budgeted_json;

use std::collections::HashSet;
use std::env;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, IsTerminal, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use self::budgeted_json::{
    BoundedMessageRing, ParsedHookStdin, StreamedDocumentOutcome, parse_hook_stdin_reader_budgeted,
    parse_value_budgeted, stream_single_json_transcript,
};
use crate::config::BudgetTier;
use crate::hooks::{
    CompactionTrigger, HOOK_SCHEMA_VERSION_V1, HookDiscoveryConfig, HookEvent, HookRunner,
    PreCompactInput, ProviderKind, SkillRef,
};
use crate::reload::{StateStore, TranscriptWatermark, truncate_utf8_prefix};
use crate::scoring::groups::message_has_mutating_tool;
use crate::scoring::{
    HeuristicScorer, SalienceScorer, ScoreCandidate, ScoreRequest, ScorerConfig, fnv1a_64,
    redact_secrets,
};
use crate::telemetry::{TelemetrySink, current_utc_rfc3339};

/// Environment variable configuring the minimum transcript byte size before `agy` pre-compact fires.
pub const ENV_AGENT_COMPACTION_AGY_MIN_BYTES: &str = "AGENT_COMPACTION_AGY_MIN_BYTES";

/// Environment variable configuring the byte growth step between subsequent `agy` pre-compact runs.
pub const ENV_AGENT_COMPACTION_AGY_STEP_BYTES: &str = "AGENT_COMPACTION_AGY_STEP_BYTES";

/// Default minimum transcript size in bytes for `agy` byte-step gating (~300K-400K tokens).
pub const DEFAULT_AGY_MIN_BYTES: u64 = 1_600_000;

/// Default byte growth step for `agy` byte-step gating.
pub const DEFAULT_AGY_STEP_BYTES: u64 = 600_000;

/// Default maximum number of high-salience turns to keep.
pub const DEFAULT_TOP_TURNS: usize = 12;

/// Default minimum salience score threshold `[0.0, 1.0]`.
pub const DEFAULT_SALIENCE_THRESHOLD: f64 = 0.55;

/// Maximum number of recent turns extracted from a transcript for scoring.
pub const MAX_RECENT_TURNS: usize = 60;

/// Maximum byte length for each turn's preview string (truncated at UTF-8 char boundaries).
pub const MAX_TURN_PREVIEW_BYTES: usize = 320;

/// Maximum byte window read from the tail of a transcript file (`8 MiB`).
///
/// Files smaller than or equal to this bound are read in full (preserving support for JSON arrays
/// and JSON objects). Larger files seek to `file_len - MAX_TRANSCRIPT_TAIL_BYTES`, discard the
/// partial first line at the byte level before UTF-8 decoding, and parse JSONL lines into a
/// bounded ring buffer.
pub const MAX_TRANSCRIPT_TAIL_BYTES: u64 = 8 * 1024 * 1024;

/// Maximum byte length of an individual JSONL transcript line parsed in bounded mode (`4 MiB`).
///
/// Large legitimate user messages (for example multi-hundred-KiB pastes or base64 attachments)
/// are preserved whenever their parsed AST fits within `MAX_RETAINED_TAIL_AST_BYTES`, while
/// multi-megabyte oversized lines are discarded at the byte level without unbounded buffering.
pub const MAX_TRANSCRIPT_LINE_BYTES: usize = 4 * 1024 * 1024;

/// Maximum number of parsed JSONL records retained in the bounded tail ring buffer.
pub const MAX_RETAINED_TAIL_RECORDS: usize = 1_024;

/// Maximum estimated heap AST bytes retained across parsed records in the bounded tail ring
/// buffer (`4 MiB` under the conservative BTreeMap/Vec/String cost model), keeping real peak RSS
/// strictly bounded across all adversarial JSON inputs and hook invocations.
pub const MAX_RETAINED_TAIL_AST_BYTES: usize = 4 * 1024 * 1024;

/// Maximum byte size accepted from hook stdin in `run_pre_compact` (`8 MiB`).
pub const MAX_PRE_COMPACT_STDIN_BYTES: u64 = 8 * 1024 * 1024;

const TAIL_READER_BUF_BYTES: usize = 64 * 1024;
const LINE_BUF_SHRINK_THRESHOLD_BYTES: usize = 256 * 1024;

/// Maximum byte budget retained for extracted turn text after streaming boilerplate stripping and
/// before redacting and preview generation (`256 KiB` split as a bounded head + tail window on
/// line/whitespace/UTF-8 boundaries with a `[truncated]` seam marker).
///
/// Boilerplate stripping (`<SYSTEM_MESSAGE>` and prior salience blocks), full token counts, and
/// error-signal scans run directly over the borrowed slices without cloning the turn, while text
/// copies (`redact_secrets`, `collapse_whitespace_preview`) operate only on the bounded slice so a
/// single multi-megabyte turn never triggers multi-copy memory spikes.
const MAX_EXTRACTED_TURN_TEXT_BYTES: usize = 256 * 1024;
const MAX_EXTRACTED_TURN_HEAD_BYTES: usize = 192 * 1024;
const MAX_EXTRACTED_TURN_TAIL_BYTES: usize = 64 * 1024;

/// Output format for `agent-compaction pre-compact` / `salience`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, ValueEnum)]
pub enum PreCompactOutputFormat {
    /// Plain text highlight block (or empty string when nothing to emit).
    #[default]
    Default,
    /// Plain text highlight block (alias for `default`).
    Text,
    /// Plain text highlight block for Claude Code `PreCompact` hooks.
    Claude,
    /// Plain text highlight block for Codex hooks.
    Codex,
    /// Gemini CLI `PreCompress` hook JSON envelope (`{}` when empty).
    Gemini,
    /// Antigravity (`agy`) `injectSteps` hook JSON envelope (`{}` when empty).
    Agy,
    /// Structured pretty JSON (`kept`, `pinned_skills`, `extra_instructions`, `meta`).
    Json,
}

impl PreCompactOutputFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Text => "text",
            Self::Claude => "claude",
            Self::Codex => "codex",
            Self::Gemini => "gemini",
            Self::Agy => "agy",
            Self::Json => "json",
        }
    }

    pub fn inferred_provider(self) -> ProviderKind {
        match self {
            Self::Claude => ProviderKind::Claude,
            Self::Codex => ProviderKind::Codex,
            Self::Gemini | Self::Agy => ProviderKind::Gemini,
            Self::Default | Self::Text | Self::Json => ProviderKind::Generic,
        }
    }
}

/// Configuration for a `pre-compact` / `salience` execution.
#[derive(Debug, Clone)]
pub struct PreCompactOptions {
    pub format: PreCompactOutputFormat,
    pub transcript: Option<PathBuf>,
    pub session_id: Option<String>,
    pub top: usize,
    pub threshold: f64,
    pub state_dir: Option<PathBuf>,
    pub min_bytes: Option<u64>,
    pub step_bytes: Option<u64>,
    pub scorer_url: Option<String>,
    pub scorer_fallback_url: Option<String>,
    pub scorer_timeout_ms: Option<u64>,
    pub scorer_api_key_file: Option<PathBuf>,
    pub ca_cert: Option<PathBuf>,
    pub log_file: Option<PathBuf>,
    pub log_schema: Option<String>,
    pub profile: Option<String>,
    pub budget_tier: Option<BudgetTier>,
}

impl Default for PreCompactOptions {
    fn default() -> Self {
        Self {
            format: PreCompactOutputFormat::Default,
            transcript: None,
            session_id: None,
            top: DEFAULT_TOP_TURNS,
            threshold: DEFAULT_SALIENCE_THRESHOLD,
            state_dir: None,
            min_bytes: None,
            step_bytes: None,
            scorer_url: None,
            scorer_fallback_url: None,
            scorer_timeout_ms: None,
            scorer_api_key_file: None,
            ca_cert: None,
            log_file: None,
            log_schema: None,
            profile: None,
            budget_tier: None,
        }
    }
}

/// A high-salience turn retained for the pre-compaction highlight block.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KeptTurn {
    pub index: usize,
    pub role: String,
    pub score: f64,
    pub preview: String,
}

/// Metadata accompanying structured `json` output for `pre-compact`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PreCompactMeta {
    pub session_id: String,
    pub format: String,
    pub total_turns: usize,
    pub kept_count: usize,
    pub threshold: f64,
    pub top: usize,
    pub gated: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub budget_tier: Option<BudgetTier>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub transcript_bytes: Option<u64>,
    pub duration_ms: u64,
}

/// Structured JSON output returned when `--format json` is selected.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PreCompactJsonOutput {
    pub kept: Vec<KeptTurn>,
    pub pinned_skills: Vec<SkillRef>,
    pub extra_instructions: Vec<String>,
    pub meta: PreCompactMeta,
}

/// Telemetry record emitted for `pre-compact` / `compaction_salience` runs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PreCompactTelemetryEvent {
    pub schema: String,
    pub event: String,
    pub kind: String,
    pub timestamp: String,
    pub session_id: String,
    pub provider: ProviderKind,
    pub format: String,
    pub total_turns: usize,
    pub kept_turns: usize,
    pub pinned_skills_count: usize,
    pub extra_instructions_count: usize,
    pub gated: bool,
    pub duration_ms: u64,
}

#[derive(Debug, Clone)]
struct ExtractedTurn {
    index: usize,
    role: String,
    preview: String,
    redacted_preview: String,
    goal_text: String,
    tokens: u64,
    is_mutating: bool,
    has_error: bool,
    raw: Option<Value>,
}

/// Executes `agent-compaction pre-compact` / `salience` with full fail-open guarantees.
///
/// When `stdin_override` is `Some`, uses that string instead of reading process stdin.
pub fn run_pre_compact(
    options: PreCompactOptions,
    discovery_cfg: &HookDiscoveryConfig,
    stdin_override: Option<&str>,
) -> Result<String, String> {
    let start = Instant::now();
    let format = options.format;

    // 1. Stream optional stdin JSON with strict raw-byte and AST memory bounds.
    let parse_inline_messages = options.transcript.is_none();
    let mut parsed_stdin: Option<ParsedHookStdin> = if let Some(override_text) = stdin_override {
        match parse_hook_stdin_reader_budgeted(
            override_text.as_bytes(),
            MAX_PRE_COMPACT_STDIN_BYTES,
            MAX_RETAINED_TAIL_RECORDS,
            MAX_RETAINED_TAIL_AST_BYTES,
            parse_inline_messages,
        ) {
            Ok(parsed) => parsed,
            Err(_) => {
                let fallback_sid = options
                    .session_id
                    .clone()
                    .unwrap_or_else(|| "default".to_owned());
                return Ok(empty_output_for_format(
                    format,
                    &fallback_sid,
                    &options,
                    false,
                    start,
                ));
            }
        }
    } else if options.transcript.is_none() && !io::stdin().is_terminal() {
        match parse_hook_stdin_reader_budgeted(
            io::stdin(),
            MAX_PRE_COMPACT_STDIN_BYTES,
            MAX_RETAINED_TAIL_RECORDS,
            MAX_RETAINED_TAIL_AST_BYTES,
            parse_inline_messages,
        ) {
            Ok(parsed) => parsed,
            Err(_) => {
                let fallback_sid = options
                    .session_id
                    .clone()
                    .unwrap_or_else(|| "default".to_owned());
                return Ok(empty_output_for_format(
                    format,
                    &fallback_sid,
                    &options,
                    false,
                    start,
                ));
            }
        }
    } else {
        None
    };

    // 2. Resolve transcript path, session_id, and cwd.
    let transcript_path: Option<PathBuf> = options.transcript.clone().or_else(|| {
        parsed_stdin
            .as_ref()
            .and_then(|p| p.transcript_path.as_ref())
            .map(PathBuf::from)
    });

    let session_id = resolve_session_id(
        options.session_id.as_deref(),
        parsed_stdin.as_ref().and_then(|p| p.session_id.as_deref()),
        transcript_path.as_deref(),
    );

    let cwd = parsed_stdin
        .as_mut()
        .and_then(|p| p.cwd.take())
        .or_else(|| env::current_dir().ok().map(|p| p.display().to_string()));

    let state_store = StateStore::resolve(
        options.state_dir.clone(),
        discovery_cfg.config_dir.as_deref(),
    );
    let telemetry =
        TelemetrySink::from_options(options.log_file.clone(), options.log_schema.clone());
    let runner = HookRunner::from_config(discovery_cfg);
    let has_pre_compact_hooks = !runner.discovered().pre_compact.is_empty();

    // 3. `agy` byte-step gating when `--format agy` and a transcript path is provided.
    let mut transcript_bytes: Option<u64> = None;
    if let Some(ref path) = transcript_path {
        match fs::metadata(path) {
            Ok(meta) => {
                let bytes = meta.len();
                transcript_bytes = Some(bytes);
                if format == PreCompactOutputFormat::Agy {
                    let min_bytes = resolve_agy_bytes(
                        options.min_bytes,
                        ENV_AGENT_COMPACTION_AGY_MIN_BYTES,
                        DEFAULT_AGY_MIN_BYTES,
                    );
                    let step_bytes = resolve_agy_bytes(
                        options.step_bytes,
                        ENV_AGENT_COMPACTION_AGY_STEP_BYTES,
                        DEFAULT_AGY_STEP_BYTES,
                    );

                    if !should_fire_agy_gate(
                        state_store.as_ref(),
                        &session_id,
                        path,
                        bytes,
                        min_bytes,
                        step_bytes,
                    ) {
                        record_telemetry(
                            telemetry.as_ref(),
                            &session_id,
                            format,
                            0,
                            0,
                            0,
                            0,
                            true,
                            start,
                        );
                        return Ok(empty_output_for_format(
                            format,
                            &session_id,
                            &options,
                            true,
                            start,
                        ));
                    }
                }
            }
            Err(_) => {
                // Missing or unreadable transcript file: fail open cleanly.
                return Ok(empty_output_for_format(
                    format,
                    &session_id,
                    &options,
                    false,
                    start,
                ));
            }
        }
    }

    // 4. Load raw messages from transcript file (bounded tail reader) or move inline stdin.
    let (raw_messages, live_state_valid_from): (Vec<Value>, usize) =
        if let Some(ref path) = transcript_path {
            // Drop any parsed stdin payload before opening the transcript file.
            drop(parsed_stdin);
            let Ok(loaded) = read_transcript_messages_with_limits(
                path,
                MAX_TRANSCRIPT_TAIL_BYTES,
                MAX_TRANSCRIPT_LINE_BYTES,
                MAX_RETAINED_TAIL_RECORDS,
                MAX_RETAINED_TAIL_AST_BYTES,
            ) else {
                return Ok(empty_output_for_format(
                    format,
                    &session_id,
                    &options,
                    false,
                    start,
                ));
            };
            loaded
        } else if let Some(stdin_parsed) = parsed_stdin {
            (
                stdin_parsed.inline_messages,
                stdin_parsed.live_state_valid_from,
            )
        } else {
            (Vec::new(), 0)
        };

    // 5a. Extract and persist keyed live-state snapshots before consuming `raw_messages`.
    // Only inspect records after the most recent skipped line so a skipped newer revision can
    // never cause a stale earlier revision to be persisted as current.
    if let Some(ref store) = state_store {
        let valid_from = live_state_valid_from.min(raw_messages.len());
        let live_slice = &raw_messages[valid_from..];
        if !live_slice.is_empty() {
            let live_entries = crate::state_blocks::extract_live_state_entries(live_slice);
            if !live_entries.is_empty() {
                let _ = store.upsert_live_state(&session_id, &live_entries);
            }
        }
    }

    // 5b. Extract recent turns (up to MAX_RECENT_TURNS) by taking ownership of `raw_messages` so
    // `Value`s are moved instead of cloned, and dropped immediately when no hooks need them.
    let recent_turns =
        extract_recent_turns_owned(raw_messages, MAX_RECENT_TURNS, has_pre_compact_hooks);

    let total_turns = recent_turns.len();
    let kept = if recent_turns.is_empty() || options.top == 0 {
        Vec::new()
    } else {
        score_and_select_turns(&recent_turns, &options)
    };

    // 6. Load session-pinned skills from StateStore.
    let mut pinned_skills: Vec<SkillRef> = Vec::new();
    let mut seen_skills: HashSet<(String, String)> = HashSet::new();
    if let Some(ref store) = state_store
        && let Ok(session) = store.load_session(&session_id)
    {
        for skill in session.pinned_skills {
            if seen_skills.insert((skill.name.clone(), skill.path.clone())) {
                pinned_skills.push(skill);
            }
        }
    }

    // 7. Invoke configured `hooks.d/pre-compact/` drop-ins (passing v1 PreCompactInput)
    // and merge returned `extra_instructions`, `pinned_context`, and `pinned_skills`.
    let mut extra_instructions: Vec<String> = Vec::new();
    let resolved_budget_tier = BudgetTier::resolve_optional(options.budget_tier)?;
    let resolved_profile =
        crate::profiles::CompactionProfile::resolve_optional(options.profile.as_deref())?;
    if let Some(ref profile) = resolved_profile
        && let Some(ref contract) = profile.role_contract
    {
        push_unique_non_empty(&mut extra_instructions, contract);
    }
    if has_pre_compact_hooks {
        let tokens_before: u64 = recent_turns.iter().map(|t| t.tokens).sum();
        let hook_messages: Vec<Value> = recent_turns.into_iter().filter_map(|t| t.raw).collect();
        let hook_input = PreCompactInput {
            schema_version: HOOK_SCHEMA_VERSION_V1,
            event: HookEvent::PreCompact,
            compaction_id: generate_hook_compaction_id(),
            session_id: session_id.clone(),
            thread_id: Some(session_id.clone()),
            parent_thread_id: None,
            run_id: None,
            project: None,
            provider: format.inferred_provider(),
            model: "native-hook".to_owned(),
            trigger: CompactionTrigger::Auto,
            tokens_before,
            target_tokens: resolved_budget_tier.map_or(0, BudgetTier::target_tokens),
            cwd,
            transcript_path: transcript_path.as_ref().map(|p| p.display().to_string()),
            issue_ids: Vec::new(),
            active_skills: pinned_skills.clone(),
            messages: hook_messages,
        };
        let report = runner.run_pre_compact_owned(hook_input);

        for instr in report.extra_instructions {
            push_unique_non_empty(&mut extra_instructions, &instr);
        }
        for pinned in report.pinned_context {
            push_unique_non_empty(&mut extra_instructions, &pinned.text);
        }
        for skill in report.pinned_skills {
            if !skill.name.trim().is_empty()
                && seen_skills.insert((skill.name.clone(), skill.path.clone()))
            {
                pinned_skills.push(skill);
            }
        }
        for meta in report.metadata_by_hook.values() {
            if let Some(val) = meta.get("extra_instructions") {
                match val {
                    Value::String(s) => push_unique_non_empty(&mut extra_instructions, s),
                    Value::Array(items) => {
                        for item in items {
                            if let Some(s) = item.as_str() {
                                push_unique_non_empty(&mut extra_instructions, s);
                            }
                        }
                    }
                    _ => {}
                }
            }
            if let Some(Value::Array(items)) = meta.get("pinned_skills") {
                for item in items {
                    if let Ok(skill) = serde_json::from_value::<SkillRef>(item.clone())
                        && !skill.name.trim().is_empty()
                        && seen_skills.insert((skill.name.clone(), skill.path.clone()))
                    {
                        pinned_skills.push(skill);
                    }
                }
            }
        }
    }

    // 8. Persist `agy` byte watermark after a non-gated pass.
    if format == PreCompactOutputFormat::Agy
        && let (Some(store), Some(path), Some(bytes)) = (
            state_store.as_ref(),
            transcript_path.as_ref(),
            transcript_bytes,
        )
    {
        let watermark = TranscriptWatermark {
            session_id: session_id.clone(),
            transcript_path: path.display().to_string(),
            last_bytes: bytes,
            updated_at: current_utc_rfc3339(),
        };
        let _ = store.save_watermark(&watermark);
    }

    // 9. Record telemetry event if configured.
    record_telemetry(
        telemetry.as_ref(),
        &session_id,
        format,
        total_turns,
        kept.len(),
        pinned_skills.len(),
        extra_instructions.len(),
        false,
        start,
    );

    // 10. Render output in the requested format.
    let duration_ms = start.elapsed().as_millis() as u64;
    let meta = PreCompactMeta {
        session_id,
        format: format.as_str().to_owned(),
        total_turns,
        kept_count: kept.len(),
        threshold: options.threshold,
        top: options.top,
        gated: false,
        budget_tier: resolved_budget_tier,
        transcript_bytes,
        duration_ms,
    };

    render_pre_compact_output(format, kept, pinned_skills, extra_instructions, meta)
}

fn render_pre_compact_output(
    format: PreCompactOutputFormat,
    kept: Vec<KeptTurn>,
    pinned_skills: Vec<SkillRef>,
    extra_instructions: Vec<String>,
    meta: PreCompactMeta,
) -> Result<String, String> {
    if format == PreCompactOutputFormat::Json {
        let out = PreCompactJsonOutput {
            kept,
            pinned_skills,
            extra_instructions,
            meta,
        };
        return serde_json::to_string_pretty(&out).map_err(|e| e.to_string());
    }

    let text = format_highlight_text(&kept, &pinned_skills, &extra_instructions);
    match format {
        PreCompactOutputFormat::Default
        | PreCompactOutputFormat::Text
        | PreCompactOutputFormat::Claude
        | PreCompactOutputFormat::Codex => Ok(text),
        PreCompactOutputFormat::Gemini => {
            if text.is_empty() {
                return Ok("{}".to_owned());
            }
            let envelope = serde_json::json!({
                "systemMessage": text,
                "hookSpecificOutput": {
                    "hookEventName": "PreCompress",
                    "additionalContext": text,
                }
            });
            serde_json::to_string(&envelope).map_err(|e| e.to_string())
        }
        PreCompactOutputFormat::Agy => {
            if text.is_empty() {
                return Ok("{}".to_owned());
            }
            let envelope = serde_json::json!({
                "injectSteps": [
                    {
                        "systemMessage": {
                            "systemMessage": text,
                        }
                    }
                ]
            });
            serde_json::to_string(&envelope).map_err(|e| e.to_string())
        }
        PreCompactOutputFormat::Json => unreachable!(),
    }
}

/// Formats the plain-text pre-compaction salience highlight block.
pub fn format_highlight_text(
    kept: &[KeptTurn],
    pinned_skills: &[SkillRef],
    extra_instructions: &[String],
) -> String {
    if kept.is_empty() && pinned_skills.is_empty() && extra_instructions.is_empty() {
        return String::new();
    }

    let mut sections: Vec<String> = Vec::new();

    if !kept.is_empty() {
        let mut lines = vec![
            "Pre-compaction salience highlights (include these in the checkpoint):".to_owned(),
        ];
        for turn in kept {
            lines.push(format!(
                "- [{}, {:.2}] {}",
                turn.role, turn.score, turn.preview
            ));
        }
        sections.push(lines.join("\n"));
    }

    if !pinned_skills.is_empty() {
        let mut lines = vec!["Active pinned skills to preserve:".to_owned()];
        for skill in pinned_skills {
            if skill.path.trim().is_empty() {
                lines.push(format!("- {}", skill.name));
            } else {
                lines.push(format!("- {} ({})", skill.name, skill.path));
            }
        }
        sections.push(lines.join("\n"));
    }

    if !extra_instructions.is_empty() {
        let mut lines = vec!["Additional compaction instructions:".to_owned()];
        for instr in extra_instructions {
            lines.push(format!("- {instr}"));
        }
        sections.push(lines.join("\n"));
    }

    sections.join("\n\n")
}

fn empty_output_for_format(
    format: PreCompactOutputFormat,
    session_id: &str,
    options: &PreCompactOptions,
    gated: bool,
    start: Instant,
) -> String {
    match format {
        PreCompactOutputFormat::Default
        | PreCompactOutputFormat::Text
        | PreCompactOutputFormat::Claude
        | PreCompactOutputFormat::Codex => String::new(),
        PreCompactOutputFormat::Gemini | PreCompactOutputFormat::Agy => "{}".to_owned(),
        PreCompactOutputFormat::Json => {
            let out = PreCompactJsonOutput {
                kept: Vec::new(),
                pinned_skills: Vec::new(),
                extra_instructions: Vec::new(),
                meta: PreCompactMeta {
                    session_id: session_id.to_owned(),
                    format: format.as_str().to_owned(),
                    total_turns: 0,
                    kept_count: 0,
                    threshold: options.threshold,
                    top: options.top,
                    gated,
                    budget_tier: options.budget_tier,
                    transcript_bytes: None,
                    duration_ms: start.elapsed().as_millis() as u64,
                },
            };
            serde_json::to_string_pretty(&out).unwrap_or_else(|_| "{}".to_owned())
        }
    }
}

fn resolve_agy_bytes(explicit: Option<u64>, env_var: &str, default_val: u64) -> u64 {
    if let Some(val) = explicit {
        return val;
    }
    env::var(env_var)
        .ok()
        .and_then(|raw| raw.trim().parse::<u64>().ok())
        .unwrap_or(default_val)
}

fn should_fire_agy_gate(
    state_store: Option<&StateStore>,
    session_id: &str,
    transcript_path: &Path,
    current_bytes: u64,
    min_bytes: u64,
    step_bytes: u64,
) -> bool {
    if current_bytes < min_bytes {
        if let Some(store) = state_store
            && let Ok(Some(mut watermark)) = store.load_watermark(session_id)
            && watermark.transcript_path == transcript_path.display().to_string()
            && watermark.last_bytes > current_bytes
        {
            watermark.last_bytes = 0;
            watermark.updated_at = current_utc_rfc3339();
            let _ = store.save_watermark(&watermark);
        }
        return false;
    }
    let Some(store) = state_store else {
        return true;
    };
    let Ok(Some(watermark)) = store.load_watermark(session_id) else {
        return true;
    };
    if watermark.transcript_path != transcript_path.display().to_string() {
        return true;
    }
    if current_bytes < watermark.last_bytes {
        // Transcript shrank/rotated while still >= min_bytes: allow firing.
        return true;
    }
    current_bytes.saturating_sub(watermark.last_bytes) >= step_bytes
}

fn resolve_session_id(
    explicit: Option<&str>,
    stdin_session_id: Option<&str>,
    transcript_path: Option<&Path>,
) -> String {
    if let Some(raw) = explicit {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return trimmed.to_owned();
        }
    }
    if let Some(raw) = stdin_session_id {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return trimmed.to_owned();
        }
    }
    if let Some(path) = transcript_path
        && let Some(stem) = path.file_stem().and_then(|s| s.to_str())
    {
        let trimmed = stem.trim();
        if !trimmed.is_empty() {
            return trimmed.to_owned();
        }
    }
    "default".to_owned()
}

/// Reads transcript messages from `path` with strict O(1) memory bounds.
///
/// - Files `<= MAX_TRANSCRIPT_TAIL_BYTES` (8 MiB) preserve full backwards compatibility for JSON
///   arrays (`[...]`), JSON objects (`{"messages": [...]}` / `{"contents": [...]}` / `{...}`), and
///   JSONL transcripts using a streaming budgeted deserializer that never materializes an
///   unbounded AST.
/// - Files `> MAX_TRANSCRIPT_TAIL_BYTES` seek to the last `MAX_TRANSCRIPT_TAIL_BYTES` bytes
///   (checking the preceding byte so a seek landing on an exact line start does not discard a
///   complete record), discard any partial first line at the byte level before UTF-8 decoding,
///   skip oversized/malformed/over-budget lines, and retain parsed JSONL records in a bounded
///   ring buffer.
pub fn read_transcript_messages_bounded(path: &Path) -> io::Result<Vec<Value>> {
    let (messages, _) = read_transcript_messages_with_limits(
        path,
        MAX_TRANSCRIPT_TAIL_BYTES,
        MAX_TRANSCRIPT_LINE_BYTES,
        MAX_RETAINED_TAIL_RECORDS,
        MAX_RETAINED_TAIL_AST_BYTES,
    )?;
    Ok(messages)
}

fn read_transcript_messages_with_limits(
    path: &Path,
    max_tail_bytes: u64,
    max_line_bytes: usize,
    max_retained_records: usize,
    max_retained_ast_bytes: usize,
) -> io::Result<(Vec<Value>, usize)> {
    let mut file = File::open(path)?;
    let meta = file.metadata()?;
    let is_regular = meta.is_file();
    let file_len = meta.len();

    if is_regular && file_len == 0 {
        return Ok((Vec::new(), 0));
    }

    if is_regular && file_len <= max_tail_bytes {
        // Stream directly from the file without reading the whole file into a Vec<u8> buffer.
        let outcome = {
            let reader = BufReader::with_capacity(
                TAIL_READER_BUF_BYTES,
                file.by_ref().take(max_tail_bytes.saturating_add(1)),
            );
            stream_single_json_transcript(reader, max_retained_records, max_retained_ast_bytes)?
        };

        // Re-check file length in case the file grew past `max_tail_bytes` concurrently.
        let current_len = file.metadata().map(|m| m.len()).unwrap_or(file_len);
        if current_len <= max_tail_bytes {
            match outcome {
                StreamedDocumentOutcome::Messages(msgs, valid_from) => {
                    return Ok((msgs, valid_from));
                }
                StreamedDocumentOutcome::SingleObject(val) => return Ok((vec![val], 0)),
                StreamedDocumentOutcome::Empty => return Ok((Vec::new(), 0)),
                StreamedDocumentOutcome::NotSingleJson
                | StreamedDocumentOutcome::BudgetExceeded => {
                    // Rewind and parse as bounded JSONL (tolerating blank, oversized, invalid
                    // UTF-8, or over-budget lines without allocating unbounded buffers).
                    file.seek(SeekFrom::Start(0))?;
                    let mut reader =
                        BufReader::with_capacity(TAIL_READER_BUF_BYTES, file.take(max_tail_bytes));
                    return parse_jsonl_reader_bounded(
                        &mut reader,
                        false,
                        max_line_bytes,
                        max_retained_records,
                        max_retained_ast_bytes,
                    );
                }
            }
        }
        // File grew concurrently beyond `max_tail_bytes`: fall through to tail-seek path below.
    } else if !is_regular {
        let mut raw = Vec::new();
        let read_len = file
            .by_ref()
            .take(max_tail_bytes.saturating_add(1))
            .read_to_end(&mut raw)?;

        if (read_len as u64) > max_tail_bytes {
            return Ok((Vec::new(), 0));
        }

        match stream_single_json_transcript(
            io::Cursor::new(&raw),
            max_retained_records,
            max_retained_ast_bytes,
        )? {
            StreamedDocumentOutcome::Messages(msgs, valid_from) => return Ok((msgs, valid_from)),
            StreamedDocumentOutcome::SingleObject(val) => return Ok((vec![val], 0)),
            StreamedDocumentOutcome::Empty => return Ok((Vec::new(), 0)),
            StreamedDocumentOutcome::NotSingleJson | StreamedDocumentOutcome::BudgetExceeded => {
                let mut cursor = io::Cursor::new(&raw);
                return parse_jsonl_reader_bounded(
                    &mut cursor,
                    false,
                    max_line_bytes,
                    max_retained_records,
                    max_retained_ast_bytes,
                );
            }
        }
    }

    // Large regular file (> max_tail_bytes): seek to 1 byte before the tail window so we can
    // check whether the window starts cleanly after a newline (avoiding dropping a complete line).
    let tail_offset = i64::try_from(max_tail_bytes).unwrap_or(i64::MAX);
    let discard_first_line = if let Some(probe_offset) = tail_offset.checked_add(1)
        && file.seek(SeekFrom::End(-probe_offset)).is_ok()
    {
        let mut prev = [0u8; 1];
        match file.read_exact(&mut prev) {
            Ok(()) => prev[0] != b'\n',
            Err(_) => return Ok((Vec::new(), 0)),
        }
    } else if file.seek(SeekFrom::Start(0)).is_ok() {
        false
    } else {
        return Ok((Vec::new(), 0));
    };

    let mut reader = BufReader::with_capacity(TAIL_READER_BUF_BYTES, file.take(max_tail_bytes));
    parse_jsonl_reader_bounded(
        &mut reader,
        discard_first_line,
        max_line_bytes,
        max_retained_records,
        max_retained_ast_bytes,
    )
}

/// Discards raw bytes from `reader` up to and including the first `b'\n'` byte without UTF-8
/// decoding. Returns `Ok(true)` if a newline was found, or `Ok(false)` on EOF.
fn discard_until_newline<R: BufRead>(reader: &mut R) -> io::Result<bool> {
    loop {
        let buf = reader.fill_buf()?;
        if buf.is_empty() {
            return Ok(false);
        }
        if let Some(pos) = buf.iter().position(|&b| b == b'\n') {
            reader.consume(pos + 1);
            return Ok(true);
        }
        let len = buf.len();
        reader.consume(len);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BoundedLineStatus {
    Eof,
    /// Complete line terminated by `b'\n'`.
    CompleteLine,
    /// Trailing final line terminated by EOF without a trailing `b'\n'` (e.g. concurrent write).
    TrailingLine,
    /// Complete line exceeding `max_line_bytes`, terminated by `b'\n'`.
    OversizedComplete,
    /// Trailing final line exceeding `max_line_bytes`, terminated by EOF without `b'\n'`.
    OversizedTrailing,
}

/// Reads a single line (up to `b'\n'` or EOF) into `out` at the byte level, never growing `out`
/// beyond `max_line_bytes`. If a line exceeds `max_line_bytes`, its remaining bytes up to the next
/// `b'\n'` (or EOF) are drained and discarded.
fn read_line_bytes_bounded<R: BufRead>(
    reader: &mut R,
    out: &mut Vec<u8>,
    max_line_bytes: usize,
) -> io::Result<BoundedLineStatus> {
    out.clear();
    let mut read_any = false;
    let mut oversized = false;

    loop {
        let buf = reader.fill_buf()?;
        if buf.is_empty() {
            return Ok(if !read_any {
                BoundedLineStatus::Eof
            } else if oversized {
                BoundedLineStatus::OversizedTrailing
            } else {
                BoundedLineStatus::TrailingLine
            });
        }
        read_any = true;

        if let Some(pos) = buf.iter().position(|&b| b == b'\n') {
            if !oversized {
                if out.len().saturating_add(pos) <= max_line_bytes {
                    out.extend_from_slice(&buf[..pos]);
                } else {
                    oversized = true;
                    out.clear();
                }
            }
            reader.consume(pos + 1);
            return Ok(if oversized {
                BoundedLineStatus::OversizedComplete
            } else {
                BoundedLineStatus::CompleteLine
            });
        }

        let len = buf.len();
        if !oversized {
            if out.len().saturating_add(len) <= max_line_bytes {
                out.extend_from_slice(buf);
            } else {
                oversized = true;
                out.clear();
            }
        }
        reader.consume(len);
    }
}

fn parse_jsonl_reader_bounded<R: BufRead>(
    reader: &mut R,
    discard_first_line: bool,
    max_line_bytes: usize,
    max_retained_records: usize,
    max_retained_ast_bytes: usize,
) -> io::Result<(Vec<Value>, usize)> {
    if max_retained_records == 0 || max_retained_ast_bytes == 0 {
        return Ok((Vec::new(), 0));
    }

    if discard_first_line && !discard_until_newline(reader)? {
        // No newline anywhere in the tail window (e.g. giant single-line JSON blob): fail open.
        return Ok((Vec::new(), 0));
    }

    let default_line_cap = max_line_bytes.min(16 * 1024);
    let mut line_buf: Vec<u8> = Vec::with_capacity(default_line_cap);
    let mut ring = BoundedMessageRing::new(max_retained_records, max_retained_ast_bytes);

    loop {
        let status = read_line_bytes_bounded(reader, &mut line_buf, max_line_bytes)?;
        match status {
            BoundedLineStatus::Eof => break,
            BoundedLineStatus::OversizedComplete | BoundedLineStatus::OversizedTrailing => {
                // Any oversized line (even without trailing newline) could carry a newer
                // live-state revision, so invalidate earlier candidates.
                ring.record_skipped();
            }
            BoundedLineStatus::CompleteLine | BoundedLineStatus::TrailingLine => {
                let is_trailing_unterminated = status == BoundedLineStatus::TrailingLine;
                let Ok(line_str) = std::str::from_utf8(&line_buf) else {
                    if !is_trailing_unterminated {
                        ring.record_skipped();
                    }
                    continue;
                };
                let trimmed = line_str.trim();
                if trimmed.is_empty() {
                    continue;
                }
                match parse_value_budgeted(trimmed, max_retained_ast_bytes) {
                    Ok((val, ast_bytes)) => {
                        ring.push(val, ast_bytes);
                    }
                    Err(err) => {
                        // Exempt an unterminated/partial trailing line (e.g. a concurrent write in
                        // progress) from blocking live-state persistence unless it was a complete
                        // line or exceeded the AST budget (which implies substantial content).
                        let is_budget_err = err.contains("memory budget exceeded");
                        if !is_trailing_unterminated || is_budget_err {
                            ring.record_skipped();
                        }
                    }
                }
            }
        }
        if line_buf.capacity() > LINE_BUF_SHRINK_THRESHOLD_BYTES {
            line_buf = Vec::with_capacity(default_line_cap);
        }
    }

    Ok(ring.into_parts())
}

/// Parses a transcript string (JSON array, JSON object with `messages`/`contents`, or JSONL)
/// with strict AST memory bounds.
pub fn parse_transcript_messages(raw_text: &str) -> Vec<Value> {
    let trimmed = raw_text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }

    if let Ok(outcome) = stream_single_json_transcript(
        io::Cursor::new(trimmed.as_bytes()),
        MAX_RETAINED_TAIL_RECORDS,
        MAX_RETAINED_TAIL_AST_BYTES,
    ) {
        match outcome {
            StreamedDocumentOutcome::Messages(msgs, _) => return msgs,
            StreamedDocumentOutcome::SingleObject(val) => return vec![val],
            StreamedDocumentOutcome::Empty => return Vec::new(),
            StreamedDocumentOutcome::NotSingleJson | StreamedDocumentOutcome::BudgetExceeded => {}
        }
    }

    // Parse as bounded JSONL, tolerating blank, oversized, over-budget, or malformed lines.
    let mut cursor = io::Cursor::new(trimmed.as_bytes());
    parse_jsonl_reader_bounded(
        &mut cursor,
        false,
        MAX_TRANSCRIPT_LINE_BYTES,
        MAX_RETAINED_TAIL_RECORDS,
        MAX_RETAINED_TAIL_AST_BYTES,
    )
    .map(|(msgs, _)| msgs)
    .unwrap_or_default()
}

fn extract_recent_turns_owned(
    raw_messages: Vec<Value>,
    max_turns: usize,
    keep_raw: bool,
) -> Vec<ExtractedTurn> {
    if max_turns == 0 {
        return Vec::new();
    }
    let mut recent_rev = Vec::with_capacity(max_turns.min(raw_messages.len()));
    for (idx, msg) in raw_messages.into_iter().enumerate().rev() {
        if let Some(turn) = extract_single_turn_owned(idx, msg, keep_raw) {
            recent_rev.push(turn);
            if recent_rev.len() >= max_turns {
                break;
            }
        }
    }
    recent_rev.reverse();
    recent_rev
}

fn extract_single_turn_owned(index: usize, msg: Value, keep_raw: bool) -> Option<ExtractedTurn> {
    let extracted = extract_turn_fields(index, &msg)?;
    Some(ExtractedTurn {
        index: extracted.index,
        role: extracted.role,
        preview: extracted.preview,
        redacted_preview: extracted.redacted_preview,
        goal_text: extracted.goal_text,
        tokens: extracted.tokens,
        is_mutating: extracted.is_mutating,
        has_error: extracted.has_error,
        raw: keep_raw.then_some(msg),
    })
}

fn extract_turn_fields(index: usize, msg: &Value) -> Option<ExtractedTurn> {
    let obj = msg.as_object()?;

    // Unwrap nested `message` (Claude JSONL) or `payload` (Codex JSONL) containers.
    let inner = obj
        .get("message")
        .filter(|v| v.is_object())
        .or_else(|| obj.get("payload").filter(|v| v.is_object()))
        .unwrap_or(msg);

    let role = infer_role(obj, inner);
    if role == "system" {
        return None;
    }

    let mut text_parts: Vec<std::borrow::Cow<'_, str>> = Vec::new();
    collect_text_from_turn(inner, &mut text_parts);
    if text_parts.is_empty() && !std::ptr::eq(inner, msg) {
        collect_text_from_turn(msg, &mut text_parts);
    }

    let trimmed_parts: Vec<&str> = text_parts
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();
    if trimmed_parts.is_empty() {
        return None;
    }

    // Strip `<SYSTEM_MESSAGE>` and prior salience boilerplate in a single O(1)-memory streaming
    // pass over `trimmed_parts` (never allocating per-line slice vectors).

    // Stream `<SYSTEM_MESSAGE>` / prior salience boilerplate stripping directly into bounded
    // head/tail buffers (O(1) working memory regardless of line count), while simultaneously
    // computing exact clean byte length, noise classification, and full-turn error signals.
    let extracted_text = extract_clean_bounded_turn_text(&trimmed_parts);
    if extracted_text.clean_byte_len == 0 || !extracted_text.has_substantive_line {
        return None;
    }

    let has_error = has_structured_error_flag(msg)
        || has_structured_error_flag(inner)
        || extracted_text.has_error;

    let tokens = (extracted_text.clean_byte_len as u64).div_ceil(4);

    let (text, redacted_head, redacted_text) = extracted_text.into_bounded_and_redacted();
    let preview = collapse_whitespace_preview(&text, MAX_TURN_PREVIEW_BYTES);

    // When a turn is truncated, build `goal_text` and `redacted_preview` from the redacted head so
    // the tail never bleeds into the head preview or goal summary; otherwise slice from the full
    // redacted text.
    let preview_source = redacted_head.as_deref().unwrap_or(&redacted_text);
    let goal_text = truncate_utf8_prefix(preview_source, 500).to_owned();
    let redacted_preview = collapse_whitespace_preview(preview_source, MAX_TURN_PREVIEW_BYTES);
    drop(redacted_head);
    drop(redacted_text);

    let is_mutating = message_has_mutating_tool(msg) || message_has_mutating_tool(inner);

    Some(ExtractedTurn {
        index,
        role,
        preview,
        redacted_preview,
        goal_text,
        tokens,
        is_mutating,
        has_error,
        raw: None,
    })
}

const TRUNCATION_MARKER: &str = "\n[truncated]\n";
const BOUNDARY_LINE_SNAP_WINDOW_BYTES: usize = 4 * 1024;
/// Extra context retained past the head cut and before the tail cut so secret redaction sees
/// intact `key = value`, JSON `"password": "..."`, and PEM headers/footers across cut seams.
const REDACT_SEAM_OVERLAP_BYTES: usize = 8 * 1024;
/// Bounded ring window kept in memory for the clean turn tail during single-pass streaming.
const STREAM_TAIL_RING_BYTES: usize = MAX_EXTRACTED_TURN_TAIL_BYTES + REDACT_SEAM_OVERLAP_BYTES;

fn is_secret_token_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | '+' | '/' | '=' | '~')
}

fn ceil_char_boundary(s: &str, mut idx: usize) -> usize {
    let len = s.len();
    if idx >= len {
        return len;
    }
    while idx < len && !s.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn redact_orphan_pem_fragments(text: &str) -> String {
    // Handle orphan `-----END ... PRIVATE KEY-----` (or any orphan PEM END marker whose matching
    // BEGIN fell before the retained slice): redact from the start of the slice (or the preceding
    // `[truncated]` seam) through the END line. Also handle any unclosed `-----BEGIN ...-----`
    // that reaches the end of the slice.
    const BEGIN_PREFIX: &str = "-----BEGIN ";
    const END_PREFIX: &str = "-----END ";
    const MARKER_SUFFIX: &str = "-----";

    let mut out = text.to_owned();

    // Repeatedly redact any orphan `-----END <LABEL>-----` appearing before any `-----BEGIN `
    // inside the current segment (a segment starts at index 0 or right after `[truncated]`).
    let mut search_from = 0usize;
    while let Some(rel_end) = out[search_from..].find(END_PREFIX) {
        let end_pos = search_from + rel_end;
        let Some(rel_close) = out[end_pos + END_PREFIX.len()..].find(MARKER_SUFFIX) else {
            break;
        };
        let label = &out[end_pos + END_PREFIX.len()..end_pos + END_PREFIX.len() + rel_close];
        let valid_label = !label.is_empty()
            && label
                .bytes()
                .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b' ');
        let marker_end = end_pos + END_PREFIX.len() + rel_close + MARKER_SUFFIX.len();
        if !valid_label {
            search_from = marker_end;
            continue;
        }

        // Segment start is either after the last `[truncated]` marker before `end_pos`, or 0.
        let seg_start = out[..end_pos]
            .rfind("[truncated]")
            .map_or(0, |p| p + "[truncated]".len());
        let has_matching_begin = out[seg_start..end_pos].contains(BEGIN_PREFIX);
        if has_matching_begin {
            search_from = marker_end;
            continue;
        }

        // Keep leading newline right after `[truncated]` if present, then redact the orphan PEM
        // body through the end of the `-----END ...-----` marker.
        let mut redact_start = seg_start;
        if seg_start > 0 && out[redact_start..].starts_with('\n') {
            redact_start += 1;
        }
        let newlines = out[redact_start..marker_end]
            .bytes()
            .filter(|&b| b == b'\n')
            .count();
        let mut replacement = String::with_capacity("[REDACTED PEM]".len() + newlines);
        replacement.push_str("[REDACTED PEM]");
        for _ in 0..newlines {
            replacement.push('\n');
        }
        out.replace_range(redact_start..marker_end, &replacement);
        search_from = redact_start + replacement.len();
    }

    out
}

/// Snaps a head buffer (which may include overlap beyond `head_budget`) back to a clean boundary
/// within at most `BOUNDARY_LINE_SNAP_WINDOW_BYTES` (4 KiB) of `head_budget`. Never collapses
/// the head past `head_budget.saturating_sub(BOUNDARY_LINE_SNAP_WINDOW_BYTES)`.
fn snap_head_cut(head_with_overlap: &str, head_budget: usize) -> &str {
    if head_with_overlap.len() <= head_budget {
        return head_with_overlap.trim_end();
    }
    let cut = floor_char_boundary(head_with_overlap, head_budget);
    let next_c = head_with_overlap[cut..].chars().next();
    let mut end = cut;

    if let Some(next_c) = next_c
        && next_c != '\n'
        && !head_with_overlap[..end].ends_with('\n')
    {
        let win_start = ceil_char_boundary(
            head_with_overlap,
            end.saturating_sub(BOUNDARY_LINE_SNAP_WINDOW_BYTES),
        );
        let window = &head_with_overlap[win_start..end];
        if let Some(rel_nl) = window.rfind('\n')
            && win_start + rel_nl > 0
        {
            end = win_start + rel_nl;
        } else if head_with_overlap[..end]
            .chars()
            .next_back()
            .is_some_and(|c| !c.is_whitespace())
            && !next_c.is_whitespace()
        {
            if let Some(rel_ws) = window.rfind(char::is_whitespace)
                && win_start + rel_ws > 0
            {
                end = win_start + rel_ws;
            } else if let Some(rel_delim) = window.rfind(|c: char| !is_secret_token_char(c)) {
                let abs_pos = win_start + rel_delim;
                let delim_len = head_with_overlap[abs_pos..]
                    .chars()
                    .next()
                    .map_or(0, char::len_utf8);
                end = abs_pos + delim_len;
            }
            // Otherwise keep `cut` (exact UTF-8 char boundary); never search past the 4 KiB window.
        }
    }

    head_with_overlap[..end].trim_end()
}

/// Snaps a tail buffer (whose final `tail_budget` bytes are the target tail, preceded by optional
/// overlap context) forward past any partial line or token fragment within a bounded window.
fn snap_tail_cut(tail_with_overlap: &str, tail_budget: usize) -> &str {
    if tail_with_overlap.len() <= tail_budget {
        return tail_with_overlap.trim_start();
    }
    let raw_start = ceil_char_boundary(
        tail_with_overlap,
        tail_with_overlap.len().saturating_sub(tail_budget),
    );
    let prev_c = tail_with_overlap[..raw_start].chars().next_back();
    let mut start = raw_start;

    if prev_c.is_some_and(|c| c != '\n') && !tail_with_overlap[start..].starts_with('\n') {
        let rest = &tail_with_overlap[start..];
        let win_end = floor_char_boundary(rest, rest.len().min(BOUNDARY_LINE_SNAP_WINDOW_BYTES));
        let window = &rest[..win_end];
        if let Some(nl_pos) = window.find('\n') {
            start += nl_pos + 1;
        } else if let Some(ws_pos) = window.find(char::is_whitespace) {
            let after_ws = rest[ws_pos..]
                .find(|c: char| !c.is_whitespace())
                .map_or(rest.len(), |rel| ws_pos + rel);
            start += after_ws;
        } else if let Some(delim_pos) = window.find(|c: char| !is_secret_token_char(c)) {
            start += delim_pos;
        } else {
            // Bounded snap: keep UTF-8 char boundary (redaction has already run over the overlap).
        }
    }

    tail_with_overlap[start..].trim_start()
}

fn common_prefix_len(a: &str, b: &str) -> usize {
    a.as_bytes()
        .iter()
        .zip(b.as_bytes().iter())
        .take_while(|(x, y)| x == y)
        .count()
}

/// If `idx` falls inside a `[REDACTED]`, `[REDACTED PEM]`, or `[REDACTED JWT]` marker in `s`,
/// snaps `idx` backward to the opening `'['` (for tail cuts) or forward past `']'` (for head cuts).
fn avoid_splitting_redacted_marker_for_tail(s: &str, mut idx: usize) -> usize {
    idx = ceil_char_boundary(s, idx);
    let lookback_start = floor_char_boundary(s, idx.saturating_sub(16));
    if let Some(rel_open) = s[lookback_start..idx].rfind("[REDACTED") {
        let open_pos = lookback_start + rel_open;
        if let Some(rel_close) = s[open_pos..].find(']') {
            let close_end = open_pos + rel_close + 1;
            if close_end >= idx {
                return open_pos;
            }
        }
    }
    idx
}

fn avoid_splitting_redacted_marker_for_head(s: &str, mut end: usize) -> usize {
    end = floor_char_boundary(s, end);
    let lookback_start = floor_char_boundary(s, end.saturating_sub(16));
    if let Some(rel_open) = s[lookback_start..end].rfind("[REDACTED") {
        let open_pos = lookback_start + rel_open;
        if let Some(rel_close) = s[open_pos..].find(']') {
            let close_end = open_pos + rel_close + 1;
            if close_end > end {
                return open_pos;
            }
        }
    }
    end
}

/// Redacts a head buffer that carries up to `REDACT_SEAM_OVERLAP_BYTES` past `head_budget`,
/// then snaps cleanly back to `<= head_budget` bytes so secrets spanning the head seam are
/// redacted with their full context before truncation.
fn redact_and_slice_head(head_with_overlap: &str, head_budget: usize) -> String {
    if head_with_overlap.len() <= head_budget {
        return redact_orphan_pem_fragments(&redact_secrets(head_with_overlap))
            .trim_end()
            .to_owned();
    }
    // Snap the outer edge of the overlap window back past any partial token (at most 4 KiB back,
    // still keeping >= 4 KiB of overlap past `head_budget`) so a secret cut at the outer edge
    // cannot survive even if earlier redactions shrink the redacted head below `head_budget`.
    let outer_edge_budget = head_with_overlap
        .len()
        .saturating_sub(1)
        .max(head_budget.saturating_add(REDACT_SEAM_OVERLAP_BYTES / 2));
    let safe_input = if head_with_overlap.len() > outer_edge_budget {
        snap_head_cut(head_with_overlap, outer_edge_budget)
    } else {
        head_with_overlap
    };

    let redacted_full = redact_orphan_pem_fragments(&redact_secrets(safe_input));
    let target = head_budget.min(redacted_full.len());
    let mut snapped = snap_head_cut(&redacted_full, target);
    let clean_end = avoid_splitting_redacted_marker_for_head(snapped, snapped.len());
    snapped = snapped[..clean_end].trim_end();

    let mut out = snapped.to_owned();
    // If slicing left an unclosed `-----BEGIN ` marker, redact it.
    if out.contains("-----BEGIN ") && !out.contains("-----END ") {
        out = redact_secrets(&out);
    }
    out
}

/// Redacts a tail buffer that carries up to `REDACT_SEAM_OVERLAP_BYTES` BEFORE the tail cut
/// (so `password = <value>`, `"password": "<value>"`, and `-----BEGIN ... PRIVATE KEY-----`
/// preceding the cut are present during `redact_secrets`), then drops the overlap prefix and
/// slices cleanly to `<= tail_budget` bytes while scrubbing any orphan `-----END ...-----` PEM
/// fragments whose `BEGIN` fell even earlier.
fn redact_and_slice_tail(tail_with_overlap: &str, tail_budget: usize) -> String {
    // First scrub any orphan PEM END markers whose BEGIN was dropped before the overlap window.
    let pre_pem = redact_orphan_pem_fragments(tail_with_overlap);
    let redacted_full = redact_secrets(&pre_pem);
    let post_pem = redact_orphan_pem_fragments(&redacted_full);

    // Discard the leading overlap prefix (bytes before the `tail_budget` seam) using the common
    // prefix with `redact_secrets(raw_overlap)`, so an unredacted partial token at the outer
    // overlap edge can never survive even if large redactions inside the tail shrink `post_pem`
    // below `tail_budget`.
    let after_overlap = if tail_with_overlap.len() > tail_budget && pre_pem == tail_with_overlap {
        let overlap_cut = ceil_char_boundary(
            tail_with_overlap,
            tail_with_overlap.len().saturating_sub(tail_budget),
        );
        let raw_overlap = &tail_with_overlap[..overlap_cut];
        let overlap_redacted = redact_orphan_pem_fragments(&redact_secrets(raw_overlap));
        let prefix_len = common_prefix_len(&overlap_redacted, &post_pem);
        let safe_start = avoid_splitting_redacted_marker_for_tail(&post_pem, prefix_len);
        &post_pem[safe_start..]
    } else {
        post_pem.as_str()
    };

    let sliced = if after_overlap.len() <= tail_budget {
        after_overlap.trim_start()
    } else {
        snap_tail_cut(after_overlap, tail_budget)
    };
    // Run one final orphan-PEM pass in case slicing stepped past a `BEGIN` marker.
    redact_orphan_pem_fragments(sliced).trim_start().to_owned()
}

fn assemble_head_tail(head: &str, tail: &str) -> String {
    let mut out = String::with_capacity(head.len() + TRUNCATION_MARKER.len() + tail.len());
    match (head.is_empty(), tail.is_empty()) {
        (false, false) => {
            out.push_str(head);
            out.push_str(TRUNCATION_MARKER);
            out.push_str(tail);
        }
        (false, true) => {
            out.push_str(head);
            out.push_str("\n[truncated]");
        }
        (true, false) => {
            out.push_str("[truncated]\n");
            out.push_str(tail);
        }
        (true, true) => {
            out.push_str("[truncated]");
        }
    }
    out
}

/// Result of single-pass streaming clean-turn extraction (O(1) memory regardless of line count).
struct StreamedCleanTurn {
    clean_byte_len: usize,
    has_substantive_line: bool,
    has_error: bool,
    /// When `clean_byte_len <= MAX_EXTRACTED_TURN_TEXT_BYTES`, holds the exact complete clean text.
    /// Otherwise holds up to `MAX_EXTRACTED_TURN_HEAD_BYTES + REDACT_SEAM_OVERLAP_BYTES` bytes.
    head_buf: String,
    /// Only populated when `clean_byte_len > MAX_EXTRACTED_TURN_TEXT_BYTES`; holds up to
    /// `STREAM_TAIL_RING_BYTES` bytes from the end of the clean stream.
    tail_buf: String,
    truncated: bool,
}

impl StreamedCleanTurn {
    fn into_bounded_and_redacted(self) -> (String, Option<String>, String) {
        if !self.truncated {
            let text = self.head_buf;
            let redacted = redact_orphan_pem_fragments(&redact_secrets(&text));
            return (text, None, redacted);
        }

        let marker_len = TRUNCATION_MARKER.len();
        let head_budget = MAX_EXTRACTED_TURN_HEAD_BYTES
            .min(MAX_EXTRACTED_TURN_TEXT_BYTES.saturating_sub(marker_len));
        let tail_budget = MAX_EXTRACTED_TURN_TAIL_BYTES.min(
            MAX_EXTRACTED_TURN_TEXT_BYTES.saturating_sub(head_budget.saturating_add(marker_len)),
        );

        let raw_head = snap_head_cut(&self.head_buf, head_budget);
        let raw_tail = snap_tail_cut(&self.tail_buf, tail_budget);
        let raw_text = assemble_head_tail(raw_head, raw_tail);

        let red_head = redact_and_slice_head(&self.head_buf, head_budget);
        let red_tail = redact_and_slice_tail(&self.tail_buf, tail_budget);
        let redacted_text = assemble_head_tail(&red_head, &red_tail);

        (raw_text, Some(red_head), redacted_text)
    }
}

/// Joins borrowed `slices` into a `String` strictly bounded to `max_bytes`.
///
/// Retained for unit testing head/tail boundary snapping and redaction directly.
#[cfg(test)]
fn join_slices_bounded_head_tail(slices: &[&str], max_bytes: usize) -> (String, bool) {
    let total_len: usize = slices.iter().map(|s| s.len()).sum();
    if total_len <= max_bytes {
        let mut out = String::with_capacity(total_len);
        for slice in slices {
            out.push_str(slice);
        }
        return (out, false);
    }

    let marker_len = TRUNCATION_MARKER.len();
    let head_budget = MAX_EXTRACTED_TURN_HEAD_BYTES.min(max_bytes.saturating_sub(marker_len));
    let tail_budget = MAX_EXTRACTED_TURN_TAIL_BYTES
        .min(max_bytes.saturating_sub(head_budget.saturating_add(marker_len)));

    let head_cap = head_budget.saturating_add(REDACT_SEAM_OVERLAP_BYTES);
    let tail_cap = tail_budget.saturating_add(REDACT_SEAM_OVERLAP_BYTES);

    let mut head_buf = String::with_capacity(head_cap.min(total_len));
    for &s in slices {
        let rem = head_cap.saturating_sub(head_buf.len());
        if rem == 0 {
            break;
        }
        if s.len() <= rem {
            head_buf.push_str(s);
        } else {
            head_buf.push_str(truncate_utf8_prefix(s, rem));
            break;
        }
    }

    let mut tail_rev: Vec<&str> = Vec::new();
    let mut tail_bytes = 0usize;
    for &s in slices.iter().rev() {
        let rem = tail_cap.saturating_sub(tail_bytes);
        if rem == 0 {
            break;
        }
        if s.len() <= rem {
            tail_rev.push(s);
            tail_bytes += s.len();
        } else {
            let suf = truncate_utf8_suffix(s, rem);
            if !suf.is_empty() {
                tail_rev.push(suf);
                tail_bytes += suf.len();
            }
            break;
        }
    }
    let mut tail_buf = String::with_capacity(tail_bytes);
    for chunk in tail_rev.into_iter().rev() {
        tail_buf.push_str(chunk);
    }

    let head = snap_head_cut(&head_buf, head_budget);
    let tail = snap_tail_cut(&tail_buf, tail_budget);
    (assemble_head_tail(head, tail), true)
}

/// Returns the longest UTF-8 suffix of `text` with byte length `<= max_bytes`.
#[cfg(test)]
fn truncate_utf8_suffix(text: &str, max_bytes: usize) -> &str {
    if text.len() <= max_bytes {
        return text;
    }
    let mut start = text.len() - max_bytes;
    while start < text.len() && !text.is_char_boundary(start) {
        start += 1;
    }
    &text[start..]
}

/// Collapses runs of whitespace into single ASCII spaces while stopping as soon as the preview
/// exceeds `max_bytes` (so we never allocate a full-size collapsed copy of a large turn).
fn collapse_whitespace_preview(text: &str, max_bytes: usize) -> String {
    let mut out = String::with_capacity(max_bytes.min(text.len()) + 4);
    let mut truncated = false;

    for word in text.split_whitespace() {
        let needed = word.len() + usize::from(!out.is_empty());
        if out.len() + needed > max_bytes {
            if !out.is_empty() && out.len() < max_bytes {
                out.push(' ');
            }
            let rem = max_bytes.saturating_sub(out.len());
            if rem > 0 {
                out.push_str(truncate_utf8_prefix(word, rem));
            }
            truncated = true;
            break;
        }
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(word);
    }

    if truncated {
        out.push_str("...");
    }
    out
}

fn has_structured_error_flag(msg: &Value) -> bool {
    if msg.get("is_error").and_then(Value::as_bool) == Some(true) {
        return true;
    }
    if let Some(blocks) = msg.get("content").and_then(Value::as_array) {
        return blocks
            .iter()
            .any(|b| b.get("is_error").and_then(Value::as_bool) == Some(true));
    }
    false
}

fn bytes_have_error_signal(bytes: &[u8]) -> bool {
    const SIGNALS: &[&[u8]] = &[
        b"error:",
        b"failed",
        b"panic",
        b"exception",
        b"traceback",
        b"exit code",
    ];
    SIGNALS
        .iter()
        .any(|needle| find_ascii_ci_bytes(bytes, needle, 0).is_some())
}

/// Streaming error-signal scanner using a fixed 16-byte stack overlap buffer (O(1) memory).
struct StreamingErrorDetector {
    found: bool,
    prev_tail: [u8; 16],
    prev_tail_len: usize,
}

impl StreamingErrorDetector {
    fn new() -> Self {
        Self {
            found: false,
            prev_tail: [0u8; 16],
            prev_tail_len: 0,
        }
    }

    fn push_str(&mut self, slice: &str) {
        if self.found || slice.is_empty() {
            return;
        }
        let bytes = slice.as_bytes();
        if bytes_have_error_signal(bytes) {
            self.found = true;
            return;
        }
        if self.prev_tail_len > 0 {
            let head_len = bytes.len().min(16);
            let mut bridge = [0u8; 32];
            bridge[..self.prev_tail_len].copy_from_slice(&self.prev_tail[..self.prev_tail_len]);
            bridge[self.prev_tail_len..self.prev_tail_len + head_len]
                .copy_from_slice(&bytes[..head_len]);
            if bytes_have_error_signal(&bridge[..self.prev_tail_len + head_len]) {
                self.found = true;
                return;
            }
        }
        let tail_start = bytes.len().saturating_sub(16);
        let tail_slice = &bytes[tail_start..];
        if tail_slice.len() == 16 {
            self.prev_tail.copy_from_slice(tail_slice);
            self.prev_tail_len = 16;
        } else {
            let keep_prev = self.prev_tail_len.min(16 - tail_slice.len());
            if keep_prev > 0 {
                self.prev_tail
                    .copy_within(self.prev_tail_len - keep_prev..self.prev_tail_len, 0);
            }
            self.prev_tail[keep_prev..keep_prev + tail_slice.len()].copy_from_slice(tail_slice);
            self.prev_tail_len = keep_prev + tail_slice.len();
        }
    }
}

/// Fixed-capacity byte ring buffer keeping the most recent `capacity` bytes (O(1) memory).
struct TailRingBuffer {
    buf: Vec<u8>,
    capacity: usize,
    write_pos: usize,
    filled: bool,
}

impl TailRingBuffer {
    fn new(capacity: usize) -> Self {
        Self {
            buf: Vec::new(),
            capacity,
            write_pos: 0,
            filled: false,
        }
    }

    fn push_bytes(&mut self, bytes: &[u8]) {
        if self.capacity == 0 || bytes.is_empty() {
            return;
        }
        if self.buf.is_empty() {
            self.buf.resize(self.capacity, 0);
        }
        if bytes.len() >= self.capacity {
            let start = bytes.len() - self.capacity;
            self.buf.copy_from_slice(&bytes[start..]);
            self.write_pos = 0;
            self.filled = true;
            return;
        }
        let first = (self.capacity - self.write_pos).min(bytes.len());
        self.buf[self.write_pos..self.write_pos + first].copy_from_slice(&bytes[..first]);
        let rem = bytes.len() - first;
        if rem > 0 {
            self.buf[..rem].copy_from_slice(&bytes[first..]);
            self.write_pos = rem;
            self.filled = true;
        } else {
            self.write_pos += first;
            if self.write_pos == self.capacity {
                self.write_pos = 0;
                self.filled = true;
            }
        }
    }

    fn into_utf8_string(self) -> String {
        if self.buf.is_empty() || (!self.filled && self.write_pos == 0) {
            return String::new();
        }
        let raw = if !self.filled {
            self.buf[..self.write_pos].to_vec()
        } else {
            let mut out = Vec::with_capacity(self.capacity);
            out.extend_from_slice(&self.buf[self.write_pos..]);
            out.extend_from_slice(&self.buf[..self.write_pos]);
            out
        };
        // Skip up to 3 leading UTF-8 continuation bytes (`10xxxxxx`) if the ring overwrote mid-char.
        let mut start = 0usize;
        while start < raw.len() && (raw[start] & 0b1100_0000) == 0b1000_0000 {
            start += 1;
        }
        match std::str::from_utf8(&raw[start..]) {
            Ok(valid) => valid.to_owned(),
            Err(_) => String::from_utf8_lossy(&raw[start..]).into_owned(),
        }
    }
}

/// ASCII case-insensitive substring search over raw bytes (safe on UTF-8 byte slices because ASCII
/// bytes `0x00..=0x7F` never appear inside multi-byte UTF-8 sequences).
fn find_ascii_ci_bytes(haystack: &[u8], needle_lower_ascii: &[u8], from: usize) -> Option<usize> {
    let n = needle_lower_ascii.len();
    if n == 0 || from + n > haystack.len() {
        return None;
    }
    for i in from..=(haystack.len() - n) {
        if haystack[i..i + n]
            .iter()
            .zip(needle_lower_ascii.iter())
            .all(|(a, b)| a.to_ascii_lowercase() == *b)
        {
            return Some(i);
        }
    }
    None
}

/// Returns the byte offset of `needle_lower_ascii` inside `haystack` starting at `from` using
/// ASCII case-insensitive matching.
fn find_ascii_ci(haystack: &str, needle_lower_ascii: &[u8], from: usize) -> Option<usize> {
    find_ascii_ci_bytes(haystack.as_bytes(), needle_lower_ascii, from)
}

/// Single-pass O(n) streaming scanner over `parts` (conceptually joined by `'\n'`) that strips
/// `<SYSTEM_MESSAGE>...</SYSTEM_MESSAGE>` blocks (case-insensitive, multiline, nested across
/// parts, sibling, orphan closing, and unclosed tags) and invokes `emit` for each kept slice.
///
/// Strictly O(n) linear time (single forward scan using `<` tag dispatch) and O(1) memory.
fn for_each_non_system_slice<'a, F: FnMut(&'a str)>(parts: &[&'a str], mut emit: F) {
    const OPEN_TAG: &[u8] = b"<system_message>";
    const CLOSE_TAG: &[u8] = b"</system_message>";

    struct NonSystemEmitter<F> {
        emit: F,
        emitted_any: bool,
        last_emitted_ws: bool,
        closed_needs_space_check: bool,
    }

    impl<F> NonSystemEmitter<F> {
        fn push_non_empty<'b>(&mut self, seg: &'b str)
        where
            F: FnMut(&'b str),
        {
            if seg.is_empty() {
                return;
            }
            if self.closed_needs_space_check {
                let next_is_ws = seg.chars().next().is_some_and(char::is_whitespace);
                if self.emitted_any && !self.last_emitted_ws && !next_is_ws {
                    (self.emit)(" ");
                }
                self.closed_needs_space_check = false;
            }
            (self.emit)(seg);
            self.emitted_any = true;
            self.last_emitted_ws = seg.chars().next_back().is_some_and(char::is_whitespace);
        }

        fn push_part_newline<'b>(&mut self)
        where
            F: FnMut(&'b str),
        {
            if self.emitted_any {
                self.closed_needs_space_check = false;
                (self.emit)("\n");
                self.last_emitted_ws = true;
            }
        }
    }

    let mut depth: usize = 0;
    let mut emitter = NonSystemEmitter {
        emit: &mut emit,
        emitted_any: false,
        last_emitted_ws: false,
        closed_needs_space_check: false,
    };

    for (part_idx, &part) in parts.iter().enumerate() {
        if part_idx > 0 && depth == 0 {
            emitter.push_part_newline();
        }

        let bytes = part.as_bytes();
        let len = bytes.len();
        let mut i = 0usize;
        let mut plain_start = 0usize;

        while i < len {
            if bytes[i] == b'<' {
                if i + OPEN_TAG.len() <= len
                    && bytes[i..i + OPEN_TAG.len()].eq_ignore_ascii_case(OPEN_TAG)
                {
                    if depth == 0 && i > plain_start {
                        emitter.push_non_empty(&part[plain_start..i]);
                    }
                    depth += 1;
                    i += OPEN_TAG.len();
                    plain_start = i;
                    continue;
                }
                if depth > 0
                    && i + CLOSE_TAG.len() <= len
                    && bytes[i..i + CLOSE_TAG.len()].eq_ignore_ascii_case(CLOSE_TAG)
                {
                    depth -= 1;
                    i += CLOSE_TAG.len();
                    plain_start = i;
                    if depth == 0 {
                        emitter.closed_needs_space_check = true;
                    }
                    continue;
                }
            }
            i += 1;
        }

        if depth == 0 && plain_start < len {
            emitter.push_non_empty(&part[plain_start..]);
        }
    }
}

/// Strips `<SYSTEM_MESSAGE>...</SYSTEM_MESSAGE>` blocks (case-insensitive, multiline,
/// tracking nesting depth across nested blocks, handling multiple sibling blocks,
/// orphan closing tags, and unclosed outer or inner `<SYSTEM_MESSAGE>` safely without
/// panicking on UTF-8 char boundaries).
#[cfg(test)]
fn strip_system_message_blocks(input: &str) -> String {
    let mut out = String::new();
    for_each_non_system_slice(&[input], |s| out.push_str(s));
    out
}

const SALIENCE_BLOCK_HEADERS: &[&str] = &[
    "Pre-compaction salience highlights (include these in the checkpoint):",
    "Active pinned skills to preserve:",
    "Additional compaction instructions:",
];

const SALIENCE_BLOCK_HEADERS_LOWER: &[&[u8]] = &[
    b"pre-compaction salience highlights (include these in the checkpoint):",
    b"active pinned skills to preserve:",
    b"additional compaction instructions:",
];

fn starts_with_salience_header(trimmed: &str) -> bool {
    SALIENCE_BLOCK_HEADERS.iter().any(|header| {
        trimmed.len() >= header.len()
            && trimmed.as_bytes()[..header.len()].eq_ignore_ascii_case(header.as_bytes())
    })
}

fn find_earliest_salience_header(piece: &str) -> Option<usize> {
    SALIENCE_BLOCK_HEADERS_LOWER
        .iter()
        .filter_map(|hdr| find_ascii_ci(piece, hdr, 0))
        .min()
}

/// Extracts up to `buf.len()` bytes of the trimmed start of a multi-piece logical line without
/// heap allocation.
fn collect_trimmed_line_prefix<'b>(pieces: &[&str], buf: &'b mut [u8; 128]) -> &'b str {
    let mut len = 0usize;
    let mut started = false;
    for &p in pieces {
        let s = if started { p } else { p.trim_start() };
        if s.is_empty() {
            continue;
        }
        started = true;
        let rem = buf.len() - len;
        if rem == 0 {
            break;
        }
        let take = truncate_utf8_prefix(s, rem).len();
        buf[len..len + take].copy_from_slice(&s.as_bytes()[..take]);
        len += take;
        if len >= buf.len() {
            break;
        }
    }
    std::str::from_utf8(&buf[..len]).unwrap_or("").trim_end()
}

/// Streaming O(1)-memory accumulator for clean turn text.
///
/// Tracks:
/// - leading whitespace trimming (zero buffering of leading blank lines/spaces),
/// - trailing whitespace deferral (only materialized when followed by non-whitespace, so trailing
///   whitespace never inflates `clean_byte_len` or enters head/tail buffers),
/// - exact `clean_byte_len`,
/// - bounded `head_buf` (up to `MAX_EXTRACTED_TURN_TEXT_BYTES` when untruncated, or
///   `MAX_EXTRACTED_TURN_HEAD_BYTES + REDACT_SEAM_OVERLAP_BYTES` once truncated),
/// - bounded `tail_ring` (`STREAM_TAIL_RING_BYTES` once truncated), and
/// - full-turn `has_error` detection via `StreamingErrorDetector`.
struct CleanTurnAccumulator {
    started: bool,
    /// Deferred trailing whitespace: separate exact newline counter and bounded non-newline
    /// whitespace buffer so even megabytes of blank lines or spaces stay O(1) memory while
    /// preserving exact newlines/spaces when followed by non-whitespace.
    pending_ws: String,
    pending_ws_overflow_newlines: usize,
    pending_ws_overflow_spaces: usize,
    clean_byte_len: usize,
    has_substantive_line: bool,
    error_detector: StreamingErrorDetector,
    head_buf: String,
    tail_ring: TailRingBuffer,
    truncated: bool,
}

impl CleanTurnAccumulator {
    fn new() -> Self {
        Self {
            started: false,
            pending_ws: String::new(),
            pending_ws_overflow_newlines: 0,
            pending_ws_overflow_spaces: 0,
            clean_byte_len: 0,
            has_substantive_line: false,
            error_detector: StreamingErrorDetector::new(),
            head_buf: String::new(),
            tail_ring: TailRingBuffer::new(STREAM_TAIL_RING_BYTES),
            truncated: false,
        }
    }

    fn emit_raw_chunk(&mut self, chunk: &str) {
        if chunk.is_empty() {
            return;
        }
        self.error_detector.push_str(chunk);

        let new_total = self.clean_byte_len.saturating_add(chunk.len());
        if !self.truncated {
            if new_total <= MAX_EXTRACTED_TURN_TEXT_BYTES {
                self.head_buf.push_str(chunk);
                self.clean_byte_len = new_total;
                return;
            }
            // Transition into truncated mode: seed `tail_ring` from the tail of `head_buf` and
            // cap `head_buf` at `MAX_EXTRACTED_TURN_HEAD_BYTES + REDACT_SEAM_OVERLAP_BYTES`.
            self.truncated = true;
            let head_cap = MAX_EXTRACTED_TURN_HEAD_BYTES + REDACT_SEAM_OVERLAP_BYTES;
            let tail_seed_start = self.head_buf.len().saturating_sub(STREAM_TAIL_RING_BYTES);
            self.tail_ring
                .push_bytes(&self.head_buf.as_bytes()[tail_seed_start..]);
            if self.head_buf.len() > head_cap {
                let cut = floor_char_boundary(&self.head_buf, head_cap);
                self.head_buf.truncate(cut);
                self.head_buf.shrink_to(head_cap);
            }
        }

        let head_cap = MAX_EXTRACTED_TURN_HEAD_BYTES + REDACT_SEAM_OVERLAP_BYTES;
        if self.head_buf.len() < head_cap {
            let rem = head_cap - self.head_buf.len();
            self.head_buf.push_str(truncate_utf8_prefix(chunk, rem));
        }
        self.tail_ring.push_bytes(chunk.as_bytes());
        self.clean_byte_len = new_total;
    }

    fn emit_repeated_bytes(&mut self, byte: u8, count: usize) {
        const NL_CHUNK: &str = "\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\
             \n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n";
        const SPACE_CHUNK: &str =
            "                                                                ";
        let unit = if byte == b'\n' { NL_CHUNK } else { SPACE_CHUNK };
        let mut rem = count;
        while rem > 0 {
            let take = rem.min(unit.len());
            self.emit_raw_chunk(&unit[..take]);
            rem -= take;
        }
    }

    fn flush_pending_ws(&mut self) {
        if self.pending_ws.is_empty()
            && self.pending_ws_overflow_newlines == 0
            && self.pending_ws_overflow_spaces == 0
        {
            return;
        }
        let ws = std::mem::take(&mut self.pending_ws);
        let overflow_nls = std::mem::take(&mut self.pending_ws_overflow_newlines);
        let overflow_spaces = std::mem::take(&mut self.pending_ws_overflow_spaces);
        if !ws.is_empty() {
            self.emit_raw_chunk(&ws);
        }
        if overflow_nls > 0 {
            self.emit_repeated_bytes(b'\n', overflow_nls);
        }
        if overflow_spaces > 0 {
            self.emit_repeated_bytes(b' ', overflow_spaces);
        }
    }

    fn push_pending_ws_str(&mut self, ws: &str) {
        const MAX_PENDING_WS_BUF: usize = 8 * 1024;
        if self.pending_ws_overflow_newlines == 0 && self.pending_ws_overflow_spaces == 0 {
            if self.pending_ws.len() + ws.len() <= MAX_PENDING_WS_BUF {
                self.pending_ws.push_str(ws);
                return;
            }
            let rem = MAX_PENDING_WS_BUF.saturating_sub(self.pending_ws.len());
            let fit = truncate_utf8_prefix(ws, rem);
            self.pending_ws.push_str(fit);
            let rest = &ws[fit.len()..];
            let nls = rest.bytes().filter(|&b| b == b'\n').count();
            self.pending_ws_overflow_newlines =
                self.pending_ws_overflow_newlines.saturating_add(nls);
            self.pending_ws_overflow_spaces = self
                .pending_ws_overflow_spaces
                .saturating_add(rest.len().saturating_sub(nls));
        } else {
            let nls = ws.bytes().filter(|&b| b == b'\n').count();
            self.pending_ws_overflow_newlines =
                self.pending_ws_overflow_newlines.saturating_add(nls);
            self.pending_ws_overflow_spaces = self
                .pending_ws_overflow_spaces
                .saturating_add(ws.len().saturating_sub(nls));
        }
    }

    fn push_clean_slice(&mut self, slice: &str) {
        if slice.is_empty() {
            return;
        }
        let slice = if !self.started {
            let trimmed = slice.trim_start();
            if trimmed.is_empty() {
                return;
            }
            self.started = true;
            trimmed
        } else {
            slice
        };

        let trimmed_end = slice.trim_end();
        if trimmed_end.is_empty() {
            self.push_pending_ws_str(slice);
            return;
        }

        self.flush_pending_ws();
        self.emit_raw_chunk(trimmed_end);

        let trailing = &slice[trimmed_end.len()..];
        if !trailing.is_empty() {
            self.push_pending_ws_str(trailing);
        }
    }

    fn push_newlines(&mut self, count: usize) {
        if !self.started || count == 0 {
            return;
        }
        const MAX_PENDING_WS_BUF: usize = 8 * 1024;
        if self.pending_ws_overflow_newlines == 0 && self.pending_ws_overflow_spaces == 0 {
            let rem = MAX_PENDING_WS_BUF.saturating_sub(self.pending_ws.len());
            let take = rem.min(count);
            for _ in 0..take {
                self.pending_ws.push('\n');
            }
            self.pending_ws_overflow_newlines = self
                .pending_ws_overflow_newlines
                .saturating_add(count - take);
        } else {
            self.pending_ws_overflow_newlines =
                self.pending_ws_overflow_newlines.saturating_add(count);
        }
    }

    fn flush_line_pieces(
        &mut self,
        pieces: &mut Vec<&str>,
        in_salience: &mut bool,
        pending_nls: &mut usize,
    ) {
        let is_blank = pieces.iter().all(|p| p.trim().is_empty());
        if is_blank {
            pieces.clear();
            if *in_salience {
                *in_salience = false;
            } else if self.started {
                *pending_nls += 1;
            }
            return;
        }

        let mut prefix_buf = [0u8; 128];
        let trimmed_start = if pieces.len() == 1 {
            pieces[0].trim()
        } else {
            collect_trimmed_line_prefix(pieces, &mut prefix_buf)
        };

        if starts_with_salience_header(trimmed_start) {
            *in_salience = true;
            pieces.clear();
            return;
        }

        if *in_salience {
            if trimmed_start.starts_with("- ") || trimmed_start.starts_with("* ") {
                pieces.clear();
                return;
            }
            *in_salience = false;
        }

        // Track whether this emitted line is substantive (not pure tool-status noise).
        if !self.has_substantive_line {
            let line_is_substantive = if pieces.len() == 1 {
                let piece = pieces[0].strip_suffix('\r').unwrap_or(pieces[0]);
                let kept = match find_earliest_salience_header(piece) {
                    Some(pos) => piece[..pos].trim(),
                    None => piece.trim(),
                };
                !kept.is_empty() && !is_noise_token_sequence(kept)
            } else {
                let mut joined = String::new();
                for &raw_p in pieces.iter() {
                    let p = raw_p.strip_suffix('\r').unwrap_or(raw_p);
                    let seg = match find_earliest_salience_header(p) {
                        Some(pos) => &p[..pos],
                        None => p,
                    };
                    if joined.len() < 512 {
                        let rem = 512 - joined.len();
                        joined.push_str(truncate_utf8_prefix(seg, rem));
                    }
                    if find_earliest_salience_header(p).is_some() {
                        break;
                    }
                }
                let trimmed = joined.trim();
                !trimmed.is_empty() && !is_noise_token_sequence(trimmed)
            };
            if line_is_substantive {
                self.has_substantive_line = true;
            }
        }

        let mut emitted_any = false;
        for &raw_piece in pieces.iter() {
            let piece = raw_piece.strip_suffix('\r').unwrap_or(raw_piece);
            if let Some(hdr_pos) = find_earliest_salience_header(piece) {
                let before = &piece[..hdr_pos];
                if !before.is_empty() {
                    if !emitted_any && self.started {
                        let nl_count = (*pending_nls).max(1);
                        self.push_newlines(nl_count);
                        *pending_nls = 0;
                    }
                    self.push_clean_slice(before);
                    emitted_any = true;
                }
                *in_salience = true;
                break;
            }
            if !piece.is_empty() {
                if !emitted_any && self.started {
                    let nl_count = (*pending_nls).max(1);
                    self.push_newlines(nl_count);
                    *pending_nls = 0;
                }
                self.push_clean_slice(piece);
                emitted_any = true;
            }
        }
        if emitted_any {
            *pending_nls = 1;
        }
        pieces.clear();
    }

    fn finish(self) -> StreamedCleanTurn {
        // Any remaining `pending_trailing_ws_bytes` is trailing whitespace at the end of the turn
        // and is intentionally discarded (matching `.trim()` semantics).
        let tail_buf = if self.truncated {
            self.tail_ring.into_utf8_string()
        } else {
            String::new()
        };
        StreamedCleanTurn {
            clean_byte_len: self.clean_byte_len,
            has_substantive_line: self.has_substantive_line,
            has_error: self.error_detector.found,
            head_buf: self.head_buf,
            tail_buf,
            truncated: self.truncated,
        }
    }
}

/// Streams `<SYSTEM_MESSAGE>` stripping, prior salience block stripping, tool-status noise
/// detection, error-signal scanning, and bounded head/tail capture over `parts` in a single pass
/// using O(1) memory regardless of line count.
fn extract_clean_bounded_turn_text(parts: &[&str]) -> StreamedCleanTurn {
    let mut acc = CleanTurnAccumulator::new();
    let mut line_pieces: Vec<&str> = Vec::with_capacity(8);
    let mut in_salience_block = false;
    let mut pending_newlines: usize = 0;

    for_each_non_system_slice(parts, |slice| {
        let mut rest = slice;
        while let Some(nl) = rest.find('\n') {
            let before = &rest[..nl];
            if !before.is_empty() {
                line_pieces.push(before);
            }
            acc.flush_line_pieces(
                &mut line_pieces,
                &mut in_salience_block,
                &mut pending_newlines,
            );
            rest = &rest[nl + 1..];
        }
        if !rest.is_empty() {
            line_pieces.push(rest);
        }
    });

    if !line_pieces.is_empty() {
        acc.flush_line_pieces(
            &mut line_pieces,
            &mut in_salience_block,
            &mut pending_newlines,
        );
    }

    acc.finish()
}

fn is_noise_token_sequence(line: &str) -> bool {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return false;
    }

    // Exact/prefix boilerplate lines (zero allocation via ASCII case-insensitive comparisons).
    if trimmed.eq_ignore_ascii_case("command output:")
        || trimmed.eq_ignore_ascii_case("ok")
        || trimmed.eq_ignore_ascii_case("done")
        || trimmed.eq_ignore_ascii_case("success")
        || trimmed.eq_ignore_ascii_case("completed")
    {
        return true;
    }

    const CMD_EXIT_PREFIX: &str = "command exited with code ";
    if trimmed.len() > CMD_EXIT_PREFIX.len()
        && trimmed.is_char_boundary(CMD_EXIT_PREFIX.len())
        && trimmed[..CMD_EXIT_PREFIX.len()].eq_ignore_ascii_case(CMD_EXIT_PREFIX)
        && is_exit_code_suffix(&trimmed[CMD_EXIT_PREFIX.len()..])
    {
        return true;
    }

    const EXIT_CODE_PREFIX: &str = "exit code:";
    if trimmed.len() > EXIT_CODE_PREFIX.len()
        && trimmed.is_char_boundary(EXIT_CODE_PREFIX.len())
        && trimmed[..EXIT_CODE_PREFIX.len()].eq_ignore_ascii_case(EXIT_CODE_PREFIX)
        && is_exit_code_suffix(trimmed[EXIT_CODE_PREFIX.len()..].trim())
    {
        return true;
    }

    const STATUS_PREFIX: &str = "status=";
    if trimmed.len() > STATUS_PREFIX.len()
        && trimmed.is_char_boundary(STATUS_PREFIX.len())
        && trimmed[..STATUS_PREFIX.len()].eq_ignore_ascii_case(STATUS_PREFIX)
        && is_status_value(&trimmed[STATUS_PREFIX.len()..])
    {
        return true;
    }

    // One or more bare `[tool_use:...]` / `[functionCall:...]` markers (optionally separated by spaces).
    const TOOL_USE_PREFIX: &str = "[tool_use:";
    const FUNC_CALL_PREFIX: &str = "[functioncall:";
    let mut rest = trimmed;
    let mut matched_marker = false;
    while !rest.is_empty() {
        let starts_tool = rest.len() >= TOOL_USE_PREFIX.len()
            && rest.is_char_boundary(TOOL_USE_PREFIX.len())
            && rest[..TOOL_USE_PREFIX.len()].eq_ignore_ascii_case(TOOL_USE_PREFIX);
        let starts_fn = !starts_tool
            && rest.len() >= FUNC_CALL_PREFIX.len()
            && rest.is_char_boundary(FUNC_CALL_PREFIX.len())
            && rest[..FUNC_CALL_PREFIX.len()].eq_ignore_ascii_case(FUNC_CALL_PREFIX);
        if starts_tool || starts_fn {
            let Some(end) = rest.find(']') else {
                return false;
            };
            matched_marker = true;
            rest = rest[end + 1..].trim_start();
        } else {
            return false;
        }
    }
    matched_marker
}

fn is_exit_code_suffix(s: &str) -> bool {
    let s = s.trim_end_matches('.');
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit() || b == b'-')
}

fn is_status_value(s: &str) -> bool {
    let val = s.trim_end_matches(['.', ',', ';']);
    val.eq_ignore_ascii_case("completed")
        || val.eq_ignore_ascii_case("complete")
        || val.eq_ignore_ascii_case("ok")
        || val.eq_ignore_ascii_case("done")
        || val.eq_ignore_ascii_case("success")
        || val.eq_ignore_ascii_case("succeeded")
        || val.eq_ignore_ascii_case("running")
        || val.eq_ignore_ascii_case("pending")
}

fn normalized_fingerprint(text: &str) -> u64 {
    let normalized = collapse_whitespace(text).to_ascii_lowercase();
    fnv1a_64(&normalized)
}

fn infer_role(outer: &serde_json::Map<String, Value>, inner: &Value) -> String {
    if let Some(role) = inner.get("role").and_then(Value::as_str) {
        let trimmed = role.trim();
        if !trimmed.is_empty() {
            return normalize_role(trimmed);
        }
    }
    if let Some(role) = outer.get("role").and_then(Value::as_str) {
        let trimmed = role.trim();
        if !trimmed.is_empty() {
            return normalize_role(trimmed);
        }
    }
    if let Some(ty) = outer.get("type").and_then(Value::as_str) {
        match ty.trim().to_ascii_lowercase().as_str() {
            "user" | "human" => return "user".to_owned(),
            "assistant" | "model" | "ai" => return "assistant".to_owned(),
            "tool" | "tool_result" | "function_call_output" => return "tool".to_owned(),
            "system" => return "system".to_owned(),
            _ => {}
        }
    }
    "turn".to_owned()
}

fn normalize_role(role: &str) -> String {
    match role.to_ascii_lowercase().as_str() {
        "model" | "ai" => "assistant".to_owned(),
        "human" => "user".to_owned(),
        other => other.to_owned(),
    }
}

fn collect_text_from_turn<'a>(value: &'a Value, out: &mut Vec<std::borrow::Cow<'a, str>>) {
    let Some(obj) = value.as_object() else {
        if let Some(s) = value.as_str() {
            out.push(std::borrow::Cow::Borrowed(s));
        }
        return;
    };

    if let Some(content) = obj.get("content") {
        collect_content_value(content, out);
    }
    if let Some(parts) = obj.get("parts") {
        collect_content_value(parts, out);
    }
    if let Some(text) = obj.get("text").and_then(Value::as_str) {
        out.push(std::borrow::Cow::Borrowed(text));
    }
    if let Some(output) = obj.get("output").and_then(Value::as_str) {
        out.push(std::borrow::Cow::Borrowed(output));
    }
}

fn collect_content_value<'a>(value: &'a Value, out: &mut Vec<std::borrow::Cow<'a, str>>) {
    match value {
        Value::String(s) => out.push(std::borrow::Cow::Borrowed(s.as_str())),
        Value::Array(items) => {
            for item in items {
                match item {
                    Value::String(s) => out.push(std::borrow::Cow::Borrowed(s.as_str())),
                    Value::Object(map) => {
                        if let Some(text) = map.get("text").and_then(Value::as_str) {
                            out.push(std::borrow::Cow::Borrowed(text));
                        } else if let Some(input_text) =
                            map.get("input_text").and_then(Value::as_str)
                        {
                            out.push(std::borrow::Cow::Borrowed(input_text));
                        } else if let Some(output_text) =
                            map.get("output_text").and_then(Value::as_str)
                        {
                            out.push(std::borrow::Cow::Borrowed(output_text));
                        } else if map.get("type").and_then(Value::as_str) == Some("tool_use")
                            && let Some(name) = map.get("name").and_then(Value::as_str)
                        {
                            out.push(std::borrow::Cow::Owned(format!("[tool_use:{name}]")));
                        } else if let Some(fc) =
                            map.get("functionCall").or_else(|| map.get("function_call"))
                            && let Some(name) = fc.get("name").and_then(Value::as_str)
                        {
                            out.push(std::borrow::Cow::Owned(format!("[functionCall:{name}]")));
                        } else if let Some(content) = map.get("content") {
                            collect_content_value(content, out);
                        }
                    }
                    _ => {}
                }
            }
        }
        Value::Object(map) => {
            if let Some(text) = map.get("text").and_then(Value::as_str) {
                out.push(std::borrow::Cow::Borrowed(text));
            }
        }
        _ => {}
    }
}

fn collapse_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn score_and_select_turns(turns: &[ExtractedTurn], options: &PreCompactOptions) -> Vec<KeptTurn> {
    let goal = turns
        .iter()
        .rev()
        .find(|t| t.role == "user")
        .or_else(|| turns.last())
        .map(|t| t.goal_text.clone())
        .unwrap_or_default();

    let n = turns.len();
    let candidates: Vec<ScoreCandidate> = turns
        .iter()
        .enumerate()
        .map(|(pos, turn)| ScoreCandidate {
            id: format!("turn-{}", turn.index),
            content_key: normalized_fingerprint(&turn.redacted_preview),
            preview: turn.redacted_preview.clone(),
            tokens: turn.tokens,
            role: redact_secrets(&turn.role),
            is_mutating: turn.is_mutating,
            has_error: turn.has_error,
            position_ratio: if n <= 1 {
                1.0
            } else {
                pos as f64 / (n - 1) as f64
            },
        })
        .collect();

    let request = ScoreRequest { goal, candidates };

    let scorer: Box<dyn SalienceScorer> = ScorerConfig::resolve_with_api_key_file(
        options.scorer_url.clone(),
        options.scorer_fallback_url.clone(),
        options.scorer_timeout_ms,
        options.ca_cert.clone(),
        options.scorer_api_key_file.clone(),
    )
    .and_then(|cfg| cfg.build_scorer(None))
    .unwrap_or_else(|_| Box::new(HeuristicScorer));

    let scores = scorer
        .score(&request)
        .or_else(|_| HeuristicScorer.score(&request))
        .unwrap_or_default();

    let mut scored: Vec<KeptTurn> = turns
        .iter()
        .filter_map(|turn| {
            let id = format!("turn-{}", turn.index);
            let score = scores.get(&id).copied().unwrap_or(0.0);
            if score >= options.threshold {
                Some(KeptTurn {
                    index: turn.index,
                    role: turn.role.clone(),
                    score,
                    preview: turn.preview.clone(),
                })
            } else {
                None
            }
        })
        .collect();

    // Select top-K unique turns by highest score (tie-breaking toward more recent turns).
    scored.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| b.index.cmp(&a.index))
    });

    let mut seen_fingerprints: HashSet<u64> = HashSet::new();
    let mut unique_scored = Vec::with_capacity(scored.len().min(options.top));
    for turn in scored {
        let fp = normalized_fingerprint(&turn.preview);
        if seen_fingerprints.insert(fp) {
            unique_scored.push(turn);
            if unique_scored.len() >= options.top {
                break;
            }
        }
    }

    // Preserve chronological order in output.
    unique_scored.sort_by_key(|t| t.index);
    unique_scored
}

fn push_unique_non_empty(out: &mut Vec<String>, candidate: &str) {
    let trimmed = candidate.trim();
    if !trimmed.is_empty() && !out.iter().any(|existing| existing == trimmed) {
        out.push(trimmed.to_owned());
    }
}

fn generate_hook_compaction_id() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    format!("cmp_pre_{nanos:016x}")
}

#[allow(clippy::too_many_arguments)]
fn record_telemetry(
    sink: Option<&TelemetrySink>,
    session_id: &str,
    format: PreCompactOutputFormat,
    total_turns: usize,
    kept_turns: usize,
    pinned_skills_count: usize,
    extra_instructions_count: usize,
    gated: bool,
    start: Instant,
) {
    let Some(sink) = sink else {
        return;
    };
    let event = PreCompactTelemetryEvent {
        schema: sink.schema().to_owned(),
        event: "pre_compact".to_owned(),
        kind: "compaction_salience".to_owned(),
        timestamp: current_utc_rfc3339(),
        session_id: session_id.to_owned(),
        provider: format.inferred_provider(),
        format: format.as_str().to_owned(),
        total_turns,
        kept_turns,
        pinned_skills_count,
        extra_instructions_count,
        gated,
        duration_ms: start.elapsed().as_millis() as u64,
    };
    let _ = sink.record_serializable(&event);
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn agy_byte_step_defaults_are_raised() {
        assert_eq!(DEFAULT_AGY_MIN_BYTES, 1_600_000);
        assert_eq!(DEFAULT_AGY_STEP_BYTES, 600_000);

        let path = Path::new("/tmp/test-agy.jsonl");
        assert!(!should_fire_agy_gate(
            None,
            "s1",
            path,
            1_599_999,
            DEFAULT_AGY_MIN_BYTES,
            DEFAULT_AGY_STEP_BYTES,
        ));
        assert!(should_fire_agy_gate(
            None,
            "s1",
            path,
            1_600_000,
            DEFAULT_AGY_MIN_BYTES,
            DEFAULT_AGY_STEP_BYTES,
        ));

        let dir = tempfile::tempdir().unwrap();
        let store = StateStore::new(dir.path());
        store
            .save_watermark(&TranscriptWatermark {
                session_id: "s1".to_owned(),
                transcript_path: path.display().to_string(),
                last_bytes: 1_600_000,
                updated_at: "2027-01-01T00:00:00Z".to_owned(),
            })
            .unwrap();
        assert!(!should_fire_agy_gate(
            Some(&store),
            "s1",
            path,
            2_199_999,
            DEFAULT_AGY_MIN_BYTES,
            DEFAULT_AGY_STEP_BYTES,
        ));
        assert!(should_fire_agy_gate(
            Some(&store),
            "s1",
            path,
            2_200_000,
            DEFAULT_AGY_MIN_BYTES,
            DEFAULT_AGY_STEP_BYTES,
        ));
    }

    #[test]
    fn strip_system_message_blocks_handles_case_multiline_utf8_and_unclosed() {
        // Single & case-insensitive
        assert_eq!(
            strip_system_message_blocks("before <SYSTEM_MESSAGE>secret</SYSTEM_MESSAGE> after")
                .trim(),
            "before  after"
        );
        assert_eq!(
            strip_system_message_blocks("before<SYSTEM_MESSAGE>secret</SYSTEM_MESSAGE>after")
                .trim(),
            "before after"
        );
        assert_eq!(
            strip_system_message_blocks("a <system_message>line1\nline2</System_Message> b").trim(),
            "a  b"
        );
        // Multiple blocks
        let multi = "Keep 1 <SYSTEM_MESSAGE>drop 1</SYSTEM_MESSAGE> Keep 2 <system_message>drop 2</system_message> Keep 3";
        let cleaned = strip_system_message_blocks(multi);
        assert!(cleaned.contains("Keep 1"));
        assert!(cleaned.contains("Keep 2"));
        assert!(cleaned.contains("Keep 3"));
        assert!(!cleaned.contains("drop 1"));
        assert!(!cleaned.contains("drop 2"));
        // UTF-8 multibyte text around and inside tags (must not panic)
        let utf8 = "สวัสดี <SYSTEM_MESSAGE>ข้อผิดพลาด error: failed 🚀</SYSTEM_MESSAGE> จบแล้ว";
        let cleaned_utf8 = strip_system_message_blocks(utf8);
        assert!(cleaned_utf8.contains("สวัสดี"));
        assert!(cleaned_utf8.contains("จบแล้ว"));
        assert!(!cleaned_utf8.contains("error:"));
        assert!(!cleaned_utf8.contains("🚀"));
        // Unclosed trailing <SYSTEM_MESSAGE>
        let unclosed = "User goal café <SYSTEM_MESSAGE>trailing unclosed error: panic";
        assert_eq!(
            strip_system_message_blocks(unclosed).trim(),
            "User goal café"
        );
    }

    #[test]
    fn strip_system_message_blocks_handles_nested_and_orphan_tags() {
        // Nested blocks with outer text before/after and mixed casing.
        let nested = "Before <SYSTEM_MESSAGE>outer head <system_message>inner secret</System_Message> outer tail</system_message> After";
        let cleaned = strip_system_message_blocks(nested);
        assert!(cleaned.contains("Before"));
        assert!(cleaned.contains("After"));
        assert!(!cleaned.contains("outer head"));
        assert!(!cleaned.contains("inner secret"));
        assert!(!cleaned.contains("outer tail"));
        assert!(!cleaned.to_ascii_lowercase().contains("system_message"));

        // Nested with unclosed outer tag drops through end of string.
        let nested_unclosed = "Keep <SYSTEM_MESSAGE>outer <system_message>inner</SYSTEM_MESSAGE> still unclosed outer";
        assert_eq!(strip_system_message_blocks(nested_unclosed).trim(), "Keep");

        // Orphan closing tag does not panic or drop valid content.
        let orphan = "Prefix </SYSTEM_MESSAGE> Suffix";
        assert_eq!(strip_system_message_blocks(orphan), orphan);

        // Adjacent nested and sibling blocks with multibyte UTF-8.
        let mixed = "เริ่ม<SYSTEM_MESSAGE>ชั้น1\n<System_Message>ชั้น2</SYSTEM_MESSAGE>\nท้าย1</system_message>กลาง<SYSTEM_MESSAGE>พี่น้อง</SYSTEM_MESSAGE>จบ";
        assert_eq!(strip_system_message_blocks(mixed), "เริ่ม กลาง จบ");
    }

    #[test]
    fn strip_salience_blocks_is_idempotent_and_prevents_recursive_reinjection() {
        let messages = vec![
            json!({"role": "user", "content": "error: build failed in crate alpha"}),
            json!({"role": "assistant", "content": "fixed alpha and all tests pass"}),
        ];

        let opts = PreCompactOptions {
            format: PreCompactOutputFormat::Agy,
            threshold: 0.40,
            ..Default::default()
        };
        let discovery = HookDiscoveryConfig::default();

        let stdin_first = serde_json::to_string(&json!({
            "session_id": "idem-1",
            "messages": messages,
        }))
        .unwrap();
        let first_out = run_pre_compact(opts.clone(), &discovery, Some(&stdin_first)).unwrap();
        let first_val: Value = serde_json::from_str(&first_out).unwrap();
        let injected_text = first_val["injectSteps"][0]["systemMessage"]["systemMessage"]
            .as_str()
            .expect("injected systemMessage string");
        assert!(injected_text.contains("Pre-compaction salience highlights"));

        // Feed the injected output back as both a `system` message AND a `user` message
        // wrapping `<SYSTEM_MESSAGE>` AND a standalone `user` message containing the salience block.
        let reinjected_only = vec![
            json!({"role": "system", "content": injected_text}),
            json!({"role": "user", "content": format!("<SYSTEM_MESSAGE>\n{injected_text}\n</SYSTEM_MESSAGE>")}),
            json!({"role": "user", "content": injected_text}),
        ];
        let stdin_second = serde_json::to_string(&json!({
            "session_id": "idem-2",
            "messages": reinjected_only,
        }))
        .unwrap();
        let second_out = run_pre_compact(opts, &discovery, Some(&stdin_second)).unwrap();
        assert_eq!(second_out, "{}");
    }

    #[test]
    fn stripped_system_message_does_not_trigger_has_error() {
        let msg = json!({
            "role": "user",
            "content": "Discuss release notes.\n<SYSTEM_MESSAGE>error: failed panic traceback exit code 1</SYSTEM_MESSAGE>"
        });
        let turn = extract_turn_fields(0, &msg).expect("turn kept");
        assert!(!turn.has_error);
        assert_eq!(turn.preview, "Discuss release notes.");
    }

    #[test]
    fn system_role_and_tool_status_noise_are_filtered_out() {
        assert!(
            extract_turn_fields(0, &json!({"role": "system", "content": "error: sys"})).is_none()
        );
        assert!(
            extract_turn_fields(
                1,
                &json!({"role": "assistant", "content": "[tool_use:run_command]"})
            )
            .is_none()
        );
        assert!(
            extract_turn_fields(
                2,
                &json!({"role": "assistant", "content": "[functionCall:read_file]"})
            )
            .is_none()
        );
        assert!(
            extract_turn_fields(
                3,
                &json!({"role": "tool", "content": "Command exited with code 0"})
            )
            .is_none()
        );
        assert!(extract_turn_fields(4, &json!({"role": "tool", "content": "Command output:\nstatus=completed\nExit code: 0"})).is_none());
        assert!(
            extract_turn_fields(
                5,
                &json!({"role": "assistant", "content": "status=completed"})
            )
            .is_none()
        );
        assert!(extract_turn_fields(6, &json!({"role": "user", "content": "<SYSTEM_MESSAGE>only injected</SYSTEM_MESSAGE>"})).is_none());

        // Substantive content alongside a tool marker is preserved.
        let substantive = json!({
            "role": "assistant",
            "content": [
                {"type": "tool_use", "name": "edit_file"},
                {"type": "text", "text": "Updated config default to 400000 tokens."}
            ]
        });
        let kept = extract_turn_fields(7, &substantive).expect("substantive turn kept");
        assert!(kept.preview.contains("Updated config default"));
    }

    #[test]
    fn deduplicates_repeated_and_whitespace_equivalent_turns() {
        let messages = vec![
            json!({"role": "user", "content": "Error: build failed in module alpha"}),
            json!({"role": "user", "content": "  error:   build\tfailed\nin  module   alpha  "}),
            json!({"role": "assistant", "content": "Fixed module beta error: panic resolved"}),
        ];
        let opts = PreCompactOptions {
            format: PreCompactOutputFormat::Json,
            threshold: 0.40,
            top: 10,
            ..Default::default()
        };
        let stdin = serde_json::to_string(&json!({
            "session_id": "dedup-1",
            "messages": messages,
        }))
        .unwrap();
        let out = run_pre_compact(opts, &HookDiscoveryConfig::default(), Some(&stdin)).unwrap();
        let parsed: PreCompactJsonOutput = serde_json::from_str(&out).unwrap();
        let alpha_count = parsed
            .kept
            .iter()
            .filter(|t| t.preview.to_ascii_lowercase().contains("module alpha"))
            .count();
        assert_eq!(alpha_count, 1, "expected duplicate turn to be emitted once");
    }

    #[test]
    fn bounded_tail_reader_slices_latest_turns_from_multimegabyte_jsonl() {
        use std::io::Write;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("large-transcript.jsonl");
        let mut file = File::create(&path).unwrap();

        // Write > 12 MiB of older JSONL turns that must fall outside the 8 MiB tail window.
        let padding = "x".repeat(400);
        let mut written: u64 = 0;
        let mut seq: usize = 0;
        while written < 12 * 1024 * 1024 {
            let line = format!(
                "{{\"type\":\"user\",\"message\":{{\"role\":\"user\",\"content\":\"OLD_TURN_{seq:06} {padding}\"}}}}\n"
            );
            file.write_all(line.as_bytes()).unwrap();
            written += line.len() as u64;
            seq += 1;
        }

        // Append 80 recent turns (exceeding MAX_RECENT_TURNS = 60) plus a keyed live-state block.
        let state_line = serde_json::to_string(&json!({
            "role": "assistant",
            "metadata": { "state_key": "deploy:prod" },
            "content": "prod release v42 healthy"
        }))
        .unwrap();
        writeln!(file, "{state_line}").unwrap();

        for i in 0..80 {
            let line = serde_json::to_string(&json!({
                "type": "user",
                "message": {
                    "role": "user",
                    "content": format!("RECENT_TURN_{i:03} error: failed check {i}")
                }
            }))
            .unwrap();
            writeln!(file, "{line}").unwrap();
        }
        file.flush().unwrap();

        let file_len = fs::metadata(&path).unwrap().len();
        assert!(
            file_len > MAX_TRANSCRIPT_TAIL_BYTES,
            "synthetic transcript ({file_len} bytes) must exceed MAX_TRANSCRIPT_TAIL_BYTES"
        );

        let messages = read_transcript_messages_bounded(&path).unwrap();
        assert!(!messages.is_empty());
        assert!(messages.len() <= MAX_RETAINED_TAIL_RECORDS);
        // None of the earliest turns from the head of the 12+ MiB file should appear.
        assert!(
            !messages
                .iter()
                .any(|m| m.to_string().contains("OLD_TURN_000000")),
            "bounded tail reader must not load head of multi-MB transcript"
        );

        let recent = extract_recent_turns_owned(messages, MAX_RECENT_TURNS, false);
        assert_eq!(recent.len(), MAX_RECENT_TURNS);
        assert!(recent.first().unwrap().preview.contains("RECENT_TURN_020"));
        assert!(recent.last().unwrap().preview.contains("RECENT_TURN_079"));

        // End-to-end run_pre_compact succeeds on the multi-MB JSONL and persists live state.
        let state_dir = dir.path().join("state");
        let opts = PreCompactOptions {
            format: PreCompactOutputFormat::Json,
            transcript: Some(path),
            session_id: Some("large-jsonl-e2e".to_owned()),
            state_dir: Some(state_dir.clone()),
            top: 10,
            threshold: 0.40,
            ..Default::default()
        };
        let out = run_pre_compact(opts, &HookDiscoveryConfig::default(), None).unwrap();
        let parsed: PreCompactJsonOutput = serde_json::from_str(&out).unwrap();
        assert_eq!(parsed.meta.total_turns, MAX_RECENT_TURNS);
        assert_eq!(parsed.meta.transcript_bytes, Some(file_len));
        assert!(!parsed.kept.is_empty());
        assert!(
            parsed
                .kept
                .iter()
                .all(|t| t.preview.contains("RECENT_TURN_")),
            "kept turns must come from the recent tail window"
        );

        let store = StateStore::new(state_dir);
        let session = store.load_session("large-jsonl-e2e").unwrap();
        assert_eq!(
            session.live_state["deploy:prod"].content,
            "prod release v42 healthy"
        );
    }

    #[test]
    fn bounded_tail_reader_handles_mid_utf8_seek_boundary_cleanly() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("utf8-boundary.jsonl");

        let tail_lines = [
            serde_json::to_string(&json!({
                "role": "user",
                "content": "TAIL_AFTER_UTF8_1 error: failed check alpha"
            }))
            .unwrap(),
            serde_json::to_string(&json!({
                "role": "assistant",
                "content": "TAIL_AFTER_UTF8_2 fixed check alpha"
            }))
            .unwrap(),
        ];
        let tail_suffix = format!("{}\n{}\n", tail_lines[0], tail_lines[1]);

        // Straddling line containing 4-byte UTF-8 emojis (🚀 = 0xF0 0x9F 0x9A 0x80).
        let emoji_line = format!(
            "{{\"role\":\"user\",\"content\":\"{}\"}}\n",
            "🚀".repeat(512)
        );
        let emoji_bytes = emoji_line.as_bytes();
        // Pick a byte index inside `emoji_line` that is a UTF-8 continuation byte (0x80..=0xBF).
        let mid_idx = (100..emoji_bytes.len())
            .find(|&i| (emoji_bytes[i] & 0xC0) == 0x80)
            .expect("continuation byte in emoji line");
        let remaining_emoji_bytes = emoji_bytes.len() - mid_idx;

        // Build `after_emoji` with exact length `MAX_TRANSCRIPT_TAIL_BYTES - remaining_emoji_bytes`
        // so that `file_len - MAX_TRANSCRIPT_TAIL_BYTES` lands on `emoji_bytes[mid_idx]`.
        let target_after_len = MAX_TRANSCRIPT_TAIL_BYTES as usize - remaining_emoji_bytes;
        let filler_tail = format!(
            "{{\"role\":\"assistant\",\"content\":\"{}\"}}\n",
            "z".repeat(400)
        );
        let mut after_emoji = Vec::with_capacity(target_after_len);
        while after_emoji.len() + filler_tail.len() + tail_suffix.len() + 64 <= target_after_len {
            after_emoji.extend_from_slice(filler_tail.as_bytes());
        }
        let exact_pad_line_len = target_after_len - after_emoji.len() - tail_suffix.len();
        let pad_prefix = "{\"role\":\"assistant\",\"content\":\"";
        let pad_suffix = "\"}\n";
        assert!(exact_pad_line_len >= pad_prefix.len() + pad_suffix.len());
        let pad_chars = exact_pad_line_len - pad_prefix.len() - pad_suffix.len();
        after_emoji.extend_from_slice(pad_prefix.as_bytes());
        after_emoji.extend(std::iter::repeat_n(b'p', pad_chars));
        after_emoji.extend_from_slice(pad_suffix.as_bytes());
        after_emoji.extend_from_slice(tail_suffix.as_bytes());
        assert_eq!(after_emoji.len(), target_after_len);

        let prefix = format!(
            "{{\"role\":\"user\",\"content\":\"PREFIX_BEFORE_TAIL {}\"}}\n",
            "a".repeat(2048)
        );
        let mut file_bytes =
            Vec::with_capacity(prefix.len() + emoji_bytes.len() + after_emoji.len());
        file_bytes.extend_from_slice(prefix.as_bytes());
        file_bytes.extend_from_slice(emoji_bytes);
        file_bytes.extend_from_slice(&after_emoji);

        let actual_seek = file_bytes.len() - MAX_TRANSCRIPT_TAIL_BYTES as usize;
        assert_eq!(actual_seek, prefix.len() + mid_idx);
        assert_eq!(
            file_bytes[actual_seek] & 0xC0,
            0x80,
            "verified seek byte is a mid-character UTF-8 continuation byte"
        );
        fs::write(&path, &file_bytes).unwrap();

        let messages = read_transcript_messages_bounded(&path).unwrap();
        assert!(!messages.is_empty());
        // The straddling emoji line must be dropped cleanly, and the subsequent valid turns kept.
        assert!(
            !messages
                .iter()
                .any(|m| m["content"].as_str().is_some_and(|s| s.contains("🚀"))),
            "partial straddling line must be discarded before UTF-8 decoding"
        );
        assert!(messages.iter().any(|m| {
            m["content"]
                .as_str()
                .is_some_and(|s| s.contains("TAIL_AFTER_UTF8_1"))
        }));
        assert!(messages.iter().any(|m| {
            m["content"]
                .as_str()
                .is_some_and(|s| s.contains("TAIL_AFTER_UTF8_2"))
        }));
    }

    #[test]
    fn bounded_tail_reader_skips_oversized_malformed_and_giant_single_line_blobs() {
        use std::io::Write;

        let dir = tempfile::tempdir().unwrap();

        // 1. Oversized (2 MiB base64-like) line and malformed JSON line inside a > 8 MiB file.
        let path = dir.path().join("oversized-and-malformed.jsonl");
        let mut file = File::create(&path).unwrap();
        let filler = format!(
            "{{\"role\":\"user\",\"content\":\"{}\"}}\n",
            "m".repeat(1024)
        );
        let mut written = 0u64;
        while written < 9 * 1024 * 1024 {
            file.write_all(filler.as_bytes()).unwrap();
            written += filler.len() as u64;
        }
        // Oversized single line (> MAX_TRANSCRIPT_LINE_BYTES = 4 MiB).
        let huge_line = format!(
            "{{\"role\":\"tool\",\"content\":\"{}\"}}\n",
            "B".repeat(MAX_TRANSCRIPT_LINE_BYTES + 1024 * 1024)
        );
        file.write_all(huge_line.as_bytes()).unwrap();
        // Malformed JSON line and invalid UTF-8 line.
        file.write_all(b"{not valid json at all\n").unwrap();
        file.write_all(b"\xff\xfe\xfd invalid utf8 bytes\n")
            .unwrap();
        // Valid final turns after the bad lines.
        writeln!(
            file,
            "{{\"role\":\"user\",\"content\":\"AFTER_BAD_LINES error: panic in worker\"}}"
        )
        .unwrap();
        writeln!(
            file,
            "{{\"role\":\"assistant\",\"content\":\"AFTER_BAD_LINES_FIX resolved worker panic\"}}"
        )
        .unwrap();
        file.flush().unwrap();

        let messages = read_transcript_messages_bounded(&path).unwrap();
        assert!(messages.iter().any(|m| {
            m["content"]
                .as_str()
                .is_some_and(|s| s.contains("AFTER_BAD_LINES error"))
        }));
        assert!(messages.iter().any(|m| {
            m["content"]
                .as_str()
                .is_some_and(|s| s.contains("AFTER_BAD_LINES_FIX"))
        }));
        assert!(
            !messages
                .iter()
                .any(|m| m["content"].as_str().is_some_and(|s| s.len() > 1024 * 1024)),
            "oversized line must be skipped"
        );

        // 2. Giant single-line JSON blob (> 8 MiB, no newlines) fails open cleanly without OOM.
        let blob_path = dir.path().join("giant-single-line.json");
        let mut blob_file = File::create(&blob_path).unwrap();
        blob_file
            .write_all(b"{\"messages\":[{\"role\":\"user\",\"content\":\"")
            .unwrap();
        let chunk = "q".repeat(64 * 1024);
        for _ in 0..140 {
            blob_file.write_all(chunk.as_bytes()).unwrap();
        }
        blob_file.write_all(b"\"}]}").unwrap();
        blob_file.flush().unwrap();

        let blob_messages = read_transcript_messages_bounded(&blob_path).unwrap();
        assert!(
            blob_messages.is_empty(),
            "giant single-line JSON blob > 8 MiB should fail open cleanly"
        );

        let opts = PreCompactOptions {
            format: PreCompactOutputFormat::Json,
            transcript: Some(blob_path),
            session_id: Some("giant-blob".to_owned()),
            ..Default::default()
        };
        let out = run_pre_compact(opts, &HookDiscoveryConfig::default(), None).unwrap();
        let parsed: PreCompactJsonOutput = serde_json::from_str(&out).unwrap();
        assert_eq!(parsed.meta.total_turns, 0);
        assert!(parsed.kept.is_empty());
    }

    #[test]
    fn bounded_tail_reader_preserves_small_jsonl_array_and_object_formats() {
        let dir = tempfile::tempdir().unwrap();

        // Small JSONL.
        let jsonl_path = dir.path().join("small.jsonl");
        fs::write(
            &jsonl_path,
            "{\"role\":\"user\",\"content\":\"jsonl turn 1\"}\n{\"role\":\"assistant\",\"content\":\"jsonl turn 2\"}\n",
        )
        .unwrap();
        let jsonl_msgs = read_transcript_messages_bounded(&jsonl_path).unwrap();
        assert_eq!(jsonl_msgs.len(), 2);
        assert_eq!(jsonl_msgs[0]["content"], "jsonl turn 1");
        assert_eq!(jsonl_msgs[1]["content"], "jsonl turn 2");

        // Small JSON array.
        let arr_path = dir.path().join("small-array.json");
        fs::write(
            &arr_path,
            serde_json::to_string_pretty(&json!([
                {"role": "user", "content": "array turn 1"},
                {"role": "assistant", "content": "array turn 2"}
            ]))
            .unwrap(),
        )
        .unwrap();
        let arr_msgs = read_transcript_messages_bounded(&arr_path).unwrap();
        assert_eq!(arr_msgs.len(), 2);
        assert_eq!(arr_msgs[0]["content"], "array turn 1");
        assert_eq!(arr_msgs[1]["content"], "array turn 2");

        // Small JSON object with `messages`.
        let obj_messages_path = dir.path().join("small-messages.json");
        fs::write(
            &obj_messages_path,
            serde_json::to_string_pretty(&json!({
                "messages": [
                    {"role": "user", "content": "obj messages 1"}
                ]
            }))
            .unwrap(),
        )
        .unwrap();
        let obj_msgs = read_transcript_messages_bounded(&obj_messages_path).unwrap();
        assert_eq!(obj_msgs.len(), 1);
        assert_eq!(obj_msgs[0]["content"], "obj messages 1");

        // Small JSON object with `contents` (Gemini format).
        let obj_contents_path = dir.path().join("small-contents.json");
        fs::write(
            &obj_contents_path,
            serde_json::to_string_pretty(&json!({
                "contents": [
                    {"role": "user", "parts": [{"text": "gemini contents 1"}]}
                ]
            }))
            .unwrap(),
        )
        .unwrap();
        let contents_msgs = read_transcript_messages_bounded(&obj_contents_path).unwrap();
        assert_eq!(contents_msgs.len(), 1);
        assert_eq!(contents_msgs[0]["parts"][0]["text"], "gemini contents 1");
    }

    #[test]
    fn bounded_tail_reader_enforces_ast_byte_budget_on_adversarial_json() {
        // Dense array of small primitives: 2 bytes of JSON (`1,`) expands to ~32 bytes per Value.
        // Verify the AST budget caps retained records even when line count < MAX_RETAINED_TAIL_RECORDS.
        let dense_line = format!("[{}]\n", vec!["1"; 2_000].join(","));
        let mut raw = Vec::new();
        for _ in 0..30 {
            raw.extend_from_slice(dense_line.as_bytes());
        }
        let mut cursor = io::Cursor::new(&raw);
        let ast_cap = 256 * 1024;
        let (records, _) =
            parse_jsonl_reader_bounded(&mut cursor, false, 64 * 1024, 1_024, ast_cap).unwrap();
        assert!(!records.is_empty());
        assert!(
            records.len() < 30,
            "AST budget must evict older dense records (kept {})",
            records.len()
        );
        let total_est: usize = records
            .iter()
            .map(budgeted_json::estimate_value_heap_bytes)
            .sum();
        assert!(
            total_est <= ast_cap,
            "retained AST estimate ({total_est}) must stay within cap ({ast_cap})"
        );
    }

    #[test]
    fn b1_large_turn_computes_full_tokens_and_redacts_before_preview_cut() {
        // Place a realistic secret straddling `MAX_TURN_PREVIEW_BYTES` (320) inside a ~400 KiB
        // user turn so redaction MUST happen before preview truncation, and token count must
        // reflect the full original ~400 KiB body rather than the 256 KiB extraction window.
        let prefix = "A".repeat(MAX_TURN_PREVIEW_BYTES - 12);
        let secret = "ghp_0123456789abcdefghijklmnopqrstuvwxyzABCD";
        let tail_body = "z".repeat(400 * 1024);
        let content = format!("{prefix} token={secret}\n{tail_body}");
        let expected_min_tokens = (content.len() as u64).div_ceil(4);

        let msg = json!({
            "role": "user",
            "content": content,
        });
        let turn = extract_turn_fields(0, &msg).expect("turn extracted");
        assert!(
            turn.tokens >= expected_min_tokens.saturating_sub(1),
            "tokens ({}) must reflect full original byte length (expected ~{expected_min_tokens})",
            turn.tokens
        );
        assert!(
            !turn.redacted_preview.contains("ghp_0123456789"),
            "secret crossing preview boundary must be redacted before preview cut: {}",
            turn.redacted_preview
        );
        assert!(
            !turn.goal_text.contains("ghp_0123456789"),
            "secret must be redacted in goal_text"
        );
    }

    #[test]
    fn n2_unterminated_partial_last_line_does_not_block_live_state_save() {
        let dir = tempfile::tempdir().unwrap();
        let state_dir = dir.path().join("state");
        let store = StateStore::new(&state_dir);

        // Case 1: Valid live-state line followed by an unterminated partial trailing line (no `\n`,
        // simulating a concurrent write in progress) -> live state MUST be persisted.
        let partial_eof_path = dir.path().join("partial-eof.jsonl");
        let state_line = serde_json::to_string(&json!({
            "role": "assistant",
            "metadata": { "state_key": "deploy:status" },
            "content": "LIVE_STATE_OK"
        }))
        .unwrap();
        fs::write(
            &partial_eof_path,
            format!("{state_line}\n{{\"role\":\"user\",\"content\":\"half-written concurrent"),
        )
        .unwrap();

        let opts_ok = PreCompactOptions {
            format: PreCompactOutputFormat::Json,
            transcript: Some(partial_eof_path),
            session_id: Some("n2-partial-eof".to_owned()),
            state_dir: Some(state_dir.clone()),
            ..Default::default()
        };
        run_pre_compact(opts_ok, &HookDiscoveryConfig::default(), None).unwrap();
        let session_ok = store.load_session("n2-partial-eof").unwrap();
        assert_eq!(
            session_ok.live_state["deploy:status"].content, "LIVE_STATE_OK",
            "trailing unterminated partial line must not block live-state persistence"
        );

        // Case 2: An earlier COMPLETE malformed line (terminated by `\n`) followed by a trailing
        // partial line MUST still block earlier live-state persistence.
        store
            .upsert_live_state(
                "n2-earlier-bad",
                &[crate::state_blocks::LiveStateEntry {
                    state_key: "deploy:status".to_owned(),
                    source: crate::state_blocks::StateKeySource::ExplicitMetadata,
                    role: "assistant".to_owned(),
                    content: "EXISTING_GOOD".to_owned(),
                    updated_at: "2027-01-01T00:00:00Z".to_owned(),
                }],
            )
            .unwrap();

        let earlier_bad_path = dir.path().join("earlier-bad.jsonl");
        let old_state_line = serde_json::to_string(&json!({
            "role": "assistant",
            "metadata": { "state_key": "deploy:status" },
            "content": "STALE_BEFORE_BAD_LINE"
        }))
        .unwrap();
        fs::write(
            &earlier_bad_path,
            format!(
                "{old_state_line}\n{{malformed complete line\n{{\"role\":\"user\",\"content\":\"half-written"
            ),
        )
        .unwrap();

        let opts_blocked = PreCompactOptions {
            format: PreCompactOutputFormat::Json,
            transcript: Some(earlier_bad_path),
            session_id: Some("n2-earlier-bad".to_owned()),
            state_dir: Some(state_dir),
            ..Default::default()
        };
        run_pre_compact(opts_blocked, &HookDiscoveryConfig::default(), None).unwrap();
        let session_blocked = store.load_session("n2-earlier-bad").unwrap();
        assert_eq!(
            session_blocked.live_state["deploy:status"].content, "EXISTING_GOOD",
            "earlier complete malformed line must still block stale live-state overwrite"
        );
    }

    #[test]
    fn n3_stdin_over_8mib_preserves_already_parsed_metadata() {
        let dir = tempfile::tempdir().unwrap();
        let transcript_path = dir.path().join("from-over-8mib-stdin.jsonl");
        fs::write(
            &transcript_path,
            "{\"role\":\"user\",\"content\":\"error: failed check from transcript_path\"}\n{\"role\":\"assistant\",\"content\":\"fixed check from transcript_path\"}\n",
        )
        .unwrap();

        // Build > 8 MiB hook stdin where `session_id` and `transcript_path` appear before a 9 MiB
        // unused field.
        let mut big_stdin = String::with_capacity(9 * 1024 * 1024 + 512);
        big_stdin.push_str(&format!(
            "{{\"session_id\":\"sid-preserved-over-8mib\",\"transcript_path\":{},\"unused\":\"",
            serde_json::to_string(&transcript_path.display().to_string()).unwrap()
        ));
        let chunk = "u".repeat(64 * 1024);
        for _ in 0..145 {
            big_stdin.push_str(&chunk);
        }
        big_stdin.push_str("\"}");
        assert!(big_stdin.len() as u64 > MAX_PRE_COMPACT_STDIN_BYTES);

        let opts = PreCompactOptions {
            format: PreCompactOutputFormat::Json,
            threshold: 0.30,
            ..Default::default()
        };
        let out = run_pre_compact(opts, &HookDiscoveryConfig::default(), Some(&big_stdin)).unwrap();
        let parsed: PreCompactJsonOutput = serde_json::from_str(&out).unwrap();
        assert_eq!(parsed.meta.session_id, "sid-preserved-over-8mib");
        assert_eq!(parsed.meta.total_turns, 2);
        assert!(
            parsed
                .kept
                .iter()
                .any(|t| t.preview.contains("from transcript_path")),
            "transcript_path parsed before 8 MiB cap must still be opened"
        );
    }

    #[test]
    fn n4_single_message_object_with_empty_events_array_produces_one_turn() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("single-with-empty-events.json");
        fs::write(
            &path,
            r#"{"role":"user","content":"error: failed deployment on node alpha","events":[]}"#,
        )
        .unwrap();

        let opts = PreCompactOptions {
            format: PreCompactOutputFormat::Json,
            transcript: Some(path),
            session_id: Some("n4-single-empty-events".to_owned()),
            threshold: 0.30,
            ..Default::default()
        };
        let out = run_pre_compact(opts, &HookDiscoveryConfig::default(), None).unwrap();
        let parsed: PreCompactJsonOutput = serde_json::from_str(&out).unwrap();
        assert_eq!(
            parsed.meta.total_turns, 1,
            "single message object with empty `events: []` must still produce 1 turn"
        );
        assert_eq!(parsed.kept.len(), 1);
        assert!(parsed.kept[0].preview.contains("node alpha"));

        // An empty container object with NO standalone message fields still produces 0 turns.
        let empty_container_path = dir.path().join("empty-messages-wrapper.json");
        fs::write(&empty_container_path, r#"{"messages":[]}"#).unwrap();
        let msgs = read_transcript_messages_bounded(&empty_container_path).unwrap();
        assert!(msgs.is_empty());
    }

    #[test]
    fn n1_base64_image_blobs_replaced_so_earlier_user_messages_survive() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("screenshots-and-messages.jsonl");
        let b64_img = "iVBORw0KGgoAAAANSUhEUgAA".repeat(75_000); // ~1.80 MiB base64 blob
        assert!(b64_img.len() > 1_700_000);

        let mut lines = Vec::new();
        for i in 0..5 {
            lines.push(
                serde_json::to_string(&json!({
                    "role": "user",
                    "content": format!("USER_MSG_{i} error: failed assertion in module {i}")
                }))
                .unwrap(),
            );
        }
        // Append three ~1.8 MiB base64 screenshots (~5.4 MiB total: fits within the 8 MiB
        // small/medium transcript window, yet exceeds the 4 MiB AST ring budget if stored
        // verbatim, which would evict all 5 earlier user messages).
        for i in 0..2 {
            lines.push(
                serde_json::to_string(&json!({
                    "role": "user",
                    "content": [
                        {"type": "text", "text": format!("SCREENSHOT_{i} caption")},
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": b64_img
                            }
                        }
                    ]
                }))
                .unwrap(),
            );
        }
        lines.push(
            serde_json::to_string(&json!({
                "role": "user",
                "content": [
                    {"type": "text", "text": "SCREENSHOT_2 data uri caption"},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": format!("data:image/png;base64,{b64_img}")
                        }
                    }
                ]
            }))
            .unwrap(),
        );
        let raw = format!("{}\n", lines.join("\n"));
        assert!(
            (raw.len() as u64) <= MAX_TRANSCRIPT_TAIL_BYTES,
            "medium transcript ({}) must stay <= 8 MiB tail window",
            raw.len()
        );
        fs::write(&path, raw).unwrap();

        let msgs = read_transcript_messages_bounded(&path).unwrap();
        assert_eq!(
            msgs.len(),
            8,
            "base64 media blobs must be replaced with placeholders so all 8 messages survive in the ring"
        );
        assert!(
            msgs[0]["content"]
                .as_str()
                .is_some_and(|s| s.contains("USER_MSG_0")),
            "earliest user message must not be pushed out by base64 screenshots"
        );
        let placeholder = msgs[5]["content"][1]["source"]["data"].as_str().unwrap();
        assert!(placeholder.starts_with("[omitted-media-blob:"));
        let uri_placeholder = msgs[7]["content"][1]["image_url"]["url"].as_str().unwrap();
        assert!(uri_placeholder.starts_with("[omitted-media-blob:"));
    }

    #[test]
    fn r3_large_system_message_before_user_text_preserves_user_turn() {
        let sys_body = "S".repeat(200 * 1024);
        let user_body = format!(
            "Please fix the auth regression in login.rs\n{}",
            "u".repeat(100 * 1024)
        );
        let content = format!("<SYSTEM_MESSAGE>\n{sys_body}\n</SYSTEM_MESSAGE>\n{user_body}");
        let msg = json!({
            "role": "user",
            "content": content,
        });

        let turn = extract_turn_fields(0, &msg)
            .expect("200 KiB <SYSTEM_MESSAGE> + 100 KiB user text must preserve the user turn");
        assert!(
            turn.preview
                .contains("Please fix the auth regression in login.rs"),
            "preview must retain user text after 200 KiB system message: {}",
            turn.preview
        );
        assert!(
            !turn.preview.contains("SSSSSS"),
            "stripped system message boilerplate must not leak into preview"
        );
        let expected_tokens = (user_body.len() as u64).div_ceil(4);
        assert_eq!(
            turn.tokens, expected_tokens,
            "token count must reflect the 100 KiB user text rather than the stripped 200 KiB system message"
        );

        // Verify end-to-end through `run_pre_compact` as well.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("large-sys-msg.jsonl");
        fs::write(&path, format!("{}\n", serde_json::to_string(&msg).unwrap())).unwrap();
        let opts = PreCompactOptions {
            format: PreCompactOutputFormat::Json,
            transcript: Some(path),
            session_id: Some("r3-large-sys".to_owned()),
            threshold: 0.30,
            ..Default::default()
        };
        let out = run_pre_compact(opts, &HookDiscoveryConfig::default(), None).unwrap();
        let parsed: PreCompactJsonOutput = serde_json::from_str(&out).unwrap();
        assert_eq!(parsed.meta.total_turns, 1);
        assert!(
            parsed.kept[0]
                .preview
                .contains("Please fix the auth regression in login.rs")
        );
    }

    #[test]
    fn r3_secret_spanning_head_or_tail_cut_boundary_does_not_leak_partial_token() {
        let head_secret = "ghp_HeadCutSecret0123456789abcdefghijkl";
        let tail_secret = "sk-proj-TailCutSecret9876543210zyxwvutsrqpon";

        // Position `head_secret` right across the 192 KiB head cut boundary and `tail_secret`
        // right across the 64 KiB tail cut boundary (single line, no newlines, whitespace-separated).
        let before_head_cut = "a".repeat(MAX_EXTRACTED_TURN_HEAD_BYTES - 12);
        let middle_pad = "m".repeat(120 * 1024);
        let after_tail_cut = "b".repeat(MAX_EXTRACTED_TURN_TAIL_BYTES - 12);
        let single_line =
            format!("{before_head_cut} {head_secret} {middle_pad} {tail_secret} {after_tail_cut}");

        let (bounded, truncated) =
            join_slices_bounded_head_tail(&[single_line.as_str()], MAX_EXTRACTED_TURN_TEXT_BYTES);
        assert!(truncated);
        assert!(bounded.contains("[truncated]"));
        let redacted = redact_secrets(&bounded);
        assert!(
            !redacted.contains("ghp_HeadCut") && !redacted.contains("HeadCutSecret"),
            "partial head-boundary secret prefix must not leak past cut"
        );
        assert!(
            !redacted.contains("TailCutSecret") && !redacted.contains("zyxwvutsrqpon"),
            "partial tail-boundary secret suffix must not leak past cut"
        );

        // Also test a `password = <secret>` pair split across the tail cut on a multiline payload.
        let multiline_before = format!("{}\n", "x".repeat(MAX_EXTRACTED_TURN_HEAD_BYTES + 40_000));
        let multiline_tail = format!(
            "password = SuperSecretTailValue99887766\n{}\n",
            "y".repeat(MAX_EXTRACTED_TURN_TAIL_BYTES - 18)
        );
        let multiline = format!("{multiline_before}{multiline_tail}");
        let (bounded_ml, truncated_ml) =
            join_slices_bounded_head_tail(&[multiline.as_str()], MAX_EXTRACTED_TURN_TEXT_BYTES);
        assert!(truncated_ml);
        let redacted_ml = redact_secrets(&bounded_ml);
        assert!(
            !redacted_ml.contains("SuperSecretTailValue") && !redacted_ml.contains("99887766"),
            "multiline password value spanning tail cut must not leak"
        );

        // Also verify `extract_turn_fields` when 191.9 KiB of spaces precede a secret spanning the
        // 192 KiB boundary so `collapse_whitespace_preview` / `goal_text` reaches the seam.
        let spaced = format!(
            "lead {} {head_secret} {}",
            " ".repeat(MAX_EXTRACTED_TURN_HEAD_BYTES - 16),
            "z".repeat(120 * 1024)
        );
        let turn = extract_turn_fields(0, &json!({"role": "user", "content": spaced}))
            .expect("turn extracted");
        assert!(
            !turn.redacted_preview.contains("ghp_HeadCut")
                && !turn.redacted_preview.contains("HeadCutSecret"),
            "redacted_preview must not leak partial secret at head seam: {}",
            turn.redacted_preview
        );
        assert!(
            !turn.goal_text.contains("ghp_HeadCut") && !turn.goal_text.contains("HeadCutSecret"),
            "goal_text must not leak partial secret at head seam: {}",
            turn.goal_text
        );
    }

    #[test]
    fn r3_n1_base64_data_uri_with_trailing_user_text_preserves_user_text() {
        let b64_20kb = "iVBORw0KGgoAAAANSUhEUgAA".repeat(900); // ~21.6 KiB
        assert!(b64_20kb.len() > 20 * 1024);

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("n1-trailing-text.jsonl");
        let lines = [
            // Case 1: 20 KB data URI followed by error + user prompt.
            serde_json::to_string(&json!({
                "role": "user",
                "content": format!("data:image/png;base64,{b64_20kb} error: please fix the login bug")
            }))
            .unwrap(),
            // Case 2: 20 KB data URI followed by plain ASCII-letter prose (no punctuation).
            serde_json::to_string(&json!({
                "role": "user",
                "content": format!("data:image/png;base64,{b64_20kb} please fix the login bug")
            }))
            .unwrap(),
            // Case 3: Short data URI prefix followed by 20 KB of user prose (must NOT replace).
            serde_json::to_string(&json!({
                "role": "user",
                "content": format!("data:image/png;base64,short {}", "user prose ".repeat(2_000))
            }))
            .unwrap(),
        ];
        fs::write(&path, format!("{}\n", lines.join("\n"))).unwrap();

        let msgs = read_transcript_messages_bounded(&path).unwrap();
        assert_eq!(msgs.len(), 3);

        let c0 = msgs[0]["content"].as_str().unwrap();
        assert!(
            c0.starts_with("[omitted-media-blob:")
                && c0.ends_with(" error: please fix the login bug"),
            "must omit only the base64 URI span and preserve trailing error prompt; got: {c0}"
        );
        let t0 = extract_turn_fields(0, &msgs[0]).expect("turn 0 kept");
        assert!(
            t0.has_error,
            "preserved trailing `error:` must trigger has_error"
        );
        assert!(t0.preview.contains("error: please fix the login bug"));

        let c1 = msgs[1]["content"].as_str().unwrap();
        assert!(
            c1.starts_with("[omitted-media-blob:") && c1.ends_with(" please fix the login bug"),
            "must preserve ASCII-letter prose after base64 URI; got: {c1}"
        );

        let c2 = msgs[2]["content"].as_str().unwrap();
        assert!(
            c2.starts_with("data:image/png;base64,short user prose "),
            "short data URI followed by 20 KB prose must not be replaced"
        );
    }

    #[test]
    fn r3_has_error_detects_signal_in_removed_middle_and_ignores_stripped_system_message() {
        // Place error marker at byte ~230 KiB (past the 192 KiB head cut and well before the 64 KiB
        // tail cut) inside a ~400 KiB user turn with no error words in head or tail.
        let head = "normal log line\n".repeat(13_500); // ~216 KiB
        let tail = "clean completion line\n".repeat(5_000); // ~110 KiB
        let content_with_mid_err =
            format!("{head}FATAL_MIDDLE error: database migration failed\n{tail}");
        assert!(head.len() > MAX_EXTRACTED_TURN_HEAD_BYTES);
        assert!(tail.len() > MAX_EXTRACTED_TURN_TAIL_BYTES);

        let turn =
            extract_turn_fields(0, &json!({"role": "user", "content": content_with_mid_err}))
                .expect("turn extracted");
        assert!(
            turn.has_error,
            "error signal in removed middle of >256 KiB turn must still set has_error"
        );

        // Error signal inside a `<SYSTEM_MESSAGE>` block in the middle must still be ignored.
        let content_with_sys_err = format!(
            "{head}<SYSTEM_MESSAGE>error: failed panic traceback exit code 1</SYSTEM_MESSAGE>\n{tail}"
        );
        let clean_turn =
            extract_turn_fields(1, &json!({"role": "user", "content": content_with_sys_err}))
                .expect("clean turn extracted");
        assert!(
            !clean_turn.has_error,
            "error inside stripped <SYSTEM_MESSAGE> must not set has_error"
        );
    }

    #[test]
    fn r4_b1_tail_cut_redacts_password_json_and_orphan_pem_and_bounds_head_snap() {
        let secret_val = "SuperSecretTailValue_R4B1_987654321";

        // 1. `hi <300 KiB no spaces> ... password = <value>` cut before label, inside label, and
        // after `=` (single-line payload so head snap is also stressed with no spaces for 300 KiB).
        for (case_label, secret_expr, tail_pad_offset) in [
            (
                "password= cut before label",
                format!("password = {secret_val}"),
                0usize,
            ),
            (
                "password= cut inside label",
                format!("password = {secret_val}"),
                4usize,
            ),
            (
                "password= cut after =",
                format!("password = {secret_val}"),
                11usize,
            ),
            (
                "password= cut mid-value",
                format!("password = {secret_val}"),
                16usize,
            ),
            (
                "json spaced password cut inside label",
                format!(r#""password": "{secret_val}""#),
                5usize,
            ),
            (
                "json spaced password cut after colon",
                format!(r#""password": "{secret_val}""#),
                12usize,
            ),
            (
                "json minified password cut inside label",
                format!(r#""password":"{secret_val}""#),
                5usize,
            ),
            (
                "json minified password cut after colon",
                format!(r#""password":"{secret_val}""#),
                12usize,
            ),
            (
                "json minified password cut mid-value",
                format!(r#""password":"{secret_val}""#),
                18usize,
            ),
        ] {
            let no_space_blob = "X".repeat(300 * 1024);
            // Position `secret_expr` so that `tail_pad_offset` bytes of `secret_expr` fall BEFORE
            // the 64 KiB tail cut boundary and the remainder lands right at the tail cut.
            let tail_after_len = MAX_EXTRACTED_TURN_TAIL_BYTES
                .saturating_sub(secret_expr.len().saturating_sub(tail_pad_offset));
            let after = "Y".repeat(tail_after_len);
            let content = format!("hi {no_space_blob} {secret_expr} {after}");

            // Check the streaming extractor's bounded/redacted text directly AND `extract_turn_fields`.
            let streamed = extract_clean_bounded_turn_text(&[content.as_str()]);
            let (_raw_text, _red_head, redacted_text) = streamed.into_bounded_and_redacted();
            assert!(
                !redacted_text.contains(secret_val),
                "{case_label}: leaked secret value in bounded redacted text"
            );

            let turn = extract_turn_fields(0, &json!({"role": "user", "content": content}))
                .expect("turn extracted");
            assert!(
                !turn.goal_text.contains(secret_val),
                "{case_label}: leaked secret in goal_text: {}",
                turn.goal_text
            );
            assert!(
                !turn.redacted_preview.contains(secret_val),
                "{case_label}: leaked secret in redacted_preview: {}",
                turn.redacted_preview
            );
            // Head snap must stay bounded (never shrink `hi <300 KiB>` back to `hi` and pull the
            // tail into `goal_text` or `redacted_preview`).
            assert!(
                !turn.goal_text.contains("[truncated]"),
                "{case_label}: bounded head snap must prevent tail from bleeding into goal_text: {}",
                turn.goal_text
            );
            assert!(
                !turn.redacted_preview.contains("[truncated]"),
                "{case_label}: bounded head snap must prevent tail from bleeding into redacted_preview: {}",
                turn.redacted_preview
            );
            assert!(turn.goal_text.starts_with("hi XXXXXX"));
            assert!(turn.redacted_preview.starts_with("hi XXXXXX"));
        }

        // 2. PEM private key cut mid-body so `-----BEGIN PRIVATE KEY-----` falls well before the
        // tail cut (even before the 8 KiB overlap window) and only body lines + `-----END PRIVATE KEY-----`
        // land in the retained tail.
        let pem_body_secret_line = "MIIEvgIBADANBgkqhkiG9w0BAQEFAASCBKgwggSk_R4B1_PEM_SECRET_LINE";
        let pem_early_body = format!("{}\n", "A".repeat(64)).repeat(200); // ~13 KiB (> 8 KiB overlap)
        let pem_tail_body = format!("{pem_body_secret_line}\n").repeat(8);
        let pem_after = format!("{}\n", "clean trailing log line".repeat(4))
            .repeat(MAX_EXTRACTED_TURN_TAIL_BYTES / 100);
        let pem_prefix = format!("hi {}\n", "P".repeat(260 * 1024));
        let pem_content = format!(
            "{pem_prefix}-----BEGIN RSA PRIVATE KEY-----\n{pem_early_body}{pem_tail_body}-----END RSA PRIVATE KEY-----\n{pem_after}"
        );
        // Also test when the PEM END sits right inside the tail window with a shorter trailing pad.
        let pem_content_in_tail = format!(
            "{pem_prefix}-----BEGIN RSA PRIVATE KEY-----\n{pem_early_body}{pem_tail_body}-----END RSA PRIVATE KEY-----\n{}",
            "Z".repeat(MAX_EXTRACTED_TURN_TAIL_BYTES / 2)
        );

        for (label, payload) in [
            ("pem far before tail", pem_content),
            ("pem end inside tail", pem_content_in_tail),
        ] {
            let streamed = extract_clean_bounded_turn_text(&[payload.as_str()]);
            let (_raw, _red_head, redacted_text) = streamed.into_bounded_and_redacted();
            assert!(
                !redacted_text.contains(pem_body_secret_line),
                "{label}: leaked orphan PEM body line in redacted text"
            );
            assert!(
                !redacted_text.contains("-----END RSA PRIVATE KEY-----"),
                "{label}: orphan PEM footer must be redacted"
            );

            let turn = extract_turn_fields(0, &json!({"role": "user", "content": payload}))
                .expect("PEM turn extracted");
            assert!(
                !turn.goal_text.contains(pem_body_secret_line),
                "{label}: leaked PEM body in goal_text"
            );
            assert!(
                !turn.redacted_preview.contains(pem_body_secret_line),
                "{label}: leaked PEM body in redacted_preview"
            );
        }
    }

    #[test]
    fn n1_nested_1mib_system_message_tags_strip_in_linear_time() {
        // 1 MiB of nested `<SYSTEM_MESSAGE>` tags (over 65,000 nested open tags). Previously O(n^2)
        // taking ~24s; with the linear depth-counter pass this must finish well under 1 second.
        let nested_opens = "<SYSTEM_MESSAGE>".repeat(65_536); // 1,048,576 bytes
        let input = format!("user prefix {nested_opens} hidden tail");

        let start = std::time::Instant::now();
        let cleaned = strip_system_message_blocks(&input);
        let elapsed = start.elapsed();

        assert_eq!(cleaned.trim(), "user prefix");
        assert!(
            elapsed < std::time::Duration::from_secs(1),
            "1 MiB nested <SYSTEM_MESSAGE> stripping took {:?} (expected < 1s)",
            elapsed
        );
    }

    #[test]
    fn n2_cross_part_nested_system_message_tracks_depth_across_parts() {
        let parts = [
            "<SYSTEM_MESSAGE> a <SYSTEM_MESSAGE> b",
            "</SYSTEM_MESSAGE> INTERNAL </SYSTEM_MESSAGE> user",
        ];
        let mut out = String::new();
        for_each_non_system_slice(&parts, |s| out.push_str(s));
        assert!(
            !out.contains("INTERNAL"),
            "cross-part nested <SYSTEM_MESSAGE> must strip INTERNAL; got: {out:?}"
        );
        assert_eq!(out.trim(), "user");

        // Verify end-to-end through `extract_turn_fields` with a multi-part content array.
        let msg = json!({
            "role": "user",
            "content": [
                {"type": "text", "text": "<SYSTEM_MESSAGE> a <SYSTEM_MESSAGE> b"},
                {"type": "text", "text": "</SYSTEM_MESSAGE> INTERNAL </SYSTEM_MESSAGE> keep real user prompt"}
            ]
        });
        let turn = extract_turn_fields(0, &msg).expect("turn with trailing user text must survive");
        assert!(
            !turn.preview.contains("INTERNAL"),
            "INTERNAL must not leak into preview: {}",
            turn.preview
        );
        assert!(
            !turn.redacted_preview.contains("INTERNAL"),
            "INTERNAL must not leak into redacted_preview: {}",
            turn.redacted_preview
        );
        assert!(turn.preview.contains("keep real user prompt"));
    }
}
