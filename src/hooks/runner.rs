use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::io::{self, Read, Write};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::discovery::{DiscoveredHooks, HookDefinition, HookDiscoveryConfig, discover_hooks};
use super::schema::{
    CompactionTrigger, EvictionCategory, HookDecision, HookEvent, PinSummary, PinnedContext,
    PostCompactInput, PostCompactOutput, PreCompactInput, PreCompactOutput, PreEvictInput,
    PreEvictOutput, RehydrateBlock, SkillRef,
};

const POLL_INTERVAL: Duration = Duration::from_millis(5);
const MAX_HOOK_STDOUT_BYTES: u64 = 4 * 1024 * 1024;
const MAX_HOOK_STDERR_BYTES: u64 = 1024 * 1024;

/// Execution status for a single hook invocation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum HookStatus {
    Ok,
    TimedOut,
    IoError { error: String },
    NonZeroExit { code: Option<i32>, stderr: String },
    InvalidJson { error: String },
    SpawnFailed { error: String },
}

/// Diagnostic record for one executed hook.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HookExecutionRecord {
    pub name: String,
    pub event: HookEvent,
    pub status: HookStatus,
    pub duration_ms: u64,
}

/// Aggregated result of running all `PreCompact` hooks.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PreCompactReport {
    pub deferred: bool,
    pub defer_reason: Option<String>,
    pub defer_ignored_on_overflow: bool,
    pub protect_indices: Vec<usize>,
    pub protect_tool_use_ids: Vec<String>,
    pub pinned_context: Vec<PinnedContext>,
    pub extra_instructions: Vec<String>,
    pub pinned_skills: Vec<SkillRef>,
    pub metadata_by_hook: BTreeMap<String, Map<String, Value>>,
    pub executions: Vec<HookExecutionRecord>,
}

/// Aggregated result of running all `PreEvict` hooks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreEvictReport {
    pub veto_indices: Vec<usize>,
    pub pin_summaries: Vec<PinSummary>,
    pub categorise: Vec<EvictionCategory>,
    pub continue_compaction: bool,
    pub executions: Vec<HookExecutionRecord>,
}

impl Default for PreEvictReport {
    fn default() -> Self {
        Self {
            veto_indices: Vec::new(),
            pin_summaries: Vec::new(),
            categorise: Vec::new(),
            continue_compaction: true,
            executions: Vec::new(),
        }
    }
}

/// Aggregated result of running all `PostCompact` hooks.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PostCompactReport {
    pub rehydrate_blocks: Vec<RehydrateBlock>,
    pub reload_skills: Vec<SkillRef>,
    pub executions: Vec<HookExecutionRecord>,
}

/// In-process callback invoked during `PreEvict` without spawning a subprocess.
pub trait PreEvictCallback: Send + Sync {
    fn name(&self) -> &str {
        "in_process_pre_evict"
    }

    fn on_pre_evict(&self, input: &PreEvictInput) -> PreEvictOutput;
}

impl<F> PreEvictCallback for F
where
    F: Fn(&PreEvictInput) -> PreEvictOutput + Send + Sync,
{
    fn on_pre_evict(&self, input: &PreEvictInput) -> PreEvictOutput {
        self(input)
    }
}

/// In-process callback invoked during `PostCompact` without spawning a subprocess.
pub trait PostCompactCallback: Send + Sync {
    fn name(&self) -> &str {
        "in_process_post_compact"
    }

    fn on_post_compact(&self, input: &PostCompactInput) -> PostCompactOutput;
}

impl<F> PostCompactCallback for F
where
    F: Fn(&PostCompactInput) -> PostCompactOutput + Send + Sync,
{
    fn on_post_compact(&self, input: &PostCompactInput) -> PostCompactOutput {
        self(input)
    }
}

/// Executes discovered `PreCompact`, `PreEvict`, and `PostCompact` hooks under the v1 contract,
/// plus optional in-process Rust callbacks for embedded hosts.
#[derive(Clone, Default)]
pub struct HookRunner {
    hooks: DiscoveredHooks,
    in_process_pre_evict: Vec<Arc<dyn PreEvictCallback>>,
    in_process_post_compact: Vec<Arc<dyn PostCompactCallback>>,
}

impl std::fmt::Debug for HookRunner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HookRunner")
            .field("hooks", &self.hooks)
            .field(
                "in_process_pre_evict_count",
                &self.in_process_pre_evict.len(),
            )
            .field(
                "in_process_post_compact_count",
                &self.in_process_post_compact.len(),
            )
            .finish()
    }
}

impl HookRunner {
    pub fn new(hooks: DiscoveredHooks) -> Self {
        Self {
            hooks,
            in_process_pre_evict: Vec::new(),
            in_process_post_compact: Vec::new(),
        }
    }

    pub fn from_config(config: &HookDiscoveryConfig) -> Self {
        Self::new(discover_hooks(config))
    }

    pub fn from_env() -> Self {
        Self::from_config(&HookDiscoveryConfig::from_env())
    }

    pub fn with_in_process_pre_evict(mut self, callback: Arc<dyn PreEvictCallback>) -> Self {
        self.in_process_pre_evict.push(callback);
        self
    }

    pub fn with_in_process_post_compact(mut self, callback: Arc<dyn PostCompactCallback>) -> Self {
        self.in_process_post_compact.push(callback);
        self
    }

    pub fn discovered(&self) -> &DiscoveredHooks {
        &self.hooks
    }

    pub fn has_pre_evict_hooks(&self) -> bool {
        !self.hooks.pre_evict.is_empty() || !self.in_process_pre_evict.is_empty()
    }

    pub fn has_post_compact_hooks(&self) -> bool {
        !self.hooks.post_compact.is_empty() || !self.in_process_post_compact.is_empty()
    }

    /// Runs all `PreCompact` hooks in lexicographical order with fail-open semantics.
    pub fn run_pre_compact(&self, input: &PreCompactInput) -> PreCompactReport {
        let payload = match serde_json::to_vec(input) {
            Ok(bytes) => Arc::new(bytes),
            Err(_) => return PreCompactReport::default(),
        };
        self.run_pre_compact_serialized(input.trigger, payload)
    }

    /// Runs all `PreCompact` hooks while dropping the owned `PreCompactInput` immediately after
    /// JSON serialization so the input AST and serialized stdin payload are not held alive
    /// simultaneously during subprocess execution.
    pub(crate) fn run_pre_compact_owned(&self, input: PreCompactInput) -> PreCompactReport {
        let trigger = input.trigger;
        let payload = match serde_json::to_vec(&input) {
            Ok(bytes) => Arc::new(bytes),
            Err(_) => return PreCompactReport::default(),
        };
        drop(input);
        self.run_pre_compact_serialized(trigger, payload)
    }

    fn run_pre_compact_serialized(
        &self,
        trigger: CompactionTrigger,
        payload: Arc<Vec<u8>>,
    ) -> PreCompactReport {
        let mut report = PreCompactReport::default();
        let mut protected_idx_set = BTreeSet::new();
        let mut seen_tool_ids = HashSet::new();
        let mut seen_pinned_skills = HashSet::new();

        for hook in &self.hooks.pre_compact {
            let (status, stdout_opt, duration_ms) = run_hook_process(hook, &payload);
            let mut final_status = status;

            if matches!(final_status, HookStatus::Ok)
                && let Some(stdout) = stdout_opt
            {
                let trimmed = stdout.trim();
                if !trimmed.is_empty() {
                    match serde_json::from_str::<PreCompactOutput>(trimmed) {
                        Ok(output) => {
                            if output.decision == Some(HookDecision::Defer) {
                                if trigger == CompactionTrigger::Overflow {
                                    report.defer_ignored_on_overflow = true;
                                } else {
                                    report.deferred = true;
                                    if report.defer_reason.is_none() {
                                        report.defer_reason = output.reason.clone();
                                    }
                                }
                            }

                            for idx in output.protect_indices {
                                protected_idx_set.insert(idx);
                            }

                            for tool_id in output.protect_tool_use_ids {
                                if seen_tool_ids.insert(tool_id.clone()) {
                                    report.protect_tool_use_ids.push(tool_id);
                                }
                            }

                            report.pinned_context.extend(output.pinned_context);
                            for instr in output.extra_instructions {
                                let trimmed = instr.trim();
                                if !trimmed.is_empty() {
                                    report.extra_instructions.push(trimmed.to_owned());
                                }
                            }
                            for skill in output.pinned_skills {
                                if seen_pinned_skills.insert(skill.clone()) {
                                    report.pinned_skills.push(skill);
                                }
                            }

                            if let Some(meta) = output.metadata {
                                report.metadata_by_hook.insert(hook.name.clone(), meta);
                            }
                        }
                        Err(err) => {
                            final_status = HookStatus::InvalidJson {
                                error: err.to_string(),
                            };
                        }
                    }
                }
            }

            report.executions.push(HookExecutionRecord {
                name: hook.name.clone(),
                event: HookEvent::PreCompact,
                status: final_status,
                duration_ms,
            });
        }

        report.protect_indices = protected_idx_set.into_iter().collect();
        report
    }

    /// Runs all `PreEvict` hooks in lexicographical order with fail-open semantics.
    pub fn run_pre_evict(&self, input: &PreEvictInput) -> PreEvictReport {
        let mut report = PreEvictReport::default();
        let mut veto_set = BTreeSet::new();
        let mut seen_pins = HashSet::new();

        let payload = match serde_json::to_vec(input) {
            Ok(bytes) => Arc::new(bytes),
            Err(_) => return report,
        };

        for hook in &self.hooks.pre_evict {
            let (status, stdout_opt, duration_ms) = run_hook_process(hook, &payload);
            let mut final_status = status;

            if matches!(final_status, HookStatus::Ok)
                && let Some(stdout) = stdout_opt
            {
                let trimmed = stdout.trim();
                if !trimmed.is_empty() {
                    match serde_json::from_str::<PreEvictOutput>(trimmed) {
                        Ok(output) => {
                            for idx in output.veto_indices {
                                veto_set.insert(idx);
                            }
                            for pin in output.pin_summaries {
                                let cleaned = pin.summary.trim();
                                if cleaned.is_empty() {
                                    continue;
                                }
                                let normalized = PinSummary {
                                    index: pin.index,
                                    summary: cleaned.to_owned(),
                                };
                                if seen_pins.insert(normalized.clone()) {
                                    report.pin_summaries.push(normalized);
                                }
                            }
                            report.categorise.extend(output.categorise);
                            if !output.continue_compaction {
                                report.continue_compaction = false;
                            }
                        }
                        Err(err) => {
                            final_status = HookStatus::InvalidJson {
                                error: err.to_string(),
                            };
                        }
                    }
                }
            }

            report.executions.push(HookExecutionRecord {
                name: hook.name.clone(),
                event: HookEvent::PreEvict,
                status: final_status,
                duration_ms,
            });
        }

        for callback in &self.in_process_pre_evict {
            let start = Instant::now();
            let output = callback.on_pre_evict(input);
            let duration_ms = start.elapsed().as_millis() as u64;
            merge_pre_evict_output(output, &mut report, &mut veto_set, &mut seen_pins);
            report.executions.push(HookExecutionRecord {
                name: callback.name().to_owned(),
                event: HookEvent::PreEvict,
                status: HookStatus::Ok,
                duration_ms,
            });
        }

        report.veto_indices = veto_set.into_iter().collect();
        report
    }

    /// Runs all `PostCompact` hooks in lexicographical order with strict per-hook
    /// metadata isolation.
    ///
    /// Fires for every outcome (`applied`, `fallback`, `deferred`, `error`), while
    /// returning `rehydrate_blocks` and `reload_skills` ONLY when `outcome` is
    /// `applied` or `fallback`.
    pub fn run_post_compact(
        &self,
        base_input: &PostCompactInput,
        metadata_by_hook: &BTreeMap<String, Map<String, Value>>,
    ) -> PostCompactReport {
        let mut report = PostCompactReport::default();
        let mut seen_skills = HashSet::new();
        let allow_rehydration = base_input.outcome.modified_context();

        for hook in &self.hooks.post_compact {
            let mut hook_input = base_input.clone();
            hook_input.metadata = metadata_by_hook
                .get(&hook.name)
                .cloned()
                .unwrap_or_default();

            let payload = match serde_json::to_vec(&hook_input) {
                Ok(bytes) => Arc::new(bytes),
                Err(_) => continue,
            };

            let (status, stdout_opt, duration_ms) = run_hook_process(hook, &payload);
            let mut final_status = status;

            if matches!(final_status, HookStatus::Ok)
                && let Some(stdout) = stdout_opt
            {
                let trimmed = stdout.trim();
                if !trimmed.is_empty() {
                    match serde_json::from_str::<PostCompactOutput>(trimmed) {
                        Ok(output) => {
                            if allow_rehydration {
                                report.rehydrate_blocks.extend(output.rehydrate_blocks);
                                for skill in output.reload_skills {
                                    if seen_skills.insert(skill.clone()) {
                                        report.reload_skills.push(skill);
                                    }
                                }
                            }
                        }
                        Err(err) => {
                            final_status = HookStatus::InvalidJson {
                                error: err.to_string(),
                            };
                        }
                    }
                }
            }

            report.executions.push(HookExecutionRecord {
                name: hook.name.clone(),
                event: HookEvent::PostCompact,
                status: final_status,
                duration_ms,
            });
        }

        for callback in &self.in_process_post_compact {
            let mut hook_input = base_input.clone();
            hook_input.metadata = metadata_by_hook
                .get(callback.name())
                .cloned()
                .unwrap_or_default();
            let start = Instant::now();
            let output = callback.on_post_compact(&hook_input);
            let duration_ms = start.elapsed().as_millis() as u64;
            if allow_rehydration {
                report.rehydrate_blocks.extend(output.rehydrate_blocks);
                for skill in output.reload_skills {
                    if seen_skills.insert(skill.clone()) {
                        report.reload_skills.push(skill);
                    }
                }
            }
            report.executions.push(HookExecutionRecord {
                name: callback.name().to_owned(),
                event: HookEvent::PostCompact,
                status: HookStatus::Ok,
                duration_ms,
            });
        }

        report
    }
}

fn merge_pre_evict_output(
    output: PreEvictOutput,
    report: &mut PreEvictReport,
    veto_set: &mut BTreeSet<usize>,
    seen_pins: &mut HashSet<PinSummary>,
) {
    for idx in output.veto_indices {
        veto_set.insert(idx);
    }
    for pin in output.pin_summaries {
        let cleaned = pin.summary.trim();
        if cleaned.is_empty() {
            continue;
        }
        let normalized = PinSummary {
            index: pin.index,
            summary: cleaned.to_owned(),
        };
        if seen_pins.insert(normalized.clone()) {
            report.pin_summaries.push(normalized);
        }
    }
    report.categorise.extend(output.categorise);
    if !output.continue_compaction {
        report.continue_compaction = false;
    }
}

fn spawn_hook_with_retry(
    hook: &HookDefinition,
    start: Instant,
    timeout: Duration,
) -> std::io::Result<std::process::Child> {
    const BACKOFF_MS: [u64; 5] = [5, 10, 20, 40, 80];
    let mut attempt = 0usize;
    loop {
        match Command::new(&hook.command)
            .args(&hook.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        {
            Ok(child) => return Ok(child),
            Err(err) => {
                let is_busy = err.kind() == std::io::ErrorKind::ExecutableFileBusy
                    || cfg!(unix) && err.raw_os_error() == Some(26);
                let remaining = timeout.saturating_sub(start.elapsed());
                if is_busy && attempt < BACKOFF_MS.len() && !remaining.is_zero() {
                    let delay = Duration::from_millis(BACKOFF_MS[attempt]).min(remaining);
                    thread::sleep(delay);
                    attempt += 1;
                    continue;
                }
                return Err(err);
            }
        }
    }
}

fn run_hook_process(
    hook: &HookDefinition,
    stdin_payload: &Arc<Vec<u8>>,
) -> (HookStatus, Option<String>, u64) {
    let start = Instant::now();
    let timeout = Duration::from_millis(hook.timeout_ms.max(1));

    let mut child = match spawn_hook_with_retry(hook, start, timeout) {
        Ok(child) => child,
        Err(err) => {
            return (
                HookStatus::SpawnFailed {
                    error: err.to_string(),
                },
                None,
                start.elapsed().as_millis() as u64,
            );
        }
    };

    if let Some(mut stdin) = child.stdin.take() {
        let payload = Arc::clone(stdin_payload);
        thread::spawn(move || {
            let _ = stdin.write_all(&payload);
            let _ = stdin.flush();
        });
    }

    let stdout_handle = child.stdout.take().map(|mut stdout| {
        thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = stdout
                .by_ref()
                .take(MAX_HOOK_STDOUT_BYTES)
                .read_to_end(&mut buf);
            // Drain any remaining bytes so the child never hits SIGPIPE/EPIPE while keeping
            // retained memory strictly bounded to MAX_HOOK_STDOUT_BYTES.
            let _ = io::copy(&mut stdout, &mut io::sink());
            String::from_utf8_lossy(&buf).into_owned()
        })
    });

    let stderr_handle = child.stderr.take().map(|mut stderr| {
        thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = stderr
                .by_ref()
                .take(MAX_HOOK_STDERR_BYTES)
                .read_to_end(&mut buf);
            // Drain any remaining bytes so noisy hooks writing >1 MiB to stderr never receive
            // SIGPIPE/EPIPE before printing valid JSON to stdout.
            let _ = io::copy(&mut stderr, &mut io::sink());
            String::from_utf8_lossy(&buf).into_owned()
        })
    });

    enum WaitOutcome {
        Exited(std::process::ExitStatus),
        TimedOut,
        IoError(String),
    }

    let wait_outcome = loop {
        match child.try_wait() {
            Ok(Some(status)) => break WaitOutcome::Exited(status),
            Ok(None) => {
                if start.elapsed() >= timeout {
                    let _ = child.kill();
                    let _ = child.wait();
                    break WaitOutcome::TimedOut;
                }
                thread::sleep(POLL_INTERVAL);
            }
            Err(err) => {
                let _ = child.kill();
                let _ = child.wait();
                break WaitOutcome::IoError(err.to_string());
            }
        }
    };

    let duration_ms = start.elapsed().as_millis() as u64;

    let status = match wait_outcome {
        WaitOutcome::Exited(status) => status,
        WaitOutcome::TimedOut => {
            // Detach reader threads on timeout so grandchildren inheriting pipes cannot stall the caller.
            return (HookStatus::TimedOut, None, duration_ms);
        }
        WaitOutcome::IoError(error) => {
            return (HookStatus::IoError { error }, None, duration_ms);
        }
    };

    let stdout_text = stdout_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();
    let stderr_text = stderr_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();

    if !status.success() {
        return (
            HookStatus::NonZeroExit {
                code: status.code(),
                stderr: stderr_text.trim().to_owned(),
            },
            None,
            duration_ms,
        );
    }

    (HookStatus::Ok, Some(stdout_text), duration_ms)
}
