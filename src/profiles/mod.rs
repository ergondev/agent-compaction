use std::env;
use std::fmt;
use std::fs;
use std::path::Path;

use clap::ValueEnum;
use serde::{Deserialize, Serialize};

use crate::scoring::SalienceConfig;

/// Environment variable specifying a built-in profile name or path to a custom JSON profile file.
pub const ENV_AGENT_COMPACTION_PROFILE: &str = "AGENT_COMPACTION_PROFILE";

/// ID prefix used for pinned role-contract messages injected by compaction profiles.
pub const ROLE_CONTRACT_PIN_ID_PREFIX: &str = "role-contract:";

/// Named compaction aggressiveness level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum CompactionLevel {
    Light,
    Balanced,
    Aggressive,
    Razor,
}

impl CompactionLevel {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Light => "light",
            Self::Balanced => "balanced",
            Self::Aggressive => "aggressive",
            Self::Razor => "razor",
        }
    }
}

impl fmt::Display for CompactionLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Policy controlling how thinking/reasoning blocks and intermediate tool traces are handled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningPolicy {
    Keep,
    Abridge,
    StripThinkingAndToolTraces,
}

impl ReasoningPolicy {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Keep => "keep",
            Self::Abridge => "abridge",
            Self::StripThinkingAndToolTraces => "strip_thinking_and_tool_traces",
        }
    }
}

impl fmt::Display for ReasoningPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Role-based compaction profile controlling thresholds, caps, retention, reasoning policy,
/// chatter stripping, and an optional permanently pinned role contract.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompactionProfile {
    pub name: String,
    pub level: CompactionLevel,
    pub threshold_ratio: f64,
    pub target_ratio: f64,
    #[serde(default)]
    pub threshold_tokens_cap: Option<u64>,
    #[serde(default)]
    pub target_tokens_cap: Option<u64>,
    pub preserve_recent: usize,
    pub reasoning_policy: ReasoningPolicy,
    #[serde(default)]
    pub role_contract: Option<String>,
    #[serde(default)]
    pub strip_chatter: bool,
    #[serde(default = "default_true")]
    pub supersede_keyed_state: bool,
    #[serde(default = "default_true")]
    pub protect_latest_state_blocks: bool,
}

fn default_true() -> bool {
    true
}

impl CompactionProfile {
    /// Returns one of the built-in presets (`inbox`, `orchestrator`, `worker`), matched case-insensitively.
    pub fn builtin(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "inbox" => Some(Self {
                name: "inbox".to_owned(),
                level: CompactionLevel::Razor,
                threshold_ratio: 0.40,
                target_ratio: 0.20,
                threshold_tokens_cap: Some(120_000),
                target_tokens_cap: Some(60_000),
                preserve_recent: 4,
                reasoning_policy: ReasoningPolicy::StripThinkingAndToolTraces,
                role_contract: Some(
                    "ROLE CONTRACT (INBOX): Stay razor-thin. Render concise live UI or structured state updates in place. Keep project, task, subtask, status, and percentage summaries current. Never emit reasoning waffle or verbose step-by-step traces."
                        .to_owned(),
                ),
                strip_chatter: true,
                supersede_keyed_state: true,
                protect_latest_state_blocks: true,
            }),
            "orchestrator" => Some(Self {
                name: "orchestrator".to_owned(),
                level: CompactionLevel::Balanced,
                threshold_ratio: 0.65,
                target_ratio: 0.40,
                threshold_tokens_cap: Some(200_000),
                target_tokens_cap: Some(120_000),
                preserve_recent: 8,
                reasoning_policy: ReasoningPolicy::Abridge,
                role_contract: Some(
                    "ROLE CONTRACT (ORCHESTRATOR): Preserve active task IDs, PRs, SHAs, commitments, blockers, and next steps. Summarise completed worker runs concisely without replaying raw tool traces."
                        .to_owned(),
                ),
                strip_chatter: true,
                supersede_keyed_state: true,
                protect_latest_state_blocks: true,
            }),
            "worker" => Some(Self {
                name: "worker".to_owned(),
                level: CompactionLevel::Light,
                threshold_ratio: 0.78,
                target_ratio: 0.50,
                threshold_tokens_cap: Some(400_000),
                target_tokens_cap: Some(240_000),
                preserve_recent: 12,
                reasoning_policy: ReasoningPolicy::Keep,
                role_contract: None,
                strip_chatter: false,
                supersede_keyed_state: true,
                protect_latest_state_blocks: false,
            }),
            _ => None,
        }
    }

    /// Resolves a profile from a built-in preset name (case-insensitive) or a custom JSON file path.
    pub fn resolve(spec: &str) -> Result<Self, String> {
        let trimmed = spec.trim();
        if trimmed.is_empty() {
            return Err("profile specification must not be empty".to_owned());
        }

        if let Some(preset) = Self::builtin(trimmed) {
            preset.validate()?;
            return Ok(preset);
        }

        let path = Path::new(trimmed);
        let raw = fs::read_to_string(path).map_err(|e| {
            format!("unknown built-in profile '{trimmed}' and failed to read profile file: {e}")
        })?;

        let profile: Self = serde_json::from_str(&raw)
            .map_err(|e| format!("failed to parse JSON profile '{}': {e}", path.display()))?;
        profile.validate()?;
        Ok(profile)
    }

    /// Resolves an optional profile from an explicit CLI value or `$AGENT_COMPACTION_PROFILE`.
    pub fn resolve_optional(explicit: Option<&str>) -> Result<Option<Self>, String> {
        let raw = explicit
            .map(str::to_owned)
            .or_else(|| env::var(ENV_AGENT_COMPACTION_PROFILE).ok())
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty());

        match raw {
            Some(spec) => Self::resolve(&spec).map(Some),
            None => Ok(None),
        }
    }

    /// Validates profile ratios and optional hard token caps.
    pub fn validate(&self) -> Result<(), String> {
        if self.name.trim().is_empty() {
            return Err("profile name must not be empty".to_owned());
        }
        if !self.threshold_ratio.is_finite()
            || self.threshold_ratio <= 0.0
            || self.threshold_ratio > 1.0
        {
            return Err(format!(
                "invalid threshold_ratio {} for profile '{}': expected 0.0 < threshold_ratio <= 1.0",
                self.threshold_ratio, self.name
            ));
        }
        if !self.target_ratio.is_finite()
            || self.target_ratio <= 0.0
            || self.target_ratio >= self.threshold_ratio
        {
            return Err(format!(
                "invalid target_ratio {} for profile '{}': expected 0.0 < target_ratio < threshold_ratio ({})",
                self.target_ratio, self.name, self.threshold_ratio
            ));
        }
        if let Some(cap) = self.threshold_tokens_cap
            && cap == 0
        {
            return Err(format!(
                "invalid threshold_tokens_cap 0 for profile '{}': expected > 0",
                self.name
            ));
        }
        if let Some(cap) = self.target_tokens_cap
            && cap == 0
        {
            return Err(format!(
                "invalid target_tokens_cap 0 for profile '{}': expected > 0",
                self.name
            ));
        }
        if let (Some(target_cap), Some(threshold_cap)) =
            (self.target_tokens_cap, self.threshold_tokens_cap)
            && target_cap >= threshold_cap
        {
            return Err(format!(
                "invalid token caps for profile '{}': target_tokens_cap ({target_cap}) must be < threshold_tokens_cap ({threshold_cap})",
                self.name
            ));
        }
        Ok(())
    }

    /// Computes effective `(threshold_tokens, target_tokens)` by taking the tighter limit
    /// across base limits, profile ratios applied to `window_tokens`, and profile hard caps.
    pub fn effective_limits(
        &self,
        window_tokens: Option<u64>,
        base_threshold: u64,
        base_target: u64,
    ) -> (u64, u64) {
        let mut threshold = base_threshold;
        let mut target = base_target;

        if let Some(window) = window_tokens {
            let ratio_threshold = ((window as f64) * self.threshold_ratio).round().max(1.0) as u64;
            let ratio_target = ((window as f64) * self.target_ratio).round().max(1.0) as u64;
            threshold = threshold.min(ratio_threshold);
            target = target.min(ratio_target);
        }

        if let Some(cap) = self.threshold_tokens_cap {
            threshold = threshold.min(cap);
        }
        if let Some(cap) = self.target_tokens_cap {
            target = target.min(cap);
        }

        threshold = threshold.max(1);
        target = target.max(1);
        if threshold > 1 && target >= threshold {
            target = threshold - 1;
        }

        (threshold, target)
    }

    /// Returns the deterministic pin ID for this profile's role contract.
    pub fn role_contract_pin_id(&self) -> String {
        format!(
            "{ROLE_CONTRACT_PIN_ID_PREFIX}{}",
            self.name.trim().to_ascii_lowercase()
        )
    }

    /// Builds a `SalienceConfig` tuned to this profile's compaction level and `preserve_recent`.
    pub fn salience_config(&self) -> SalienceConfig {
        let (keep_threshold, abridge_threshold, abridge_chars, narration_max_chars) =
            match self.level {
                CompactionLevel::Light => (0.40, 0.15, 500, 300),
                CompactionLevel::Balanced => (0.50, 0.20, 300, 400),
                CompactionLevel::Aggressive => (0.65, 0.30, 180, 600),
                CompactionLevel::Razor => (0.75, 0.40, 120, 800),
            };
        SalienceConfig {
            keep_threshold,
            abridge_threshold,
            preserve_recent: self.preserve_recent,
            abridge_chars,
            narration_max_chars,
            enable_narration_folding: true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_presets_match_spec_and_validate() {
        let inbox = CompactionProfile::builtin("inbox").expect("inbox preset");
        assert_eq!(inbox.level, CompactionLevel::Razor);
        assert_eq!(inbox.threshold_ratio, 0.40);
        assert_eq!(inbox.target_ratio, 0.20);
        assert_eq!(inbox.threshold_tokens_cap, Some(120_000));
        assert_eq!(inbox.target_tokens_cap, Some(60_000));
        assert_eq!(inbox.preserve_recent, 4);
        assert_eq!(
            inbox.reasoning_policy,
            ReasoningPolicy::StripThinkingAndToolTraces
        );
        assert!(inbox.strip_chatter);
        assert!(
            inbox
                .role_contract
                .as_deref()
                .unwrap()
                .contains("ROLE CONTRACT (INBOX)")
        );
        assert!(inbox.validate().is_ok());

        let orch = CompactionProfile::builtin("ORCHESTRATOR").expect("orchestrator preset");
        assert_eq!(orch.name, "orchestrator");
        assert_eq!(orch.level, CompactionLevel::Balanced);
        assert_eq!(orch.threshold_ratio, 0.65);
        assert_eq!(orch.target_ratio, 0.40);
        assert_eq!(orch.threshold_tokens_cap, Some(200_000));
        assert_eq!(orch.target_tokens_cap, Some(120_000));
        assert_eq!(orch.preserve_recent, 8);
        assert_eq!(orch.reasoning_policy, ReasoningPolicy::Abridge);
        assert!(orch.strip_chatter);
        assert!(
            orch.role_contract
                .as_deref()
                .unwrap()
                .contains("ROLE CONTRACT (ORCHESTRATOR)")
        );
        assert!(orch.validate().is_ok());

        let worker = CompactionProfile::builtin("Worker").expect("worker preset");
        assert_eq!(worker.name, "worker");
        assert_eq!(worker.level, CompactionLevel::Light);
        assert_eq!(worker.threshold_ratio, 0.78);
        assert_eq!(worker.target_ratio, 0.50);
        assert_eq!(worker.threshold_tokens_cap, Some(400_000));
        assert_eq!(worker.target_tokens_cap, Some(240_000));
        assert_eq!(worker.preserve_recent, 12);
        assert_eq!(worker.reasoning_policy, ReasoningPolicy::Keep);
        assert!(!worker.strip_chatter);
        assert!(worker.role_contract.is_none());
        assert!(worker.validate().is_ok());

        assert!(CompactionProfile::builtin("nonexistent").is_none());
    }

    #[test]
    fn resolve_loads_custom_json_profile_and_validates() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("custom.json");
        let custom = CompactionProfile {
            name: "tight-custom".to_owned(),
            level: CompactionLevel::Aggressive,
            threshold_ratio: 0.55,
            target_ratio: 0.25,
            threshold_tokens_cap: Some(80_000),
            target_tokens_cap: Some(32_000),
            preserve_recent: 5,
            reasoning_policy: ReasoningPolicy::StripThinkingAndToolTraces,
            role_contract: Some("ROLE CONTRACT (CUSTOM): Stay brief.".to_owned()),
            strip_chatter: true,
            supersede_keyed_state: true,
            protect_latest_state_blocks: true,
        };
        fs::write(&path, serde_json::to_string_pretty(&custom).unwrap()).unwrap();

        let loaded = CompactionProfile::resolve(&path.display().to_string()).unwrap();
        assert_eq!(loaded, custom);

        // Built-in resolves case-insensitively.
        assert_eq!(
            CompactionProfile::resolve("  InBoX ").unwrap(),
            CompactionProfile::builtin("inbox").unwrap()
        );
    }

    #[test]
    fn validation_rejects_invalid_ratios_and_caps() {
        let mut bad = CompactionProfile::builtin("worker").unwrap();
        bad.threshold_ratio = 0.0;
        assert!(bad.validate().is_err());

        bad.threshold_ratio = 1.2;
        assert!(bad.validate().is_err());

        bad.threshold_ratio = 0.5;
        bad.target_ratio = 0.5;
        assert!(bad.validate().is_err());

        bad.target_ratio = 0.6;
        assert!(bad.validate().is_err());

        bad.target_ratio = 0.0;
        assert!(bad.validate().is_err());

        bad.target_ratio = 0.25;
        bad.threshold_tokens_cap = Some(50_000);
        bad.target_tokens_cap = Some(50_000);
        assert!(bad.validate().is_err());
    }

    #[test]
    fn effective_limits_always_pick_tighter_bound() {
        let inbox = CompactionProfile::builtin("inbox").unwrap();
        // No model window: caps beat 400K/240K defaults.
        assert_eq!(
            inbox.effective_limits(None, 400_000, 240_000),
            (120_000, 60_000)
        );
        // 400K window: 40% = 160K > cap 120K, 20% = 80K > cap 60K -> caps win.
        assert_eq!(
            inbox.effective_limits(Some(400_000), 400_000, 240_000),
            (120_000, 60_000)
        );
        // 128K window: 40% = 51_200 < cap 120K, 20% = 25_600 < cap 60K -> ratios win.
        assert_eq!(
            inbox.effective_limits(Some(128_000), 400_000, 240_000),
            (51_200, 25_600)
        );
    }

    #[test]
    fn serde_round_trip_uses_snake_case() {
        let inbox = CompactionProfile::builtin("inbox").unwrap();
        let json: serde_json::Value = serde_json::to_value(&inbox).unwrap();
        assert_eq!(json["level"], "razor");
        assert_eq!(json["reasoning_policy"], "strip_thinking_and_tool_traces");
        let back: CompactionProfile = serde_json::from_value(json).unwrap();
        assert_eq!(back, inbox);
    }
}
