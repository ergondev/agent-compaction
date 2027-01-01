use std::env;
use std::fmt;
use std::str::FromStr;

use clap::ValueEnum;
use serde::{Deserialize, Serialize};

/// Environment variable specifying a default budget tier (`small`, `medium`, or `frontier`).
pub const ENV_AGENT_COMPACTION_BUDGET_TIER: &str = "AGENT_COMPACTION_BUDGET_TIER";

/// Trigger threshold percentage applied to a known model context window when a budget tier is active.
pub const BUDGET_TIER_WINDOW_THRESHOLD_PCT: u64 = 60;

/// Target token percentage applied to a known model context window when a budget tier is active.
pub const BUDGET_TIER_WINDOW_TARGET_PCT: u64 = 40;

/// Named tiered context budget preset for CLI and proxy compaction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum BudgetTier {
    /// Small models / tight context windows (`100_000` trigger, `55_000` target).
    Small,
    /// Medium models / balanced context windows (`200_000` trigger, `120_000` target).
    Medium,
    /// Frontier models / large context windows (`400_000` trigger, `240_000` target).
    Frontier,
}

impl BudgetTier {
    /// Returns the lowercase canonical string name for this tier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Small => "small",
            Self::Medium => "medium",
            Self::Frontier => "frontier",
        }
    }

    /// Returns the default compaction trigger threshold in tokens for this tier.
    pub const fn threshold_tokens(self) -> u64 {
        match self {
            Self::Small => 100_000,
            Self::Medium => 200_000,
            Self::Frontier => 400_000,
        }
    }

    /// Returns the default post-compaction target budget in tokens for this tier.
    pub const fn target_tokens(self) -> u64 {
        match self {
            Self::Small => 55_000,
            Self::Medium => 120_000,
            Self::Frontier => 240_000,
        }
    }

    /// Returns `(threshold_tokens, target_tokens)` defaults for this tier.
    pub const fn defaults(self) -> (u64, u64) {
        (self.threshold_tokens(), self.target_tokens())
    }

    /// Resolves an optional tier from an explicit value or `$AGENT_COMPACTION_BUDGET_TIER`.
    pub fn resolve_optional(explicit: Option<Self>) -> Result<Option<Self>, String> {
        let env_raw = env::var(ENV_AGENT_COMPACTION_BUDGET_TIER).ok();
        Self::resolve_from_env(explicit, env_raw.as_deref())
    }

    /// Resolves an optional tier from an explicit value and an optional raw environment string.
    pub fn resolve_from_env(
        explicit: Option<Self>,
        env_raw: Option<&str>,
    ) -> Result<Option<Self>, String> {
        if let Some(tier) = explicit {
            return Ok(Some(tier));
        }
        let Some(raw) = env_raw.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(None);
        };
        raw.parse::<Self>()
            .map(Some)
            .map_err(|e| format!("invalid {ENV_AGENT_COMPACTION_BUDGET_TIER} value '{raw}': {e}"))
    }
}

impl fmt::Display for BudgetTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for BudgetTier {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "small" => Ok(Self::Small),
            "medium" => Ok(Self::Medium),
            "frontier" => Ok(Self::Frontier),
            other => Err(format!(
                "unknown budget tier '{other}'; expected one of: small, medium, frontier"
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_case_insensitively_and_rejects_invalid() {
        assert_eq!("small".parse::<BudgetTier>().unwrap(), BudgetTier::Small);
        assert_eq!("SMALL".parse::<BudgetTier>().unwrap(), BudgetTier::Small);
        assert_eq!(
            "  MeDiUm ".parse::<BudgetTier>().unwrap(),
            BudgetTier::Medium
        );
        assert_eq!(
            "frontier".parse::<BudgetTier>().unwrap(),
            BudgetTier::Frontier
        );
        assert_eq!(
            "FRONTIER".parse::<BudgetTier>().unwrap(),
            BudgetTier::Frontier
        );
        assert!("invalid".parse::<BudgetTier>().is_err());
        assert!("".parse::<BudgetTier>().is_err());
    }

    #[test]
    fn defaults_match_contract() {
        assert_eq!(BudgetTier::Small.defaults(), (100_000, 55_000));
        assert_eq!(BudgetTier::Medium.defaults(), (200_000, 120_000));
        assert_eq!(BudgetTier::Frontier.defaults(), (400_000, 240_000));
    }

    #[test]
    fn serde_uses_lowercase() {
        assert_eq!(
            serde_json::to_value(BudgetTier::Small).unwrap(),
            serde_json::json!("small")
        );
        assert_eq!(
            serde_json::to_value(BudgetTier::Medium).unwrap(),
            serde_json::json!("medium")
        );
        assert_eq!(
            serde_json::to_value(BudgetTier::Frontier).unwrap(),
            serde_json::json!("frontier")
        );
        assert_eq!(
            serde_json::from_value::<BudgetTier>(serde_json::json!("small")).unwrap(),
            BudgetTier::Small
        );
        assert_eq!(
            serde_json::from_value::<BudgetTier>(serde_json::json!("medium")).unwrap(),
            BudgetTier::Medium
        );
        assert_eq!(
            serde_json::from_value::<BudgetTier>(serde_json::json!("frontier")).unwrap(),
            BudgetTier::Frontier
        );
    }

    #[test]
    fn resolve_from_env_handles_precedence_and_errors() {
        assert_eq!(BudgetTier::resolve_from_env(None, None).unwrap(), None);
        assert_eq!(
            BudgetTier::resolve_from_env(None, Some("   ")).unwrap(),
            None
        );
        assert_eq!(
            BudgetTier::resolve_from_env(None, Some("MeDiUm")).unwrap(),
            Some(BudgetTier::Medium)
        );
        assert_eq!(
            BudgetTier::resolve_from_env(Some(BudgetTier::Small), Some("frontier")).unwrap(),
            Some(BudgetTier::Small)
        );
        assert!(BudgetTier::resolve_from_env(None, Some("huge")).is_err());
    }
}
