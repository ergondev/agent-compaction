pub mod protection;

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

pub use crate::hooks::SkillRef;
use crate::hooks::{PinnedContext, RehydrateBlock};
pub use protection::{
    SkillProtectionSet, contains_skill_marker, detect_protected_skill_spans, is_skill_md_path,
    is_skill_protected_message, is_skill_read_tool_name, is_skill_tool_name, strip_mcp_tool_prefix,
};

/// Errors produced by skill pin storage operations.
#[derive(Debug, Error)]
pub enum SkillStoreError {
    #[error("failed to read skill pin store '{path}': {source}")]
    Read {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to write skill pin store '{path}': {source}")]
    Write {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to parse skill pin store JSON: {0}")]
    Json(#[from] serde_json::Error),
}

/// Persistent or in-memory store of pinned active skills.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillPinStore {
    #[serde(default)]
    skills: Vec<SkillRef>,
}

impl SkillPinStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_skills(skills: impl IntoIterator<Item = SkillRef>) -> Self {
        let mut store = Self::new();
        for skill in skills {
            store.pin(skill);
        }
        store
    }

    pub fn load(path: &Path) -> Result<Self, SkillStoreError> {
        if !path.exists() {
            return Ok(Self::new());
        }
        let raw = fs::read_to_string(path).map_err(|source| SkillStoreError::Read {
            path: path.display().to_string(),
            source,
        })?;
        let parsed: Self = serde_json::from_str(&raw)?;
        Ok(Self::from_skills(parsed.skills))
    }

    pub fn save(&self, path: &Path) -> Result<(), SkillStoreError> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|source| SkillStoreError::Write {
                path: path.display().to_string(),
                source,
            })?;
        }
        let body = serde_json::to_string_pretty(self)?;
        fs::write(path, body).map_err(|source| SkillStoreError::Write {
            path: path.display().to_string(),
            source,
        })
    }

    /// Pins a skill, updating its path if the same skill name is already present.
    pub fn pin(&mut self, skill: SkillRef) {
        if let Some(existing) = self.skills.iter_mut().find(|s| s.name == skill.name) {
            existing.path = skill.path;
        } else {
            self.skills.push(skill);
        }
    }

    /// Removes a pinned skill by name. Returns true if removed.
    pub fn unpin(&mut self, name: &str) -> bool {
        let before = self.skills.len();
        self.skills.retain(|s| s.name != name);
        self.skills.len() != before
    }

    pub fn list(&self) -> &[SkillRef] {
        &self.skills
    }

    pub fn is_empty(&self) -> bool {
        self.skills.is_empty()
    }
}

/// Finds message indices that reference any active skill name or path so they can be protected.
pub fn find_protected_skill_indices(messages: &[Value], active_skills: &[SkillRef]) -> Vec<usize> {
    if active_skills.is_empty() {
        return Vec::new();
    }

    let mut indices = BTreeSet::new();
    for (idx, message) in messages.iter().enumerate() {
        let serialized = message.to_string();
        if active_skills.iter().any(|skill| {
            (!skill.path.is_empty() && serialized.contains(&skill.path))
                || (!skill.name.is_empty() && serialized.contains(&skill.name))
        }) {
            indices.insert(idx);
        }
    }

    indices.into_iter().collect()
}

/// Builds a pinned-context summary entry listing active skills to preserve across compaction.
pub fn build_skill_pinned_context(active_skills: &[SkillRef]) -> Option<PinnedContext> {
    if active_skills.is_empty() {
        return None;
    }

    let lines: Vec<String> = active_skills
        .iter()
        .map(|s| format!("- {}: {}", s.name, s.path))
        .collect();

    Some(PinnedContext {
        id: "active-skills".to_owned(),
        text: format!(
            "Active skills pinned for this session:\n{}",
            lines.join("\n")
        ),
    })
}

/// Rough token estimate (~4 UTF-8 bytes per token, minimum 1 for non-empty text).
pub fn estimate_tokens_str(text: &str) -> u64 {
    if text.is_empty() {
        0
    } else {
        (text.len() as u64).div_ceil(4)
    }
}

/// Formats active skills into post-compact `RehydrateBlock` items, respecting an optional
/// token budget.
pub fn format_skill_reload_blocks(
    skills: &[SkillRef],
    budget_tokens: Option<u64>,
) -> Vec<RehydrateBlock> {
    if skills.is_empty() {
        return Vec::new();
    }

    let mut remaining_budget = budget_tokens;
    let mut blocks = Vec::new();

    for skill in skills {
        let text = format!(
            "Reload active skill '{}' from '{}' before continuing.",
            skill.name, skill.path
        );
        let cost = estimate_tokens_str(&text);

        if let Some(budget) = remaining_budget {
            if cost > budget {
                break;
            }
            remaining_budget = Some(budget - cost);
        }

        blocks.push(RehydrateBlock {
            id: format!("reload-skill:{}", skill.name),
            role: "user".to_owned(),
            text,
        });
    }

    blocks
}
