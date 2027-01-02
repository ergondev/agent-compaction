use std::collections::{BTreeSet, HashSet};

use serde_json::Value;

use crate::adapters::{extract_tool_result_ids_any, extract_tool_use_ids_any};
use crate::hooks::SkillRef;

/// Standard file-read tool base names (case-insensitive) that may load a `SKILL.md` file.
const SKILL_READ_TOOL_NAMES: &[&str] = &[
    "read",
    "read_file",
    "readfile",
    "view_file",
    "read_text_file",
    "get_file_contents",
];

/// Result of scanning a message sequence for active-skill spans (`0.9.3` parity).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SkillProtectionSet {
    /// Message indices that must never be dropped, stubbed, truncated, or folded.
    pub protected_indices: BTreeSet<usize>,
    /// Tool-call IDs whose calls and paired tool results must be preserved verbatim.
    pub protected_tool_ids: HashSet<String>,
}

impl SkillProtectionSet {
    pub fn is_protected(&self, index: usize) -> bool {
        self.protected_indices.contains(&index)
    }
}

/// Strips an optional `mcp__<server>__` prefix from a tool name, returning the base tool name.
pub fn strip_mcp_tool_prefix(tool_name: &str) -> &str {
    let trimmed = tool_name.trim();
    if let Some(rest) = trimmed.strip_prefix("mcp__")
        && let Some((_, base)) = rest.split_once("__")
    {
        return base;
    }
    trimmed
}

/// Returns true if `tool_name` is the `Skill` tool (exact or MCP-prefixed).
pub fn is_skill_tool_name(tool_name: &str) -> bool {
    strip_mcp_tool_prefix(tool_name).eq_ignore_ascii_case("skill")
}

/// Returns true if `tool_name` is a standard or MCP-prefixed file-read tool.
pub fn is_skill_read_tool_name(tool_name: &str) -> bool {
    let base = strip_mcp_tool_prefix(tool_name).to_ascii_lowercase();
    SKILL_READ_TOOL_NAMES.contains(&base.as_str())
}

/// Returns true if `path` points to a `SKILL.md` file (matching the basename case-insensitively).
pub fn is_skill_md_path(path: &str) -> bool {
    let trimmed = path.trim().trim_end_matches(['/', '\\']);
    if trimmed.is_empty() {
        return false;
    }
    let basename = trimmed.rsplit(['/', '\\']).next().unwrap_or(trimmed);
    basename.eq_ignore_ascii_case("SKILL.md")
}

/// Returns true if any string inside `value` contains `<pinned_skill` or `<reloaded_skill`.
pub fn contains_skill_marker(value: &Value) -> bool {
    match value {
        Value::String(s) => s.contains("<pinned_skill") || s.contains("<reloaded_skill"),
        Value::Array(items) => items.iter().any(contains_skill_marker),
        Value::Object(map) => map.values().any(contains_skill_marker),
        _ => false,
    }
}

/// Checks if a single message directly carries a skill marker, `Skill` tool call, or a
/// file-read tool call targeting `SKILL.md`.
pub fn is_skill_protected_message(msg: &Value) -> bool {
    if contains_skill_marker(msg) {
        return true;
    }
    !extract_skill_tool_calls(msg).is_empty()
}

/// Unified active-skill protection detector (`0.9.3` parity).
///
/// Detects and protects across all compaction/compression passes:
/// - `Skill` tool calls and their paired `tool_result`
/// - Standard + MCP-prefixed file-read calls (`read`, `read_file`, `readfile`, `view_file`,
///   `read_text_file`, `get_file_contents`) targeting `SKILL.md` and their paired `tool_result`
/// - Any message containing `<pinned_skill` or `<reloaded_skill` markers
/// - Any message matching explicitly registered `active_skills`
pub fn detect_protected_skill_spans(
    messages: &[Value],
    active_skills: &[SkillRef],
) -> SkillProtectionSet {
    let mut result = SkillProtectionSet::default();
    // Track Gemini functionCall names without an `id` so we can pair the next functionResponse.
    let mut pending_idless_gemini_names: Vec<(usize, String)> = Vec::new();

    // Pass 1: identify direct skill messages, skill tool calls, markers, and active_skills refs.
    for (idx, msg) in messages.iter().enumerate() {
        let mut is_protected = false;

        if contains_skill_marker(msg) {
            is_protected = true;
        }

        if !active_skills.is_empty() && message_references_active_skill(msg, active_skills) {
            is_protected = true;
        }

        let skill_calls = extract_skill_tool_calls(msg);
        if !skill_calls.is_empty() {
            is_protected = true;
            for call in skill_calls {
                if let Some(id) = call.id {
                    result.protected_tool_ids.insert(id);
                } else {
                    pending_idless_gemini_names.push((idx, call.name));
                }
            }
        }

        if is_protected {
            result.protected_indices.insert(idx);
            // If this message also initiates tool calls, protect their IDs too so pairs stay intact.
            for id in extract_tool_use_ids_any(msg) {
                result.protected_tool_ids.insert(id);
            }
        }
    }

    // Pass 2: protect any message containing a paired tool_result for a protected tool call ID,
    // or a Gemini functionResponse matching an id-less protected functionCall.
    for (idx, msg) in messages.iter().enumerate() {
        let result_ids = extract_tool_result_ids_any(msg);
        if result_ids
            .iter()
            .any(|id| result.protected_tool_ids.contains(id))
        {
            result.protected_indices.insert(idx);
            continue;
        }

        // Check Gemini id-less functionResponse / function_response pairing
        if !pending_idless_gemini_names.is_empty()
            && let Some(parts) = msg.get("parts").and_then(Value::as_array)
        {
            for part in parts {
                if let Some(fr_name) = part
                    .get("functionResponse")
                    .or_else(|| part.get("function_response"))
                    .and_then(|fr| fr.get("name"))
                    .and_then(Value::as_str)
                    && let Some(pos) = pending_idless_gemini_names
                        .iter()
                        .position(|(call_idx, name)| *call_idx < idx && name == fr_name)
                {
                    pending_idless_gemini_names.remove(pos);
                    result.protected_indices.insert(idx);
                }
            }
        }
    }

    // Pass 3: if a protected message is itself a tool_result, also protect its initiating call
    // so we never leave an orphaned tool_result.
    let mut needed_call_ids: HashSet<String> = HashSet::new();
    for &idx in &result.protected_indices {
        for id in extract_tool_result_ids_any(&messages[idx]) {
            needed_call_ids.insert(id);
        }
    }
    if !needed_call_ids.is_empty() {
        for (idx, msg) in messages.iter().enumerate() {
            if extract_tool_use_ids_any(msg)
                .iter()
                .any(|id| needed_call_ids.contains(id))
            {
                result.protected_indices.insert(idx);
            }
        }
        result.protected_tool_ids.extend(needed_call_ids);
    }

    result
}

#[derive(Debug, Clone)]
struct DetectedSkillCall {
    id: Option<String>,
    name: String,
}

fn extract_skill_tool_calls(msg: &Value) -> Vec<DetectedSkillCall> {
    let mut found = Vec::new();
    collect_skill_tool_calls(msg, &mut found);
    found
}

fn collect_skill_tool_calls(msg: &Value, out: &mut Vec<DetectedSkillCall>) {
    // Anthropic: content[].type == "tool_use"
    if let Some(blocks) = msg.get("content").and_then(Value::as_array) {
        for block in blocks {
            if block.get("type").and_then(Value::as_str) == Some("tool_use")
                && let Some(name) = block.get("name").and_then(Value::as_str)
            {
                let args = block.get("input").unwrap_or(&Value::Null);
                if is_skill_call(name, args) {
                    out.push(DetectedSkillCall {
                        id: block.get("id").and_then(Value::as_str).map(str::to_owned),
                        name: name.to_owned(),
                    });
                }
            }
        }
    }

    // OpenAI Chat: tool_calls[].function.{name, arguments}
    if let Some(calls) = msg.get("tool_calls").and_then(Value::as_array) {
        for call in calls {
            let func = call.get("function").unwrap_or(call);
            if let Some(name) = func.get("name").and_then(Value::as_str) {
                let raw_args = func
                    .get("arguments")
                    .or_else(|| func.get("input"))
                    .unwrap_or(&Value::Null);
                let parsed_args = parse_json_args_if_string(raw_args);
                if is_skill_call(name, &parsed_args) {
                    out.push(DetectedSkillCall {
                        id: call.get("id").and_then(Value::as_str).map(str::to_owned),
                        name: name.to_owned(),
                    });
                }
            }
        }
    }

    // OpenAI Responses: type == "*_call" with name + arguments
    if let Some(ty) = msg.get("type").and_then(Value::as_str)
        && crate::adapters::openai_responses::is_responses_call_type(ty)
        && let Some(name) = msg.get("name").and_then(Value::as_str)
    {
        let raw_args = msg
            .get("arguments")
            .or_else(|| msg.get("input"))
            .unwrap_or(&Value::Null);
        let parsed_args = parse_json_args_if_string(raw_args);
        if is_skill_call(name, &parsed_args) {
            out.push(DetectedSkillCall {
                id: msg
                    .get("call_id")
                    .or_else(|| msg.get("id"))
                    .and_then(Value::as_str)
                    .map(str::to_owned),
                name: name.to_owned(),
            });
        }
    }

    // Gemini: parts[].functionCall.{name, args, id} / parts[].function_call.{name, args, id}
    if let Some(parts) = msg.get("parts").and_then(Value::as_array) {
        for part in parts {
            if let Some(fc) = part
                .get("functionCall")
                .or_else(|| part.get("function_call"))
                && let Some(name) = fc.get("name").and_then(Value::as_str)
            {
                let args = fc.get("args").unwrap_or(&Value::Null);
                if is_skill_call(name, args) {
                    out.push(DetectedSkillCall {
                        id: fc.get("id").and_then(Value::as_str).map(str::to_owned),
                        name: name.to_owned(),
                    });
                }
            }
        }
    }

    // Transcript: toolUses[] / tool_uses[] or nested message
    for key in ["toolUses", "tool_uses"] {
        if let Some(uses) = msg.get(key).and_then(Value::as_array) {
            for u in uses {
                if let Some(name) = u.get("name").and_then(Value::as_str) {
                    let args = u
                        .get("input")
                        .or_else(|| u.get("args"))
                        .or_else(|| u.get("arguments"))
                        .unwrap_or(&Value::Null);
                    let parsed_args = parse_json_args_if_string(args);
                    if is_skill_call(name, &parsed_args) {
                        out.push(DetectedSkillCall {
                            id: u.get("id").and_then(Value::as_str).map(str::to_owned),
                            name: name.to_owned(),
                        });
                    }
                }
            }
        }
    }

    if let Some(inner) = msg.get("message") {
        collect_skill_tool_calls(inner, out);
    }
}

fn is_skill_call(name: &str, args: &Value) -> bool {
    if is_skill_tool_name(name) {
        return true;
    }
    if is_skill_read_tool_name(name) && args_target_skill_md(args) {
        return true;
    }
    false
}

fn parse_json_args_if_string(value: &Value) -> Value {
    if let Some(s) = value.as_str()
        && let Ok(parsed) = serde_json::from_str::<Value>(s)
    {
        return parsed;
    }
    value.clone()
}

fn args_target_skill_md(args: &Value) -> bool {
    match args {
        Value::String(s) => is_skill_md_path(s) || s.contains("SKILL.md"),
        Value::Object(map) => {
            // Check well-known path keys first
            for key in [
                "file_path",
                "path",
                "target_file",
                "AbsolutePath",
                "TargetFile",
                "filePath",
                "filepath",
                "uri",
                "file",
            ] {
                if let Some(s) = map.get(key).and_then(Value::as_str)
                    && is_skill_md_path(s)
                {
                    return true;
                }
            }
            // Recursive check for nested path fields
            map.values().any(args_target_skill_md)
        }
        Value::Array(items) => items.iter().any(args_target_skill_md),
        _ => false,
    }
}

fn message_references_active_skill(msg: &Value, active_skills: &[SkillRef]) -> bool {
    let serialized = msg.to_string();
    active_skills.iter().any(|skill| {
        (!skill.path.is_empty() && serialized.contains(&skill.path))
            || (!skill.name.is_empty() && serialized.contains(&skill.name))
    })
}
