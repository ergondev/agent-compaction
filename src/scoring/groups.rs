use std::collections::{BTreeSet, HashMap, HashSet};

use serde_json::Value;

use crate::adapters::{
    estimate_value_tokens, extract_tool_result_ids_any, extract_tool_use_ids_any,
    is_system_message, is_tool_result_message_any, is_tool_use_message_any,
};
use crate::engine::message_matches_protected_tool_id;
use crate::skills::{is_skill_protected_message, strip_mcp_tool_prefix};

/// Exact base tool names considered mutating (never dropped wholesale; degraded to `drop_result`).
const MUTATING_TOOL_NAMES: &[&str] = &[
    "edit",
    "write",
    "notebookedit",
    "notebook_edit",
    "multiedit",
    "multi_edit",
    "write_file",
    "edit_file",
    "create_file",
    "delete_file",
    "apply_patch",
    "replace_file_content",
    "multi_replace_file_content",
];

/// Returns true if `tool_name` represents a mutating tool whose call must be preserved
/// (degrading drop actions to `drop_result`).
pub fn is_mutating_tool_name(tool_name: &str) -> bool {
    let lower = tool_name.trim().to_ascii_lowercase();
    let base = strip_mcp_tool_prefix(&lower);
    if MUTATING_TOOL_NAMES.contains(&base) {
        return true;
    }
    if lower.starts_with("mcp__") {
        return base.contains("write")
            || base.contains("edit")
            || base.contains("create")
            || base.contains("delete")
            || base.contains("update");
    }
    false
}

/// An atomic unit of one or more messages (e.g. a `tool_use` and its paired `tool_result`s)
/// that must never be split during compaction.
#[derive(Debug, Clone)]
pub struct AtomicGroup {
    pub indices: Vec<usize>,
    pub protected: bool,
    pub in_recent_tail: bool,
    pub has_mutating_tool: bool,
    pub has_error: bool,
    pub is_user_text_only: bool,
    pub has_media: bool,
    pub tokens: u64,
}

/// Computes the starting index of the safe recent tail, walking backward if the boundary
/// would split a `tool_use`/`tool_result` pair.
pub fn safe_tail_start(messages: &[Value], preserve_recent: usize) -> usize {
    if messages.is_empty() || preserve_recent == 0 {
        return messages.len();
    }
    let mut start = messages.len().saturating_sub(preserve_recent);
    while start > 0 && is_tool_result_message_any(&messages[start]) {
        start -= 1;
    }
    start
}

/// Builds atomic message groups preserving strict `tool_use`/`tool_result` pairing across
/// all supported wire formats (Anthropic, OpenAI Chat, OpenAI Responses, Gemini, Transcript).
pub fn build_atomic_groups(
    messages: &[Value],
    protect_indices: &BTreeSet<usize>,
    protect_tool_use_ids: &HashSet<String>,
    preserve_recent: usize,
) -> Vec<AtomicGroup> {
    let n = messages.len();
    if n == 0 {
        return Vec::new();
    }

    // Union-Find to link tool_use messages with their paired tool_result messages.
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    fn union(parent: &mut [usize], a: usize, b: usize) {
        let ra = find(parent, a);
        let rb = find(parent, b);
        if ra != rb {
            if ra < rb {
                parent[rb] = ra;
            } else {
                parent[ra] = rb;
            }
        }
    }

    // Map tool_use_id -> initiating message index
    let mut call_index_by_id: HashMap<String, usize> = HashMap::new();
    for (idx, msg) in messages.iter().enumerate() {
        for id in extract_tool_use_ids_any(msg) {
            call_index_by_id.entry(id).or_insert(idx);
        }
    }

    // Link tool_result messages to their initiating tool_use message.
    // Track the most recent message that is a tool_use or a non-tool-result in O(1) per message
    // so consecutive orphan tool_results never cause quadratic backward scans.
    let mut last_anchor: usize = 0;
    for (idx, msg) in messages.iter().enumerate() {
        let is_result = is_tool_result_message_any(msg);
        let result_ids = extract_tool_result_ids_any(msg);
        let mut linked = false;
        for id in &result_ids {
            if let Some(&call_idx) = call_index_by_id.get(id) {
                union(&mut parent, call_idx, idx);
                linked = true;
            }
        }
        // Fallback for id-less tool_result (e.g. Gemini functionResponse without `id`):
        // attach to the immediately preceding tool_use or non-result anchor.
        if !linked && is_result && idx > 0 {
            union(&mut parent, last_anchor, idx);
        }
        if is_tool_use_message_any(msg) || !is_result {
            last_anchor = idx;
        }
    }

    // Group indices by union-find root, preserving ascending message order.
    let mut grouped: HashMap<usize, Vec<usize>> = HashMap::new();
    for i in 0..n {
        let root = find(&mut parent, i);
        grouped.entry(root).or_default().push(i);
    }

    let mut groups_raw: Vec<Vec<usize>> = grouped.into_values().collect();
    groups_raw.sort_by_key(|indices| indices[0]);

    let tail_start = safe_tail_start(messages, preserve_recent);

    groups_raw
        .into_iter()
        .map(|indices| {
            let mut protected = false;
            let mut in_recent_tail = false;
            let mut has_mutating_tool = false;
            let mut has_error = false;
            let mut has_media = false;
            let mut tokens: u64 = 0;

            for &idx in &indices {
                let msg = &messages[idx];
                tokens = tokens.saturating_add(estimate_value_tokens(msg));
                if idx >= tail_start {
                    in_recent_tail = true;
                }
                if protect_indices.contains(&idx)
                    || is_system_message(msg)
                    || is_skill_protected_message(msg)
                    || message_matches_protected_tool_id(msg, protect_tool_use_ids)
                {
                    protected = true;
                }
                if message_has_mutating_tool(msg) {
                    has_mutating_tool = true;
                }
                if message_has_error_signal(msg) {
                    has_error = true;
                }
                if message_has_media(msg) {
                    has_media = true;
                }
            }

            let is_user_text_only = indices.len() == 1 && is_plain_user_text(&messages[indices[0]]);

            AtomicGroup {
                indices,
                protected,
                in_recent_tail,
                has_mutating_tool,
                has_error,
                is_user_text_only,
                has_media,
                tokens,
            }
        })
        .collect()
}

/// Extracts tool names called by a message across all supported wire formats.
pub(crate) fn extract_tool_names(msg: &Value) -> Vec<String> {
    let mut names = Vec::new();
    collect_tool_names(msg, &mut names);
    names
}

fn collect_tool_names(msg: &Value, out: &mut Vec<String>) {
    if let Some(blocks) = msg.get("content").and_then(Value::as_array) {
        for block in blocks {
            if block.get("type").and_then(Value::as_str) == Some("tool_use")
                && let Some(name) = block.get("name").and_then(Value::as_str)
            {
                out.push(name.to_owned());
            }
        }
    }
    if let Some(calls) = msg.get("tool_calls").and_then(Value::as_array) {
        for call in calls {
            let func = call.get("function").unwrap_or(call);
            if let Some(name) = func.get("name").and_then(Value::as_str) {
                out.push(name.to_owned());
            }
        }
    }
    if let Some(ty) = msg.get("type").and_then(Value::as_str)
        && crate::adapters::openai_responses::is_responses_call_type(ty)
        && let Some(name) = msg.get("name").and_then(Value::as_str)
    {
        out.push(name.to_owned());
    }
    if let Some(parts) = msg.get("parts").and_then(Value::as_array) {
        for part in parts {
            if let Some(name) = part
                .get("functionCall")
                .and_then(|fc| fc.get("name"))
                .and_then(Value::as_str)
            {
                out.push(name.to_owned());
            }
        }
    }
    for key in ["toolUses", "tool_uses"] {
        if let Some(uses) = msg.get(key).and_then(Value::as_array) {
            for u in uses {
                if let Some(name) = u.get("name").and_then(Value::as_str) {
                    out.push(name.to_owned());
                }
            }
        }
    }
    if let Some(inner) = msg.get("message") {
        collect_tool_names(inner, out);
    }
}

pub(crate) fn message_has_mutating_tool(msg: &Value) -> bool {
    extract_tool_names(msg)
        .iter()
        .any(|name| is_mutating_tool_name(name))
}

pub(crate) fn message_has_error_signal(msg: &Value) -> bool {
    if msg.get("is_error").and_then(Value::as_bool) == Some(true) {
        return true;
    }
    if let Some(blocks) = msg.get("content").and_then(Value::as_array)
        && blocks
            .iter()
            .any(|b| b.get("is_error").and_then(Value::as_bool) == Some(true))
    {
        return true;
    }
    let text = msg.to_string().to_ascii_lowercase();
    text.contains("error:")
        || text.contains("failed")
        || text.contains("panic")
        || text.contains("exception")
        || text.contains("traceback")
        || text.contains("exit code")
}

pub(crate) fn message_has_media(value: &Value) -> bool {
    match value {
        Value::String(s) => crate::adapters::is_base64_data_uri(s),
        Value::Array(items) => items.iter().any(message_has_media),
        Value::Object(map) => {
            if matches!(
                map.get("type").and_then(Value::as_str),
                Some("image" | "document" | "input_image" | "image_url")
            ) {
                return true;
            }
            if map.contains_key("inlineData") || map.contains_key("inline_data") {
                return true;
            }
            map.values().any(message_has_media)
        }
        _ => false,
    }
}

pub(crate) fn is_plain_user_text(msg: &Value) -> bool {
    let role = msg.get("role").and_then(Value::as_str).unwrap_or("");
    if role != "user" {
        return false;
    }
    !is_tool_result_message_any(msg) && !is_tool_use_message_any(msg)
}
