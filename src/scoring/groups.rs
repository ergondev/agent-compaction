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

    let mut groups: Vec<AtomicGroup> = groups_raw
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
            if is_user_text_only && user_message_has_constraint_marker(&messages[indices[0]]) {
                protected = true;
            }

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
        .collect();

    // Protect the first and most recent (last) plain user text groups across
    // Pass 1, Pass 2, and DeterministicOverflowFallback so the root mandate
    // and active user request are always preserved byte-for-byte.
    if let Some(first_user_pos) = groups.iter().position(|g| g.is_user_text_only) {
        groups[first_user_pos].protected = true;
    }
    if let Some(last_user_pos) = groups.iter().rposition(|g| g.is_user_text_only) {
        groups[last_user_pos].protected = true;
    }

    groups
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
                .or_else(|| part.get("function_call"))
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
        || text_has_nonzero_exit_code(&text)
}

/// Scans `text` (expected lowercased) for exit-code/status markers and returns `true` only when
/// the integer immediately following the marker is non-zero (e.g. `1`, `2`, `127`, `-1`).
pub(crate) fn text_has_nonzero_exit_code(text: &str) -> bool {
    const PATTERNS: &[&str] = &[
        "exit code",
        "exit_code",
        "exit status",
        "exit_status",
        "exited with code",
    ];

    for pattern in PATTERNS {
        let mut search_from = 0;
        while let Some(rel_pos) = text[search_from..].find(pattern) {
            let after_start = search_from + rel_pos + pattern.len();
            let rest = &text[after_start..];
            // Advance past optional punctuation/whitespace separators like `:`, `=`, `"`, spaces.
            let skipped = rest.trim_start_matches(|c: char| {
                c.is_ascii_whitespace() || matches!(c, ':' | '=' | '"' | '\'' | '\\')
            });
            // Parse an optional leading minus sign followed by ASCII digits.
            let (neg, digits_start) = match skipped.strip_prefix('-') {
                Some(after_minus) => (true, after_minus),
                None => (false, skipped),
            };
            let digit_len = digits_start
                .bytes()
                .take_while(|b| b.is_ascii_digit())
                .count();
            if digit_len > 0 {
                let num_str = &digits_start[..digit_len];
                // Treat any non-zero digit as a non-zero exit code (handles arbitrarily large ints
                // without overflow, and treats "-0" / "0" / "00" as zero).
                let is_nonzero = num_str.bytes().any(|b| b != b'0');
                let _ = neg;
                if is_nonzero {
                    return true;
                }
            }
            search_from = after_start;
        }
    }
    false
}

/// Case-insensitive markers that identify a plain user message carrying explicit constraints,
/// prohibitions, destinations, or corrections.
const USER_CONSTRAINT_MARKERS: &[&str] = &[
    "do not",
    "don't",
    "must not",
    "never ",
    "only ",
    "requirement",
    "constraint",
    "prohibition",
    "destination",
    "save to",
    "write to",
    "output to",
    "correction:",
];

pub(crate) fn extract_plain_user_text(msg: &Value) -> String {
    let mut parts = Vec::new();
    if let Some(s) = msg.get("content").and_then(Value::as_str) {
        parts.push(s.to_owned());
    } else if let Some(blocks) = msg.get("content").and_then(Value::as_array) {
        for block in blocks {
            if let Some(s) = block.get("text").and_then(Value::as_str) {
                parts.push(s.to_owned());
            }
        }
    }
    if let Some(gem_parts) = msg.get("parts").and_then(Value::as_array) {
        for part in gem_parts {
            if let Some(s) = part.get("text").and_then(Value::as_str) {
                parts.push(s.to_owned());
            }
        }
    }
    if let Some(s) = msg.get("text").and_then(Value::as_str) {
        parts.push(s.to_owned());
    }
    parts.join("\n")
}

pub(crate) fn user_message_has_constraint_marker(msg: &Value) -> bool {
    let lower = extract_plain_user_text(msg).to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    USER_CONSTRAINT_MARKERS
        .iter()
        .any(|marker| lower.contains(marker))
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
            if map.contains_key("inlineData")
                || map.contains_key("inline_data")
                || map.contains_key("fileData")
                || map.contains_key("file_data")
            {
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

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn text_has_nonzero_exit_code_ignores_zero_and_detects_nonzero() {
        // Zero exit codes must NOT be flagged as error signals.
        for zero in [
            "exit code: 0",
            "exit code 0",
            "command exited with code 0.",
            "\"exit_code\": 0",
            "exit_code=0",
            "exit status: 0",
            "exit_status=0",
            "exit code: -0",
            "exit code: 00",
        ] {
            assert!(
                !text_has_nonzero_exit_code(zero),
                "expected false for zero exit code string: {zero:?}"
            );
        }

        // Non-zero exit codes MUST be flagged.
        for nonzero in [
            "exit code: 1",
            "exit code 2",
            "command exited with code 127.",
            "\"exit_code\": 1",
            "exit_code=255",
            "exit status: 1",
            "exit_status=137",
            "exit code: -1",
            "first exit code: 0, second exit code: 1",
            "exit code: 0\nexit_status: 2",
        ] {
            assert!(
                text_has_nonzero_exit_code(nonzero),
                "expected true for non-zero exit code string: {nonzero:?}"
            );
        }

        // Unrelated text mentioning "exit code" without a number must NOT be flagged.
        assert!(!text_has_nonzero_exit_code(
            "please check the exit code handling"
        ));
    }

    #[test]
    fn message_has_error_signal_does_not_flag_exit_code_zero() {
        let ok_msg = json!({
            "type": "function_call_output",
            "call_id": "c1",
            "output": "Exit code: 0\nAll checks passed."
        });
        assert!(!message_has_error_signal(&ok_msg));

        let err_msg = json!({
            "type": "function_call_output",
            "call_id": "c2",
            "output": "Exit code: 0\nSubprocess exited with code 1"
        });
        assert!(message_has_error_signal(&err_msg));
    }

    #[test]
    fn build_atomic_groups_protects_first_last_and_constraint_user_messages() {
        let messages = vec![
            json!({
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Initial task mandate"}]
            }),
            json!({
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Working on it."}]
            }),
            json!({
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Mid conversation chatter"}]
            }),
            json!({
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "DO NOT modify src/core.rs"}]
            }),
            json!({
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Also save to /reports/out.json"}]
            }),
            json!({
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Active final request"}]
            }),
        ];

        let groups = build_atomic_groups(&messages, &BTreeSet::new(), &HashSet::new(), 0);
        assert_eq!(groups.len(), 6);
        assert!(
            groups[0].protected,
            "first plain user message must be protected"
        );
        assert!(
            !groups[1].protected,
            "assistant message must not be protected"
        );
        assert!(
            !groups[2].protected,
            "plain non-constraint mid user message need not be protected"
        );
        assert!(groups[3].protected, "DO NOT user message must be protected");
        assert!(
            groups[4].protected,
            "save to user message must be protected"
        );
        assert!(
            groups[5].protected,
            "last plain user message must be protected"
        );
    }
}
