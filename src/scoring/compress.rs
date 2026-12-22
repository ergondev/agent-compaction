use std::collections::BTreeSet;

use serde_json::Value;

use crate::adapters::{is_system_message, is_tool_result_message_any, is_tool_use_message_any};
use crate::skills::is_skill_protected_message;

use super::groups::{extract_tool_names, is_plain_user_text, message_has_media};

/// Default character head/tail limits for abridging user text (never stubbed).
const USER_HEAD_CHARS: usize = 1_200;
const USER_TAIL_CHARS: usize = 600;

/// Truncates tool-result text while retaining any failure/error lines intact.
pub fn truncate_tool_result_preserving_failures(text: &str, max_chars: usize) -> String {
    if text.len() <= max_chars || max_chars == 0 {
        return text.to_owned();
    }

    let failure_lines: Vec<&str> = text
        .lines()
        .filter(|line| is_failure_line(line))
        .take(12)
        .collect();

    let head_budget = (max_chars / 2).max(60);
    let head = take_utf8_prefix(text, head_budget);

    if failure_lines.is_empty() {
        let tail_budget = max_chars.saturating_sub(head.len()).min(max_chars / 3);
        let tail = take_utf8_suffix(text, tail_budget);
        return format!(
            "{head}\n[... compacted {} chars ...]\n{tail}",
            text.len().saturating_sub(head.len() + tail.len())
        );
    }

    let failure_block = failure_lines.join("\n");
    format!("{head}\n[... compacted tool output; retained failure lines ...]\n{failure_block}")
}

/// Returns true if a line looks like an error, panic, test failure, or non-zero exit report.
pub fn is_failure_line(line: &str) -> bool {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    lower.contains("error")
        || lower.contains("failed")
        || lower.contains("failure")
        || lower.contains("panic")
        || lower.contains("exception")
        || lower.contains("traceback")
        || lower.contains("fatal")
        || lower.contains("assertion")
        || lower.contains("exit code")
        || lower.contains("errno")
        || trimmed.starts_with("FAIL")
        || trimmed.starts_with("ERR!")
}

/// Abridges a message while obeying compaction invariants:
/// - Protected / skill messages are returned untouched.
/// - User text is NEVER stubbed (only head+tail abridged if long, and untouched if it has media).
/// - Tool results retain error/failure lines intact.
/// - Inline base64 media in non-protected assistant/tool messages is replaced with a concise marker.
pub fn abridge_message(msg: &Value, max_chars: usize) -> Value {
    if is_skill_protected_message(msg) || is_system_message(msg) {
        return msg.clone();
    }

    // Never stub user text; only head+tail abridge long plain user text without media.
    if is_plain_user_text(msg) {
        if message_has_media(msg) {
            return msg.clone();
        }
        return abridge_user_text_message(msg);
    }

    let mut cloned = msg.clone();
    abridge_value_in_place(&mut cloned, max_chars, is_tool_result_message_any(msg));
    cloned
}

fn abridge_user_text_message(msg: &Value) -> Value {
    let mut cloned = msg.clone();
    if let Some(obj) = cloned.as_object_mut() {
        if let Some(Value::String(s)) = obj.get_mut("content") {
            *s = abridge_head_tail(s, USER_HEAD_CHARS, USER_TAIL_CHARS);
        } else if let Some(Value::Array(blocks)) = obj.get_mut("content") {
            for block in blocks {
                if let Some(Value::String(s)) = block.get_mut("text") {
                    *s = abridge_head_tail(s, USER_HEAD_CHARS, USER_TAIL_CHARS);
                }
            }
        } else if let Some(Value::Array(parts)) = obj.get_mut("parts") {
            for part in parts {
                if let Some(Value::String(s)) = part.get_mut("text") {
                    *s = abridge_head_tail(s, USER_HEAD_CHARS, USER_TAIL_CHARS);
                }
            }
        } else if let Some(Value::String(s)) = obj.get_mut("text") {
            *s = abridge_head_tail(s, USER_HEAD_CHARS, USER_TAIL_CHARS);
        }
    }
    cloned
}

fn abridge_head_tail(text: &str, head_chars: usize, tail_chars: usize) -> String {
    if text.len() <= head_chars + tail_chars + 40 {
        return text.to_owned();
    }
    let head = take_utf8_prefix(text, head_chars);
    let tail = take_utf8_suffix(text, tail_chars);
    let omitted = text.len().saturating_sub(head.len() + tail.len());
    format!("{head}\n[... abridged {omitted} chars ...]\n{tail}")
}

fn abridge_value_in_place(value: &mut Value, max_chars: usize, is_tool_result: bool) {
    match value {
        Value::Object(map) => {
            // Replace inline base64 media blocks with a concise marker.
            if matches!(
                map.get("type").and_then(Value::as_str),
                Some("image" | "input_image")
            ) {
                *value = serde_json::json!({
                    "type": "text",
                    "text": "[image omitted by compaction]"
                });
                return;
            }
            if map.contains_key("inlineData") || map.contains_key("inline_data") {
                *value = serde_json::json!({
                    "text": "[image omitted by compaction]"
                });
                return;
            }

            let block_is_tool_result = is_tool_result
                || map.get("type").and_then(Value::as_str) == Some("tool_result")
                || map.contains_key("functionResponse")
                || map
                    .get("type")
                    .and_then(Value::as_str)
                    .is_some_and(crate::adapters::openai_responses::is_responses_output_type);

            for (key, val) in map.iter_mut() {
                match (key.as_str(), val) {
                    ("content" | "output" | "text", Value::String(s)) => {
                        if block_is_tool_result {
                            *s = truncate_tool_result_preserving_failures(s, max_chars);
                        } else if s.len() > max_chars {
                            *s = abridge_head_tail(s, max_chars / 2, max_chars / 3);
                        }
                    }
                    ("content" | "output" | "parts" | "toolResults" | "tool_results", nested) => {
                        abridge_value_in_place(nested, max_chars, block_is_tool_result);
                    }
                    ("functionResponse" | "response" | "message", nested) => {
                        abridge_value_in_place(nested, max_chars, block_is_tool_result);
                    }
                    _ => {}
                }
            }
        }
        Value::Array(items) => {
            for item in items {
                abridge_value_in_place(item, max_chars, is_tool_result);
            }
        }
        _ => {}
    }
}

/// Degrades a mutating-tool atomic group to `drop_result` only: keeps the mutating tool call
/// intact while replacing its paired tool result body with a concise marker.
pub fn degrade_mutating_group_results(messages: &[Value], group_indices: &[usize]) -> Vec<Value> {
    let tool_names: Vec<String> = group_indices
        .iter()
        .flat_map(|&i| extract_tool_names(&messages[i]))
        .collect();
    let label = if tool_names.is_empty() {
        "mutating tool".to_owned()
    } else {
        tool_names.join(", ")
    };
    let marker = format!("[compacted: dropped tool result for {label}]");

    group_indices
        .iter()
        .map(|&idx| {
            let msg = &messages[idx];
            if is_tool_result_message_any(msg) && !is_skill_protected_message(msg) {
                replace_tool_result_body(msg, &marker)
            } else {
                msg.clone()
            }
        })
        .collect()
}

fn replace_tool_result_body(msg: &Value, marker: &str) -> Value {
    let mut cloned = msg.clone();
    if let Some(obj) = cloned.as_object_mut() {
        // OpenAI Chat `role: "tool"`
        if obj.get("role").and_then(Value::as_str) == Some("tool") {
            obj.insert("content".to_owned(), Value::String(marker.to_owned()));
            return cloned;
        }
        // OpenAI Responses `*_call_output`
        if obj
            .get("type")
            .and_then(Value::as_str)
            .is_some_and(crate::adapters::openai_responses::is_responses_output_type)
        {
            obj.insert("output".to_owned(), Value::String(marker.to_owned()));
            return cloned;
        }
        // Anthropic `content[].type == "tool_result"`
        if let Some(Value::Array(blocks)) = obj.get_mut("content") {
            for block in blocks {
                if block.get("type").and_then(Value::as_str) == Some("tool_result")
                    && let Some(bobj) = block.as_object_mut()
                {
                    bobj.insert("content".to_owned(), Value::String(marker.to_owned()));
                }
            }
            return cloned;
        }
        // Gemini `parts[].functionResponse`
        if let Some(Value::Array(parts)) = obj.get_mut("parts") {
            for part in parts {
                if let Some(fr) = part
                    .get_mut("functionResponse")
                    .and_then(Value::as_object_mut)
                {
                    fr.insert(
                        "response".to_owned(),
                        serde_json::json!({ "compacted": marker }),
                    );
                }
            }
            return cloned;
        }
        // Generic / Transcript
        if obj.contains_key("content") {
            obj.insert("content".to_owned(), Value::String(marker.to_owned()));
        } else if obj.contains_key("text") {
            obj.insert("text".to_owned(), Value::String(marker.to_owned()));
        }
    }
    cloned
}

/// Folds consecutive short assistant narration messages into a single concise marker,
/// strictly preserving protected indices, active-skill messages, recent tail messages,
/// tool-call/tool-result messages, errors, URLs, questions, and file paths.
pub fn fold_short_narration(
    messages: Vec<Value>,
    protected_indices: &BTreeSet<usize>,
    preserve_recent: usize,
    max_chars: usize,
) -> Vec<Value> {
    let n = messages.len();
    if n <= 1 {
        return messages;
    }
    let fold_limit = n.saturating_sub(preserve_recent);
    let mut out = Vec::with_capacity(n);
    let mut run_start: Option<usize> = None;
    let mut run_count: usize = 0;
    let mut run_is_gemini = false;

    for (idx, msg) in messages.into_iter().enumerate() {
        let foldable = idx < fold_limit
            && !protected_indices.contains(&idx)
            && is_foldable_short_narration(&msg, max_chars);

        if foldable {
            if run_start.is_none() {
                run_start = Some(idx);
                run_is_gemini = msg.get("role").and_then(Value::as_str) == Some("model")
                    || msg.get("parts").is_some();
            }
            run_count += 1;
        } else {
            if run_count > 0 {
                out.push(make_folded_narration_marker(run_count, run_is_gemini));
                run_start = None;
                run_count = 0;
                run_is_gemini = false;
            }
            out.push(msg);
        }
    }

    if run_count > 0 {
        out.push(make_folded_narration_marker(run_count, run_is_gemini));
    }

    out
}

fn is_foldable_short_narration(msg: &Value, max_chars: usize) -> bool {
    // Never fold protected skill messages, system messages, or tool calls/results.
    if is_skill_protected_message(msg)
        || is_system_message(msg)
        || is_tool_use_message_any(msg)
        || is_tool_result_message_any(msg)
    {
        return false;
    }

    let role = msg.get("role").and_then(Value::as_str).unwrap_or("");
    if role != "assistant" && role != "model" {
        return false;
    }

    let Some(text) = extract_plain_assistant_text(msg) else {
        return false;
    };
    let trimmed = text.trim();
    if trimmed.is_empty() || trimmed.len() > max_chars {
        return false;
    }

    // Preserve errors, PR/HTTP URLs, questions, and edited file paths.
    let lower = trimmed.to_ascii_lowercase();
    !(trimmed.contains('?')
        || lower.contains("http://")
        || lower.contains("https://")
        || lower.contains("error")
        || lower.contains("failed")
        || lower.contains("panic")
        || lower.contains("warning")
        || lower.contains("src/")
        || lower.contains("tests/"))
}

fn extract_plain_assistant_text(msg: &Value) -> Option<String> {
    if let Some(s) = msg.get("content").and_then(Value::as_str) {
        return Some(s.to_owned());
    }
    if let Some(blocks) = msg.get("content").and_then(Value::as_array) {
        if blocks
            .iter()
            .any(|b| b.get("type").and_then(Value::as_str) != Some("text"))
        {
            return None;
        }
        let joined: Vec<&str> = blocks
            .iter()
            .filter_map(|b| b.get("text").and_then(Value::as_str))
            .collect();
        return Some(joined.join("\n"));
    }
    if let Some(parts) = msg.get("parts").and_then(Value::as_array) {
        if parts.iter().any(|p| p.get("text").is_none()) {
            return None;
        }
        let joined: Vec<&str> = parts
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect();
        return Some(joined.join("\n"));
    }
    msg.get("text").and_then(Value::as_str).map(str::to_owned)
}

fn make_folded_narration_marker(count: usize, is_gemini: bool) -> Value {
    let text = format!("[compacted: folded {count} short narration message(s)]");
    if is_gemini {
        serde_json::json!({
            "role": "model",
            "parts": [{ "text": text }]
        })
    } else {
        serde_json::json!({
            "role": "assistant",
            "content": text
        })
    }
}

fn take_utf8_prefix(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn take_utf8_suffix(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut start = s.len().saturating_sub(max_bytes);
    while start < s.len() && !s.is_char_boundary(start) {
        start += 1;
    }
    &s[start..]
}
