use std::collections::{BTreeSet, HashSet};

use serde_json::Value;

use crate::adapters::{
    extract_tool_result_ids_any, extract_tool_use_ids_any, is_system_message,
    is_tool_result_message_any, is_tool_use_message_any,
};
use crate::profiles::{ROLE_CONTRACT_PIN_ID_PREFIX, ReasoningPolicy};
use crate::skills::is_skill_protected_message;

use super::groups::{
    extract_tool_names, is_plain_user_text, message_has_media, text_has_nonzero_exit_code,
    user_message_has_constraint_marker,
};

/// Default character limit when abridging thinking/reasoning blocks under `ReasoningPolicy::Abridge`.
const REASONING_ABRIDGE_CHARS: usize = 200;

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
        || text_has_nonzero_exit_code(&lower)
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
            if let Some(ty) = map.get("type").and_then(Value::as_str) {
                match ty {
                    "image" => {
                        *value = serde_json::json!({
                            "type": "text",
                            "text": "[image omitted by compaction]"
                        });
                        return;
                    }
                    "input_image" => {
                        *value = serde_json::json!({
                            "type": "input_text",
                            "text": "[image omitted by compaction]"
                        });
                        return;
                    }
                    "input_file" => {
                        let note = map
                            .get("filename")
                            .and_then(Value::as_str)
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(|name| format!("[file omitted by compaction: {name}]"))
                            .unwrap_or_else(|| "[file omitted by compaction]".to_owned());
                        *value = serde_json::json!({
                            "type": "input_text",
                            "text": note
                        });
                        return;
                    }
                    _ => {}
                }
            }
            if let Some(note) = classify_gemini_media_part_map(map) {
                let mut replacement = serde_json::json!({
                    "text": note
                });
                if let Some(sig) = map.get("thoughtSignature").cloned() {
                    replacement["thoughtSignature"] = sig;
                }
                if let Some(sig) = map.get("thought_signature").cloned() {
                    replacement["thought_signature"] = sig;
                }
                *value = replacement;
                return;
            }

            let block_is_tool_result = is_tool_result
                || map.get("type").and_then(Value::as_str) == Some("tool_result")
                || map.contains_key("functionResponse")
                || map.contains_key("function_response")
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
                    ("functionResponse" | "function_response", nested) => {
                        abridge_gemini_function_response(nested, max_chars);
                    }
                    ("content" | "output" | "parts" | "toolResults" | "tool_results", nested) => {
                        abridge_value_in_place(nested, max_chars, block_is_tool_result);
                    }
                    ("response" | "message", nested) => {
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

fn is_gemini_inline_data_object(val: &Value) -> bool {
    let Some(obj) = val.as_object() else {
        return false;
    };
    obj.contains_key("mimeType") || obj.contains_key("mime_type") || obj.contains_key("data")
}

fn is_gemini_file_data_object(val: &Value) -> bool {
    let Some(obj) = val.as_object() else {
        return false;
    };
    obj.contains_key("mimeType")
        || obj.contains_key("mime_type")
        || obj.contains_key("fileUri")
        || obj.contains_key("file_uri")
        || obj.contains_key("data")
}

/// Classifies a Gemini `Part` carrying `inlineData`/`inline_data` or `fileData`/`file_data`.
///
/// Strictly requires:
/// 1. No `"type"` key (so OpenAI/Anthropic typed blocks such as `{"type":"input_file","file_data":...}`
///    are never misclassified as Gemini parts), AND
/// 2. The `inlineData`/`inline_data`/`fileData`/`file_data` value is a JSON object containing
///    Gemini media fields (`mimeType`/`mime_type`/`data`/`fileUri`/`file_uri`), so tool response
///    payloads with arbitrary string/non-media `file_data` fields are left intact.
fn classify_gemini_media_part_map(map: &serde_json::Map<String, Value>) -> Option<String> {
    if map.contains_key("type") {
        return None;
    }

    if let Some(inline) = map
        .get("inlineData")
        .or_else(|| map.get("inline_data"))
        .filter(|v| is_gemini_inline_data_object(v))
    {
        let mime = inline
            .get("mimeType")
            .or_else(|| inline.get("mime_type"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        return Some(match mime {
            Some(m) if !m.to_ascii_lowercase().starts_with("image/") => {
                format!("[media omitted by compaction: {m}]")
            }
            _ => "[image omitted by compaction]".to_owned(),
        });
    }

    if let Some(file_data) = map
        .get("fileData")
        .or_else(|| map.get("file_data"))
        .filter(|v| is_gemini_file_data_object(v))
    {
        let mime = file_data
            .get("mimeType")
            .or_else(|| file_data.get("mime_type"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        return Some(match mime {
            Some(m) => format!("[media omitted by compaction: {m}]"),
            None => "[media omitted by compaction]".to_owned(),
        });
    }

    None
}

/// Inspects a single Gemini `FunctionResponsePart` entry and returns `Some(label)` when it is a
/// multimodal entry (`inlineData` / `inline_data` / `fileData` / `file_data` / image block) that
/// should be pruned during compaction.
fn classify_gemini_function_response_media_part(part: &Value) -> Option<String> {
    let map = part.as_object()?;
    if let Some(note) = classify_gemini_media_part_map(map) {
        return Some(note);
    }
    if matches!(
        map.get("type").and_then(Value::as_str),
        Some("image" | "input_image")
    ) {
        return Some("[image omitted by compaction]".to_owned());
    }
    None
}

/// Abridges a Gemini `functionResponse` / `function_response` object in place while strictly
/// preserving the Gemini API schema:
/// - `FunctionResponse.parts[]` (`FunctionResponsePart`) ONLY allows `inlineData`/`inline_data`
///   and `fileData`/`file_data` — NEVER `{"text": "..."}` or bare non-media entries. Multimodal
///   entries pruned from `parts[]` are removed outright, any already-damaged non-media entries
///   (such as `{"text": "..."}` from older compacted transcripts) are stripped and their non-empty
///   text migrated into `response`, and the `parts` key is omitted if the array becomes empty.
/// - `FunctionResponse.response` MUST remain a JSON object (`google.protobuf.Struct`). Any
///   compaction placeholder note for removed multimodal parts is recorded inside `response`.
fn abridge_gemini_function_response(fr: &mut Value, max_chars: usize) {
    let Some(fr_obj) = fr.as_object_mut() else {
        return;
    };

    // 1. Prune multimodal entries and repair any already-damaged entries (e.g. `{"text": ...}` or
    //    objects lacking `inlineData`/`inline_data`/`fileData`/`file_data`) from `parts[]`.
    let mut omitted_labels: Vec<String> = Vec::new();
    let mut migrated_texts: Vec<String> = Vec::new();
    let mut remove_empty_parts = false;
    if let Some(Value::Array(parts)) = fr_obj.get_mut("parts") {
        for part in std::mem::take(parts) {
            if let Some(label) = classify_gemini_function_response_media_part(&part) {
                omitted_labels.push(label);
            } else if let Some(text) = part
                .as_object()
                .and_then(|m| m.get("text"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                migrated_texts.push(text.to_owned());
            }
            // Any other entry lacking `inlineData`/`inline_data`/`fileData`/`file_data` is invalid
            // in Gemini `FunctionResponsePart` and is stripped.
        }
        remove_empty_parts = true;
    }
    if remove_empty_parts {
        fr_obj.remove("parts");
    }

    // 2. Abridge existing `response` content while preserving the protobuf `Struct` (JSON object) invariant.
    if let Some(resp) = fr_obj.get_mut("response") {
        match resp {
            Value::Object(_) => {
                abridge_value_in_place(resp, max_chars, true);
                if !resp.is_object() {
                    let prev = std::mem::replace(resp, Value::Null);
                    *resp = serde_json::json!({ "value": prev });
                }
            }
            Value::String(s) => {
                let truncated = truncate_tool_result_preserving_failures(s, max_chars);
                *resp = serde_json::json!({ "output": truncated });
            }
            Value::Null => {
                *resp = Value::Object(serde_json::Map::new());
            }
            other => {
                let prev = std::mem::replace(other, Value::Null);
                *other = serde_json::json!({ "value": prev });
            }
        }
    }

    // 3. Migrate any recovered text notes from damaged `parts[]` into `response`.
    for text in migrated_texts {
        record_note_in_gemini_response_object(fr_obj, &text);
    }

    // 4. Record a compaction placeholder note inside `response` when multimodal parts were removed.
    if !omitted_labels.is_empty() {
        let note = if omitted_labels.len() == 1 {
            omitted_labels.into_iter().next().unwrap()
        } else {
            format!(
                "[{} media parts omitted by compaction]",
                omitted_labels.len()
            )
        };
        record_note_in_gemini_response_object(fr_obj, &note);
    }
}

fn record_note_in_gemini_response_object(fr_obj: &mut serde_json::Map<String, Value>, note: &str) {
    let resp_entry = fr_obj
        .entry("response".to_owned())
        .or_insert_with(|| Value::Object(serde_json::Map::new()));
    if !resp_entry.is_object() {
        let prev = std::mem::replace(resp_entry, Value::Null);
        *resp_entry = match prev {
            Value::Null => Value::Object(serde_json::Map::new()),
            Value::String(s) => serde_json::json!({ "output": s }),
            other => serde_json::json!({ "value": other }),
        };
    }

    let Some(resp_map) = resp_entry.as_object_mut() else {
        return;
    };

    for field in ["output", "result", "content", "text", "message"] {
        if let Some(Value::String(existing)) = resp_map.get_mut(field) {
            if !existing.contains(note) {
                if existing.trim().is_empty() {
                    *existing = note.to_owned();
                } else {
                    existing.push('\n');
                    existing.push_str(note);
                }
            }
            return;
        }
    }

    if let Some(Value::String(existing)) = resp_map.get_mut("compaction_note") {
        if !existing.contains(note) {
            if existing.trim().is_empty() {
                *existing = note.to_owned();
            } else {
                existing.push('\n');
                existing.push_str(note);
            }
        }
    } else {
        resp_map.insert("compaction_note".to_owned(), Value::String(note.to_owned()));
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
        // Gemini `parts[].functionResponse` / `parts[].function_response`
        if let Some(Value::Array(parts)) = obj.get_mut("parts") {
            for part in parts {
                if let Some(part_obj) = part.as_object_mut() {
                    let fr_key = if part_obj.contains_key("functionResponse") {
                        Some("functionResponse")
                    } else if part_obj.contains_key("function_response") {
                        Some("function_response")
                    } else {
                        None
                    };
                    if let Some(key) = fr_key
                        && let Some(fr) = part_obj.get_mut(key).and_then(Value::as_object_mut)
                    {
                        fr.remove("parts");
                        fr.insert(
                            "response".to_owned(),
                            serde_json::json!({ "compacted": marker }),
                        );
                    }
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
    // Never fold protected skill messages, system messages, thought-signature parts,
    // or tool calls/results.
    if is_skill_protected_message(msg)
        || is_system_message(msg)
        || is_tool_use_message_any(msg)
        || is_tool_result_message_any(msg)
        || message_has_thought_signature(msg)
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

/// Returns true if `msg` is a pinned role-contract message injected by a compaction profile.
pub fn is_role_contract_message(msg: &Value) -> bool {
    msg.get("id")
        .and_then(Value::as_str)
        .is_some_and(|id| id.starts_with(ROLE_CONTRACT_PIN_ID_PREFIX))
        || msg.get("pinned").and_then(Value::as_bool).unwrap_or(false)
            && msg
                .get("content")
                .and_then(Value::as_str)
                .is_some_and(|c| c.contains("ROLE CONTRACT ("))
}

/// Result of `apply_profile_prescore_transform`, pairing surviving messages with their original
/// indices in the input slice so callers can remap hook-protected indices.
#[derive(Debug, Clone)]
pub struct PrescoreTransformOutput {
    pub messages: Vec<Value>,
    pub original_indices: Vec<usize>,
}

/// Applies profile-driven pre-scoring transforms across Anthropic, OpenAI Responses, OpenAI Chat,
/// and Gemini message payloads:
/// - Strips or abridges thinking/reasoning blocks (`thinking`, `redacted_thinking`, `reasoning`,
///   and Gemini `thought: true` parts) according to `reasoning_policy`.
/// - When `strip_chatter` is true, drops low-signal filler/acknowledgement turns and intermediate
///   non-error tool traces when `reasoning_policy` is `StripThinkingAndToolTraces`.
/// - Always preserves final summaries, tool errors (`is_error: true`), pinned role contracts,
///   user messages (stripping only non-error inline tool blocks on mixed user turns), protected
///   skill spans, and tool_use/tool_result pairs straddling `keep_recent_from` or protected turns.
pub fn apply_profile_prescore_transform(
    messages: &[Value],
    reasoning_policy: ReasoningPolicy,
    strip_chatter: bool,
    protected_indices: &BTreeSet<usize>,
    protected_tool_ids: &HashSet<String>,
    preserve_recent: usize,
) -> PrescoreTransformOutput {
    let n = messages.len();
    if reasoning_policy == ReasoningPolicy::Keep && !strip_chatter {
        return PrescoreTransformOutput {
            messages: messages.to_vec(),
            original_indices: (0..n).collect(),
        };
    }

    let strip_tool_traces = reasoning_policy == ReasoningPolicy::StripThinkingAndToolTraces;
    let keep_recent_from = n.saturating_sub(preserve_recent);

    // Collect IDs of tool results carrying errors so we never strip their paired tool calls.
    let mut error_tool_ids: HashSet<String> = HashSet::new();
    // Collect IDs of all tool calls/results referenced by protected messages or messages in the
    // preserved recent window so neither half of a boundary-straddling or hook-protected pair is
    // ever dropped or stripped.
    let mut preserved_tool_ids: HashSet<String> = protected_tool_ids.clone();
    // Track id-less Gemini `functionResponse` messages that immediately follow a signed id-less
    // `functionCall` message so pairing is never broken when the signed call is retained.
    let mut paired_idless_response_indices: HashSet<usize> = HashSet::new();
    for (idx, msg) in messages.iter().enumerate() {
        if message_has_error_flag(msg) {
            error_tool_ids.extend(extract_tool_result_ids_any(msg));
        }
        let msg_is_protected = protected_indices.contains(&idx)
            || is_skill_protected_message(msg)
            || is_role_contract_message(msg)
            || is_system_message(msg)
            || message_references_any_tool_id(msg, protected_tool_ids)
            || message_has_thought_signature(msg);
        if msg_is_protected || idx >= keep_recent_from {
            preserved_tool_ids.extend(extract_tool_use_ids_any(msg));
            preserved_tool_ids.extend(extract_tool_result_ids_any(msg));
        }
        if message_has_thought_signature(msg)
            && (has_idless_gemini_part(msg, "functionCall")
                || has_idless_gemini_part(msg, "function_call"))
            && let Some(next_msg) = messages.get(idx + 1)
            && (has_idless_gemini_part(next_msg, "functionResponse")
                || has_idless_gemini_part(next_msg, "function_response"))
        {
            paired_idless_response_indices.insert(idx + 1);
        }
    }

    // Track the first and last plain user text messages so the root mandate and active user
    // request are never stripped or mutated during prescore transforms.
    let first_plain_user_idx = messages.iter().position(is_plain_user_text);
    let last_plain_user_idx = messages.iter().rposition(is_plain_user_text);

    // Track the last assistant/model text turn so final summaries are always preserved.
    let last_assistant_idx = messages.iter().rposition(|m| {
        matches!(
            m.get("role").and_then(Value::as_str),
            Some("assistant" | "model")
        ) && !is_tool_use_message_any(m)
    });

    let mut out = Vec::with_capacity(n);
    let mut original_indices = Vec::with_capacity(n);
    for (idx, msg) in messages.iter().enumerate() {
        let is_protected_user_request = is_plain_user_text(msg)
            && (first_plain_user_idx == Some(idx)
                || last_plain_user_idx == Some(idx)
                || user_message_has_constraint_marker(msg));
        let is_protected = protected_indices.contains(&idx)
            || paired_idless_response_indices.contains(&idx)
            || is_protected_user_request
            || is_skill_protected_message(msg)
            || is_role_contract_message(msg)
            || is_system_message(msg)
            || message_references_any_tool_id(msg, &preserved_tool_ids);

        if is_protected {
            out.push(msg.clone());
            original_indices.push(idx);
            continue;
        }

        let is_last_assistant = last_assistant_idx == Some(idx);
        let has_error =
            message_has_error_flag(msg) || message_references_any_tool_id(msg, &error_tool_ids);

        // Under StripThinkingAndToolTraces, drop non-error intermediate tool call/result traces
        // outside the preserved recent window. Never drop mixed `role: "user"` messages that also
        // contain non-tool user text; strip only their non-error tool blocks below.
        if strip_tool_traces
            && idx < keep_recent_from
            && !has_error
            && !message_has_thought_signature(msg)
            && (is_tool_use_message_any(msg) || is_tool_result_message_any(msg))
            && !has_non_tool_user_text(msg)
            && !is_last_assistant
        {
            continue;
        }

        // Apply thinking/reasoning policy inside the message.
        let mut transformed = match reasoning_policy {
            ReasoningPolicy::Keep => msg.clone(),
            ReasoningPolicy::Abridge => transform_thinking_in_message(msg, false),
            ReasoningPolicy::StripThinkingAndToolTraces => transform_thinking_in_message(msg, true),
        };

        // If stripping thinking left an assistant/model message completely empty, drop it.
        if reasoning_policy == ReasoningPolicy::StripThinkingAndToolTraces
            && is_empty_assistant_message(&transformed)
        {
            continue;
        }

        // Strip low-signal filler/acknowledgement turns when enabled (never drop recent,
        // user, error, or final summary messages).
        if strip_chatter
            && idx < keep_recent_from
            && !has_error
            && !is_last_assistant
            && !message_has_thought_signature(&transformed)
            && is_low_signal_chatter_message(&transformed)
        {
            continue;
        }

        // Under StripThinkingAndToolTraces, also strip non-error tool_use/tool_result blocks
        // embedded inside mixed content arrays outside the recent tail.
        if strip_tool_traces && idx < keep_recent_from && !has_error {
            strip_inline_tool_trace_blocks(&mut transformed, &preserved_tool_ids);
            if is_empty_assistant_message(&transformed) {
                continue;
            }
        }

        out.push(transformed);
        original_indices.push(idx);
    }

    PrescoreTransformOutput {
        messages: out,
        original_indices,
    }
}

fn gemini_part_has_error(part: &Value) -> bool {
    part.get("functionResponse")
        .or_else(|| part.get("function_response"))
        .and_then(|fr| fr.get("response"))
        .and_then(Value::as_object)
        .is_some_and(|resp| {
            resp.contains_key("error")
                || resp
                    .get("is_error")
                    .and_then(Value::as_bool)
                    .unwrap_or(false)
        })
}

fn has_non_tool_user_text(msg: &Value) -> bool {
    if msg.get("role").and_then(Value::as_str) != Some("user") {
        return false;
    }
    if let Some(s) = msg.get("content").and_then(Value::as_str) {
        return !s.trim().is_empty();
    }
    if let Some(blocks) = msg.get("content").and_then(Value::as_array)
        && blocks.iter().any(|b| {
            b.get("type").and_then(Value::as_str) == Some("text")
                && b.get("text")
                    .and_then(Value::as_str)
                    .is_some_and(|t| !t.trim().is_empty())
        })
    {
        return true;
    }
    if let Some(parts) = msg.get("parts").and_then(Value::as_array)
        && parts.iter().any(|p| {
            p.get("functionCall").is_none()
                && p.get("function_call").is_none()
                && p.get("functionResponse").is_none()
                && p.get("function_response").is_none()
                && !is_thinking_block(p)
                && p.get("text")
                    .and_then(Value::as_str)
                    .is_some_and(|t| !t.trim().is_empty())
        })
    {
        return true;
    }
    false
}

fn tool_block_references_any_id(block: &Value, ids: &HashSet<String>) -> bool {
    if ids.is_empty() {
        return false;
    }
    for key in [
        "id",
        "tool_use_id",
        "tool_call_id",
        "call_id",
        "toolUseId",
        "toolCallId",
    ] {
        if let Some(id) = block.get(key).and_then(Value::as_str)
            && ids.contains(id)
        {
            return true;
        }
    }
    for nested_key in [
        "functionCall",
        "function_call",
        "functionResponse",
        "function_response",
    ] {
        if let Some(id) = block
            .get(nested_key)
            .and_then(|v| v.get("id"))
            .and_then(Value::as_str)
            && ids.contains(id)
        {
            return true;
        }
    }
    false
}

fn message_has_error_flag(msg: &Value) -> bool {
    if msg
        .get("is_error")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        return true;
    }
    if let Some(blocks) = msg.get("content").and_then(Value::as_array)
        && blocks
            .iter()
            .any(|b| b.get("is_error").and_then(Value::as_bool).unwrap_or(false))
    {
        return true;
    }
    if let Some(parts) = msg.get("parts").and_then(Value::as_array)
        && parts.iter().any(gemini_part_has_error)
    {
        return true;
    }
    false
}

fn message_references_any_tool_id(msg: &Value, ids: &HashSet<String>) -> bool {
    if ids.is_empty() {
        return false;
    }
    extract_tool_use_ids_any(msg)
        .into_iter()
        .chain(extract_tool_result_ids_any(msg))
        .any(|id| ids.contains(&id))
}

/// Returns true if a Gemini content part carries a non-empty `thoughtSignature` or
/// `thought_signature` field (required by Gemini/Cloud Code Assist on subsequent turns).
fn has_thought_signature(part: &Value) -> bool {
    for key in ["thoughtSignature", "thought_signature"] {
        if let Some(sig) = part.get(key).and_then(Value::as_str)
            && !sig.trim().is_empty()
        {
            return true;
        }
    }
    false
}

fn message_has_thought_signature(msg: &Value) -> bool {
    msg.get("parts")
        .and_then(Value::as_array)
        .is_some_and(|parts| parts.iter().any(has_thought_signature))
}

fn has_idless_gemini_part(msg: &Value, key: &str) -> bool {
    msg.get("parts")
        .and_then(Value::as_array)
        .is_some_and(|parts| {
            parts.iter().any(|part| {
                part.get(key).is_some_and(|v| {
                    v.get("id")
                        .and_then(Value::as_str)
                        .is_none_or(|id| id.trim().is_empty())
                })
            })
        })
}

fn is_thinking_block(block: &Value) -> bool {
    if let Some(t) = block.get("type").and_then(Value::as_str)
        && matches!(t, "thinking" | "redacted_thinking" | "reasoning")
    {
        return true;
    }
    block
        .get("thought")
        .and_then(Value::as_bool)
        .unwrap_or(false)
}

fn transform_thinking_in_message(msg: &Value, strip: bool) -> Value {
    // OpenAI Responses top-level `type: "reasoning"` item.
    if msg
        .get("type")
        .and_then(Value::as_str)
        .is_some_and(|t| matches!(t, "reasoning" | "thinking" | "redacted_thinking"))
    {
        if strip {
            return serde_json::json!({ "role": "assistant", "content": [] });
        }
        let mut cloned = msg.clone();
        abridge_reasoning_item(&mut cloned);
        return cloned;
    }

    let mut cloned = msg.clone();
    if let Some(obj) = cloned.as_object_mut() {
        if let Some(Value::Array(blocks)) = obj.get_mut("content") {
            let mut next = Vec::with_capacity(blocks.len());
            for mut block in std::mem::take(blocks) {
                if is_thinking_block(&block) {
                    if !strip {
                        abridge_reasoning_item(&mut block);
                        next.push(block);
                    }
                } else {
                    next.push(block);
                }
            }
            *blocks = next;
        }
        if let Some(Value::Array(parts)) = obj.get_mut("parts") {
            let mut next = Vec::with_capacity(parts.len());
            for mut part in std::mem::take(parts) {
                if is_thinking_block(&part) {
                    if has_thought_signature(&part) {
                        // Never drop or mutate Gemini parts carrying thoughtSignature /
                        // thought_signature.
                        next.push(part);
                    } else if !strip {
                        abridge_reasoning_item(&mut part);
                        next.push(part);
                    }
                } else {
                    next.push(part);
                }
            }
            *parts = next;
        }
    }
    cloned
}

fn abridge_reasoning_item(value: &mut Value) {
    if let Some(obj) = value.as_object_mut() {
        for key in ["thinking", "text", "reasoning", "content"] {
            if let Some(Value::String(s)) = obj.get_mut(key) {
                *s = abridge_head_tail(s, REASONING_ABRIDGE_CHARS / 2, REASONING_ABRIDGE_CHARS / 2);
            }
        }
        if let Some(Value::Array(summary)) = obj.get_mut("summary") {
            for item in summary {
                if let Some(Value::String(s)) = item.get_mut("text") {
                    *s = abridge_head_tail(
                        s,
                        REASONING_ABRIDGE_CHARS / 2,
                        REASONING_ABRIDGE_CHARS / 2,
                    );
                }
            }
        }
    }
}

fn strip_inline_tool_trace_blocks(msg: &mut Value, preserved_tool_ids: &HashSet<String>) {
    if let Some(obj) = msg.as_object_mut() {
        if let Some(Value::Array(blocks)) = obj.get_mut("content") {
            blocks.retain(|b| {
                if !matches!(
                    b.get("type").and_then(Value::as_str),
                    Some("tool_use" | "tool_result")
                ) {
                    return true;
                }
                b.get("is_error").and_then(Value::as_bool).unwrap_or(false)
                    || tool_block_references_any_id(b, preserved_tool_ids)
            });
        }
        if let Some(Value::Array(parts)) = obj.get_mut("parts") {
            parts.retain(|p| {
                if has_thought_signature(p) {
                    return true;
                }
                if p.get("functionCall").is_none()
                    && p.get("function_call").is_none()
                    && p.get("functionResponse").is_none()
                    && p.get("function_response").is_none()
                {
                    return true;
                }
                gemini_part_has_error(p) || tool_block_references_any_id(p, preserved_tool_ids)
            });
        }
    }
}

fn is_empty_assistant_message(msg: &Value) -> bool {
    let role = msg.get("role").and_then(Value::as_str).unwrap_or("");
    if role != "assistant" && role != "model" {
        return false;
    }
    if let Some(blocks) = msg.get("content").and_then(Value::as_array) {
        return blocks.is_empty();
    }
    if let Some(parts) = msg.get("parts").and_then(Value::as_array) {
        return parts.is_empty();
    }
    if let Some(s) = msg.get("content").and_then(Value::as_str) {
        return s.trim().is_empty();
    }
    false
}

fn is_low_signal_chatter_message(msg: &Value) -> bool {
    let role = msg.get("role").and_then(Value::as_str).unwrap_or("");
    if role != "assistant" && role != "model" {
        return false;
    }
    let Some(text) = extract_plain_assistant_text(msg) else {
        return false;
    };
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return true;
    }
    let lower = trimmed.to_ascii_lowercase();
    // Preserve errors, URLs, PR references, questions, and file paths.
    if trimmed.contains('?')
        || lower.contains("http://")
        || lower.contains("https://")
        || lower.contains("error")
        || lower.contains("failed")
        || lower.contains("panic")
        || lower.contains("summary")
        || lower.contains("src/")
        || lower.contains("tests/")
    {
        return false;
    }
    // Common short filler/acknowledgement/narration turns.
    trimmed.len() <= 160
        && (matches!(
            lower.trim_end_matches(['.', '!']),
            "ok" | "okay"
                | "got it"
                | "sure"
                | "understood"
                | "acknowledged"
                | "sounds good"
                | "done"
                | "on it"
                | "working on it"
                | "checking"
                | "let me check"
                | "one moment"
        ) || lower.starts_with("let me ")
            || lower.starts_with("i'll check ")
            || lower.starts_with("i will check ")
            || lower.starts_with("checking ")
            || lower.starts_with("looking at ")
            || lower.starts_with("now let's ")
            || lower.starts_with("next, i'll "))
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

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_gemini_messages_with_signatures() -> Vec<Value> {
        let long_thought = "reasoning step ".repeat(40);
        vec![
            serde_json::json!({
                "role": "user",
                "parts": [{ "text": "Inspect the build failure" }]
            }),
            serde_json::json!({
                "role": "model",
                "parts": [
                    {
                        "thought": true,
                        "text": long_thought,
                        "thoughtSignature": "sig-camel-thought-1"
                    },
                    {
                        "thought": true,
                        "text": long_thought,
                        "thought_signature": "sig-snake-thought-2"
                    },
                    {
                        "thought": true,
                        "text": long_thought
                    },
                    {
                        "text": "Checking now."
                    }
                ]
            }),
            serde_json::json!({
                "role": "model",
                "parts": [
                    {
                        "functionCall": {
                            "id": "call-1",
                            "name": "read_file",
                            "args": { "path": "Cargo.toml" }
                        },
                        "thoughtSignature": "sig-camel-fn-1"
                    }
                ]
            }),
            serde_json::json!({
                "role": "user",
                "parts": [
                    {
                        "functionResponse": {
                            "id": "call-1",
                            "name": "read_file",
                            "response": { "output": "ok" }
                        }
                    }
                ]
            }),
            serde_json::json!({
                "role": "model",
                "parts": [{ "text": "Build looks good." }]
            }),
        ]
    }

    #[test]
    fn prescore_transform_preserves_thought_signatures_under_strip_and_abridge() {
        let messages = sample_gemini_messages_with_signatures();
        let protected = BTreeSet::new();
        let protected_tools = HashSet::new();

        for policy in [
            ReasoningPolicy::Keep,
            ReasoningPolicy::Abridge,
            ReasoningPolicy::StripThinkingAndToolTraces,
        ] {
            let out = apply_profile_prescore_transform(
                &messages,
                policy,
                true,
                &protected,
                &protected_tools,
                1,
            );
            let encoded = serde_json::to_string(&out.messages).unwrap();
            assert!(
                encoded.contains("sig-camel-thought-1"),
                "missing camelCase thoughtSignature under {policy:?}"
            );
            assert!(
                encoded.contains("sig-snake-thought-2"),
                "missing snake_case thought_signature under {policy:?}"
            );
            assert!(
                encoded.contains("sig-camel-fn-1"),
                "missing functionCall thoughtSignature under {policy:?}"
            );
            assert!(
                encoded.contains("\"functionCall\"") && encoded.contains("\"functionResponse\""),
                "functionCall/functionResponse pair must stay intact under {policy:?}"
            );
        }

        // Unsigned thinking part is stripped under StripThinkingAndToolTraces.
        let stripped = apply_profile_prescore_transform(
            &messages,
            ReasoningPolicy::StripThinkingAndToolTraces,
            true,
            &protected,
            &protected_tools,
            1,
        );
        let model_parts = stripped.messages[1]["parts"].as_array().unwrap();
        assert_eq!(model_parts.len(), 3);
        assert!(
            model_parts
                .iter()
                .all(|p| p.get("thought") != Some(&Value::Bool(true)) || has_thought_signature(p))
        );

        // Under Abridge, signed thinking part text is preserved verbatim while unsigned thinking
        // part text is abridged.
        let abridged = apply_profile_prescore_transform(
            &messages,
            ReasoningPolicy::Abridge,
            false,
            &protected,
            &protected_tools,
            1,
        );
        let original_thought_text = messages[1]["parts"][0]["text"].as_str().unwrap();
        let abridged_camel = &abridged.messages[1]["parts"][0];
        assert_eq!(abridged_camel["thoughtSignature"], "sig-camel-thought-1");
        assert_eq!(
            abridged_camel["text"].as_str().unwrap(),
            original_thought_text
        );
        let abridged_snake = &abridged.messages[1]["parts"][1];
        assert_eq!(abridged_snake["thought_signature"], "sig-snake-thought-2");
        assert_eq!(
            abridged_snake["text"].as_str().unwrap(),
            original_thought_text
        );
        let abridged_unsigned = &abridged.messages[1]["parts"][2];
        assert!(
            abridged_unsigned["text"]
                .as_str()
                .unwrap()
                .contains("[... abridged")
        );
    }

    #[test]
    fn prescore_transform_preserves_signed_idless_function_call_and_response() {
        let messages = vec![
            serde_json::json!({
                "role": "user",
                "parts": [{ "text": "Inspect Cargo.toml" }]
            }),
            serde_json::json!({
                "role": "model",
                "parts": [
                    {
                        "functionCall": {
                            "name": "read_file",
                            "args": { "path": "Cargo.toml" }
                        },
                        "thoughtSignature": "sig-idless-fn-1"
                    }
                ]
            }),
            serde_json::json!({
                "role": "user",
                "parts": [
                    {
                        "functionResponse": {
                            "name": "read_file",
                            "response": { "output": "ok" }
                        }
                    }
                ]
            }),
            serde_json::json!({
                "role": "model",
                "parts": [{ "text": "Done checking." }]
            }),
        ];
        let out = apply_profile_prescore_transform(
            &messages,
            ReasoningPolicy::StripThinkingAndToolTraces,
            true,
            &BTreeSet::new(),
            &HashSet::new(),
            1,
        );
        let encoded = serde_json::to_string(&out.messages).unwrap();
        assert!(
            encoded.contains("sig-idless-fn-1"),
            "signed id-less functionCall must be preserved"
        );
        assert!(
            encoded.contains("\"functionCall\"") && encoded.contains("\"functionResponse\""),
            "signed id-less functionCall and its paired id-less functionResponse must both survive"
        );
    }

    #[test]
    fn fold_short_narration_skips_messages_with_thought_signature() {
        let messages = vec![
            serde_json::json!({
                "role": "model",
                "parts": [{ "text": "Step one.", "thoughtSignature": "sig-keep-narration" }]
            }),
            serde_json::json!({
                "role": "model",
                "parts": [{ "text": "Step two." }]
            }),
            serde_json::json!({
                "role": "user",
                "parts": [{ "text": "Continue" }]
            }),
        ];
        let folded = fold_short_narration(messages, &BTreeSet::new(), 1, 200);
        let encoded = serde_json::to_string(&folded).unwrap();
        assert!(encoded.contains("sig-keep-narration"));
    }

    fn assert_no_text_in_function_response_parts(value: &Value) {
        match value {
            Value::Object(map) => {
                for key in ["function_response", "functionResponse"] {
                    if let Some(fr) = map.get(key) {
                        if let Some(resp) = fr.get("response") {
                            assert!(
                                resp.is_object(),
                                "{key}.response must remain a JSON object (Struct), got: {resp}"
                            );
                        }
                        if let Some(fr_parts) = fr.get("parts") {
                            let arr = fr_parts.as_array().expect("function_response.parts array");
                            assert!(
                                !arr.is_empty(),
                                "{key}.parts must be omitted when empty, got: {fr}"
                            );
                            for entry in arr {
                                assert!(
                                    entry.get("text").is_none(),
                                    "{key}.parts[] must NEVER contain a 'text' key: {fr}"
                                );
                            }
                        }
                    }
                }
                for v in map.values() {
                    assert_no_text_in_function_response_parts(v);
                }
            }
            Value::Array(items) => {
                for item in items {
                    assert_no_text_in_function_response_parts(item);
                }
            }
            _ => {}
        }
    }

    #[test]
    fn abridge_gemini_snake_case_function_response_parts_omits_empty_parts_and_records_note() {
        let msg = serde_json::json!({
            "role": "user",
            "parts": [
                {
                    "function_response": {
                        "id": "call-img-1",
                        "name": "read_file",
                        "response": { "output": "Loaded screenshot.png" },
                        "parts": [
                            {
                                "inline_data": {
                                    "mime_type": "image/png",
                                    "data": "A".repeat(4096)
                                }
                            }
                        ]
                    }
                }
            ]
        });

        let abridged = abridge_message(&msg, 300);
        assert_no_text_in_function_response_parts(&abridged);

        let fr = &abridged["parts"][0]["function_response"];
        assert!(
            fr.get("parts").is_none(),
            "empty function_response.parts must be omitted completely: {fr}"
        );
        let resp = fr["response"].as_object().expect("response must be object");
        let output = resp["output"].as_str().expect("output string");
        assert!(output.contains("Loaded screenshot.png"));
        assert!(output.contains("[image omitted by compaction]"));
    }

    #[test]
    fn abridge_gemini_snake_case_function_response_file_data_and_mixed_parts() {
        // Single file_data part -> parts key omitted, note added to response object without string output field.
        let file_data_msg = serde_json::json!({
            "role": "user",
            "parts": [
                {
                    "function_response": {
                        "id": "call-file-1",
                        "name": "fetch_document",
                        "response": { "ok": true, "bytes": 1024 },
                        "parts": [
                            {
                                "file_data": {
                                    "mime_type": "application/pdf",
                                    "file_uri": "gs://bucket/doc.pdf"
                                }
                            }
                        ]
                    }
                }
            ]
        });
        let abridged_file = abridge_message(&file_data_msg, 300);
        assert_no_text_in_function_response_parts(&abridged_file);
        let fr = &abridged_file["parts"][0]["function_response"];
        assert!(fr.get("parts").is_none());
        assert_eq!(fr["response"]["ok"], serde_json::json!(true));
        assert_eq!(fr["response"]["bytes"], serde_json::json!(1024));
        assert_eq!(
            fr["response"]["compaction_note"],
            serde_json::json!("[media omitted by compaction: application/pdf]")
        );

        // Mixed parts containing a media entry and an invalid bare metadata entry (no
        // inlineData/fileData) -> both stripped so `parts` is omitted and note recorded in response.
        let mixed_msg = serde_json::json!({
            "role": "user",
            "parts": [
                {
                    "function_response": {
                        "id": "call-mixed-1",
                        "name": "inspect_artifact",
                        "response": {},
                        "parts": [
                            {
                                "inline_data": {
                                    "mime_type": "image/jpeg",
                                    "data": "B".repeat(2048)
                                }
                            },
                            {
                                "video_metadata": {
                                    "fps": 1
                                }
                            }
                        ]
                    }
                }
            ]
        });
        let abridged_mixed = abridge_message(&mixed_msg, 300);
        assert_no_text_in_function_response_parts(&abridged_mixed);
        let fr_mixed = &abridged_mixed["parts"][0]["function_response"];
        assert!(
            fr_mixed.get("parts").is_none(),
            "invalid non-media entries in function_response.parts must be stripped and empty parts omitted: {fr_mixed}"
        );
        assert_eq!(
            fr_mixed["response"]["compaction_note"],
            serde_json::json!("[image omitted by compaction]")
        );
    }

    #[test]
    fn abridge_gemini_function_response_repairs_already_damaged_text_parts() {
        let damaged = serde_json::json!({
            "role": "user",
            "parts": [
                {
                    "function_response": {
                        "id": "call-damaged-1",
                        "name": "read_file",
                        "response": { "output": "Loaded screenshot.png" },
                        "parts": [
                            { "text": "[image omitted by compaction]" },
                            { "text": "legacy note from older transcript" }
                        ]
                    }
                }
            ]
        });

        let repaired = abridge_message(&damaged, 300);
        assert_no_text_in_function_response_parts(&repaired);

        let fr = &repaired["parts"][0]["function_response"];
        assert!(
            fr.get("parts").is_none(),
            "repaired function_response must omit parts: {fr}"
        );
        let output = fr["response"]["output"].as_str().expect("output string");
        assert!(output.contains("Loaded screenshot.png"));
        assert!(output.contains("[image omitted by compaction]"));
        assert!(output.contains("legacy note from older transcript"));
    }

    #[test]
    fn abridge_tool_response_with_plain_file_data_string_preserves_sibling_fields() {
        let msg = serde_json::json!({
            "role": "user",
            "parts": [
                {
                    "function_response": {
                        "id": "call-plain-fd",
                        "name": "read_blob",
                        "response": {
                            "file_data": "abc",
                            "path": "p",
                            "output": "important"
                        }
                    }
                }
            ]
        });

        let abridged = abridge_message(&msg, 300);
        let resp = &abridged["parts"][0]["function_response"]["response"];
        assert_eq!(resp["file_data"], serde_json::json!("abc"));
        assert_eq!(resp["path"], serde_json::json!("p"));
        assert_eq!(resp["output"], serde_json::json!("important"));
    }

    #[test]
    fn abridge_openai_responses_function_call_output_preserves_valid_typed_items() {
        let msg = serde_json::json!({
            "type": "function_call_output",
            "call_id": "fc_media_1",
            "output": [
                { "type": "input_text", "text": "Attached report and screenshot" },
                { "type": "input_file", "filename": "r.pdf", "file_data": "JVBERi0xLjQK..." },
                { "type": "input_image", "image_url": "data:image/png;base64,AAAA" }
            ]
        });

        let abridged = abridge_message(&msg, 300);
        let items = abridged["output"].as_array().expect("output array");
        assert_eq!(items.len(), 3);
        for item in items {
            assert_eq!(
                item.get("type").and_then(Value::as_str),
                Some("input_text"),
                "every OpenAI Responses function_call_output item must retain a valid type: {item}"
            );
        }
        assert_eq!(items[0]["text"], "Attached report and screenshot");
        assert_eq!(items[1]["text"], "[file omitted by compaction: r.pdf]");
        assert_eq!(items[2]["text"], "[image omitted by compaction]");
    }

    #[test]
    fn abridge_gemini_camel_case_function_response_inline_and_file_data() {
        let msg = serde_json::json!({
            "role": "user",
            "parts": [
                {
                    "functionResponse": {
                        "id": "call-camel-1",
                        "name": "capture_view",
                        "response": { "result": "Captured 2 attachments" },
                        "parts": [
                            {
                                "inlineData": {
                                    "mimeType": "image/png",
                                    "data": "C".repeat(4096)
                                }
                            },
                            {
                                "fileData": {
                                    "mimeType": "video/mp4",
                                    "fileUri": "https://generativelanguage.googleapis.com/v1beta/files/abc"
                                }
                            }
                        ]
                    }
                }
            ]
        });

        let abridged = abridge_message(&msg, 300);
        assert_no_text_in_function_response_parts(&abridged);

        let fr = &abridged["parts"][0]["functionResponse"];
        assert!(
            fr.get("parts").is_none(),
            "empty functionResponse.parts must be omitted: {fr}"
        );
        let resp = fr["response"].as_object().expect("response must be object");
        let result = resp["result"].as_str().expect("result string");
        assert!(result.contains("Captured 2 attachments"));
        assert!(result.contains("[2 media parts omitted by compaction]"));
    }

    #[test]
    fn abridge_top_level_gemini_parts_inline_data_still_replaces_with_text_part() {
        let model_msg = serde_json::json!({
            "role": "model",
            "parts": [
                {
                    "inlineData": {
                        "mimeType": "image/png",
                        "data": "D".repeat(4096)
                    },
                    "thoughtSignature": "sig-img-1"
                },
                {
                    "inline_data": {
                        "mime_type": "image/webp",
                        "data": "E".repeat(4096)
                    },
                    "thought_signature": "sig-img-2"
                }
            ]
        });

        let abridged = abridge_message(&model_msg, 300);
        assert_no_text_in_function_response_parts(&abridged);

        let parts = abridged["parts"].as_array().expect("top-level parts");
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0]["text"], "[image omitted by compaction]");
        assert_eq!(parts[0]["thoughtSignature"], "sig-img-1");
        assert!(parts[0].get("inlineData").is_none());

        assert_eq!(parts[1]["text"], "[image omitted by compaction]");
        assert_eq!(parts[1]["thought_signature"], "sig-img-2");
        assert!(parts[1].get("inline_data").is_none());
    }

    #[test]
    fn degrade_mutating_group_results_strips_function_response_parts_for_both_casings() {
        let messages = vec![
            serde_json::json!({
                "role": "model",
                "parts": [
                    {
                        "function_call": {
                            "id": "mut-1",
                            "name": "write_file",
                            "args": { "path": "screenshot.png" }
                        }
                    }
                ]
            }),
            serde_json::json!({
                "role": "user",
                "parts": [
                    {
                        "function_response": {
                            "id": "mut-1",
                            "name": "write_file",
                            "response": { "output": "wrote screenshot" },
                            "parts": [
                                {
                                    "inline_data": {
                                        "mime_type": "image/png",
                                        "data": "F".repeat(4096)
                                    }
                                }
                            ]
                        }
                    }
                ]
            }),
        ];

        let degraded = degrade_mutating_group_results(&messages, &[0, 1]);
        assert_eq!(degraded.len(), 2);
        assert_no_text_in_function_response_parts(&degraded[1]);

        let fr = &degraded[1]["parts"][0]["function_response"];
        assert!(
            fr.get("parts").is_none(),
            "degraded function_response must omit parts: {fr}"
        );
        assert!(
            fr["response"].is_object(),
            "degraded function_response.response must remain a JSON object"
        );
        assert!(
            fr["response"]["compacted"]
                .as_str()
                .unwrap()
                .contains("write_file")
        );
    }
}
