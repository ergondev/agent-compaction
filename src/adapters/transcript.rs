use std::collections::{HashMap, HashSet};

use serde_json::Value;

use crate::engine::{CompactionError, WireAdapter};
use crate::hooks::ProviderKind;

use super::{DecodedPayload, WireFormat, encode_into_object_field, estimate_value_tokens};

/// Wire-format adapter for Claude Code / JSONL transcript formats (`Message[]` preserving
/// `uuid` / `parentUuid` chains and arbitrary entry metadata).
#[derive(Debug, Clone, Copy, Default)]
pub struct TranscriptAdapter;

impl TranscriptAdapter {
    /// Parses newline-delimited JSON (JSONL) transcript text into a message list.
    pub fn decode_jsonl(text: &str) -> Result<Vec<Value>, CompactionError> {
        let mut messages = Vec::new();
        for (line_idx, line) in text.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let value: Value = serde_json::from_str(trimmed).map_err(|e| {
                CompactionError::WireAdapter(format!(
                    "invalid JSONL transcript line {}: {e}",
                    line_idx + 1
                ))
            })?;
            messages.push(value);
        }
        Ok(messages)
    }

    /// Serializes transcript entries back to newline-delimited JSON (JSONL).
    pub fn encode_jsonl(messages: &[Value]) -> Result<String, CompactionError> {
        let mut lines = Vec::with_capacity(messages.len());
        for msg in messages {
            let line = serde_json::to_string(msg)
                .map_err(|e| CompactionError::WireAdapter(e.to_string()))?;
            lines.push(line);
        }
        Ok(lines.join("\n"))
    }

    /// Repairs `parentUuid` links after compaction drops intermediate transcript entries.
    ///
    /// If a retained message's `parentUuid` was dropped, walks the original chain until the
    /// nearest surviving ancestor is found (or sets `parentUuid` to `null` if none survived).
    pub fn repair_parent_uuid_chain(original: &[Value], compacted: &mut [Value]) {
        let mut parent_of: HashMap<String, Option<String>> = HashMap::new();
        for msg in original {
            if let Some(uuid) = msg.get("uuid").and_then(Value::as_str) {
                let parent = msg
                    .get("parentUuid")
                    .and_then(Value::as_str)
                    .map(str::to_owned);
                parent_of.insert(uuid.to_owned(), parent);
            }
        }

        let surviving: HashSet<String> = compacted
            .iter()
            .filter_map(|m| m.get("uuid").and_then(Value::as_str).map(str::to_owned))
            .collect();

        for msg in compacted.iter_mut() {
            let Some(obj) = msg.as_object_mut() else {
                continue;
            };
            let Some(current_parent) = obj
                .get("parentUuid")
                .and_then(Value::as_str)
                .map(str::to_owned)
            else {
                continue;
            };

            if surviving.contains(&current_parent) {
                continue;
            }

            // Walk ancestors until we find a surviving UUID or reach root.
            let mut cursor = Some(current_parent);
            let mut visited = HashSet::new();
            let mut resolved: Option<String> = None;
            while let Some(id) = cursor {
                if !visited.insert(id.clone()) {
                    break;
                }
                if surviving.contains(&id) {
                    resolved = Some(id);
                    break;
                }
                cursor = parent_of.get(&id).cloned().flatten();
            }

            match resolved {
                Some(new_parent) => {
                    obj.insert("parentUuid".to_owned(), Value::String(new_parent));
                }
                None => {
                    obj.insert("parentUuid".to_owned(), Value::Null);
                }
            }
        }
    }
}

impl WireAdapter for TranscriptAdapter {
    fn provider(&self) -> ProviderKind {
        ProviderKind::Claude
    }

    fn format(&self) -> WireFormat {
        WireFormat::Transcript
    }

    fn decode_messages(&self, raw: Value) -> Result<Vec<Value>, CompactionError> {
        Ok(self.decode_payload(raw)?.messages)
    }

    fn encode_messages(&self, messages: Vec<Value>) -> Result<Value, CompactionError> {
        Ok(Value::Array(messages))
    }

    fn decode_payload(&self, raw: Value) -> Result<DecodedPayload, CompactionError> {
        match raw {
            Value::Array(items) => Ok(DecodedPayload {
                format: WireFormat::Transcript,
                messages: items,
                envelope: Value::Array(Vec::new()),
                overhead_tokens: 0,
            }),
            Value::Object(mut obj) => {
                let messages = match obj.get("messages").cloned() {
                    Some(Value::Array(items)) => items,
                    _ => {
                        return Err(CompactionError::WireAdapter(
                            "Transcript payload must be a JSON array or object with 'messages'"
                                .to_owned(),
                        ));
                    }
                };
                obj.insert("messages".to_owned(), Value::Array(Vec::new()));
                Ok(DecodedPayload {
                    format: WireFormat::Transcript,
                    messages,
                    envelope: Value::Object(obj),
                    overhead_tokens: 0,
                })
            }
            _ => Err(CompactionError::WireAdapter(
                "Transcript payload must be a JSON array or object".to_owned(),
            )),
        }
    }

    fn encode_payload(
        &self,
        envelope: Value,
        messages: Vec<Value>,
    ) -> Result<Value, CompactionError> {
        encode_into_object_field(envelope, "messages", messages)
    }

    fn estimate_tokens(&self, messages: &[Value]) -> u64 {
        messages.iter().map(estimate_value_tokens).sum()
    }
}
