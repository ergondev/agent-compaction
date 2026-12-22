use serde_json::Value;

use crate::engine::{CompactionError, WireAdapter};
use crate::hooks::ProviderKind;

use super::{
    DecodedPayload, WireFormat, encode_into_object_field, estimate_overhead_keys,
    estimate_value_tokens,
};

/// Wire-format adapter for OpenAI Chat Completions (`messages[]` with `tool_calls` and
/// `role: "tool"` pairing).
#[derive(Debug, Clone, Copy, Default)]
pub struct OpenAiChatAdapter;

impl WireAdapter for OpenAiChatAdapter {
    fn provider(&self) -> ProviderKind {
        ProviderKind::Codex
    }

    fn format(&self) -> WireFormat {
        WireFormat::OpenAiChat
    }

    fn decode_messages(&self, raw: Value) -> Result<Vec<Value>, CompactionError> {
        Ok(self.decode_payload(raw)?.messages)
    }

    fn encode_messages(&self, messages: Vec<Value>) -> Result<Value, CompactionError> {
        Ok(serde_json::json!({ "messages": messages }))
    }

    fn decode_payload(&self, raw: Value) -> Result<DecodedPayload, CompactionError> {
        match raw {
            Value::Array(items) => Ok(DecodedPayload {
                format: WireFormat::OpenAiChat,
                messages: items,
                envelope: Value::Array(Vec::new()),
                overhead_tokens: 0,
            }),
            Value::Object(mut obj) => {
                let messages = match obj.get("messages").cloned() {
                    Some(Value::Array(items)) => items,
                    _ => {
                        return Err(CompactionError::WireAdapter(
                            "OpenAI Chat payload must be an array or an object with a 'messages' array"
                                .to_owned(),
                        ));
                    }
                };
                let overhead_tokens = estimate_overhead_keys(&obj, &["tools", "functions"]);
                obj.insert("messages".to_owned(), Value::Array(Vec::new()));
                Ok(DecodedPayload {
                    format: WireFormat::OpenAiChat,
                    messages,
                    envelope: Value::Object(obj),
                    overhead_tokens,
                })
            }
            _ => Err(CompactionError::WireAdapter(
                "OpenAI Chat payload must be a JSON array or object".to_owned(),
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
