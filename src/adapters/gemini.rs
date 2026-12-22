use serde_json::Value;

use crate::engine::{CompactionError, WireAdapter};
use crate::hooks::ProviderKind;

use super::{DecodedPayload, WireFormat, estimate_overhead_keys, estimate_value_tokens};

/// Wire-format adapter for Gemini API payloads supporting both top-level `contents[]`
/// and nested `request.contents[]` envelopes with `functionCall`/`functionResponse` pairing.
#[derive(Debug, Clone, Copy, Default)]
pub struct GeminiAdapter;

impl WireAdapter for GeminiAdapter {
    fn provider(&self) -> ProviderKind {
        ProviderKind::Gemini
    }

    fn format(&self) -> WireFormat {
        WireFormat::Gemini
    }

    fn decode_messages(&self, raw: Value) -> Result<Vec<Value>, CompactionError> {
        Ok(self.decode_payload(raw)?.messages)
    }

    fn encode_messages(&self, messages: Vec<Value>) -> Result<Value, CompactionError> {
        Ok(serde_json::json!({ "contents": messages }))
    }

    fn decode_payload(&self, raw: Value) -> Result<DecodedPayload, CompactionError> {
        match raw {
            Value::Array(items) => Ok(DecodedPayload {
                format: WireFormat::Gemini,
                messages: items,
                envelope: Value::Array(Vec::new()),
                overhead_tokens: 0,
            }),
            Value::Object(mut obj) => {
                // Nested `request.contents[]` (Code Assist / wrapped envelope)
                if let Some(Value::Object(req_obj)) = obj.get_mut("request")
                    && let Some(Value::Array(items)) = req_obj.get("contents").cloned()
                {
                    let overhead_tokens = estimate_overhead_keys(
                        req_obj,
                        &["systemInstruction", "system_instruction", "tools"],
                    );
                    req_obj.insert("contents".to_owned(), Value::Array(Vec::new()));
                    return Ok(DecodedPayload {
                        format: WireFormat::Gemini,
                        messages: items,
                        envelope: Value::Object(obj),
                        overhead_tokens,
                    });
                }

                // Top-level `contents[]`
                if let Some(Value::Array(items)) = obj.get("contents").cloned() {
                    let overhead_tokens = estimate_overhead_keys(
                        &obj,
                        &["systemInstruction", "system_instruction", "tools"],
                    );
                    obj.insert("contents".to_owned(), Value::Array(Vec::new()));
                    return Ok(DecodedPayload {
                        format: WireFormat::Gemini,
                        messages: items,
                        envelope: Value::Object(obj),
                        overhead_tokens,
                    });
                }

                Err(CompactionError::WireAdapter(
                    "Gemini payload must be an array or an object with 'contents' or 'request.contents'"
                        .to_owned(),
                ))
            }
            _ => Err(CompactionError::WireAdapter(
                "Gemini payload must be a JSON array or object".to_owned(),
            )),
        }
    }

    fn encode_payload(
        &self,
        mut envelope: Value,
        messages: Vec<Value>,
    ) -> Result<Value, CompactionError> {
        match &mut envelope {
            Value::Array(_) => Ok(Value::Array(messages)),
            Value::Object(obj) => {
                if let Some(Value::Object(req_obj)) = obj.get_mut("request")
                    && req_obj.contains_key("contents")
                {
                    req_obj.insert("contents".to_owned(), Value::Array(messages));
                    return Ok(envelope);
                }
                obj.insert("contents".to_owned(), Value::Array(messages));
                Ok(envelope)
            }
            _ => Err(CompactionError::WireAdapter(
                "cannot encode Gemini contents into non-object/non-array envelope".to_owned(),
            )),
        }
    }

    fn estimate_tokens(&self, messages: &[Value]) -> u64 {
        messages.iter().map(estimate_value_tokens).sum()
    }
}
