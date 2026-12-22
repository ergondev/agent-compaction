use serde_json::Value;

use crate::engine::{CompactionError, WireAdapter};
use crate::hooks::ProviderKind;

use super::{
    DecodedPayload, WireFormat, encode_into_object_field, estimate_overhead_keys,
    estimate_value_tokens,
};

pub(crate) fn is_responses_call_type(ty: &str) -> bool {
    matches!(
        ty,
        "function_call" | "custom_tool_call" | "local_shell_call" | "computer_call" | "mcp_call"
    )
}

pub(crate) fn is_responses_output_type(ty: &str) -> bool {
    matches!(
        ty,
        "function_call_output"
            | "custom_tool_call_output"
            | "local_shell_call_output"
            | "computer_call_output"
            | "mcp_call_output"
    )
}

pub(crate) fn is_responses_item_type(ty: &str) -> bool {
    is_responses_call_type(ty) || is_responses_output_type(ty) || ty == "message"
}

/// Wire-format adapter for OpenAI Responses API (`input[]` with `function_call` and
/// `function_call_output` pairing).
#[derive(Debug, Clone, Copy, Default)]
pub struct OpenAiResponsesAdapter;

impl WireAdapter for OpenAiResponsesAdapter {
    fn provider(&self) -> ProviderKind {
        ProviderKind::Codex
    }

    fn format(&self) -> WireFormat {
        WireFormat::OpenAiResponses
    }

    fn decode_messages(&self, raw: Value) -> Result<Vec<Value>, CompactionError> {
        Ok(self.decode_payload(raw)?.messages)
    }

    fn encode_messages(&self, messages: Vec<Value>) -> Result<Value, CompactionError> {
        Ok(serde_json::json!({ "input": messages }))
    }

    fn decode_payload(&self, raw: Value) -> Result<DecodedPayload, CompactionError> {
        match raw {
            Value::Array(items) => Ok(DecodedPayload {
                format: WireFormat::OpenAiResponses,
                messages: items,
                envelope: Value::Array(Vec::new()),
                overhead_tokens: 0,
            }),
            Value::Object(mut obj) => {
                let messages = match obj.get("input").cloned() {
                    Some(Value::Array(items)) => items,
                    _ => {
                        return Err(CompactionError::WireAdapter(
                            "OpenAI Responses payload must be an array or an object with an 'input' array"
                                .to_owned(),
                        ));
                    }
                };
                let overhead_tokens = estimate_overhead_keys(&obj, &["instructions", "tools"]);
                obj.insert("input".to_owned(), Value::Array(Vec::new()));
                Ok(DecodedPayload {
                    format: WireFormat::OpenAiResponses,
                    messages,
                    envelope: Value::Object(obj),
                    overhead_tokens,
                })
            }
            _ => Err(CompactionError::WireAdapter(
                "OpenAI Responses payload must be a JSON array or object".to_owned(),
            )),
        }
    }

    fn encode_payload(
        &self,
        envelope: Value,
        messages: Vec<Value>,
    ) -> Result<Value, CompactionError> {
        encode_into_object_field(envelope, "input", messages)
    }

    fn estimate_tokens(&self, messages: &[Value]) -> u64 {
        messages.iter().map(estimate_value_tokens).sum()
    }
}
