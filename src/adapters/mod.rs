pub mod anthropic;
pub mod gemini;
pub mod openai_chat;
pub mod openai_responses;
pub mod transcript;

use std::fmt;
use std::str::FromStr;

use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::engine::{CompactionError, GenericWireAdapter, WireAdapter};
use crate::hooks::ProviderKind;
use crate::skills::estimate_tokens_str;

pub use anthropic::AnthropicAdapter;
pub use gemini::GeminiAdapter;
pub use openai_chat::OpenAiChatAdapter;
pub use openai_responses::OpenAiResponsesAdapter;
pub use transcript::TranscriptAdapter;

/// Flat estimated token budget assigned to inline base64 images/documents.
pub const IMAGE_EST_TOKENS: u64 = 1_600;

/// Supported wire formats for payload decoding, auto-detection, and lossless re-encoding.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum WireFormat {
    #[default]
    Auto,
    Anthropic,
    #[serde(alias = "openai_chat")]
    #[value(name = "openai-chat", alias = "openai_chat")]
    OpenAiChat,
    #[serde(alias = "openai_responses")]
    #[value(name = "openai-responses", alias = "openai_responses")]
    OpenAiResponses,
    Gemini,
    Transcript,
    Generic,
}

impl WireFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Anthropic => "anthropic",
            Self::OpenAiChat => "openai-chat",
            Self::OpenAiResponses => "openai-responses",
            Self::Gemini => "gemini",
            Self::Transcript => "transcript",
            Self::Generic => "generic",
        }
    }

    pub fn default_provider(self) -> ProviderKind {
        match self {
            Self::Anthropic | Self::Transcript => ProviderKind::Claude,
            Self::OpenAiChat | Self::OpenAiResponses => ProviderKind::Codex,
            Self::Gemini => ProviderKind::Gemini,
            Self::Auto | Self::Generic => ProviderKind::Generic,
        }
    }
}

impl fmt::Display for WireFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for WireFormat {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "anthropic" | "claude" => Ok(Self::Anthropic),
            "openai-chat" | "openai_chat" | "chat" => Ok(Self::OpenAiChat),
            "openai-responses" | "openai_responses" | "responses" => Ok(Self::OpenAiResponses),
            "gemini" => Ok(Self::Gemini),
            "transcript" | "jsonl" => Ok(Self::Transcript),
            "generic" => Ok(Self::Generic),
            other => Err(format!("unknown wire format: {other}")),
        }
    }
}

/// Decoded wire payload preserving the outer envelope for lossless round-trip encoding.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedPayload {
    pub format: WireFormat,
    pub messages: Vec<Value>,
    pub envelope: Value,
    pub overhead_tokens: u64,
}

/// Auto-detects the wire format of an arbitrary JSON payload.
pub fn detect_format(payload: &Value) -> WireFormat {
    match payload {
        Value::Object(obj) => {
            // Gemini nested request.contents or top-level contents
            if obj
                .get("request")
                .and_then(|r| r.get("contents"))
                .and_then(Value::as_array)
                .is_some()
                || obj.get("contents").and_then(Value::as_array).is_some()
            {
                return WireFormat::Gemini;
            }

            // OpenAI Responses API (`input` array)
            if obj.get("input").and_then(Value::as_array).is_some() {
                return WireFormat::OpenAiResponses;
            }

            if let Some(messages) = obj.get("messages").and_then(Value::as_array) {
                return detect_messages_array_format(Some(obj), messages);
            }

            WireFormat::Generic
        }
        Value::Array(items) => detect_messages_array_format(None, items),
        _ => WireFormat::Generic,
    }
}

fn detect_messages_array_format(
    outer: Option<&Map<String, Value>>,
    messages: &[Value],
) -> WireFormat {
    // Check transcript markers first (uuid/parentUuid or toolUses/toolResults)
    if messages.iter().any(|m| {
        m.get("uuid").is_some()
            || m.get("parentUuid").is_some()
            || m.get("toolUses").is_some()
            || m.get("toolResults").is_some()
    }) {
        return WireFormat::Transcript;
    }

    // Check Gemini array items (`parts`)
    if messages
        .iter()
        .any(|m| m.get("parts").and_then(Value::as_array).is_some())
    {
        return WireFormat::Gemini;
    }

    // Check OpenAI Responses array items
    if messages.iter().any(|m| {
        m.get("type")
            .and_then(Value::as_str)
            .is_some_and(openai_responses::is_responses_item_type)
    }) {
        return WireFormat::OpenAiResponses;
    }

    // Check Anthropic content blocks or Anthropic-specific envelope fields
    let has_anthropic_blocks = messages.iter().any(|m| {
        m.get("content")
            .and_then(Value::as_array)
            .is_some_and(|blocks| {
                blocks.iter().any(|b| {
                    matches!(
                        b.get("type").and_then(Value::as_str),
                        Some(
                            "tool_use"
                                | "tool_result"
                                | "thinking"
                                | "redacted_thinking"
                                | "document"
                        )
                    ) || (b.get("type").and_then(Value::as_str) == Some("image")
                        && b.get("source").is_some())
                })
            })
    });
    if has_anthropic_blocks {
        return WireFormat::Anthropic;
    }

    if let Some(obj) = outer
        && (obj.contains_key("anthropic_version")
            || (obj.contains_key("system") && obj.contains_key("max_tokens")))
    {
        return WireFormat::Anthropic;
    }

    // Check OpenAI Chat markers
    let has_openai_chat = messages.iter().any(|m| {
        m.get("tool_calls").is_some()
            || m.get("tool_call_id").is_some()
            || matches!(
                m.get("role").and_then(Value::as_str),
                Some("tool" | "developer")
            )
    });
    if has_openai_chat {
        return WireFormat::OpenAiChat;
    }

    if outer.is_some() {
        return WireFormat::OpenAiChat;
    }

    WireFormat::Generic
}

/// Auto-detects and returns the matching `WireAdapter` for a JSON payload.
pub fn detect_adapter(payload: &Value) -> Box<dyn WireAdapter> {
    let format = detect_format(payload);
    adapter_for_format(format, format.default_provider())
}

/// Constructs a `WireAdapter` for an explicit `WireFormat` (resolving `Auto` via `payload` if needed).
pub fn adapter_for_format(format: WireFormat, provider: ProviderKind) -> Box<dyn WireAdapter> {
    match format {
        WireFormat::Anthropic => Box::new(AnthropicAdapter),
        WireFormat::OpenAiChat => Box::new(OpenAiChatAdapter),
        WireFormat::OpenAiResponses => Box::new(OpenAiResponsesAdapter),
        WireFormat::Gemini => Box::new(GeminiAdapter),
        WireFormat::Transcript => Box::new(TranscriptAdapter),
        WireFormat::Auto | WireFormat::Generic => Box::new(GenericWireAdapter::new(provider)),
    }
}

/// Resolves an explicit or auto-detected `WireAdapter` for `payload`.
pub fn resolve_adapter(
    format: WireFormat,
    provider: ProviderKind,
    payload: &Value,
) -> Box<dyn WireAdapter> {
    match format {
        WireFormat::Auto => detect_adapter(payload),
        explicit => adapter_for_format(explicit, provider),
    }
}

/// Media-aware recursive token estimator for arbitrary JSON wire values.
///
/// Caps base64 data URIs, inline media objects (`inlineData`, `inline_data`,
/// `source.type == "base64"`), and large base64 fields (`b64_json`, `image_base64`,
/// `image_bytes`) at `IMAGE_EST_TOKENS` so inline images do not inflate estimates.
pub fn estimate_value_tokens(value: &Value) -> u64 {
    match value {
        Value::Null => 1,
        Value::Bool(_) => 1,
        Value::Number(n) => estimate_tokens_str(&n.to_string()),
        Value::String(s) => estimate_string_value_tokens(s),
        Value::Array(items) => items.iter().map(estimate_value_tokens).sum(),
        Value::Object(map) => {
            if is_inline_media_object(map) {
                return IMAGE_EST_TOKENS;
            }
            let mut total: u64 = 0;
            for (k, v) in map {
                total = total.saturating_add(estimate_tokens_str(k));
                if matches!(k.as_str(), "b64_json" | "image_base64" | "image_bytes")
                    && v.as_str().is_some_and(|s| s.len() > 256)
                {
                    total = total.saturating_add(IMAGE_EST_TOKENS);
                } else {
                    total = total.saturating_add(estimate_value_tokens(v));
                }
            }
            total
        }
    }
}

fn estimate_string_value_tokens(s: &str) -> u64 {
    if is_base64_data_uri(s) {
        return IMAGE_EST_TOKENS;
    }
    estimate_tokens_str(s)
}

pub(crate) fn is_base64_data_uri(s: &str) -> bool {
    s.starts_with("data:") && s.len() > 256 && s.find(";base64,").is_some_and(|i| i < 96)
}

fn is_inline_media_object(map: &Map<String, Value>) -> bool {
    // Anthropic: { "type": "base64", "media_type": "...", "data": "..." }
    if map.get("type").and_then(Value::as_str) == Some("base64")
        && map
            .get("data")
            .and_then(Value::as_str)
            .is_some_and(|d| d.len() > 256)
    {
        return true;
    }

    // Gemini: { "mimeType": "...", "data": "..." } or { "mime_type": "...", "data": "..." }
    if (map.contains_key("mimeType")
        || map.contains_key("mime_type")
        || map.contains_key("media_type"))
        && map
            .get("data")
            .and_then(Value::as_str)
            .is_some_and(|d| d.len() > 256)
    {
        return true;
    }

    // Wrapped inlineData / inline_data
    if let Some(inline) = map
        .get("inlineData")
        .or_else(|| map.get("inline_data"))
        .and_then(Value::as_object)
        && inline
            .get("data")
            .and_then(Value::as_str)
            .is_some_and(|d| d.len() > 256)
    {
        return true;
    }

    // OpenAI Responses input_image with data URI
    map.get("type").and_then(Value::as_str) == Some("input_image")
        && map
            .get("image_url")
            .and_then(Value::as_str)
            .is_some_and(is_base64_data_uri)
}

/// Estimates overhead tokens for top-level non-message fields in an envelope object.
pub(crate) fn estimate_overhead_keys(obj: &Map<String, Value>, keys: &[&str]) -> u64 {
    keys.iter()
        .filter_map(|k| obj.get(*k))
        .map(estimate_value_tokens)
        .sum()
}

/// Helper to check whether a message is a system or developer instruction across wire formats.
pub fn is_system_message(msg: &Value) -> bool {
    matches!(
        msg.get("role").and_then(Value::as_str),
        Some("system" | "developer")
    )
}

/// Extracts all tool-call IDs initiated by a message across all supported wire formats.
pub fn extract_tool_use_ids_any(msg: &Value) -> Vec<String> {
    let mut ids = Vec::new();

    // Anthropic: content[].type == "tool_use" -> id
    if let Some(blocks) = msg.get("content").and_then(Value::as_array) {
        for block in blocks {
            if block.get("type").and_then(Value::as_str) == Some("tool_use")
                && let Some(id) = block.get("id").and_then(Value::as_str)
            {
                ids.push(id.to_owned());
            }
        }
    }

    // OpenAI Chat: tool_calls[].id
    if let Some(calls) = msg.get("tool_calls").and_then(Value::as_array) {
        for call in calls {
            if let Some(id) = call.get("id").and_then(Value::as_str) {
                ids.push(id.to_owned());
            }
        }
    }

    // OpenAI Responses: type == "*_call" -> call_id (or id)
    if let Some(ty) = msg.get("type").and_then(Value::as_str)
        && openai_responses::is_responses_call_type(ty)
        && let Some(id) = msg
            .get("call_id")
            .or_else(|| msg.get("id"))
            .and_then(Value::as_str)
    {
        ids.push(id.to_owned());
    }

    // Gemini: parts[].functionCall.id / parts[].function_call.id
    if let Some(parts) = msg.get("parts").and_then(Value::as_array) {
        for part in parts {
            if let Some(fc) = part
                .get("functionCall")
                .or_else(|| part.get("function_call"))
                && let Some(id) = fc.get("id").and_then(Value::as_str)
            {
                ids.push(id.to_owned());
            }
        }
    }

    // Transcript: toolUses[].id or tool_uses[].id or nested message.content[]
    for key in ["toolUses", "tool_uses"] {
        if let Some(uses) = msg.get(key).and_then(Value::as_array) {
            for u in uses {
                if let Some(id) = u.get("id").and_then(Value::as_str) {
                    ids.push(id.to_owned());
                }
            }
        }
    }
    if let Some(inner) = msg.get("message") {
        ids.extend(extract_tool_use_ids_any(inner));
    }

    ids
}

/// Extracts all tool-result IDs answered by a message across all supported wire formats.
pub fn extract_tool_result_ids_any(msg: &Value) -> Vec<String> {
    let mut ids = Vec::new();

    // Anthropic: content[].type == "tool_result" -> tool_use_id
    if let Some(blocks) = msg.get("content").and_then(Value::as_array) {
        for block in blocks {
            if block.get("type").and_then(Value::as_str) == Some("tool_result")
                && let Some(id) = block.get("tool_use_id").and_then(Value::as_str)
            {
                ids.push(id.to_owned());
            }
        }
    }

    // OpenAI Chat: role == "tool" -> tool_call_id
    if let Some(id) = msg.get("tool_call_id").and_then(Value::as_str) {
        ids.push(id.to_owned());
    }

    // OpenAI Responses: type == "*_call_output" -> call_id
    if let Some(ty) = msg.get("type").and_then(Value::as_str)
        && openai_responses::is_responses_output_type(ty)
        && let Some(id) = msg.get("call_id").and_then(Value::as_str)
    {
        ids.push(id.to_owned());
    }

    // Gemini: parts[].functionResponse.id / parts[].function_response.id
    if let Some(parts) = msg.get("parts").and_then(Value::as_array) {
        for part in parts {
            if let Some(fr) = part
                .get("functionResponse")
                .or_else(|| part.get("function_response"))
                && let Some(id) = fr.get("id").and_then(Value::as_str)
            {
                ids.push(id.to_owned());
            }
        }
    }

    // Transcript / generic: toolResults[].tool_use_id / toolUseId or top-level tool_use_id
    if let Some(id) = msg.get("tool_use_id").and_then(Value::as_str) {
        ids.push(id.to_owned());
    }
    for key in ["toolResults", "tool_results"] {
        if let Some(results) = msg.get(key).and_then(Value::as_array) {
            for r in results {
                if let Some(id) = r
                    .get("tool_use_id")
                    .or_else(|| r.get("toolUseId"))
                    .and_then(Value::as_str)
                {
                    ids.push(id.to_owned());
                }
            }
        }
    }
    if let Some(inner) = msg.get("message") {
        ids.extend(extract_tool_result_ids_any(inner));
    }

    ids
}

/// Returns true if a message carries any tool-result payload (even when Gemini `id` is omitted).
pub fn is_tool_result_message_any(msg: &Value) -> bool {
    if !extract_tool_result_ids_any(msg).is_empty() {
        return true;
    }
    if msg.get("role").and_then(Value::as_str) == Some("tool") {
        return true;
    }
    if let Some(ty) = msg.get("type").and_then(Value::as_str)
        && openai_responses::is_responses_output_type(ty)
    {
        return true;
    }
    if let Some(parts) = msg.get("parts").and_then(Value::as_array)
        && parts
            .iter()
            .any(|p| p.get("functionResponse").is_some() || p.get("function_response").is_some())
    {
        return true;
    }
    if let Some(inner) = msg.get("message") {
        return is_tool_result_message_any(inner);
    }
    false
}

/// Returns true if a message initiates any tool call (including Gemini `functionCall` without `id`).
pub fn is_tool_use_message_any(msg: &Value) -> bool {
    if !extract_tool_use_ids_any(msg).is_empty() {
        return true;
    }
    if let Some(parts) = msg.get("parts").and_then(Value::as_array)
        && parts
            .iter()
            .any(|p| p.get("functionCall").is_some() || p.get("function_call").is_some())
    {
        return true;
    }
    if let Some(inner) = msg.get("message") {
        return is_tool_use_message_any(inner);
    }
    false
}

pub(crate) fn encode_into_object_field(
    mut envelope: Value,
    field: &str,
    messages: Vec<Value>,
) -> Result<Value, CompactionError> {
    match &mut envelope {
        Value::Object(obj) => {
            obj.insert(field.to_owned(), Value::Array(messages));
            Ok(envelope)
        }
        Value::Array(_) => Ok(Value::Array(messages)),
        _ => Err(CompactionError::WireAdapter(format!(
            "cannot encode '{field}' into non-object/non-array envelope"
        ))),
    }
}
